---
title: Cutlass 学习笔记（十）SM90 GEMM TMA WarpSpecialized Cooperative
date: 2025-09-05 12:00:00
tags: [CUTLASS, GEMM]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 CUTLASS 4.5.0 中 256 线程协作的 SM90 TMA WarpSpecialized Cooperative GEMM 算子，重点讲双 Consumer Warp Group 如何沿 M 维切分同一个 output tile 并协作发出 WGMMA，以及它与 Pingpong 版的差异。
published: true
render:
  math: mathjax
---

SM90 的 Cooperative 算子让两个 Consumer Warp Group 沿 M 维切分同一个 output tile，每个 warp group 负责其中一半的 M 行，各自累加、共同凑出一份 256 线程的 TiledMma。它和 Pingpong 版本的主要区别在于两个 Consumer 同步读到同一个 pipeline position、协作完成同一个 tile，因此不再需要 MathWarpGroupOrderBarrier，两个 warp group 也可以在 epilogue 阶段分担同一 tile 的搬运。

下面按算子调用方式、Kernel 层逐行实现、CollectiveMainloop 与 CollectiveEpilogue、流水线时序的顺序展开，源码对应 [sm90_gemm_tma_warpspecialized_cooperative.hpp](https://github.com/NVIDIA/cutlass/blob/v4.5.0/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp)（CUTLASS 4.5.0）。

## 1. 需要 Cooperative 的原因

### 1.1 Pingpong 的局限

基础版和 Pingpong 版的实现分别在 sm90_gemm_tma_warpspecialized_analysis.md 和 sm90_gemm_tma_warpspecialized_pingpong_analysis.md 中剖析，本文的对比也以这两篇为参照。

Pingpong 让 2 个 Consumer 交替处理不同的 tile，一个做 MMA、另一个做 Epilogue。它的局限是每个 Consumer 只有 128 个线程（1 个 Warp Group），一整块 tile 的累加器全部压在这 128 个线程的寄存器上。tile 一大，累加器就放不下，所以 Pingpong 的 tile 尺寸受单 Warp Group 寄存器容量限制。

累加器占用由 tile 面积（M×N）决定：一个 128×128 的 tile 配 float 累加器，平均到 128 个线程就是 128 个寄存器/线程，已经逼近上限；再想用 256×128 这种更大的 tile 就得靠两个 Warp Group 分摊。

### 1.2 Cooperative 的核心思想

Cooperative 的解决方案是让 2 个 Consumer Warp Group 沿 M 维切分同一个 tile：Consumer0 算上半部分 M 行，Consumer1 算下半部分，两者各自持有自己那半的累加器。合起来是一个 256 线程的 TiledMma，从这个意义上讲它相当于把"一个 Warp Group 的 tile"在 M 方向放大了一倍。

```
基础版 (1 Consumer, 128 threads):
Consumer: [MMA tile 0 (128 threads)] → [Epi tile 0] → [MMA tile 1] → ...

Pingpong (2 Consumers, 128 threads each, 不同 tile):
Consumer0: [MMA tile 0] [Epi tile 0] [MMA tile 2] [Epi tile 2] ...
Consumer1: [MMA tile 1] [Epi tile 1] [MMA tile 3] [Epi tile 3] ...

Cooperative (2 Consumers, 256 threads total, 同一 tile):
Consumer0+1: [MMA tile 0 (256 threads)] → [Epi tile 0] → [MMA tile 1 (256 threads)] → ...
```

### 1.3 Cooperative vs Pingpong 对比

| 特性 | Pingpong | Cooperative |
|------|----------|-------------|
| Consumer 协作方式 | 交替处理不同 tile | 协作处理同一 tile，沿 M 维各切一半 |
| 每 tile MMA 线程数 | 128（1 个 WG） | 256（2 个 WG） |
| 累加器分布 | 1 个 WG 承担整个 tile | 2 个 WG 各承担一半 M 行 |
| MMA/Epi 关系 | 重叠（交替） | 串行（同一 tile 内） |
| MathWarpGroupOrderBarrier | 有 <2,2> | 无 |
| Pipeline advance 倍数 | ×NumMmaWarpGroups (×2) | ×1 |
| TiledMma 线程数 | 128 | 256 |
| Tile M 维要求 | 无特殊要求 | ≥ 128 |

### 1.4 Cooperative 在结构上多出来的能力

- M 方向的大 tile：单个 Warp Group 的寄存器装不下一整块累加器时，Cooperative 把累加器沿 M 维拆给两个 Warp Group，于是 256×N 这类更大的 M tile 在寄存器容量上成为可能。
- StreamK 负载均衡：Cooperative 是 SM90 上支持 StreamK 调度的 warp-specialized kernel，Pingpong 不支持。

### 1.5 前置知识回顾

本文假设读者已了解：
- TMA、WGMMA、Cluster、PipelineTmaAsync、PipelineState（基础版博文中解释）
- Warp Specialization 的 Producer/Consumer 模型
- 寄存器重分配（Pingpong 版博文中解释）
- 持久化 TileScheduler

---

## 2. 算子整体架构概览

### 2.1 类层次关系

GemmUniversal 仍由四个模板参数拼成，Cooperative 只是在各段里换了具体类型：

| 组成 | 职责 | 实际类型 |
|------|------|---------|
| ProblemShape | 问题规模 (M, N, K, L) | cute::Shape<...> |
| CollectiveMainloop | 加载 A、B，再做 WGMMA 计算 | CollectiveMma<MainloopSm90TmaGmmaWarpSpecialized<Stages, Cluster, KernelTmaWarpSpecializedCooperative>, ...> |
| CollectiveEpilogue | 加载 C、融合计算、存储 D | CollectiveEpilogue<Sm90TmaWarpSpecialized<...>, ...> |
| TileScheduler | 决定哪个 CTA 算哪个 tile | PersistentTileSchedulerSm90 或 StreamKScheduler |

Mainloop 的实现文件是 sm90_mma_tma_gmma_ss_warpspecialized.hpp，与基础版、Pingpong 共用同一份，差异全在模板参数 KernelTmaWarpSpecializedCooperative 上——它让 CollectiveBuilder 构造出沿 M 维切成两半的 256 线程 TiledMma。TileScheduler 除了普通的 PersistentTileSchedulerSm90，还可以选 StreamKScheduler 做跨 CTA 负载均衡。

### 2.2 线程模型（384 线程）

Cooperative 与 Pingpong 一样有 384 个线程，分成 3 个 warp group：一个 Producer 负责搬运，两个 Consumer 协作做同一个 tile 的 WGMMA。区别在于 Consumer 的 TiledMma 是 256 而不是 128。

Producer warp group（thread 0-127，warp group 0）里只有部分 warp 干活，分工如下：

| Warp | thread | 职责 |
|------|--------|------|
| Warp 0 | 0-31 | Mainloop 阶段 TMA Load A、B |
| Warp 1 | 32-63 | TileScheduler（SM90 参照实现下闲置） |
| Warp 2 | 64-95 | Epilogue 阶段 TMA Load C |
| Warp 3 | 96-127 | Aux Load（可选） |

Warp 1 在 kernel 源码里对应 Cluster Launch Control（CLC）驱动的动态持久化调度，但 CLC 是 SM100 及以上架构的指令，且 SM90 的 PersistentTileSchedulerSm90 里 IsDynamicPersistent = false，所以本文分析的 SM90 实现中这一分支不执行，Warp 1 实际闲置。这份 kernel 文件同时被 SM120 复用，那里调度器选择器会选出 PersistentTileSchedulerSm100 把该分支激活。

两个 Consumer 各是一个完整的 warp group，各自是 256 线程 TiledMma 的一半：

- Consumer0（thread 128-255，warp group 1）：用 tiled_mma.get_slice(0) 做 WGMMA，负责 M 的前一半行。
- Consumer1（thread 256-383，warp group 2）：用 tiled_mma.get_slice(1) 做 WGMMA，负责 M 的后一半行。

两者合起来正好是 size(TiledMma{}) = 256，沿 M 维各抱一半累加器。这也是 Cooperative 与 Pingpong 的根本区别所在：

- Pingpong：TiledMma = 128 threads（1 个 WG），每个 Consumer 独立做 WGMMA，处理不同 tile。
- Cooperative：TiledMma = 256 threads（2 个 WG），两个 Consumer 沿 M 切分，合作处理同一 tile。

### 2.3 数据流向

数据沿一条固定的链流动：

1. Producer Warp 0 用 TMA 把 A、B 从全局内存搬进共享内存，落在 N 级流水线缓冲里。
2. Consumer0 与 Consumer1 两个 warp group 共 256 个线程一起用 WGMMA 从 smem 读 sA、sB 做矩阵乘，各自累加结果的一部分到寄存器。
3. 若启用 StreamK，跨 CTA 的部分累加器在这里做一次 fixup reduction，把 K 维分块计算的 partial 结果求和。
4. epilogue 阶段，两个 Consumer 协作做融合计算（如 `D = alpha*AB + beta*C`），结果先写进 smem 的 sD，再由 Consumer 侧发 TMA store 写回全局内存的 D。

gmem→smem 的搬运全交给 TMA 硬件，smem→寄存器的读取由 WGMMA 完成，中间没有线程用循环逐元素搬数据。

### 2.4 与 Pingpong 的核心区别

1. TiledMma = 256：size(TiledMma{}) = 256，沿 M 维由两个 WGMMA atom 拼成，两个 Warp Group 各切一半 M 行。
2. 无 MathWarpGroupOrderBarrier：两个 Consumer 同时做同一 tile 的 MMA，不需要交替，也就不需要有序屏障。
3. Pipeline advance ×1：两个 Consumer 从同一个 pipeline position 读取。
4. 累加器 per-thread 减半：整块累加器被 M 维切成两份，每个 warp group 各抱一份而不是 256 线程平摊，因此能上更大的 M tile。

此外 Cooperative 还可以搭配 StreamK 调度器做跨 CTA 的负载均衡，这部分不属于核心机制，本文只在涉及处点到为止。

---

## 3. 如何使用这个算子

### 3.1 通过 CollectiveBuilder 构建

```cpp
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"

// === 1. 定义数据类型 ===
using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementAccumulator = float;
using ElementC = float;
using ElementD = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;

// === 2. 定义 Tile 和 Cluster 形状 ===
// 注意：Cooperative 要求 TileShape M >= 128
using TileShape    = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<64>>;
using ClusterShape = cute::Shape<cute::Int<2>,  cute::Int<1>,  cute::Int<1>>;

// === 3. 选择 Cooperative 调度策略 ===
using MainloopScheduleType = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using EpilogueScheduleType = cutlass::epilogue::TmaWarpSpecialized;
using StageCountType       = cutlass::gemm::collective::StageCountAuto;

// === 4. 构建 CollectiveMainloop ===
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, 16,
    ElementB, LayoutB, 16,
    ElementAccumulator,
    TileShape, ClusterShape,
    StageCountType,
    MainloopScheduleType
  >::CollectiveOp;

// === 5. 构建 CollectiveEpilogue ===
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutC, 16,
    ElementD, LayoutD, 16,
    EpilogueScheduleType
  >::CollectiveOp;

// === 6. 组装 Kernel（可选择 StreamK 调度器）===
using TileSchedulerType = cutlass::gemm::PersistentTileSchedulerSm90;
// 或者使用 StreamK：
// using TileSchedulerType = cutlass::gemm::StreamKScheduler;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int, int, int, int>,
    CollectiveMainloop,
    CollectiveEpilogue,
    TileSchedulerType
>;

using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
```

### 3.2 关键约束

1. TileShape M 维 ≥ 128：Cooperative 要求 size<0>(TileShape{}) >= 128，因为 256 线程的 TiledMma 需要 M 维至少 128 才能合理分区
2. TiledMma = 256：CollectiveBuilder 会自动选择 256 线程的 TiledMma
3. StreamK 可选：可以使用 PersistentTileSchedulerSm90（普通持久化）或 StreamKScheduler（流式 K 负载均衡）

---

## 4. Kernel 层与 Pingpong 的差异

Cooperative 的 kernel 骨架与 Pingpong 几乎逐行相同：角色定义、线程索引、TMA 描述符预取、pipeline 初始化、寄存器重分配、Producer 的三个 warp（A/B 加载、C 加载、Aux）以及两个 Consumer 的循环结构都是同一套。本文不再重复这些，只展开 Cooperative 独有的几处，其余请对照 Pingpong 那篇。

### 4.1 类型层差异

Cooperative 与 Pingpong 共用 sm90_mma_tma_gmma_ss_warpspecialized.hpp 作为 CollectiveMainloop，SFINAE 用 is_base_of_v<KernelTmaWarpSpecializedCooperative, Schedule> 匹配，与 Pingpong 的 Schedule 平行、互不继承。真正的区别集中在两个类型上。

```cpp
  // TiledMma 由 CollectiveBuilder 构建，size(TiledMma{}) == 256
  static constexpr uint32_t NumMMAThreads = size(TiledMma{});       // 256
  static constexpr uint32_t NumMmaWarpGroups = NumMMAThreads / NumThreadsPerWarpGroup;  // 2
```

Pingpong 的 TiledMma 是 128 线程（1 个 warp group），Cooperative 是 256 线程（2 个 warp group）。这个数字决定了两件事：Consumer 的 pipeline 消费者数是 256（而不是 128），以及 kernel 里多出一个 mma_thread_idx。TiledMma 内部如何沿 M 维切成两个 warp group，是 Cooperative 的核心，留到第 5 节展开。

```cpp
  using LoadWarpOrderBarrier = cutlass::OrderedSequenceBarrier<1,2>;
  // 没有 MathWarpGroupOrderBarrier
```

Pingpong 有一对 MathWarpGroupOrderBarrier 来强制两个 Consumer 交替。Cooperative 的两个 Consumer 同时做同一个 tile 的 MMA，天然同进同退，不需要有序屏障，所以只有 Mainloop 与 Epilogue 两个 load warp 之间的 LoadWarpOrderBarrier。

### 4.2 线程与寄存器配置

```cpp
  static constexpr uint32_t NumMMAThreads = size(TiledMma{});                       // 256
  static constexpr uint32_t NumMmaWarpGroups = NumMMAThreads / NumThreadsPerWarpGroup;  // 2
  static constexpr uint32_t MaxThreadsPerBlock = NumMMAThreads + NumLoadWarpGroups * NumThreadsPerWarpGroup;  // 384

  static constexpr int RegsPerThread =
    size<0>(TileShape{}) * size<1>(TileShape{}) / NumMMAThreads *
    sizeof(ElementAccumulator) / sizeof(uint32_t);
```

总线程数仍是 384（256 MMA + 128 搬运），与 Pingpong 相同。区别在于累加器在 256 个线程间分摊而不是 128，所以每个线程的寄存器压力减半：128×128 float 的 tile 在 Cooperative 下是 (128·128/256)·(4/4) = 64 寄存器/线程，Pingpong 下则是 128。正是这个减半让更大的 M tile 成为可能。HeavyRegisterPressure 的判定与寄存器重分配（warpgroup_reg_dealloc/alloc）与 Pingpong 完全一致，不再赘述。

### 4.3 operator() 中与 Pingpong 不同的几行

角色定义、TMA 描述符预取、Producer 三个 warp 的循环结构都与 Pingpong 相同，这里只列 Cooperative 独有的改动。

```cpp
    static_assert(NumMMAThreads == 256, "Cooperative kernel must have TiledMMA operating using 256 threads.");
    static_assert(size<0>(TileShape{}) >= 128,
        "Cooperative kernel requires Tile Size to be greater than or equal to 128 along the M-dimension.");
```

两条约束直接来自 TiledMma 的 M 维切分：要沿 M 切成两半，每个 warp group 至少得有 64 行，而 WGMMA 的 M 步长是 64，所以 tile 的 M 维至少 128。

```cpp
    int mma_thread_idx = thread_idx % NumMMAThreads;  // 0-255，Cooperative 独有
```

Pingpong 里传给 mma() 的是 warp_group_thread_idx（0-127），因为每个 Consumer 用自己 128 线程的 TiledMma。Cooperative 用 mma_thread_idx（0-255），因为两个 warp group 合起来才是一个 256 线程的 TiledMma，线程在其中的位置要落在 0-255 范围内。

```cpp
    mainloop_pipeline_params.num_consumers = NumMMAThreads;        // 256
    epi_load_pipeline_params.consumer_arv_count = NumMMAThreads;   // 256
```

pipeline 的消费者数从 128 变成 256：两个 warp group 一起读同一个 stage，要 256 个线程全部 arrive 能 release buffer。

最后一处是 Consumer 的初始化。Pingpong 里 Consumer1 需要 advance(k_tile_count) 跳过 Consumer0 那个 tile 的 pipeline stage；Cooperative 两个 Consumer 处理同一个 tile、读同一个 pipeline position，所以没有这段跳过逻辑，直接初始化为同一个起点。

---

## 5. CollectiveMainloop —— TiledMma 沿 M 维切分

这是 Cooperative 区别于 Pingpong 的核心。Pingpong 的两个 Consumer 各自是独立的 128 线程 TiledMma，分别处理不同 tile；Cooperative 的两个 Consumer 拼成一个 256 线程 TiledMma，沿 M 维各切一半，共同处理同一个 tile。

### 5.1 AtomLayout 决定切分维度

CollectiveBuilder 在构造 TiledMma 时，用 AtomLayoutMNK 告诉 CuTe 这个 tiled MMA 由几个 MMA atom 拼成、沿哪个维度拼（sm90_gmma_builder.inl:255）：

```cpp
  static constexpr bool IsCooperative = cute::is_any_of_v<KernelScheduleType,
      KernelTmaWarpSpecializedCooperative, KernelPtrArrayTmaWarpSpecializedCooperative>;
  using AtomLayoutMNK = cute::conditional_t<IsCooperative,
      Layout<Shape<_2,_1,_1>>, Layout<Shape<_1,_1,_1>>>;

  using TiledMma = decltype(cute::make_tiled_mma(
      cute::GMMA::ss_op_selector<ElementA, ElementB, ElementAccumulator, TileShape_MNK, ...>(),
      AtomLayoutMNK{}));
```

Layout<Shape<_2,_1,_1>> 表示在 (M, N, K) 三个方向分别放 2、1、1 个 MMA atom。也就是说 TiledMma 在 M 方向由两个 atom 拼成，N、K 方向各只有一个。Pingpong 是 Layout<Shape<_1,_1,_1>>，只有一个 atom。

换一个角度看：ss_op_selector 选出的是一个 M=64 的 WGMMA atom，make_tiled_mma 用 AtomLayout <_2,_1,_1> 把它沿 M 铺两份，凑出 M=128 的 TiledMma。所以 Cooperative 的"256 线程"本质上是两个各管 64 行 M 的 WGMMA atom 并排。

### 5.2 两个 Warp Group 各拿一半 M

运行时，mma() 里用 warp_group_thread_layout 把每个 warp group 映射到 TiledMma 的一个 slice（sm90_mma_tma_gmma_ss_warpspecialized.hpp:447）：

```cpp
  constexpr int MmaWarpGroups = size(TiledMma{}) / NumThreadsPerWarpGroup;   // 2
  Layout warp_group_thread_layout = make_layout(Int<MmaWarpGroups>{}, Int<NumThreadsPerWarpGroup>{});

  int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / NumThreadsPerWarpGroup, 0);  // 0 或 1

  TiledMma tiled_mma;
  auto thread_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
```

warp_group_thread_layout 是 make_layout(Int<2>{}, Int<128>{})，即 (2, 128) 的矩阵，把 256 个线程分成两组。get_slice(0) 取第 0 个 warp group 的螺纹视图，get_slice(1) 取第 1 个。

因为 AtomLayoutMNK 只在 M 维放了 2 个 atom，两个 slice 的差异恰好落在 M 维：slice 0 对应 M 的 [0, 64) 行，slice 1 对应 M 的 [64, 128) 行，N、K 维完全一样。于是：

- Consumer0 的 thread_mma 负责累加器的上半（前一半 M 行）。
- Consumer1 的 thread_mma 负责累加器的下半（后一半 M 行）。
- 两者从同一个 smem 里 partition A、B，N 方向读的是同一批列，只是 A 的 M 行不同。

这解释了为什么累加器 per-thread 减半：整块 128×128 累加器被 M 维切成两份，两个 warp group 各抱一份，而不是 256 个线程平摊同一份。

### 5.3 partition 与累加器

```cpp
  Tensor tCsA = thread_mma.partition_A(sA);   // (MMA,MMA_M,MMA_K,PIPE)
  Tensor tCsB = thread_mma.partition_B(sB);   // (MMA,MMA_N,MMA_K,PIPE)
  Tensor tCrA = thread_mma.make_fragment_A(tCsA);
  Tensor tCrB = thread_mma.make_fragment_B(tCsB);
```

partition_A/B 用的是当前 warp group 的 slice，所以 tCsA 的 MMA_M 只覆盖该 warp group 的那一半 M。主循环里 `cute::gemm(tiled_mma, tCrA(_,_,k), tCrB(_,_,k), accum)` 对两个 warp group 是同一行代码，但 tiled_mma 内部的 slice 不同，实际发出的 WGMMA 指向不同的 M 行和不同的累加器区域。

外层 kernel 给每个 warp group 分的 accumulators 是 partition_fragment_C(tiled_mma, take<0,2>(blk_shape))——注意这里用的是完整的 tiled_mma 而不是 thread_mma，得到的是一份覆盖整个 tile 的累加器 fragment；真正落到每个线程上的部分，由 mma 内部的 thread_mma slice 决定。两个 warp group 的线程各自持有自己那半 M 行的寄存器。

### 5.4 load 与 pipeline 消费者数

load 方法与 Pingpong 一字不差——Producer 不知道有几个 Consumer，只管往 pipeline 灌 A、B。真正的区别在消费者侧：num_consumers = 256，所以一个 stage 要等两个 warp group 共 256 个线程都调用 consumer_release 才回收。两个 warp group 同步读、同步释放，这正是"协作同一个 tile"在流水线层面的体现。

---

## 6. CollectiveEpilogue

Epilogue 同样支持两个 warp group 协作同一个 tile。每个 warp group 用自己那半 M 行的 accumulators 做融合计算，写进 smem 的对应区域，再由 Consumer 侧发 TMA store。与 Pingpong 不同，这里没有两个 Consumer 交替做不同 tile epilogue 的问题——它们始终在同一 tile 上，只是负责不同的 M 行。

fixup() 是为 StreamK 准备的跨 CTA 部分累加 reduction，普通持久化调度下是空操作，本文不展开。同理 compute_epilogue、reduction_subtile_idx、valid_warpgroup_in_work_tile、work_k_tile_count/start 这些字段都只服务 StreamK，走普通调度时都退化成恒定值，不必单独理解。

---

## 7. 流水线时序

两个 Consumer 从同一个 pipeline position 读数据、同时发 WGMMA，一起进入 epilogue：

| 时间 | t0 | t1 | t2 | t3 |
|------|----|----|----|----|
| Producer Warp0 | Load A、B (tile0) | Load A、B (tile1) | Load A、B (tile2) | |
| Producer Warp2 | | Load C (tile0) | Load C (tile1) | Load C (tile2) |
| Consumer0+1（256 thd） | MMA tile0 | Epi tile0 | MMA tile1 | Epi tile1 |

因为 MMA 用的是整个 tile 的 256 线程，MMA 与 Epilogue 在同一 tile 内串行，不像 Pingpong 那样靠两个 Consumer 交替处理不同 tile 来 overlap。

---

## 8. 端到端流程

主机端与 Pingpong 相同：CollectiveBuilder 构建 TiledMma=256 的 CollectiveMainloop 和 CollectiveEpilogue，组装 GemmUniversal，初始化 workspace，按 SM 数算出 grid。设备端每个 CTA 仍是 384 线程，Producer 三个 warp 的分工、Consumer 的 tile 循环都与 Pingpong 一致，差异集中在三处：

1. TiledMma 是 256 线程，两个 Consumer 沿 M 维各切一半，用 mma_thread_idx 定位。
2. 没有 MathWarpGroupOrderBarrier，两个 Consumer 同进同退。
3. 没有 Consumer1 的 pipeline state 跳过逻辑，两者读同一个 pipeline position。

---

## 结语

Cooperative 和 Pingpong 共用几乎全部 kernel 骨架，真正的区别只有一个：TiledMma 的 AtomLayout 沿 M 维放了两个 atom。由此衍生出全部差异——累加器沿 M 切成两半、两个 warp group 各抱一半、每线程寄存器压力减半因而能上更大的 M tile、两个 Consumer 读同一个 pipeline position 所以不需要有序屏障、也没有 Consumer1 的跳过逻辑。

要把握 Cooperative，抓住 5.1 那行 Layout<Shape<_2,_1,_1>> 就够了：它在 M 方向放两个 WGMMA atom，剩下的都是这个选择的自然结果。它带来的结构能力是更大的 M tile 和 StreamK 支持。附录里有一组 H200 上的实测，可以看到公平配置下两者都以约 80% 的 MFU 跑满 tensor core，而大 M tile 下 Pingpong 因寄存器溢出而 Cooperative 仍能维持高吞吐。

---

## 附录 A 在 H200 上实测 Pingpong 与 Cooperative

这一节用同一份代码在 H200 上实测，把结构差异如何体现在性能上量化出来。

### A.1 测试方法

硬件是 H200（SM90，132 个 SM，FP16 dense 峰值约 989 TFLOPS），CUDA 13.3，CUTLASS 4.5.0。两个变体用完全相同的 problem shape、相同的 tile、相同的 stage count，唯一区别是传给 CollectiveBuilder 的 MainloopScheduleType 和 EpilogueScheduleType（Pingpong 对应 KernelTmaWarpSpecializedPingpong + TmaWarpSpecialized，Cooperative 对应 KernelTmaWarpSpecializedCooperative + TmaWarpSpecializedCooperative），以及由此自动生成的 TiledMma。数据类型是 FP16 输入、FP32 累加。

计时用 cudaEvent 包住连续 N 次 kernel 启动，取中位数，MFU 按 峰值 TFLOPS 折算。ncu 用来采集 tensor pipe 活跃占比、GMMA 指令数、local memory 访存等硬件计数器。

有一个编译细节会显著影响结论：必须加 -DNDEBUG。CUTLASS 的 kernel 里有大量 assert，在未定义 NDEBUG 时这些断言会执行，而且对不同调度的拖累并不均匀（Pingpong 受害更重），测出来的绝对性能和两者比值都是失真的。加上 -DNDEBUG 后两者都回到正常水平，对比才有意义。

### A.2 公平配置下的对比

要让两者都是合法且高效的配置，用 tile 128×128×64、cluster 2×1×1（沿 M 做 2-SM 的 TMA multicast）。这个 tile 累加器能装进单个 Warp Group，两种调度都适用。problem 取 4096³：

| 指标 | Pingpong | Cooperative |
|------|----------|-------------|
| TFLOPS | 788 | 752 |
| MFU | 79.7% | 76.0% |
| GMMA 指令总数 | 2,097,152 | 2,097,152 |
| tensor pipe 活跃占比 | 91.5% | 87.1% |
| 单次耗时 | 174 µs | 183 µs |

几个要点：

- GMMA 指令总数完全一致（都是 2,097,152）。这直接印证了正文的说法：一个 tile 的 WGMMA 总量由 tile 和 K 决定，Cooperative 把累加器沿 M 拆成两个 atom 并不改变总指令数，只是把指令的组织和发射方式换了一种。
- 两者都跑到约 80% MFU、tensor pipe 活跃度都在 87%–91%，说明在这个配置下两者的发射节奏都足以把 tensor core 喂到接近满载，绝对性能非常接近。

### A.3 大 M tile 下 Cooperative 撑住而 Pingpong 溢出

把 tile 换成 256×128×64（M 方向翻倍）、cluster 1×1×1，矛盾就暴露出来了。这个 tile 的累加器面积是 128×128 的两倍，单个 Warp Group 的寄存器装不下。problem 取 8192³：

| 指标 | Pingpong | Cooperative |
|------|----------|-------------|
| TFLOPS | 68 | 771 |
| MFU | 6.9% | 77.9% |
| 每线程寄存器 | 168 | 168 |
| local memory load 指令 | 2.35 亿 | 0 |
| local memory store 指令 | 2.11 亿 | 0 |
| tensor pipe 活跃占比 | 7.8% | 91.8% |

Pingpong 每线程 168 个寄存器装不下两倍的累加器，编译器把溢出的部分放到 local memory，于是每条 MMA 之后都要往 local memory 读写累加器，产生了上亿次 local 访存，tensor pipe 活跃度掉到 8%，性能崩到峰值的 7%。Cooperative 把累加器沿 M 维拆成两半、两个 Warp Group 各抱一半，每线程寄存器回到 168 且完全没有溢出，tensor pipe 打到 91.8%，维持 77.9% MFU。

这就是正文 1.4 所说"寄存器容量决定的大 M tile 可行性"的实测证据。它和发射密度无关，纯粹是单 Warp Group 的寄存器上限在起作用。也正因为 Cooperative 在这类形状上能避免寄存器溢出，它才成为需要大 M tile 或 StreamK 时的选择。

### A.4 测试代码

下面这份程序用 argv 选择 Pingpong 或 Cooperative，两者共用一个 Runner 模板，唯一的模板差异是 schedule 类型；tile 和 cluster 也作为模板参数，通过第 6 个命令行参数选择。完整可编译运行。

```cpp
// nvcc -std=c++17 -arch=sm_90a -O3 -DNDEBUG --expt-relaxed-constexpr \
//      -I<cutlass>/include -I<cutlass>/tools/util/include \
//      pingpong_vs_coop.cu -o pingpong_vs_coop
// ./pingpong_vs_coop both 50 4096 4096 4096 128x128x64_c2

#include <iostream>
#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/reference/device/tensor_fill.h"

using namespace cute;

template <class MainloopScheduleType, class EpilogueScheduleType,
          class TileShape = Shape<_128,_128,_64>,
          class ClusterShape = Shape<_1,_1,_1>>
struct Runner {
  using ElementAB = cutlass::half_t;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementScalar = float;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutCD = cutlass::layout::ColumnMajor;
  static constexpr int Align = 8;  // 16B / sizeof(half)

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
      TileShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator, ElementCompute,
      ElementAB, LayoutCD, Align, ElementAB, LayoutCD, Align,
      EpilogueScheduleType,
      cutlass::epilogue::fusion::LinearCombination<ElementAB, ElementCompute, ElementAB, ElementScalar>
    >::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
      ElementAB, LayoutA, Align, ElementAB, LayoutB, Align,
      ElementAccumulator, TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainloopScheduleType
    >::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue,
      cutlass::gemm::PersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using ProblemShape = typename Gemm::GemmKernel::ProblemShape;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;

  StrideA sA; StrideB sB; StrideC sC; StrideD sD;
  cutlass::DeviceAllocation<ElementAB> bA, bB, bC, bD;

  void run(int m, int n, int k, int iters, const cutlass::KernelHardwareInfo& hw) {
    ProblemShape problem{m, n, k, 1};
    sA = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    sB = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    sC = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, 1));
    sD = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));
    bA.reset(int64_t(m)*k); bB.reset(int64_t(k)*n);
    bC.reset(int64_t(m)*n); bD.reset(int64_t(m)*n);
    cutlass::reference::device::BlockFillRandomUniform(bA.get(), bA.size(), 1, ElementAB(8), ElementAB(-8), 0);
    cutlass::reference::device::BlockFillRandomUniform(bB.get(), bB.size(), 2, ElementAB(8), ElementAB(-8), 0);
    cutlass::reference::device::BlockFillRandomUniform(bC.get(), bC.size(), 3, ElementAB(8), ElementAB(-8), 0);

    typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, problem,
      {bA.get(), sA, bB.get(), sB},
      {{}, bC.get(), sC, bD.get(), sD}, hw};
    args.epilogue.thread.alpha = 1.f;
    args.epilogue.thread.beta = 0.f;

    Gemm op;
    size_t ws = Gemm::get_workspace_size(args);
    cutlass::device_memory::allocation<uint8_t> workspace(ws);
    op.can_implement(args);
    op.initialize(args, workspace.get());

    op.run();
    cudaDeviceSynchronize();

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) op.run();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms = 0.f; cudaEventElapsedTime(&ms, a, b);

    double avg = ms / iters;
    double tflops = 2.0 * m * n * k / (avg * 1e-3) / 1e12;
    std::cout << "  avg " << avg << " ms   " << tflops << " TFLOPS\n";
  }
};

int main(int argc, char const** argv) {
  std::string mode = argc > 1 ? argv[1] : "both";
  int iters = argc > 2 ? std::atoi(argv[2]) : 50;
  int m = argc > 3 ? std::atoi(argv[3]) : 4096;
  int n = argc > 4 ? std::atoi(argv[4]) : 4096;
  int k = argc > 5 ? std::atoi(argv[5]) : 4096;
  std::string cfg = argc > 6 ? argv[6] : "128x128x64_c1";

  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw.device_id);
  std::cout << "SM count = " << hw.sm_count << "  problem = " << m << "x" << n << "x" << k << "\n";

  auto run_pair = [&](auto tile, auto cluster) {
    using TileT = decltype(tile); using ClusT = decltype(cluster);
    if (mode == "pp" || mode == "both") {
      std::cout << "[Pingpong]\n";
      Runner<cutlass::gemm::KernelTmaWarpSpecializedPingpong,
             cutlass::epilogue::TmaWarpSpecialized, TileT, ClusT>{}.run(m, n, k, iters, hw);
    }
    if (mode == "coop" || mode == "both") {
      std::cout << "[Cooperative persistent]\n";
      Runner<cutlass::gemm::KernelTmaWarpSpecializedCooperative,
             cutlass::epilogue::TmaWarpSpecializedCooperative, TileT, ClusT>{}.run(m, n, k, iters, hw);
    }
  };

  if (cfg == "128x128x64_c1")      run_pair(Shape<_128,_128,_64>{}, Shape<_1,_1,_1>{});
  else if (cfg == "128x128x64_c2") run_pair(Shape<_128,_128,_64>{}, Shape<_2,_1,_1>{});
  else if (cfg == "256x128x64_c1") run_pair(Shape<_256,_128,_64>{}, Shape<_1,_1,_1>{});
  else { std::cerr << "unknown cfg\n"; return -1; }
  return 0;
}
```

采集硬件计数器时，把可执行文件套进 ncu 即可，例如

```
ncu -k regex:device_kernel --launch-count 1 \
    --metrics sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed,\
sm__inst_executed_pipe_tensor_op_gmma.sum,\
smsp__sass_inst_executed_op_local_ld.sum,\
smsp__sass_inst_executed_op_local_st.sum \
    ./pingpong_vs_coop both 1 4096 4096 4096 128x128x64_c2
```

sm__pipe_tensor_op_hmma_cycles_active 统计 tensor pipe（含 WGMMA/QGMMA）的活跃周期占比，sm__inst_executed_pipe_tensor_op_gmma 是 GMMA 指令计数，local_ld/local_st 则用于判断累加器是否溢出到 local memory。
