---
title: Cutlass 学习笔记（六）SM90 GEMM TMA 算子
date: 2025-09-02 12:00:00
tags: [CUTLASS, GEMM]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 CUTLASS 4.5.0 中的 sm90_gemm_tma 算子，讲解 TMA 异步加载、WGMMA 计算与非 warp 特化的流水线实现。
published: true
render:
  math: mathjax
---

这个算子用 TMA 完成全局内存到共享内存的异步加载，用 WGMMA 完成直接从共享内存取数的矩阵乘，并且采用非 warp 特化的编程模型，128 个线程同时承担加载与计算。

它的结构在 SM90 GEMM kernel 家族里最为简单，没有 Producer 与 Consumer 的线程分工，mainloop 由一次 operator() 调用走完，TMA 指令与 WGMMA 指令在同一个循环内交替发出。理解了这一份 sm90_gemm_tma.hpp 与配套的 sm90_mma_tma_gmma_ss.hpp，就能看清后续 warp 特化版本所做的拆分与改造。

## 1. 背景知识

在深入代码之前，我们需要了解 NVIDIA Hopper 架构（SM90）引入的几个关键硬件特性。

### 1.1 TMA（Tensor Memory Accelerator）

在以前的 Ampere GPU 架构中，从全局内存到共享内存的数据搬运需要通过 cp.async 指令，由线程发起。Hopper 引入了 TMA 单元，它是一个专用的硬件异步拷贝引擎：

- 不需要线程参与：TMA 只需一个线程发出一条 cp.async.bulk.tensor 指令，就可以异步搬运一整块多维张量。
- 多维张量描述符：TMA 使用预构建的描述符（Descriptor），描述了源张量的形状、步幅、布局等，发出拷贝指令时只需要给出坐标即可。
- 内置边界处理：TMA 可以自动处理越界访问（填充零），省去了手动写 predicate 的麻烦。
- 集群多播（Cluster Multicast）：TMA 可以将一块数据一次性拷贝到集群中多个 CTA 的共享内存中。

### 1.2 WGMMA（Warp Group Matrix Multiply Accumulate）

Hopper 引入了 Warp Group 的概念：4 个 warp（128 个线程）组成一个 warp group。与此对应的是 WGMMA 指令：

- WGMMA 由 warp group（128 线程）发起，可以直接从共享内存读取 A 和 B 矩阵的 tile 进行计算，结果存放在寄存器中。
- WGMMA 是异步的：发出指令后线程可以继续执行其他操作，之后通过 barrier 等待结果完成。
- 这意味着 MMA 计算和数据搬运可以真正并行，这也是流水线的基础。

### 1.3 Cluster（线程块集群）

Hopper 引入了 Cluster 的概念：多个 CTA（线程块）可以组成一个集群，它们可以共享共享内存、同步，并通过 TMA 进行多播通信。

### 1.4 非 Warp Specialized 与 Warp Specialized

CUTLASS 的 SM90 kernel 有两种编程模型：

- 非 Warp Specialized（本文）：所有线程（128 个 = 1 个 warp group）既负责 TMA 加载又负责 WGMMA 计算。加载和计算在同一个 operator() 中交替进行。
- Warp Specialized：将线程分为 Producer warp（专门做 TMA 加载）和 Consumer warp group（专门做 WGMMA 计算），通过异步 pipeline 通信。

非 Warp Specialized 更简单直观，是理解 SM90 TMA+WGMMA 的入门基础。

---

## 2. 算子架构概览

### 2.1 类层次关系

在 cutlass 3.x 中，算子的实现都在 GemmUniversal 类模板下，并通过不同的参数进行偏特化。

GemmUniversal 由四个模板参数拼成，前三段分别对应一个职责，每一段都有明确的实现文件：

| 组成 | 职责 | 实际类型 | 实现文件 |
|------|------|---------|---------|
| ProblemShape | 矩阵维度 (M,N,K) 或 (M,N,K,L) | cute::Shape<...> | 用户传入 |
| CollectiveMainloop | TMA 加载 A、B，再做 WGMMA 计算 | CollectiveMma<MainloopSm90TmaGmma<...>, ...> | include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp |
| CollectiveEpilogue | 读回 C、融合、写 D | Sm90TmaWarpSpecializedAdapter<DefaultEpilogue<...>> | include/cutlass/epilogue/collective/detail.hpp（适配器）+ include/cutlass/epilogue/collective/default_epilogue.hpp（主体） |
| TileScheduler | 由 tile 数推算 grid 形状 | PersistentTileSchedulerSm90 | include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp，继承自 include/cutlass/gemm/kernel/static_tile_scheduler.hpp |

需要理解的一点在于，kernel 文件本身不实现主循环和收尾的具体逻辑，它只搭一个骨架，把控制流交给 collective。

sm90_gemm_tma.hpp 里的 GemmUniversal 负责的事情固定为几件：定义 Arguments/Params、在 host 端把 Arguments 转成 Params（to_underlying_arguments）、在 host 端算 grid/block 形状（get_grid_shape/get_block_shape），最后在 device 端 operator() 里依次调用 CollectiveMainloop 和 CollectiveEpilogue。

真正的 TMA 指令、WGMMA 指令、pipeline 都在 sm90_mma_tma_gmma_ss.hpp 的 operator() 里；读 C 写 D 的逐元素循环在 default_epilogue.hpp 的 operator() 里；grid 形状的估算在 static_tile_scheduler.hpp 和 tile_scheduler_params.h 里。所以读这套代码时，可以在 sm90_gemm_tma.hpp 里确认“框架”，再跳到对应 collective 文件确认“实现”。


### 2.2 线程模型

与 Warp Specialized kernel 不同，这个 kernel 中所有线程做所有事情。一个 CTA 有 128 个线程，也就是 4 个 warp、1 个 warp group：

- 没有 Producer/Consumer 的分离，每个线程同时是 producer 和 consumer
- Warp 0 的 lane 0 额外负责发起 TMA 指令（TMA 硬件只需要一个线程发指令）
- 另外 3 个 warp 以及 Warp 0 的其他 lane 只参与 WGMMA 计算
- TMA 加载和 WGMMA 计算在同一个循环中交替进行，通过 pipeline 同步

### 2.3 数据流向

数据从全局内存开始，经过 TMA 被搬进共享内存的流水线缓冲，然后由所有 128 个线程用 WGMMA 从共享内存直接读出来算进寄存器累加器。累加完成后进入 epilogue，做线性组合 `D = alpha*AB + beta*C`，最后写回全局内存的 D。需要注意，这份非 warp 特化的 epilogue 并不走 TMA，而是每个线程用 arch::global_load / arch::global_store 直接读写 C、D，这块的实现文件是 default_epilogue.hpp。

---

## 3. 算子的使用方法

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
using TileShape    = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<64>>;
using ClusterShape = cute::Shape<cute::Int<2>,  cute::Int<1>,  cute::Int<1>>;

// === 3. 选择调度策略 ===
using MainloopScheduleType = cutlass::gemm::KernelTma;  // <-- 非 warp 特化
using EpilogueScheduleType = cutlass::epilogue::NoSmemWarpSpecialized;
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

// === 6. 组装 Kernel ===
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int, int, int, int>,
    CollectiveMainloop,
    CollectiveEpilogue,
    void  // 非 persistent
>;

// === 7. Device 级 API ===
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
```

### 3.2 调度策略的选择

| 调度策略 | 描述 | 
|---------|------|
| KernelTma | 非 warp 特化：所有线程做加载+计算 | 
| KernelTmaWarpSpecialized | 1 Producer Warp + 1 Consumer Warp Group | 
| KernelTmaWarpSpecializedPingpong | 2 Consumer Warp Groups 交替 | 
| KernelTmaWarpSpecializedCooperative | 2 Consumer Warp Groups 协作 |

本文分析的 sm90_gemm_tma.hpp 对应的是最基础的 KernelTma。

### 3.3 CollectiveBuilder 的模板分派流程

3.1 里的 CollectiveBuilder<...>::CollectiveOp 看起来只是一个别名，实际上背后是一套编译期分派，决定了最终生成哪份 mainloop 和 epilogue。

以 mainloop 为例，include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl 里有一系列 CollectiveBuilder 的偏特化，第 633 行开始的这一份专门匹配 KernelTma：

```cpp
template <
  class ElementA, class GmemLayoutATag, int AlignmentA,
  class ElementB, class GmemLayoutBTag, int AlignmentB,
  class ElementAccumulator, class TileShape_MNK, class ClusterShape_MNK,
  class StageCountType, class KernelScheduleType
>
struct CollectiveBuilder<
    arch::Sm90, arch::OpClassTensorOp,
    ElementA, GmemLayoutATag, AlignmentA,
    ElementB, GmemLayoutBTag, AlignmentB,
    ElementAccumulator, TileShape_MNK, ClusterShape_MNK,
    StageCountType, KernelScheduleType,
    cute::enable_if_t<cute::is_same_v<KernelScheduleType, KernelTma> &&
                     not detail::is_use_rmem_A<ElementA, GmemLayoutATag, ElementB, GmemLayoutBTag>()>
> {
  using ElementAMma = cute::conditional_t<cute::is_same_v<ElementA, float>, tfloat32_t, ElementA>;
  using ElementBMma = cute::conditional_t<cute::is_same_v<ElementB, float>, tfloat32_t, ElementB>;
  // ...
};
```

分派和内部构造的过程可以拆成以下几步：

1. 用户传入 KernelScheduleType = KernelTma，SFINAE 条件 is_same_v<KernelScheduleType, KernelTma> 让它命中这份特化。如果换成 KernelTmaWarpSpecialized，就会命中前面 209 行或 524 行附近的另一份特化，生成 sm90_mma_tma_gmma_ss_warpspecialized.hpp 里的 mainloop。
2. fp32 输入被映射成 tfloat32_t（ElementAMma/ElementBMma），因为 WGMMA 的 TF32 指令只支持 tf32。
3. 由元素类型和 gmem 布局推出 WGMMA 的 major 模式（GmmaMajorA/GmmaMajorB），再用 GMMA::ss_op_selector<...> 选出具体的 TiledMma。
4. 用 sm90_cluster_shape_to_tma_atom 生成 GmemTiledCopyA/B（即 TMA copy 原子），用 ss_smem_selector 生成 smem 布局原子 SmemLayoutAtomA/B。
5. 由 compute_stage_count_or_override 按 smem 容量推出流水线级数 PipelineStages，组装出 DispatchPolicy = MainloopSm90TmaGmma<PipelineStages, ClusterShape_MNK>。
6. 最后把这些类型全部塞进 CollectiveOp = CollectiveMma<DispatchPolicy, TileShape_MNK, ...>，这就是 3.1 里 CollectiveMainloop 拿到的真实类型。

epilogue 的分派在 include/cutlass/epilogue/collective/builders/sm90_builder.inl 第 466 行附近。当 Schedule = NoSmemWarpSpecialized 时，它生成

```cpp
using CollectiveOp = Sm90TmaWarpSpecializedAdapter<
    DefaultEpilogue<ElementC_, TagToStrideC_t<GmemLayoutTagC>,
                    TagToStrideC_t<GmemLayoutTagD>, ThreadOp, EpilogueDefault>>;
```

Sm90TmaWarpSpecializedAdapter（include/cutlass/epilogue/collective/detail.hpp 第 269 行）本身几乎是个空壳：它把 GmemTiledCopyC/D 都设成 void，is_producer_load_needed() 返回 false，TMA 描述符相关的方法全是空操作，真正的读写循环在基类 DefaultEpilogue::operator() 里。名字里带 TMA 只是为了和其它 epilogue 共用同一套 kernel 接口，这份 KernelTma 的 epilogue 实际不使用 TMA。

### 3.4 手动组装 collective（不经 builder）

CollectiveBuilder 只是把一堆类型推导帮你做完。如果你想控制每一个类型参数，可以跳过 builder，直接实例化 CollectiveMma 和 epilogue。真正需要的类型就是 3.3 里 builder 推出来的那些，照着填即可：

```cpp
#include "cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"

using namespace cute;

// --- mainloop 的类型参数 ---
using ElementA = half_t;
using ElementB = half_t;
using ElementAccumulator = float;
using TileShape    = Shape<_128, _128, _64>;
using ClusterShape = Shape<_2, _1, _1>;

using TiledMma = decltype(make_tiled_mma(
    GMMA::ss_op_selector<ElementA, ElementB, ElementAccumulator, TileShape>()));

using GmemTiledCopyA = decltype(detail::sm90_cluster_shape_to_tma_atom(shape<1>(ClusterShape{})));
using GmemTiledCopyB = decltype(detail::sm90_cluster_shape_to_tma_atom(shape<0>(ClusterShape{})));

using SmemLayoutAtomA = decltype(detail::ss_smem_selector<
    GMMA::Major::K, ElementA, decltype(get<0>(TileShape{})), decltype(get<2>(TileShape{}))>());
using SmemLayoutAtomB = decltype(detail::ss_smem_selector<
    GMMA::Major::K, ElementB, decltype(get<1>(TileShape{})), decltype(get<2>(TileShape{}))>());

static constexpr int Stages = 4;  // 自行决定流水线级数
using DispatchPolicy = cutlass::gemm::MainloopSm90TmaGmma<Stages, ClusterShape>;

// --- 直接实例化 CollectiveMma ---
using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
    DispatchPolicy,
    TileShape,
    ElementA, cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor>,
    ElementB, cutlass::gemm::TagToStrideB_t<cutlass::layout::ColumnMajor>,
    TiledMma,
    GmemTiledCopyA, SmemLayoutAtomA, void, cute::identity,
    GmemTiledCopyB, SmemLayoutAtomB, void, cute::identity
>;

// --- 直接实例化 epilogue ---
using ThreadOp = cutlass::epilogue::thread::LinearCombination<
    float, 1, float, float,
    cutlass::epilogue::thread::ScaleType::Default,
    cutlass::FloatRoundStyle::round_to_nearest, float>;

using CollectiveEpilogue = cutlass::epilogue::collective::detail::Sm90TmaWarpSpecializedAdapter<
    cutlass::epilogue::collective::DefaultEpilogue<
        float,
        cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>,
        cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>,
        ThreadOp,
        cutlass::gemm::EpilogueDefault>>;
```

手动组装时要注意两点。CollectiveMma 的 SmemCopyAtomA/B 必须是 void，因为 SS 版 mainloop 的 WGMMA 直接从 smem 取数，不需要额外的 copy atom；DispatchPolicy 必须用 MainloopSm90TmaGmma（不是 MainloopSm90TmaGmmaWarpSpecialized），否则 kernel 层 SFINAE 会选中 warp 特化版本，和我们要分析的非特化路径对不上。用 builder 时这些推导它都替你做了，这也是推荐用 builder 的原因。

---

## 4. Kernel 层代码解析

本章所有代码都来自 [include/cutlass/gemm/kernel/sm90_gemm_tma.hpp](https://github.com/NVIDIA/cutlass/blob/v4.5.0/include/cutlass/gemm/kernel/sm90_gemm_tma.hpp)。

### 4.0 kernel 模版分发

kernel 层只写了一个主模板 GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, TileScheduler, SFINAE>，真正的实现散在多个文件里。一个 KernelTma 算子从用户代码到 kernel 的完整分派链路如下：

1. 用户写下 CollectiveBuilder<...>::CollectiveOp 得到 CollectiveMainloop，它实际是 CollectiveMma<MainloopSm90TmaGmma<...>, ...>。同理得到 CollectiveEpilogue（Sm90TmaWarpSpecializedAdapter<DefaultEpilogue<...>>）。
2. 用户把它俩连同 ProblemShape 和 void 一起塞进 GemmUniversal：GemmUniversal<Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue, void>。
3. kernel 头文件 include/cutlass/gemm/kernel/gemm_universal_decl.h 声明了主模板，sm90_gemm_tma.hpp 第 61 行给出一个偏特化，第五个参数是 SFINAE：is_base_of_v<KernelTma, CollectiveMainloop::DispatchPolicy::Schedule>。因为 3.3 里 DispatchPolicy = MainloopSm90TmaGmma<...> 的 Schedule 正是 KernelTma，所以命中这一份。
4. TileScheduler 参数传的是 void，在 kernel 第 104 行的 static_assert 里被限定只能是 void 或 PersistentScheduler，随后第 107 行交给 detail::TileSchedulerSelector。TileSchedulerSelector（include/cutlass/gemm/kernel/tile_scheduler.hpp 第 86 行）对 void 有专门特化，把它映射成 PersistentTileSchedulerSm90。
5. PersistentTileSchedulerSm90 定义在 include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp 第 40 行，继承自 StaticPersistentTileScheduler（include/cutlass/gemm/kernel/static_tile_scheduler.hpp 第 48 行）。grid 形状的计算方法来自这条继承链，参数结构体 PersistentTileSchedulerSm90Params 在 include/cutlass/gemm/kernel/tile_scheduler_params.h 第 87 行。

于是 kernel 里的三个 using 就分别指向三份真实实现：using CollectiveMainloop = CollectiveMainloop_（第 78 行）、using CollectiveEpilogue = CollectiveEpilogue_（第 94 行）、using TileScheduler = TileSchedulerSelector<...>::Scheduler（第 107 行）。后面 4.4、4.5、4.6 提取的类型，全部来自这三个真实类型。

### 4.1 文件头与 include

代码位于 sm90_gemm_tma.hpp 第 31–47 行。

```cpp
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cutlass/arch/mma_sm90.h"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal_decl.h"
#include "cutlass/gemm/kernel/sm90_tile_scheduler.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/trace.h"
#include "cutlass/arch/grid_dependency_control.h"
#include "cute/tensor.hpp"
```

- cutlass/arch/mma_sm90.h：SM90 的 WGMMA 指令接口
- cute/arch/cluster_sm90.hpp：Cluster 相关的硬件原语
- cutlass/arch/grid_dependency_control.h：GDC（Grid Dependency Control）优化
- cutlass/gemm/kernel/gemm_universal_decl.h：GemmUniversal 的前向声明

### 4.2 模板定义与 SFINAE 约束

代码位于 sm90_gemm_tma.hpp 第 61–69 行。

```cpp
namespace cutlass::gemm::kernel {

template <
  class ProblemShape_,
  class CollectiveMainloop_,
  class CollectiveEpilogue_,
  class TileScheduler_
>
class GemmUniversal<
  ProblemShape_,
  CollectiveMainloop_,
  CollectiveEpilogue_,
  TileScheduler_,
  cute::enable_if_t<cute::is_base_of_v<
      KernelTma,
      typename CollectiveMainloop_::DispatchPolicy::Schedule
  >>
>
```

关键理解点：

1. GemmUniversal 是一个主模板，这里是对它的一个偏特化。
2. 第五个模板参数是 SFINAE 条件：检查 CollectiveMainloop 的 DispatchPolicy::Schedule 是否继承自 KernelTma。
3. 只有当用户选择了 KernelTma 调度策略时，才会选中这个特化版本。
4. KernelTmaWarpSpecialized 等虽然也继承自 KernelTma，但由于更特化的 SFINAE 条件存在，它们不会匹配到这个版本（SFINAE 会选择最匹配的）。

### 4.3 类型别名

代码位于 sm90_gemm_tma.hpp 第 72–79 行。

```cpp
public:
  using ProblemShape = ProblemShape_;
  static_assert(cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4,
    "ProblemShape{} should be <M,N,K> or <M,N,K,L>");
  static constexpr bool IsGdcEnabled = false;
```

- ProblemShape 的 rank 必须是 3（MNK）或 4（MNKL）。
- IsGdcEnabled = false：这个 kernel 不使用 GDC，因为它是非持久化的，每个 CTA 只处理一个 tile。

### 4.4 从 CollectiveMainloop 提取的类型

代码位于 sm90_gemm_tma.hpp 第 78–91 行。

```cpp
  using CollectiveMainloop = CollectiveMainloop_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma  = typename CollectiveMainloop::TiledMma;
  using ArchTag   = typename CollectiveMainloop::ArchTag;
  using ElementA  = typename CollectiveMainloop::ElementA;
  using StrideA   = typename CollectiveMainloop::StrideA;
  using ElementB  = typename CollectiveMainloop::ElementB;
  using StrideB   = typename CollectiveMainloop::StrideB;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;
  static_assert(ArchTag::kMinComputeCapability >= 90);
```

这些类型全部从 CollectiveMainloop 中导出：
- TileShape：tile 的形状 (BLK_M, BLK_N, BLK_K)，编译期常量
- TiledMma：WGMMA 的 tiled 描述，定义了如何将 MMA 切分到线程上
- ArchTag：架构标签，必须是 SM90+
- ElementA/B：矩阵 A 和 B 的元素类型
- StrideA/B：A 和 B 的步幅布局（rank-3，含 L/batch 维度）
- ClusterShape：集群形状
- MainloopArguments/Params：主机端参数和设备端参数的类型

### 4.5 从 CollectiveEpilogue 提取的类型

代码位于 sm90_gemm_tma.hpp 第 93–102 行。

```cpp
  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC  = typename CollectiveEpilogue::StrideC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD  = typename CollectiveEpilogue::StrideD;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;
  static_assert(cute::is_same_v<ElementAccumulator, typename CollectiveEpilogue::ElementAccumulator>,
    "Mainloop and epilogue do not agree on accumulator value type.");
```

从 epilogue 提取 C/D 矩阵的类型和步幅信息。static_assert 确保 mainloop 和 epilogue 的累加器类型一致。

### 4.6 TileScheduler

代码位于 sm90_gemm_tma.hpp 第 104–109 行。

```cpp
  static_assert(cute::is_void_v<TileScheduler_> or
      cute::is_same_v<TileScheduler_, PersistentScheduler>,
    "TMA kernel does not support specializing the tile scheduler.");
  using TileSchedulerTag = TileScheduler_;
  using TileScheduler = typename detail::TileSchedulerSelector<
    TileSchedulerTag, ArchTag, TileShape, ClusterShape>::Scheduler;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
```

- 这个 kernel 是非持久化的：每个 CTA 只处理一个 tile。
- TileScheduler_ 通常是 void，会先命中 sm90 的 default scheduler，在这里选择具体的 PersistentTileSchedulerSm90。
- 不支持 StreamKScheduler 等高级调度器。

### 4.7 共享内存设计

代码位于 sm90_gemm_tma.hpp 第 111–117 行。

```cpp
  static constexpr int SharedStorageSize = static_cast<int>(cute::max(
      sizeof(typename CollectiveMainloop::SharedStorage),
      sizeof(typename CollectiveEpilogue::SharedStorage)));

  static constexpr uint32_t MaxThreadsPerBlock = CollectiveMainloop::ThreadCount;

  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
```

关键点：
- SharedStorageSize：取 mainloop 和 epilogue 共享内存大小的最大值，因为它们复用同一块共享内存（mainloop 完成后才进入 epilogue）。
- MaxThreadsPerBlock：来自 CollectiveMainloop::ThreadCount，对于 KernelTma，这是 CUTE_STATIC_V(size(TiledMma{})) = 128（4 个 warp = 1 个 warp group）。
- MinBlocksPerMultiprocessor = 1：每个 SM 至少跑 1 个 CTA。

与 WarpSpecialized kernel 不同，这里 SharedStorage 没有定义 SharedStorage 结构体，因为 mainloop 和 epilogue 各自管理自己的共享内存，kernel 只需要分配 SharedStorageSize 大小的 char* 缓冲区。

### 4.8 Arguments 结构体（主机端参数）

代码位于 sm90_gemm_tma.hpp 第 120–128 行。

```cpp
  struct Arguments {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
  };
```

用户在主机端构造的参数：
- mode：GEMM 模式（kGemm, kBatched 等）
- problem_shape：矩阵维度 (M, N, K) 或 (M, N, K, L)
- mainloop：包含 A/B 指针、步幅等
- epilogue：包含 C/D 指针、步幅、alpha/beta 等
- hw_info：硬件信息（SM 数量等）

### 4.9 Params 结构体（设备端参数）

代码位于 sm90_gemm_tma.hpp 第 130–135 行。

```cpp
  struct Params {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
  };
```

Params 是从 Arguments 转换来的设备端参数。它比 Arguments 少了 hw_info 和 scheduler，这两个字段只在 host 端用于计算 grid 形状。

### 4.10 to_underlying_arguments（参数转换）

代码位于 sm90_gemm_tma.hpp 第 144–158 行。

```cpp
  static Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    (void) workspace;
    auto problem_shape = args.problem_shape;
    if constexpr (detail::Has_SwapAB_v<CollectiveMainloop>) {
      // swap M/N
      get<0>(problem_shape) = get<1>(args.problem_shape);
      get<1>(problem_shape) = get<0>(args.problem_shape);
    }
    return {
      args.mode,
      problem_shape,
      CollectiveMainloop::to_underlying_arguments(args.problem_shape, args.mainloop, workspace),
      CollectiveEpilogue::to_underlying_arguments(args.problem_shape, args.epilogue, workspace)
    };
  }
```

这段做两件事：如果 mainloop 支持 SwapAB（混合精度里把 M 和 N 对调的场景），交换 problem shape 的 M、N；然后把 A、B、C、D 的裸指针和步幅分别交给 mainloop 和 epilogue 的 to_underlying_arguments，拼成一个 Params。kernel 层本身不碰 TMA 描述符，描述符是在 CollectiveMainloop::to_underlying_arguments 里造的。

#### 4.10.1 mainloop 的 to_underlying_arguments

代码位于 sm90_mma_tma_gmma_ss.hpp 第 194–217 行。

```cpp
  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args, void* workspace) {
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    auto [M,N,K,L] = problem_shape_MNKL;

    auto ptr_A = reinterpret_cast<InternalElementA const*>(args.ptr_A);
    auto ptr_B = reinterpret_cast<InternalElementB const*>(args.ptr_B);

    Tensor tensor_a = make_tensor(ptr_A, make_layout(make_shape(M,K,L), args.dA));
    Tensor tensor_b = make_tensor(ptr_B, make_layout(make_shape(N,K,L), args.dB));
    typename Params::TMA_A tma_load_a = make_tma_copy(
        GmemTiledCopyA{}, tensor_a, SmemLayoutA{}(_,_,cute::Int<0>{}),
        make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})),
        size<1>(ClusterShape{}));  // mcast along N mode for this M load, if any
    typename Params::TMA_B tma_load_b = make_tma_copy(
        GmemTiledCopyB{}, tensor_b, SmemLayoutB{}(_,_,cute::Int<0>{}),
        make_shape(shape<1>(TileShape{}), shape<2>(TileShape{})),
        size<0>(ClusterShape{}));  // mcast along M mode for this N load, if any
    return { tma_load_a, tma_load_b };
  }
```

这里先把 problem shape 补到 rank-4，拿到 M,N,K,L；再用 A、B 的裸指针和步幅构造出全局内存的 CuTe tensor tensor_a (M,K,L)、tensor_b (N,K,L)；最后对每个 tensor 调用 make_tma_copy，得到一个 TMA_A 对象和 TMA_B 对象。TMA_A 内部持有的就是一个 cute::TmaDescriptor，它是 128 字节的硬件描述符。

#### 4.10.2 epilogue 的 to_underlying_arguments

这份 KernelTma 的 epilogue 是 Sm90TmaWarpSpecializedAdapter<DefaultEpilogue<...>>，它的 to_underlying_arguments 继承自 DefaultEpilogue（default_epilogue.hpp 第 112 行），直接把 Arguments 原样返回。原因和 3.3 说的一致：非 warp 特化的 epilogue 走逐元素 global_load/global_store，不用 TMA，所以这里不存在 epilogue 描述符。warp 特化版本则会为 C、D 各造一个描述符。

### 4.11 其他静态方法

代码位于 sm90_gemm_tma.hpp 第 161–184 行。

```cpp
  static bool
  can_implement(Arguments const& args) {
    bool implementable = (args.mode == GemmUniversalMode::kGemm) or
        (args.mode == GemmUniversalMode::kBatched && cute::rank(ProblemShape{}) == 4);
    // ...
    implementable &= CollectiveMainloop::can_implement(args.problem_shape, args.mainloop);
    implementable &= CollectiveEpilogue::can_implement(args.problem_shape, args.epilogue);
    implementable &= TileScheduler::can_implement(args.scheduler, args.hw_info);
    return implementable;
  }

  static size_t
  get_workspace_size(Arguments const& args) {
    return 0;  // 非 persistent kernel 不需要 workspace
  }

  static cutlass::Status
  initialize_workspace(Arguments const& args, void* workspace = nullptr, ...) {
    return Status::kSuccess;  // 不需要初始化
  }
```

- can_implement：支持 kGemm 和 kBatched（需 rank-4 problem shape），再依次向下问 mainloop、epilogue、scheduler 各自能不能实现。mainloop 那一层会检查 A、B 的指针和步幅是否满足 128-bit TMA 对齐。
- get_workspace_size：返回 0，这个 kernel 不需要 workspace。
- initialize_workspace：空操作。

### 4.12 Grid/Block 形状计算

代码位于 sm90_gemm_tma.hpp 第 188–199 行。

```cpp
  static dim3
  get_grid_shape(Params const& params) {
    auto cluster_shape = ClusterShape{};
    auto tile_shape = TileShape{};
    auto problem_shape_MNKL = append<4>(params.problem_shape, Int<1>{});
    return TileScheduler::get_tiled_cta_shape_mnl(
        problem_shape_MNKL, tile_shape, cluster_shape);
  }

  static dim3
  get_block_shape() {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }
```

get_block_shape 直接返回 (128, 1, 1)。get_grid_shape 看似只调了一次 get_tiled_cta_shape_mnl，其实这一行会穿过 TileScheduler 的继承链和参数结构体，分几层才算到最终的 grid 维度。完整调用链如下。

1. 入口在 device 级适配器。run()（include/cutlass/gemm/device/gemm_universal_adapter.h 第 381 行）先取 block = GemmKernel::get_block_shape()，再 grid = get_grid_shape(params)（第 266 行转调 GemmKernel::get_grid_shape）。所以真正算 grid 的是 kernel 的这个静态方法。
2. kernel 的 get_grid_shape 把 problem shape 补成 rank-4，连同 TileShape、ClusterShape 一起传给 TileScheduler::get_tiled_cta_shape_mnl。这里 TileScheduler 不是模板参数 void，而是它在 4.6 被 TileSchedulerSelector 解析出来的真实类型 PersistentTileSchedulerSm90。
3. PersistentTileSchedulerSm90（sm90_tile_scheduler.hpp 第 40 行）没有自己的 get_tiled_cta_shape_mnl，继承自 StaticPersistentTileScheduler。StaticPersistentTileScheduler::get_tiled_cta_shape_mnl（static_tile_scheduler.hpp 第 251 行）按 tile 大小算每维需要多少个 CTA：

   ```cpp
   auto cta_m = cute::size(cute::ceil_div(cute::shape<0>(problem_shape_mnkl), cute::shape<0>(cta_shape)));
   auto cta_n = cute::size(cute::ceil_div(cute::shape<1>(problem_shape_mnkl), cute::shape<1>(cta_shape)));
   return Params::get_tiled_cta_shape_mnl(to_gemm_coord(problem_shape_mnkl),
                                          to_gemm_coord(cluster_shape), cta_m, cta_n);
   ```

   即 cta_m = ceil(M / BLK_M)、cta_n = ceil(N / BLK_N)。
4. 这两个 tile 数被交给 Params::get_tiled_cta_shape_mnl，Params 是 PersistentTileSchedulerSm90Params（tile_scheduler_params.h 第 87 行）。它先把 tile 数向上取整到 cluster 的整数倍（cluster 必须成块发射），也就是 problem_blocks_m = round_up(cta_m, cluster_m)、problem_blocks_n = round_up(cta_n, cluster_n)，再返回 dim3(problem_blocks_m, problem_blocks_n, L)。
5. 注意这条路径只算出“逻辑上需要多少 CTA”，并乘以 cluster 对齐，它不是真正发射的 physical grid。真正的 physical grid 由 persistent 调度器在 PersistentTileSchedulerSm90Params::get_grid_shape（同文件第 184/212 行）里另算：它按 sm_count、max_active_clusters、raster swizzle 把逻辑 tile 数裁到实际能并发的簇数，再乘上 cluster 维度。但这份 KernelTma 是非 persistent 的（IsDynamicPersistent = false），kernel 第 188 行只调了 get_tiled_cta_shape_mnl 拿逻辑尺寸，run() 拿它直接当 grid 发射，每个 CTA 只处理一个 tile。

整条链是：gemm_universal_adapter.h 的 run() → kernel get_grid_shape → PersistentTileSchedulerSm90（继承 StaticPersistentTileScheduler）get_tiled_cta_shape_mnl → PersistentTileSchedulerSm90Params::get_tiled_cta_shape_mnl。

### 4.13 operator() 核心执行逻辑

整个 operator() 位于 sm90_gemm_tma.hpp 第 203–305 行，下面按功能拆成若干段来看。

#### 4.13.1 架构检查

```cpp
  CUTLASS_DEVICE
  void
  operator()(Params const& params, char* smem_buf) {
    using namespace cute;
    using X = Underscore;

#if ! defined(__CUDA_ARCH_FEAT_SM90_ALL)
    CUTE_INVALID_CONTROL_PATH("ERROR : Arch conditional MMA instruction used without targeting sm90a...");
#else
```

- CUTLASS_DEVICE 宏展开为 `__device__`
- smem_buf：指向共享内存的指针
- WGMMA 指令需要 SM90a，如果编译时没有指定 -arch sm90a，这里会报错

#### 4.13.2 静态断言

```cpp
    static_assert(cute::rank(StrideA{}) == 3, "StrideA must be rank-3: [M, K, L]...");
    static_assert(cute::rank(StrideB{}) == 3, "StrideB must be rank-3: [N, K, L]...");
    static_assert(cute::rank(StrideC{}) == 3, "StrideC must be rank-3: [M, N, L]...");
    static_assert(cute::rank(StrideD{}) == 3, "StrideD must be rank-3: [M, N, L]...");
```

所有 stride 必须是 rank-3（含 L/batch 维度）。如果不用 batch，L stride 设为 Int<0>。

#### 4.13.3 线程索引计算

```cpp
    int thread_idx = int(threadIdx.x);
    int warp_idx   = canonical_warp_idx_sync();
    int lane_predicate = cute::elect_one_sync();
    uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
```

逐行解释：
- thread_idx：线程在 CTA 中的索引（0-127）
- warp_idx：warp 在 CTA 中的索引（0-3，共 4 个 warp）
- lane_predicate：elect_one_sync() 返回 1 如果当前线程是 warp 中的 lane 0，否则 0。用于确保只有 1 个线程发 TMA 指令
- block_rank_in_cluster：当前 CTA 在 cluster 中的排名

#### 4.13.4 TMA 描述符预取

```cpp
    // Issue Tma Descriptor Prefetch from a single thread
    if ((warp_idx == 0) && lane_predicate) {
      CollectiveMainloop::prefetch_tma_descriptors(params.mainloop);
    }
```

TMA 描述符存在全局内存中。这一步从 warp 0 的 lane 0 预取描述符到 L2 缓存，使得后续的 TMA 指令可以快速访问。只用 1 个线程发是因为没必要多个线程重复做。

#### 4.13.5 Problem Shape 处理

```cpp
    auto problem_shape_MNKL = append<4>(params.problem_shape, Int<1>{});
    auto M = get<0>(problem_shape_MNKL);
    auto N = get<1>(problem_shape_MNKL);
    auto K = get<2>(problem_shape_MNKL);
    auto L = get<3>(problem_shape_MNKL);
```

如果 problem shape 是 3 维的（MNK），补 1 使其变成 4 维（MNKL）。

#### 4.13.6 TMA Tensor 构建

```cpp
    Tensor mA_mkl = params.mainloop.tma_load_a.get_tma_tensor(make_shape(M,K,L));  // (m,k,l)
    Tensor mB_nkl = params.mainloop.tma_load_b.get_tma_tensor(make_shape(N,K,L));  // (n,k,l)
```

从 TMA descriptor 获取全局内存张量的逻辑表示。TMA descriptor 已经编码了物理布局信息。

#### 4.13.7 Tile 切分

```cpp
    auto blk_shape = TileShape{};   // (BLK_M, BLK_N, BLK_K)
    auto blk_coord = make_coord(_,_,_);  // (m,n,k) -- defer the slice

    Tensor gA_mkl = local_tile(mA_mkl, blk_shape, blk_coord, Step<_1, X,_1>{});  // (BLK_M,BLK_K,m,k,l)
    Tensor gB_nkl = local_tile(mB_nkl, blk_shape, blk_coord, Step< X,_1,_1>{});  // (BLK_N,BLK_K,n,k,l)
```

local_tile 将全局张量切分成 tile 的网格：
- Step<_1, X, _1> 表示 M 维和 K 维被 tile，N 维不 tile（对 A 矩阵，因为 A 没有 N 维）
- Step<X, _1, _1> 表示 N 维和 K 维被 tile，M 维不 tile（对 B 矩阵）
- X 表示该维度不参与 tile 切分

结果：
- gA_mkl：形状 (BLK_M, BLK_K, m_tiles, k_tiles, l)
- gB_nkl：形状 (BLK_N, BLK_K, n_tiles, k_tiles, l)

#### 4.13.8 Tile 坐标计算

```cpp
    auto m_coord = idx2crd(int(blockIdx.x), shape<2>(gA_mkl));
    auto n_coord = idx2crd(int(blockIdx.y), shape<2>(gB_nkl));
    auto l_coord = idx2crd(int(blockIdx.z), shape<4>(gB_nkl));
    auto output_tile_coord = make_coord(m_coord, n_coord, _, l_coord);
```

从 blockIdx 获取当前 CTA 负责的 tile 坐标：
- blockIdx.x → M 维 tile 索引
- blockIdx.y → N 维 tile 索引
- blockIdx.z → L 维（batch）索引

#### 4.13.9 切片获取当前 Tile 数据

```cpp
    Tensor gA = gA_mkl(_,_,m_coord,_,l_coord);  // (BLK_M, BLK_K, k)
    Tensor gB = gB_nkl(_,_,n_coord,_,l_coord);  // (BLK_N, BLK_K, k)
```

用 m_coord、n_coord、l_coord 切片，得到当前 CTA 负责的 tile 数据。

#### 4.13.10 累加器和 K 迭代器

```cpp
    TiledMma tiled_mma;
    Tensor accumulators = partition_fragment_C(tiled_mma, take<0,2>(blk_shape));  // (MMA,MMA_M,MMA_N)

    auto k_tile_iter  = cute::make_coord_iterator(shape<2>(gA));
    auto k_tile_count = size<2>(gA);
```

- tiled_mma：WGMMA 的 tiled MMA 对象
- accumulators：为每个线程分配 WGMMA 结果寄存器
- k_tile_iter：K 维 tile 迭代器
- k_tile_count：K 维 tile 总数

#### 4.13.11 等待依赖 Grid

```cpp
    cutlass::arch::wait_on_dependent_grids();
```

即使 IsGdcEnabled = false，这个调用仍然是安全的中断点。

#### 4.13.12 执行 Mainloop

```cpp
    CollectiveMainloop collective_mma;
    collective_mma(
      gA, params.mainloop.tma_load_a,
      gB, params.mainloop.tma_load_b,
      accumulators,
      k_tile_iter, k_tile_count,
      thread_idx,
      block_rank_in_cluster,
      smem_buf,
      params.mainloop
    );
```

这是与 WarpSpecialized kernel 的最大区别。

在 sm90_gemm_tma 中，mainloop 是通过调用 collective_mma.operator() 一次性完成的。这个函数内部会：
1. 初始化 pipeline
2. Warp 0 lane 0 发出 prologue TMA 加载（预取多个 stage）
3. 所有线程执行 prologue WGMMA
4. 进入主循环：TMA 加载和 WGMMA 交替进行
5. 等待所有 WGMMA 完成

这里没有 Producer/Consumer 的分离，同一个 warp group 既是 TMA 的 producer 又是 WGMMA 的 consumer。

#### 4.13.13 计算 Residue 边界处理

```cpp
    constexpr int BLK_M_RANK = cute::rank<0>(blk_shape);
    auto m_max_coord = unwrap(cute::transform(make_seq<BLK_M_RANK>{}, [&](auto i) {
        return get<i>(M) - get<0,i>(blk_shape) * get<i>(m_coord);
    }));

    constexpr int BLK_N_RANK = cute::rank<1>(blk_shape);
    auto n_max_coord = unwrap(cute::transform(make_seq<BLK_N_RANK>{}, [&](auto i) {
        return get<i>(N) - get<1,i>(blk_shape) * get<i>(n_coord);
    }));
    auto residue_mnk = make_tuple(m_max_coord, n_max_coord, Int<0>{});
```

计算当前 tile 在 M 和 N 维度上的剩余量（residue），用于处理边界 tile。例如 M=200，BLK_M=128，m_coord=1，则 m_max_coord = 200 - 128*1 = 72。

#### 4.13.14 执行 Epilogue

```cpp
    CollectiveEpilogue epilogue{params.epilogue};
    epilogue(
      problem_shape_MNKL,
      blk_shape,
      output_tile_coord,
      accumulators,
      tiled_mma,
      residue_mnk,
      thread_idx,
      smem_buf
    );
```

这份非 warp 特化的 epilogue 最终落到 DefaultEpilogue::operator()（default_epilogue.hpp 第 163 行），它不走 TMA，而是每个线程直接读写 C、D。按行看它做了这些事：

1. 用 params.ptr_C/ptr_D 和步幅构造完整的 C、D 全局 tensor，local_tile 切到当前 CTA 的 (BLK_M, BLK_N) tile，再用 m_coord/n_coord/l_coord 切片，得到 gC、gD。
2. 用 tiled_mma.get_thread_slice(thread_idx) 把 gC、gD 按累加器同样的方式切到每个线程，得到 tCgC、tCgD，形状 (VEC, THR_M, THR_N)，保证和 accumulators 逐元素对应。
3. 用 identity tensor 算出每个元素相对 problem 边界的 residue，作为越界谓词（pred），处理边界 tile。
4. 逐元素循环：需要 C 时用 arch::global_load 读 fragC，调用 epilogue_op(accum, fragC) 算 `alpha*AB + beta*C`，再用 arch::global_store 写回 D；不需要 C 时跳过 load，直接 epilogue_op(accum) 后 store。

mainloop 和 epilogue 复用同一块 smem_buf，但这份 epilogue 的 SharedStorage 是空的（default_epilogue.hpp 第 89 行），所以实际上它不占 smem，smem_buf 对它无用，kernel 里的 SharedStorageSize 由 mainloop 的共享内存决定。

### 4.14 Epilogue 的两层抽象与 EVT

CUTLASS 的 epilogue 分成两层。

第一层是 collective epilogue，也就是 CollectiveEpilogue 这个类型，它负责“怎么把累加器 tile 对应到全局内存的 C、D 坐标，怎么切分到每个线程，怎么处理边界”。这一层在 DefaultEpilogue 里实现，就是 4.13.14 看到的线程切片和 residue 谓词那套。

第二层是逐元素算子，也就是 4.13.14 循环里调用的 epilogue_op。它只负责“拿到一个累加器值（和可选的 C 值），算出要写出的 D 值”，是一个纯粹的标量函数，不关心坐标、切分、边界。上面这个 KernelTma 用的算子就是 LinearCombination（epilogue/thread/linear_combination.h），计算 D = alpha * accum + beta * C。collective 层和标量算子层之间靠 Params::thread 传 alpha、beta 等参数，算子用这些参数构造出 epilogue_op。

把第二层单独抽出来，是为了让“临时量融合”可以定制。最简单的 LinearCombination 只做 `alpha*AB + beta*C`，但实际算子常常还要加 bias、加激活（ReLU、GELU）、做逐行缩放等。CUTLASS 把这套可组合的逐元素运算统一成 Epilogue Visitor Tree（EVT，epilogue/fusion/）。EVT 把每种运算做成一个节点（fusion::LinearCombination、fusion::LinCombEltAct、fusion::LinCombPerRowBiasEltAct 等，见 epilogue/fusion/operations.hpp），再把节点拼成一棵树，collective 层遍历这棵树对每个元素求值。EVT 节点比单个 LinearCombination 灵活得多，代价是要多带一套 FusionCallbacks，并且通常和 TMA 存储、warp 特化绑定。

这份非 warp 特化的 KernelTma 走的是最朴素的那条路。它的 Schedule = NoSmemWarpSpecialized 在 epilogue/collective/builders/sm90_builder.inl 第 466 行匹配到 Sm90TmaWarpSpecializedAdapter<DefaultEpilogue<..., LinearCombination, ...>>，也就是说它固定用 LinearCombination 作为逐元素算子，collective 层是 DefaultEpilogue，没有 EVT，也没有 TMA 存储。想要 bias、激活这些融合能力，就要换到 KernelTmaWarpSpecialized 系列的调度策略，那里才会启用 EVT。所以在看后续 warp 特化算子时，epilogue 部分会明显比这里复杂——多了 EVT 的树遍历和 TMA 的 smem 暂存。这里的 DefaultEpilogue + LinearCombination 是理解那套复杂 epilogue 的起点。

---

## 5. CollectiveMainloop 详解

CollectiveMainloop 的实现在 sm90_mma_tma_gmma_ss.hpp 中（SS = Smem-Smem，A 和 B 都从 smem 读取）。

### 5.1 模板参数与类型定义

```cpp
template <
  int Stages,              // 流水线级数
  class ClusterShape,      // 集群形状
  class PipelineAsyncMmaStages, // 允许在途的 MMA 数
  class TileShape_,        // Tile 形状
  class ElementA_, class StrideA_,
  class ElementB_, class StrideB_,
  class TiledMma_,         // WGMMA tiled 描述
  class GmemTiledCopyA_,   // A 的 TMA copy 原子
  class SmemLayoutAtomA_,  // A 的 smem 布局原子
  class SmemCopyAtomA_,    // SM90 中为 void
  class TransformA_,       // A 的变换（通常为 identity）
  class GmemTiledCopyB_, class SmemLayoutAtomB_, class SmemCopyAtomB_, class TransformB_
>
struct CollectiveMma<MainloopSm90TmaGmma<Stages, ClusterShape, PipelineAsyncMmaStages>, ...>
```

核心类型：
```cpp
  using MainloopPipeline = cutlass::PipelineTmaAsync<DispatchPolicy::Stages>;
  using PipelineState = cutlass::PipelineState<DispatchPolicy::Stages>;
  static constexpr int ThreadCount = CUTE_STATIC_V(size(TiledMma{}));  // 128
```

- MainloopPipeline 就是 `PipelineTmaAsync<Stages>`，基于 TMA 的异步流水线。它的核心是每个 stage 一对 mbarrier（empty/full），producer 靠它等 stage 可写，consumer 靠它等数据到齐，TMA 完成时由硬件自动在 full barrier 上签到
- ThreadCount = 128：这个 kernel 使用 128 个线程，等于 TiledMma 一个 warp group 的线程数
- 模板参数 SmemCopyAtomA/B 在 SS 版里固定是 void：WGMMA 直接从 smem 取数，不需要先把数据搬进寄存器的 copy atom

### 5.2 共享内存布局

```cpp
  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<Stages>{}),
      ...));  // (BLK_M, BLK_K, Stages)
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<Stages>{}),
      ...));  // (BLK_N, BLK_K, Stages)
```

- SmemLayoutA：形状 (BLK_M, BLK_K, Stages)，三维布局，第三维是流水线级数
- SmemLayoutB：形状 (BLK_N, BLK_K, Stages)
- 由 SmemLayoutAtom 平铺而成，atom 里带了 swizzle 模式。WGMMA 和 TMA 的搬运都要求 smem 按特定 swizzle 排布，既满足 TMA 描述符里的 swizzle 约束，也避免同一时刻多个线程读 smem 时落到同一个 bank
- 每个 stage 是独立的一层，第 s 层的布局是 `SmemLayoutA{}(_,_,s)`，TMA 往第 s 层写、WGMMA 从第 s 层读

```cpp
  struct SharedStorage {
    cute::array_aligned<typename TiledMma::ValTypeA, cute::cosize_v<SmemLayoutA>> smem_A;
    cute::array_aligned<typename TiledMma::ValTypeB, cute::cosize_v<SmemLayoutB>> smem_B;
    using PipelineStorage = typename MainloopPipeline::SharedStorage;
    alignas(16) PipelineStorage pipeline_storage;
  };
```

共享内存包含：
- smem_A：A 矩阵的所有 Stages 缓冲区
- smem_B：B 矩阵的所有 Stages 缓冲区
- pipeline_storage：流水线的 barrier 存储

### 5.3 Params 构建与 TMA 描述符

```cpp
  struct Params {
    using TMA_A = decltype(make_tma_copy(
        GmemTiledCopyA{},
        make_tensor(static_cast<InternalElementA const*>(nullptr), ..., StrideA{}),
        SmemLayoutA{}(_,_,0),
        make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})),
        size<1>(ClusterShape{})));  // mcast along N mode
    TMA_A tma_load_a;
    TMA_B tma_load_b;
  };
```

to_underlying_arguments 在 host 端创建 TMA 描述符，kernel 内部只需用坐标进行 TMA 拷贝。

### 5.4 operator() Mainloop 核心逻辑

这是整个 mainloop 的核心函数，所有 128 个线程共同执行。

#### 5.4.1 初始化

```cpp
  CUTLASS_DEVICE void
  operator() (TensorA const& gA, TMA_LOAD_A& tma_load_a,
              TensorB const& gB, TMA_LOAD_B& tma_load_b,
              FrgTensorC& accum, KTileIterator k_tile_iter, int k_tile_count,
              int thread_idx, uint32_t block_rank_in_cluster,
              char* shared_memory, Params const& mainloop_params) {

    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(shared_memory);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_A.data()), SmemLayoutA{});  // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_B.data()), SmemLayoutB{});  // (BLK_N,BLK_K,PIPE)
```

创建共享内存 tensor 视图。

```cpp
    constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
    uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x,
                                     block_rank_in_cluster / cluster_shape_x};
    auto block_tma_a = tma_load_a.get_slice(cluster_local_block_id.y);
    auto block_tma_b = tma_load_b.get_slice(cluster_local_block_id.x);
```

根据 CTA 在 cluster 中的位置获取 TMA slice。

```cpp
    Tensor tAgA = block_tma_a.partition_S(gA);   // (TMA,TMA_M,TMA_K,k)
    Tensor tAsA = block_tma_a.partition_D(sA);   // (TMA,TMA_M,TMA_K,PIPE)
    Tensor tBgB = block_tma_b.partition_S(gB);   // (TMA,TMA_N,TMA_K,k)
    Tensor tBsB = block_tma_b.partition_D(sB);   // (TMA,TMA_N,TMA_K,PIPE)
```

partition_S（Source）和 partition_D（Destination）将张量按 TMA 的 copy pattern 分区。

#### 5.4.2 Pipeline 初始化

```cpp
    constexpr int K_PIPE_MAX = DispatchPolicy::Stages;
    constexpr int K_PIPE_MMAS = DispatchPolicy::PipelineAsyncMmaStages;
    constexpr int K_PIPE_TMAS = K_PIPE_MAX - K_PIPE_MMAS;
```

- K_PIPE_MAX：总流水线级数，也就是 smem 里放了几个 stage 的缓冲
- K_PIPE_MMAS：允许同时在途的 MMA 批次上限。WGMMA 是异步的，可以连续发多批不等结果，这个数控制同时堆着几批没回收
- K_PIPE_TMAS：K_PIPE_MAX - K_PIPE_MMAS，即任意时刻最多有几个 stage 被 TMA 占着写。两者加起来是总缓冲数，等于把缓冲在“正在算的”和“正在装/已装好的”之间做了划分

这几个常量决定了流水线的重叠深度。stage 越多，能容忍的 TMA 延迟越大，但 smem 占用也越大；K_PIPE_MMAS 越大，能堆的异步 MMA 越多，但需要更大的 smem 才能同时喂饱它们。

```cpp
    PipelineParams params;
    params.transaction_bytes = TmaTransactionBytes;
    params.role = MainloopPipeline::ThreadCategory::ProducerConsumer;  // 关键！
    params.is_leader = warp_group_thread_idx == 0;
    params.num_consumers = NumThreadsPerWarpGroup;

    MainloopPipeline pipeline(storage.pipeline_storage, params, ClusterShape{});
```

关键区别在于 role = ProducerConsumer，所有线程既是 producer 又是 consumer。

```cpp
    PipelineState smem_pipe_read;
    PipelineState smem_pipe_release;
    PipelineState smem_pipe_write = cutlass::make_producer_start_state<MainloopPipeline>();
```

三个 pipeline 状态：
- smem_pipe_read：consumer 的读位置，每个 stage 一个状态，初始在 stage 0、phase 0
- smem_pipe_release：consumer 算完后释放哪个 stage，滞后 K_PIPE_MMAS 步
- smem_pipe_write：producer 的写位置，由 make_producer_start_state 初始化

make_producer_start_state 的作用是把 producer 的起始 phase 设成 1（sm90_pipeline.hpp 第 254 行，返回 `{0, /*phase=*/1, 0}`），而 consumer 的 smem_pipe_read 默认 phase 是 0。这个“一正一反”不是随意设的，它对应流水线 barrier 的语义：每个 stage 有一个 empty barrier 和一个 full barrier，phase 在这两个值之间翻转。缓冲区初始是空的，producer 要往 stage 0 写，它需要等的是“empty 信号”。把 producer 的 phase 预置成 1，让第一次 producer_acquire 判断“这个 stage 是否可写”时直接通过——因为空缓冲本来就可写，不该阻塞。如果 producer 也从 phase 0 起步，第一次 acquire 就会误以为要等一轮，白白阻塞一次。consumer 从 phase 0 起步同理，它第一次 consumer_wait 要等的是 full 信号，数据没来时正确阻塞。所以这条初始化就是把“初始全空”这个事实告诉 barrier。

#### 5.4.3 Cluster 同步

```cpp
    if constexpr (size(ClusterShape{}) > 1) {
      cute::cluster_arrive_relaxed();
      cute::cluster_wait();
    } else {
      __syncthreads();
    }
```

确保所有 CTA 的 pipeline 初始化完成。

#### 5.4.4 Prologue TMA 加载

```cpp
    int lane_predicate = cute::elect_one_sync();
    int k_tile_count_tma = k_tile_count;

    if (warp_idx == 0 && lane_predicate == 1) {
      // 计算 multicast mask
      // ...

      // Issue the prologue loads
      int prologue_tma_count = min(K_PIPE_MAX, k_tile_count);
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < prologue_tma_count; ++stage) {
        pipeline.producer_acquire(smem_pipe_write);
        BarrierType* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);

        copy(tma_load_a.with(*tma_barrier, mcast_mask_a), tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,stage));
        copy(tma_load_b.with(*tma_barrier, mcast_mask_b), tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,stage));
        ++k_tile_iter;
        ++smem_pipe_write;
      }
      k_tile_count_tma -= prologue_tma_count;
    }
```

只有 warp 0 的 lane 0 执行 TMA 加载。Prologue 阶段一次性发出 min(K_PIPE_MAX, k_tile_count) 个 TMA 指令，预先把前几个 stage 填满，让主循环一开始就有数据可算。

这里两步操作的用途不同。producer_acquire 是问流水线“这个 stage 现在能不能写”，它会阻塞到该 stage 的上一次使用被 consumer release 掉为止；prologue 阶段所有 stage 都空着，所以直接通过。

producer_get_barrier 拿到的是这个 stage 对应的 mbarrier 对象指针，随后传给 copy(tma_load_a.with(*tma_barrier, ...), ...)。TMA 拷贝是硬件异步的，指令发出后线程立刻往下走。TMA 完成时会自动往 mbarrier 上面累加 transaction 字节数，等累加到约定的总量（params.transaction_bytes），barrier 才翻 phase，consumer 那边的 consumer_wait 才能过。

#### 5.4.5 WGMMA 分区

```cpp
    constexpr int MmaWarpGroups = size(TiledMma{}) / NumThreadsPerWarpGroup;  // 1
    int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / NumThreadsPerWarpGroup, 0);
    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));

    Tensor tCsA = thread_mma.partition_A(sA);   // (MMA,MMA_M,MMA_K,PIPE)
    Tensor tCsB = thread_mma.partition_B(sB);   // (MMA,MMA_N,MMA_K,PIPE)
    Tensor tCrA = thread_mma.make_fragment_A(tCsA);
    Tensor tCrB = thread_mma.make_fragment_B(tCsB);
```

partition_A/B 把整块 smem tensor 按 TiledMma 的线程划分规则切成每个 warp group 负责的 (MMA, MMA_M, MMA_K, PIPE) 视图，make_fragment_A/B 再把它包成 WGMMA 要的 fragment。和普通 MMA 把 A、B 放进寄存器不同，这里 A、B 的 fragment 实际存的是指向 smem 的描述符（descriptor），真正的数据一直留在 smem 里，WGMMA 指令拿着描述符去读，寄存器里只放累加器 accum。这也是 SS 版 kernel 省寄存器、能把 tile 开大的原因。

#### 5.4.6 Prologue WGMMA

```cpp
    __syncthreads();

    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;

    warpgroup_fence_operand(accum);
    // Prologue MMAs
    {
      pipeline.consumer_wait(smem_pipe_read);
      warpgroup_arrive();
      CUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        cute::gemm(tiled_mma, tCrA(_,_,k_block,smem_pipe_read.index()),
                   tCrB(_,_,k_block,smem_pipe_read.index()), accum);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
      }
      warpgroup_commit_batch();
      ++smem_pipe_read;
      --k_tile_count;
    }

    CUTLASS_PRAGMA_UNROLL
    for (int prologue_mma_count = min(K_PIPE_MMAS, k_tile_count) - 1;
        prologue_mma_count > 0; --prologue_mma_count)
    {
      pipeline.consumer_wait(smem_pipe_read);
      warpgroup_arrive();
      cute::gemm(tiled_mma, tCrA(_,_,_,smem_pipe_read.index()),
                 tCrB(_,_,_,smem_pipe_read.index()), accum);
      warpgroup_commit_batch();
      ++smem_pipe_read;
      --k_tile_count;
    }
    warpgroup_fence_operand(accum);
```

第一段处理第一个 K tile，accumulate_ 从 Zero 起步；后面这一小段 prologue 再补发 min(K_PIPE_MMAS, k_tile_count) - 1 个 K tile 的 WGMMA，把在途 MMA 堆到 K_PIPE_MMAS 的量，主循环才进入稳定节奏。

accumulate_ = ScaleOut::Zero 再改成 One 的原因在于 WGMMA 的累加语义。每条 WGMMA 指令对应累加器寄存器的一个读写：ScaleOut::Zero 表示“忽略 D 里现有的值，把本次乘积直接写进去”，ScaleOut::One 表示“把本次乘积加到 D 里现有的值上”。整个 GEMM 是 K 维上的一长串累加，只有第一次乘加需要覆盖掉累加器里的初值（它此时是未初始化的垃圾），从第二次起都要累加。所以把 accumulate_ = Zero 放在第一个 K tile 的最前面，发完第一条 cute::gemm 后立刻把它改成 One，后续所有指令就都是累加。这样既省掉了一次显式的“累加器清零”操作（不需要把所有寄存器写成 0），又保证第一次写入是覆盖而非叠加到垃圾值上。

warpgroup_fence_operand(accum) 是给编译器看的屏障。WGMMA 是异步指令，它和累加器寄存器之间是弱时序关系；编译器不知道 cute::gemm 会在幕后读写 accum，可能把这些寄存器重排到指令之前、或者缓存旧值。warpgroup_fence_operand 声明这些寄存器是“MMA 的操作数”，禁止编译器跨越它重排对 accum 的访问。它在发指令前、等结果前后都出现，保证寄存器视图和异步指令看到的一致。

warpgroup_arrive / warpgroup_commit_batch / `warpgroup_wait<N>` 是异步 MMA 的三个配对动作：arrive 标记一批指令开始，commit_batch 把这批 WGMMA 打包提交给硬件异步执行，`wait<N>` 表示“在途未完成的批次不超过 N 批时就可以往下走”。Prologue 里只发不等，就是为了让这些 MMA 在后台跑。

#### 5.4.7 主循环

```cpp
    CUTLASS_PRAGMA_NO_UNROLL
    for ( ; k_tile_count > 0; --k_tile_count) {
      // 等待数据可用
      pipeline.consumer_wait(smem_pipe_read);

      // 发 WGMMA
      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      cute::gemm(tiled_mma, tCrA(_,_,_,smem_pipe_read.index()),
                 tCrB(_,_,_,smem_pipe_read.index()), accum);
      warpgroup_commit_batch();

      // 等待 K_PIPE_MMAS 步之前的 MMA 完成
      warpgroup_wait<K_PIPE_MMAS>();
      warpgroup_fence_operand(accum);

      // 释放 smem buffer
      pipeline.consumer_release(smem_pipe_release);

      // TMA 加载下一个 tile（只有 warp 0 lane 0 执行）
      if (warp_idx == 0 && lane_predicate == 1 && (k_tile_count_tma > 0)) {
        pipeline.producer_acquire(smem_pipe_write);
        BarrierType* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
        copy(tma_load_a.with(*tma_barrier, mcast_mask_a), tAgA(_,_,_,*k_tile_iter), ...);
        copy(tma_load_b.with(*tma_barrier, mcast_mask_b), tBgB(_,_,_,*k_tile_iter), ...);
        ++smem_pipe_write;
        ++k_tile_iter;
        --k_tile_count_tma;
      }

      ++smem_pipe_read;
      ++smem_pipe_release;
    }
```

主循环的核心流程（每个线程执行）：

1. consumer_wait：等待当前 stage 的 TMA 数据到齐
2. warpgroup_arrive() + cute::gemm() + warpgroup_commit_batch()：把这一整个 stage 的 WGMMA 作为一批发出去，不等结果
3. warpgroup_wait<K_PIPE_MMAS>()：等到在途批次降到 K_PIPE_MMAS 以内。它并不等刚发的这批算完，只是保证不会堆太多
4. consumer_release：释放 smem_pipe_release 指向的 stage。因为第 3 步已经确保那个更早的 stage 的 MMA 早就算完了，它的 smem 可以安全交给 TMA 覆写
5. warp 0 lane 0 对 smem_pipe_write 这个空出来的 stage 发下一个 tile 的 TMA
6. 三个 pipeline 状态各自前进一步

第 3、4 步的顺序是这段流水线能重叠的关键。smem_pipe_release 滞后 smem_pipe_read 若干步，所以 release 的永远是更早、MMA 已经算完的 stage，而不是刚发的这个。warpgroup_wait<K_PIPE_MMAS> 保证“再早 K_PIPE_MMAS 步的那批 MMA 已经完成”，正好覆盖 release 指向的 stage，于是 release 安全，TMA 可以立刻往这个 stage 写下一块数据，而此刻当前 stage 的 WGMMA 还在硬件里跑。

overlap 的实际情形：
- consumer 在 stage i 上发 WGMMA（异步，不等结果）
- 与此同时，更早 release 出来的 stage i-(K_PIPE_TMAS 附近) 正被 TMA 写入下一块 K tile
- 两者分别是 MMA 单元和 TMA 单元上的硬件操作，指令发出后线程都不阻塞，于是计算和搬运在硬件层并行

由于是同一批 128 个线程既发 MMA 又发 TMA，线程自己的指令流是“发 MMA → 稍等 → release → 发 TMA → 下一轮”这样串行的，但每一类指令一旦发出就由各自的硬件单元异步推进，线程的串行只负责“把活安排出去”，不负责“把活干完”。这就是非 warp 特化下仍能 overlap 的原因。

#### 5.4.8 尾部处理

```cpp
    // 等待所有 WGMMA 完成
    warpgroup_wait<0>();
    warpgroup_fence_operand(accum);

    // Cluster 同步
    if constexpr (size(typename DispatchPolicy::ClusterShape{}) > 1) {
      cute::cluster_arrive();
      cute::cluster_wait();
    }
```

warpgroup_wait<0>() 里的 0 表示“允许 0 批在途”，即等到所有 WGMMA 全部完成才返回。主循环里只 wait 到 K_PIPE_MMAS 批，退出循环时可能还堆着几批没回收，这里一次性等干净，保证累加器 accum 里的结果完整、可以交给 epilogue。之后的 cluster 同步是确保本 CTA 用完了所有 smem（TMA 可能还在往别的 CTA 的 smem 写多播数据），在退出前对齐一次，避免 smem 被提前回收。

---

## 6. 端到端执行流程总结

### 6.1 主机端流程

1. 用户定义类型，用 CollectiveBuilder 构建 CollectiveMainloop 和 CollectiveEpilogue。
2. 组装 GemmKernel = GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>。
3. `GemmUniversalAdapter<GemmKernel>` 提供 device 级 API。
4. 构造 Arguments，调用 initialize()：to_underlying_arguments() 把 Arguments 转成 Params，mainloop 这一层顺带用 make_tma_copy → cuTensorMapEncodeTiled 造出 A、B 的 TMA 描述符（epilogue 不造描述符）。
5. 调用 run()：取 block 形状 (128,1,1)，经调度器算出 grid；按 SharedStorageSize 配 smem；以 cluster 维度启动 kernel。

### 6.2 设备端流程（每个 CTA，128 线程）

1. 计算线程索引 thread_idx、warp_idx、lane_predicate。
2. Warp 0 lane 0 预取 TMA 描述符到 L2。
3. 由 TMA 描述符构造 TMA Tensor mA_mkl、mB_nkl。
4. local_tile 切出 tile 网格 gA_mkl、gB_nkl。
5. 由 blockIdx 算出 m_coord、n_coord、l_coord。
6. 切片得到当前 tile 的 gA、gB。
7. 分配累加器，建立 K 迭代器。
8. wait_on_dependent_grids()。
9. 进入 CollectiveMainloop::operator()：建 smem tensor 视图、按 TMA 分区、初始化 pipeline（role 为 ProducerConsumer）、cluster 同步、prologue TMA 填满 K_PIPE_MAX 个 stage、WGMMA 分区、__syncthreads()、prologue WGMMA（第一个 K tile 用 ScaleOut::Zero），随后进入主循环——每轮 consumer_wait 等 TMA、发异步 WGMMA、warpgroup_wait 等前一批 MMA、consumer_release 释放 smem、warp 0 lane 0 发下一块 TMA、推进 pipeline；循环结束后 warpgroup_wait<0> 等所有 MMA、cluster 同步。
10. 计算 residue 处理边界。
11. 进入 CollectiveEpilogue::operator()：按线程切分 C、D tile，逐元素 arch::global_load 读 C（可选）、epilogue_op 算 `D = alpha*accum + beta*C`、arch::global_store 写 D，越界用 residue 谓词屏蔽。这一步不走 TMA。
12. 完成。

### 6.3 数据流总结

A、B 两块数据各自从全局内存出发，由 warp 0 lane 0 发出 TMA 指令搬进共享内存对应 stage 的缓冲，搬完由一个 full barrier 通知 128 个线程。所有线程用 WGMMA 直接从 smem 读取并算进寄存器累加器，算完一个 stage 就 release 掉让 TMA 覆写（reuse）。累加完成后进入 epilogue，在寄存器里做 D = αAB + βC 的融合，再逐元素用 global_store 直接写回全局内存的 D。C 的读取也是逐元素 global_load，整个 epilogue 不经过 smem，也不经过 TMA。

---

## 结语

CUTLASS SM90 GEMM TMA 算子（KernelTma）是 SM90 GEMM kernel 家族中最简单的一个，也是理解所有其他 SM90 kernel 的基础：

1. TMA 实现了零线程开销的异步数据搬运
2. WGMMA 实现了从共享内存直接计算的异步矩阵乘
3. PipelineTmaAsync 通过 full/empty barrier 实现了加载和计算的 overlap
4. 非 Warp Specialized 模型让所有线程共同参与 TMA 和 WGMMA，更简单直观

理解这个算子的关键在于异步流水线的工作方式：TMA 指令发出后不需要等待完成，线程继续发 WGMMA 指令；WGMMA 也是异步的，通过 warpgroup_wait 等待完成。这种先发指令、继续执行、稍后等待的模式是 SM90 性能的核心。

在 KernelTma 的基础上再看 KernelTmaWarpSpecialized 就很清楚：warp 特化把 KernelTma 中混合在一起的 TMA 加载和 WGMMA 计算拆分开来，分别交给不同的 warp 处理，实现更彻底的并行。
