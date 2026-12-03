---
title: Cutlass 学习笔记（十一）SM90 GEMM Array TMA WarpSpecialized Pingpong
date: 2025-09-06 12:00:00
tags: [CUTLASS, GEMM]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 sm90_gemm_array_tma_warpspecialized_pingpong.hpp，讲解 Pingpong 双 Consumer 交替、Ptr-Array 与 Grouped GEMM 的调度方式，以及 device 端 TensorMap 运行时更新驱动的低延迟批量 GEMM。
published: true
render:
  math: mathjax
---

这个 [kernel](https://github.com/NVIDIA/cutlass/blob/v4.5.0/include/cutlass/gemm/kernel/sm90_gemm_array_tma_warpspecialized_pingpong.hpp) 把 Pingpong 双 Consumer 交替、Ptr-Array/Grouped GEMM 与 TensorMap 运行时更新三套机制组合在同一个 SM90 kernel 里，面向低延迟的批量化、分组化 GEMM。与普通 Pingpong 相比，它改为在 device 端按 batch 更新共享内存中的 TMA 描述符，主机端不再一次性构建，ProblemShape 也从固定的 Shape<M,N,K,L> 换成 ArrayProblemShape 或 GroupProblemShape。相对普通 GEMM 真正新增的是两层逻辑：调度层用 PersistentTileSchedulerSm90Group 把各 group 的 tile 摊平成一维任务流并跨 group 分发，配套 8 级 Scheduler Pipeline 与专职 Scheduler Warp；寻址层用 per-consumer 的 Epilogue Store TensorMap，在切换 batch/group 时更新描述符的基址（Ptr-Array）或基址加形状步幅（Grouped）。下面从背景、主机端用法到 kernel 内部逐段展开。

## 1. 背景知识

### 1.1 Ptr-Array 与 Grouped GEMM 的定义

CUTLASS 的 GemmUniversalMode 提供三种批量化模式，区别在于哪些量能逐 batch 变化，以及如何定位每个 batch 的数据地址：

- kBatched（strided batched）：所有 batch 共享相同的 M、N、K 和相同的步幅，batch 之间只差一个沿 L 维的固定偏移，地址按 base + batch_index * stride 算出来。要求各 batch 在内存中等距连续排列。
- kArray（Ptr-Array）：M、N、K 和 stride 同样对所有 batch 相同，但地址不再靠算术推出，而是查一个 device 端指针数组 ptr_A[batch]、ptr_B[batch]、ptr_C[batch]、ptr_D[batch]。各 batch 可以散落在任意位置（零拷贝拼接来自不同来源的矩阵），代价是要多传一个指针数组。切换 batch 时只换内存基址，描述符的形状和步幅不变。
- kGrouped（Grouped）：每个 group 可以有独立的 M、N、K 和独立的 stride，描述符的形状和步幅都要逐 group 重算。最灵活，但需要更多的运行时信息。

kBatched 与 kArray 是同一层能力的两种寻址方式，M、N、K 和 stride 完全一样，差别只在基础地址怎么拿到。三者的对比如下。

| 模式 | 第 i 个 batch 的地址 | M、N、K / stride | 对内存布局的要求 |
|---|---|---|---|
| kBatched | base + i * stride（算术） | 全部相同 | 各 batch 等距连续 |
| kArray | ptr[i]（查表） | 全部相同 | 任意散落 |
| kGrouped | ptr[g]（查表） | 逐 group 独立 | 任意散落，形状也可不同 |

```
kBatched（strided batched）:
  for l in range(L):
    D[l] = A[l] @ B[l]     # 地址 = base + l*stride，各 batch 等距连续

kArray（Ptr-Array）:
  for l in range(L):
    D[l] = A[l] @ B[l]     # 地址 = ptr[l]，指向任意位置，可零拷贝拼接不同来源

kGrouped（Grouped）:
  for g in range(num_groups):
    D[g] = A[g] @ B[g]     # 每个 g 的 M, N, K, stride 都可以不同
```

本文剖析的 sm90_gemm_array_tma_warpspecialized_pingpong 并不支持全部三种模式，它只接受 kArray 或 kGrouped，且由编译期决定是哪一个：IsGroupedGemmKernel 为真的实例走 kGrouped 且要求 rank-3 的 <M,N,K>，否则走 kArray 且要求 rank-4 的 <M,N,K,L>。kBatched 在这个 kernel 里没有对应代码路径。

### 1.2 Ptr-Array 与 Grouped GEMM 中的 TMA 描述符

TMA 使用预构建的描述符（Descriptor/TensorMap）来描述张量的形状、步幅、布局等。在标准 GEMM 中，TMA 描述符在主机端一次性构建，kernel 内部只需用坐标发 TMA 指令。

在 Ptr-Array/Grouped GEMM 中，每个 batch/group 的数据位于不同地址，所以每个 batch 都要用一份不同的 TMA 描述符：Ptr-Array 只换描述符里的基址，Grouped 还要换形状和步幅。如果为每个 batch 在主机端构建一个完整描述符，开销会非常大。

### 1.3 TensorMap 运行时更新

Hopper 提供了 TensorMap 运行时更新的硬件特性，允许在 device 端（GPU kernel 内部）修改 TMA 描述符的某些字段：

1. tensormaps_init：在 kernel 开始时，每个 SM 从全局内存的模板描述符复制一份到共享内存
2. tensormaps_perform_update：用当前 batch 的指针/形状信息更新共享内存中的描述符
3. tensormaps_cp_fence_release：通过 fence 释放，确保更新对 TMA 硬件可见
4. tensormaps_fence_acquire：在使用更新后的描述符前，获取 fence

这样只需要一个模板描述符，在 kernel 内部动态更新即可支持不同 batch 的 TMA 加载。

### 1.4 与 Pingpong 的结合

本算子将 TensorMap 运行时更新机制与 Pingpong 双 Consumer 交替结合起来：

- 2 个 Consumer 交替处理不同 tile（Pingpong 特性）
- Producer 在加载每个 batch 的数据前更新 TMA 描述符（Ptr-Array 特性）
- 每个 Consumer 也有自己的 TMA store 描述符，因为 D 的指针也随 batch 变化

### 1.5 前置知识

文章假设读者已了解：
- Pingpong 算子的核心机制（sm90_gemm_tma_warpspecialized_pingpong_analysis.md）
- TMA、WGMMA、Cluster、Pipeline 等基础概念
- 寄存器重分配、MathWarpGroupOrderBarrier 等 Pingpong 特性

---

## 2. 算子整体架构概览

### 2.1 类层次关系

```
GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, TileScheduler>
│
├── ProblemShape: 
│   └── ArrayProblemShape<Shape<M,N,K,L>> 或 GroupProblemShape<Shape<M,N,K>>
│   └── 不是简单的 Shape<int,int,int,int>！
│
├── CollectiveMainloop:
│   └── CollectiveMma<MainloopSm90ArrayTmaGmmaWarpSpecialized<...>, ...>
│   └── 支持 TensorMap 运行时更新
│
├── CollectiveEpilogue:
│   └── CollectiveEpilogue<Sm90PtrArrayTmaWarpSpecialized<...>, ...>
│   └── 支持 TensorMap 运行时更新（per-consumer）
│
└── TileScheduler:
    └── GroupScheduler（Grouped GEMM 专用）或 void（Ptr-Array）
    └── SchedulerPipelineStageCount = 8（更大，Grouped GEMM 需要更多 stage）
```

### 2.2 线程模型（384 线程）

CTA 固定 384 个线程，分成三个 warp group：Warp Group 0（thread 0-127）是 Producer，负责发起所有 TMA 搬运；Warp Group 1（thread 128-255）是 Consumer0，Warp Group 2（thread 256-383）是 Consumer1，两个 Consumer 各自组成一个 128 线程的 TiledMma，交替处理不同的 tile，各自做 WGMMA 和 Epilogue Store。

Producer 的四个 warp 各管一件事：Warp 0 是 Mainloop，负责加载 A、B 并更新主循环的 TensorMap；Warp 1 是 MainloopAux，负责辅助加载（本例不走这条路径）；Warp 2 是 Epilogue，负责加载 C 并更新 Epilogue Load 的 TensorMap；Warp 3 是 Scheduler，专门驱动 GroupScheduler。和普通 Pingpong 相比，这里 Warp 3 从空闲的辅助 warp 变成了 Scheduler，因为 Grouped GEMM 需要一个专职 warp 来计算并分发跨 group 的工作，而普通 Pingpong 的 grid 等于 tile 数、每个 CTA 只算一个 tile，不需要这个角色。

### 2.3 与 Pingpong 的核心区别

| 特性 | Pingpong | Array Pingpong |
|------|----------|----------------|
| ProblemShape | Shape<M,N,K,L> | ArrayProblemShape 或 GroupProblemShape |
| GEMM 模式 | kGemm / kBatched | kArray / kGrouped |
| TMA 描述符 | 主机端一次性构建 | 运行时更新（per-batch） |
| GDC | IsGdcGloballyEnabled | false（强制关闭） |
| TMA 预取 | 有 | 无（描述符在运行时更新） |
| TileScheduler stages | 0 | 8 |
| TensorMapStorage | 无 | 有（smem 中的 TMA 描述符） |
| scheduler_response | 无 | 有（TileSchedulerResponse[8]） |
| IsGroupedGemmKernel | N/A | 可能为 true |
| Consumer TensorMap | 无 | per-consumer（每个 Consumer 有独立的 store TMA 描述符） |

---

## 3. 算子的使用方式

### 3.1 Ptr-Array GEMM 示例

```cpp
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"

// === 1. 定义数据类型 ===
using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementAccumulator = float;
using ElementC = float;
using ElementD = float;

// === 2. 定义 Ptr-Array ProblemShape ===
// Ptr-Array: 所有 batch 共享同一组 M, N, K 和 stride，只有各 batch 的指针不同
// 模板参数是一个 <M,N,K,L> 的 Shape，L 是 batch 数
using ProblemShape = cutlass::gemm::ArrayProblemShape<Shape<int,int,int,int>>;
// Grouped GEMM 则用 cutlass::gemm::GroupProblemShape<Shape<int,int,int>>（每个 group 独立的 M,N,K）

// === 3. 定义 Tile 和 Cluster ===
using TileShape    = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<64>>;
using ClusterShape = cute::Shape<cute::Int<1>,  cute::Int<1>,  cute::Int<1>>;

// === 4. 选择 Array Pingpong 调度策略 ===
using MainloopScheduleType = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong;
using EpilogueScheduleType = cutlass::epilogue::PtrArrayTmaWarpSpecialized;
using StageCountType       = cutlass::gemm::collective::StageCountAuto;

// === 5. 构建 CollectiveMainloop ===
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    ElementA, cutlass::layout::RowMajor, 16,
    ElementB, cutlass::layout::ColumnMajor, 16,
    ElementAccumulator,
    TileShape, ClusterShape,
    StageCountType,
    MainloopScheduleType
  >::CollectiveOp;

// === 6. 构建 CollectiveEpilogue ===
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, cutlass::layout::RowMajor, 16,
    ElementD, cutlass::layout::RowMajor, 16,
    EpilogueScheduleType
  >::CollectiveOp;

// === 7. 组装 Kernel ===
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    ProblemShape,
    CollectiveMainloop,
    CollectiveEpilogue,
    void   // 默认调度器
>;

using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
```

### 3.2 Grouped GEMM 模式

如果是 Grouped GEMM（每个 group 有不同的 stride），需要：
- mode = GemmUniversalMode::kGrouped
- TileScheduler = GroupScheduler
- ProblemShape 使用 GroupProblemShape

### 3.3 参数构造

```cpp
typename Gemm::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kArray,  // 或 kGrouped
    problem_shape,   // 包含每个 batch 的 M, N, K 和指针
    {                // mainloop 参数
        ptr_A_array, stride_A,  // 指针数组
        ptr_B_array, stride_B,
    },
    {                // epilogue 参数
        {},
        ptr_C_array, stride_C,
        ptr_D_array, stride_D,
    },
    hw_info
};
```

---

## 4. Kernel 层的类型与配置

### 4.1 文件头与 include

```cpp
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/sm90_tile_scheduler.hpp"
#include "cutlass/gemm/kernel/sm90_tile_scheduler_group.hpp"
```

这两个头文件是这个变体多出来的：group_array_problem_shape.hpp 定义 Ptr-Array/Grouped GEMM 的 ProblemShape 类型，sm90_tile_scheduler_group.hpp 是 Grouped GEMM 专用调度器。

### 4.2 模板定义与 SFINAE

```cpp
class GemmUniversal<
  ProblemShape_,
  CollectiveMainloop_,
  CollectiveEpilogue_,
  TileScheduler_,
  cute::enable_if_t<cute::is_base_of_v<KernelPtrArrayTmaWarpSpecializedPingpong,
      typename CollectiveMainloop_::DispatchPolicy::Schedule>>
>
```

SFINAE 匹配 KernelPtrArrayTmaWarpSpecializedPingpong 调度策略。

### 4.3 SchedulerResponse 获取器

```cpp
  // Get the type of the scheduler response.
  template<typename TileScheduler, typename = void>
  struct TileSchedulerResponseGetter {
    using Type = typename TileScheduler::CLCResponse;
  };

  template<typename TileScheduler>
  struct TileSchedulerResponseGetter<TileScheduler, void_t<typename TileScheduler::SchedulerResponse>> {
    using Type = typename TileScheduler::SchedulerResponse;
  };
```

这是一个辅助模板，用于获取 TileScheduler 的响应类型：
- 如果调度器有 SchedulerResponse 类型，使用它
- 否则使用 CLCResponse 类型

这用于 shared_storage.scheduler_response 的类型定义。

### 4.4 类型别名

```cpp
  using ProblemShape = ProblemShape_;
  static_assert(rank(typename ProblemShape::UnderlyingProblemShape{}) == 3 or
                rank(typename ProblemShape::UnderlyingProblemShape{}) == 4,
    "ProblemShape{} should be <M,N,K> or <M,N,K,L>");
```

ProblemShape 是包含 UnderlyingProblemShape 的复合类型（Ptr-Array 用 ArrayProblemShape，Grouped 用 GroupProblemShape），比裸的 Shape<int,int,int,int> 多一层封装。UnderlyingProblemShape 是单次 GEMM 的形状：Ptr-Array 里所有 batch 共用同一份 <M,N,K>，Grouped 里则是每个 group 一份 <M,N,K>。

```cpp
  using InternalStrideA = typename CollectiveMainloop::InternalStrideA;
  using InternalStrideB = typename CollectiveMainloop::InternalStrideB;
  using InternalStrideC = typename CollectiveEpilogue::InternalStrideC;
  using InternalStrideD = typename CollectiveEpilogue::InternalStrideD;
```

InternalStride 是内部使用的步幅类型。Grouped GEMM 的步幅是运行时才确定的值，因此需要特殊的类型处理。

```cpp
  static constexpr bool IsGroupedGemmKernel = !cute::is_same_v<InternalStrideA, StrideA>;
```

IsGroupedGemmKernel 通过比较 InternalStrideA 和 StrideA 判定。两者不同时步幅是运行时类型（Grouped GEMM），相同时是编译期类型（Ptr-Array）。

```cpp
  static constexpr bool IsGdcEnabled = false;
```

GDC 被强制关闭。Array Pingpong 不支持 GDC（Grid Dependency Control），因为运行时 TensorMap 更新与 GDC 的内存顺序保证不兼容。

### 4.5 TileScheduler 配置

```cpp
  static_assert(
    cute::is_void_v<TileScheduler_> or
    (IsGroupedGemmKernel and cute::is_any_of_v<TileScheduler_, GroupScheduler>),
    "Ptr-Array Pingpong and Grouped Gemm Pingpong kernel only supports the default scheduler.");
```

只支持两种调度器：
1. void：默认调度器（Ptr-Array 模式）
2. GroupScheduler：Grouped GEMM 专用调度器（仅 Grouped GEMM 模式）

```cpp
  using SchedulerTag = cute::conditional_t<
    cute::is_void_v<TileScheduler_>,
    cute::conditional_t<IsGroupedGemmKernel, GroupScheduler, void>,
    TileScheduler_>;

  using TileScheduler = typename detail::TileSchedulerSelector<
    SchedulerTag, ArchTag, TileShape, ClusterShape,
    8,  // SchedulerPipelineStageCount = 8
    cute::conditional_t<cute::is_same_v<SchedulerTag, void>, void, ProblemShape>
  >::Scheduler;
```

SchedulerPipelineStageCount 取 8。普通 Pingpong 用的是静态调度器，grid 尺寸等于 tile 数，每个 CTA 只算一个 tile，没有跨 group 的调度，所以 pipeline 深度是 0；Grouped GEMM 要把多个 group 的 tile 摊平成一条持久化任务流再逐个分发，调度器自身要跑前缀和、按 group 重算几何，8 级 pipeline 让专职的 Scheduler Warp 能领先消费方若干步把这些分配预计算好。具体调度机制见第 7 节。

```cpp
  static constexpr auto TileSchedulerStages = 8;
  using TileSchedulerResponse = typename TileSchedulerResponseGetter<TileScheduler>::Type;
```

### 4.6 线程数与寄存器配置

```cpp
  static constexpr uint32_t NumLoadWarpGroups = 1;
  static constexpr uint32_t NumMmaWarpGroups = 2;
  static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{})) + (NumMmaWarpGroups * NumThreadsPerWarpGroup);
  // = 128 + 256 = 384
```

TiledMma 是 128 线程，加上两个 Consumer warp group（各 128 线程）和一个 Producer warp group（128 线程），合计 384 线程。

```cpp
  static constexpr int RegsPerThread =
    2 * size<0>(TileShape{}) * size<1>(TileShape{}) / (NumMmaWarpGroups * NumThreadsPerWarpGroup) *
    sizeof(ElementAccumulator) / sizeof(uint32_t);
```

2 * 前缀表示 Array Pingpong 的寄存器需求计算有额外因子 2。

```cpp
  static constexpr uint32_t LoadRegisterRequirement = 40;
  static constexpr uint32_t MmaRegisterRequirement = 232;
```

沿用非重压模式：Producer 只保留 40 个寄存器，把余量让给 Consumer，Consumer 拿到 232 个，足够放下累加器。

### 4.7 共享内存设计 TensorMapStorage

```cpp
  struct SharedStorage {
    struct TensorStorage : cute::aligned_struct<128, _1> {
      using MainloopTensorStorage = typename CollectiveMainloop::TensorStorage;
      using EpilogueTensorStorage = typename CollectiveEpilogue::TensorStorage;
      MainloopTensorStorage mainloop;
      EpilogueTensorStorage epilogue;
    } tensors;

    struct PipelineStorage : cute::aligned_struct<16, _1> {
      using TileSchedulerPipelineStorage = typename TileScheduler::PipelineStorage;
      using MainloopPipelineStorage = typename CollectiveMainloop::PipelineStorage;
      using EpiLoadPipelineStorage = typename CollectiveEpilogue::PipelineStorage;
      using MathWarpGroupOrderBarrierStorage = MathWarpGroupOrderBarrierSharedStorage;

      alignas(16) TileSchedulerPipelineStorage scheduler;  // 新增！
      alignas(16) MainloopPipelineStorage mainloop;
      alignas(16) EpiLoadPipelineStorage epi_load;
      alignas(16) typename LoadWarpOrderBarrier::SharedStorage load_order;
      alignas(16) MathWarpGroupOrderBarrierStorage math_wg_order;
    } pipelines;

    alignas(16) TileSchedulerResponse scheduler_response[TileSchedulerStages];  // 新增！

    struct TensorMapStorage : cute::aligned_struct<128, _1> {  // 新增！
      using MainloopTensorMapStorage = typename CollectiveMainloop::TensorMapStorage;
      using EpilogueTensorMapStorage = typename CollectiveEpilogue::TensorMapStorage;
      alignas(128) MainloopTensorMapStorage mainloop;
      alignas(128) EpilogueTensorMapStorage epilogue;
    } tensormaps;
  };
```

共享内存里新增了三块区域：

1. TensorMapStorage：存储 TMA 描述符的副本。每个 CTA 在 kernel 开始时从全局内存复制模板描述符到这里，然后运行时更新。128 字节对齐是 TMA 描述符的要求。

2. scheduler_response[TileSchedulerStages]：8 级的调度器响应数组。调度器将工作分配信息写入这里，Consumer 从这里读取。在 smem 中存储响应比从全局内存读取更快。

3. TileSchedulerPipelineStorage scheduler：调度器 pipeline 的存储，配合上面的响应数组做生产者/消费者同步。

### 4.8 Arguments 和 Params

```cpp
  struct Arguments {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
  };

  struct Params {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerParams scheduler{};
    void* workspace{nullptr};
  };
```

Params 比 Arguments 多一个 workspace 指针，其余字段一一对应，只是 problem_shape 换成了复合类型。

### 4.9 to_underlying_arguments

```cpp
  static Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    ProblemShape problem_shapes = args.problem_shape;
    // ... SM count, max_active_clusters ...

    // Calculate workspace pointers
    void* epilogue_workspace = ...;
    workspace_offset += CollectiveEpilogue::get_workspace_size(problem_shapes, args.epilogue, sm_count);
    // 注意：传入 problem_shapes 和 sm_count（Pingpong 不传 sm_count）

    void* mainloop_workspace = ...;
    workspace_offset += CollectiveMainloop::get_workspace_size(problem_shapes, args.mainloop, sm_count);
    // 新增：Mainloop 也需要 workspace（存储 TMA 描述符模板）

    void* scheduler_workspace = ...;
    workspace_offset += TileScheduler::template get_workspace_size<typename ProblemShape::UnderlyingProblemShape, ElementAccumulator>(
      args.scheduler, typename ProblemShape::UnderlyingProblemShape{}, args.hw_info, NumMmaWarpGroups);
    // 注意：传入 UnderlyingProblemShape（不是 ProblemShape 本身）

    // ...
    if constexpr (IsGroupedGemmKernel) {
      scheduler = TileScheduler::to_underlying_arguments(
        problem_shapes, TileShape{}, ClusterShape{}, hw_info, args.scheduler, scheduler_workspace, NumEpilogueSubTiles);
    } else {
      scheduler = TileScheduler::to_underlying_arguments(
        problem_shapes.get_host_problem_shape(), TileShape{}, ClusterShape{}, hw_info, args.scheduler, scheduler_workspace, NumEpilogueSubTiles);
    }

    return {
      args.mode, problem_shapes,
      CollectiveMainloop::to_underlying_arguments(problem_shapes, args.mainloop, mainloop_workspace),
      CollectiveEpilogue::to_underlying_arguments(problem_shapes, args.epilogue, epilogue_workspace),
      hw_info, scheduler, workspace
    };
  }
```

这里有四处值得注意：
1. Mainloop workspace：Mainloop 需要 workspace 存储 TMA 描述符模板，供 kernel 启动时复制到各 SM。
2. sm_count 参数：get_workspace_size 和 to_underlying_arguments 都传入 sm_count，因为每个 SM 需要自己的 TMA 描述符副本。
3. UnderlyingProblemShape：调度器需要底层的问题形状（每个 batch 的 M, N, K），不用复合的 ProblemShape。
4. Grouped GEMM 和 Ptr-Array 的调度器初始化方式不同：Grouped 传整个 problem_shapes，Ptr-Array 传 get_host_problem_shape()。

### 4.10 can_implement

```cpp
  static bool can_implement(Arguments const& args) {
    bool implementable = true;
    if constexpr (IsGroupedGemmKernel) {
      implementable &= (args.mode == GemmUniversalMode::kGrouped && 
                        rank(typename ProblemShape::UnderlyingProblemShape{}) == 3);
    } else {
      implementable &= (args.mode == GemmUniversalMode::kArray && 
                        rank(typename ProblemShape::UnderlyingProblemShape{}) == 4);
    }
    // ...
  }
```

- Grouped GEMM：kGrouped 模式，rank-3 ProblemShape（MNK，没有 L）
- Ptr-Array GEMM：kArray 模式，rank-4 ProblemShape（MNKL，L 是 batch 维度）

---

## 5. Kernel 层 operator() 的 Producer 端

### 5.1 架构检查与角色定义

```cpp
    static_assert(size(TiledMma{}) == 128, "Pingpong kernel must have TiledMMA operating using 128 threads.");
    static_assert(NumMmaWarpGroups == 2, "Pingpong kernels currently only support NumMmaWarpGroups == 2");

    if constexpr (cutlass::epilogue::collective::detail::sm90_is_ptr_array_tma_dispatch_policy_v<typename CollectiveEpilogue::DispatchPolicy>) {
      static_assert(NumMmaWarpGroups == CollectiveEpilogue::NumEpilogueWarpGroups,
                    "Tiled MmA does not match expected warp groups performing the epilogue");
    }
```

确保 TiledMma = 128，NumMmaWarpGroups = 2，且 Epilogue 的 warp group 数匹配。

```cpp
    enum class WarpGroupRole { Producer = 0, Consumer0 = 1, Consumer1 = 2 };
    enum class ProducerWarpRole {
      Mainloop = 0,
      MainloopAux = 1,
      Epilogue = 2,
      Scheduler = 3
    };
```

与 Pingpong 的 ProducerWarpRole 区别：
- Pingpong: Mainloop=0, Warp1=1, Epilogue=2, MainloopAux=3
- Array Pingpong: Mainloop=0, MainloopAux=1, Epilogue=2, Scheduler=3

Warp 3 从空闲变为 Scheduler，Warp 1 从 Scheduler 变为 MainloopAux。

### 5.2 线程索引

```cpp
    int thread_idx = int(threadIdx.x);
    int lane_idx = canonical_lane_idx();
    int warp_idx = canonical_warp_idx_sync();
    int warp_idx_in_warp_group = warp_idx % NumWarpsPerWarpGroup;
    int warp_group_thread_idx = thread_idx % NumThreadsPerWarpGroup;
    int mma_thread_idx = thread_idx % size(TiledMma{});  // % 128
    auto warp_group_idx = canonical_warp_group_idx();
    auto warp_group_role = WarpGroupRole(warp_group_idx);
    auto producer_warp_role = ProducerWarpRole(warp_idx_in_warp_group);
```

mma_thread_idx 用 thread_idx 对 TiledMma 的线程数取模，这里 TiledMma 是 128 线程，所以每个 Consumer warp group 内部的线程拿到 0-127 的连续编号，正好对应一个独立的 MMA 单元。

### 5.3 无 TMA 预取

```cpp
    // Note: Tma Descriptor Prefetch (from either const or param) is not applicable here
```

与 Pingpong 的关键区别在于 Array Pingpong 不做 TMA 预取。TMA 描述符需要在运行时更新，预取模板描述符没有意义。

### 5.4 TileScheduler Pipeline 初始化

TileScheduler Pipeline 是 Grouped 模式下把「算下一份工作」和「用这份工作去搬数据」解耦的通道。它和后面对 A/B/C/D 做 TMA 搬运的数据 pipeline 不同：数据 pipeline 在 smem 里放的是矩阵 tile，这条 pipeline 在 smem 里放的是 WorkTileInfo（也就是「第几个 group、第几个 (m,n) tile、哪一批」这些调度结果）。Scheduler Warp 当作生产者往里写，所有要用到 tile 坐标的线程当作消费者从里读，两边用一组 mbarrier 做环形同步。

```cpp
    using TileSchedulerPipeline = typename TileScheduler::Pipeline;
    typename TileSchedulerPipeline::Params tile_scheduler_pipeline_params;
    if constexpr (cute::is_same_v<SchedulerTag, GroupScheduler>) {
      if (warp_group_role == WarpGroupRole::Producer && producer_warp_role == ProducerWarpRole::Scheduler) {
        tile_scheduler_pipeline_params.role = TileSchedulerPipeline::ThreadCategory::Producer;
      } else {
        tile_scheduler_pipeline_params.role = TileSchedulerPipeline::ThreadCategory::Consumer;
      }
      tile_scheduler_pipeline_params.consumer_arv_count = 
        NumThreadsPerWarpGroup * NumMmaWarpGroups +  // 2 MATH WG = 256
        NumThreadsPerWarp * (1 + (is_epi_load_needed ? 1 : 0) + (IsMainloopAuxiliaryLoadNeeded ? 1 : 0));
        // + DMA warps
      tile_scheduler_pipeline_params.producer_arv_count = 1;
    }
    TileSchedulerPipeline tile_scheduler_pipeline(shared_storage.pipelines.scheduler, tile_scheduler_pipeline_params);
```

这段初始化只在 GroupScheduler 模式生效，整条 pipeline 的角色划分很清楚：Warp 3（Scheduler）是唯一的生产者，其余所有线程都是消费者。

producer_arv_count 取 1，因为写一份 WorkTileInfo 只需要 Scheduler Warp 里 elect 出来的那一个线程：它把算好的坐标写进 scheduler_response 的某个槽位，再 producer_commit。consumer_arv_count 则要把所有会来取工作 tile 的线程都算进去：
- 两个 Math warp group（252 行那句 NumThreadsPerWarpGroup * NumMmaWarpGroups），共 256 个线程，它们要拿到 tile 坐标才知道去算哪个输出块；
- Mainloop DMA warp（主循环的搬运 warp）要拿到坐标才知道从哪个 (m,n,k) 搬 A/B；
- 如果 Epilogue 需要单独搬 C，再加一个 EpiLoad DMA warp；
- 如果主循环有辅助加载，再加一个 MainloopAux warp。

这些线程在 fetch_next_work 里都要 consumer_wait、读完整、再 consumer_release，所以每个线程都必须登记为消费者，计数少一个就会死锁。

Pipeline 的深度是 8（TileSchedulerStages），也就是环形缓冲里能同时放 8 份未来工作。这个深度是为跨 group 服务：当 linear_idx 越过当前 group 边界，调度器要在设备端做一次 warp 内前缀和、现场重算每个 group 的几何（见 7.6.3），这段计算有一定延迟。8 级深度允许 Scheduler Warp 提前把这个代价算好、把后面 8 个 tile 的坐标都填进响应槽，消费者只是在 consumer_wait 上短暂等一下就读到现成的坐标，group 切换那一下不会卡住整条数据流水。普通 Pingpong 的调度器深度是 0：它的 grid 就等于 tile 数，每个 CTA 开跑时算一次 initial_work_tile_info 就再也不用取工作了，没有需要提前算的东西。

### 5.5 其他 Pipeline 初始化

Mainloop、EpiLoad、EpiStore 三条数据 pipeline 以及 LoadWarpOrderBarrier、MathWarpGroupOrderBarrier 的初始化都是标准的 Pingpong 写法，与数据流本身无关，这里略过。

### 5.6 Cluster 同步与 GDC

```cpp
    cluster_wait_fn();
    // Ensure memory ops in this kernel are not done prior to completion of dependent grids.
    cutlass::arch::wait_on_dependent_grids();
```

wait_on_dependent_grids() 在 cluster_wait_fn() 之后调用，且所有线程都调用（不只是 Producer）。由于 IsGdcEnabled = false，这实际上是空操作。

### 5.7 Scheduler 初始化与初始工作获取

```cpp
    auto scheduler = [&] () {
      if constexpr (cute::is_same_v<SchedulerTag, GroupScheduler>) {
        return TileScheduler{params.scheduler, shared_storage.scheduler_response};
      } else {
        return TileScheduler{params.scheduler};
      }
    } ();

    auto work_tile_info = scheduler.initial_work_tile_info(ClusterShape{});
    if (not work_tile_info.is_valid()) {
      return;  // 没有工作可做
    }

    auto problem_shape_MNKL = append<4>(params.problem_shape.get_problem_shape(work_tile_info.L_idx), 1);
```

关键区别：
1. GroupScheduler 模式下，调度器构造需要传入 shared_storage.scheduler_response，调度器将工作分配写入 smem 中的响应数组
2. problem_shape_MNKL 通过 get_problem_shape(work_tile_info.L_idx) 获取。对 Ptr-Array，各 batch 拿到的是同一份 <M,N,K>（形状不变，只有指针变）；对 Grouped，每个 group 拿到的是各自的 <M,N,K>。这是 Ptr-Array/Grouped GEMM 与普通 GEMM 的核心区别。

### 5.8 Consumer1 的特殊初始化

```cpp
    if (warp_group_role == WarpGroupRole::Consumer1) [[unlikely]] {
      const auto k_tile_count = TileScheduler::get_work_k_tile_count(work_tile_info, problem_shape_MNKL, blk_shape);

      auto [next_work_tile_info, increment_pipe] = scheduler.fetch_next_work(work_tile_info, tile_scheduler_pipeline, tile_scheduler_pipe_consumer_state);
      work_tile_info = next_work_tile_info;
      if (!work_tile_info.is_valid()) return;
      if (increment_pipe) ++tile_scheduler_pipe_consumer_state;

      // Advance 2nd Math WG pipeline states to the end of 1st Math WG
      mainloop_pipe_consumer_state.advance(k_tile_count);
      epi_load_pipe_consumer_state.advance(c_tile_count);
      epi_store_pipe_producer_state.advance(d_tile_count);

      problem_shape_MNKL = append<4>(params.problem_shape.get_problem_shape(work_tile_info.L_idx), 1);
    }
```

这段初始化与 Pingpong 的 Consumer1 初始化类似，跳过 Consumer0 的 tile 并推进 pipeline state。区别有两点：
1. k_tile_count 从 get_work_k_tile_count 获取，可能随 batch 变化
2. 跳过后重新获取 problem_shape_MNKL，因为可能切换到不同的 batch

这里容易产生一个疑问：如果 Consumer1 拿到的这份 work_tile_info 落在另一个 batch 上，TMA 描述符里的基址就该换，为什么这段代码没动 TensorMap？

原因在于 TensorMap 更新和 tile 推进是两条不同的线，发生在不同的地方、由不同的 warp 负责。

第一，TensorMap 的更新由 Mainloop Warp（Warp 0）执行，不在这段 Consumer 初始化里。Consumer1 在 5.8 只做一件事：把 mainloop、epi_load、epi_store 三条 pipeline 的消费者状态推进到 Consumer0 那个 tile 的末尾，好让两个 Consumer 从同一条流里接着交错处理各自的 tile。它推进的是 pipeline 状态计数，跟描述符无关。

第二，真正把描述符换成当前 batch 基址的动作，发生在 Producer 的 Mainloop Warp 里（5.11，tensormaps_init / perform_update / cp_fence_release），以及每个 Consumer 在主循环开头对自己的 tile 做的同类更新（6.4）。当某个 Consumer 的 work_tile_info 落进新 batch，是它自己在进 tile 时按 L_idx 更新描述符，启动初始化阶段并不承担这件事。

第三，也是最关键的一点：对 Ptr-Array 而言，Consumer 侧那次更新其实是空操作。Mainloop Warp 已经通过 tensormaps_replace_global_address 把整份合用的描述符基址换成了当前 batch 的指针，Consumer 再调 tensors_perform_update（Ptr-Array 版本）只是原样返回，所以 5.8 里不出现任何地址改写。真正的换址在 TensorMap 那套函数里，5.8 不出现它们是正常的。

只有在 Grouped 模式下，每个 group 的 M/N/K 和 stride 都不同，Consumer 侧才需要额外调用 tensormaps_replace_global_tensor_properties 更新形状和步幅。即便如此，这些也仍然在主循环里做，不属于启动初始化。5.8 只对齐 pipeline 状态、刷新 problem_shape_MNKL，是为了让接下来的循环体从正确的 batch 几何起算，描述符更新留给后面真正的搬运时刻。

### 5.9 load_init

```cpp
    auto load_inputs = collective_mainloop.load_init(problem_shape_MNKL, params.mainloop);
    Tensor gA_mkl = get<0>(load_inputs);
    Tensor gB_nkl = get<1>(load_inputs);
    auto k_tile_count = size<3>(gA_mkl);
```

load_init 使用当前 batch 的 problem_shape_MNKL 来切分 TMA 张量，k_tile_count 会随 batch 变化。

### 5.10 Producer 的 Scheduler Warp（Warp 3）

```cpp
    if (warp_group_role == WarpGroupRole::Producer) {
      cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();

      if (producer_warp_role == ProducerWarpRole::Scheduler) {
        if constexpr (cute::is_same_v<SchedulerTag, GroupScheduler>) {
          do {
            auto [next_work_tile_info, increment_pipe] = scheduler.advance_to_next_work(
              tile_scheduler_pipeline, tile_scheduler_pipe_producer_state);
            work_tile_info = next_work_tile_info;
            if (increment_pipe) ++tile_scheduler_pipe_producer_state;
          } while (work_tile_info.is_valid());
          tile_scheduler_pipeline.producer_tail(tile_scheduler_pipe_producer_state);
        }
      }
```

Scheduler Warp 仅在 GroupScheduler 模式生效。它独占一个 warp，反复调用 advance_to_next_work：每次把线性工作量下标往前推 total_grid_size_ 步（见 7.6.4 的持久化步长），由调度器把该下标翻译成 (M_idx, N_idx, group_idx)，再通过 producer_acquire 把这一份 WorkTileInfo 写进 scheduler pipeline 的共享内存响应槽。Consumer 和 Mainloop Warp 需要的只是从响应槽里取，不必自己去算 tile 坐标。这样把「算坐标」这件事从消费者线程上挪走，叠上 8 级 pipeline，group 切换时的前缀和、跨 group 的几何重算都在这条 warp 里提前算好，消费者侧基本不会因为换 group 而停顿。

### 5.11 Producer 的 Mainloop Warp（Warp 0）与 TensorMap 更新

这是 Array Pingpong 最复杂的部分，包含 TensorMap 运行时更新：

```cpp
      else if (producer_warp_role == ProducerWarpRole::Mainloop) {
        int32_t curr_batch = idx2crd(work_tile_info.L_idx, shape<4>(gB_nkl));
        int32_t const mock_l_coord = 0;
        int32_t const sm_idx = blockIdx.x + (blockIdx.y * gridDim.x);
        int32_t const sm_count = params.hw_info.sm_count;
```

- curr_batch：当前 batch 索引
- mock_l_coord = 0：TMA 坐标中 L 维使用 mock 值，因为实际 batch 通过 TensorMap 更新处理
- sm_idx：当前 SM 索引，每个 SM 有自己的 TMA 描述符副本

```cpp
        // Fetch a copy of tensormaps for the CTA
        auto input_tensormaps = collective_mainloop.tensormaps_init(
          params.mainloop, shared_storage.tensormaps.mainloop, sm_count, sm_idx);
```

tensormaps_init 从全局内存的模板描述符复制一份到共享内存，每个 SM 通过 sm_idx 索引复制自己的副本。

```cpp
        // Update tensormap for the initial batch for the CTA
        collective_mainloop.tensormaps_perform_update(
          shared_storage.tensormaps.mainloop, params.mainloop, input_tensormaps,
          problem_shape_MNKL, curr_batch);
        __syncwarp();
        collective_mainloop.tensormaps_cp_fence_release(shared_storage.tensormaps.mainloop, input_tensormaps);
```

初始 TensorMap 更新分三步：
1. tensormaps_perform_update：用第一个 batch 的指针/形状信息更新 smem 中的 TMA 描述符
2. __syncwarp()：确保 warp 内所有线程都完成更新
3. tensormaps_cp_fence_release：释放 fence，确保更新对 TMA 硬件可见

```cpp
        bool do_load_order_arrive = true;
        bool did_batch_change = true;
        do {
          if (!TileScheduler::valid_warpgroup_in_work_tile(work_tile_info)) {
            // fetch next work ...
            continue;
          }

          auto m_coord = idx2crd(work_tile_info.M_idx, shape<2>(gA_mkl));
          auto n_coord = idx2crd(work_tile_info.N_idx, shape<2>(gB_nkl));
          auto blk_coord = make_coord(m_coord, n_coord, _, mock_l_coord);

          auto work_k_tile_count = TileScheduler::get_work_k_tile_count(work_tile_info, problem_shape_MNKL, blk_shape);
          auto work_k_tile_start = TileScheduler::get_work_k_tile_start(work_tile_info);
          auto k_tile_iter = cute::make_coord_iterator(idx2crd(work_k_tile_start, shape<3>(gA_mkl)), shape<3>(gA_mkl));

          if (did_batch_change) {
            load_inputs = collective_mainloop.tensors_perform_update(
              load_inputs, params.mainloop, problem_shape_MNKL, curr_batch);
            collective_mainloop.tensormaps_fence_acquire(input_tensormaps);
          }
```

主循环中的 batch 切换处理由三个动作组成：
1. did_batch_change：检测是否切换到了新的 batch
2. tensors_perform_update：更新 TMA 张量视图（load_inputs）以匹配新 batch
3. tensormaps_fence_acquire：获取 fence，确保之前的 TensorMap 更新已对 TMA 可见

```cpp
          collective_mainloop.load(
            params.mainloop, mainloop_pipeline, mainloop_pipe_producer_state,
            load_inputs, input_tensormaps,  // 传入 tensormaps！
            blk_coord, k_tile_iter, work_k_tile_count,
            lane_idx, block_rank_in_cluster, shared_storage.tensors.mainloop
          );
          mainloop_pipe_producer_state.advance(work_k_tile_count);

          if (do_load_order_arrive) {
            load_order_barrier.arrive();
            do_load_order_arrive = false;
          }

          // Get next work tile
          auto [next_work_tile_info, increment_pipe] = scheduler.fetch_next_work(
            work_tile_info, tile_scheduler_pipeline, tile_scheduler_pipe_consumer_state);
          work_tile_info = next_work_tile_info;
          if (increment_pipe) ++tile_scheduler_pipe_consumer_state;

          auto next_batch = idx2crd(work_tile_info.L_idx, shape<4>(gB_nkl));
          did_batch_change = next_batch != curr_batch;
          if (work_tile_info.is_valid() && did_batch_change) {
            curr_batch = next_batch;
            if constexpr (IsGroupedGemmKernel) {
              problem_shape_MNKL = append<4>(params.problem_shape.get_problem_shape(curr_batch), 1);
            }
            // 为新 batch 更新 TensorMap
            collective_mainloop.tensormaps_perform_update(
              shared_storage.tensormaps.mainloop, params.mainloop, input_tensormaps,
              problem_shape_MNKL, curr_batch);
            __syncwarp();
            collective_mainloop.tensormaps_cp_fence_release(shared_storage.tensormaps.mainloop, input_tensormaps);
          }
        } while (work_tile_info.is_valid());

        collective_mainloop.load_tail(mainloop_pipeline, mainloop_pipe_producer_state);
      }
```

主循环的关键流程：
1. 检查 valid_warpgroup_in_work_tile
2. 计算 tile 坐标和 K tile 范围
3. batch 变化时更新 load_inputs 并获取 fence
4. load() 传入 input_tensormaps，使用更新后的 TMA 描述符发 TMA 指令
5. 首次迭代通知 Epilogue Warp
6. 获取下一个工作 tile
7. 切换到新 batch 时更新 TensorMap 并释放 fence

### 5.12 Producer 的 Epilogue Warp（Warp 2）与 Epilogue TensorMap

```cpp
      else if (producer_warp_role == ProducerWarpRole::Epilogue && collective_epilogue.is_producer_load_needed()) {
        int32_t const sm_idx = blockIdx.x + (blockIdx.y * gridDim.x);
        int32_t const sm_count = params.hw_info.sm_count;

        auto epi_load_tensormap = get<0>(collective_epilogue.load_init(
          params.epilogue, shared_storage.tensormaps.epilogue, sm_count, sm_idx));

        bool did_batch_change = true;
        constexpr bool IsEpiLoad = true;

        collective_epilogue.template tensormaps_perform_update<IsEpiLoad>(
          shared_storage.tensormaps.epilogue, params.epilogue, epi_load_tensormap,
          problem_shape_MNKL, work_tile_info.L_idx, 0);
        __syncwarp();
        collective_epilogue.template tensormaps_cp_fence_release<IsEpiLoad>(
          shared_storage.tensormaps.epilogue, epi_load_tensormap, 0);

        load_order_barrier.wait();
```

Epilogue Warp 的 TensorMap 更新逻辑与 Mainloop Warp 类似，区别在于：
- IsEpiLoad = true：表示这是 Epilogue Load 的 TensorMap（加载 C）
- load_init 和 tensormaps_perform_update 使用 Epilogue 的参数

```cpp
        do {
          int32_t curr_batch = work_tile_info.L_idx;
          auto [next_work_tile_info, increment_pipe] = scheduler.fetch_next_work(
            work_tile_info, tile_scheduler_pipeline, tile_scheduler_pipe_consumer_state);

          if (TileScheduler::compute_epilogue(work_tile_info, params.scheduler)) {
            // ... 计算 blk_coord ...
            if (did_batch_change) {
              collective_epilogue.template tensormaps_fence_acquire<IsEpiLoad>(epi_load_tensormap);
            }
            epi_load_pipe_producer_state = collective_epilogue.load(
              epi_load_pipeline, epi_load_pipe_producer_state,
              problem_shape_MNKL, blk_shape, blk_coord, tiled_mma, lane_idx,
              shared_storage.tensors.epilogue,
              epi_load_tensormap,  // 传入 tensormap！
              work_tile_info.reduction_subtile_idx()
            );
          }

          work_tile_info = next_work_tile_info;
          if (increment_pipe) ++tile_scheduler_pipe_consumer_state;
          did_batch_change = curr_batch != work_tile_info.L_idx;

          if (work_tile_info.is_valid() && did_batch_change) {
            // 为新 batch 更新 Epilogue TensorMap
            collective_epilogue.template tensormaps_perform_update<IsEpiLoad>(...);
            __syncwarp();
            collective_epilogue.template tensormaps_cp_fence_release<IsEpiLoad>(...);
          }
        } while (work_tile_info.is_valid());

        collective_epilogue.load_tail(epi_load_pipeline, epi_load_pipe_producer_state);
      }
```

Epilogue Warp 的循环结构与 Mainloop Warp 类似，处理 batch 切换时的 TensorMap 更新。

---

## 6. Kernel 层 operator() 的 Consumer 端

### 6.1 Consumer 初始化与 TensorMap

```cpp
    else if (warp_group_role == WarpGroupRole::Consumer0 || warp_group_role == WarpGroupRole::Consumer1) {
      cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();

      int consumer_warp_group_idx = warp_group_role == WarpGroupRole::Consumer0 ? 0 : 1;
      int32_t const sm_idx = blockIdx.x + (blockIdx.y * gridDim.x);
      int32_t const sm_count = params.hw_info.sm_count;
      bool do_store_tail = false;

      // Get a copy of tensormaps (epilogue store tensormap)
      auto epi_store_tensormap = get<0>(collective_epilogue.store_init(
        params.epilogue, shared_storage.tensormaps.epilogue, sm_count, sm_idx, consumer_warp_group_idx));
```

关键区别在于每个 Consumer 有独立的 Epilogue Store TensorMap。

- store_init 传入 consumer_warp_group_idx（0 或 1），每个 Consumer 从 smem 中获取自己的 TMA store 描述符副本
- 两个 Consumer 交替处理不同 tile，它们的 TMA store 操作可能针对不同的 batch

```cpp
      bool did_batch_change = true;
      constexpr bool IsEpiLoad = false;  // Store, not Load

      if (warp_idx_in_warp_group == 0) {
        collective_epilogue.template tensormaps_perform_update<IsEpiLoad>(
          shared_storage.tensormaps.epilogue, params.epilogue, epi_store_tensormap,
          problem_shape_MNKL, work_tile_info.L_idx, consumer_warp_group_idx);
        __syncwarp();
        collective_epilogue.template tensormaps_cp_fence_release<IsEpiLoad>(
          shared_storage.tensormaps.epilogue, epi_store_tensormap, consumer_warp_group_idx);
      }
```

初始 TensorMap 更新的几个要点：
- IsEpiLoad = false：表示这是 Epilogue Store 的 TensorMap（存储 D）
- 只有 warp_idx_in_warp_group == 0（每个 warp group 的 warp 0）执行更新
- 传入 consumer_warp_group_idx，更新对应 Consumer 的 TensorMap

### 6.2 Consumer 主循环

```cpp
      do {
        if constexpr (IsGroupedGemmKernel) {
          problem_shape_MNKL = append<4>(params.problem_shape.get_problem_shape(work_tile_info.L_idx), 1);
        }
        int32_t curr_batch = work_tile_info.L_idx;

        auto m_coord = idx2crd(work_tile_info.M_idx, shape<2>(gA_mkl));
        auto n_coord = idx2crd(work_tile_info.N_idx, shape<2>(gB_nkl));
        auto l_coord = idx2crd(work_tile_info.L_idx, shape<4>(gB_nkl));
        auto blk_coord = make_coord(m_coord, n_coord, _, l_coord);
        auto work_k_tile_count = TileScheduler::get_work_k_tile_count(work_tile_info, problem_shape_MNKL, blk_shape);

        auto accumulators = partition_fragment_C(tiled_mma, take<0,2>(blk_shape));
```

每个 tile 开始时获取问题形状（Grouped GEMM 每次不同），并计算坐标和 K tile 数。

```cpp
        if (TileScheduler::valid_warpgroup_in_work_tile(work_tile_info)) {
          math_wg_order_barrier.wait();  // Pingpong 交替

          collective_mainloop.mma(
            mainloop_pipeline, mainloop_pipe_consumer_state, accumulators,
            work_k_tile_count, mma_thread_idx,
            shared_storage.tensors.mainloop, params.mainloop
          );

          math_wg_order_barrier.arrive();  // 通知另一个 Consumer

          collective_mainloop.mma_tail(
            mainloop_pipeline, mainloop_pipe_consumer_state, work_k_tile_count
          );

          math_wg_order_barrier.wait();  // 等待做 Epilogue 的轮次

          mainloop_pipe_consumer_state.advance(work_k_tile_count);
        }
```

这段交替逻辑与 Pingpong 的 MathWarpGroupOrderBarrier 一致：
1. wait() → MMA → arrive() → mma_tail() → wait() → Epilogue

```cpp
        // Perform reduction across splits, if needed
        TileScheduler::fixup(
          params.scheduler, work_tile_info, accumulators, NumMmaWarpGroups, consumer_warp_group_idx);

        if (did_batch_change) {
          collective_epilogue.template tensormaps_fence_acquire<IsEpiLoad>(epi_store_tensormap);
        }

        if (TileScheduler::compute_epilogue(work_tile_info, params.scheduler)) {
          auto [epi_load_pipe_consumer_state_next, epi_store_pipe_producer_state_next] =
          collective_epilogue.store(
            epi_load_pipeline, epi_load_pipe_consumer_state,
            epi_store_pipeline, epi_store_pipe_producer_state,
            problem_shape_MNKL, blk_shape, blk_coord,
            accumulators, tiled_mma, mma_thread_idx,
            shared_storage.tensors.epilogue,
            epi_store_tensormap,  // 传入 store tensormap！
            work_tile_info.reduction_subtile_idx()
          );
          epi_load_pipe_consumer_state = epi_load_pipe_consumer_state_next;
          epi_store_pipe_producer_state = epi_store_pipe_producer_state_next;
          do_store_tail = true;
        }
```

这一段完成 fixup、TensorMap fence 与 store 三件事：
1. fixup()：跨 split 的累加器归约。这个 kernel 只接受默认调度器和 GroupScheduler，二者都把这个接口实现成空操作，所以此处实际不做归约；它保留是为了和非 Array 版本共用同一段模板代码。
2. tensormaps_fence_acquire：如果 batch 变了，获取 fence 确保 TensorMap 更新可见
3. store() 传入 epi_store_tensormap，使用更新后的 TMA store 描述符

compute_epilogue 同理：两种调度器都恒返回 true，因为这里的每个工作单元都是完整的输出 tile，不存在需要跳过 epilogue 的部分累加 tile。

### 6.3 Pingpong 跳过 tile 逻辑

```cpp
        // Get next work tile
        auto [next_work_tile_info, increment_pipe] = scheduler.fetch_next_work(
          work_tile_info, tile_scheduler_pipeline, tile_scheduler_pipe_consumer_state);
        if (!next_work_tile_info.is_valid()) {
          cutlass::arch::launch_dependent_grids();
        }
        work_tile_info = next_work_tile_info;
        if (increment_pipe) ++tile_scheduler_pipe_consumer_state;

        // Skip a tile for pingpong
        if (work_tile_info.is_valid()) {
          if constexpr (IsGroupedGemmKernel) {
            problem_shape_MNKL = append<4>(params.problem_shape.get_problem_shape(work_tile_info.L_idx), 1);
          }
          work_k_tile_count = TileScheduler::get_work_k_tile_count(work_tile_info, problem_shape_MNKL, blk_shape);
          mainloop_pipe_consumer_state.advance(work_k_tile_count);

          auto [next_work_tile_info, increment_pipe] = scheduler.fetch_next_work(
            work_tile_info, tile_scheduler_pipeline, tile_scheduler_pipe_consumer_state);
          work_tile_info = next_work_tile_info;
          if (increment_pipe) ++tile_scheduler_pipe_consumer_state;
        }
```

普通 Pingpong 用 advance_to_next_work(NumMmaWarpGroups) 跳过 tile，Array Pingpong 则手动跳过：
1. fetch_next_work 获取下一个 tile
2. mainloop_pipe_consumer_state.advance(work_k_tile_count) 跳过这个 tile 的 pipeline stage
3. 再次 fetch_next_work 获取真正要处理的 tile

这样每个 Consumer 实际处理的是每隔一个 tile（Consumer0: 0, 2, 4...，Consumer1: 1, 3, 5...）。

### 6.4 Batch 切换时的 TensorMap 更新

```cpp
        did_batch_change = curr_batch != work_tile_info.L_idx;
        if (work_tile_info.is_valid() && did_batch_change) {
          if constexpr (IsGroupedGemmKernel) {
            problem_shape_MNKL = append<4>(params.problem_shape.get_problem_shape(work_tile_info.L_idx), 1);
          }
          if (warp_idx_in_warp_group == 0) {
            collective_epilogue.template tensormaps_perform_update<IsEpiLoad>(
              shared_storage.tensormaps.epilogue, params.epilogue, epi_store_tensormap,
              problem_shape_MNKL, work_tile_info.L_idx, consumer_warp_group_idx);
            __syncwarp();
            collective_epilogue.template tensormaps_cp_fence_release<IsEpiLoad>(
              shared_storage.tensormaps.epilogue, epi_store_tensormap, consumer_warp_group_idx);
          }
        }
```

如果切换到新 batch，Warp 0 更新 Epilogue Store TensorMap。

### 6.5 Store Tail 与 Pipeline 推进

```cpp
        auto [epi_load_pipe_consumer_state_next_, epi_store_pipe_producer_state_next_] =
        collective_epilogue.store_tail(
          epi_load_pipeline, epi_load_pipe_consumer_state,
          epi_store_pipeline, epi_store_pipe_producer_state
        );

        epi_load_pipe_consumer_state = epi_load_pipe_consumer_state_next_;
        epi_store_pipe_producer_state = epi_store_pipe_producer_state_next_;
        epi_load_pipe_consumer_state.advance(c_tile_count);
        epi_store_pipe_producer_state.advance(d_tile_count);

        math_wg_order_barrier.arrive();  // 通知另一个 Consumer

      } while (work_tile_info.is_valid());
```

循环末尾收尾三条数据 pipeline：store_tail 发出剩余的 TMA store，两条 pipeline state 按 C、D 的 tile 数前进，最后 arrive MathWarpGroupOrderBarrier 把 Epilogue 的轮次让给另一个 Consumer。这就是 Pingpong 交替收尾的标准动作。

---

## 7. TensorMap 运行时更新机制深度剖析

### 7.1 TensorMap 生命周期

```
1. 主机端：创建模板 TensorMap（描述符模板）
2. Kernel 启动：模板 TensorMap 存储在全局内存
3. tensormaps_init：每个 SM 从全局内存复制模板到共享内存
4. tensormaps_perform_update：用当前 batch 信息更新 smem 中的 TensorMap
5. tensormaps_cp_fence_release：释放 fence，让 TMA 硬件看到更新
6. tensormaps_fence_acquire：在使用 TensorMap 前获取 fence
7. TMA 指令使用更新后的 TensorMap
8. 切换 batch 时回到步骤 4
```

### 7.2 fence 的作用

TMA 硬件会缓存 TensorMap。当 device 端修改 TensorMap 后，需要通过 fence 操作：
1. cp_fence_release：通知 TMA 硬件丢弃缓存的旧 TensorMap，重新从 smem 加载
2. fence_acquire：确保 TMA 硬件已经看到了新的 TensorMap

### 7.3 每个 SM 的 TensorMap 副本

```cpp
  auto input_tensormaps = collective_mainloop.tensormaps_init(
    params.mainloop, shared_storage.tensormaps.mainloop, sm_count, sm_idx);
```

- sm_count：SM 总数
- sm_idx：当前 SM 索引

每个 SM 有自己的 TensorMap 副本，避免多 CTA 同时修改同一个 TensorMap 导致竞争。

### 7.4 Per-Consumer 的 Epilogue Store TensorMap

```cpp
  auto epi_store_tensormap = get<0>(collective_epilogue.store_init(
    params.epilogue, shared_storage.tensormaps.epilogue, sm_count, sm_idx, consumer_warp_group_idx));
```

传入 consumer_warp_group_idx（0 或 1），每个 Consumer 有独立的 Epilogue Store TensorMap。两个 Consumer 交替处理不同 tile，可能同时处理不同 batch 的 TMA store。

### 7.5 CollectiveMainloop 与 CollectiveEpilogue 的 TensorMap 接口

前面几节反复出现 tensormaps_init、tensormaps_perform_update 这类调用，它们都是 CollectiveMainloop（sm90_mma_array_tma_gmma_ss_warpspecialized.hpp）和 CollectiveEpilogue（sm90_epilogue_array_tma_warpspecialized.hpp）提供的成员函数。

复数前缀 tensormaps_（tensormaps_init、tensormaps_perform_update、tensormaps_cp_fence_release、tensormaps_fence_acquire）操作的是 TensorMap 描述符本身，也就是 smem 里那份 TMA descriptor。单数前缀 tensors_（tensors_perform_update）操作的是 CuTe 张量对象。

#### 7.5.1 load_init

```cpp
  load_init(ProblemShape_MNKL const& problem_shape_MNKL, Params const& mainloop_params) const {
    auto [M,N,K,L] = problem_shape_MNKL;
    const int32_t init_L = 1;

    Tensor mA_mkl = mainloop_params.tma_load_a.get_tma_tensor(make_shape(M,K,init_L));  // (m,k,l)
    Tensor mB_nkl = mainloop_params.tma_load_b.get_tma_tensor(make_shape(N,K,init_L));  // (n,k,l)

    Tensor gA_mkl = local_tile(mA_mkl, TileShape{}, make_coord(_,_,_), Step<_1, X,_1>{});
    Tensor gB_nkl = local_tile(mB_nkl, TileShape{}, make_coord(_,_,_), Step< X,_1,_1>{});
    return cute::make_tuple(gA_mkl, gB_nkl);
  }
```

load_init 在每次进 tile 时调用，用当前 problem_shape_MNKL 里的 M、N、K 建出这一份 tile 的 CuTe 张量视图，返回 gA_mkl、gB_nkl。注意模板里把 L 固定成 init_L = 1：它只建单 batch 的张量，真正的 batch 定位交给描述符的基址（tensormaps_replace_global_address）。local_tile 把整张矩阵切成 tile 网格，坐标用下划线占位，等 load() 时再按 tile 坐标切片。这个函数只算张量布局，完全不写描述符。

#### 7.5.2 tensormaps_init

```cpp
  tensormaps_init(Params const& mainloop_params, TensorMapStorage& shared_tensormaps,
                  int32_t sm_count, int32_t sm_idx) {
    cute::TmaDescriptor* gmem_tensormap = reinterpret_cast<cute::TmaDescriptor*>(mainloop_params.tensormaps);
    cute::TmaDescriptor* tma_desc_a = &gmem_tensormap[sm_idx];
    cute::TmaDescriptor* tma_desc_b = &gmem_tensormap[sm_idx + sm_count];

    if (cute::elect_one_sync()) {
      Tensor pA_tensormap = make_tensor(mainloop_params.tma_load_a.get_tma_descriptor(), Int<1>{}, Int<1>{});
      Tensor sA_tensormap = make_tensor(make_smem_ptr(&shared_tensormaps.smem_tensormap_A), Int<1>{}, Int<1>{});
      // B 同理
      copy(recast<uint128_t>(pA_tensormap), recast<uint128_t>(sA_tensormap));
      copy(recast<uint128_t>(pB_tensormap), recast<uint128_t>(sB_tensormap));
    }
    __syncwarp();
    return cute::make_tuple(tma_desc_a, tma_desc_b);
  }
```

tensormaps_init 完成描述符的第一次落地：把主机端建好的模板 TensorMap 从全局内存拷进共享内存。gmem 里的模板按 SM 排布，&gmem_tensormap[sm_idx] 是本 SM 的 A 模板，[sm_idx + sm_count] 是 B 模板，每个 SM 各拷一份，7.3 讲的 per-SM 副本就来源于这个下标偏移。拷贝由 elect_one_sync 选出的单个线程完成，recast<uint128_t> 是为了用 128 位整块搬运。函数返回的是 gmem 里两个模板的指针（tma_desc_a、tma_desc_b），后面 fence 操作要对这两个地址发指令。所有修改改的都是 smem 里这份副本，gmem 模板保持不动。

#### 7.5.3 tensormaps_perform_update 与 replace_global_address

```cpp
  tensormaps_perform_update(TensorMapStorage& shared_tensormaps, Params const& mainloop_params,
                            cute::tuple<TensorMapA, TensorMapB> const& input_tensormaps,
                            ProblemShape_MNKL problem_shape_mnkl, int32_t next_batch) {
    if (cute::elect_one_sync()) {
      tensormaps_replace_global_address(shared_tensormaps, mainloop_params, next_batch);
      if constexpr (IsGroupedGemmKernel) {
        tensormaps_replace_global_tensor_properties(shared_tensormaps,
          mainloop_params, next_batch, problem_shape_mnkl);
      }
    }
  }

  tensormaps_replace_global_address(TensorMapStorage& shared_tensormaps, Params const& mainloop_params,
                                    int32_t next_batch) {
    cute::tma_descriptor_replace_addr_in_shared_mem(shared_tensormaps.smem_tensormap_A,
                                                    mainloop_params.ptr_A[next_batch]);
    cute::tma_descriptor_replace_addr_in_shared_mem(shared_tensormaps.smem_tensormap_B,
                                                    mainloop_params.ptr_B[next_batch]);
  }
```

tensormaps_perform_update 是换 batch 时真正改描述符的入口。它先无条件调 replace_global_address，用 mainloop_params.ptr_A[next_batch]、ptr_B[next_batch] 这两个指针数组里的地址替换 smem 描述符的基址，这就是 Ptr-Array 的全部更新内容，地址换掉，形状和步幅不动。只有在 IsGroupedGemmKernel 为真时，才额外调 replace_global_tensor_properties。两个 replace 都由 elect_one_sync 选出的单线程执行，因为改描述符只是写几个字段，不需要整个 warp 参与。

#### 7.5.4 tensormaps_replace_global_tensor_properties

```cpp
  tensormaps_replace_global_tensor_properties(TensorMapStorage& shared_tensormaps, Params const& mainloop_params,
                                              int32_t next_group, ProblemShape_MNKL problem_shape_mnkl) {
    const uint32_t M = get<0>(problem_shape_mnkl);
    const uint32_t N = get<1>(problem_shape_mnkl);
    const uint32_t K = get<2>(problem_shape_mnkl);

    Tensor tensor_a = make_tensor(ptr_A, make_shape(M,K,Int<1>{}), mainloop_params.dA[next_group]);
    Tensor tensor_b = make_tensor(ptr_B, make_shape(N,K,Int<1>{}), mainloop_params.dB[next_group]);

    cute::detail::fill_tma_gmem_shape_stride(mainloop_params.tma_load_a, tensor_a, prob_shape_A, prob_stride_A);
    cute::detail::fill_tma_gmem_shape_stride(mainloop_params.tma_load_b, tensor_b, prob_shape_B, prob_stride_B);
    // 把 stride 从元素单位换成字节单位
    for (uint64_t& stride : prob_stride_A) stride = (stride * sizeof_bits_v<InternalElementA>) / 8;

    cute::tma_descriptor_replace_dims_strides_in_shared_mem(shared_tensormaps.smem_tensormap_A,
                                                            prob_shape_A, prob_stride_A);
    cute::tma_descriptor_replace_dims_strides_in_shared_mem(shared_tensormaps.smem_tensormap_B,
                                                            prob_shape_B, prob_stride_B);
  }
```

这是 Grouped 模式才走的函数。每个 group 的 M、N、K 和步幅都不同，光换基址不够，形状也得跟着改。它用当前 group 的 M/N/K 和 dA[next_group]、dB[next_group] 步幅造出张量，fill_tma_gmem_shape_stride 把形状和元素步幅填进数组，再乘 sizeof_bits/8 换成 TMA 要求的字节步幅，最后 replace_dims_strides_in_shared_mem 一次性替换 smem 描述符的维度和步幅。Ptr-Array 模式下这个函数根本不会被调用，因为所有 batch 形状一样，只用得上换基址。

#### 7.5.5 tensormaps_cp_fence_release 与 tensormaps_fence_acquire

```cpp
  tensormaps_cp_fence_release(TensorMapStorage& shared_tensormaps,
                              cute::tuple<TensorMapA, TensorMapB> const& input_tensormaps) {
    if (cute::elect_one_sync()) {
      cute::tma_desc_commit_group();
      cute::tma_desc_wait_group();
    }
    // 整个 warp 都要执行，指令是按 warp 对齐的
    tma_descriptor_cp_fence_release(get<0>(input_tensormaps), shared_tensormaps.smem_tensormap_A);
    tma_descriptor_cp_fence_release(get<1>(input_tensormaps), shared_tensormaps.smem_tensormap_B);
  }

  tensormaps_fence_acquire(cute::tuple<TensorMapA, TensorMapB> const& input_tensormaps) {
    cute::tma_descriptor_fence_acquire(get<0>(input_tensormaps));
    cute::tma_descriptor_fence_acquire(get<1>(input_tensormaps));
  }
```

改完描述符后必须过两道 fence 才能安全用。cp_fence_release 先让单线程 commit 并等待当前的 TMA 描述符更新组完成（tma_desc_commit_group / wait_group），再对 A、B 两份描述符发 cp.async.bulk 的释放 fence。释放 fence 的语义是通知 TMA 硬件丢掉缓存的旧描述符、重新从 smem 读（7.2 的机制）。这一步整个 warp 都要执行，因为 fence 指令在硬件上按 warp 对齐，注释里专门强调。fence_acquire 是配对的获取端，在真正用描述符发搬运之前调用，确保硬件已经看到更新后的内容。

#### 7.5.6 tensors_perform_update（Ptr-Array 下为空操作）

```cpp
  InputTensors
  tensors_perform_update(InputTensors const& input_tensors, Params const& mainloop_params,
                         ProblemShape_MNKL problem_shape_mnkl, int32_t next_batch) {
    return input_tensors;
  }
```

这是单数版本的 tensors_（没有 map），操作对象是 load_init 返回的张量视图，不是描述符。在 mainloop 里它是个空实现，原样返回 input_tensors。它存在的意义是给 Grouped 变体一个钩子：group 换了、M/N/K 变了，需要用新形状重切张量视图时，派生实现才在这里做事。Ptr-Array 和本文的 kernel 直接用它这个默认实现，什么也不做，所以 5.8 的 Consumer1 初始化里看不到任何张量重切，也就解释了那段为什么不涉及描述符修改。

#### 7.5.7 CollectiveEpilogue 的对应接口

epilogue 侧是同一套名字，作用于输出侧（C 的 load、D 的 store）的描述符，代码在 sm90_epilogue_array_tma_warpspecialized.hpp。两个通用函数都带一个 IsLoad 模板参数，用来在 C（源）和 D（目标）两条路径间切换。

```cpp
  store_init(Params const& params, TensorMapStorage& shared_tensormaps,
             int32_t sm_count, int32_t sm_idx, int32_t warp_group_idx) {
    int warp_idx_in_warp_group = canonical_warp_idx_sync() % NumWarpsPerWarpGroup;
    if (warp_idx_in_warp_group == 0) {
      constexpr bool IsLoad = false;
      auto store_tensormaps = tensormaps_init<IsLoad>(params, shared_tensormaps, sm_count, sm_idx, warp_group_idx);
      return store_tensormaps;
    }
    return cute::make_tuple((TmaDescriptor*)nullptr);
  }
```

store_init 给每个 Consumer 初始化它自己那份 Epilogue Store TensorMap。和 mainloop 侧不同，它只让每个 warp group 里的第 0 个 warp 做初始化（warp_idx_in_warp_group == 0），因为只有一个 warp 负责发 TMA store。它内部调 tensormaps_init<false>，把 D 的模板拷贝 smem 副本 smem_tensormap_D[warp_group_idx]，下标带 warp_group_idx，这就是 7.4 讲的 per-consumer 副本。返回的句柄只有这个 warp 拿到，其他 warp 返回 nullptr。

```cpp
  tensormaps_perform_update(TensorMapStorage& shared_tensormaps, Params const& params,
                            cute::TmaDescriptor const* tensormap, ProblemShape_MNKL problem_shape_mnkl,
                            int32_t next_batch, int32_t warp_group_idx) {
    if (cute::elect_one_sync()) {
      tensormaps_replace_global_address<IsLoad>(shared_tensormaps, params, next_batch, warp_group_idx);
      if constexpr (IsGroupedGemmKernel) {
        tensormaps_replace_global_tensor_properties<IsLoad>(
            shared_tensormaps, params, next_batch, problem_shape_mnkl, warp_group_idx);
      }
    }
  }
```

结构和 mainloop 侧一模一样：先换基址（Ptr-Array），Grouped 再换形状步幅，都要带 warp_group_idx 定位到自己那份 D 描述符。区别只在操作的是 C/D 的描述符。cp_fence_release 和 fence_acquire 的语义也相同，同样带 IsLoad 分流，由 Consumer 在 batch 切换时（6.4）对自己那份副本调用。

输入侧和输出侧分开维护的原因在这里看得很清楚：load 路径的 A/B 描述符由 Mainloop Warp 统一维护，所有 Consumer 共用一份，靠 per-SM 副本避免跨 CTA 竞争；store 路径的 D 描述符每个 Consumer 各一份（smem_tensormap_D[warp_group_idx]），靠 per-consumer 副本避免同 CTA 内两个 Consumer 抢同一份描述符。

### 7.6 GroupScheduler 如何跨 group 分发 tile

前面几节讲的都是单个 group 内部如何按 batch 更新 TensorMap。Grouped GEMM 真正和普通 Pingpong 分道扬镳的地方在调度器：它要把形状各不相同的多个 group 的 tile 拼成一条统一的任务流，再分给所有 CTA。Grouped GEMM 专用调度器是 PersistentTileSchedulerSm90Group，代码位于 sm90_tile_scheduler_group.hpp。

#### 7.6.1 把多个 group 摊平成一条线性任务流

普通 Pingpong 的静态调度器把整个问题看成一个 tiles_M × tiles_N 的二维 tile 网格，grid 尺寸直接等于 tile 数。Grouped GEMM 里每个 group 的 tiles_M × tiles_N 都不一样，没法用一个二维网格表示。调度器的做法是先算每个 group 内部的 tile 数，再累加成一个总 tile 数：

```cpp
    for (int group = 0; group < groups; group++) {
      auto ctas_along_m = ceil_div(shape<0>(host_problem_shape(group)), shape<0>(cta_shape));
      auto ctas_along_n = ceil_div(shape<1>(host_problem_shape(group)), shape<1>(cta_shape));
      auto problem_blocks_m = round_up(ctas_along_m, get<0>(cluster_shape));
      auto problem_blocks_n = round_up(ctas_along_n, get<1>(cluster_shape));
      total_ctas += problem_blocks_m * problem_blocks_n;
    }
```

total_ctas 是所有 group 的 tile 数之和，也就是整条任务流的长度。grid 按 min(sm_count, total_ctas) 个 CTA 启动，一维线性编号，cluster 只在最内维出现一个。之后某个 CTA 拿到的线性下标 linear_idx 落在 [0, total_ctas) 里，代表整条流里的第几个 tile，和它属于哪个 group、哪个 (m, n) 无关。这就是「摊平」：二维 tile 坐标和 group 归属都被编码进一个一维下标里，由调度器负责翻译回来。

#### 7.6.2 GroupInfo 缓存与每个 group 的几何

要把线性下标翻译回 (M_idx, N_idx, group_idx)，需要知道每个 group 在流里的起点和 tile 数。调度器用一个 GroupInfo 结构缓存当前正在处理的 group：

```cpp
  struct GroupInfo {
    int group_idx = 0;               // 当前 group
    uint64_t start_linear_idx = 0;   // 该 group 在流里的起始下标
    uint64_t total_tiles = 0;        // 该 group 的 tile 数
    uint64_t problem_blocks_along_raster_order = 0;
    int32_t log_swizzle_size = 0;    // 该 group 的 swizzle 指数
  } current_group_info_;
```

start_linear_idx + total_tiles 就是「当前 group 的 tile 全部结束」的流位置。只要新的 linear_idx 仍小于这个边界，说明还在同一个 group 里，直接用 linear_idx - start_linear_idx 算出 group 内的局部下标，再走和普通调度器一样的 swizzle 逻辑得到 (m, n)。这一步和普通静态调度器几乎一致，区别只是把全局下标减去 group 起点。

#### 7.6.3 跨 group 时用一个 warp 做前缀和跳跃

难点在 linear_idx 越过当前 group 边界的时候。这时调度器要找出「线性下标的这个位置，落在第几个 group」，而每个 group 的 tile 数和几何都得现场算。get_work_idx_m_and_n 用了一整个 warp 来并行处理这件事：

```cpp
    if (linear_idx >= group_info.total_tiles + group_info.start_linear_idx) {
      group_info.group_idx += lane_idx;              // 32 个 lane 各探一个 group
      for ( ; ; group_info.group_idx += NumThreadsPerWarp) {
        // ... 每个 lane 用自己的 group 重算 total_tiles ...
        auto curr_total_tiles = group_info.total_tiles;
        // 32 个 lane 的 total_tiles 做 warp 内前缀和
        for (int i = 1; i < NumThreadsPerWarp; i *= 2) {
          auto n = __shfl_up_sync(0xffffffff, curr_total_tiles, i);
          curr_total_tiles = lane_idx >= i ? curr_total_tiles + n : curr_total_tiles;
        }
        group_info.start_linear_idx += curr_total_tiles - group_info.total_tiles;
        // 找出第一个「自己的区间覆盖 linear_idx」的 lane
        uint32_t thread_succeed = __ballot_sync(0xffffffff,
            linear_idx < group_info.start_linear_idx + group_info.total_tiles);
        if (thread_succeed) {
          int first = __ffs(thread_succeed) - 1;
          group_info.group_idx      = __shfl_sync(0xffffffff, group_info.group_idx, first);
          group_info.start_linear_idx = __shfl_sync(0xffffffff, group_info.start_linear_idx, first);
          group_info.total_tiles    = __shfl_sync(0xffffffff, group_info.total_tiles, first);
          // ...
          break;
        }
        // 没找到就把 start_linear_idx 推到最后再跳一轮
        group_info.start_linear_idx = __shfl_sync(0xffffffff,
            group_info.start_linear_idx + group_info.total_tiles, NumThreadsPerWarp - 1);
      }
    }
```

把这套流程拆开看：

1. 32 个 lane 一次性探 32 个 group，各自算出自己负责的 group 的 tile 数。
2. 用 __shfl_up_sync 做一趟 butterfly 前缀和，让每个 lane 得到「从这一批 group 开头算起、到它为止」累积的 tile 数。start_linear_idx 加上「本 lane 之前的累积」就是这一批里每个 group 的起点。
3. __ballot_sync 收集所有 lane 的「我的区间是否覆盖 linear_idx」，__ffs 取第一个命中的 lane，再用 __shfl_sync 把那一组的 group_idx、start_linear_idx、total_tiles、swizzle 广播给整个 warp。
4. 如果这一批 32 个 group 都还没走到 linear_idx，就把 start_linear_idx 推到这批末尾，跳过 32 个 group 再来一轮，直到命中或超出 group 总数（超出则返回无效 tile，表示这条持久化任务流已耗尽）。

这就是跨 group 的核心：一个 warp 用 SIMD 的方式批量算前缀和、批量判断落在哪个 group，把「线性下标 → group」这一步的代价压到几次 warp shuffle 里。cached_problem_shapes_[2] 则是把相邻 group 的形状做成双缓冲，每轮迭代平移一格，避免重复从全局内存读 group 形状（cached_problem_shapes[0] = cached_problem_shapes[1]，再预取下一组的形状到 [1]）。

#### 7.6.4 持久化步长与任务流的推进

调度器是持久化的：grid 上的 CTA 数远少于 tile 数，每个 CTA 算完一个 tile 后要「隔一段」取下一个。步长就是 grid 上的 CTA 总数：

```cpp
  advance_to_next_work(...) {
    current_work_linear_idx_ += total_grid_size_ * uint64_t(advance_count);
    auto work_tile = get_current_work_for_linear_idx(current_work_linear_idx_);
    // ... producer_acquire 后写入响应槽 ...
  }
```

current_work_linear_idx_ 初值是 blockIdx.x + blockIdx.y * gridDim.x（或按 raster order 的对称式），之后每次都加 total_grid_size_。这意味着第 i 个 CTA 处理的是流里 i, i+G, i+2G, ... 这些位置（G 是 grid 大小），和普通持久化调度器完全一样，区别只是这条流里混合了所有 group 的 tile。跨 group 的「跳跃」就发生在 get_current_work_for_linear_idx 调用 7.6.3 那段前缀和逻辑时：当 current_work_linear_idx_ 落进下一个 group 的区间，GroupInfo 就跟着前移。

advance_count 通常是 1，但在 Pingpong 的跳 tile 场景里，另一个 Consumer 会一次推进两格（见 6.3），让两个 Consumer 交替吃流里相邻的 tile。

#### 7.6.5 8 级 Scheduler Pipeline 与专职 Scheduler Warp 的分工

```cpp
  static constexpr auto TileSchedulerStages = 8;
```

普通 Pingpong 的调度器深度为 0，因为它的 grid 尺寸等于 tile 数，没有跨 group 的调度，每个 CTA 只在开跑时算一次 initial_work_tile_info。Grouped GEMM 的调度要在设备端反复做前缀和、重算每个 group 的几何，如果让每个 Consumer 在算完一个 tile 后现场算下一份坐标，group 切换那一下就会停住整条流水。

8 级 pipeline 加专职 Scheduler Warp 正是为了把这个代价藏起来。Warp 3 只干一件事：不停调用 advance_to_next_work，把未来若干份 WorkTileInfo 提前算好、推进 scheduler pipeline 的响应槽（PipelineAsync 的 8 个 stage，每份工作占一格）。这样跨 group 那一下的 warp 前缀和由这条 warp 提前算完，Consumer 侧 fetch_next_work 只是 consumer_wait 等一等、从 smem 响应槽里读现成的坐标，不会因为换 group 而停顿。8 级深度给的余量是「最多能领先 8 个 tile」，足够覆盖一次 group 切换的前缀和计算。

#### 7.6.6 和普通 Pingpong 调度的对照

| 维度 | 普通 Pingpong | Grouped Pingpong |
|------|---------------|------------------|
| 调度器 | 静态持久调度器 | PersistentTileSchedulerSm90Group |
| 任务空间 | 二维 tiles_M × tiles_N | 所有 group 摊平成一维流 |
| 跨 group | 无 | warp 前缀和跳跃（7.6.3） |
| 每 group 几何 | 全局唯一 | GroupInfo 逐 group 重算 |
| 调度 pipeline 深度 | 0 | 8 |
| 谁算坐标 | Consumer 自己 | 专职 Scheduler Warp 预算好写 smem |
| 持久化步长 | grid 大小 | grid 大小（相同） |

调度部分是 Grouped GEMM 相对普通 Pingpong 多出来的真正新逻辑；batch 切换那部分（每个 group 内的 TensorMap 更新）则是 Array 相对普通 GEMM 多出来的逻辑。两者正交：调度器负责「算哪个 tile 属于哪个 group」，TensorMap 更新负责「算这个 tile 时用哪套描述符」。

#### 7.6.7 TileScheduler 各函数的作用

Scheduler 和 kernel 之间靠一组函数接口协作。下面按 kernel 里的调用顺序，逐个说清楚每个函数在什么时候被谁调用、做了什么。

initial_work_tile_info 在 kernel 刚启动、还没进主循环时调用一次，返回本 CTA 的第一份工作。它内部把 blockIdx 换算成线性下标 current_work_linear_idx_，再调用 get_current_work_for_linear_idx 得到 WorkTileInfo。和 advance_to_next_work 的区别是它不推进 pipeline，只在真正的生产者 Warp（Warp 3）上算初值。

get_current_work_for_linear_idx 是纯计算函数，输入一个线性下标，输出对应的 WorkTileInfo。它先用 7.6.3 的二分/前缀和逻辑判断这个下标落在哪个 group（得到 GroupInfo），再调用 get_work_idx_m_and_n 把这个 group 内部的局部下标拆成 M 方向、N 方向的 tile 坐标，最后填进 WorkTileInfo（含 group 的 L_idx）。Warp 前缀和的「跨 group 跳跃」就发生在这里。

advance_to_next_work 是生产者侧函数，只有 Scheduler Warp（Warp 3）调用。它把 current_work_linear_idx_ 加上 total_grid_size_ * advance_count，再用 get_current_work_for_linear_idx 算出下一份工作，然后 producer_acquire 拿到一个空的响应槽、把 WorkTileInfo 写进去、producer_commit 标记这格就绪（对应 7.6.5 的 PipelineAsync 8 级）。advance_count 通常是 1；Pingpong 跳 tile 时另一个 Consumer 会传 2，让两个 Consumer 吃流里相邻的 tile。

fetch_next_work 是消费者侧函数，两个 Consumer 在自己主循环里调用。它先 consumer_wait 等对应响应槽就绪，读出 Scheduler Warp 预算好的 WorkTileInfo，再 consumer_release 把槽还回去，让生产者可以继续往前写。返回的 increment_pipe 告诉调用方本次要不要自己推进 tile_scheduler_pipe_consumer_state（跳 tile 场景下由另一个 Consumer 推进，自己就不推）。

get_work_k_tile_count 返回这个 work tile 在 K 方向要做多少个 k-tile，等于 ceil_div(K, tile_K)，也就是该 group 的完整 K 长度对应的数量。它在 Consumer1 特殊初始化（5.8）里用来把 mainloop pipeline state 一次推进这个 tile 的整个 K 长度，跳过对前一个 Consumer 已处理 tile 的等待。

get_work_k_tile_start 返回这个 work tile 的 K 起点，普通 GEMM 里恒为 0。保留它是为了契合 split-K 这类需要从中间 K 起算的调度策略；本文的 Grouped Pingpong 恒从 0 开始。

valid_warpgroup_in_work_tile 判断当前 warp group 是否参与这份工作。Pingpong 里两个 Consumer 分工不同、都有效，所以恒返回 true；Cooperative 里用它标记只有部分 warp group 参与的情况。

compute_epilogue 判断这份工作做完后要不要跑 epilogue。恒返回 true，因为每个 tile 都要写回结果；保留接口是给某些只需要累加、不落盘的调度变体用。

fixup 是给派生调度器留的钩子，默认空实现。Scheduler Warp 在每次算完工作后可以调用它做额外的指针修正，本文的 Grouped 调度器不需要，所以是 no-op。

continue_current_work 判断当前线程是否要在同一个 tile 上继续干下一段 K（split-K 用）。Pingpong 的 Grouped 变体恒返回 false，每个 tile 一次做完。

把这几类分一下：get_current_work_for_linear_idx、get_work_idx_m_and_n 是纯坐标换算；advance_to_next_work、initial_work_tile_info 是生产者入口；fetch_next_work 是消费者入口；get_work_k_tile_count、valid_warpgroup_in_work_tile、compute_epilogue、fixup、continue_current_work 是给 kernel 做分支判断的小查询。真正体现 Grouped 特殊性的只有 get_current_work_for_linear_idx 里的跨 group 前缀和，其余接口都沿用普通持久调度器的形状。

---

## 8. 端到端执行流程总结

### 8.1 主机端流程

```
1. 用户定义类型、PtrArray/Grouped ProblemShape、KernelPtrArrayTmaWarpSpecializedPingpong
2. CollectiveBuilder 生成 CollectiveMainloop 和 CollectiveEpilogue（支持 TensorMap 更新）
3. 组装 GemmKernel = GemmUniversal<ProblemShape, CM, CE, void/GroupScheduler>
4. 构造 Arguments，调用 initialize()：
   a. to_underlying_arguments() 构建模板 TMA 描述符和 scheduler 参数
   b. 分配 workspace（epilogue + mainloop TMA 模板 + scheduler）
   c. initialize_workspace() 初始化 workspace
5. 调用 run()：计算 grid 形状，启动 kernel（384 threads/CTA）
```

### 8.2 设备端流程

```
1. 线程索引计算，确定角色

2. [无 TMA 预取]  ← 与 Pingpong 的区别

3. Pipeline 初始化：
   - TileSchedulerPipeline (8 stages, GroupScheduler 模式)
   - MainloopPipeline / EpiLoadPipeline / EpiStorePipeline
   - LoadWarpOrderBarrier / MathWarpGroupOrderBarrier

4. 寄存器重分配

5. Consumer1 跳过 Consumer0 的 tile + pipeline state

6. Cluster 同步 + wait_on_dependent_grids

7. Scheduler 初始化（GroupScheduler 模式需要 scheduler_response）

8. 获取初始工作 tile + 问题形状（per-batch）

9. Producer Warp Group 执行：
   a. Warp 3 (Scheduler): 循环推进调度器（GroupScheduler 模式）
   b. Warp 0 (Mainloop Load):
      - tensormaps_init: 复制模板 TMA 描述符到 smem
      - tensormaps_perform_update: 更新为 batch 0
      - tensormaps_cp_fence_release
      do {
        - valid_warpgroup_in_work_tile 检查
        - 如果 batch 变了: tensors_perform_update + tensormaps_fence_acquire
        - load() with input_tensormaps
        - load_order_barrier.arrive() (首次)
        - fetch_next_work
        - 如果切换 batch: tensormaps_perform_update + cp_fence_release
      } while valid
      load_tail()
   c. Warp 1 (Aux Load): 可选辅助加载（类似 Mainloop）
   d. Warp 2 (Epilogue Load):
      - load_init + tensormaps_perform_update + cp_fence_release
      - load_order_barrier.wait()
      do {
        - compute_epilogue 检查
        - 如果 batch 变了: tensormaps_fence_acquire
        - load() with epi_load_tensormap
        - fetch_next_work
        - 如果切换 batch: tensormaps_perform_update + cp_fence_release
      } while valid
      load_tail()

10. Consumer0 + Consumer1 交替执行：
    - 初始化: store_init + tensormaps_perform_update (per-consumer) + cp_fence_release
    do {
      - 获取 per-batch problem_shape (Grouped GEMM)
      - valid_warpgroup_in_work_tile 检查
      - math_wg_order_barrier.wait()  ← Pingpong 交替
      - mma() with mma_thread_idx
      - math_wg_order_barrier.arrive()
      - mma_tail()
      - math_wg_order_barrier.wait()  ← 等 Epilogue 轮次
      - pipeline advance
      - fixup()  ← 跨 split 归约（默认/Group 调度器下为空操作）
      - tensormaps_fence_acquire (如果 batch 变了)
      - compute_epilogue 检查
      - store() with epi_store_tensormap
      - fetch_next_work
      - Pingpong 跳过 tile: advance + fetch_next_work
      - 如果切换 batch: tensormaps_perform_update + cp_fence_release (warp 0)
      - store_tail()
      - pipeline advance (×2 for Pingpong)
      - math_wg_order_barrier.arrive()
    } while valid

11. Kernel 结束
```

### 8.3 Array Pingpong 与 Pingpong 的完整对比

| 特性 | Pingpong | Array Pingpong |
|------|----------|----------------|
| ProblemShape | Shape<M,N,K,L> | ArrayProblemShape / GroupProblemShape |
| GEMM 模式 | kGemm / kBatched | kArray / kGrouped |
| 每 batch 形状 | 相同 | 可以不同 |
| TMA 描述符 | 主机端构建 | 运行时更新 |
| TMA 预取 | 有 | 无 |
| GDC | 支持 | 强制关闭 |
| Scheduler stages | 0 | 8 |
| SchedulerResponse | 无 | 有 (smem 中) |
| TensorMapStorage | 无 | 有 (smem) |
| Per-Consumer TensorMap | N/A | 有 (store) |
| ProducerWarpRole | Mainloop/Warp1/Epilogue/Aux | Mainloop/Aux/Epilogue/Scheduler |
| batch 切换处理 | N/A | tensormaps_perform_update + fence |
| workspace | epilogue + scheduler | epilogue + mainloop TMA + scheduler |

---

## 结语

CUTLASS SM90 GEMM Array TMA WarpSpecialized Pingpong 算子是 Pingpong 的 Ptr-Array/Grouped GEMM 扩展，融合了三类技术：

1. Pingpong 双 Consumer 交替：沿用 Pingpong 的 MathWarpGroupOrderBarrier 机制，2 个 Consumer 交替处理不同 tile，隐藏 Epilogue 延迟。

2. Ptr-Array/Grouped GEMM：Ptr-Array 各 batch 共享 M、N、K 和 stride、只换指针；Grouped 则每个 group 有独立的 M、N、K 和 stride。两者都通过 ProblemShape::get_problem_shape(L_idx) 在运行时取得当前 batch/group 的形状。

3. TensorMap 运行时更新：通过 tensormaps_init → tensormaps_perform_update → tensormaps_cp_fence_release → tensormaps_fence_acquire 四步操作，在 device 端动态更新 TMA 描述符，避免为每个 batch 在主机端构建描述符的开销。

4. Per-Consumer TensorMap：每个 Consumer 有独立的 Epilogue Store TensorMap，支持两个 Consumer 同时处理不同 batch 的 TMA store。

5. Grouped GEMM 调度：PersistentTileSchedulerSm90Group 把所有 group 的 tile 摊平成一维线性任务流，跨越 group 边界时用一个 warp 做前缀和定位目标 group，再配合 8 级 Scheduler Pipeline 和专职 Scheduler Warp 把跨 group 的坐标计算提前预算好、写进 smem 响应槽。

6. 两层正交的切换逻辑：调度器负责「某个 tile 属于哪个 group」，TensorMap 运行时更新负责「算这个 tile 时用哪套描述符」，两者分别解决 group 间分发和 group 内批量寻址。

这个算子适合低延迟的批量/分组 GEMM 场景，例如 Transformer 中的多头注意力计算、混合专家（MoE）层的批量矩阵乘等。理解它需要掌握 Pingpong 的全部概念，外加 TensorMap 运行时更新机制和 Ptr-Array/Grouped GEMM 的调度方式。
