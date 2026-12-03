---
title: Cutlass 学习笔记（八）SM90 GEMM TMA WarpSpecialized
date: 2025-09-03 12:00:00
tags: [CUTLASS, GEMM]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 CUTLASS 的 sm90_gemm_tma_warpspecialized 算子，拆解 Producer/Consumer 分工、TMA 加载、WGMMA 计算与异步流水线的实现细节
published: true
render:
  math: mathjax
---

[sm90_gemm_tma_warpspecialized](https://github.com/NVIDIA/cutlass/blob/v4.5.0/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp) 是 CUTLASS 在 Hopper 上最基础的一款 warp-specialized GEMM 算子。它把一个 CTA 拆成两类角色：Producer warp 只负责用 TMA 把 A、B 或 C 从全局内存搬进共享内存，Consumer warp group 只负责用 WGMMA 从共享内存取数做矩阵乘，并把结果经 epilogue 融合后通过 TMA 写回。两边的节奏由一套多级异步 pipeline 的 barrier 对齐，加载与计算因此可以持续重叠。

non-specialized 版本（如 sm90_gemm_tma.hpp）让所有线程既搬数据又做计算，用 __syncthreads 之类的整块同步衔接两个阶段，同一时刻只能做一件事。warp-specialized 版本改用专门的 Producer warp 常驻发 TMA 指令，Consumer 侧只在数据就绪时被 barrier 唤醒，指令流不再被同步点切碎，流水线也能做到更深。

## 1. 算子整体架构

这个算子是一个模板特化，定义在 GemmUniversal 模板中。它的核心设计理念是 warp specialization + TMA + WGMMA 的异步流水线。

### 1.1 类层次关系

GemmUniversal 由四个模板参数拼成，每一段对应一个职责：

| 组成 | 职责 | 实际类型 |
|------|------|---------|
| ProblemShape | 问题规模 (M, N, K, L)，L 是 batch 维度 | cute::Shape<...> |
| CollectiveMainloop | 加载 A、B，再做 WGMMA 计算 | CollectiveMma<MainloopSm90TmaGmmaWarpSpecialized<...>, ...> |
| CollectiveEpilogue | 加载 C、融合计算、存储 D | CollectiveEpilogue<Sm90TmaWarpSpecialized<...>, ...> |
| TileScheduler | 决定哪个 CTA 算哪个 tile | PersistentTileSchedulerSm90（非持久化时为空） |

### 1.2 三大组件的协作关系

GPU grid 由若干 CTA 组成，每个 CTA 内部按角色划分。基础版一个 CTA 是 256 个线程（2 个 warp group），拆成两部分：

- Producer warp group（thread 0-127，warp group 0）：发 TMA 指令把 A、B 从 gmem 搬进 smem，epilogue 阶段再发 TMA 把 C 搬进 smem。这个 warp group 里实际只有 Warp 0 干活，Warp 1-3 闲置，因为 TMA 只需要一个线程发射，但是 warpgroup 需要 128 线程对齐。
- Consumer warp group（thread 128-255，warp group 1，128 个线程）：等 barrier 通知数据就绪后，用 WGMMA 从 smem 直接读 A、B 做矩阵乘，累加进寄存器；再在 epilogue 里读回 C、做融合计算、写 smem，最后由 Consumer 侧发出 TMA store 把 D 写回 gmem。

两边通过 smem 里的流水线缓冲区通信，Producer 写、Consumer 读，又通过 barrier 上的 phase 互相确认对方进度，加载与计算因此可以持续重叠。

### 1.3 数据流向

数据沿一条固定的链流动：

1. Producer warp 用 TMA 把 A、B 从全局内存搬进共享内存，落在 N 级流水线缓冲里。
2. Consumer warp group 用 WGMMA 从 smem 直接读 sA、sB 做矩阵乘，结果累加进寄存器。
3. epilogue 阶段，Producer warp 用 TMA 把 C 搬进 smem，Consumer 读回寄存器做融合计算（如 `D = alpha*AB + beta*C`）。
4. 融合结果先写进 smem 的 sD，再由 Consumer 侧发 TMA store 写回全局内存的 D。

一条数据链上，gmem→smem 的搬运全交给 TMA 硬件，smem→寄存器的读取由 WGMMA 和 S2R copy 完成，中间没有任何一个线程需要用循环去逐元素搬数据。

---

## 2. 算子的使用方式

### 2.1 通过 CollectiveBuilder 构建

CUTLASS 提供了一个 builder 模式，省去手动拼装所有模板参数。以下是一个典型的使用流程：

```cpp
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"

// === 1. 定义数据类型 ===
using ElementA = cutlass::half_t;     // A 矩阵元素类型
using ElementB = cutlass::half_t;     // B 矩阵元素类型
using ElementAccumulator = float;     // 累加器类型
using ElementC = float;               // C 矩阵元素类型
using ElementD = float;               // D 矩阵元素类型
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;

// === 2. 定义 Tile 形状和 Cluster 形状 ===
using TileShape    = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<64>>;
//                       (BLK_M,             BLK_N,             BLK_K)
using ClusterShape = cute::Shape<cute::Int<2>,  cute::Int<1>,  cute::Int<1>>;
//                       (CTA_M,            CTA_N,           CTA_L)

// === 3. 选择调度策略 ===
using MainloopScheduleType = cutlass::gemm::KernelTmaWarpSpecialized;
using EpilogueScheduleType = cutlass::epilogue::NoSmemWarpSpecialized;
using StageCountType       = cutlass::gemm::collective::StageCountAuto;

// === 4. 用 CollectiveBuilder 构建 CollectiveMainloop ===
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, 16,      // A 的类型、布局、对齐
    ElementB, LayoutB, 16,      // B 的类型、布局、对齐
    ElementAccumulator,
    TileShape, ClusterShape,
    StageCountType,
    MainloopScheduleType
  >::CollectiveOp;

// === 5. 用 CollectiveBuilder 构建 CollectiveEpilogue ===
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,   // 累加器类型, 计算类型
    ElementC, LayoutC, 16,                    // C 的类型、布局、对齐
    ElementD, LayoutD, 16,                    // D 的类型、布局、对齐
    EpilogueScheduleType
  >::CollectiveOp;

// === 6. 组装成完整的 Kernel ===
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int, int, int, int>,   // ProblemShape (M,N,K,L)
    CollectiveMainloop,
    CollectiveEpilogue,
    void                               // TileScheduler (void = 非持久化)
>;

// === 7. 包装成 Device 级 API ===
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
```

### 2.2 准备参数并启动

```cpp
// 创建 Gemm 操作对象
Gemm gemm_op;

// 获取硬件信息（SM 数量等）
cutlass::KernelHardwareInfo hw_info;
hw_info.device_id = 0;
hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);

// 构造参数
typename Gemm::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {M, N, K, 1},                    // problem_size (MNKL), L=1 表示非 batch
    {                                // mainloop 参数
        ptr_A, stride_A,
        ptr_B, stride_B
    },
    {                                // epilogue 参数
        {},                          // fusion callbacks (空 = 简单 alpha*AB + beta*C)
        ptr_C, stride_C,
        ptr_D, stride_D
    },
    hw_info
};
// 设置 epilogue 的 alpha 和 beta
arguments.epilogue.thread.alpha = 1.0f;
arguments.epilogue.thread.beta  = 0.0f;

// 查询 workspace 大小并分配
size_t workspace_size = Gemm::get_workspace_size(arguments);
cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

// 检查可行性
CUTLASS_CHECK(gemm_op.can_implement(arguments));

// 初始化
CUTLASS_CHECK(gemm_op.initialize(arguments, workspace.get()));

// 运行
CUTLASS_CHECK(gemm_op.run());
```


本文分析的 sm90_gemm_tma_warpspecialized.hpp 对应的是基础版 KernelTmaWarpSpecialized。

---

## 3. Kernel 代码解析

下面逐行深入 sm90_gemm_tma_warpspecialized.hpp 的代码。

### 3.1 文件头与 include

```cpp
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/arch/reg_reconfig.h"
#include "cutlass/arch/mma_sm90.h"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/sm90_tile_scheduler.hpp"
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/trace.h"
#include "cutlass/conv/detail.hpp"
#include "cute/tensor.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cutlass/arch/grid_dependency_control.h"
```

- cutlass/arch/mma_sm90.h：包含 SM90 的 WGMMA 指令接口
- cutlass/pipeline/pipeline.hpp：异步流水线实现
- cute/arch/cluster_sm90.hpp：Cluster 相关的硬件原语
- cutlass/arch/grid_dependency_control.h：Grid 依赖控制，用于 GDC（Grid Dependency Control）优化
- cutlass/conv/detail.hpp：包含 conv 和 gemm 共用的一些辅助函数

### 3.2 模板定义与 SFINAE 约束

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
      cutlass::gemm::KernelTmaWarpSpecialized,
      typename CollectiveMainloop_::DispatchPolicy::Schedule
  >>
>
```

GemmUniversal 是一个主模板，这里是对它的一个偏特化（partial specialization）。

第五个模板参数是 SFINAE 条件：cute::enable_if_t<...> 检查 CollectiveMainloop 的调度策略 Schedule 是否继承自 KernelTmaWarpSpecialized。只有当 CollectiveMainloop 使用 KernelTmaWarpSpecialized（或其子类）作为调度策略时，才会选中这个特化版本。

KernelTmaWarpSpecialized 的子类包括 KernelTmaWarpSpecializedFP8FastAccum、KernelTmaWarpSpecializedMixedInput 等，所以这个 kernel 也会被这些 FP8 / 混合精度变体使用。

### 3.3 类型别名（Type Aliases）

```cpp
public:
  using ProblemShape = ProblemShape_;
```

ProblemShape 描述矩阵乘的维度。对于 GEMM，它是 cute::Shape<int,int,int,int>，即 (M, N, K, L)，其中 L 是 batch 维度。

```cpp
  static constexpr bool IsConvProblemShape = not (cute::is_tuple_v<ProblemShape> ||
      IsCutlass3ArrayKernel<ProblemShape>::value);
  static_assert( IsConvProblemShape || (cute::rank(ProblemShape{}) == 3 ||
      cute::rank(ProblemShape{}) == 4), "ProblemShape{} should be <M,N,K> or <M,N,K,L> for Gemm");
```

- IsConvProblemShape：判断是否是卷积问题。如果 ProblemShape 是 tuple 类型或 Array Kernel，则是卷积；否则是 GEMM。
- 对 GEMM，ProblemShape 的 rank 应该是 3（MNK）或 4（MNKL）。

```cpp
  static constexpr bool IsGdcEnabled = cutlass::arch::IsGdcGloballyEnabled;
```

GDC（Grid Dependency Control）是 Hopper 引入的优化特性，允许 kernel 之间通过硬件信号建立依赖关系，减少同步开销。

### 3.4 从 CollectiveMainloop 提取的类型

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

这些类型全部从 CollectiveMainloop 中"继承"过来：
- TileShape：tile 的形状 (BLK_M, BLK_N, BLK_K)，编译期常量
- TiledMma：WGMMA 的 tiled 描述，定义了如何将 MMA 切分到线程上
- ArchTag：架构标签，这里必须是 SM90
- ElementA/B：矩阵 A 和 B 的元素类型
- StrideA/B：A 和 B 的步幅布局
- ClusterShape：集群形状
- MainloopArguments/Params：主机端参数和设备端参数的类型

static_assert 确保只在 SM90+ 上使用。

### 3.5 从 CollectiveEpilogue 提取的类型

```cpp
  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC  = typename CollectiveEpilogue::StrideC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD  = typename CollectiveEpilogue::StrideD;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;
```

类似地从 epilogue 提取 C/D 矩阵的类型和步幅信息。C 可以是 void（表示没有源矩阵，beta 必须为 0）。

### 3.6 TileScheduler

```cpp
  static_assert(cute::is_void_v<TileScheduler_> or
      cute::is_same_v<TileScheduler_, PersistentScheduler>,
    "TMA warp-specialized kernel does not support specializing the tile scheduler.");
  using TileSchedulerTag = TileScheduler_;
  using TileScheduler = typename detail::TileSchedulerSelector<
    TileSchedulerTag, ArchTag, TileShape, ClusterShape>::Scheduler;
  using TileSchedulerArguments = typename TileScheduler::Arguments;
```

- 这个 kernel 是非持久化的：每个 CTA 只处理一个 tile，所以 TileScheduler_ 通常是 void。
- PersistentScheduler 用于持久化 kernel（CTA 处理多个 tile），但基础版 KernelTmaWarpSpecialized 不支持它（只有 Cooperative 和 Pingpong 变体才支持持久化）。
- TileSchedulerSelector 将 void 映射到一个空的调度器，仅用于计算 grid 形状。

### 3.7 共享内存设计

```cpp
  struct SharedStorage {
    // Mainloop 和 epilogue 不同时使用 smem，所以用 union 节省空间
    union TensorStorage {
      using MainloopTensorStorage = typename CollectiveMainloop::TensorStorage;
      using EpilogueTensorStorage = typename CollectiveEpilogue::TensorStorage;
      MainloopTensorStorage mainloop;
      EpilogueTensorStorage epilogue;
    } tensors;

    struct PipelineStorage : cute::aligned_struct<16, _1> {
      using MainloopPipelineStorage = typename CollectiveMainloop::PipelineStorage;
      using EpiLoadPipelineStorage = typename CollectiveEpilogue::PipelineStorage;
      alignas(16) MainloopPipelineStorage mainloop;
      alignas(16) EpiLoadPipelineStorage epi_load;
    } pipelines;
  };
```

TensorStorage 使用 union：因为 mainloop 阶段（加载 A/B + WGMMA）和 epilogue 阶段（加载 C + 存储 D）是串行的，不会同时使用共享内存，所以用 union 可以节省大量 smem。

PipelineStorage 不用 union（两者会同时活跃）：包含 mainloop 的 pipeline barrier 和 epilogue load 的 pipeline barrier。16 字节对齐是因为 barrier 操作要求对齐。

```cpp
  static constexpr int SharedStorageSize = sizeof(SharedStorage);
  static constexpr uint32_t NumLoadWarpGroups = 1;   // 1 个 warp group 做加载
  static constexpr uint32_t NumMmaWarpGroups = 1;    // 1 个 warp group 做计算
  static constexpr uint32_t MaxThreadsPerBlock =
      CUTE_STATIC_V(size(TiledMma{})) + (NumLoadWarpGroups * NumThreadsPerWarpGroup);
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
```

- NumLoadWarpGroups = 1：基础版只有 1 个 warp group 做 TMA 加载（Producer）
- NumMmaWarpGroups = 1：基础版只有 1 个 warp group 做 WGMMA 计算（Consumer）
- MaxThreadsPerBlock：size(TiledMma{}) 是 Consumer 的线程数（128 = 1 warp group），再加上一个 128 线程的 Producer warp group（NumLoadWarpGroups * NumThreadsPerWarpGroup = 1*128），总共 256 个线程。

注意 Producer 是按整个 warp group（128 线程）预留的，尽管实际只有 Warp 0 发 TMA，其余 3 个 warp 闲置——这是为了让角色划分以 warp group 为粒度，和 canonical_warp_group_idx() 按 128 线程分组保持一致。

还有一点就是 warpgroup 需要 128 线程对齐。因为消费者需要一个完整的 warpgroup，所以前面的生产者也需要使用完整的 warpgroup 满足对齐要求。如果生产者放到消费者后面就不需要了。

在 Cooperative/Pingpong 变体中，Consumer 会有 2 个 warp group，线程数会变成 384。


### 3.8 Arguments 结构体（主机端参数）

```cpp
  struct Arguments {
    cutlass::gemm::GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};

    Arguments() = default;

    // 带 mode 的构造函数
    Arguments(
        cutlass::gemm::GemmUniversalMode mode_,
        ProblemShape problem_shape_,
        MainloopArguments mainloop_,
        EpilogueArguments epilogue_,
        KernelHardwareInfo hw_info_ = KernelHardwareInfo(),
        TileSchedulerArguments scheduler_ = TileSchedulerArguments())
    : mode(mode_), problem_shape(problem_shape_), mainloop(mainloop_),
      epilogue(epilogue_), hw_info(hw_info_), scheduler(scheduler_) {}

    // 不带 mode 的构造函数（默认 kGemm）
    Arguments(
        ProblemShape problem_shape_,
        MainloopArguments mainloop_,
        EpilogueArguments epilogue_,
        KernelHardwareInfo hw_info_ = KernelHardwareInfo(),
        TileSchedulerArguments scheduler_ = TileSchedulerArguments())
    : mode(cutlass::gemm::GemmUniversalMode::kGemm),
      problem_shape(problem_shape_), mainloop(mainloop_),
      epilogue(epilogue_), hw_info(hw_info_), scheduler(scheduler_) {}
  };
```

Arguments 是用户在主机端构造的参数结构体：
- mode：GEMM 模式（kGemm, kBatched, kGrouped 等）
- problem_shape：矩阵维度 (M, N, K, L)
- mainloop：包含 A/B 指针、步幅等
- epilogue：包含 C/D 指针、步幅、alpha/beta 等
- hw_info：硬件信息（SM 数量等），用于计算 grid 形状
- 两个构造函数分别支持带/不带 mode 的调用方式

### 3.9 Params 结构体（设备端参数）

```cpp
  struct Params {
    using ProblemShapeMNKL = decltype(cutlass::conv::detail::get_problem_shape_MNKL_helper<
        CollectiveMainloop>(ProblemShape{},
            cute::conditional_t<IsConvProblemShape, cute::true_type, cute::false_type>{}));
    ProblemShapeMNKL problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
  };
```

Params 是从 Arguments 转换来的设备端参数：
- mainloop 包含了预构建好的 TMA 描述符
- epilogue 包含了 C/D 的 TMA 描述符
- 这些预构建的描述符在 kernel 启动前完成，kernel 内部只需要用坐标进行 TMA 拷贝

### 3.10 to_underlying_arguments（参数转换）

```cpp
  static Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    (void) workspace;
    auto problem_shape_mnkl = cutlass::conv::detail::get_problem_shape_MNKL_helper<
        CollectiveMainloop>(args.problem_shape, ...);
    auto transformed_problem_shape = cutlass::conv::detail::get_transformed_problem_shape_MNKL(args.problem_shape);

    auto swapped_problem_shape = problem_shape_mnkl;
    if constexpr (detail::Has_SwapAB_v<CollectiveMainloop>) {
      // swap M/N
      get<0>(swapped_problem_shape) = get<1>(problem_shape_mnkl);
      get<1>(swapped_problem_shape) = get<0>(problem_shape_mnkl);
    }
    return {
      swapped_problem_shape,
      CollectiveMainloop::to_underlying_arguments(args.problem_shape, args.mainloop, workspace),
      CollectiveEpilogue::to_underlying_arguments(transformed_problem_shape, args.epilogue, workspace)
    };
  }
```

这个函数在主机端调用，将 Arguments 转换为 Params：
1. 获取 MNKL 问题形状
2. 如果是混合精度等需要 SwapAB 的情况，交换 M 和 N
3. 调用 CollectiveMainloop::to_underlying_arguments 构建 TMA 描述符（这是最关键的步骤，TMA descriptor 就在这里创建）
4. 调用 CollectiveEpilogue::to_underlying_arguments 构建 epilogue 的 TMA 描述符

### 3.11 其他静态方法

```cpp
  static bool
  can_implement(Arguments const& args) {
    bool implementable = true;
    // ...
    implementable &= CollectiveMainloop::can_implement(args.problem_shape, args.mainloop);
    implementable &= CollectiveEpilogue::can_implement(transformed_problem_shape, args.epilogue);
    implementable &= TileScheduler::can_implement(args.scheduler, args.hw_info);
    return implementable;
  }

  static size_t
  get_workspace_size(Arguments const& args) {
    return 0;  // 非 persistent kernel 不需要 workspace
  }

  static cutlass::Status
  initialize_workspace(Arguments const& args, void* workspace = nullptr, ...) {
    return Status::kSuccess;  // 非 persistent kernel 不需要初始化 workspace
  }
```

- can_implement：检查问题是否满足 TMA 对齐要求等条件
- get_workspace_size：这个 kernel 不需要 workspace（返回 0）
- initialize_workspace：空操作

### 3.12 Grid/Block 形状计算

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

- get_grid_shape：计算需要多少个 CTA（grid 的大小），由 TileScheduler 根据 problem shape 和 tile shape 计算
- get_block_shape：返回 (256, 1, 1)，即 256 个线程

### 3.13 operator() 核心执行逻辑

这是整个 kernel 的入口点，下面逐段分析。

#### 3.13.1 架构检查与角色定义

```cpp
  CUTLASS_DEVICE
  void
  operator()(Params const& params, char* smem_buf) {
    using namespace cute;
    using X = Underscore;

#  if (defined(__CUDA_ARCH_FEAT_SM90_ALL) || ...)
#    define ENABLE_SM90_KERNEL_LEVEL 1
#  endif

#if ! defined(ENABLE_SM90_KERNEL_LEVEL)
    CUTE_INVALID_CONTROL_PATH("ERROR : Arch conditional MMA instruction used without targeting sm90a...");
#else
```

- CUTLASS_DEVICE 宏展开为 `__device__`（设备代码）
- smem_buf：指向共享内存的指针
- 架构检查：WGMMA 指令需要 SM90a（sm90a），如果编译时没有指定 -arch sm90a，这里会报错

```cpp
    enum class WarpGroupRole {
      Producer = 0,
      Consumer = 1,
    };
    enum class ProducerWarpRole {
      MainloopEpilogue = 0,
      Warp1 = 1,
      Warp2 = 2,
      Warp3 = 3
    };
```

定义两个枚举：
- WarpGroupRole：标识当前 warp group 是 Producer（加载）还是 Consumer（计算）
- ProducerWarpRole：标识 Producer warp group 中的具体 warp 角色。基础版只用 Warp0（MainloopEpilogue），Warp1-3 空闲。

#### 3.13.2 线程索引计算

```cpp
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    int thread_idx = int(threadIdx.x);
    int lane_idx = canonical_lane_idx();
    int warp_idx = canonical_warp_idx_sync();
    int warp_idx_in_warp_group = warp_idx % NumWarpsPerWarpGroup;
    int warp_group_thread_idx = thread_idx % NumThreadsPerWarpGroup;
    auto warp_group_role = WarpGroupRole(canonical_warp_group_idx());
    auto producer_warp_role = ProducerWarpRole(warp_idx_in_warp_group);
    int lane_predicate = cute::elect_one_sync();
    uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
```

逐行解释：
- thread_idx：线程在 CTA 中的索引（0-255）
- lane_idx：线程在 warp 中的 lane 号（0-31）
- warp_idx：warp 在 CTA 中的索引（0-7，共 8 个 warp）
- warp_idx_in_warp_group：warp 在 warp group 内的索引（0-3）
- warp_group_thread_idx：线程在 warp group 内的索引（0-127）
- warp_group_role：warp group 0（thread 0-127）= Producer，warp group 1（thread 128-255）= Consumer
- producer_warp_role：在 Producer warp group 内，warp 0 = MainloopEpilogue，warp 1-3 = Warp1/Warp2/Warp3（闲置）
- lane_predicate：elect_one_sync() 返回 1 如果当前线程是 warp 中的第一个线程（lane 0），否则 0。用于确保只有 1 个线程发 TMA 指令
- block_rank_in_cluster：当前 CTA 在 cluster 中的排名

#### 3.13.3 TMA 描述符预取

```cpp
    // Issue Tma Descriptor Prefetch from a single thread
    if ((warp_idx == 0) && lane_predicate) {
      CollectiveMainloop::prefetch_tma_descriptors(params.mainloop);
      CollectiveEpilogue::prefetch_tma_descriptors(params.epilogue);
    }
```

TMA 描述符存在全局内存中。这一步从 warp 0 的 lane 0 预取描述符到 L2 缓存，使得后续的 TMA 指令可以快速访问。只用 1 个线程发是因为没必要多个线程重复做。

#### 3.13.4 Mainloop Pipeline 初始化

```cpp
    using MainloopPipeline = typename CollectiveMainloop::MainloopPipeline;
    typename MainloopPipeline::Params mainloop_pipeline_params;
    if (warp_group_role == WarpGroupRole::Producer && producer_warp_role == ProducerWarpRole::MainloopEpilogue) {
      mainloop_pipeline_params.role = MainloopPipeline::ThreadCategory::Producer;
    }
    if (warp_group_role == WarpGroupRole::Consumer) {
      mainloop_pipeline_params.role = MainloopPipeline::ThreadCategory::Consumer;
    }
    mainloop_pipeline_params.is_leader = warp_group_thread_idx == 0;
    mainloop_pipeline_params.num_consumers = NumThreadsPerWarpGroup;
    mainloop_pipeline_params.transaction_bytes = params.mainloop.tma_transaction_bytes;
    MainloopPipeline mainloop_pipeline(shared_storage.pipelines.mainloop,
                                        mainloop_pipeline_params, ClusterShape{});
```

这是最关键的部分之一：

- MainloopPipeline 的实际类型是 `PipelineTmaAsync<Stages>`，一个基于 TMA 的异步流水线
- Pipeline::Params 配置：
  - role：设置当前线程是 Producer 还是 Consumer
  - is_leader：Consumer 中第一个线程是 leader，负责在 producer_acquire 时设置 arrive_and_expect_tx
  - num_consumers：Consumer 的线程数（128 = 1 warp group）
  - transaction_bytes：每次 TMA 搬运的字节数，用于 barrier 的 transaction 计数
- 构造函数会初始化 barrier 数组（full_barrier 和 empty_barrier）

Pipeline 工作原理（详见第 6 节）：
- full_barrier：Producer 完成数据加载后 arrive，Consumer wait 这个 barrier
- empty_barrier：Consumer 完成数据消费后 arrive，Producer wait 这个 barrier
- 两者形成环形缓冲区的生产者-消费者模式

#### 3.13.5 Epilogue Pipeline 初始化

```cpp
    // Epilogue Load pipeline
    using EpiLoadPipeline = typename CollectiveEpilogue::LoadPipeline;
    typename EpiLoadPipeline::Params epi_load_pipeline_params;
    if (warp_group_role == WarpGroupRole::Producer && producer_warp_role == ProducerWarpRole::MainloopEpilogue) {
      epi_load_pipeline_params.role = EpiLoadPipeline::ThreadCategory::Producer;
    }
    if (warp_group_role == WarpGroupRole::Consumer) {
      epi_load_pipeline_params.role = EpiLoadPipeline::ThreadCategory::Consumer;
    }
    epi_load_pipeline_params.dst_blockid = cute::block_rank_in_cluster();
    epi_load_pipeline_params.producer_arv_count = NumThreadsPerWarp;
    epi_load_pipeline_params.consumer_arv_count = NumThreadsPerWarpGroup;
    if constexpr (CollectiveEpilogue::RequiresTransactionBytes) {
      epi_load_pipeline_params.transaction_bytes = params.epilogue.tma_transaction_bytes;
    }
    EpiLoadPipeline epi_load_pipeline(shared_storage.pipelines.epi_load, epi_load_pipeline_params);

    // Epilogue Store pipeline
    using EpiStorePipeline = typename CollectiveEpilogue::StorePipeline;
    typename EpiStorePipeline::Params epi_store_pipeline_params;
    epi_store_pipeline_params.always_wait = true;
    EpiStorePipeline epi_store_pipeline(epi_store_pipeline_params);
```

Epilogue 有两个 pipeline：
1. LoadPipeline（PipelineTransactionAsync）：用于从全局内存加载 C 到共享内存
   - Producer：Producer Warp（Warp 0）发 TMA 加载 C
   - Consumer：Consumer Warp Group 读取 C 进行融合计算
2. StorePipeline（PipelineTmaStore）：用于将 D 从共享内存存储到全局内存
   - 这个 pipeline 的 "Producer" 是 Consumer Warp Group（写 smem 然后发 TMA store）
   - "Consumer" 是 TMA 硬件单元（异步执行存储），always_wait = true 确保等待存储完成

#### 3.13.6 Pipeline 初始状态

```cpp
    // Initialize starting pipeline states for the collectives
    typename CollectiveMainloop::PipelineState mainloop_pipe_consumer_state;
    typename CollectiveEpilogue::LoadPipelineState epi_load_pipe_consumer_state;

    // For the DMA Load (producer) we start with an opposite phase
    PipelineState mainloop_pipe_producer_state = cutlass::make_producer_start_state<MainloopPipeline>();
    PipelineState epi_load_pipe_producer_state = cutlass::make_producer_start_state<EpiLoadPipeline>();
    PipelineState epi_store_pipe_producer_state = cutlass::make_producer_start_state<EpiStorePipeline>();
```

Consumer 的初始状态是 {index=0, phase=0, count=0}，make_producer_start_state 返回的 Producer 状态是 {index=0, phase=1, count=0}，只有 phase 不同。

这个 phase=1 是为了让 Producer 的第一次 producer_acquire 立即返回。pipeline 刚建好时所有 stage 都还没有数据，Buffer 本身是空的，Producer 应该能直接往里写，不该等一个"被 Consumer 释放"的信号。producer_acquire 内部的逻辑是 empty_barrier[stage].wait(phase)，而 barrier 的初始相位是 0，如果 Producer 也从 phase=0 等起，就会一直等一个永远不来的 flip。把 Producer 的起始 phase 预置成 1，wait(1) 面对初始相位 0 的 barrier 会立刻判定"已经满足"（相位对不上，说明这一轮早就过去了），于是直接通过。同理 epilogue 的 load、store pipeline 也用相反的相位起步。

#### 3.13.7 Cluster 同步

```cpp
    auto cluster_wait_fn = [&] () {
      if constexpr (size(ClusterShape{}) > 1) {
        cute::cluster_arrive_relaxed();
        return [] () { cute::cluster_wait(); };
      }
      else {
        __syncthreads();
        return [] () {};
      }
    } ();
```

- 如果 Cluster 大小 > 1：先 cluster_arrive_relaxed（所有 CTA 到达），返回一个 lambda 用于后续 cluster_wait
- 如果 Cluster 大小 = 1：只需 __syncthreads，不需要 cluster 同步
- 这个同步确保所有 CTA 的 pipeline 初始化都完成后再开始执行

#### 3.13.8 静态断言（步幅检查）

```cpp
    static_assert(IsConvProblemShape || cute::rank(StrideA{}) == 3,
        "StrideA must be rank-3: [M, K, L]. If batch mode is not needed, set L stride to Int<0>.");
    // ... 类似的对 StrideB, StrideC, StrideD 的断言
```

要求所有步幅都是 rank-3（包含 L/batch 维度）。如果不用 batch，L 步幅设为 Int<0>。

#### 3.13.9 准备数据和计算块坐标

```cpp
    auto blk_shape = TileShape{}; // (BLK_M,BLK_N,BLK_K)
    TiledMma tiled_mma;
    auto problem_shape_MNKL = append<4>(params.problem_shape, cute::Int<1>{});

    CollectiveMainloop collective_mainloop;
    CollectiveEpilogue collective_epilogue(params.epilogue, shared_storage.tensors.epilogue);

    // 获取 TMA 张量（已局部分块）
    auto load_inputs = collective_mainloop.load_init(problem_shape_MNKL, params.mainloop);
    Tensor gA_mkl = get<0>(load_inputs);  // (BLK_M,BLK_K,m,k,l)
    Tensor gB_nkl = get<1>(load_inputs);  // (BLK_N,BLK_K,n,k,l)

    // 计算当前 CTA 负责的 tile 坐标
    auto m_coord = idx2crd(int(blockIdx.x), shape<2>(gA_mkl));
    auto n_coord = idx2crd(int(blockIdx.y), shape<2>(gB_nkl));
    auto l_coord = [...] (auto const& gB_nkl_) {
        if constexpr (not IsConvProblemShape) {
            return idx2crd(int(blockIdx.z), shape<4>(gB_nkl_));
        } else {
            return Int<0>{};
        }
    } (gB_nkl);

    auto blk_coord = make_coord(m_coord, n_coord, _, l_coord);

    // K 方向的迭代器和总数
    auto k_tile_iter  = cute::make_coord_iterator(shape<3>(gA_mkl));
    auto k_tile_count = size<3>(gA_mkl);

    // 等待所有 CTA 到达
    cluster_wait_fn();
```

这段代码做了几件事：

1. load_init：调用 CollectiveMainloop 的 load_init 方法，获取经过 local tiling 的 TMA 张量
   - gA_mkl 形状为 (BLK_M, BLK_K, m, k, l)：其中 m、k、l 是 tile 坐标维度
   - gB_nkl 形状为 (BLK_N, BLK_K, n, k, l)

2. 块坐标计算：
   - m_coord：从 blockIdx.x 获取 M 方向的 tile 坐标
   - n_coord：从 blockIdx.y 获取 N 方向的 tile 坐标
   - l_coord：从 blockIdx.z 获取 L（batch）方向的坐标
   - blk_coord：组合成 (m, n, _, l)，其中 _ 表示 K 方向是迭代维度

3. K 迭代器：
   - k_tile_iter：K 方向的坐标迭代器，每次 ++ 前进一步
   - k_tile_count：K 方向的 tile 总数

4. cluster_wait_fn()：等待 cluster 中所有 CTA 就绪

#### 3.13.10 Producer 分支中 Warp 0 的数据加载

```cpp
    if (warp_group_role == WarpGroupRole::Producer) {
      if (producer_warp_role == ProducerWarpRole::MainloopEpilogue) {
        // 等待依赖的 grid 完成（GDC）
        cutlass::arch::wait_on_dependent_grids();

        // === Mainloop 加载阶段 ===
        collective_mainloop.load(
            params.mainloop,
            mainloop_pipeline,
            mainloop_pipe_producer_state,
            load_inputs,
            blk_coord,
            k_tile_iter, k_tile_count,
            lane_idx,
            block_rank_in_cluster,
            shared_storage.tensors.mainloop
        );
        // 推进 producer 状态（跳过所有 K tile）
        mainloop_pipe_producer_state.advance(k_tile_count);
        // 等待所有 stage 被消费完
        collective_mainloop.load_tail(mainloop_pipeline, mainloop_pipe_producer_state);

        // === Epilogue 加载阶段 ===
        if (collective_epilogue.is_producer_load_needed()) {
            __syncwarp();
            epi_load_pipe_producer_state = collective_epilogue.load(
                epi_load_pipeline,
                epi_load_pipe_producer_state,
                problem_shape_MNKL,
                blk_shape,
                blk_coord,
                tiled_mma,
                lane_idx,
                shared_storage.tensors.epilogue
            );
            collective_epilogue.load_tail(epi_load_pipeline, epi_load_pipe_producer_state);
        }
      }
    }
```

Producer Warp（Warp 0，32 个线程）的工作流程：

1. wait_on_dependent_grids()：如果启用了 GDC，等待依赖的 grid 完成
2. Mainloop Load：调用 collective_mainloop.load()，循环 K 方向的所有 tile，通过 TMA 将 A 和 B 从全局内存加载到共享内存。每次加载通过 pipeline 进行同步：
   - producer_acquire：等待共享内存缓冲区空闲
   - 发 TMA 指令（关联 pipeline 的 barrier）
   - ++smem_pipe_write：推进到下一个 stage
3. load_tail：等待所有 stage 被 Consumer 消费完毕，防止 Producer 提前退出
4. Epilogue Load：如果 epilogue 需要加载 C 矩阵（is_producer_load_needed），同样通过 TMA 加载 C 到共享内存

#### 3.13.11 Consumer 分支中 Warp Group 1 的 WGMMA 计算与 Epilogue

```cpp
    else if (warp_group_role == WarpGroupRole::Consumer) {
      // 分配累加器寄存器
      Tensor accumulators = partition_fragment_C(tiled_mma, take<0,2>(blk_shape));  // (MMA,MMA_M,MMA_N)

      // === Mainloop MMA 阶段 ===
      collective_mainloop.mma(
          mainloop_pipeline,
          mainloop_pipe_consumer_state,
          accumulators,
          k_tile_count,
          warp_group_thread_idx,
          shared_storage.tensors.mainloop,
          params.mainloop
      );

      // 确保所有 MMA 完成，释放所有缓冲区
      collective_mainloop.mma_tail(
          mainloop_pipeline,
          mainloop_pipe_consumer_state,
          k_tile_count
      );

      // GDC: 提示可以启动依赖的 grid
      cutlass::arch::launch_dependent_grids();

      // === Epilogue Store 阶段 ===
      auto [epi_load_pipe_consumer_state_next, epi_store_pipe_producer_state_next] =
      collective_epilogue.store(
          epi_load_pipeline,
          epi_load_pipe_consumer_state,
          epi_store_pipeline,
          epi_store_pipe_producer_state,
          problem_shape_MNKL,
          blk_shape,
          blk_coord,
          accumulators,
          tiled_mma,
          warp_group_thread_idx,
          shared_storage.tensors.epilogue
      );

      collective_epilogue.store_tail(
          epi_load_pipeline,
          epi_load_pipe_consumer_state_next,
          epi_store_pipeline,
          epi_store_pipe_producer_state_next
      );
    }
```

Consumer Warp Group（128 个线程）的工作流程：

1. 分配累加器：partition_fragment_C 为每个线程分配 WGMMA 结果寄存器，形状为 (MMA, MMA_M, MMA_N)
2. Mainloop MMA：调用 collective_mainloop.mma()，循环 K 方向的所有 tile：
   - consumer_wait：等待 Producer 的 TMA 加载完成
   - 发 WGMMA 指令（从 smem 读取 A/B，计算到 accumulators）
   - consumer_release：释放共享内存缓冲区给 Producer
3. mma_tail：等待所有 WGMMA 完成，释放剩余缓冲区
4. launch_dependent_grids()：GDC 提示，通知依赖的 grid 可以启动
5. Epilogue Store：调用 collective_epilogue.store()：
   - 等待 C 的 TMA 加载完成
   - 从 smem 读取 C 到寄存器
   - 执行融合计算（如 D = alpha * accum + beta * C）
   - 将结果写入 smem
   - 通过 TMA 将 D 从 smem 存储到全局内存
6. store_tail：等待所有 TMA store 完成

---

## 4. CollectiveMainloop 详解

CollectiveMainloop 的实际实现在 sm90_mma_tma_gmma_ss_warpspecialized.hpp 中（SS = Smem-Smem，表示 A 和 B 都从 smem 读取）。

warp specialized 和上一篇非 WS 的区别主要是把 TMA 的加载和 wgmma 的计算拆成了单独的 load 和 mma 函数。

### 4.1 模板参数与类型定义

```cpp
template <
  int Stages,              // 流水线级数
  class ClusterShape,      // 集群形状
  class KernelSchedule,    // 调度策略
  class TileShape_,        // Tile 形状
  class ElementA_,         // A 元素类型
  class StrideA_,          // A 步幅
  class ElementB_,         // B 元素类型
  class StrideB_,          // B 步幅
  class TiledMma_,         // WGMMA tiled 描述
  class GmemTiledCopyA_,   // A 的 TMA copy 原子
  class SmemLayoutAtomA_,  // A 的 smem 布局原子
  class SmemCopyAtomA_,    // A 的 smem copy 原子（SM90 中为 void）
  class TransformA_,       // A 的变换函数
  class GmemTiledCopyB_,   // B 的 TMA copy 原子
  class SmemLayoutAtomB_,  // B 的 smem 布局原子
  class SmemCopyAtomB_,    // B 的 smem copy 原子
  class TransformB_        // B 的变换函数
>
struct CollectiveMma<
    MainloopSm90TmaGmmaWarpSpecialized<Stages, ClusterShape, KernelSchedule>,
    TileShape_, ElementA_, StrideA_, ElementB_, StrideB_,
    TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_
>
```

核心类型：
```cpp
  using MainloopPipeline = cutlass::PipelineTmaAsync<DispatchPolicy::Stages>;
  using PipelineState = cutlass::PipelineState<DispatchPolicy::Stages>;
```

MainloopPipeline 就是 `PipelineTmaAsync<Stages>`，即基于 TMA 的异步流水线。

### 4.2 共享内存布局

```cpp
  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{}),
      cute::conditional_t< ::cutlass::gemm::detail::is_major<0,StrideA>(), Step<_2,_1,_3>, Step<_1,_2,_3>>{}));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{}),
      cute::conditional_t< ::cutlass::gemm::detail::is_major<0,StrideB>(), Step<_2,_1,_3>, Step<_1,_2,_3>>{}));
```

- SmemLayoutA：形状为 (BLK_M, BLK_K, Stages)，是三维布局，第三维是流水线级数
- SmemLayoutB：形状为 (BLK_N, BLK_K, Stages)
- Step 参数控制哪个维度对应 TMA 的哪个维度，取决于矩阵是行主序还是列主序
- 这些布局通常包含 swizzle 模式，用于避免 bank conflict

```cpp
  struct SharedStorage {
    struct TensorStorage : cute::aligned_struct<128, _0> {
      cute::array_aligned<typename TiledMma::ValTypeA, cute::cosize_v<SmemLayoutA>> smem_A;
      cute::array_aligned<typename TiledMma::ValTypeB, cute::cosize_v<SmemLayoutB>> smem_B;
    } tensors;
    using PipelineStorage = typename MainloopPipeline::SharedStorage;
    PipelineStorage pipeline;
  };
```

共享内存包含：
- smem_A：A 矩阵的共享内存缓冲区，包含所有 Stages
- smem_B：B 矩阵的共享内存缓冲区
- pipeline：流水线的 barrier 存储

### 4.3 Params 构建与 TMA 描述符

```cpp
  struct Params {
    using TMA_A = decltype(make_tma_copy_A_sm90(
        GmemTiledCopyA{},
        make_tensor(static_cast<InternalElementA const*>(nullptr), repeat_like(StrideA{}, int32_t(0)), StrideA{}),
        SmemLayoutA{}(_,_,cute::Int<0>{}),
        TileShape{},
        ClusterShape{}));
    using TMA_B = decltype(make_tma_copy_B_sm90(
        GmemTiledCopyB{},
        make_tensor(static_cast<InternalElementB const*>(nullptr), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
        SmemLayoutB{}(_,_,cute::Int<0>{}),
        TileShape{},
        ClusterShape{}));
    TMA_A tma_load_a;
    TMA_B tma_load_b;
    uint32_t tma_transaction_bytes = TmaTransactionBytes;
    // ...
  };
```

- TMA_A 和 TMA_B 是 TMA 描述符的类型
- make_tma_copy_A_sm90 根据全局内存张量、共享内存布局、tile 形状和集群形状构建 TMA 描述符
- `SmemLayoutA{}(_,_,cute::Int<0>{})` 取第 0 个 stage 的布局（去掉 pipeline 维度）
- 如果 ClusterShape > 1，还会配置多播模式

```cpp
  static constexpr uint32_t TmaTransactionBytesMK =
      cutlass::bits_to_bytes(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) * sizeof_bits<ElementA>::value);
  static constexpr uint32_t TmaTransactionBytesNK =
      cutlass::bits_to_bytes(size<0>(SmemLayoutB{}) * size<1>(SmemLayoutB{}) * sizeof_bits<ElementB>::value);
  static constexpr uint32_t TmaTransactionBytes = TmaTransactionBytesMK + TmaTransactionBytesNK;
```

计算每次 TMA 搬运的字节数：A tile 大小 + B tile 大小。这个值用于 pipeline barrier 的 transaction 计数。

### 4.4 load_init 方法

```cpp
  template <class ProblemShape_MNKL>
  CUTLASS_DEVICE auto
  load_init(ProblemShape_MNKL const& problem_shape_MNKL, Params const& mainloop_params) const {
    auto [M,N,K,L] = problem_shape_MNKL;

    // 获取 TMA 张量
    Tensor mA_mkl = mainloop_params.tma_load_a.get_tma_tensor(make_shape(M,K,L));  // (m,k,l)
    Tensor mB_nkl = mainloop_params.tma_load_b.get_tma_tensor(make_shape(N,K,L));  // (n,k,l)

    // 局部分块
    Tensor gA_mkl = local_tile(mA_mkl, TileShape{}, make_coord(_,_,_), Step<_1, X,_1>{});  // (BLK_M,BLK_K,m,k,l)
    Tensor gB_nkl = local_tile(mB_nkl, TileShape{}, make_coord(_,_,_), Step< X,_1,_1>{});  // (BLK_N,BLK_K,n,k,l)

    return cute::make_tuple(gA_mkl, gB_nkl);
  }
```

这个方法将全局张量通过 local_tile 切分成 tile 网格：
- gA_mkl 形状为 (BLK_M, BLK_K, m, k, l)，其中 m、k、l 是 tile 坐标
- Step<_1, X, _1> 表示 M 和 K 维度被 tiling，N 维度被忽略（A 没有 N 维度）

### 4.5 load 方法（Producer 的核心）

```cpp
  template <class TensorA, class TensorB, class KTileIterator, class BlockCoords>
  CUTLASS_DEVICE void
  load(
      Params const& mainloop_params,
      MainloopPipeline pipeline,
      PipelineState smem_pipe_write,
      cute::tuple<TensorA, TensorB> const& load_inputs,
      BlockCoords const& blk_coord,
      KTileIterator k_tile_iter, int k_tile_count,
      int thread_idx,
      uint32_t block_rank_in_cluster,
      TensorStorage& shared_tensors) {
```

这是 Producer Warp 的核心循环。逐段分析：

```cpp
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});  // (BLK_M,BLK_K,PIPE)
      Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});  // (BLK_N,BLK_K,PIPE)
```

只有 1 个线程（lane 0）执行 TMA 指令。创建 smem tensor 视图。

```cpp
      constexpr uint32_t cluster_shape_x = get<0>(typename DispatchPolicy::ClusterShape());
      uint2 cluster_local_block_id = {
          block_rank_in_cluster % cluster_shape_x,
          block_rank_in_cluster / cluster_shape_x
      };

      Tensor gA_mkl = get<0>(load_inputs);
      Tensor gB_nkl = get<1>(load_inputs);

      auto block_tma_a = mainloop_params.tma_load_a.get_slice(cluster_local_block_id.y);
      auto block_tma_b = mainloop_params.tma_load_b.get_slice(cluster_local_block_id.x);
```

- 根据 CTA 在 cluster 中的位置，获取 TMA 的 slice
- A 的 TMA slice 使用 cluster 的 y 方向坐标（M 方向）
- B 的 TMA slice 使用 cluster 的 x 方向坐标（N 方向）

```cpp
      auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
      Tensor gA = gA_mkl(_,_,m_coord,_,l_coord);  // (BLK_M,BLK_K,k)
      Tensor gB = gB_nkl(_,_,n_coord,_,l_coord);  // (BLK_N,BLK_K,k)

      Tensor tAgA = block_tma_a.partition_S(gA);   // (TMA,TMA_M,TMA_K,k)
      Tensor tAsA = block_tma_a.partition_D(sA);   // (TMA,TMA_M,TMA_K,PIPE)

      Tensor tBgB = block_tma_b.partition_S(gB);   // (TMA,TMA_N,TMA_K,k)
      Tensor tBsB = block_tma_b.partition_D(sB);   // (TMA,TMA_N,TMA_K,PIPE)
```

- 从全局张量中切出当前 CTA 负责的 tile
- partition_S（Source）：将全局内存张量按 TMA 的 copy pattern 进行分区
- partition_D（Destination）：将共享内存张量按 TMA 的 copy pattern 进行分区

```cpp
      uint16_t mcast_mask_a = 0;
      uint16_t mcast_mask_b = 0;

      if constexpr (cute::is_same_v<GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST>) {
        auto block_layout = Layout<typename DispatchPolicy::ClusterShape>{};
        for (int n = 0; n < size<1>(block_layout); ++n) {
          mcast_mask_a |= (uint16_t(1) << block_layout(cluster_local_block_id.x, n, Int<0>{}));
        }
      }
      // ... 类似的对 B 的 multicast mask
```

如果使用 TMA 多播，计算多播掩码：指定哪些 CTA 接收这块数据。A 沿 N 方向多播（同一行 CTA），B 沿 M 方向多播（同一列 CTA）。

```cpp
      // Mainloop
      CUTLASS_PRAGMA_NO_UNROLL
      for ( ; k_tile_count > 0; --k_tile_count) {
        // 获取写入锁
        pipeline.producer_acquire(smem_pipe_write);

        using BarrierType = typename MainloopPipeline::ProducerBarrierType;
        BarrierType* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);

        int write_stage = smem_pipe_write.index();
        // 发 TMA 指令（关联 barrier）
        copy(mainloop_params.tma_load_a.with(*tma_barrier, mcast_mask_a),
             tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage));
        copy(mainloop_params.tma_load_b.with(*tma_barrier, mcast_mask_b),
             tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,write_stage));
        ++k_tile_iter;

        // 推进到下一个 stage
        ++smem_pipe_write;
      }
```

主循环核心（CUTLASS_PRAGMA_NO_UNROLL 阻止编译器展开，因为是 K 维度的大循环）：

1. producer_acquire：等待 empty_barrier，即 Consumer 已经消费完这个 stage 的数据。它内部还会由 leader 线程对 full_barrier 调一次 arrive_and_expect_tx，把这一轮要搬的字节数登记上去。
2. producer_get_barrier：拿到这个 stage 的 full_barrier 指针。TMA 是异步的，指令发出后数据要过一段时间才落到 smem，硬件需要一个"搬完了"的信号——就是往这个 barrier 上 arrive。所以必须在发 TMA 之前把 barrier 指针取出来，通过 .with(*tma_barrier, ...) 告诉 TMA 单元"搬完往这里报到"。
3. tma_load_a.with(*tma_barrier, ...)：把 TMA 操作和 barrier 绑定。TMA 完成后硬件自动往 full_barrier 上 arrive 并推进 transaction 计数，等登记的字节数全部到齐，barrier 翻相，Consumer 那边的 consumer_wait 随之解除阻塞。
4. copy(...)：发出 TMA 指令。A 和 B 共用同一个 barrier，两份 transaction 字节数合在一起凑满 arrive_and_expect_tx 登记的总量，barrier 才翻相。
5. ++smem_pipe_write：推进到下一个 pipeline stage。

### 4.6 load_tail 方法

```cpp
  CUTLASS_DEVICE void
  load_tail(MainloopPipeline pipeline, PipelineState smem_pipe_write) {
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      pipeline.producer_tail(smem_pipe_write);
    }
  }
```

producer_tail 等待所有 stage 的 empty_barrier，确保 Consumer 已经消费完所有数据。这防止 Producer warp 提前退出导致 pipeline 死锁。

### 4.7 mma 方法（Consumer 的核心）

```cpp
  template <class FrgTensorC>
  CUTLASS_DEVICE void
  mma(MainloopPipeline pipeline,
      PipelineState smem_pipe_read,
      FrgTensorC& accum,
      int k_tile_count,
      int thread_idx,
      TensorStorage& shared_tensors,
      Params const& mainloop_params) {
```

这是 Consumer Warp Group 的 WGMMA 计算循环。逐段分析：

```cpp
    Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});  // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});  // (BLK_N,BLK_K,PIPE)
```

创建 smem tensor 视图（所有 Consumer 线程都需要）。

```cpp
    constexpr int MmaWarpGroups = size(TiledMma{}) / NumThreadsPerWarpGroup;
    Layout warp_group_thread_layout = make_layout(Int<MmaWarpGroups>{}, Int<NumThreadsPerWarpGroup>{});

    int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / NumThreadsPerWarpGroup, 0);

    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
```

- MmaWarpGroups：TiledMma 包含的 warp group 数（基础版为 1）
- warp_group_idx：当前线程所在的 warp group 索引
- thread_mma：获取当前 warp group 对应的 MMA slice

```cpp
    Tensor tCsA = thread_mma.partition_A(sA);   // (MMA,MMA_M,MMA_K,PIPE)
    Tensor tCsB = thread_mma.partition_B(sB);   // (MMA,MMA_N,MMA_K,PIPE)

    // 分配 "fragments/descriptors"
    Tensor tCrA = thread_mma.make_fragment_A(tCsA);  // (MMA,MMA_M,MMA_K,PIPE)
    Tensor tCrB = thread_mma.make_fragment_B(tCsB);  // (MMA,MMA_N,MMA_K,PIPE)
```

- partition_A/B：将 smem tensor 按 WGMMA 的线程分布进行分区
- make_fragment_A/B：为每个线程创建 fragment 视图
- 关键之处：WGMMA 中 A 和 B 的 "fragment" 实际上是共享内存描述符（descriptor），寄存器里并不存放数据。WGMMA 指令直接从 smem 读取数据

```cpp
    static_assert((0 <= K_PIPE_MMAS) && (K_PIPE_MMAS < K_PIPE_MAX),
        "ERROR : Incorrect number of MMAs in flight");

    PipelineState smem_pipe_release = smem_pipe_read;
```

- K_PIPE_MMAS = 1：允许 1 个 MMA 在途（不等待就发下一个）
- smem_pipe_release：用于追踪何时释放 smem buffer，它比 smem_pipe_read 滞后 K_PIPE_MMAS 步

#### 4.7.1 Prologue 序章对第一个 K tile 的特殊处理

```cpp
    int prologue_mma_count = min(K_PIPE_MMAS, k_tile_count);
    assert(k_tile_count >= 1);
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
    warpgroup_fence_operand(accum);
    {
      // 等待第一个 stage 的数据可用
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, barrier_token);

      int read_stage = smem_pipe_read.index();
      warpgroup_arrive();
      tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;  // 第一次 MMA，累加器清零
      // 手动展开 K 方向
      CUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        // (V,M,K) x (V,N,K) => (V,M,N)
        cute::gemm(tiled_mma, tCrA(_,_,k_block,read_stage), tCrB(_,_,k_block,read_stage), accum);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;  // 后续 MMA 累加到已有结果
      }

      warpgroup_commit_batch();
      ++smem_pipe_read;
    }
```

第一个 K tile 承担"初始化累加器"的职责，所以要点比后面多。

consumer_try_wait + consumer_wait 等待 Producer 的 TMA 加载完成，即 full_barrier 翻相；在这之前 smem 里的 tCrA/tCrB 还不能读。

warpgroup_fence_operand(accum) 是一道编译器屏障，防止编译器把后续对 accum 的读写提前重排到 WGMMA 之前，或者把 accum 的值缓存在寄存器里不落回。WGMMA 是异步指令，编译器并不知道它会在后面某个时刻才真正读写 accum，如果不加这条 fence，编译器可能把"初始化"或"读取累加器"的动作挪到错误的位置，导致读到旧值或写错寄存器。每次发 WGMMA 前后对累加器操作时都要 fence 一次。

warpgroup_arrive() 标记这个 warp group 进入一段"要发一组异步 WGMMA"的区域，和末尾的 warpgroup_commit_batch() 配对，把中间发出的 WGMMA 指令打包成一个 batch 提交给硬件；`warpgroup_wait<N>()` 之后就是按 batch 粒度等这些异步指令完成。

accumulate_ = ScaleOut::Zero 让第一条 MMA 覆盖写入累加器而不是累加上去。累加器寄存器在 partition_fragment_C 之后是未初始化的，对第一条 MMA 用 Zero 相当于令 D = A*B，把其中的 +C 省掉，结果直接落进干净的累加器；之后 k_block 循环把 accumulate_ 改成 One，后续每条 MMA 都在已有结果上累加。如果不这样处理，要么得先手动清零累加器（多一遍寄存器写），要么第一条 MMA 就会累加到垃圾值上。

cute::gemm(...) 每调用一次发出一条异步 WGMMA，发出后线程不阻塞，继续往下走。

#### 4.7.2 Prologue 续 额外的 MMA

```cpp
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;

    warpgroup_fence_operand(accum);
    CUTLASS_PRAGMA_UNROLL
    for (int k_tile_prologue = prologue_mma_count - 1; k_tile_prologue > 0; --k_tile_prologue)
    {
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, barrier_token);

      int read_stage = smem_pipe_read.index();
      warpgroup_arrive();
      cute::gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), accum);
      warpgroup_commit_batch();

      ++smem_pipe_read;
    }
```

如果 K_PIPE_MMAS > 1，这里有额外的 prologue MMA。基础版 K_PIPE_MMAS = 1，所以 prologue_mma_count = 1，这个循环不执行。

#### 4.7.3 主循环

```cpp
    warpgroup_fence_operand(accum);
    k_tile_count -= prologue_mma_count;

    CUTLASS_PRAGMA_NO_UNROLL
    for ( ; k_tile_count > 0; --k_tile_count)
    {
      // 等待数据可用
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, barrier_token);

      int read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      // 发 WGMMA
      cute::gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), accum);
      warpgroup_commit_batch();

      // 等待 K_PIPE_MMAS 步之前的 MMA 完成
      warpgroup_wait<K_PIPE_MMAS>();
      warpgroup_fence_operand(accum);

      // 释放 smem buffer 给 Producer
      pipeline.consumer_release(smem_pipe_release);

      // 推进读指针和释放指针
      ++smem_pipe_read;
      ++smem_pipe_release;
    }
```

主循环的核心流程：

1. consumer_wait：等待当前 stage 的 TMA 数据
2. warpgroup_arrive() + cute::gemm() + warpgroup_commit_batch()：发 WGMMA 指令。注意 smem_pipe_release 比 smem_pipe_read 慢 K_PIPE_MMAS 步，所以这里读 stage 和稍后释放的 stage 不是同一个
3. warpgroup_wait<K_PIPE_MMAS>()：等待 K_PIPE_MMAS 步之前发出的 MMA 完成。由于 K_PIPE_MMAS=1，这里等待 1 步前那条 MMA，确保它已经读完对应的 smem
4. consumer_release：通知 Producer，smem_pipe_release 指向的那个 stage 的 smem 已经用完，可以继续加载
5. 推进 smem_pipe_read 和 smem_pipe_release

流水线 overlap 的来源是把"读"和"释放"分开：本轮发的是第 i 个 stage 的 WGMMA，同步等待的却是第 i-1 个 stage 的 MMA，释放的也是第 i-1 个 stage。这样第 i 条 MMA 刚发出、还没算完时，第 i-1 条已经确认读完、它的 smem 可以放行给 Producer。于是同一时刻 Producer 能往里填新数据、Consumer 手上还压着一到两条在途 MMA，加载与计算真正并行。warpgroup_wait<1> 是这里的关键：它只等最旧的一条，允许最新的一条在途，既保证 smem 释放安全，又不会把流水线卡成串行。

### 4.8 mma_tail 方法

```cpp
  CUTLASS_DEVICE void
  mma_tail(MainloopPipeline pipeline, PipelineState smem_pipe_release, int k_tile_count) {
    int prologue_mma_count = min(K_PIPE_MMAS, k_tile_count);
    k_tile_count -= prologue_mma_count;

    smem_pipe_release.advance(k_tile_count);

    // 等待所有 WGMMA 完成
    warpgroup_wait<0>();

    for (int count = 0; count < prologue_mma_count; ++count) {
      pipeline.consumer_release(smem_pipe_release);
      ++smem_pipe_release;
    }
  }
```

- warpgroup_wait<0>()：等待所有在途的 WGMMA 完成（参数 0 表示不允许有任何在途的 MMA）
- 释放剩余的 smem buffer

---

## 5. CollectiveEpilogue 详解

Epilogue 的实现在 sm90_epilogue_tma_warpspecialized.hpp 中。它负责计算 D = alpha * accum + beta * C 并将结果写回全局内存。

### 5.1 整体架构

```cpp
  // TMA pipeline for loading C
  using LoadPipeline = cutlass::PipelineTransactionAsync<StagesC>;
  // TMA pipeline for storing D
  using StorePipeline = cute::conditional_t<ReuseSmemC,
                          cutlass::PipelineTmaStore<StagesC, StagesD-1>,
                          cutlass::PipelineTmaStore<StagesD>>;
```

- LoadPipeline（PipelineTransactionAsync）：用于加载 C 的 TMA pipeline，基于 transaction barrier
- StorePipeline（PipelineTmaStore）：用于存储 D 的 TMA pipeline，这是一个纯 Producer 端的 pipeline（Consumer 是 TMA 硬件）

### 5.2 Epilogue 的共享内存

```cpp
  struct SharedStorage {
    struct TensorStorage {
      using CollectiveStorage = cute::conditional_t<not is_source_supported, CollectiveStorageWithoutC,
                                  cute::conditional_t<ReuseSmemC, CollectiveStorageReuseC, CollectiveStorageWithC>>;
      CollectiveStorage collective;
      using FusionStorage = typename FusionCallbacks::SharedStorage;
      FusionStorage thread;
    } tensors;
    using PipelineStorage = typename LoadPipeline::SharedStorage;
    PipelineStorage pipeline;
  };
```

三种共享内存配置：
1. CollectiveStorageWithoutC：没有 C 矩阵（beta=0），只有 smem_D
2. CollectiveStorageWithC：C 和 D 各有独立的 smem 缓冲区
3. CollectiveStorageReuseC：C 和 D 共享 smem（先加载 C，消费完后复用为 D 的缓冲区）

### 5.3 load 方法在 Producer 端加载 C

```cpp
  template<class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL, class TiledMma>
  CUTLASS_DEVICE auto
  load(LoadPipeline load_pipeline,
       LoadPipelineState load_pipe_producer_state,
       ProblemShapeMNKL problem_shape_mnkl,
       TileShapeMNK tile_shape_MNK,
       TileCoordMNKL tile_coord_mnkl,
       TiledMma tiled_mma,
       int thread_idx,
       TensorStorage& shared_tensors,
       int subtile_idx=-1) {
```

这个方法由 Producer Warp 调用，加载 C 矩阵的 tile：

```cpp
    auto [M, N, K, L] = problem_shape_mnkl;
    auto [m_coord, n_coord, k_coord, l_coord] = tile_coord_mnkl;

    // 获取 C 的 TMA 张量
    Tensor mC_mn = params.tma_load_c.get_tma_tensor(make_shape(M,N,L));
    Tensor mC = coalesce(mC_mn, take<0,2>(CtaTileMNK{}));
    Tensor gC = local_tile(mC, take<0,2>(CtaTileMNK{}), coord_shape);  // (CTA_M,CTA_N)

    // 按 epilogue subtile 进一步切分
    auto ptr_sC = shared_tensors.collective.smem_C.begin();
    Tensor gC_epi = flat_divide(gC, EpilogueTile{});  // (EPI_TILE_M,EPI_TILE_N,EPI_M,EPI_N)
    Tensor sC_epi = make_tensor(make_smem_ptr(ptr_sC), SmemLayoutC{});  // (EPI_TILE_M,EPI_TILE_N,PIPE_C)
```

- C 矩阵的 tile 按 EpilogueTile 进一步切分成更小的 subtile
- 这种 subtiling 是为了避免 epilogue 占用太多 smem 导致 mainloop 并行度减少

```cpp
    // 循环遍历所有 epilogue subtile
    CUTLASS_PRAGMA_UNROLL
    for (int epi_n = 0; epi_n < size<3>(gC_epi); ++epi_n) {
      CUTLASS_PRAGMA_UNROLL
      for (int epi_m = 0; epi_m < size<2>(gC_epi); ++epi_m) {
        // 获取 pipeline 锁
        uint64_t* tma_barrier = load_pipeline.producer_get_barrier(load_pipe_producer_state);
        load_pipeline.producer_acquire(load_pipe_producer_state);

        // 发 TMA 加载 C
        if (issue_tma_load && is_C_load_needed) {
          copy(params.tma_load_c.with(*tma_barrier, mcast_mask),
               bGS_gC(_,_,_,epi_m,epi_n), bGS_sC(_,_,_,load_pipe_producer_state.index()));
          load_pipeline.producer_expect_transaction(load_pipe_producer_state);
        }

        // 提交并推进
        load_pipeline.producer_commit(load_pipe_producer_state);
        ++load_pipe_producer_state;
      }
    }
```

对每个 epilogue subtile：
1. producer_acquire：等待 smem buffer 空闲
2. copy(...)：发 TMA 加载 C
3. producer_expect_transaction：设置 transaction bytes
4. producer_commit：提交
5. 推进 pipeline state

### 5.4 store 方法在 Consumer 端做融合计算与存储 D

这是 epilogue 最复杂的方法，包含融合计算和数据写回。

```cpp
  template<class ProblemShapeMNKL, class TileShapeMNK, class TileCoordMNKL,
           class AccEngine, class AccLayout, class TiledMma>
  CUTLASS_DEVICE auto
  store(LoadPipeline load_pipeline,
        LoadPipelineState load_pipe_consumer_state,
        StorePipeline store_pipeline,
        StorePipelineState store_pipe_producer_state,
        ProblemShapeMNKL problem_shape_mnkl,
        TileShapeMNK tile_shape_MNK,
        TileCoordMNKL tile_coord_mnkl,
        cute::Tensor<AccEngine,AccLayout> accumulators,
        TiledMma tiled_mma,
        int thread_idx,
        TensorStorage& shared_tensors,
        int subtile_idx=-1) {
```

#### 5.4.1 准备工作

```cpp
    // 获取 D 的 TMA 张量
    Tensor mD_mn = params.tma_store_d.get_tma_tensor(make_shape(M,N,L));
    Tensor mD = coalesce(mD_mn, take<0,2>(CtaTileMNK{}));
    Tensor gD = local_tile(mD, take<0,2>(CtaTileMNK{}), coord_shape);  // (CTA_M,CTA_N)
    Tensor gD_epi = flat_divide(gD, EpilogueTile{});  // (EPI_TILE_M,EPI_TILE_N,EPI_M,EPI_N)

    // 创建 smem tensor 视图
    Tensor sC_epi = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(ptr_sC), SmemLayoutC{}));
    Tensor sD_epi = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(ptr_sD), SmemLayoutD{}));
```

#### 5.4.2 线程分区

```cpp
    // Register to Register copy (如有需要)
    TiledCopy tiled_r2r = [...]();
    ThrCopy thread_r2r = tiled_r2r.get_slice(thread_idx);

    // Register to Smem copy
    TiledCopy tiled_r2s = [...]();
    ThrCopy thread_r2s = tiled_r2s.get_slice(thread_idx);
    Tensor tRS_rAcc = thread_r2s.retile_S(accumulators);  // ((R2S,R2S_V),MMA_M,MMA_N)
    Tensor tRS_sD   = thread_r2s.partition_D(sD_epi);    // (R2S,R2S_M,R2S_N,PIPE_D)

    // Smem to Register copy (加载 C)
    TiledCopy tiled_s2r = make_tiled_copy_S(Copy_Atom<CopyOpS2R, SmemElementC>{}, tiled_copy_C_atom);
    ThrCopy thread_s2r = tiled_s2r.get_slice(thread_idx);
    Tensor tSR_sC = thread_s2r.partition_S(sC_epi);  // (S2R,S2R_M,S2R_N,PIPE_C)
    Tensor tSR_rC = thread_s2r.retile_D(tRS_rC);    // (S2R,S2R_M,S2R_N)

    // Smem to Gmem copy (TMA store)
    ThrCopy thrblk_s2g = params.tma_store_d.get_slice(Int<0>{});
    Tensor bSG_sD = thrblk_s2g.partition_S(sD_epi);  // (S2G,S2G_M,S2G_N,PIPE_D)
    Tensor bSG_gD = thrblk_s2g.partition_D(gD_epi);  // (S2G,S2G_M,S2G_N,EPI_M,EPI_N)
```

这里设置了多种 copy 操作：
- R2R（Register to Register）：可选的寄存器间变换
- R2S（Register to Smem）：将计算结果从寄存器写入共享内存
- S2R（Smem to Register）：将 C 从共享内存加载到寄存器
- S2G（Smem to Gmem）：TMA 存储，将 D 从共享内存写入全局内存

#### 5.4.3 融合回调与 EVT

```cpp
    auto cst_callbacks = fusion_callbacks.template get_consumer_store_callbacks<RefSrc>(cst_args);
```

epilogue 的逐元素计算不写死在主循环里，而是交给 FusionCallbacks 这套回调，由它在遍历 smem 中每个值的时候算出该写出去的 D。最简单的融合是 LinearCombination（D = alpha*accum + beta*C），但实际算子常常还需要加 bias、加激活（ReLU、GELU）、做逐行缩放，这些没法用一个固定的线性组合表达。

CUTLASS 把这套可组合的逐元素运算统一成 Epilogue Visitor Tree（EVT，实现位于 epilogue/fusion/）。EVT 的思路是把每种运算做成一个节点：节点既可以是叶子（读累加器、读 C、读一个 bias 张量），也可以是内部节点（把若干子节点的结果按某种方式合并，比如线性组合、逐元素激活）。把这些节点拼成一棵树，collective 层对每个元素做一次自底向上的树遍历，就得到了最终的 D。于是从 LinearCombination 到 LinCombEltAct（线性组合后接激活），再到 LinCombPerRowBiasEltAct（带 per-row bias 和激活），都只是换一棵树，主循环的骨架不用改。

这个 warp-specialized kernel 正是启用 EVT 的地方。它的 epilogue schedule 走 Sm90TmaWarpSpecialized，builder 会把 epilogue 构造成带 FusionCallbacks 的 CollectiveEpilogue，默认融合可以只是 LinearCombination，但接上更复杂的 EVT 树也无需改动 kernel 层代码。对比前面非 warp 特化的 KernelTma——那里固定用 LinearCombination、没有 EVT、也不走 TMA 存储——这里的 epilogue 明显更重：多了 EVT 的树遍历，还要借助 smem 暂存才能用 TMA store 把 D 写回。

回调提供以下入口点，主循环在这些时机调用：
- begin() / end()：循环前后的初始化与收尾
- begin_loop() / end_loop()：每次迭代的前后
- previsit()：加载 C 之前
- visit()：核心融合计算，对每个 fragment 调用，即遍历 EVT 树求值
- postreduce()：reduce 之后、TMA store 之前
- tma_store()：TMA store 相关操作
- reduce()：smem 级别的 reduction

#### 5.4.4 主循环

```cpp
    for (int epi_n = 0; epi_n < size<3>(gD_epi); ++epi_n) {
      for (int epi_m = 0; epi_m < size<2>(gD_epi); ++epi_m) {
        // 1. 等待 C 的 TMA 加载完成
        if (is_producer_load_needed) {
          load_pipeline.consumer_wait(load_wait_state);
          if (is_C_load_needed) {
            // 2. 从 smem 加载 C 到寄存器
            copy(tiled_s2r, tSR_sC(_,_,_,load_wait_state.index()), tSR_rC);
          }
        }

        // 3. 融合计算：visit 回调
        // 对每个 MMA tile 调用 cst_callbacks.visit()
        tRS_rCompute_frg(epi_v) = cst_callbacks.visit(tRS_rAcc_frg_mn(r2s_v + epi_v), epi_v, epi_m, epi_n);

        // 4. 释放 smem_C buffer（如果不复用）
        if (is_producer_load_needed && not ReuseSmemC) {
          load_pipeline.consumer_release(load_pipe_consumer_state);
        }

        // 5. 类型转换：accum 类型 -> D 类型
        tRS_rD_frg(i) = cutlass::NumericArrayConverter<SmemElementD, RegisterElementD, FragmentSize>{}(tRS_rCompute_frg(i));

        // 6. 从寄存器写入 smem
        copy(tiled_r2s, tRS_rD, tRS_sD(_,_,_,store_pipe_producer_state.index()));

        // 7. TMA store：从 smem 写入 gmem
        tma_store_fn(epi_m, epi_n);
      }
    }
```

主循环对每个 epilogue subtile：
1. 等待 C 加载：consumer_wait 等待 TMA 加载 C 完成
2. 加载 C 到寄存器：从 smem 读取 C
3. 融合计算：调用 visit 执行 D = alpha * accum + beta * C 等操作
4. 释放 smem_C：如果不复用，通知 Producer 可以加载下一块 C
5. 类型转换：将计算结果转换为 D 的类型
6. 写入 smem_D：将结果从寄存器写入共享内存
7. TMA store：通过 TMA 将 D 从 smem 写入全局内存

#### 5.4.5 TMA Store 函数

```cpp
    auto tma_store_fn = [&] (int epi_m, int epi_n) {
      // 确保 smem 写入对 TMA 可见
      cutlass::arch::fence_view_async_shared();
      synchronize();

      // 发 TMA store 指令
      if (issue_tma_store) {
        copy(params.tma_store_d, bSG_sD(_,_,_,store_pipe_producer_state.index()),
             bSG_gD(_,_,_,epi_m,epi_n));
      }

      // 提交 TMA store
      if (issue_tma_store) {
        store_pipeline.producer_commit(store_pipe_producer_state);
      }
      ++store_pipe_producer_state;

      // 如果复用 smem，等待 TMA store 完成后释放 smem_C buffer
      if constexpr (ReuseSmemC) {
        if (issue_tma_store) {
          store_pipeline.producer_acquire(store_pipe_producer_state);
        }
        synchronize();
        bool store_finished = issued_stores > StorePipeline::UnacquiredStages;
        if (store_finished) {
          if (is_producer_load_needed) {
            load_pipeline.consumer_release(load_pipe_consumer_state);
          }
          ++load_pipe_consumer_state;
        }
      }
    };
```

- fence_view_async_shared()：确保异步的 smem 写入（register→smem 的 copy）对 TMA 单元可见
- synchronize()：named barrier 同步，确保所有线程都发了 fence
- copy(...)：发 TMA store 指令（Warp 0 的线程发）
- producer_commit：提交 TMA store
- 如果复用 smem：需要等待 TMA store 完成后才能释放 smem buffer 给 Producer 加载下一块 C

### 5.5 store_tail 方法

```cpp
  CUTLASS_DEVICE auto
  store_tail(LoadPipeline load_pipeline,
             LoadPipelineState load_pipe_consumer_state,
             StorePipeline store_pipeline,
             StorePipelineState store_pipe_producer_state) {
    // 等待所有 TMA store 完成
    store_pipeline.producer_tail(store_pipe_producer_state);
    issued_stores = 0;

    // 如果复用 smem，释放剩余的 buffer
    if constexpr (ReuseSmemC) {
      if (fusion_callbacks.is_producer_load_needed()) {
        constexpr int release_stages = cute::min(StorePipeline::UnacquiredStages, get_load_pipe_increment(CtaTileMNK{}));
        for (int stage = 0; stage < release_stages; ++stage) {
          load_pipeline.consumer_release(load_pipe_consumer_state);
          ++load_pipe_consumer_state;
        }
      }
    }
    return cute::make_tuple(load_pipe_consumer_state, store_pipe_producer_state);
  }
```

producer_tail 等待所有 TMA store 完成。如果复用 smem，还需要释放剩余的 buffer。

---

## 6. 流水线设计分析

### 6.1 PipelineTmaAsync 的设计

PipelineTmaAsync 是整个算子的核心同步机制，定义在 sm90_pipeline.hpp 中。

#### 6.1.1 Barrier 对

```cpp
template <int Stages_>
class PipelineTmaAsync {
public:
  using FullBarrier = cutlass::arch::ClusterTransactionBarrier;
  using EmptyBarrier = cutlass::arch::ClusterBarrier;
  using ProducerBarrierType = FullBarrier::ValueType;
  using ConsumerBarrierType = EmptyBarrier::ValueType;
  static constexpr uint32_t Stages = Stages_;

  struct SharedStorage {
    FullBarrier full_barrier_[Stages];
    EmptyBarrier empty_barrier_[Stages];
  };
```

每个 pipeline stage 有两个 barrier：
- full_barrier（ClusterTransactionBarrier）：Producer 到达时设置 transaction bytes，TMA 完成后硬件自动 arrive。Consumer wait 这个 barrier 表示"数据已就绪"。
- empty_barrier（ClusterBarrier）：Consumer 到达表示"数据已消费完"。Producer wait 这个 barrier 表示"缓冲区可写"。

#### 6.1.2 工作时序

以 3 级流水线为例，Producer 依次发出 TMA 加载、Consumer 在数据就绪后依次做 WGMMA，两边的推进过程如下。

详细步骤：

1. Producer 初始状态：phase=1（反相），不需要等待 empty_barrier
2. Producer stage 0：
   - producer_acquire(0, phase=1)：wait empty_barrier[0] phase=1 → 立即通过（初始为空）
   - arrive_and_expect_tx(bytes)：设置 full_barrier[0] 的 transaction bytes
   - 发 TMA 指令（关联 full_barrier[0]）
   - TMA 完成后硬件自动 arrive full_barrier[0]
3. Consumer stage 0：
   - consumer_wait(0, phase=0)：wait full_barrier[0] phase=0 → 等 TMA 完成
   - 发 WGMMA 指令
   - warpgroup_wait：等 WGMMA 完成
   - consumer_release(0)：arrive empty_barrier[0] phase=0
4. Producer stage 3（回到 stage 0）：
   - producer_acquire(0, phase=0)：wait empty_barrier[0] phase=0 → 等 Consumer 释放
   - ... 循环继续

#### 6.1.3 Phase 翻转机制

```cpp
struct PipelineState {
  int index_ = 0;
  uint32_t phase_ = 0;
  uint32_t count_ = 0;

  CUTLASS_DEVICE
  void operator++() {
    if constexpr (Stages > 0) {
      ++index_;
      ++count_;
      if (index_ == Stages) {
        index_ = 0;
        phase_ ^= 1;  // 翻转 phase
      }
    }
  }
};
```

PipelineState 追踪三个信息：
- index_：当前在环形缓冲区中的位置（0 到 Stages-1）
- phase_：相位，每次绕回时翻转（0→1→0→...）
- count_：总计推进了多少步

Phase 的作用：barrier 是带相位的，wait(phase) 会等待直到 barrier 的相位与 phase 匹配。这样即使 barrier 被多次 arrive，也能区分是"这次"的数据就绪还是"上次"的。

#### 6.1.4 Producer API

```cpp
  // 尝试获取（非阻塞，返回 token）
  CUTLASS_DEVICE
  ProducerToken producer_try_acquire(PipelineState state, uint32_t skip_wait = false);

  // 阻塞获取
  CUTLASS_DEVICE
  void producer_acquire(PipelineState state);

  // 获取 barrier 指针（用于关联 TMA 操作）
  CUTLASS_DEVICE
  ProducerBarrierType* producer_get_barrier(PipelineState state);

  // 设置 transaction bytes 并 arrive
  CUTLASS_DEVICE
  void producer_commit(PipelineState state, uint32_t bytes);

  // 等待所有 stage 被 Consumer 释放
  CUTLASS_DEVICE
  void producer_tail(PipelineState state);
```

producer_acquire 的实现：
```cpp
  CUTLASS_DEVICE
  void producer_acquire(uint32_t stage, uint32_t phase) {
    empty_barrier_ptr_[stage].wait(phase);  // 等待 Consumer 释放

    if (params_.is_leader) {
      full_barrier_ptr_[stage].arrive_and_expect_tx(params_.transaction_bytes);
    }
  }
```

Leader 线程在获取后立即设置 full_barrier 的 expect_tx，这样 TMA 完成后 barrier 就会自动 flip。

#### 6.1.5 Consumer API

```cpp
  // 尝试等待（非阻塞，返回 token）
  CUTLASS_DEVICE
  ConsumerToken consumer_try_wait(PipelineState state, uint32_t skip_wait = false);

  // 阻塞等待
  CUTLASS_DEVICE
  void consumer_wait(PipelineState state);

  // 释放 stage（通知 Producer 可以写入）
  CUTLASS_DEVICE
  void consumer_release(PipelineState state);
```

consumer_release 的实现：
```cpp
  CUTLASS_DEVICE
  void consumer_release(uint32_t stage) {
    // 多个 consumer 线程需要 arrive empty_barrier
    // 使用 cluster barrier 的 arrive 机制
    if (is_signaling_thread_) {
      empty_barrier_ptr_[stage].arrive(dst_blockid_, ...);
    }
  }
```

Consumer 的多个线程需要通过 arrive 来通知 Producer。在 cluster 模式下，通过 spread_arrivals_to_warpgroup 将 arrival 责任分散到不同线程，避免热点。

### 6.2 PipelineTransactionAsync

Epilogue 使用的 PipelineTransactionAsync 与 PipelineTmaAsync 类似，但有一些区别：

- 也使用 full_barrier（transaction barrier）和 empty_barrier
- 但 Producer 的角色不同：Producer 发 TMA 加载 C，Consumer 是 Consumer Warp Group
- producer_expect_transaction 和 producer_commit 分开调用，允许更灵活的 transaction 设置

### 6.3 PipelineTmaStore

Store pipeline 是最简单的：
- 没有 full_barrier（因为 TMA store 不需要等待数据就绪，数据已经在 smem 中）
- 只有计数器追踪在途的 TMA store 数量
- producer_acquire 等待在途 store 数量低于阈值
- producer_commit 增加在途计数
- producer_tail 等待所有 store 完成

---

## 7. 流程总结

把前面所有内容串起来，完整的一个 GEMM 计算执行流程如下。

### 7.1 主机端流程

```
1. 用户定义类型、TileShape、ClusterShape、调度策略
2. CollectiveBuilder 生成 CollectiveMainloop 和 CollectiveEpilogue 类型
3. 组装成 GemmKernel = GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>
4. GemmUniversalAdapter<GemmKernel> 提供 device 级 API
5. 构造 Arguments，调用 initialize()：
   a. to_underlying_arguments() 将 Arguments 转换为 Params
   b. 在此过程中创建 TMA 描述符
6. 调用 run()：
   a. 计算 grid/block 形状
   b. 分配 smem
   c. 启动 kernel
```

### 7.2 设备端流程（每个 CTA）

```
1. 线程索引计算，确定角色（Producer/Consumer）

2. TMA 描述符预取（warp 0, lane 0）

3. Pipeline 初始化：
   - MainloopPipeline (PipelineTmaAsync<Stages>)
   - EpiLoadPipeline (PipelineTransactionAsync<StagesC>)
   - EpiStorePipeline (PipelineTmaStore<StagesD>)
   - 初始化 barrier 数组

4. Cluster 同步

5. Producer warp group (thread 0-127，实际只有 Warp 0 干活) 执行：
   a. Mainloop Load:
      for k = 0 to K_tiles-1:
        producer_acquire(stage)        # 等 empty_barrier
        TMA load A,B → smem[stage]     # 关联 full_barrier
        ++producer_state
   b. load_tail: 等待所有 stage 被消费
   c. Epilogue Load C:
      for each epi_subtile:
        producer_acquire(stage)
        TMA load C → smem_C[stage]
        ++producer_state
   d. load_tail

6. Consumer Warp Group (128 threads) 执行：
   a. Mainloop MMA:
      - Prologue: wait → WGMMA(first k_tile)
      - Main loop: for k = 1 to K_tiles-1:
        wait(stage)                    # 等 full_barrier (TMA 完成)
        WGMMA(stage)                   # 异步 WGMMA
        warpgroup_wait<1>()            # 等前一个 WGMMA 完成
        consumer_release(stage)        # 释放 empty_barrier
        ++consumer_state
      - mma_tail: warpgroup_wait<0>()  # 等所有 WGMMA 完成
   b. Epilogue Store:
      for each epi_subtile:
        wait(C_load)                   # 等 C 的 TMA 加载
        load C from smem to register
        D = alpha * accum + beta * C   # 融合计算
        convert D type
        store D from register to smem
        TMA store D from smem to gmem
      store_tail: 等所有 TMA store 完成

7. Kernel 结束
```

---

## 8. 与 multistage 非特化版本的对比

前面分析的是 warp-specialized 版本。作为对照，这里把上一个非特化的 multistage 算子（KernelTma，实现在 sm90_gemm_tma.hpp 与 collective/sm90_mma_tma_gmma_ss.hpp）和本算子在实现结构与异步执行上的差异归纳一下。两者用的是同一套 TMA、WGMMA 和 PipelineTmaAsync 多级流水，区别集中在“谁来发指令”和“指令流怎么排”。

### 8.1 线程模型与调用结构

| 维度 | KernelTma（非特化） | KernelTmaWarpSpecialized |
|------|--------------------|--------------------------|
| CTA 线程数 | 128 | 256 |
| warp group 划分 | 1 个 | 2 个（Producer 组 + Consumer 组） |
| Pipeline role | ProducerConsumer（每线程两职兼是） | Producer / Consumer 分开 |
| mainloop 调用 | operator() 一次走完 | load() 与 mma() 两个函数 |
| 加载与计算所在线程 | 同一批线程 | 不同 warp group |

非特化版的 MaxThreadsPerBlock 取自 CollectiveMainloop::ThreadCount，也就是 size(TiledMma{})，128 个线程、一个 warp group。mainloop 的 collective 只暴露一个 operator()，加载和计算都在它的循环体里，由同一批线程交替完成；构造 Pipeline 时 params.role 设成 ThreadCategory::ProducerConsumer，表示每个线程既是生产者又是消费者。warp-specialized 版则把 MaxThreadsPerBlock 算成 size(TiledMma{}) + NumLoadWarpGroups * NumThreadsPerWarpGroup，即 128 + 128 = 256，并把加载和计算拆成 load() 和 mma() 两个成员函数，分别放进 kernel operator() 的 Producer 分支和 Consumer 分支，由两个 warp group 各跑各的。

### 8.2 主循环里加载与计算的组织

非特化版的 collective operator() 先由 warp 0 的 lane 0 预取若干个 TMA（min(K_PIPE_MAX, k_tile_count) 个 prologue load），再让全部 128 个线程进主循环，循环体内每轮大致依次是 consumer_wait → warpgroup_arrive → cute::gemm → warpgroup_commit_batch → warpgroup_wait<K_PIPE_MMAS> → consumer_release，随后（仍由 warp 0 lane 0）producer_acquire 发下一次 A/B 的 TMA、推进 write stage。加载指令就夹在计算指令的前后，同一条指令流里先后执行。

warp-specialized 版则把这两段彻底分到两个函数里。Producer 的 load() 是一个纯 TMA 循环，循环体只有 producer_acquire → producer_get_barrier → 发 A、B 的 copy → 推进 write stage，里面不出现任何 WGMMA；Consumer 的 mma() 是一个纯计算循环，循环体只有 consumer_wait → 发起 WGMMA → warpgroup_wait → consumer_release，里面不出现任何 TMA。两条指令流物理上分开，彼此不再交错。

### 8.3 异步执行的重叠方式

非特化版的重叠靠的是 TMA 和 WGMMA 各自的异步硬件：线程发出一条 TMA 后不必等它搬完就能继续往下走，等它在后台搬的同时线程在前台算 WGMMA。但发起这两类指令的是同一批线程，一个 warp 在任一时刻只处在指令流的一个位置上——它要先 consumer_release 腾出 stage，才能 producer_acquire 发下一条 TMA。也就是说，搬运与计算虽然各自异步，发射这两个动作本身仍被串行化在同一条 warp 指令流里。

warp-specialized 版的重叠靠的是两条独立的 warp 指令流并行。Producer warp 可以一口气把 TMA 发到所有空 stage 用完为止，Consumer warp 只要数据就绪就可以不停地做 WGMMA，任何一方在某个 barrier 上停住都不会占用另一方的发射带宽。这带来几点实际好处：流水可以做得更深；Producer 用不到多少寄存器、Consumer 需求很大，能做寄存器重分配；Producer 在发完最后一批 TMA 后可以立刻用 launch_dependent_grids 通知依赖的 grid 启动。

### 8.4 Pipeline 与 epilogue 的差别

非特化版的 Pipeline 在 collective 的 operator() 内部构造，prologue 预取之后用 __syncthreads()（集群时用 cluster_arrive/cluster_wait）对齐，主循环结束再 mma_tail → 全体 128 个线程顺序进入 epilogue，整块同步地做完 C 的加载、融合和 D 的写回。

warp-specialized 版的 Pipeline 在 kernel 层构造，Producer 和 Consumer 用显式 role 区分，epilogue 也做成第二段 warp-specialized 流水：C 的 TMA load 挂在 Producer 端、D 的 TMA store 挂在 Consumer 端。于是 Producer 发完 mainloop 的最后一批 TMA 后可以直接接着发 epilogue 的 C 加载，这段加载与 Consumer 仍在校验的 mainloop 尾部重叠，不必等整个 mainloop 收尾才开工。

---

## 结语

CUTLASS SM90 GEMM TMA WarpSpecialized 算子是 Hopper 架构新特性的集大成者：

1. TMA 实现了零线程开销的异步数据搬运
2. WGMMA 实现了从共享内存直接计算的异步矩阵乘
3. Warp Specialization 将加载和计算分离到不同的 warp group，最大化并行度
4. 多级异步 Pipeline 通过 barrier 机制实现了加载和计算的深度 overlap
5. Cluster 支持跨 CTA 的数据共享和多播
6. CollectiveBuilder 模式让用户不需要理解所有底层细节就能使用高性能 kernel

理解这个算子需要掌握 CuTe 的 layout/tile/atom 概念、Hopper 的硬件特性（TMA、WGMMA、Cluster barrier）、以及异步流水线的编程模型。

结合 CUTLASS 的 example 代码（如 examples/48_hopper_warp_specialized_gemm/）对照阅读并实际运行，可以加深理解。
