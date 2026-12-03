---
title: Cutlass 学习笔记（十五）SM90 Tile Scheduler
date: 2025-10-08 12:00:00
tags: [CUTLASS, TileScheduler, StreamK, GroupedGEMM, SM90]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 CUTLASS 4.5.0 SM90 持久化 Tile Scheduler 体系，涵盖调度器选择器、线性索引到 tile 坐标的 swizzle 光栅化映射、Stream-K 启发式分解与跨 CTA 归约，以及基于 warp 协作搜索的 Grouped GEMM 调度。
published: true
render:
  math: mathjax
---

SM90 的 Tile Scheduler 体系围绕持久化调度构建，CTA 数量与 SM 对齐，每个 CTA 在生命周期内循环领取工作，避免频繁启动和退出带来的开销。在此基础上，它通过 swizzle 光栅化改善 L2 cache 局部性，通过 Stream-K 把 wave quantization 尾部的 tile 按 K 维切分给全部 SM 以实现负载均衡，并通过独立的 Group 调度器支持每个 group 问题形状各不相同的 Grouped GEMM。三种调度器共享同一套标签选择机制和参数结构：TileSchedulerSelector 根据调度器标签和架构标签在编译期选定具体类型，PersistentTileSchedulerSm90 负责基本的静态持久化调度，PersistentTileSchedulerSm90StreamK 在其基础上加入分解模式选择与归约，PersistentTileSchedulerSm90Group 则借助异步 pipeline 在 producer 与 consumer warp 之间传递工作信息。下文按文件组织逐一展开。

## 1. 需要 Tile Scheduler 的原因

一个大的矩阵乘法 C = A × B（例如 4096×4096，K=4096）无法在一个 CTA 内完成，输出被切成多个 tile（例如 128×128），每个 tile 由一个 CTA 计算。Tile Scheduler 的职责就是决定哪个 CTA 负责哪个 tile。

非持久化调度（例如 sm90_gemm_tma.hpp 中的 KernelTma）启动与 tile 数量相同的 CTA，每个 CTA 算完一个 tile 就退出。它简单，但 CTA 数量可能远超 SM 数量，频繁的启动与退出开销可观。持久化调度则只启动与 SM 数量相当（或略多）的 CTA，每个 CTA 循环计算多个 tile，直到全部完成，再统一退出，从而摊薄了启动开销。

```text
非持久化（32 个 tile，启动 32 个 CTA）:
  CTA0: tile0 → 退出    CTA1: tile1 → 退出    ...

持久化（32 个 tile，8 个 SM，启动 8 个 CTA）:
  CTA0: tile0 → tile8 → tile16 → tile24 → 退出
  CTA1: tile1 → tile9 → tile17 → tile25 → 退出
  ...
  CTA7: tile7 → tile15 → tile23 → tile31 → 退出
```

SM90 提供三种持久化调度策略。Data-Parallel（数据并行）最简单，每个 CTA 按序处理一组完整 tile；Split-K 把 K 维切分给多个 CTA，各自算一段后归约；Stream-K 进一步把尾部 wave 的 tile 智能划分给空闲 CTA，减少 wave quantization 浪费。

wave quantization 是持久化调度要解决的核心浪费。假设 100 个 tile、8 个 SM，每 wave 处理 8 个 tile：

```text
Wave 0:  tile 0-7    (8 个 SM 全忙)
...
Wave 12: tile 96-99  (只有 4 个 SM 工作，另外 4 个空闲)
```

最后一个 wave 只有 4 个 tile，4 个 SM 闲置。Stream-K 把尾部 tile 的 K 维切开分给所有 SM，把这些闲置的算力利用起来。

## 2. 家族概览

调度器实现按文件组织在 include/cutlass/gemm/kernel/ 下：

```text
tile_scheduler.hpp                # 选择器 TileSchedulerSelector + 标签定义
tile_scheduler_detail.hpp         # 公共枚举 RasterOrder / ReductionMode / DecompositionMode
tile_scheduler_params.h           # 所有调度器的参数结构体
static_tile_scheduler.hpp         # StaticPersistentTileScheduler（CRTP 基类）
sm90_tile_scheduler.hpp           # PersistentTileSchedulerSm90
sm90_tile_scheduler_stream_k.hpp  # PersistentTileSchedulerSm90StreamK
sm90_tile_scheduler_group.hpp     # PersistentTileSchedulerSm90Group
```

类层次上，PersistentTileSchedulerSm90 继承自 CRTP 基类 StaticPersistentTileScheduler，基类通过 CRTP 回调子类的 get_work_idx_m_and_n。Stream-K 与 Group 调度器是独立类，前者引用基本调度器的静态方法，后者专用于 Grouped GEMM。

调度器标签到具体类型的映射在 tile_scheduler.hpp 中定义。PersistentScheduler 和 StaticPersistentScheduler 映射到 PersistentTileSchedulerSm90，StreamKScheduler 映射到 PersistentTileSchedulerSm90StreamK，GroupScheduler 映射到 PersistentTileSchedulerSm90Group。

| 调度器 | 适用 Kernel | 核心特点 |
|--------|------------|---------|
| PersistentTileSchedulerSm90 | WS, Cooperative | 基本持久化，每个 CTA 处理多个完整 tile |
| PersistentTileSchedulerSm90StreamK | WS, Cooperative | Stream-K 分解，负载均衡，需要 workspace |
| PersistentTileSchedulerSm90Group | Array Cooperative/Pingpong | Grouped GEMM，8 级 pipeline，per-group 调度 |

## 3. TileSchedulerSelector 选择机制

TileSchedulerSelector 是一个模板元编程工具，根据调度器标签和架构标签在编译期选择具体类。主模板没有匹配特化时触发 static_assert：

```cpp
template <
  class TileSchedulerTag,   // PersistentScheduler / StreamKScheduler / GroupScheduler
  class ArchTag,            // arch::Sm90
  class TileShape, class ClusterShape,
  uint32_t SchedulerPipelineStageCount = 2,
  class ProblemShapeType = void>
struct TileSchedulerSelector {
  static_assert(cutlass::detail::dependent_false<ArchTag>,
      "Could not select a tile scheduler for given parameters.");
};
```

SM90 的特化对应三种标签。PersistentScheduler 与 void（默认）都映射到 PersistentTileSchedulerSm90：

```cpp
template <class ArchTag, class TileShape, class ClusterShape, uint32_t Stages>
struct TileSchedulerSelector<PersistentScheduler, ArchTag, TileShape, ClusterShape, Stages> {
  using Scheduler = PersistentTileSchedulerSm90;
};

template <class ArchTag, class TileShape, class ClusterShape, uint32_t Stages>
struct TileSchedulerSelector<void, ArchTag, TileShape, ClusterShape, Stages> {
  using Scheduler = typename TileSchedulerSelector<PersistentScheduler, ...>::Scheduler;
};
```

StreamKScheduler 需要 TileShape 和 ClusterShape 作为模板参数，因为部分计算依赖编译期已知的 tile 形状：

```cpp
template <class TileShape, class ClusterShape, uint32_t Stages>
struct TileSchedulerSelector<StreamKScheduler, arch::Sm90, TileShape, ClusterShape, Stages> {
  using Scheduler = PersistentTileSchedulerSm90StreamK<TileShape, ClusterShape>;
};
```

GroupScheduler 额外需要 GroupProblemShape（每个 group 形状不同）和 SchedulerPipelineStageCount（8 级 pipeline）：

```cpp
template <class TileShape, class ClusterShape, uint32_t Stages, class GroupProblemShape>
struct TileSchedulerSelector<GroupScheduler, arch::Sm90, TileShape, ClusterShape, Stages, GroupProblemShape> {
  using Scheduler = PersistentTileSchedulerSm90Group<GroupProblemShape, SchedulerPipelineStageCount>;
};
```

kernel 中通过该选择器拿到具体类型：

```cpp
using TileScheduler = typename detail::TileSchedulerSelector<
    SchedulerTag, ArchTag, TileShape, ClusterShape,
    8,            // SchedulerPipelineStageCount
    ProblemShape>::Scheduler;
```

## 4. 公共类型

tile_scheduler_detail.hpp 定义了所有调度器共享的枚举。

RasterOrder 决定 tile 分配给 CTA 的遍历方向：

```cpp
enum class RasterOrder {
  AlongM,   // 先固定 N，遍历 M
  AlongN    // 先固定 M，遍历 N
};
```

```text
AlongN（先遍历 N，再换 M 行）:
  tile(0,0) → tile(0,1) → ... → tile(0,N-1) → tile(1,0) → ...

AlongM（先遍历 M，再换 N 列）:
  tile(0,0) → tile(1,0) → ... → tile(M-1,0) → tile(0,1) → ...
```

选择哪个方向取决于 M 与 N 的相对大小，通常选让连续 CTA 访问的 L2 cache 区域重叠更多的方向。

RasterOrderOptions 是用户选项，Heuristic 表示根据 tiles_m 与 tiles_n 的大小关系自动选择（tiles_n > tiles_m 时用 AlongM，否则用 AlongN），AlongM 与 AlongN 则强制指定。

ReductionMode 用于 Stream-K/Split-K 的归约。Deterministic 按 K 顺序依次累加、需要锁，保证浮点结果可复现；Nondeterministic 用原子累加、无严格顺序，可能更快。

DecompositionMode 指定分解方式，Heuristic 让调度器自动在 data-parallel、split-K、stream-K 之间选择，其余三个则强制指定。

## 5. 参数结构体

tile_scheduler_params.h 定义了 Host 端构建、Device 端使用的参数结构体，包含把线性索引映射到 tile 坐标所需的全部信息。

### 5.1 CTA 占用率与 grid 形状

get_max_cta_occupancy 计算一个 GPU 最多能同时运行多少 CTA（考虑 cluster 对齐）：

```cpp
static uint32_t get_max_cta_occupancy(int max_sm_per_gpc, GemmCoord cluster_shape, int sm_count) {
  auto cluster_size = cluster_shape.m() * cluster_shape.n();
  int const min_num_gpc = sm_count < max_sm_per_gpc ? 1 : sm_count / max_sm_per_gpc;
  int const max_cta_occupancy_per_gpc = max_sm_per_gpc - (max_sm_per_gpc % cluster_size);
  int cta_per_device = min_num_gpc * max_cta_occupancy_per_gpc;
  cta_per_device = sm_count < cta_per_device ? sm_count : cta_per_device;
  return cta_per_device;
}
```

注释里的例子是以 GH100 为例：8 GPC、144 SM、max_sm_per_gpc=18、cluster_size=8，则 min_num_gpc=7，每 GPC 可容纳 16 个 CTA，合计 112，再加上残余 GPC 的 SM 最终到 120（不超过 144）。

get_grid_shape 计算物理 grid 形状，分三种情况：cluster 为 1×1 时直接用 sm_count 截断；有精确的 max_active_clusters 时用它计算；否则按 GPC 结构启发式估算。truncate_by_problem_size 为 true 时 grid 不超过 problem 总 tile 数，避免启动过多空闲 CTA。

```cpp
static dim3 get_grid_shape(dim3 problem_blocks, GemmCoord cluster_shape,
                           KernelHardwareInfo hw_info, int max_swizzle_size, ...) {
  auto cluster_size = cluster_shape.m() * cluster_shape.n();
  dim3 launch_grid = (raster_order == RasterOrder::AlongN)
                     ? dim3(cluster_shape.m(), 1, 1)
                     : dim3(1, cluster_shape.n(), 1);
  if (cluster_size == 1) {
    launch_grid.y = possibly_truncate(sm_count, problem_blocks_total);
  }
  else if (max_active_clusters != 0 && max_active_clusters * cluster_size <= sm_count) {
    launch_grid.y = possibly_truncate(max_active_clusters * cluster_shape.n(), ...);
  }
  else {
    constexpr int max_sm_per_gpc = 18;  // GH100: 18 SMs/GPC
    int cta_per_device = get_max_cta_occupancy(max_sm_per_gpc, cluster_shape, sm_count);
    launch_grid.y = possibly_truncate(cta_per_device / cluster_shape.m(), ...);
  }
  return launch_grid;
}
```

### 5.2 基本调度器参数

PersistentTileSchedulerSm90Params 保存 FastDivmod 除法器和问题的 tile 维度：

```cpp
struct PersistentTileSchedulerSm90Params {
  FastDivmodU64Pow2 divmod_cluster_shape_major_{};   // cluster 的 major 维
  FastDivmodU64Pow2 divmod_cluster_shape_minor_{};   // cluster 的 minor 维
  FastDivmodU64 divmod_batch_{};                      // batch 维
  FastDivmodU64 divmod_cluster_blk_major_{};          // major 维上的 cluster 数

  uint64_t blocks_per_problem_ = 0;   // 问题总 tile 数
  int32_t log_swizzle_size_ = 0;      // swizzle 大小的对数
  RasterOrder raster_order_ = RasterOrder::AlongN;

  uint32_t problem_tiles_m_ = 0, problem_tiles_n_ = 0, problem_tiles_l_ = 0;
  uint32_t cluster_shape_m_ = 0, cluster_shape_n_ = 0;
};
```

major/minor 由 raster_order_ 决定：AlongN 时 N 是 major、M 是 minor。FastDivmod 用于 device 端把线性索引快速映射到坐标，避免昂贵的整除。blocks_per_problem_ 是总 tile 数，超过它的线性索引都是无效工作。

### 5.3 initialize 参数初始化

```cpp
void initialize(dim3 problem_blocks, GemmCoord cluster_shape,
                KernelHardwareInfo const& hw_info, int max_swizzle_size,
                RasterOrderOptions raster_order_option) {
  auto log_swizzle_size = get_log_swizzle_size(problem_blocks.x, problem_blocks.y, max_swizzle_size);
  // 向上对齐到 swizzle_size * cluster_shape 的倍数
  auto problem_blocks_m = round_up(problem_blocks.x, (1 << log_swizzle_size) * cluster_shape.m());
  auto problem_blocks_n = round_up(problem_blocks.y, (1 << log_swizzle_size) * cluster_shape.n());

  problem_tiles_m_ = problem_blocks_m / cluster_shape.m();
  problem_tiles_n_ = problem_blocks_n / cluster_shape.n();
  problem_tiles_l_ = problem_blocks.z;

  RasterOrder raster_order = get_rasterization_order(problem_blocks_m, problem_blocks_n, raster_order_option);
  blocks_per_problem_ = problem_blocks_m * problem_blocks_n * problem_blocks.z;
  divmod_batch_ = FastDivmodU64(problem_blocks_m * problem_blocks_n);

  if (raster_order == RasterOrder::AlongN) {
    divmod_cluster_shape_major_ = FastDivmodU64Pow2(cluster_shape.n());
    divmod_cluster_shape_minor_ = FastDivmodU64Pow2(cluster_shape.m());
    divmod_cluster_blk_major_ = FastDivmodU64(problem_blocks_n / cluster_shape.n());
  } else {
    divmod_cluster_shape_major_ = FastDivmodU64Pow2(cluster_shape.m());
    divmod_cluster_shape_minor_ = FastDivmodU64Pow2(cluster_shape.n());
    divmod_cluster_blk_major_ = FastDivmodU64(problem_blocks_m / cluster_shape.m());
  }
}
```

四步：算 swizzle 大小、把 problem_blocks 向上对齐到 swizzle×cluster 的倍数、选择光栅化顺序、设置 FastDivmod。

### 5.4 swizzle 大小计算

```cpp
static int32_t get_log_swizzle_size(int problem_ctas_m, int problem_ctas_n, int max_swizzle_size) {
  int min_cta_dim = platform::min(problem_ctas_m, problem_ctas_n);
  if (max_swizzle_size >= 8 && min_cta_dim >= 6) return 3;       // swizzle = 8
  else if (max_swizzle_size >= 4 && min_cta_dim >= 3) return 2;  // swizzle = 4
  else if (max_swizzle_size >= 2 && min_cta_dim >= 2) return 1;  // swizzle = 2
  else return 0;                                                 // 不 swizzle
}
```

swizzle 把连续 tile 的分配重新排列，使同一 wave 的 CTA 访问的 tile 在 L2 cache 中更集中。log_swizzle_size = 3 表示 swizzle 大小为 8（2^3）。

### 5.5 Stream-K 参数

Stream-K 参数在基本参数之外加入了分解所需的信息：

```cpp
struct PersistentTileSchedulerSm90StreamKParams {
  using UnderlyingParams = PersistentTileSchedulerSm90Params;
  // 基本参数 ...

  FastDivmodU64 divmod_clusters_mnl_{};        // 总 cluster 数
  FastDivmodU64 divmod_sk_groups_{};           // Stream-K 分组数
  FastDivmodU64 divmod_sk_units_per_group_{};  // 每组 SK 单元数
  FastDivmod divmod_tiles_per_output_tile_{};  // 每 output tile 的 K tile 数
  FastDivmod divmod_splits_{};                 // split-K 分割数

  uint64_t units_per_problem_ = 0;   // 总工作单元数
  uint32_t big_units_ = 0;           // 处理额外 K 迭代的 big unit 数
  uint32_t big_groups_ = 0;          // 处理额外 SK tile 的 big group 数
  void* reduction_workspace_ = nullptr;
  uint32_t sk_tiles_ = 0, sk_units_ = 0;
  ReductionMode reduction_mode_ = ReductionMode::Deterministic;
  uint32_t separate_reduction_units_ = 0;

  static constexpr uint32_t min_iters_per_sk_unit_ = 8u;
  static constexpr uint32_t max_sk_groups_ = 8u;
};
```

### 5.6 Stream-K 分解决策 select_decomposition_mode

这是 Stream-K 调度器最核心的启发式，决定走哪种分解：

```cpp
DecompositionMode select_decomposition_mode(/* many params */) {
  if (decomposition_mode == DecompositionMode::SplitK ||
      (decomposition_mode == DecompositionMode::Heuristic && splits > 1)) {
    sk_splits = adjust_split_count(splits, hw_info.sm_count, k_tiles_per_output_tile, ...);
    return DecompositionMode::SplitK;
  }
  uint64_t output_tiles = problem_blocks_m * problem_blocks_n * problem_blocks_l;
  dim3 grid = get_grid_shape(...);
  uint64_t ctas_per_wave = grid.x * grid.y;
  uint64_t cluster_size = cluster_shape.m() * cluster_shape.n();

  sk_tiles = get_num_sk_tiles(output_tiles, ctas_per_wave, cluster_size, k_tiles_per_output_tile, ...);
  uint64_t dp_tiles = output_tiles - sk_tiles;
  sk_units = get_num_sk_units(cluster_shape, ctas_per_sk_wave, sk_tiles, k_tiles_per_output_tile);

  if (sk_tiles == 0 || sk_units == 0) return DecompositionMode::DataParallel;

  groups = calculate_groups(...);
  auto sk_units_per_group = sk_units / groups;
  auto k_tiles_per_group = k_tiles_per_output_tile * (sk_tiles / cluster_size / groups) * cluster_size;
  k_tiles_per_sk_unit = k_tiles_per_group / sk_units_per_group;

  if (sk_tiles < sk_units && sk_units % sk_tiles == 0) {
    sk_splits = sk_units / sk_tiles;      // 退化为 Split-K 更高效
    return DecompositionMode::SplitK;
  }
  return DecompositionMode::StreamK;
}
```

决策顺序是：用户强制 Split-K 则走 Split-K；否则计算只覆盖尾部浪费的 SK tile 数；SK tile 为 0 时走 Data-Parallel；SK 单元数是 SK tile 数的整数倍时退化为 Split-K；其余进 Stream-K。

### 5.7 Stream-K tile 数计算

```cpp
static uint32_t get_num_sk_tiles(uint64_t output_tiles, uint64_t ctas_per_wave,
    uint64_t cluster_size, uint32_t k_tiles_per_output_tile,
    DecompositionMode decomposition_mode, uint64_t ctas_per_wave_in_full_clusters) {
  uint32_t full_waves = output_tiles / ctas_per_wave;
  uint32_t total_waves = (output_tiles + ctas_per_wave - 1) / ctas_per_wave;

  if (decomposition_mode == DecompositionMode::DataParallel ||
      decomposition_mode == DecompositionMode::SplitK) return 0;

  // 前 full_waves-1 个 wave 做 DP，剩下的做 SK
  uint32_t dp_waves = full_waves > 1 ? full_waves - 1 : 0;
  uint64_t sk_tiles = output_tiles - dp_waves * ctas_per_wave;

  if (full_waves == total_waves || k_tiles_per_output_tile <= min_iters_per_sk_unit_) return 0;

  if (decomposition_mode == DecompositionMode::Heuristic) {
    uint64_t tail_tiles = output_tiles - (full_waves * ctas_per_wave);
    if (2 * tail_tiles >= ctas_per_wave) return 0;  // 尾部超过半满时不做 SK
  }
  sk_tiles = (sk_tiles / cluster_size) * cluster_size;  // 对齐到 cluster
  return static_cast<uint32_t>(sk_tiles);
}
```

例子：100 个 tile、8 SM、cluster=1×1，full_waves=12、total_waves=13，dp_waves=11、dp_tiles=88，sk_tiles=12，于是前 11 个 wave 做 DP，Stream-K 单元处理剩余 12 个 tile。

### 5.8 Group 调度器参数

```cpp
template<class GroupProblemShape>
struct PersistentTileSchedulerSm90GroupParams {
  FastDivmodU64Pow2 divmod_cluster_shape_major_{}, divmod_cluster_shape_minor_{};
  FastDivmodU64 divmod_cta_shape_m_{}, divmod_cta_shape_n_{};
  uint64_t blocks_across_problem_ = 0;   // 所有 group 的总 block 数
  bool pre_processed_problem_shapes = true;
  GroupProblemShape problem_shapes_;     // 所有 group 的问题形状
  GemmCoord cta_shape_, cluster_shape_;
};
```

与基本参数的关键区别是保存了 problem_shapes_，因为每个 group 的 M、N、K 不同，tile 数要运行时动态算。

## 6. PersistentTileSchedulerSm90 基本调度器

### 6.1 类定义与 CRTP

```cpp
class PersistentTileSchedulerSm90 :
    public StaticPersistentTileScheduler<PersistentTileSchedulerSm90> {
  using BaseScheduler = StaticPersistentTileScheduler<PersistentTileSchedulerSm90>;
public:
  using Params = PersistentTileSchedulerSm90Params;
  static constexpr bool IsDynamicPersistent = false;
  using Pipeline = PipelineEmpty;                    // 不使用调度器 pipeline
  using PipelineStorage = typename Pipeline::SharedStorage;
  struct CLCResponse {};
};
```

Pipeline = PipelineEmpty 说明基本调度器不需要调度器 pipeline，工作分配是静态的，不需要 producer/consumer 通信。

CRTP 基类 StaticPersistentTileScheduler 持有线性索引和 grid 大小，并定义 WorkTileInfo：

```cpp
template<class Subclass>
class StaticPersistentTileScheduler {
  uint64_t current_work_linear_idx_;  // 当前工作的线性索引
  uint64_t total_grid_size_;          // 物理 grid 大小
public:
  struct WorkTileInfo {
    int32_t M_idx = 0, N_idx = 0, L_idx = 0;
    bool is_valid_tile = false;
    bool is_valid() const { return is_valid_tile; }
    static WorkTileInfo invalid_work_tile() { return {-1, -1, -1, false}; }
    bool is_final_split(uint32_t) const { return true; }   // 基本调度器总是最终 split
    int32_t reduction_subtile_idx() const { return -1; }   // 无归约子 tile
  };
};
```

### 6.2 构造函数的线性索引初始化

```cpp
CUTLASS_DEVICE
StaticPersistentTileScheduler(Params const& params_) : scheduler_params(params_) {
  if (params_.raster_order_ == RasterOrder::AlongN) {
    current_work_linear_idx_ = uint64_t(blockIdx.x) + uint64_t(blockIdx.y) * uint64_t(gridDim.x);
  } else {
    current_work_linear_idx_ = uint64_t(blockIdx.x) * uint64_t(gridDim.y) + uint64_t(blockIdx.y);
  }
  total_grid_size_ = uint64_t(gridDim.x) * uint64_t(gridDim.y) * uint64_t(gridDim.z);
}
```

AlongN 时 X 是 minor、Y 是 major，线性索引是 blockIdx.x + blockIdx.y × gridDim.x；AlongM 时反过来。每个 CTA 的初始索引由它在 grid 中的位置决定。

### 6.3 线性索引到 tile 坐标

```cpp
CUTLASS_DEVICE
WorkTileInfo get_current_work_for_linear_idx(uint64_t linear_idx) const {
  if (linear_idx >= scheduler_params.blocks_per_problem_) {
    return WorkTileInfo::invalid_work_tile();
  }
  uint64_t work_idx_l, remainder;
  scheduler_params.divmod_batch_(work_idx_l, remainder, linear_idx);  // 分离 batch 维

  uint64_t blk_per_grid_dim = scheduler_params.divmod_cluster_shape_minor_.divide(remainder);
  auto [work_idx_m, work_idx_n] = Subclass::get_work_idx_m_and_n(
      blk_per_grid_dim, scheduler_params.divmod_cluster_shape_major_,
      scheduler_params.divmod_cluster_shape_minor_, scheduler_params.divmod_cluster_blk_major_,
      scheduler_params.log_swizzle_size_, scheduler_params.raster_order_);

  return {work_idx_m, work_idx_n, static_cast<int32_t>(work_idx_l), true};
}
```

映射分三步：先用 divmod_batch_ 把线性索引拆成 L 和 MN 两部分，再除以 minor cluster 大小得到光栅化方向上的 cluster 线性索引，最后交给 get_work_idx_m_and_n 做 swizzle 得到 M/N 坐标。

### 6.4 swizzle 映射 get_work_idx_m_and_n

这是基本调度器的核心静态方法，把 cluster 线性索引经 swizzle 还原成 M/N：

```cpp
static CUTLASS_DEVICE cute::tuple<int32_t, int32_t>
get_work_idx_m_and_n(uint64_t blk_per_grid_dim,
    FastDivmodU64Pow2 const& divmod_cluster_shape_major,
    FastDivmodU64Pow2 const& divmod_cluster_shape_minor,
    FastDivmodU64 const& divmod_cluster_blk_major,
    int32_t log_swizzle_size, RasterOrder raster_order,
    uint64_t cta_m_in_cluster, uint64_t cta_n_in_cluster) {

  // 1. 分离 cluster_id 和 cluster 内的 major 偏移
  uint64_t cluster_id, cluster_major_offset = 0;
  divmod_cluster_shape_major(cluster_id, cluster_major_offset, blk_per_grid_dim);

  // 2. cluster 内的 minor 偏移
  uint64_t cluster_minor_offset = (raster_order == RasterOrder::AlongN)
                                  ? cta_m_in_cluster : cta_n_in_cluster;

  // 3. swizzle: 拆成组内偏移 offset 和组间索引 extra
  uint64_t offset = cluster_id & ((1 << log_swizzle_size) - 1);
  uint64_t extra  = cluster_id >> log_swizzle_size;

  // 4. 组间索引分解为 minor 和 major cluster 坐标
  uint64_t cluster_idx_minor_div_swizzle, cluster_idx_major;
  divmod_cluster_blk_major(cluster_idx_minor_div_swizzle, cluster_idx_major, extra);

  // 5. 恢复 minor 坐标（加上 swizzle 偏移）
  uint64_t cluster_idx_minor = cluster_idx_minor_div_swizzle * (1 << log_swizzle_size) + offset;

  // 6. 最终 M/N 工作索引
  auto minor_work_idx = static_cast<int32_t>(cluster_idx_minor * divmod_cluster_shape_minor.divisor + cluster_minor_offset);
  auto major_work_idx = static_cast<int32_t>(cluster_idx_major * divmod_cluster_shape_major.divisor + cluster_major_offset);

  if (raster_order == RasterOrder::AlongN) return {minor_work_idx, major_work_idx};
  else                                      return {major_work_idx, minor_work_idx};
}
```

swizzle 的本质是把连续的 cluster_id 重新排列，使同一 wave 内的 CTA 访问的 tile 在 L2 cache 中分布更均匀：

```text
无 swizzle (log_swizzle_size=0):
  cluster_id:  0  1  2  3  4  5  6  7 ...
  minor_idx:   0  1  2  3  4  5  6  7 ...
  major_idx:   0  0  0  0  0  0  0  0 ...

有 swizzle (log_swizzle_size=2, swizzle_size=4)，major 有多行时:
  cluster_id:  0  1  2  3 | 4  5  6  7 | 8  9 10 11 | 12 13 14 15
  minor_idx:   0  1  2  3 | 4  5  6  7 | 0  1  2  3 |  4  5  6  7
  major_idx:   0  0  0  0 | 0  0  0  0 | 1  1  1  1 |  1  1  1  1
```

每 swizzle_size 个 cluster 之后 minor 重置、major 递增，于是同一 wave 的 CTA 落在相邻的行上，L2 命中率更高。

### 6.5 推进与获取下一个工作

```cpp
CUTLASS_DEVICE
void advance_to_next_work(uint32_t advance_count = 1) {
  current_work_linear_idx_ += total_grid_size_ * uint64_t(advance_count);
}

CUTLASS_DEVICE
auto fetch_next_work(WorkTileInfo work_tile_info) {
  if (continue_current_work(work_tile_info)) return cute::make_tuple(work_tile_info, true);
  advance_to_next_work();
  return cute::make_tuple(get_current_work(), true);
}
```

持久化的核心是每完成一个 tile，线性索引增加 total_grid_size_（物理 grid 大小），于是 CTA 跳到下一个 wave 的对应位置：

```text
Grid 大小 = 8, 总 tile = 32:
  CTA 0: idx=0 → idx=8  → idx=16 → idx=24
  CTA 1: idx=1 → idx=9  → idx=17 → idx=25
  ...
  CTA 7: idx=7 → idx=15 → idx=23 → idx=31
```

基本调度器的 continue_current_work 总是返回 false（每个 tile 一次性完成），所以直接 advance 再取新工作。

### 6.6 基类的默认实现

基本调度器没有 split，所以这些方法都是朴素的：

```cpp
static bool compute_epilogue(WorkTileInfo const&, Params const&) { return true; }
template <class FrgTensorC>
static void fixup(Params const&, WorkTileInfo const&, FrgTensorC&, uint32_t, uint32_t) {}  // 无归约
static bool continue_current_work(WorkTileInfo&) { return false; }
static bool valid_warpgroup_in_work_tile(WorkTileInfo const&) { return true; }

static int get_work_k_tile_count(WorkTileInfo const&, ProblemShape problem_shape, TileShape tile_shape) {
  return cute::size(cute::ceil_div(cute::get<2>(problem_shape), cute::get<2>(tile_shape)));
}
static uint32_t get_work_k_tile_start(WorkTileInfo const&) { return 0u; }
```

## 7. PersistentTileSchedulerSm90StreamK Stream-K 调度

### 7.1 更丰富的 WorkTileInfo

Stream-K 的工作描述多了 K 维信息，因为一个 CTA 可能只算某个 tile 的一部分 K：

```cpp
struct WorkTileInfo {
  int32_t M_idx = 0, N_idx = 0, K_idx = 0, L_idx = 0;
  uint32_t k_tile_count = 0;        // 本次要算的 K tile 数
  uint32_t k_tile_remaining = 0;    // 整个工作单元剩余的 K tile 数
  bool is_separate_reduction = false;

  bool is_valid() const { return k_tile_count > 0 || is_separate_reduction; }
  bool is_final_split(uint32_t k_tiles_per_output_tile) const {
    return (K_idx + k_tile_count) == k_tiles_per_output_tile;  // K 到达末尾
  }
};
```

K_idx 是 K 维起始偏移（不一定从 0 开始），k_tile_count 是本次的 K tile 数（可能小于完整 K），k_tile_remaining 跨多个 tile 累计，is_separate_reduction 标记只做归约不做 MMA 的专门单元。

### 7.2 工作分配 assign_work

构造函数与基本调度器类似，额外保存 block_id_in_cluster_。核心分配逻辑在 assign_work：

```cpp
static CUTLASS_DEVICE
void assign_work(Params const& params, uint64_t linear_idx, dim3 block_id_in_cluster,
                 WorkTileInfo& work_tile_info, uint32_t &unit_iter_start) {
  auto [cta_m_in_cluster, cta_n_in_cluster, _] =
    get_current_work_cta_m_n_in_cluster(params, linear_idx, block_id_in_cluster);
  uint64_t output_tile_id = linear_idx;

  if (linear_idx >= params.units_per_problem_ * params.divmod_splits_.divisor) {
    // 情况 1：独立归约单元，只做归约和 epilogue
    auto cluster_size = params.get_cluster_size();
    uint64_t cluster_linear_reduction_unit_idx =
        params.div_cluster_size(linear_idx - params.units_per_problem_);
    uint64_t cluster_tile_idx, epi_subtile_idx;
    params.divmod_epilogue_subtile_(cluster_tile_idx, epi_subtile_idx, cluster_linear_reduction_unit_idx);
    output_tile_id = cluster_tile_idx * cluster_size;
    work_tile_info.setup_separate_reduction(epi_subtile_idx);
  }
  else if (linear_idx >= params.sk_units_ && params.divmod_splits_.divisor == 1) {
    // 情况 2：数据并行单元，算完整 tile
    output_tile_id = linear_idx - params.sk_units_ + params.sk_tiles_;
    work_tile_info.K_idx = 0;
    work_tile_info.k_tile_count = params.divmod_tiles_per_output_tile_.divisor;
    work_tile_info.k_tile_remaining = params.divmod_tiles_per_output_tile_.divisor;
  }
  else {
    // 情况 3：Stream-K 单元，算一个或多个 tile 的部分 K
    unit_iter_start = get_current_work_iter_start_possible_update_work_tile_k_remaining(
        params, linear_idx, work_tile_info);
    output_tile_id = update_output_tile_id_and_work_tile_k(
        params, work_tile_info, linear_idx, unit_iter_start, cta_m_in_cluster, cta_n_in_cluster);
  }
  update_work_tile_m_n_l(params, output_tile_id, work_tile_info, cta_m_in_cluster, cta_n_in_cluster);
}
```

三类工作由线性索引区间区分：超出 units_per_problem×splits 的是独立归约单元，落在 sk_units_ 之后的是数据并行单元，其余是 Stream-K 单元。

### 7.3 SK 单元的 K 起始计算

get_current_work_iter_start 是 Stream-K 最复杂的方法，计算一个 SK 单元的 K 迭代起始位置与数量。它先把 SK 单元按 groups 分组，组内再把 K tile 均分给单元，用 big group 和 big unit 吸收除不尽的余数，最后用 min_iters_per_sk_unit_ 与对齐约束修正边界：

```cpp
static CUTLASS_DEVICE
uint32_t get_current_work_iter_start_possible_update_work_tile_k_remaining(
    Params const& params, uint64_t linear_idx, WorkTileInfo& work_tile_info) {
  // 1. 分组
  uint64_t cluster_linear_work_idx = params.div_cluster_size(linear_idx);
  uint64_t group_idx;
  params.divmod_sk_groups_(cluster_linear_work_idx, group_idx, cluster_linear_work_idx);

  // 2. big group 多分一个 SK tile
  uint64_t sk_cluster_tiles = params.div_cluster_size(params.sk_tiles_);
  uint64_t sk_cluster_tiles_in_group = params.divmod_sk_groups_.divide(sk_cluster_tiles);
  if (group_idx < params.big_groups_) ++sk_cluster_tiles_in_group;

  // 3. 组内 K tile 数与每单元 K tile 数
  uint64_t k_tiles_in_group = sk_cluster_tiles_in_group * params.get_cluster_size()
                              * params.divmod_tiles_per_output_tile_.divisor;
  uint64_t k_tiles_per_unit_in_group = params.divmod_sk_units_per_group_.divide(k_tiles_in_group);

  // 4. big unit 处理余数
  uint64_t big_units_in_group = params.div_cluster_size(
    k_tiles_in_group - (k_tiles_per_unit_in_group * params.divmod_sk_units_per_group_.divisor));

  // 5. 拆出 split
  uint64_t split;
  params.divmod_clusters_mnl_(split, cluster_linear_work_idx, cluster_linear_work_idx);
  uint32_t unit_iter_start = (linear_idx_mult * cluster_linear_work_idx) + (k_tiles_per_split * split);

  // 6. big unit 调整：前 big_units 个单元各多算一个 K tile
  if (big_unit_cmp_lhs < big_unit_cmp_rhs) { unit_iter_start += big_unit_cmp_lhs; ++k_tiles_in_my_split; }
  else                                     { unit_iter_start += big_unit_cmp_rhs; }

  // 7. min_iters 调整：避免过小的 split
  int unused, start_tile_k_tile;
  params.divmod_tiles_per_output_tile_(unused, start_tile_k_tile, unit_iter_start);
  if (start_tile_k_tile < Params::min_iters_per_sk_unit_) {
    unit_iter_start -= start_tile_k_tile; k_tiles_in_my_split += start_tile_k_tile;
  } else if (start_tile_k_tile > (params.divmod_tiles_per_output_tile_.divisor - Params::min_iters_per_sk_unit_)) {
    auto adjustment = params.divmod_tiles_per_output_tile_.divisor - start_tile_k_tile;
    unit_iter_start += adjustment; k_tiles_in_my_split -= adjustment;
  }

  if (work_tile_info.k_tile_count == 0) work_tile_info.k_tile_remaining = k_tiles_in_my_split;
  return unit_iter_start;
}
```

big unit 的含义可用一个例子说明：若 7 个单元分 40 个 K tile，每单元 5 个还剩 5 个，于是前 5 个单元各算 6 个（big unit），后 2 个单元算 5 个。

### 7.4 跨 tile 继续 continue_current_work

一个工作单元可能跨越多个 output tile，continue_current_work 处理这种情况：

```cpp
static CUTLASS_DEVICE
bool continue_current_work_for_linear_idx(uint64_t linear_idx, uint32_t unit_iter_start,
    dim3 block_id_in_cluster, WorkTileInfo& work_tile_info, Params const& params) {
  work_tile_info.k_tile_remaining -= work_tile_info.k_tile_count;  // 减去已完成
  if (work_tile_info.k_tile_remaining == 0) return false;          // 单元完成
  fast_assign_work(unit_iter_start, params, linear_idx, block_id_in_cluster, work_tile_info);
  return work_tile_info.is_valid();
}
```

例如一个 SK 单元被分到 15 个 K tile，跨两个 output tile（每 tile 10 个 K）：第一次算 tile_A 的 K=[0,10)，剩余 5；第二次算 tile_B 的 K=[0,5)，剩余 0，返回 false。

### 7.5 fixup 跨 CTA 归约

多个 CTA 协作算同一个 output tile，各自持有部分累加器，fixup 把它们归约：

```cpp
template <class FrgTensorC>
static CUTLASS_DEVICE
void fixup(Params const& params, WorkTileInfo const& work_tile_info,
           FrgTensorC& accumulators, uint32_t num_barriers, uint32_t barrier_idx) {
  if (!requires_fixup(params, work_tile_info)) return;
  uint64_t tile_idx = output_tile_index(params, work_tile_info);
  uint64_t lock_idx = (tile_idx * num_barriers) + barrier_idx;
  ElementAccumulator* group_reduction_workspace = ...;

  if (work_tile_info.is_reduction_unit()) {
    // 独立归约单元：等所有 peer 写入后归约
    BarrierManager::wait_eq(barrier_idx, lock_workspace, barrier_group_thread_idx, lock_idx, num_peers);
    separate_reduction(accumulators, ...);
  }
  else if (!compute_epilogue(work_tile_info, params)) {
    // 中间 split：累加器写入/累加到 workspace
    if (work_tile_info.K_idx == 0) {
      BlockStripedReduceT::store(reduction_workspace_array, *accumulator_array, barrier_group_thread_idx);
    } else {
      if (params.reduction_mode_ == ReductionMode::Deterministic) {
        BarrierManager::wait_eq(barrier_idx, lock_workspace, ..., lock_idx, work_tile_info.K_idx);
      } else {
        BarrierManager::wait_lt(barrier_idx, lock_workspace, ..., lock_idx, 1);
      }
      BlockStripedReduceT::reduce(reduction_workspace_array, *accumulator_array, barrier_group_thread_idx);
    }
    BarrierManager::arrive_inc(barrier_idx, lock_workspace, ..., lock_idx, increment);
  }
  else {
    // 最终 split：加载已归约的值加到自己的累加器
    BarrierManager::wait_eq(barrier_idx, lock_workspace, ..., lock_idx, work_tile_info.K_idx);
    BlockStripedReduceT::load_add(*accumulator_array, reduction_workspace_array, barrier_group_thread_idx);
  }
}
```

三种角色：独立归约单元等所有 peer 后做 separate_reduction；中间 split 把累加器写入或累加到 workspace 并发完成信号；最终 split 从 workspace 加载已归约的值加到自己的累加器，随后做 epilogue。Deterministic 用 wait_eq 按 K 顺序累加，Nondeterministic 用 wait_lt 允许乱序。

### 7.6 epilogue 与 fixup 的判定条件

```cpp
static CUTLASS_HOST_DEVICE
bool compute_epilogue(WorkTileInfo const& work_tile_info, Params const& params) {
  return work_tile_info.is_valid() &&
         ((work_tile_info.is_final_split(params.divmod_tiles_per_output_tile_.divisor) &&
           !params.requires_separate_reduction()) || work_tile_info.is_separate_reduction);
}

static CUTLASS_HOST_DEVICE
bool requires_fixup(Params const& params, WorkTileInfo const& work_tile_info) {
  return work_tile_info.is_valid() &&
         work_tile_info.k_tile_count != params.divmod_tiles_per_output_tile_.divisor;
}
```

只有最终 split（K 到 tile 末尾）或独立归约单元才做 epilogue，中间 split 只做 MMA 与 fixup。k_tile_count 等于完整 K 时是纯数据并行，不需要 fixup。

## 8. PersistentTileSchedulerSm90Group 与 Grouped GEMM

### 8.1 与异步 pipeline 的配合

```cpp
template <class GroupProblemShape, int SchedulerPipelineStageCount>
class PersistentTileSchedulerSm90Group {
  struct GroupInfo {
    int group_idx = 0;                  // 当前 group 索引
    uint64_t start_linear_idx = 0;      // 当前 group 的起始线性索引
    uint64_t total_tiles = 0;           // 当前 group 的总 tile 数
    int32_t log_swizzle_size = 0;
  } current_group_info_;
public:
  using Pipeline = PipelineAsync<SchedulerPipelineStageCount>;  // 8 级异步 pipeline
  using SchedulerResponse = WorkTileInfo;
};
```

Group 调度器是唯一使用异步 pipeline 的调度器。它在 smem 中维护 8 级 pipeline 与对应的响应数组，Scheduler Warp 作为 producer 把工作信息写进响应槽，Consumer Warp 从中读取：

```cpp
class SharedStorage {
public:
  CUTLASS_DEVICE PipelineStorage pipeline() { return pipeline_; }
  CUTLASS_DEVICE SchedulerResponse* data() { return data_; }
private:
  alignas(16) PipelineStorage pipeline_;
  alignas(16) SchedulerResponse data_[SchedulerPipelineStageCount];  // 8 个响应槽
};
```

构造函数预先算好第一个 group 的信息，并用 warp 协作预取前若干 group 的问题形状，其余 group 在 get_work_idx_m_and_n 中动态计算。

### 8.2 跨 group 的 warp 协作搜索

每个 group 的 tile 数不同，无法预先算好全部边界，于是 Group 调度器用整个 warp（32 个 lane）并行搜索。get_work_idx_m_and_n 在当前线性索引超出当前 group 范围时触发搜索：

```cpp
template<class WorkTileInfo, class GroupInfo, /* ... */>
static CUTLASS_DEVICE
WorkTileInfo get_work_idx_m_and_n(uint64_t linear_idx, GroupInfo& group_info,
    GroupProblemShape &problem_shapes, ProblemShape (&cached_problem_shapes)[2],
    GemmCoord cta_shape, GemmCoord cluster_shape, /* FastDivmod */,
    int32_t max_swizzle_size, RasterOrder raster_order) {

  if (linear_idx >= group_info.total_tiles + group_info.start_linear_idx) {
    int lane_idx = canonical_lane_idx();
    group_info.group_idx += lane_idx;  // 每个 lane 尝试一个 group

    for (;;) {
      group_info.group_idx += NumThreadsPerWarp;
      // ... 计算每个 lane 对应 group 的 tile 数 curr_total_tiles ...

      // warp 内前缀和：得到 start_linear_idx
      #pragma unroll
      for (int i = 1; i < NumThreadsPerWarp; i *= 2) {
        auto n = __shfl_up_sync(0xffffffff, curr_total_tiles, i);
        curr_total_tiles = lane_idx >= i ? curr_total_tiles + n : curr_total_tiles;
      }
      group_info.start_linear_idx += curr_total_tiles - group_info.total_tiles;

      // 找到第一个命中的 lane
      uint32_t thread_succeed = __ballot_sync(0xffffffff,
          linear_idx < group_info.start_linear_idx + group_info.total_tiles);
      if (thread_succeed) {
        int first = __ffs(thread_succeed) - 1;
        group_info.group_idx = __shfl_sync(0xffffffff, group_info.group_idx, first);
        group_info.start_linear_idx = __shfl_sync(0xffffffff, group_info.start_linear_idx, first);
        break;
      }
      group_info.start_linear_idx = __shfl_sync(0xffffffff,
          group_info.start_linear_idx + group_info.total_tiles, NumThreadsPerWarp - 1);
    }
  }

  if (group_info.group_idx >= total_problem_groups) return WorkTileInfo::invalid_work_tile();

  // 在当前 group 内做与基本调度器相同的 swizzle 映射
  uint64_t blk_per_grid_dim = divmod_cluster_shape_minor.divide(linear_idx - group_info.start_linear_idx);
  // ... swizzle ...

  // L_idx = group_idx（group 就是 batch 维）
  if (raster_order == RasterOrder::AlongN) return {minor_work_idx, major_work_idx, group_info.group_idx, valid_tile};
  else                                      return {major_work_idx, minor_work_idx, group_info.group_idx, valid_tile};
}
```

32 个 lane 各试一个 group，靠 __shfl_up_sync 做前缀和累出 group 边界，再用 __ballot_sync 投票选出第一个命中的 lane，广播它的结果。这样避免了逐 group 串行累加。

### 8.3 带 pipeline 的工作推进

```cpp
template <class TileSchedulerPipeline, class TileSchedulerPipelineState, typename CallbackBeforeCommit>
CUTLASS_DEVICE
auto advance_to_next_work(TileSchedulerPipeline& scheduler_pipeline,
    TileSchedulerPipelineState scheduler_pipe_producer_state, uint32_t advance_count = 1,
    CallbackBeforeCommit callback_before_commit = [](WorkTileInfo info) { return info; }) {
  current_work_linear_idx_ += total_grid_size_ * uint64_t(advance_count);
  auto work_tile = get_current_work_for_linear_idx(current_work_linear_idx_);
  auto work_tile_with_callback_info = work_tile;

  scheduler_pipeline.producer_acquire(scheduler_pipe_producer_state);
  if (work_tile_with_callback_info.is_valid()) {
    work_tile_with_callback_info = callback_before_commit(work_tile);
  }
  if (cute::elect_one_sync()) {
    reinterpret_cast<WorkTileWithCallbackInfo *>(response_ptr_)[scheduler_pipe_producer_state.index()]
        = work_tile_with_callback_info;
    cutlass::arch::fence_view_async_shared();
    scheduler_pipeline.producer_commit(scheduler_pipe_producer_state);
  }
  return cute::make_tuple(work_tile_with_callback_info, true);
}
```

它比基本调度器多了 pipeline 交互：producer_acquire 取槽位，把工作信息写进 response_ptr_，fence 保证 smem 写入可见，最后 producer_commit 通知 Consumer。

Consumer 端的 fetch_next_work 对称地读取：

```cpp
CUTLASS_DEVICE
auto fetch_next_work(WorkTileWithCallbackInfo work_tile_with_callback_info,
    TileSchedulerPipeline& scheduler_pipeline, TileSchedulerPipelineState scheduler_pipe_consumer_state) {
  if (continue_current_work(work_tile_with_callback_info)) {
    return cute::make_tuple(work_tile_with_callback_info, true);
  }
  scheduler_pipeline.consumer_wait(scheduler_pipe_consumer_state);           // 等 Producer 写入
  work_tile_with_callback_info = reinterpret_cast<WorkTileWithCallbackInfo *>(
      response_ptr_)[scheduler_pipe_consumer_state.index()];
  cutlass::arch::fence_view_async_shared();
  scheduler_pipeline.consumer_release(scheduler_pipe_consumer_state);        // 释放槽位
  return cute::make_tuple(work_tile_with_callback_info, true);
}
```

### 8.4 跨 group 的 tile 线性化

get_tiled_cta_shape_mnl 把所有 group 的 tile 拼成一个一维空间，CTA 通过线性索引在其中遍历、动态切换 group：

```cpp
template<class BlockShape, class ClusterShape>
static dim3 get_tiled_cta_shape_mnl(GroupProblemShape const& problem_shapes,
    KernelHardwareInfo hw_info, BlockShape cta_shape, ClusterShape cluster_shape) {
  int groups = problem_shapes.groups();
  uint32_t total_ctas = 0;
  if (!problem_shapes.is_host_problem_shape_available()) {
    total_ctas = hw_info.sm_count;
  } else {
    for (int group = 0; group < groups; group++) {
      auto ctas_along_m = cute::size(cute::ceil_div(cute::shape<0>(problem_shapes.get_host_problem_shape(group)), cute::shape<0>(cta_shape)));
      auto ctas_along_n = cute::size(cute::ceil_div(cute::shape<1>(problem_shapes.get_host_problem_shape(group)), cute::shape<1>(cta_shape)));
      auto problem_blocks_m = round_up(ctas_along_m, cute::get<0>(cluster_shape));
      auto problem_blocks_n = round_up(ctas_along_n, cute::get<1>(cluster_shape));
      total_ctas += problem_blocks_m * problem_blocks_n;
    }
  }
  return Params::get_tiled_cta_shape_mnl(to_gemm_coord(cluster_shape), total_ctas, 1);
}
```

## 9. 调度器与 Kernel 的交互

Host 端依次完成：CollectiveBuilder 选定 Kernel 与 Scheduler，Kernel 的 to_underlying_arguments 调 TileScheduler::to_underlying_arguments（内部调 Params::initialize；Stream-K 还会跑 stream_k_heuristic 定分解模式，Group 算出所有 group 的总 tile），get_grid_shape 算物理 grid，分配并按需清零 workspace，最后以 min(SM 数, tile 数) 为 grid 大小启动。

Device 端构造调度器时基于 blockIdx 算出初始线性索引（Group 额外初始化第一个 group），initial_work_tile_info 返回第一个 WorkTileInfo，然后进入循环：检查有效性，计算 blk_coord，按 get_work_k_tile_count/start 确定的 K 范围执行 MMA，Stream-K 再做 fixup，compute_epilogue 为真则做 epilogue，最后 fetch_next_work 取下一个工作。

以 Cooperative kernel 为例，主循环的骨架：

```cpp
auto scheduler = TileScheduler{params.scheduler};
auto work_tile_info = scheduler.initial_work_tile_info(ClusterShape{});
if (not work_tile_info.is_valid()) return;

do {
  auto problem_shape_MNKL = ...;              // Grouped GEMM 每 group 不同
  auto blk_coord = make_coord(m_coord, n_coord, _, l_coord);

  // Stream-K 的 K 范围可能不是全部 K
  auto work_k_tile_count = TileScheduler::get_work_k_tile_count(work_tile_info, problem_shape_MNKL, blk_shape);
  auto work_k_tile_start = TileScheduler::get_work_k_tile_start(work_tile_info);

  if (TileScheduler::valid_warpgroup_in_work_tile(work_tile_info)) {
    collective_mainloop.mma(mainloop_pipeline, ..., work_k_tile_count, ...);
    collective_mainloop.mma_tail(...);
    mainloop_pipe_consumer_state.advance(work_k_tile_count);
  }

  TileScheduler::fixup(params.scheduler, work_tile_info, accumulators,
                       NumMmaWarpGroups, consumer_warp_group_idx);

  if (TileScheduler::compute_epilogue(work_tile_info, params.scheduler)) {
    collective_epilogue.store(...);
  }

  auto [next_work_tile_info, increment_pipe] = scheduler.fetch_next_work(work_tile_info, ...);
  work_tile_info = next_work_tile_info;
} while (work_tile_info.is_valid());
```

三种调度器在 kernel 侧调用同一套接口，差别都封装在各自的静态方法与 fetch_next_work 里。

## 10. 三种调度器对比

| 特性 | Persistent (基本) | Stream-K | Group |
|------|-------------------|----------|-------|
| 适用场景 | 普通 GEMM | 需要负载均衡的 GEMM | Grouped/Ptr-Array GEMM |
| Pipeline | PipelineEmpty | PipelineEmpty | PipelineAsync<8> |
| SchedulerResponse | CLCResponse (空) | CLCResponse (空) | WorkTileInfo |
| Workspace | 无 | 需要归约 workspace | 无 |
| WorkTileInfo 字段 | M, N, L | M, N, K, L, k_tile_count, k_tile_remaining | M, N, L |
| K 维处理 | 完整 K | 部分 K（可跨 tile） | 完整 K |
| fixup() | 空操作 | 跨 CTA 归约 | 空操作 |
| compute_epilogue() | 总是 true | 仅最终 split | 总是 true |
| continue_current_work() | false | 可跨 tile | false |
| valid_warpgroup_in_work_tile() | true | 排除归约单元 | true |
| get_work_k_tile_count() | 完整 K | k_tile_count | 完整 K |
| get_work_k_tile_start() | 0 | K_idx | 0 |
| advance_to_next_work() | 直接推进 | 直接推进 | 通过 pipeline |
| fetch_next_work() | 直接获取 | 检查 continue | 从 smem 读取 |
| 分解模式 | Data-Parallel | Data-Parallel / Split-K / Stream-K | Data-Parallel |
| Group 支持 | 不支持 | 不支持 | 支持（warp 协作搜索） |
| Swizzle | 支持 | 支持 | 支持（per-group） |

选择调度器的决策流程：需要 Grouped/Ptr-Array GEMM 时用 Group 调度器；否则需要 Stream-K 负载均衡时用 Stream-K 调度器；都没有则用默认的基本调度器。用户还可以通过 Arguments 指定 splits 或 decomposition_mode 影响 Stream-K 的分解决策。

```text
select_decomposition_mode():
  用户指定 splits > 1？ → 是 → SplitK
  └── 否 → sk_tiles = 0？ → 是 → DataParallel
          └── 否 → sk_units % sk_tiles == 0 且 sk_tiles < sk_units？ → 是 → SplitK
                  └── 否 → StreamK
```

## 结语

三种调度器覆盖了不同的 GEMM 场景。PersistentTileSchedulerSm90 是基本持久化调度器，用 swizzle 优化 L2 局部性，适用于大多数普通 GEMM，每个 CTA 通过线性索引加 swizzle 直接映射到 tile 坐标。PersistentTileSchedulerSm90StreamK 通过把 wave quantization 尾部的 tile 切开分给所有 SM 实现负载均衡，支持 Data-Parallel、Split-K 与 Stream-K 三种分解模式并由启发式自动选择，还引入了 grouping、big unit、min_iters 调整等细节，需要 workspace 存部分累加器与同步屏障。PersistentTileSchedulerSm90Group 支持每个 group 不同的问题形状，用 8 级异步 pipeline 在 Scheduler Warp 与 Consumer Warp 之间传递工作信息，并通过 warp 协作搜索快速定位跨 group 的线性索引。

理解这三种调度器，是掌握 CUTLASS SM90 GEMM kernel 调度机制的关键。每个调度器都在基本持久化调度之上叠加了针对特定场景的优化，共同构成一个完整的调度体系。
