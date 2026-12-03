---
title: Cutlass 学习笔记（十二）SM90 GEMM Array TMA WarpSpecialized Cooperative
date: 2025-09-07 12:00:00
tags: [CUTLASS, GEMM]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 sm90_gemm_array_tma_warpspecialized_cooperative.hpp，讲解 256 线程双 Consumer 协作 WGMMA、Ptr-Array/Grouped GEMM 的跨 group 调度，以及 TensorMap 运行时更新，重点对比它与 Array Pingpong 的差异。
published: true
render:
  math: mathjax
---

这个 [kernel](https://github.com/NVIDIA/cutlass/blob/v4.5.0/include/cutlass/gemm/kernel/sm90_gemm_array_tma_warpspecialized_cooperative.hpp) 把 Cooperative 与 Array 两个优化维度叠加在一起：让 256 线程的两个 Consumer warp group 协作处理同一个 tile，并用运行时更新的 TMA 描述符支持每个 batch/group 各自的数据指针（Grouped 还支持逐 group 不同的形状和步幅）。

它和同目录的 Array Pingpong 是姊妹实现，两者共享 Ptr-Array/Grouped 寻址、TensorMap 运行时更新、8 级 Scheduler Pipeline 和 GroupScheduler 这几套机制，只有 Consumer 侧的组织方式不同。所以本文不重复那些共用内容，聚焦 Cooperative 相对 Pingpong 的差异：TiledMma 从 128 线程扩到 256 线程、两个 Consumer 从交替不同 tile 改成协作同一 tile、去掉 MathWarpGroupOrderBarrier、pipeline 按 1 倍推进、去掉 skip-a-tile、store_tail 挪到循环外。共用的机制只做简短复述并指回 Array Pingpong 那篇的对应章节。

## 1. 背景知识

### 1.1 两个优化维度的组合

这个 kernel 是两个独立优化维度的交叉：

| | 普通 GEMM（固定 M,N,K,L） | Ptr-Array/Grouped（每 batch/group 不同） |
|---|---|---|
| Pingpong（128 线程交替） | sm90_gemm_tma_warpspecialized_pingpong | sm90_gemm_array_tma_warpspecialized_pingpong |
| Cooperative（256 线程协作） | sm90_gemm_tma_warpspecialized_cooperative | sm90_gemm_array_tma_warpspecialized_cooperative（本算子） |

Cooperative 用两个 Consumer warp group（256 线程）协作处理同一个 tile，适合大 tile 高吞吐 WGMMA；Array 用运行时更新的 TMA 描述符支持 Ptr-Array 和 Grouped GEMM。二者的寻址与调度细节，Ptr-Array 只换指针、Grouped 连形状和步幅一起换、TensorMap 的四步更新循环、GroupScheduler 的跨 group 摊平和前缀和跳跃，都与 Array Pingpong 完全一致，本文从 Array Pingpong 篇 1.1 到 1.3 直接沿用，不再展开。

### 1.2 使用场景

这个组合面向 MoE（Mixture of Experts）一类场景：需要一次处理多个大小不同的 GEMM（每个 expert 的矩阵大小不同），对应 Ptr-Array/Grouped；每个 expert 的矩阵又可能很大，需要用大 tile、高吞吐 MMA，对应 256 线程 Cooperative。

需要说明一点，Cooperative 基类 kernel 支持 StreamK 负载均衡，但这个 Array 变体把可选的 TileScheduler 限制成 void 或 GroupScheduler，两者都不做 K 维切分，所以本 kernel 不做跨 CTA 的负载均衡。代码里出现的 fixup、compute_epilogue、valid_warpgroup_in_work_tile 调用在这两种调度器下都编译成空操作，只是和非 Array 版本共用同一套模板。

### 1.3 Cooperative 与 Pingpong 的核心区别

先给出结论，后面各章都是围绕这张表展开。

| 特性 | Pingpong | Cooperative |
|------|----------|-------------|
| Consumer 协作方式 | 交替处理不同 tile | 协作处理同一 tile |
| 每 tile MMA 线程数 | 128（1 个 WG） | 256（2 个 WG） |
| MMA/Epi 关系 | 重叠（交替） | 串行（同一 tile 内） |
| MathWarpGroupOrderBarrier | 有 <2,2> | 无 |
| Pipeline advance 倍数 | ×NumMmaWarpGroups (×2) | ×1 |
| TiledMma 线程数 | 128 | 256 |
| Tile M 维要求 | 无特殊要求 | ≥ 128 |
| Consumer1 特殊初始化 | 有（跳过前一个 tile） | 无 |
| do_store_tail 位置 | 循环内 | 循环外 |

### 1.4 前置知识

文章假设读者已了解：

- Cooperative 算子本身的双 Consumer 协作机制（sm90_gemm_tma_warpspecialized_cooperative_analysis.md）
- Array Pingpong 的 Ptr-Array/Grouped 寻址与 TensorMap 运行时更新（sm90_gemm_array_tma_warpspecialized_pingpong_analysis.md）
- TMA、WGMMA、Cluster、PipelineTmaAsync、PipelineState 等基础概念

---

## 2. 算子整体架构概览

### 2.1 类层次关系

```
GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, TileScheduler>
│
├── ProblemShape:
│   └── ArrayProblemShape<Shape<M,N,K,L>> 或 GroupProblemShape<Shape<M,N,K>>
│
├── CollectiveMainloop:
│   └── CollectiveMma<MainloopSm90ArrayTmaGmmaWarpSpecialized<...>, ...>
│   └── 支持 TensorMap 运行时更新
│   └── TiledMma = 256 线程
│
├── CollectiveEpilogue:
│   └── CollectiveEpilogue<Sm90PtrArrayTmaWarpSpecialized<...>, ...>
│   └── 支持 TensorMap 运行时更新（per-consumer）
│   └── NumEpilogueWarpGroups = 2
│
└── TileScheduler:
    └── GroupScheduler（Grouped GEMM 专用）或 void（Ptr-Array）
    └── SchedulerPipelineStageCount = 8
    └── 仅这两种调度器，都无 StreamK（fixup 等接口为空操作）
```

与 Array Pingpong 的类结构相同，差别只在 CollectiveMainloop 的 TiledMma 是 256 线程、CollectiveEpilogue 的 NumEpilogueWarpGroups 是 2。

### 2.2 线程模型（384 线程）

CTA 仍是 384 线程，和 Array Pingpong 一样分成三个 warp group。Warp Group 0（thread 0-127）是 Producer，四个 warp 分别负责 Mainloop 加载、MainloopAux 辅助加载、Epilogue 加载 C、Scheduler 驱动。Warp Group 1（thread 128-255）是 Consumer0，Warp Group 2（thread 256-383）是 Consumer1。

真正的区别在 Consumer 的角色。Array Pingpong 里两个 Consumer 各自是一个 128 线程的 TiledMma，交替处理不同的 tile。这里两个 Consumer 的 256 个线程合成一个 256 线程的 TiledMma，协作处理同一个 tile：Consumer0 贡献 mma_thread_idx 0-127，Consumer1 贡献 128-255，两者一起发 WGMMA、一起做 Epilogue Store。所以 Producer 端的组织、Warp 3 作为专职 Scheduler 的设计都与 Array Pingpong 相同，只有 Consumer 端从「交替」变成「协作」。

### 2.3 与 Array Pingpong 的完整差异

| 特性 | Array Pingpong | Array Cooperative |
|------|----------------|-------------------|
| TiledMma 线程数 | 128 | 256 |
| Consumer 工作方式 | 交替不同 tile | 协作同一 tile |
| MathWarpGroupOrderBarrier | 有 <2,2> | 无 |
| Pipeline 推进 | ×2 | ×1 |
| Skip-a-tile 逻辑 | 有 | 无 |
| mma_thread_idx | 0-127 | 0-255 |
| mainloop num_consumers | 128 | 256 |
| epi_load consumer_arv_count | 128 | 256 |
| Consumer1 特殊初始化 | 有 | 无 |
| do_store_tail 位置 | 循环内 | 循环外 |
| Tile M 要求 | 无特别 | ≥ 128 |
| NumEpilogueWarpGroups | 1 | 2 |

其余（ProblemShape、GEMM 模式、TMA 描述符运行时更新、GDC 关闭、TMA 预取关闭、Scheduler stages = 8、per-consumer Store TensorMap、ProducerWarpRole、batch 切换处理）两者完全相同。

---

## 3. 算子的使用方式

使用方式和 Array Pingpong 几乎一模一样，只换调度策略名，并注意 Cooperative 对 tile 的要求。Ptr-Array 和 Grouped 的完整示例见 Array Pingpong 篇 3.1、3.2，这里只列关键差异。

```cpp
// 调度策略从 Pingpong 换成 Cooperative
using MainloopScheduleType = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative;
using EpilogueScheduleType = cutlass::epilogue::PtrArrayTmaWarpSpecialized;

// Cooperative 要求 Tile M >= 128，通常用更大的 tile 喂饱 256 线程 WGMMA
using TileShape    = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<64>>;
using ClusterShape = cute::Shape<cute::Int<1>,  cute::Int<1>,  cute::Int<1>>;

using ProblemShape = cutlass::gemm::ArrayProblemShape<Shape<int,int,int,int>>;  // 或 GroupProblemShape
```

其余几步（定义数据类型、构建 CollectiveMainloop/Epilogue、组装 GemmUniversal、构造 Arguments）与 Array Pingpong 相同。Grouped 模式下 mode 用 kGrouped、TileScheduler 用 GroupScheduler、ProblemShape 用 GroupProblemShape，同样与 Array Pingpong 一致。

---

## 4. Kernel 层的类型与配置

这一章的多数类型定义与 Array Pingpong 逐字相同，下面只讲差异点。共用部分（SchedulerResponse 获取器、IsGroupedGemmKernel 判定、can_implement 的模式互斥、to_underlying_arguments 的三个 workspace、get_grid_shape 的 Grouped/Ptr-Array 分流）见 Array Pingpong 篇 4.3 到 4.10。

### 4.1 include 与模板定义

include 与 Array Pingpong 相同，多出的 group_array_problem_shape.hpp、sm90_tile_scheduler_group.hpp、grid_dependency_control.h 作用一致。模板用 SFINAE 匹配 KernelPtrArrayTmaWarpSpecializedCooperative，与 Pingpong 版的 KernelPtrArrayTmaWarpSpecializedPingpong 只是标签不同，选哪个 kernel 取决于 CollectiveMainloop 的 DispatchPolicy::Schedule 类型。

### 4.2 线程数与寄存器

```cpp
  static constexpr uint32_t NumMmaThreads = size(TiledMma{});           // 256
  static constexpr uint32_t NumMmaWarpGroups = NumMmaThreads / NumThreadsPerWarpGroup;  // 2
  static constexpr uint32_t MaxThreadsPerBlock = NumMmaThreads + (NumLoadWarpGroups * NumThreadsPerWarpGroup);
  // = 256 + 128 = 384
```

关键区别在 NumMmaThreads = 256。Array Pingpong 的 NumMmaThreads 是 128（一个 Consumer 一个 TiledMma），两个 Consumer 各自独立；这里 256 个 MMA 线程由两个 warp group 共同组成，协作执行 WGMMA。总线程数 384 两者一样，只是 128 与 256 的分配不同。

寄存器需求的计算公式相同，除以 NumMmaThreads = 256；Array Pingpong 除以 NumMmaWarpGroups × NumThreadsPerWarpGroup 也是 256，结果一致。寄存器重分配沿用 40/232：Producer 释放到 40，Consumer 拿到 232。

### 4.3 架构约束

```cpp
    static_assert(size(TiledMma{}) == 256, "Cooperative kernel must have TiledMMA operating using 256 threads.");
    static_assert(size<0>(TileShape{}) >= 128,
        "Cooperative kernel requires Tile Size to be greater than or equal to 128 along the M-dimension.");
    static_assert(NumMmaWarpGroups == 2, "Cooperative kernels currently only support NumMmaWarpGroups == 2");
    static_assert(NumMmaWarpGroups == CollectiveEpilogue::NumEpilogueWarpGroups, ...);
```

这是 Cooperative 相对 Array Pingpong 多出的约束（Pingpong 断言的是 size(TiledMma{}) == 128）。四条约束环环相扣：TiledMma 必须是 256 线程；因为 256 线程的 WGMMA 要求 M 方向至少 128，所以 TileShape 的 M 必须 ≥ 128；Consumer 必须恰好 2 个 warp group；Epilogue 的 warp group 数必须与 MMA 的匹配（NumEpilogueWarpGroups = 2）。

### 4.4 共享内存

SharedStorage 与 Array Pingpong 基本一致，唯一的差异是没有 MathWarpGroupOrderBarrierStorage。Array Pingpong 的 PipelineStorage 里有 math_wg_order 一项，用于 MathWarpGroupOrderBarrier<2,2>，Cooperative 的两个 Consumer 协作同一 tile、不存在交替轮次，所以这块 barrier 整个去掉。TensorMapStorage、scheduler_response[8]、TileSchedulerPipelineStorage、LoadWarpOrderBarrier 都保留，含义与 Array Pingpong 相同。

### 4.5 其余配置

LoadWarpOrderBarrier 是 OrderedSequenceBarrier<1,2>，Mainloop Warp 是 group 0、Epilogue Warp 是 group 1，与 Array Pingpong 相同，也与普通 Cooperative 相同。Arguments/Params 结构、to_underlying_arguments 的三个 workspace 划分、can_implement 的 kArray/kGrouped 互斥、get_grid_shape、get_block_shape（返回 384），都与 Array Pingpong 相同，不再重复。

---

## 5. Producer 端

Producer 端的运行逻辑与 Array Pingpong 逐段相同：Scheduler Warp 循环 advance_to_next_work 预算跨 group 工作，Mainloop Warp 做 tensormaps_init → perform_update → cp_fence_release 并在每次 batch 切换时更新 A/B 描述符，Epilogue Warp 更新 C 描述符并等待 LoadWarpOrderBarrier，这些机制见 Array Pingpong 篇第 5 章。这里只讲一处因协作而改变的推进倍数。

### 5.1 Mainloop Warp 的 pipeline 推进

Mainloop Warp 每次 load 后推进 mainloop pipeline，Array Pingpong 因为两个 Consumer 交替吃相邻 tile，要用 `advance(work_k_tile_count * NumMmaWarpGroups)` 一次跨过对方的 tile；Cooperative 两个 Consumer 消费同一个 pipeline stage，所以这里只推进 1 倍：

```cpp
          mainloop_pipe_producer_state.advance(work_k_tile_count);
```

这一处推进倍数（以及 Consumer 侧对应的推进）是 Cooperative 在 Producer 端唯一的实质差异，其余 TensorMap 更新流程、batch 切换检测、load_order_barrier 的 arrive 时机都与 Array Pingpong 完全相同。

### 5.2 其余 Producer warp

MainloopAux Warp（Warp 1）的辅助加载、Epilogue Warp（Warp 2）的 C 描述符更新和 load_order_barrier.wait、Scheduler Warp（Warp 3）的跨 group 循环，都与 Array Pingpong 一一对应。TensorMap 的 init/update/fence 四步在这些 warp 里的调用方式、每个 SM 的 A/B 副本、每次 batch 切换时 tensors_perform_update 空操作、tensormaps_replace_global_address 换基址，全部沿用 Array Pingpong 篇 5.10 到 5.12。

---

## 6. Consumer 端

Consumer 端是 Cooperative 与 Array Pingpong 差异最集中的地方：没有 Consumer1 特殊初始化、没有 MathWarpGroupOrderBarrier、pipeline 按 1 倍推进、没有 skip-a-tile、store_tail 挪到循环外。这一章逐条展开。

### 6.1 Consumer 初始化

```cpp
    else if (warp_group_role == WarpGroupRole::Consumer0 || warp_group_role == WarpGroupRole::Consumer1) {
      cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();

      int consumer_warp_group_idx = warp_group_role == WarpGroupRole::Consumer0 ? 0 : 1;
      int32_t const sm_idx = blockIdx.x + (blockIdx.y * gridDim.x);
      int32_t const sm_count = params.hw_info.sm_count;
      bool do_store_tail = false;

      auto epi_store_tensormap = get<0>(collective_epilogue.store_init(
        params.epilogue, shared_storage.tensormaps.epilogue, sm_count, sm_idx, consumer_warp_group_idx));
```

两个 Consumer 执行同一段初始化、地位对称，这和 Array Pingpong 明显不同。Array Pingpong 的 Consumer0 直接进主循环，Consumer1 则先做一段特殊初始化（跳过 Consumer0 的 tile、把 pipeline state 推进到对方 tile 末尾）。Cooperative 两个 Consumer 处理同一个 tile，不需要谁跳过谁，所以没有那段特殊初始化，两个 Consumer 拿到的 work_tile_info 始终是同一份。

consumer_warp_group_idx（0 或 1）仍是关键变量，用来选各自那份 per-consumer Store TensorMap。Cooperative 协作同一 tile，但 Epilogue Store 时每个 Consumer 负责输出 tile 的不同部分（按 mma_thread_idx 在 256 线程 TiledMma 里的位置划分），batch 切换时各更新各的 D 描述符，所以依然需要 per-consumer 副本，原因见 Array Pingpong 篇 7.4，只是这里 NumEpilogueWarpGroups 变成 2。初始化的 tensormaps_perform_update + cp_fence_release 由 warp 0 执行，与 Array Pingpong 相同。

### 6.2 Consumer 主循环与协作 MMA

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

        auto accumulators = partition_fragment_C(tiled_mma, take<0,2>(blk_shape));   // 256 线程
```

每个 tile 开始时算坐标、取 K tile 数、分配累加器。注意 tiled_mma 是 256 线程的，partition_fragment_C 把整个 tile 的累加器分给 256 个线程，每个线程只持有自己那一份。这一点和 Array Pingpong 的 128 线程分配不同：同一个 tile 的累加器被摊到两倍的线程上。

### 6.3 无 MathWarpGroupOrderBarrier 的 MMA

```cpp
        if (TileScheduler::valid_warpgroup_in_work_tile(work_tile_info)) {
          collective_mainloop.mma(
            mainloop_pipeline, mainloop_pipe_consumer_state, accumulators,
            work_k_tile_count, mma_thread_idx, shared_storage.tensors.mainloop, params.mainloop);
          collective_mainloop.mma_tail(
            mainloop_pipeline, mainloop_pipe_consumer_state, work_k_tile_count);
          mainloop_pipe_consumer_state.advance(work_k_tile_count);
        }
```

这里和 Array Pingpong 的关键差别有三点。Array Pingpong 在 MMA 前要 `math_wg_order_barrier.wait()` 等交替轮次、MMA 后要 `arrive()` 通知另一个 Consumer，Cooperative 把这两个动作整个去掉，因为两个 Consumer 一起算同一个 tile，没有轮次需要串行化。mma_thread_idx 是 0-255（Pingpong 是 0-127），两个 Consumer 的 256 个线程协作发 WGMMA。advance 只推进 1×work_k_tile_count，Pingpong 要乘 NumMmaWarpGroups。

valid_warpgroup_in_work_tile 恒返回 true，两种调度器都不做 K 维切分，两个 Consumer 始终一起参与当前 tile，保留这个判断只是为了和非 Array 版本共用模板。

### 6.4 跨 split 归约接口 fixup

```cpp
        TileScheduler::fixup(
          params.scheduler, work_tile_info, accumulators, NumMmaWarpGroups, consumer_warp_group_idx);
```

fixup 是调度器提供的跨 split 累加器归约接口，给 StreamK 用。这个 Array 变体的两种调度器都把它实现成空操作，因为每个工作单元就是一个完整输出 tile，没有需要跨 CTA 合并的部分和；保留这次调用是为和非 Array Cooperative 共用模板。它在 valid_warpgroup_in_work_tile 的 if 之外调用，与 Array Pingpong 相同。

### 6.5 Epilogue Store

```cpp
        if (did_batch_change) {
          collective_epilogue.template tensormaps_fence_acquire<IsEpiLoad>(epi_store_tensormap);
        }
        if (TileScheduler::compute_epilogue(work_tile_info, params.scheduler)) {
          auto [epi_load_pipe_consumer_state_next, epi_store_pipe_producer_state_next] =
          collective_epilogue.store(
            epi_load_pipeline, epi_load_pipe_consumer_state,
            epi_store_pipeline, epi_store_pipe_producer_state,
            problem_shape_MNKL, blk_shape, blk_coord, accumulators, tiled_mma,
            mma_thread_idx, shared_storage.tensors.epilogue,
            epi_store_tensormap, work_tile_info.reduction_subtile_idx());
          epi_load_pipe_consumer_state = epi_load_pipe_consumer_state_next;
          epi_store_pipe_producer_state = epi_store_pipe_producer_state_next;
          do_store_tail = true;
        }
```

store() 用 per-consumer 的 epi_store_tensormap、以 mma_thread_idx 0-255 协作完成 Epilogue Store。compute_epilogue 恒返回 true。这里只把 do_store_tail 标记成 true，并不在循环里调 store_tail，和 Array Pingpong「每次迭代都 store_tail」不同，原因见 6.7。

### 6.6 无 skip-a-tile 地获取下一个工作

```cpp
        auto [next_work_tile_info, increment_pipe] = scheduler.fetch_next_work(
          work_tile_info, tile_scheduler_pipeline, tile_scheduler_pipe_consumer_state);
        if (!next_work_tile_info.is_valid()) {
          cutlass::arch::launch_dependent_grids();
        }
        work_tile_info = next_work_tile_info;
        if (increment_pipe) {
          ++tile_scheduler_pipe_consumer_state;
        }
```

Array Pingpong 拿到下一个工作后还要再跳过一个 tile（因为两个 Consumer 交替吃相邻 tile），Cooperative 两个 Consumer 协作同一份工作，直接取下一个即可，没有 skip-a-tile。launch_dependent_grids 与 GDC 相关，IsGdcEnabled 为 false 时是空操作。

### 6.7 循环外的 store_tail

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
      } while (work_tile_info.is_valid());

      // Cooperative only needs TMA to complete at the very end of the kernel
      if (do_store_tail) {
        collective_epilogue.store_tail(
          epi_load_pipeline, epi_load_pipe_consumer_state,
          epi_store_pipeline, epi_store_pipe_producer_state);
      }
```

batch 切换时的 D 描述符更新与 Array Pingpong 相同，只有 warp 0 执行。store_tail 挪到循环外，只在 kernel 最后等一次 TMA store 完成。原因是 Cooperative 的两个 Consumer 在同一个 tile 内串行执行 MMA → Epilogue → 下一个 tile 的 MMA，没有交替重叠，不需要每次 Epilogue 后马上等 TMA 完成再切下一个 tile；Array Pingpong 交替执行，每次 Epilogue 后都要 store_tail 等 TMA 才能让另一个 Consumer 接着算，所以放在循环内。这一处是两者的结构性差异之一。

---

## 7. TensorMap 运行时更新

### 7.1 与 Array Pingpong 的关系

TensorMap 的更新机制与 Array Pingpong 完全一致，包括四步循环（tensormaps_init → tensormaps_perform_update → tensormaps_cp_fence_release → tensormaps_fence_acquire）、Ptr-Array 只换基址而 Grouped 还换形状步幅、tensors_perform_update 在 Ptr-Array 下是空操作、fence 的 acquire/release 配对、每个 SM 一份 A/B 副本、每个 Consumer 一份 D 副本。完整的逐函数讲解和源码见 Array Pingpong 篇第 7 章（7.1 到 7.5）。这里只补 Cooperative 特有的两点。

### 7.2 为什么协作同一 tile 仍需 per-consumer Store TensorMap

这是读者容易疑惑的地方：两个 Consumer 明明在算同一个 tile，为什么 D 的描述符还要各一份。原因在 Epilogue Store 的分工。协作 MMA 时 256 个线程分摊同一个 tile 的累加器，写回时也是两个 Consumer 各自把负责的那部分结果通过 TMA store 写出去，各自针对不同的输出区域发 store 指令。batch 切换时两块区域可能落在不同的描述符上，所以每个 Consumer 需要自己那份 D 副本，互不干扰。NumEpilogueWarpGroups = 2 正对应这一点（Array Pingpong 是 1，因为它每个时刻只有一个 Consumer 在写）。

### 7.3 GroupScheduler 跨 group 分发

GroupScheduler（PersistentTileSchedulerSm90Group）的实现 Array Cooperative 与 Array Pingpong 共用同一份，把 group 摊平成线性任务流、GroupInfo 缓存、warp 前缀和跳跃、8 级 Scheduler Pipeline、advance_to_next_work / fetch_next_work 的分工，全部与 Array Pingpong 篇 7.6 相同。唯一差别在 advance_count：Pingpong 的两个 Consumer 交替吃相邻 tile、另一个 Consumer 一次推进两格，Cooperative 两个 Consumer 协作同一 tile，advance_count 恒为 1，两个 Consumer 各自 fetch_next_work 后读到的 WorkTileInfo 相同，也就是同一份工作同时交给两个 Consumer 合力处理。

---

## 8. 端到端执行流程与对比

### 8.1 主机端流程

与 Array Pingpong 相同，只把调度策略换成 KernelPtrArrayTmaWarpSpecializedCooperative，CollectiveMainloop 生成 256 线程的 TiledMma。其余步骤（构建模板 TMA 描述符、分配三块 workspace、计算 grid 并启动 384 线程的 CTA）一致。

### 8.2 设备端流程

在 Array Pingpong 的流程骨架上，标出 Cooperative 的差异点：

```
1. 线程索引
   mma_thread_idx = thread_idx % 256        ← Pingpong 是 % 128
2. 架构检查
   TiledMma == 256 / Tile M >= 128 / NumMmaWarpGroups == 2 / NumEpilogueWarpGroups == 2
3. Pipeline 初始化
   MainloopPipeline num_consumers = 256      ← Pingpong 是 128
   EpiLoadPipeline consumer_arv_count = 256  ← Pingpong 是 128
   （无 MathWarpGroupOrderBarrier）
4. Producer 各 warp：与 Array Pingpong 相同，仅 advance ×1（不乘 NumMmaWarpGroups）
5. Consumer0 与 Consumer1 对称初始化，无 Consumer1 特殊初始化
   do {
     - 算坐标、work_k_tile_count
     - 分配累加器（256 线程）
     - mma()（mma_thread_idx 0-255，无 math_wg_order_barrier）
     - mma_tail() + advance(work_k_tile_count)   ← ×1
     - fixup()（空操作）
     - tensormaps_fence_acquire（如 batch 变了）
     - store()（per-consumer Store TensorMap）
     - fetch_next_work（无 skip-a-tile）
     - batch 切换：perform_update + cp_fence_release（warp 0）
   } while valid
6. store_tail()  ← 循环外，仅一次
```

### 8.3 与 Array Pingpong 的执行模式对比

```
Array Pingpong（交替）:
  C0: [MMA0] [Epi0] [MMA2] [Epi2] ...
  C1:        [MMA1] [Epi1] [MMA3] ...
  ↑ 两个 Consumer 处理不同 tile，MMA 与 Epilogue 交替重叠

Array Cooperative（协作）:
  C0+C1: [MMA0 (256线程)] → [Epi0] → [MMA1 (256线程)] → [Epi1] → ...
  ↑ 两个 Consumer 协作同一 tile，MMA 与 Epilogue 串行
```

Array Pingpong 让两个 Consumer 交替处理不同 tile，一个跑 MMA 时另一个可以做 Epilogue，计算与写回互相重叠；Array Cooperative 把两个 Consumer 合成 256 线程一起算同一个 tile，MMA 之后接着做 Epilogue，同一 tile 内串行，但单个 tile 的 MMA 摊到两倍线程上。前者靠重叠吞吐，后者靠加宽单 tile 的并行度。

---

## 结语

这个 kernel 在不改动 Ptr-Array/Grouped 寻址、TensorMap 运行时更新、GroupScheduler 这套共用机制的前提下，把 Consumer 端从 Pingpong 的交替模式换成了 Cooperative 的协作模式。相对 Array Pingpong 的差异集中在六处：TiledMma 从 128 线程扩到 256 线程；两个 Consumer 协作同一 tile；去掉 MathWarpGroupOrderBarrier；pipeline 按 1 倍推进；去掉 skip-a-tile 和 Consumer1 特殊初始化；store_tail 挪到循环外。其余全部沿用，读的时候可以对照 Array Pingpong 篇逐段映射。

它适合每个 group 矩阵较大、需要大 tile 高吞吐 MMA 的分组 GEMM，例如 MoE 中大型专家矩阵的批量计算。
