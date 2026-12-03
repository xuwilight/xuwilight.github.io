---
title: Cutlass 学习笔记（十六）SM90 Pipeline
date: 2025-10-10 12:00:00
tags: [CUTLASS, Pipeline, mbarrier, SM90]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 CUTLASS 4.5.0 中 SM90 流水线的实现，覆盖 mbarrier 屏障原语、PipelineState 状态机、token 两级等待，以及 PipelineTmaAsync、PipelineTmaStore、PipelineTransactionAsync、PipelineAsync、OrderedSequenceBarrier 等类的源码与协作方式。
published: true
render:
  math: mathjax
---

SM90 流水线体系建立在 mbarrier 异步屏障之上，用 PipelineState 状态机记录环形缓冲区的 index、phase 与 count，配合 ProducerToken/ConsumerToken 实现两级等待，并针对 TMA 加载、TMA 存储、cp.async 等不同的生产者-消费者组合提供多个 pipeline 类。各 pipeline 共享同一套 Full/Empty 双屏障模型与底层硬件原语，差别集中在屏障类型、commit 方式与集群信号分配上。

PipelineTmaAsync 服务于 mainloop 的 GMEM→SMEM 加载，PipelineTmaStore 与 PipelineTransactionAsync 分别承担 epilogue 的 SMEM→GMEM 存储和 GMEM→SMEM 加载，PipelineAsync 用于轻量的线程间同步，OrderedSequenceBarrier 负责 warp group 之间的有序执行。下文从硬件屏障原语开始逐层展开。

## 1. 需要流水线的原因

GEMM 的核心计算是 C = A × B，A 的维度是 M×K，B 是 K×N。分块策略下整个计算被分解为对多个 K-tile 的循环：先把 A、B 的 K-tile 从全局内存 GMEM 加载到共享内存 SMEM，再从 SMEM 读数据执行 MMA 并累加到寄存器。如果完全串行，SM 大部分时间都在等 GMEM 加载，MMA 计算单元空闲。

如果完全串行执行，每一步都要等前一步完成，加载和计算在时间轴上交替串成一条线：

```text
串行：  [Load K0] [MMA K0] [Load K1] [MMA K1] [Load K2] [MMA K2] ...
         ──►     时间
```

流水线的核心思想是让加载和计算重叠。在 SMEM 中维护多个缓冲区（Stages），当一个 stage 的数据在被 MMA 消费时，下一个 stage 的数据同时被 TMA 加载。要实现这种重叠，需要解决两个问题：生产者 TMA 不能覆盖 SMEM 中还没被消费的数据，这需要满屏障 Full Barrier；消费者 MMA 不能读取 SMEM 中还没加载完的数据，这需要空屏障 Empty Barrier。

```text
流水线 (Stages=3)：
  时间 ──►
  TMA:  [Load K0] [Load K1] [Load K2] [Load K3] ...
  MMA:            [MMA K0]  [MMA K1]  [MMA K2]  ...
```

Hopper 提供了三项关键硬件支持。TMA（Tensor Memory Accelerator）是独立硬件单元，不占用线程即可异步搬运多维张量；mbarrier 是 SMEM 中的 64 位屏障对象，支持基于到达计数和事务字节计数的异步等待；Cluster 让多个 CTA 组成集群，共享 SMEM 并通过 mbarrier 跨 CTA 同步。sm90_pipeline.hpp 就是在这些原语上构建的软件流水线框架。

## 2. SM90 流水线家族总览

流水线实现集中在 include/cutlass/pipeline/sm90_pipeline.hpp（1388 行），pipeline.hpp 只是总入口。文件里定义了 5 种流水线类，各用于不同的生产者-消费者模式。

| 类名 | 生产者 | 消费者 | 屏障类型 | 典型用途 |
|------|--------|--------|----------|----------|
| PipelineTmaAsync | TMA（1 个 leader 线程） | Warp Group | Full=TransactionBarrier, Empty=Barrier | Mainloop 的 GMEM→SMEM 加载 |
| PipelineTmaStore | TMA Store（线程发出） | TMA 硬件单元 | 无屏障，用 tma_store_wait | Epilogue 的 SMEM→GMEM 存储 |
| PipelineTransactionAsync | 线程（cp.async 等） | 线程 | Full=TransactionBarrier, Empty=Barrier | Epilogue 的 GMEM→SMEM 加载 |
| PipelineAsync | 线程 | 线程 | Full=Barrier, Empty=Barrier | 简单的线程间同步 |
| OrderedSequenceBarrier | 非 pipeline | 非 pipeline | Barrier 数组 | Warp Group 间的有序执行 |

这些类之间没有继承关系，各自独立。它们共享一套基础设施：PipelineState 状态机、ProducerToken/ConsumerToken 令牌、BarrierStatus 枚举（WaitAgain/WaitDone），以及底层封装 arch::ClusterBarrier 与 arch::ClusterTransactionBarrier。

所有 pipeline 类遵循统一的方法命名。生产者侧有 producer_try_acquire、producer_acquire、producer_commit、producer_tail、producer_get_barrier；消费者侧有 consumer_try_wait、consumer_test_wait、consumer_wait、consumer_release。try 系列返回 token、非阻塞，不带 try 的 acquire/wait 是阻塞等待。

## 3. 硬件基石 Hopper 异步屏障 mbarrier

所有流水线类都构建在 cutlass::arch::ClusterBarrier 和 cutlass::arch::ClusterTransactionBarrier 之上，定义在 include/cutlass/arch/barrier.h。

### 3.1 ClusterBarrier 到达计数屏障

```cpp
struct ClusterBarrier {
  using ValueType = uint64_t;
protected:
  ValueType barrier_;  // 64 位屏障值，别名到 SMEM
public:
  void init(uint32_t arrive_count) const;      // 设置需要多少次 arrive 才翻转
  void wait(uint32_t phase) const;             // 阻塞等待屏障翻转
  bool try_wait(uint32_t phase) const;         // 非阻塞，返回是否已翻转
  bool test_wait(uint32_t phase, uint32_t pred = 1) const;
  void arrive() const;                         // 本地 arrive（计数 -1）
  void arrive(uint32_t cta_id, uint32_t pred = 1) const;  // 远程 CTA arrive
};
```

每个 mbarrier 有一个相位位 phase，在 0 和 1 之间交替。初始 arrive_count 为 N、phase 为 0，累积 N 次 arrive 后计数归零、phase 翻到 1，此时调用 wait(phase=0) 的线程被唤醒；随后计数重置回 N，再累积 N 次 arrive，phase 翻回 0。

```text
初始状态：arrive_count = N, phase = 0
  ↓ N 次 arrive()
第一次翻转：arrive_count 归零，phase = 1
  ↓ 调用 wait(phase=0) 的线程被唤醒
  ↓ 重新设置 arrive_count = N
  ↓ N 次 arrive()
第二次翻转：phase = 0
  ↓ 调用 wait(phase=1) 的线程被唤醒
```

wait(phase) 的语义是等待屏障相位翻转到与传入 phase 不同的值：当前相位等于传入值则阻塞，不等则立即返回。

这些方法直接映射到 PTX 指令。init 对应 mbarrier.init.shared::cta.b64；wait 对应带超时重试的 try_wait.parity，超时返回后自旋重试；本地 arrive 对应 mbarrier.arrive.shared::cta.b64；远程 CTA arrive 需先用 mapa.shared::cluster.u32 把地址映射到远程 CTA 的 SMEM 再 arrive：

```cpp
// wait（带超时重试）
asm volatile(
  "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
  "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:"
  :: "r"(smem_addr), "r"(phase), "r"(ticks));

// arrive（远程 CTA，用于集群）
asm volatile(
  "mapa.shared::cluster.u32 remAddr32, %0, %1;\n"   // 映射到远程 CTA 的 SMEM 地址
  "mbarrier.arrive.shared::cluster.b64 _, [remAddr32];"
  :: "r"(smem_addr), "r"(cta_id));
```

### 3.2 ClusterTransactionBarrier 事务字节计数屏障

```cpp
struct ClusterTransactionBarrier : public ClusterBarrier {
  void arrive_and_expect_tx(uint32_t transaction_bytes) const;  // arrive + 预期字节数
  void expect_transaction(uint32_t transaction_bytes) const;    // 仅设置预期字节数
  void complete_transaction(uint32_t transaction_bytes, uint32_t pred = 1) const;
};
```

它在到达计数的基础上增加了事务字节计数。屏障翻转需要同时满足两个条件：arrive 次数达到 arrive_count，事务字节数累积到 expect_tx 的值。典型用法是生产者 leader 线程调用 arrive_and_expect_tx(bytes)，arrive 计数 +1、预期字节数累加；TMA 硬件搬运完成后自动调用 complete_transaction，把事务字节数减去实际搬运量；当 arrive_count 与事务字节数双双归零，屏障翻转，consumer_wait 被唤醒。

```text
1. 生产者 leader 线程：barrier.arrive_and_expect_tx(bytes)
   → arrive 次数 +1，预期字节数 += bytes
2. TMA 硬件搬运数据，完成后自动：barrier.complete_transaction(actual_bytes)
   → 事务字节数 -= actual_bytes（由 TMA 硬件自动完成）
3. 当 arrive_count 归零 且 事务字节数归零 → 屏障翻转
4. 消费者 wait(phase) 被唤醒，数据保证已到位
```

这就是 TMA 异步加载的核心机制：生产者只需设置 expect_tx 再发出 TMA 指令，TMA 完成后自动完成事务计数，不需要线程参与等待。

### 3.3 初始化辅助与可见性屏障

initialize_barrier_array_pair 遍历所有 stage，对每个 full/empty 屏障调用 init 设置 arrive_count；initialize_barrier_array_pair_aligned 是对齐版本，只在 cute::elect_one_sync() 区域内执行：

```cpp
template<typename FullBarrier, typename EmptyBarrier, uint32_t Stages>
void initialize_barrier_array_pair(
    FullBarrier full_barriers, EmptyBarrier empty_barriers,
    int full_barrier_arv_cnt, int empty_barrier_arv_cnt) {
  for (int i = 0; i < Stages; i++) {
    full_barriers[i].init(full_barrier_arv_cnt);
    empty_barriers[i].init(empty_barrier_arv_cnt);
  }
}
```

初始化之后需要调用 fence_barrier_init()，它发出 fence.mbarrier_init.release.cluster 指令，确保屏障初始化对所有 CTA 和线程可见。这只是一个 release fence，还需要配合 __syncthreads()（单 CTA）或 cluster_arrive() + cluster_wait()（多 CTA）才能保证可见性。

NamedBarrier 用于 warp group 之间的直接同步（对应 bar.sync / bar.arrive），Hopper 提供 16 个硬件命名屏障（ID 0~15），部分被 CUTLASS 预留（如 EpilogueBarrier=1、StreamkBarrier0=4）。它不用于 pipeline，但在 epilogue 同步、Stream-K fixup 等处会用到。

## 4. PipelineState 流水线的状态机

```cpp
template<uint32_t Stages_>
struct PipelineState {
  static constexpr uint32_t Stages = Stages_;
  int index_ = 0;        // 当前 stage 索引 (0 ~ Stages-1)
  uint32_t phase_ = 0;   // 相位 (0 或 1)
  uint32_t count_ = 0;   // 总推进次数 (单调递增)
};
```

index_ 是环形缓冲区的当前位置，Stages=5 时在 0→1→2→3→4→0... 循环；phase_ 每绕一圈翻转一次，消费者据此判断 barrier 是否已翻转；count_ 是单调递增的总推进次数，用于 PipelineTmaStore 计算 in-flight 批次数。

自增运算符每推进一个 stage，把 index_ 和 count_ 各加 1，index_ 回绕到 0 时翻转相位：

```cpp
CUTLASS_DEVICE void operator++() {
  if constexpr (Stages > 0) {
    ++index_;
    ++count_;
    if (index_ == Stages) { index_ = 0; phase_ ^= 1; }
  }
}
```

advance(num_iterations) 用于批量推进。kernel 处理完一个 tile（含多个 K-tile）后，一次性把 state 推进 k_tile_count 次。相位翻转分两种情况：推进次数小于 Stages 时最多跨越一次边界，跨越了就翻转；推进次数不小于 Stages 时可能跨越多次边界，只有跨越奇数次才翻转。

```cpp
PipelineState& advance(uint32_t num_iterations) {
  if constexpr (Stages > 0) {
    if ((num_iterations < Stages) && (index_ + num_iterations) >= Stages) phase_ ^= 1;
    if ((num_iterations >= Stages) && (((index_ + num_iterations) / Stages) % 2) == 1) phase_ ^= 1;
    index_ = (index_ + num_iterations) % Stages;
    count_ += num_iterations;
  }
  return *this;
}
```

生产者的初始状态由 make_producer_start_state 给出，它与消费者不同，相位取 1：

```cpp
template<class Pipeline>
PipelineState<Pipeline::Stages> make_producer_start_state() {
  return {0, 1, 0};  // index=0, phase=1, count=0
}
```

相位取 1 的原因是 buffer 初始时是空的，生产者可以立即写入、不需要等消费者释放。producer_acquire 等待的是 Empty Barrier 翻转，Empty Barrier 初始 phase=0，wait(phase=1) 因为当前 phase=0 ≠ 1 而立即返回，恰好表达"buffer 一开始就是空的"。若生产者初始 phase 取 0，wait(phase=0) 会阻塞等待 Empty Barrier 翻转，但此时还没人 arrive，导致死锁。

## 5. Token 机制与两级等待

所有 pipeline 提供两级等待 API。第一级 consumer_try_wait(state) 返回一个 token，此时可以插入其他工作；第二级 consumer_wait(state, token) 根据 token 决定是否真正阻塞。

```cpp
enum class BarrierStatus : uint32_t {
  WaitAgain = 0u,  // 屏障尚未翻转，需要继续等待
  WaitDone  = 1u,  // 屏障已翻转，无需等待
};

class ArrivalToken {
  BarrierStatus barrier_status_;
public:
  BarrierStatus get() const;
  // 支持与 BarrierStatus 的 == 和 != 比较
};
class ProducerToken : public ArrivalToken { using ArrivalToken::ArrivalToken; };
class ConsumerToken : public ArrivalToken { using ArrivalToken::ArrivalToken; };

ConsumerToken consumer_try_wait(uint32_t stage, uint32_t phase, uint32_t skip_wait) {
  if (skip_wait) return {BarrierStatus::WaitDone};
  bool barrier_status = full_barrier_ptr_[stage].try_wait(phase);
  return {static_cast<BarrierStatus>(barrier_status)};
}

void consumer_wait(uint32_t stage, uint32_t phase, ConsumerToken barrier_token) {
  if (barrier_token == BarrierStatus::WaitAgain) {
    full_barrier_ptr_[stage].wait(phase);  // 阻塞等待
  }
}
```

try_wait 调用底层 mbarrier.try_wait.parity，该指令有约 10ms 的硬件超时，超时返回 false，所以它不是完全非阻塞的，但等待时间有上界。两级等待的收益在于：如果 try_wait 已发现屏障翻转，consumer_wait 就不必进入阻塞循环；token 也携带状态信息便于调试；调用者还可在两级之间插入工作。

skip_wait 参数强制返回 WaitDone 跳过所有等待，用于第一个 stage（buffer 初始为空）或 kernel 尾部只需释放不需获取的场景。

## 6. PipelineTmaAsync TMA 加载流水线

这是 SM90 GEMM mainloop 中最重要的流水线。生产者是 1 个 leader 线程，通过 TMA 发出加载指令；消费者是 1~2 个 Warp Group，执行 GMMA 计算。

### 6.1 类型定义与双屏障模型

```cpp
template <int Stages_>
class PipelineTmaAsync {
public:
  using FullBarrier = cutlass::arch::ClusterTransactionBarrier;
  using EmptyBarrier = cutlass::arch::ClusterBarrier;
  static constexpr uint32_t Stages = Stages_;
  struct SharedStorage {
    FullBarrier full_barrier_[Stages];
    EmptyBarrier empty_barrier_[Stages];
  };
};
```

每个 stage 维护一对屏障。Full Barrier 是 TransactionBarrier，消费者 consumer_wait 等它翻转，表示"TMA 加载完成、数据就绪"；Empty Barrier 是普通 Barrier，生产者 producer_acquire 等它翻转，表示"消费者已释放、buffer 可重写"。

```text
Stage 0:  [Full Barrier 0]  [Empty Barrier 0]
Stage 1:  [Full Barrier 1]  [Empty Barrier 1]
Stage 2:  [Full Barrier 2]  [Empty Barrier 2]
          ↑                  ↑
          消费者等待这个       生产者等待这个
          (数据就绪?)         (buffer空闲?)
```

Params 结构携带运行时参数：

```cpp
enum class ThreadCategory {
  NonParticipant,    // 不参与 pipeline（如 epilogue warp）
  Producer,          // 生产者（TMA leader 线程）
  Consumer,          // 消费者（MMA warp group）
  ProducerConsumer   // 既是生产者又是消费者
};

struct Params {
  uint32_t transaction_bytes = 0;    // TMA 每次加载的字节数
  ThreadCategory role = ThreadCategory::NonParticipant;
  uint32_t is_leader = 0;            // 只有 1 个线程为 true
  uint32_t num_consumers = 0;
  uint32_t num_producers = 1;        // 通常 1
  int initializing_warp = 0;         // 哪个 warp 负责初始化屏障
};
```

role 让同一个 pipeline 实例可以被不同角色的线程安全使用，每个角色只调用自己该调用的 API；is_leader 标记唯一发出 TMA 指令的线程。

### 6.2 屏障初始化

```cpp
template <class ClusterShape>
static void init_barriers(SharedStorage& storage, Params params, ClusterShape cluster_shape) {
  int warp_idx = canonical_warp_idx_sync();
  if (warp_idx == params.initializing_warp) {
    uint32_t producer_arv_cnt = params.num_producers;  // 通常 = 1
    uint32_t multicast_consumer_arrival_count = params.num_consumers;
    if (cute::size(cluster_shape) > 1) {
      uint32_t num_wg_per_cluster = ceil_div(params.num_consumers, NumThreadsPerWarpGroup);
      multicast_consumer_arrival_count =
        (size<0>(cluster_shape) + size<1>(cluster_shape) - 1) * num_wg_per_cluster;
    }
    initialize_barrier_array_pair_aligned(
      storage.full_barrier_, storage.empty_barrier_,
      producer_arv_cnt, multicast_consumer_arrival_count);
  }
  fence_barrier_init();
}
```

Full Barrier 的 arrive_count 为 1，因为只有生产者 leader 线程调用 arrive_and_expect_tx。Empty Barrier 的 arrive_count 分两种：单 CTA 模式等于消费者线程数；集群模式要考虑跨 CTA 的 multicast arrive，按 (cluster_m - 1 + cluster_n) × num_wg 计算，反映集群的行/列广播模式。

### 6.3 信号线程分配

单 CTA 模式下所有线程都参与信号，集群模式则要把 Empty Barrier 的 arrive 均匀分配到 warp group 的线程上，每个线程负责给集群中一个特定 CTA 发信号。构造函数根据 num_consumers % NumThreadsPerWarpGroup 判断消费者是完整 warp group 还是单 warp，分别调用 spread_arrivals_to_warpgroup 或 spread_arrivals_to_warp。

```cpp
cute::tuple<bool, uint32_t> spread_arrivals_to_warpgroup(int thread_idx_in_warpgroup, int warp_idx) {
  constexpr uint32_t MaxClusterSize = 16;
  bool is_signaling_thread =
    (thread_idx_in_warpgroup % (NumThreadsPerWarpGroup / MaxClusterSize)) == 0;
  auto layout = cute::composition(Swizzle<2,0,-2>{}, Layout<Shape<_4,_4>,Stride<_4,_1>>{});
  uint32_t thread_row = warp_idx % 4;
  uint32_t thread_col = (thread_idx_in_warpgroup / 8) % 4;
  uint32_t dst_blockid = layout(thread_row, thread_col);
  return cute::make_tuple(is_signaling_thread, dst_blockid);
}
```

一个 warp group 有 128 个线程、集群最多 16 个 CTA，于是 128/16 = 8 个线程负责一个 CTA 的信号。swizzle layout 把这些信号线程映射到目标 CTA ID，并配合 is_same_row_or_col 确保同一行/列的 CTA 能正确收到信号。

### 6.4 生产者 API

producer_acquire 做两件事：等待 Empty Barrier（消费者已释放），然后由 leader 在 Full Barrier 上 arrive_and_expect_tx 设置预期事务字节数。

```cpp
void producer_acquire(uint32_t stage, uint32_t phase) {
  empty_barrier_ptr_[stage].wait(phase);
  if (params_.is_leader) {
    full_barrier_ptr_[stage].arrive_and_expect_tx(params_.transaction_bytes);
  }
}
```

设置好 expect_tx 后，TMA 加载完成时硬件自动 complete_transaction，当事务字节与 arrive 计数归零，Full Barrier 翻转，消费者 consumer_wait 成功。带 token 版本只在 token 为 WaitAgain 时才 wait：

```cpp
void producer_acquire(uint32_t stage, uint32_t phase, ProducerToken barrier_token) {
  if (barrier_token != BarrierStatus::WaitDone) {
    empty_barrier_ptr_[stage].wait(phase);  // 只在需要时才等待
  }
  if (params_.is_leader) {
    full_barrier_ptr_[stage].arrive_and_expect_tx(params_.transaction_bytes);
  }
}
```

producer_get_barrier(stage) 返回 Full Barrier 的 uint64_t 指针，这个指针被传给 TMA copy 操作，让硬件知道完成后在哪里 complete_transaction：

```cpp
pipeline.producer_acquire(smem_pipe_write);
auto* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
int write_stage = smem_pipe_write.index();
copy(mainloop_params.tma_load_a.with(*tma_barrier, mcast_mask_a),
     tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage));
```

producer_commit 在 TMA 流水线里是空操作，因为 TMA 硬件自动 complete_transaction，不需要线程显式提交。它另有接受用户自定义 arrive 操作的重载，供非 TMA 场景手动 complete。producer_expect_transaction 单独设置 expect_tx 而不 arrive，用于分多次 TMA 加载到同一 stage：

```cpp
void producer_expect_transaction(uint32_t stage, uint32_t transaction_bytes) {
  if (params_.is_leader) {
    full_barrier_ptr_[stage].expect_transaction(transaction_bytes);
  }
}
```

producer_tail 循环 Stages 次等待所有 Empty Barrier 翻转，即等消费者释放所有 buffer：

```cpp
void producer_tail(PipelineState state) {
  for (int count = 0; count < Stages; ++count) {
    empty_barrier_ptr_[state.index()].wait(state.phase());
    ++state;
  }
}
```

它的存在是因为集群模式下不同 CTA 可能处理不同数量的 tile，如果生产者 CTA 提前完成并退出，会破坏集群同步。producer_tail 保证生产者在退出前等所有 buffer 释放，避免其他 CTA 访问已释放的 SMEM。

### 6.5 消费者 API

```cpp
ConsumerToken consumer_try_wait(uint32_t stage, uint32_t phase, uint32_t skip_wait) {
  if (skip_wait) return {BarrierStatus::WaitDone};
  bool barrier_status = full_barrier_ptr_[stage].try_wait(phase);
  return {static_cast<BarrierStatus>(barrier_status)};
}

void consumer_wait(uint32_t stage, uint32_t phase) {
  full_barrier_ptr_[stage].wait(phase);
}

void consumer_release(uint32_t stage, uint32_t skip = false) {
  empty_barrier_ptr_[stage].arrive(dst_blockid_, is_signaling_thread_ & (!skip));
}
```

消费者等 Full Barrier 翻转，表示 TMA 加载完成、数据就绪。try_wait 带约 10ms 硬件超时，test_wait 完全非阻塞立即返回状态。释放时在 Empty Barrier 上 arrive，通知生产者可以重写；is_signaling_thread_ 确保只有被选中的信号线程实际发出 arrive（避免所有消费者线程都 arrive 导致计数溢出），dst_blockid_ 指定集群模式下 arrive 到哪个 CTA。

### 6.6 完整工作流程

```text
Stage 0     Stage 1     Stage 2
[SMEM 0]    [SMEM 1]    [SMEM 2]     ← 数据缓冲区
[Full 0]    [Full 1]    [Full 2]     ← TransactionBarrier (TMA arrive+expect_tx)
[Empty 0]   [Empty 1]   [Empty 2]    ← Barrier (Consumer arrive)

Producer (1 thread):  acquire(0) → TMA load → acquire(1) → TMA load → ...
                        [等Empty0]   [TMA自动complete_tx] ...

Consumer (Warp Group): wait(0) → MMA → release(0) → wait(1) → MMA → release(1) → ...
                        [等Full0]  [计算]  [arrive Empty0] ...
```

时间轴上的重叠：Producer 发 TMA0 后紧接着 acquire(1) 发 TMA1，而 Consumer 此时在 wait(0)→MMA0，TMA1 与 MMA0 同时进行。

## 7. PipelineTmaStore TMA 存储流水线

这是纯生产者流水线，消费者是 TMA 硬件单元，通过 scoreboarding 管理，不需要屏障同步。Epilogue 要把结果从 RMEM → SMEM → GMEM，其中 SMEM → GMEM 用 TMA Store 异步完成。TMA Store 没有 mbarrier 机制，因此用 tma_store_wait 控制 in-flight 批次数。

```cpp
template <int Stages_, int UnacquiredStages_ = Stages_ - 1>
class PipelineTmaStore {
public:
  static constexpr uint32_t Stages = Stages_;
  static constexpr uint32_t UnacquiredStages = static_cast<uint32_t>(UnacquiredStages_);
  struct Params { bool always_wait = false; };

  void producer_acquire(uint32_t stage, uint32_t count) {
    if (params_.always_wait || count > UnacquiredStages) tma_store_wait<UnacquiredStages>();
  }
  void producer_commit(uint32_t stage, uint32_t count) { tma_store_arrive(); }
  void producer_tail(PipelineState state) { tma_store_wait<0>(); }
};
```

UnacquiredStages 是允许的最大 in-flight 批次数，默认 Stages-1。producer_acquire 中的 count 就是 PipelineState.count_，表示已提交的 TMA Store 总次数。当 count 超过 UnacquiredStages 时，tma_store_wait 等到至少完成一批，把 in-flight 数量压回限制内。例如 Stages=3、UnacquiredStages=2：count 为 0、1、2 都不等待，count 到 3 时先等完成一批再发第 4 批，于是最多 3 批在飞行中。

producer_commit 里的 tma_store_arrive 通知 TMA 硬件"当前批次的所有 store 已发出"，硬件维护 scoreboard，`tma_store_wait<N>` 等到最多 N 批仍在飞行。

Stages=0 有专门特化：没有 SMEM 缓冲区，producer_acquire 用 static_assert 禁止调用，但 producer_commit 和 producer_tail 仍可用。Epilogue 中按是否复用 mainloop SMEM 选择实例化该模板：

```cpp
using StorePipeline = cute::conditional_t<ReuseSmemC,
                        cutlass::PipelineTmaStore<StagesC, StagesD-1>,  // 复用 mainloop SMEM
                        cutlass::PipelineTmaStore<StagesD>>;            // 独立 SMEM
```

## 8. PipelineTransactionAsync 事务字节计数流水线

通用生产者-消费者流水线，用 ClusterTransactionBarrier 作 Full Barrier，适用于非 TMA 的异步搬运（如 cp.async）。它与 PipelineTmaAsync 的区别在于：生产者可以有多个而非固定 1 个 leader；expect_tx 需要显式调用 producer_expect_transaction 而非在 acquire 中自动设置；commit 由线程显式 arrive 而非 TMA 硬件自动完成；集群信号分配也更简单（直接用 dst_blockid）。

```cpp
void producer_acquire(uint32_t stage, uint32_t phase, ProducerToken barrier_token) {
  if (barrier_token == BarrierStatus::WaitAgain) empty_barrier_ptr_[stage].wait(phase);
  // 不在这里 arrive_and_expect_tx，需要单独调用
}
void producer_expect_transaction(uint32_t stage) {
  full_barrier_ptr_[stage].expect_transaction(params_.transaction_bytes);
}
void producer_commit(uint32_t stage) {
  full_barrier_ptr_[stage].arrive(params_.dst_blockid);
}
```

使用模式是：生产者 acquire 等 buffer 空闲，调 producer_expect_transaction 设预期字节数，发出 cp.async 等异步拷贝，拷贝完成后硬件自动 complete_transaction，最后 producer_commit 做 arrive 通知消费者。Epilogue 用它加载 C（source）、bias、auxiliary 数据，声明为 `cutlass::PipelineTransactionAsync<StagesC>`。

## 9. PipelineAsync 简单异步流水线

最简单的生产者-消费者流水线，不涉及事务字节计数，Full 与 Empty 都用普通 Barrier。

```cpp
void producer_commit(uint32_t stage) {
  full_barrier_ptr_[stage].arrive();  // 只 arrive，没有 expect_tx
}
void consumer_wait(uint32_t stage, uint32_t phase) {
  if (!full_barrier_ptr_[stage].test_wait(phase)) full_barrier_ptr_[stage].wait(phase);
}
void consumer_release(uint32_t stage) {
  empty_barrier_ptr_[stage].arrive(params_.dst_blockid);
}
```

它适合生产者线程直接完成数据准备、随后用 arrive 通知消费者的场景，例如线程在寄存器里算出值、写入 SMEM、再 arrive。Grouped GEMM 的 Group 调度器就用 PipelineAsync<8> 在 scheduler warp 与 consumer warp 之间传递工作信息。

## 10. OrderedSequenceBarrier 有序序列屏障

用于确保多个组按指定顺序执行各阶段。Pingpong kernel 里两个 Math Warp Group（WG0、WG1）交替执行 MMA 和 Epilogue，需要保证 WG0 的 MMA tile0 在 WG1 的 MMA tile1 之前开始，Epilogue 也类似，避免 SMEM 冲突。

```cpp
template<int SequenceDepth, int SequenceLength>
class OrderedSequenceBarrier {
  static constexpr int Depth = SequenceDepth;    // 阶段深度
  static constexpr int Length = SequenceLength;  // 参与组数
  struct Params { uint32_t group_id; uint32_t group_size; int initializing_warp = 0; };
  PipelineState<SequenceDepth> stage_;
  Barrier* barrier_ptr_;
};
```

共享存储是 barrier_[Depth][Length] 的二维数组，每个 barrier_[d][l] 的 arrive_count 等于 group_size（该组所有线程都 arrive）。构造时 Group 0 的相位初始化为 1（其他组为 0），使 Group 0 第一次 wait 立即返回，因为它是第一个执行的组。

wait 与 arrive 的语义是：wait 等当前 stage 自己组的屏障（确保轮到自己），arrive 通知下一个组（让下一个组开始）并推进 stage。

```cpp
void wait() {
  get_barrier_for_current_stage(params_.group_id).wait(stage_.phase());
}
void arrive() {
  int signalling_id = (params_.group_id + 1) % Length;
  get_barrier_for_current_stage(signalling_id).arrive();
  ++stage_;
}
Barrier& get_barrier_for_current_stage(int group_id) {
  return barrier_ptr_[stage_.index() * Length + group_id];
}
```

以 Depth=2、Length=2 为例：Group 0 的 stage_ 相位为 1，调 wait 时 barrier_[0][0].wait(1) 因当前 phase=0 ≠ 1 立即返回，开始做 MMA；Group 1 的 stage_ 相位为 0，barrier_[0][1].wait(0) 阻塞。Group 0 做完 MMA 后 arrive 到 signalling_id=1 的 barrier_[0][1]，把 arrive_count 从 2 减到 1，并推进到 Stage 1。Group 0 随即 wait Epilogue 阶段立即返回、开始做 Epilogue，此时 Group 1 还在等 MMA。等 barrier_[0][1] 计数到 0 翻转，Group 1 被唤醒开始 MMA，做完后 arrive 到 signalling_id=0 解锁 Group 0。通过 stage_ 推进和相位翻转形成循环有序执行。

Pingpong kernel 的用法：

```cpp
using MathWarpGroupOrderBarrier = cutlass::OrderedSequenceBarrier<2, NumMmaWarpGroups>;

while (work_tile_info.is_valid()) {
  math_wg_order_barrier.wait();           // 等轮到自己做 MMA
  collective_mainloop.mma(...);
  math_wg_order_barrier.arrive();         // 通知另一个 WG 可以开始 MMA
  collective_mainloop.mma_tail(...);
  math_wg_order_barrier.wait();           // 等轮到自己做 Epilogue
  collective_epilogue.store(...);
  collective_epilogue.store_tail(...);
  math_wg_order_barrier.arrive();         // 通知另一个 WG 可以开始 Epilogue
  // 获取下一个 tile
}
```

Cooperative 和 Pingpong 里还有 LoadWarpOrderBarrier = OrderedSequenceBarrier<1, 2>，Depth=1 只有一个加载阶段、Length=2 指 Mainloop Warp 与 Epilogue Warp 两组参与，确保 Mainloop Warp 先完成首批 TMA 加载后 Epilogue Warp 才开始加载，避免 SMEM 带宽竞争。

## 11. PipelineEmpty 空流水线占位符

定义在 sm100_pipeline.hpp 中但被 SM90 使用，所有方法都是空操作：

```cpp
class PipelineEmpty {
public:
  static constexpr uint32_t Stages = 0;
  struct Params {}; struct SharedStorage {};
  void producer_acquire(PipelineState, ProducerToken = {}) {}
  void producer_commit(PipelineState) {}
  void consumer_wait(PipelineState, ConsumerToken = {}) {}
  void consumer_release(PipelineState) {}
};
```

它让模板代码在有无 pipeline 的情况下统一处理。Tile Scheduler 中，基本调度器和 Stream-K 调度器用 PipelineEmpty 作 scheduler pipeline（工作分配是静态的，不需要异步管线化），Group 调度器才用 PipelineAsync。

## 12. 初始化与集群同步

屏障初始化后要保证可见性，单 CTA 用 __syncthreads()，集群用 cluster_arrive_relaxed() 加 cluster_wait()。kernel 里通常这样组织：

```cpp
auto cluster_wait_fn = [] () {
  if constexpr (size(ClusterShape{}) > 1) {
    cute::cluster_arrive_relaxed();
    return [] () { cute::cluster_wait(); };
  } else {
    __syncthreads();
    return [] () {};
  }
} ();
// pipeline 构造函数已初始化屏障并 fence_barrier_init
cluster_wait_fn();  // 等所有 CTA 屏障初始化可见
// 现在可以安全使用 pipeline
```

完整流程五步：构造函数里由 initializing_warp 的 elect_one 线程调用 init 设置 arrive_count；fence_barrier_init() 让 init 对集群可见；cluster_arrive_relaxed() 通知其他 CTA；cluster_wait() 等所有 CTA 到达；之后生产者与消费者可以安全 acquire/wait/release。

## 13. 在 GEMM Kernel 中的实际使用

以 cooperative kernel 为例，一个 CTA 内分生产者与消费者两个角色域。生产者侧包括 scheduler warp（PipelineAsync）、mainloop load warp（PipelineTmaAsync 生产者）、epilogue load warp（PipelineTransactionAsync 生产者）；消费者侧是两个 Math Warp Group，各自是 mainloop pipeline 的消费者、也是 epi store pipeline（PipelineTmaStore）的生产者。另有 LoadWarpOrderBarrier 协调 mainloop warp 与 epilogue warp。

各类 pipeline 的声明：

```cpp
using MainloopPipeline = cutlass::PipelineTmaAsync<DispatchPolicy::Stages>;  // Stages 通常 2~8
using EpiLoadPipeline = cutlass::PipelineTransactionAsync<StagesC>;
using EpiStorePipeline = cutlass::PipelineTmaStore<StagesD>;
using TileSchedulerPipeline = cutlass::PipelineAsync<...>;
using LoadWarpOrderBarrier = cutlass::OrderedSequenceBarrier<1, 2>;
```

### 13.1 生产者侧 Mainloop Load

生产者先用 make_producer_start_state 拿到跳过首次等待的状态，然后每个 tile 调 collective_mainloop.load，结束后 advance 推进若干 K-tile。

```cpp
PipelineState mainloop_pipe_producer_state = cutlass::make_producer_start_state<MainloopPipeline>();
while (work_tile_info.is_valid()) {
  collective_mainloop.load(params.mainloop, mainloop_pipeline,
    mainloop_pipe_producer_state, load_inputs, blk_coord,
    k_tile_iter, work_k_tile_count, lane_idx, block_rank_in_cluster,
    shared_storage.tensors.mainloop);
  mainloop_pipe_producer_state.advance(work_k_tile_count);
  load_order_barrier.arrive();
  // 取下一个 work tile ...
}
collective_mainloop.load_tail(mainloop_pipeline, mainloop_pipe_producer_state);
```

collective_mainloop.load 内部由单个 lane 循环发出 TMA：先 producer_acquire 等 Empty Barrier，再取 Full Barrier 地址，把 barrier 关联到 TMA copy 指令，然后推进 state 和 k_tile 迭代器。

```cpp
if (lane_predicate) {
  for (; k_tile_count > 0; --k_tile_count) {
    pipeline.producer_acquire(smem_pipe_write);
    auto* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
    int write_stage = smem_pipe_write.index();
    copy(tma_load_a.with(*tma_barrier, mcast_mask_a),
         tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage));
    copy(tma_load_b.with(*tma_barrier, mcast_mask_b),
         tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,write_stage));
    ++smem_pipe_write;
    ++k_tile_iter;
  }
}
```

### 13.2 消费者侧 Math Warp Group

消费者维护两个独立状态 smem_pipe_read 与 smem_pipe_release，二者差距等于 in-flight 的 GMMA 数（K_PIPE_MMAS，通常 1）。这样消费者读完 stage N 不会立刻释放，而是等 stage N+1 的 GMMA 也提交后才释放 N，确保 GMMA 真正读完 SMEM 再归还 buffer。

```cpp
void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read,
         FrgTensorC& accum, int k_tile_count, ...) {
  PipelineState smem_pipe_release = smem_pipe_read;

  // Prologue：先发起 1 个 MMA
  auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
  pipeline.consumer_wait(smem_pipe_read, barrier_token);
  cute::gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), accum);
  warpgroup_commit_batch();
  ++smem_pipe_read;

  for (; k_tile_count > 0; --k_tile_count) {
    auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
    pipeline.consumer_wait(smem_pipe_read, barrier_token);
    cute::gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), accum);
    warpgroup_commit_batch();
    warpgroup_wait<K_PIPE_MMAS>();   // 控制 in-flight 数量
    pipeline.consumer_release(smem_pipe_release);
    ++smem_pipe_read;
    ++smem_pipe_release;
  }
}
```

外层 kernel 在 mma 之后还要调用 mma_tail，把最后几个还挂在飞行中的 GMMA 收尾，再做 fixup 和 epilogue。mma_tail 处理的是循环里故意延迟 release 的那部分：

```cpp
CUTLASS_DEVICE static void
mma_tail(MainloopPipeline pipeline, PipelineState smem_pipe_release, int k_tile_count) {
  // 循环里延迟了 K_PIPE_MMAS 个 release，这里补上
  int prologue_mma_count = min(K_PIPE_MMAS, k_tile_count);
  k_tile_count -= prologue_mma_count;
  smem_pipe_release.advance(k_tile_count);

  warpgroup_wait<0>();  // 等所有 GMMA 真正完成

  for (int count = 0; count < prologue_mma_count; ++count) {
    pipeline.consumer_release(smem_pipe_release);  // 释放残留在飞的 buffer
    ++smem_pipe_release;
  }
}
```

mma 循环里 smem_pipe_read 领先 smem_pipe_release 正好 K_PIPE_MMAS 个 stage，到循环结束时还有这么多 buffer 没有归还。mma_tail 先 warpgroup_wait<0> 确认所有 GMMA 都算完，再逐个 consumer_release 把这几个 buffer 交还生产者。两个 Math Warp Group 共享同一个 mainloop pipeline，各自维护独立的 PipelineState，交替消费不同的 K-tile。

### 13.3 Cooperative Kernel 中的 Pipeline 交互

```text
┌─────────── Producer Warp Group (128 threads) ───────────┐
│  Warp 0 (Scheduler)   └─ scheduler_pipeline (PipelineAsync)      │
│  Warp 1 (Mainloop Load) └─ mainloop_pipeline (PipelineTmaAsync)  │
│      acquire → TMA load → (TMA auto commit)                      │
│    └─ load_order_barrier [Group 0]  arrive 通知 Epilogue Warp    │
│  Warp 2 (Epilogue Load) └─ epi_load_pipeline (PipelineTxAsync)   │
│    └─ load_order_barrier [Group 1]  wait 等 Mainloop Warp        │
└──────────────────────────────────────────────────────────┘
┌─────── Consumer Warp Group 0 / 1 (各 128 threads) ──────┐
│  └─ mainloop_pipeline [Consumer]   wait → GMMA → release │
│  └─ epi_store_pipeline (PipelineTmaStore) [Producer]     │
└──────────────────────────────────────────────────────────┘
```

两个 Consumer WG 共享同一个 mainloop pipeline，但各自维护独立的 PipelineState，交替消费不同的 K-tile，这也是 cooperative 与 pingpong 在流水线使用上的主要差异。

### 13.4 Epilogue 侧的加载与存储

Epilogue 用两条 pipeline 把结果从寄存器经 SMEM 送往 GMEM。Store 侧是 PipelineTmaStore，只做生产者：把 SMEM 里的 tile 交给 TMA 写入 GMEM，再用 tma_store_wait 限制在飞行中的批次数。下面是 cooperative epilogue 里单个 subtile 的写入片段：

```cpp
auto tma_store_fn = [&] (int epi_m, int epi_n) {
  cutlass::arch::fence_view_async_shared();  // 保证 SMEM 写入对 TMA 可见
  synchronize();                             // 等所有线程发出 async fence
  if (issue_tma_store) {
    copy(params.tma_store_d,
         bSG_sD(_,_,_,store_pipe_producer_state.index()),
         bSG_gD(_,_,_,epi_m,epi_n));
  }
  if (issue_tma_store) {
    store_pipeline.producer_commit(store_pipe_producer_state);  // tma_store_arrive
  }
  ++store_pipe_producer_state;
  ++issued_stores;
  if constexpr (ReuseSmemC) {
    if (issue_tma_store) {
      store_pipeline.producer_acquire(store_pipe_producer_state);  // 限制 in-flight 批次
    }
  }
};
```

这里的 store_pipe_producer_state 就是一个 PipelineState，producer_acquire 传入后由 PipelineTmaStore 用 count_ 与 UnacquiredStages 比较来决定是否 tma_store_wait。当 epilogue 复用 mainloop 的 SMEM 时（ReuseSmemC），store 的 acquire 还兼作 mainloop load pipeline 的 consumer_release 触发点，因为 SMEM buffer 要等 TMA Store 真正写完才能还给 mainloop 重新加载：

```cpp
bool store_finished = issued_stores > StorePipeline::UnacquiredStages;
if (store_finished) {
  if (is_producer_load_needed) {
    load_pipeline.consumer_release(load_pipe_consumer_state);  // 归还 mainloop buffer
  }
  ++load_pipe_consumer_state;
}
```

Load 侧是 PipelineTransactionAsync，用 TransactionBarrier 等待 C、bias 等辅助数据从 GMEM 搬到 SMEM。它与 TMA Store 的关键差别是 expect_tx 要显式调用，commit 由线程 arrive 而非硬件自动完成：

```cpp
uint64_t* tma_barrier = load_pipeline.producer_get_barrier(load_pipe_producer_state);
load_pipeline.producer_acquire(load_pipe_producer_state);

if (issue_tma_load && is_C_load_needed) {
  copy(params.tma_load_c.with(*tma_barrier, mcast_mask),
       bGS_gC(_,_,_,epi_m,epi_n), bGS_sC(_,_,_,load_pipe_producer_state.index()));
  load_pipeline.producer_expect_transaction(load_pipe_producer_state);  // 设预期字节数
}

load_pipeline.producer_commit(load_pipe_producer_state);  // 线程 arrive 通知消费者
++load_pipe_producer_state;
```

producer_get_barrier 返回当前 stage 的 Full Barrier 地址，它被 with 绑定到 TMA copy 指令上，硬件搬运完成时就知道在哪个 barrier 上 complete_transaction。整条 Epilogue 的流控因此分成三段：load pipeline 用 Empty Barrier 控制 GMEM→SMEM 的并发，mainloop 的 Empty Barrier 在 ReuseSmemC 时由 store 的完成情况驱动，store pipeline 用 tma_store_wait 控制 SMEM→GMEM 的批次上限。

## 14. 五种流水线对比与选型

| 特性 | PipelineTmaAsync | PipelineTmaStore | PipelineTransactionAsync | PipelineAsync | OrderedSequenceBarrier |
|------|:-:|:-:|:-:|:-:|:-:|
| 角色 | 生产者-消费者 | 纯生产者 | 生产者-消费者 | 生产者-消费者 | 组间有序同步 |
| Full Barrier | TransactionBarrier | 无 | TransactionBarrier | Barrier | Barrier[Depth][Length] |
| Empty Barrier | Barrier | 无 | Barrier | Barrier | — |
| expect_tx | 自动（acquire 中） | 无 | 显式调用 | 无 | 无 |
| commit 方式 | TMA 硬件自动 | tma_store_arrive | 线程 arrive | 线程 arrive | arrive() 通知下一组 |
| 流控机制 | Empty Barrier | tma_store_wait | Empty Barrier | Empty Barrier | 前一组 arrive |
| 集群支持 | 是（multicast arrive） | 否 | 是（dst_blockid） | 是 | 否 |
| 典型用途 | Mainloop GMEM→SMEM | Epilogue SMEM→GMEM | Epilogue GMEM→SMEM | 简单线程同步 | Pingpong WG 排序 |

选型决策树：

```text
需要流水线吗？
├── 否 → PipelineEmpty
└── 是 → 生产者和消费者是谁
    ├── 生产者=TMA Load, 消费者=线程 → PipelineTmaAsync（Mainloop GMEM→SMEM）
    ├── 生产者=线程, 消费者=TMA Store 硬件 → PipelineTmaStore（Epilogue SMEM→GMEM）
    ├── 生产者=线程(cp.async), 消费者=线程, 需事务计数 → PipelineTransactionAsync
    ├── 生产者=线程, 消费者=线程, 不需事务计数 → PipelineAsync
    └── 多个组需按顺序执行 → OrderedSequenceBarrier（Pingpong MMA/Epilogue 交替）
```

各流水线在 SM90 GEMM kernel 中的使用：

```text
Kernel Type                     | Mainloop | EpiLoad | EpiStore | Scheduler | OrderBarrier
sm90_gemm_tma_warpspecialized   | TmaAsync | TxAsync | TmaStore | Empty     | LoadOrder(1,2)
  _pingpong                     | TmaAsync | TxAsync | TmaStore | Empty     | LoadOrder(1,2)+MathWg(2,2)
  _cooperative                  | TmaAsync | TxAsync | TmaStore | Empty     | LoadOrder(1,2)
sm90_tile_scheduler_group       | —        | —       | —        | Async<8>  | —
```

核心设计要点：每个 stage 维护一对 Full/Empty 屏障（数据就绪 / buffer 空闲）；phase bit 通过 XOR 翻转实现无计数器溢出的无限循环；ClusterTransactionBarrier 的事务字节计数让 TMA 硬件自动通知搬运完成；try_wait + wait 的两级等待兼顾低延迟与正确性；spread_arrivals_to_warpgroup 把信号线程均匀分配以支持集群 multicast；ThreadCategory 让同一 pipeline 实例被不同角色线程安全使用；OrderedSequenceBarrier 用"arrive 通知下一组"的链式机制实现严格交替；PipelineState 封装 index/phase/count 三元组，make_producer_start_state 借初始相位为 1 让生产者跳过首次等待。

这些设计共同构成了 CUTLASS SM90 的高效异步框架，使 TMA 搬运与 GMMA 计算充分重叠，发挥 Hopper 的异构并行能力。分析覆盖 include/cutlass/pipeline/pipeline.hpp、sm90_pipeline.hpp、include/cutlass/arch/barrier.h，以及 mainloop、epilogue 与 kernel 各层对这些 pipeline 的调用代码。
