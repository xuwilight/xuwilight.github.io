---
title: CuTe 学习笔记（十七）SM100 GEMM (3) UMMA 2-SM
date: 2026-12-11 18:00:00
tags: [CUTLASS, CuTe, SM100]
categories: [Cutlass 学习笔记, CuTe]
description: 分析 CUTLASS 教程 04_mma_tma_2sm_sm100.cu，把一条 tcgen05.mma 从单个 CTA 升级成一对相邻 CTA 协作的 2SM 指令，详解 peer CTA、cluster 布局里的 V 维度、每 CTA 的 A/B 按 M/N 分半、成对分配 TMEM、2SM 多播 TMA 的 peer 位清除与屏障路由，以及 umma_arrive_multicast_2x1SM 的完成通知。
published: false
render:
  math: mathjax
---

本文基于 CUTLASS 官方教程 [04_mma_tma_2sm_sm100.cu](https://github.com/NVIDIA/cutlass/blob/v4.5.0/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu)，它计算 $D = \beta C + \alpha A \times B$，其中 $A$、$B$ 是 FP16 的 K-major 矩阵，$C$、$D$ 是 FP32 的 N-major 矩阵。

上一篇 03_mma_tma_multicast_sm100.cu 把多个 CTA 组成 cluster，用 TMA 多播让同一行、同一列的 CTA 共享 A、B，但每个 CTA 仍是各自独立算一条 tcgen05.mma。

这一版通过使用 UMMA 的 2SM 指令把 MMA 的最小单元从「一个 CTA」升级成「一对相邻 CTA（peer CTA）」。一条 2SM 指令只由这对里的 leader CTA 发出，同时读取两个 CTA 各自的 SMEM，算出一个更大 Tile 的输出。

## 2SM MMA

tcgen05.mma（UMMA） 有两种发起粒度。cta_group::1 由当前 CTA 的一个线程发起，只用自己的 SMEM 和 TMEM，这就是前面 01、02、03 一直在用的形式。

cta_group::2 则由一对 CTA 协作发起：这一对里只有一个 CTA 真正执行指令，它叫 leader，另一个叫 peer。指令读操作数时，会从 leader 和 peer 各自的 SMEM 里取同一偏移处的片段，拼成完整的 A、B，算出的 C 累加结果也一分为二，leader 那份落在 leader 的 TMEM，peer 那份落在 peer 的 TMEM。

本示例用 SM100_MMA_F16BF16_2x1SM_SS<TypeA, TypeB, TypeC, 256, 256, K-major, K-major>，即 256×256×16 的 FP16×FP16→FP32。它的 traits（cute/atom/mma_traits_sm100.hpp）如下：

```cpp
using ThrID   = Layout<_2>;                                                  // 一条指令横跨 2 个 CTA
using ALayout = Layout<Shape<_2,Shape<Int<M/2>,Int<K>>>, Stride<Int<M/2>,Stride<_1,Int<M>>>>; // A 按 M 分半
using BLayout = Layout<Shape<_2,Shape<Int<N/2>,Int<K>>>, Stride<Int<N/2>,Stride<_1,Int<N>>>>; // B 按 N 分半
using CLayout = Layout<Shape<_2,Shape<Int<M/2>,Int<N>>>, Stride<Int<M/2>,Stride<_1,Int<M>>>>; // C 按 M 分半、N 满
```

第一维 _2 就是 leader/peer 两个 CTA。A 沿 M 各存一半、B 沿 N 各存一半、C 沿 M 各存一半但保留完整 N。对照 1SM 的 SM100_MMA_F16BF16_SS，第一维是 _1，什么都不分。这个 ThrID = _2 会被 TiledMMA 抬成布局最前面的 V 维度，04 的所有特殊处理都从这个 V=2 长出来。

## cluster 与 V 维度

cluster 形状在 Host 端定为 (M=4, N=4, K=1)，共 16 个 CTA。设备端和 Host 端都先用 AtomThrID 把它切成 (V, M, N, K) 四维：

```cpp
auto cluster_shape = make_shape(Int<4>{}, Int<4>{}, Int<1>{});
Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                          make_tile(typename TiledMMA::AtomThrID{}));
// cluster_layout_vmnk: ((_2),_2,_4,_1):((_1),_2,_4,_0)
```

打印出来是 ((_2),_2,_4,_1):((_1),_2,_4,_0)。和 03 的 ((_1),_4,_4,_1) 相比，最前面多了一个大小为 2 的 V 维度。把 stride 读出来，cluster 内的线性 rank 是 `v*1 + m*2 + n*4`：V 在最内（stride 1），M 次之（stride 2），N 在外（stride 4）。V 就是 peer 编号，v=0 是 leader，v=1 是 peer，所以 16 个 CTA 被分成 8 对，每对内部一 leader 一 peer。

## Host 端代码

Host 端的主体和 03 一样：选指令、推划分形状、铺 swizzle、建 TMA 描述符、算 grid。改动集中在 2SM 带来的一切细节。

### 换成 2SM 的 MMA 原子

把 make_tiled_mma 的原子换成 2x1SM 版本，M、N 都取 256：

```cpp
TiledMMA tiled_mma = make_tiled_mma(SM100_MMA_F16BF16_2x1SM_SS<TypeA, TypeB, TypeC,
                                                               256, 256,
                                                               UMMA::Major::K, UMMA::Major::K>{});
```

打印出来 ThrID: _2:_1、Shape_MNK: (_256,_256,_16)，A/B/C 的 TV 布局第一维都是 _2，说明这条原子天生横跨两个 CTA。

### mma_tiler 与每 CTA 的 SMEM

tiler 的推导和 01/03 写法一致，但语义不同：

```cpp
auto bM = tile_size<0>(tiled_mma);             // 256，整对 2SM 的 M，不是每 CTA 的
auto bN = tile_size<1>(tiled_mma);             // 256
auto bK = tile_size<2>(tiled_mma) * Int<4>{};  // 16 * 4 = 64
auto mma_tiler = make_shape(bM, bN, bK);       // (256, 256, 64)
```

SM90 用 cta_tiler 给单个 CTA 切问题，SM100 用 mma_tiler 给 MMA 切问题，再由 MMA 的分区逻辑切到 CTA。所以这里的 bM=256 是整对 2SM 的 M-tile，每个 CTA 实际只吃 128 行。

每 CTA 的 SMEM 形状由 partition_shape_A/B 推出：

```cpp
auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));
// mma_shape_A:  ((_128,_16),_1,_4)   → 8192 half
// mma_shape_B:  ((_128,_16),_1,_4)   → 8192 half
```

两个都是 ((_128,_16),_1,_4)，即每 CTA 各存 128×64。A 的 128 来自 M/2，B 的 128 来自 N/2 —— 因为 V=2 把 A 按 M、B 按 N 各分了一半，两个 CTA 各拿自己那半。所以 04 里每 CTA 的 A 和 B 都只有 128×64（8192 个 half，16KB），B 并不是完整的 256×64。源码里打印的 mma_shape_B: ((_256,_16)...) 和 tBsB: ((_16384,_1)) 是过时的注释，按实际 traits 计算，B 的每 CTA 形状是 128×64、8192 个元素。

拿到形状后用 UMMA::tile_to_mma_shape 铺 swizzle：

```cpp
auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, mma_shape_A);
auto sB_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeB>{}, mma_shape_B);
// sA_layout: Sw<3,4,3> o ((_128,_16),_1,_4):((_64,_1),_0,_16)
// sB_layout: Sw<3,4,3> o ((_128,_16),_1,_4):((_64,_1),_0,_16)
```

### 2SM 的 TMA 描述符

SM100 的 TMA 接口和 SM90 的 make_tma_atom 不同，多传了 TiledMMA 和 cluster 布局：

```cpp
Copy_Atom tma_atom_A = make_tma_atom_A_sm100(
    SM100_TMA_2SM_LOAD_MULTICAST{},  // 2SM + 多播
    mA,                              // 源 gmem (M,K)
    sA_layout,                       // 目标 smem 布局
    mma_tiler,                       // (M,N,K)，SM90 只传 (M,K)
    tiled_mma,                       // 含 ThrID=_2，做 CTA 级分区
    cluster_layout_vmnk);            // 决定多播方向
```

SM90 版只需 tiler 和 cluster_size，SM100 版必须多给 tiled_mma 和 cluster_layout_vmnk，因为它要先按 V 把 tile 切成每 CTA 的 128 行，再决定怎么多播。打印这个描述符会看到 ThrID: _2:_1、ValLayoutSrc: (_2,_8192):(_8192,_1)：_2 就是这一对 CTA，一个 2SM TMA 原子在语义上覆盖两个 CTA、共 2×8192 个 half，正好是整块 256×64 的 A（或 B）分到两半。

和 03 一样，多播会把每条 TMA 的 box 按多播数除小。A 沿 N=4 广播，box 从 128 行变成 128/4=32 行（K 维仍是 64，实测 boxDim (64,32)）；B 沿 M=2 广播，box 从 128 行变成 128/2=64 行（boxDim (64,64)）。每个 CTA 每次只搬自己那半的 1/多播数，组内几条 multicast 互相广播拼成完整的一块。这一点和 03 的机制完全相同，04 额外的地方在于 SMEM 目标本身已经被 V=2 削成了半份。

### grid 与 cluster 尺寸

dimBlock 仍是 128 线程。dimGrid 在 cluster 粒度上取整再换回 CTA 数：

```cpp
dim3 dimCluster(4, 4, 1);
dim3 dimGrid(size(ceil_div(Gemm_M, bM * size<1>(cluster_layout_vmnk))) * dimCluster.x,   // 512/(256*2)*4 = 4
             size(ceil_div(Gemm_N, bN * size<2>(cluster_layout_vmnk))) * dimCluster.y);   // 1024/(256*4)*4 = 4
```

bM × size<1>(cluster) = 256 × 2 = 512 正好是整个问题的 M，M 方向只要一个 cluster；bN × size<2>(cluster) = 256 × 4 = 1024 正好是整个问题的 N，N 方向也只要一个 cluster。于是 dimGrid 为 (4,4)，共 16 个 CTA，刚好组成一个 cluster 覆盖整个 512×1024 问题。启动仍交给 cutlass::launch_kernel_on_cluster。

## Device 端代码

prologue 前半段和 03 一样：切 gmem 切片、拿 ThrMMA 切片、建 tCrA/tCrB/tCtAcc。差别在坐标拆分、TMEM 分配和 TMA 分区。

### cluster 坐标与 mma 坐标

先把 blockIdx 翻译成 (V, M, N, K) 坐标：

```cpp
auto mma_coord_vmnk = make_coord(blockIdx.x % size<0>(cluster_layout_vmnk), // V: peer 编号
                                 blockIdx.x / size<0>(cluster_layout_vmnk), // M
                                 blockIdx.y,                                // N
                                 _);                                        // K
```

grid 的 x 维线性编号，约定 V 最内、M 在其外，所以 % size<0> 取 V、/ size<0> 取 M，N 直接用 blockIdx.y。拿到 V 之后，用它取 ThrMMA 切片：

```cpp
auto mma_v = get<0>(mma_coord_vmnk);
ThrMMA cta_mma = tiled_mma.get_slice(mma_v);
Tensor tCgA = cta_mma.partition_A(gA);   // ((_128,_16),_1,_4,...) 每 CTA 128 行
Tensor tCgB = cta_mma.partition_B(gB);   // 每 CTA 128 列
```

v=0 和 v=1 拿到不同的 A/B/C 分区，各是 128 行或 128 列。cluster 视角的 gA 是 M=256，partition 到 CTA 视角就变成 128，这正是 2SM 分半的落地。

### 成对分配 TMEM

2SM 的累加器落在跨两个 CTA 的 TMEM 上，必须成对分配：

```cpp
using TmemAllocator = cute::TMEM::Allocator2Sm;
TmemAllocator tmem_allocator{};
if (elect_one_warp) {
  tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &shared_storage.tmem_base_ptr);
}
__syncthreads();
tCtAcc.data() = shared_storage.tmem_base_ptr;
```

底层是 tcgen05.alloc.cta_group::2。和 1SM 版唯一的区别就是 cta_group::2：一对 CTA 必须提供完全相同的 dst_ptr、由同一逻辑 warp 一起发，硬件成对分配。alloc 之后两 CTA 各得一份 TMEM 基址。每 CTA 的累加器仍是 ((_128,_256)):((_65536,_1))，即 128 lane × 256 列，lane 步长 65536 和 01 一样，因为每个 CTA 依旧占满自己的 128 lane，只是「256 行 M」被拆成两份。

### TMA 分区与多播掩码

先算出本 CTA 在 cluster 内的坐标，再沿 N 给 A 分区、沿 M 给 B 分区，并生成三张掩码：

```cpp
auto cta_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(int(cute::block_rank_in_cluster()));
auto elect_one_cta = get<0>(cta_in_cluster_coord_vmnk) == Int<0>{};   // 是否 leader

auto [tAgA, tAsA] = tma_partition(tma_atom_A,
                                  get<2>(cta_in_cluster_coord_vmnk),          // N 坐标
                                  make_layout(size<2>(cluster_layout_vmnk)),  // 沿 N 布局
                                  group_modes<0,3>(tCsA), group_modes<0,3>(tCgA));
auto [tBgB, tBsB] = tma_partition(tma_atom_B,
                                  get<1>(cta_in_cluster_coord_vmnk),          // M 坐标
                                  make_layout(size<1>(cluster_layout_vmnk)),  // 沿 M 布局
                                  group_modes<0,3>(tCsB), group_modes<0,3>(tCgB));

uint16_t tma_mcast_mask_a = create_tma_multicast_mask<2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
uint16_t tma_mcast_mask_b = create_tma_multicast_mask<1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
uint16_t mma_mcast_mask_c = create_tma_multicast_mask<0,1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk) |
                            create_tma_multicast_mask<0,2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
```

group_modes 把 (Mma, NumMma_M, NumMma_K) 合成一个大模式，一次 copy 搬整块，这点和 02/03 一样。tma_partition 多收本 CTA 在广播方向的坐标和该方向的 CTA 布局，内部据此把源地址偏移到本 CTA 那一段。

### 多播掩码的位含义

create_tma_multicast_mask 把传入坐标的指定维替换成全范围、固定其它维，算出会命中哪些 cluster CTA，组成 16 位掩码，第 i 位对应 rank i。用 rank = v + 2m + 4n 解读本示例 rank 0（v=0, m=0, n=0）算出的三张掩码：

- A 沿 N（<2>）：固定 v=0、m=0，放开 n=0..3，rank = {0,4,8,12}，mask 0x1111。A 依赖 (M,K)，同一 M 行、不同 N 的 CTA 共享 A，所以沿 N 广播给 4 个 CTA。
- B 沿 M（<1>）：固定 v=0、n=0，放开 m=0..1，rank = {0,2}，mask 0x5。B 依赖 (N,K)，同一 N、不同 M 的 CTA 共享 B，所以沿 M 广播给 2 个 CTA。
- C 的 mma 掩码：沿 V+M（<0,1>）与沿 V+N（<0,2>）取并集，mask 0x333f，用于 MMA 完成后的 commit 通知。

关键在于 V 位被单独处理：create_tma_multicast_mask 在投影掉目标模式后，末尾会按 elected_cta（含 V）把掩码平移。于是 leader(v=0) 的 A 掩码落在 {0,4,8,12}，peer(v=1) 的落在 {1,5,9,13}。也就是说 leader 只在 leader 之间广播、peer 只在 peer 之间广播，两组数据绝不混。这是必须的：leader 存的是上半（M 0:128 或 N 0:128），peer 存的是下半，把 leader 的广播给 peer 就错了。

### peer 位与屏障路由

2SM 的 TMA 里有一个容易忽略的小动作。张量字节数这样算：

```cpp
int tma_transaction_bytes = size<0>(cluster_layout_vmnk) * sizeof(make_tensor_like(tAsA))    // 2 * 16384
                          + size<0>(cluster_layout_vmnk) * sizeof(make_tensor_like(tBsB));   // 2 * 16384 = 65536
```

size<0>(cluster)=2 是 V，所以期望字节数是单 CTA 的 2 倍（A 32768 + B 32768 = 65536）。为什么 leader 的 barrier 要收两路字节？答案在底层 PTX。cp.async.bulk.tensor...cta_group::2...multicast 里，mbarrier 地址会先和 Sm100MmaPeerBitMask = 0xFEFFFFFF 相与：

```cpp
uint32_t smem_int_mbar = cast_smem_ptr_to_uint(mbar_ptr) & Sm100MmaPeerBitMask; // 清 bit24
```

SMEM 地址编码里 bit24 标记「这是 peer CTA 的 SMEM」。清掉后，peer 发起的那条 TMA 的完成字节也会记到 leader（偶 CTA）的 barrier 上。所以 leader 的 tma_barrier 会同时被 leader 自己的 TMA 和 peer 的 TMA 两路填充，期望字节数自然要乘 2。数据本身仍分别落到各 CTA 自己的 SMEM，因为 smem_ptr 没有被动过，只有 barrier 地址被清了 peer 位。

正因为完成字节都汇到 leader，代码里只有 leader 设、也只有 leader 等 tma_barrier：

```cpp
if (elect_one_cta) {
  cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes);
}
```

而 A、B 的 copy 没有被 elect_one_cta 包住，leader 和 peer 都发。

### 屏障的参与者计数

```cpp
int num_mcast_participants = size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1; // 2 + 4 - 1 = 5
cute::initialize_barrier(shared_storage.mma_barrier, num_mcast_participants);
cute::initialize_barrier(shared_storage.tma_barrier, 1);
```

mma_barrier 保护「MMA 读完 A/B SMEM 前不许被覆盖」，到达数是同一 M 行的 2 个加同一 N 列的 4 个、再减自己重复算的一次，即 M+N-1=5。这和 03 的 4+4-1=7 是同一套去重公式，只是 04 的 M 模式是 2、N 模式是 4。tma_barrier 仍是单线程到达。初始化后 cluster_sync() 等全部 CTA 就绪。

## Mainloop

```cpp
for (int k_tile = 0; k_tile < size<3>(tCgA); ++k_tile) {
  if (elect_one_warp && elect_one_thr) {
    if (elect_one_cta) {
      cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes);
    }
    copy(tma_atom_A.with(shared_storage.tma_barrier, tma_mcast_mask_a), tAgA(_,k_tile), tAsA);
    copy(tma_atom_B.with(shared_storage.tma_barrier, tma_mcast_mask_b), tBgB(_,k_tile), tBsB);
  }

  if (elect_one_cta) {
    cute::wait_barrier(shared_storage.tma_barrier, tma_barrier_phase_bit);
    tma_barrier_phase_bit ^= 1;
    if (elect_one_warp) {
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc);
        tiled_mma.accumulate_ = UMMA::ScaleOut::One;
      }
      cutlass::arch::umma_arrive_multicast_2x1SM(&shared_storage.mma_barrier, mma_mcast_mask_c);
    }
  }
  cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
  mma_barrier_phase_bit ^= 1;
}
```

### 谁发 TMA 谁发 MMA

一个 K-tile 里 TMA 由单线程发起，leader 和 peer 都发，各自搬自己那 128 行（或列）的半份。但 MMA 只有 leader 进：elect_one_cta 是 v==0，peer CTA 直接跳过整个计算块。gemm 内部走 tcgen05.mma.cta_group::2.kind::f16，同样由 elect_one_sync 选一个线程发，硬件跨两 CTA 的 SMEM 读操作数拼成完整的 A、B。

MMA 读的是两个 CTA 的 SMEM，所以两个 CTA 都不能在读完前覆盖自己的 SMEM，因此 wait_barrier(mma_barrier) 放在 elect_one_cta 之外，全部 CTA 都等。count=5 保证每个 CTA 收齐 5 次到达才翻相。

### umma_arrive_multicast_2x1SM

MMA 完成通知用的是 umma_arrive_multicast_2x1SM（cutlass/arch/barrier.h）：

```cpp
if (cute::elect_one_sync()) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one"
               ".shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(bar_intptr), "h"(cta_mask));
}
```

对比 01 的 umma_arrive（cta_group::1 单播）、03 的 umma_arrive_multicast（cta_group::1 多播），04 是 cta_group::2 加多播。语义是：MMA 真正算完后，非阻塞地在掩码 0x333f 覆盖的每个 CTA 的 mma_barrier 上 arrive 一次。掩码取 (V∪M) ∪ (V∪N)，正好覆盖「A 或 B 在本 CTA 的」所有 CTA，让它们在 SMEM 被覆写前都收到通知。完成跟踪必须和 MMA 用同一个 cta_group，否则异步流水线对不上。

## Epilogue

所有 K 块算完后，epilogue 和 02/03 一样：make_tmem_copy 建 tiled copy，把 TMEM 累加器经 tcgen05.ld（SM100_TMEM_LOAD_32dp32b1x）搬回寄存器，读 C、做 `alpha*acc + beta*C`、写回 D。每个 CTA 各自把属于自己的 128×256 结果写回 GMEM。收尾仍是先 __syncthreads() 等 warp 读完 TMEM，再由当初申请的同一 warp 先 release_allocation_lock()（tcgen05.relinquish_alloc_permit.cta_group::2）放弃分配许可、再 free()（tcgen05.dealloc.cta_group::2）归还，用的是成对版本。

## 多播不是必需的

回过头看，2SM 对数据只有一个硬性要求：MMA 执行前，leader 的 SMEM 里有 A 的上半和 B 的上半，peer 的 SMEM 里有下半。至于怎么把数据放进去，硬件不管。所以多播只是省 GMEM 带宽的优化：同一份 A 被 4 个 N-CTA 共享时，一次读、硬件扇出，省下重复读。完全可以用各 CTA 独立、非多播的 TMA 自己加载，甚至用普通 copy，数据对了就行，代价只是多读几遍 GMEM。

真正必需的是这几样：tcgen05.mma.cta_group::2（这就是 2SM 本身）、tcgen05.commit.cta_group::2（完成跟踪要和 MMA 同 group）、Allocator2Sm（累加器跨 pair，必须成对分配）、以及 A/B 按 M/N 分半放进两个 CTA 的 SMEM（这是 2SM 的固定数据布局）。.cta_group::2 的 TMA 和多播都不在必需之列：前者只影响 barrier 信号发给谁，后者只影响带宽，都不影响正确性。本教程把 2SM 和多播绑在一起写，是省带宽的设计选择，不是硬性约束。

## 小结

04_mma_tma_2sm_sm100.cu 在 03 的基础上把 MMA 单元从一个 CTA 升级成一对 peer CTA。所有新增复杂度都来自 cluster 布局最前面那个 V=2：traits 里 A 按 M 分半、B 按 N 分半、C 按 M 分半保留完整 N，于是每 CTA 的 A 和 B 都只有 128×64；MMA 用 cta_group::2 且只由 leader 发，M 翻倍到 256；TMEM 用 Allocator2Sm 成对分配；TMA 换成 2SM 多播版本，清掉 mbar 地址的 peer 位让 peer 的完成字节也记到 leader，末尾用 umma_arrive_multicast_2x1SM 多播宣告完成。而每个 CTA 的本地形状——128 行、TMEM lane 步长 65536、SMEM 128×64——和 01/03 完全一样，变的只是两个 CTA 合伙拼出一条更大的 MMA 这层组织关系。
