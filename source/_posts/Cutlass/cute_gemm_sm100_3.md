---
title: CuTe 学习笔记（十七）SM100 GEMM (3) 2-SM UMMA
date: 2026-12-16 18:00:00
tags: [CUTLASS, CuTe, SM100]
categories: [CuTe]
description: 本文分析 CUTLASS 教程 04_mma_tma_2sm_sm100.cu，主要使用 tcgen05.mma 2SM 指令计算矩阵乘，介绍了 peer CTA、cluster 布局里的 V 维度、每 CTA 的 A/B 按 M/N 分半、成对分配 TMEM、2SM 多播 TMA 的 peer 位清除与屏障路由，以及 umma_arrive_multicast_2x1SM 的完成通知。
published: true
render:
  math: mathjax
---

本文基于 CUTLASS 官方教程 [04_mma_tma_2sm_sm100.cu](https://github.com/NVIDIA/cutlass/blob/v4.5.0/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu)，它计算 $D = \beta C + \alpha A \times B$，其中 $A$、$B$ 是 FP16 的 K-major 矩阵，$C$、$D$ 是 FP32 的 N-major 矩阵。

上一篇 03_mma_tma_multicast_sm100.cu 把多个 CTA 组成 cluster，用 TMA 多播让同一行、同一列的 CTA 共享 A、B，但每个 CTA 仍是各自独立算一条 tcgen05.mma。这一版把 MMA 的最小单元从「一个 CTA」升级成「一对相邻 CTA（peer CTA）」。一条 2SM 指令只由这对里的 leader CTA 发出，却会同时读取两个 CTA 各自的 SMEM，算出一个 M=256 的输出。

两者的具体差异如下：

| 维度 | 03（单SM+多播TMA） | 04（2SM MMA + 2SM 多播TMA） |
| :--- | :--- | :--- |
| MMA 指令 | `tcgen05.mma.cta_group::1.kind::f16` | `tcgen05.mma.cta_group::2.kind::f16` |
| 一条 MMA 的 M×N | 128×N | 256×N |
| 谁发 MMA | 每 CTA 自己发 | 只有 leader CTA（v=0）发；peer 不发 |
| TMEM 分配 | `Allocator1Sm`（`tcgen05.alloc.cta_group::1`）  | `Allocator2Sm`（`tcgen05.alloc.cta_group::2`） |
| TMA 指令 | `...multicast::cluster`（cta_group::1） | `...cta_group::2...multicast::cluster` |
| TMA 谁发 | 全部 CTA  | 全部 CTA（含 peer），但只发本 CTA 的 M 半边 |
| barrier tx 计数 | 单 CTA 的字节数 | 要乘 V(=2)：两条 peer 的 TMA 都记到 leader 的 barrier |
| MMA 完成通知 | `umma_arrive_multicast` | `umma_arrive_multicast_2x1SM`（`cta_group::2` + 多播） |
| cluster_layout_vmnk |  `((_1),_4,_4,_1)` | `((_2),_2,_4,_1):((_1),_2,_4,_0)` 多了最前面的 V=2 模式 |



## 2SM MMA 与 peer CTA

tcgen05.mma 有两种发起粒度。cta_group::1 由当前 CTA 的一个线程发起，只用自己的 SMEM 和 TMEM。

cta_group::2 则由一对 CTA 协作发起：这一对里只有一个 CTA 真正执行指令，它叫 leader CTA，另一个叫 peer CTA。指令读操作数时，会从 leader 和 peer 各自的 SMEM 里取同一偏移处的片段，拼成完整的 A(256×K)、B(256×K)，算出的 C(256×256) 累加结果也一分为二，leader 那份落在 leader 的 TMEM，peer 那份落在 peer 的 TMEM。

本例用的是 SM100_MMA_F16BF16_2x1SM_SS<TypeA, TypeB, TypeC, 256, 256, K-major, K-major>，即 256×256×16 的 FP16×FP16→FP32。

它的 traits（cute/atom/mma_traits_sm100.hpp）如下：

```cpp
using ThrID   = Layout<_2>;                                                  // 一条指令横跨 2 个 CTA
using ALayout = Layout<Shape<_2,Shape<Int<M/2>,Int<K>>>, Stride<Int<M/2>,Stride<_1,Int<M>>>>; // A 按 M 分半
using BLayout = Layout<Shape<_2,Shape<Int<N/2>,Int<K>>>, Stride<Int<N/2>,Stride<_1,Int<N>>>>; // B 按 N 分半
using CLayout = Layout<Shape<_2,Shape<Int<M/2>,Int<N>>>, Stride<Int<M/2>,Stride<_1,Int<M>>>>; // C 按 M 分半、N 满
```

第一维 _2 就是 leader/peer 两个 CTA。A 沿 M 各存一半、B 沿 N 各存一半、C 沿 M 各存一半但保留完整 N。对照 1SM 的 SM100_MMA_F16BF16_SS，第一维是 _1，什么都不分。这个 ThrID = _2 会被 TiledMMA 抬成布局最前面的 V 维度，04 的所有特殊处理都从这个 V=2 出来。

## Host 侧代码

Host 的代码和 03 基本一样：选指令、推划分形状、铺 swizzle、建 TMA 描述符、算 grid。改动集中在 2SM。

### make_tiled_mma

这里把 make_tiled_mma 的原子换成 2x1SM 版本，M、N 都取 256：

```cpp
TiledMMA tiled_mma = make_tiled_mma(SM100_MMA_F16BF16_2x1SM_SS<TypeA, TypeB, TypeC,
                                                               256, 256,
                                                               UMMA::Major::K, UMMA::Major::K>{});
```

打印结果：

```cpp
MMA_Atom
  ThrID:      _2:_1                       // ← 原子横跨 2 个 CTA（这是 2SM 的标志）
  Shape_MNK:  (_256,_256,_16)             // M=256 = 两个 CTA 各 128 拼起来
  LayoutA_TV: (_2,(_128,_16)):(_128,(_1,_256))
  LayoutB_TV: (_2,(_128,_16)):(_128,(_1,_256))
  LayoutC_TV: (_2,(_128,_256)):(_128,(_1,_256))
```

打印出来 ThrID: _2:_1、Shape_MNK: (_256,_256,_16)，A/B/C 的 TV 布局第一维都是 _2，说明这条原子横跨两个 CTA。

看 LayoutA_TV：(_2,(_128,_16)):(_128,...)， thread 维是 _2，stride = 128。含义：第 0 个 CTA 拿 A 的第 0-127 行，第 1 个 CTA 拿第 128-255 行。这就是 2SM 的 A 端切分（B 同理按 N 切 128/128，C 按 M 切 128/128）。


### mma_tiler

tiler 的推导和 01/03 写法一致，但语义不同：

```cpp
auto bM = tile_size<0>(tiled_mma);             // 256，整对 2SM 的 M，不是每 CTA 的
auto bN = tile_size<1>(tiled_mma);             // 256
auto bK = tile_size<2>(tiled_mma) * Int<4>{};  // 16 * 4 = 64
auto mma_tiler = make_shape(bM, bN, bK);       // (256, 256, 64)
```

SM90 用 cta_tiler 给单个 CTA 切问题，SM100 用 mma_tiler 给 MMA 切问题，再由 MMA 的分区逻辑切到 CTA。所以这里的 bM=256 是整对 2SM 的 M-tile，每个 CTA 实际只有 128 行。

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

对比 SM90 的 make_tma_atom_A(copy_op, gtensor, slayout, cta_tiler, cluster_size)：SM100 版必须多传 tiled_mma 和 cluster_layout_vmnk，因为要先按 V（2SM 对）把 tile 切成每 CTA 的 128 行，再决定多播。

参数含义逐条：
- SM100_TMA_2SM_LOAD_MULTICAST：对应 PTX cp.async.bulk.tensor.Nd.cta_group::2....multicast::cluster（2SM TMA + 多播）。
- mA：(M,K) 全局张量。
- sA_layout：SMEM 布局（含 swizzle），决定 box 的形状与连续性。
- mma_tiler：(256,256,64)，A 只用其 (M,K)=(256,64) 两维。
- tiled_mma：含 ThrID=_2，make_tma_copy_atom 内部借 mma.thrfrg_A(g_tile) 把 256 行分到 2 个 CTA。
- cluster_layout_vmnk：((_2),_2,_4,_1)，其中 N 模式大小=4 决定 A 的多播数（沿 N 广播）。

内部实现见 cute/atom/copy_traits_sm100_tma.hpp:729 make_tma_atom_A_sm100：核心是

```cpp
auto num_multicast = size<2>(cluster_shape);   // A 沿 N 多播 → 取 N=4（<0,1,2,3> 中的 mode2）
return detail::make_tma_copy_atom<TmaType>(copy_op, gtensor, slayout, num_multicast, cta_v_tile);
```

其中 cta_v_tile = layout<1>(mma.thrfrg_A(g_tile))(...) 已经带上了 V=2 的切分。

打印结果：

```cpp
tma_atom_A:  ThrID: _2:_1   ValLayoutSrc: (_2,_8192):(_8192,_1)   ValueType: 16b
...
tAgA: ArithTuple o (((_64,_128),_1),4):(((_1@0,_1@1),_0),_64@0)   // 每次 TMA 源 box = (K=64, M=128)
tAsA: ((_8192,_1))                                               // 每 CTA 目标 = 8192 half = 128×64
tBgB: ArithTuple o (((_64,_128),_1),4):(((_1@0,_1@1),_0),_64@0)   // B 同样 (K=64, N=128)
tBsB: ((_8192,_1))
```

tma_atom_A.ValLayoutSrc = (_2,_8192) 里的 _2 就是 2SM 的 2 个 CTA：一个 SM100_TMA_2SM_LOAD_MULTICAST「原子」在语义上覆盖 2 个 CTA、共 2×8192 个 half（正好等于整条 256×64 的 A 半边集合）。

这里有个和 03 不同的细节：03 的 A-TMA box 被「多播数 4」除了，变成 1/4；而 04 的 box 是 (K=64, M=128)（= 每个 CTA 的完整半边），并没有被 N=4 除。原因是 2SM 原子把 N 维 4 个 CTA 当成「广播组」，每个广播组内的「数据本身」就是一个 CTA 的 128 行；4 个 N-CTA 收到的是同一份 128 行（它们 M 相同！）。真正被 V=2 拆开的是「leader 半 / peer 半」。所以 04 每个 CTA 各发一条 TMA、发的是自己那半边，再沿 N 广播。


### cluster_layout_vmnk

```cpp
Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                          make_tile(typename TiledMMA::AtomThrID{}));
// 实机: ((_2),_2,_4,_1):((_1),_2,_4,_0)
auto mma_coord_vmnk = make_coord(blockIdx.x % size<0>(cluster_layout_vmnk), // V: peer 编号
                                 blockIdx.x / size<0>(cluster_layout_vmnk), // M
                                 blockIdx.y,                                // N
                                 _);                                        // K
```

实机 cluster 是 (4,4,1)，cluster_layout_vmnk = ((_2),_2,_4,_1)。

- cluster 的 x 维（4）= V×M = 2×2：blockIdx.x % 2 是 V（peer 0/1），blockIdx.x/2 是 M（0/1）
- cluster 的 y 维（4）= N（0..3）
- 共 16 个 CTA 组成一个 cluster，恰好覆盖整个 512×1024 问题

cta_mma = tiled_mma.get_slice(mma_v)（源码 213）用 V 坐标取切片：peer 0 和 peer 1 拿到不同的 A/B/C 分区（各 128 行）。


dimBlock 仍是 128 线程。dimGrid 在 cluster 粒度上取整再换回 CTA 数：

```cpp
dim3 dimCluster(4, 4, 1);
dim3 dimGrid(size(ceil_div(Gemm_M, bM * size<1>(cluster_layout_vmnk))) * dimCluster.x,   // 512/(256*2)*4 = 4
             size(ceil_div(Gemm_N, bN * size<2>(cluster_layout_vmnk))) * dimCluster.y);   // 1024/(256*4)*4 = 4
```

bM × size<1>(cluster) = 256 × 2 = 512 正好是整个问题的 M，M 方向只要一个 cluster；bN × size<2>(cluster) = 256 × 4 = 1024 正好是整个问题的 N，N 方向也只要一个 cluster。于是 dimGrid 为 (4,4)，共 16 个 CTA，刚好组成一个 cluster 覆盖整个 512×1024 问题。启动仍交给 cutlass::launch_kernel_on_cluster。

## Device 端代码

prologue 前半段和 03 一样：切 gmem 切片、拿 ThrMMA 切片、建 tCrA/tCrB/tCtAcc。区别在于在坐标拆分、TMEM 分配和 TMA 分区。

### cluster 坐标

下面的代码会把 blockIdx 转换成 (V, M, N, K) 坐标：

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

v=0 和 v=1 拿到不同的 A/B/C 分区，各是 128 行或 128 列。cluster 视角的 gA 是 M=256，partition 到 CTA 视角就变成 128。

### 分配 TMEM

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

对应的 PTX 指令是：

```cpp
tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [dst_ptr], num_columns;
```

这里用的是 tcgen05.alloc.cta_group::2。和 1SM 版唯一的区别就是 cta_group::2，一对 CTA 必须提供完全相同的 dst_ptr、由同一逻辑 warp 一起发，硬件成对分配。

alloc 之后两 CTA 各得一份 TMEM 基址。每 CTA 的累加器仍是 ((_128,_256)):((_65536,_1))，即 128 lane × 256 列，lane 步长 65536 和 01 一样，因为每个 CTA 依旧占满自己的 128 lane，只是「256 行 M」被拆成两份。

### TMA 与多播掩码

2SM 时底层使用的 TMA PTX 指令如下：

```cpp
uint32_t smem_int_mbar = cast_smem_ptr_to_uint(mbar_ptr) & Sm100MmaPeerBitMask; // 0xFEFFFFFF
uint32_t smem_int_ptr  = cast_smem_ptr_to_uint(smem_ptr);
asm volatile(
  "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global."
  "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
  " [%0], [%1, {%4, %5}], [%2], %3, %6;"   // dst, [tmap,{c0,c1}], [mbar], mask, cachehint
  :: "r"(smem_int_ptr), "l"(desc), "r"(smem_int_mbar), "h"(multicast_mask),
     "r"(crd0), "r"(crd1), "l"(cache_hint));
```

和 cta_group::1 的差别：

- 多了 .cta_group::2：2SM 版 TMA。
- smem_int_mbar & 0xFEFFFFFF（Sm100MmaPeerBitMask = 0xFEFFFFFF，即清掉 bit24）。

源码注释（copy_sm100_tma.hpp:165）：

> "Executed by both CTAs. Set peer bit to 0 so that the transaction bytes will update CTA0's barrier."

也就是说：SMEM 地址编码里 bit24 标记「这是 peer CTA 的 SMEM」。清掉后，peer 发起的那条 TMA 的完成字节也会记到 leader（CTA0）的 barrier 上。于是 leader 的 tma_barrier会同时被「leader 的 TMA」和「peer 的 TMA」两路填充——这正是下面里 tx 字节要乘 V=2 的原因。数据本身仍分别落到各 CTA 自己的 SMEM。


在代码中会先算出本 CTA 在 cluster 内的坐标，再沿 N 给 A 分区、沿 M 给 B 分区，并生成三张掩码：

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

代码中 CTA0 的掩码结果如下：

```
tma_mcast_mask_a: 1111      // 0x1111 = bit{0,4,8,12}
tma_mcast_mask_b: 5         // 0x5    = bit{0,2}
mma_mcast_mask_c: 333f      // 0x333f = bit{0,1,2,3,4,5,8,9,12,13}
```

create_tma_multicast_mask 把传入坐标的指定维替换成全范围、固定其它维，算出会命中哪些 cluster CTA，组成 16 位掩码，第 i 位对应 rank i。

用 rank = v + 2m + 4n 解释本示例 rank 0（v=0, m=0, n=0）算出的三张掩码：

- A 沿 N（<2>）进行 multicast，CTA0 需要广播到 CTA4，CTA8，CTA12上，所以固定 v=0、m=0，放开 n=0..3，rank = {0,4,8,12}，mask 0x1111。A 依赖 (M,K)，同一 M 行、不同 N 的 CTA 共享 A，所以沿 N 广播给 4 个 CTA。
- B 沿 M（<1>）进行 multicast，因为是 2SM，所以 CTA0 广播到 CTA2 上，CTA1 广播到 CTA3 上，所以固定 v=0、n=0，放开 m=0..1，rank = {0,2}，mask 0x5。B 依赖 (N,K)，同一 N、不同 M 的 CTA 共享 B，所以沿 M 广播给 2 个 CTA。
- C 的 mma 掩码需要所有有数据依赖的 CTA。CTA0 在 N 维度上需要 0,4,8,12 和 1,5,9,13，在 M 维度上需要 0,1,2,3。也就是沿 V+M（<0,1>）与沿 V+N（<0,2>）取并集，mask 0x333f，用于 MMA 完成后的 commit 通知。

关键在于 V 位被单独处理：create_tma_multicast_mask 在投影掉目标模式后，末尾会按 elected_cta（含 V）把掩码平移。于是 leader(v=0) 的 A 掩码落在 {0,4,8,12}，peer(v=1) 的落在 {1,5,9,13}。也就是说 leader 只在 leader 之间广播、peer 只在 peer 之间广播。


下面是在 2SM 的 TMA 里每个 CTA 需要传输的数据。

```cpp
int tma_transaction_bytes = size<0>(cluster_layout_vmnk) * sizeof(make_tensor_like(tAsA))    // 2 * 16384
                          + size<0>(cluster_layout_vmnk) * sizeof(make_tensor_like(tBsB));   // 2 * 16384 = 65536
```

size<0>(cluster)=2 是 V，所以期望字节数是单 CTA 的 2 倍（A 32768 + B 32768 = 65536）。

正如前面所说，leader 的 barrier 要接收两个 CTA 的数据量。在 cp.async.bulk.tensor...cta_group::2...multicast 里，mbarrier 地址会先和 Sm100MmaPeerBitMask = 0xFEFFFFFF 相与：

```cpp
uint32_t smem_int_mbar = cast_smem_ptr_to_uint(mbar_ptr) & Sm100MmaPeerBitMask; // 清 bit24
```

SMEM 地址编码里 bit24 标记「这是 peer CTA 的 SMEM」。清掉后，peer 发起的那条 TMA 的完成字节也会记到 leader（偶 CTA）的 barrier 上。所以 leader 的 tma_barrier 会同时被 leader 自己的 TMA 和 peer 的 TMA 两路填充。

正因为完成字节都汇到 leader，代码里只有 leader 设、也只有 leader 等 tma_barrier：

```cpp
if (elect_one_cta) {
  cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes);
}
```

下面是 barrier 的参与者计数

```cpp
int num_mcast_participants = size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1; // 2 + 4 - 1 = 5
cute::initialize_barrier(shared_storage.mma_barrier, num_mcast_participants);
cute::initialize_barrier(shared_storage.tma_barrier, 1);
```

mma_barrier 保护「MMA 读完 A/B SMEM 前不许被覆盖」，到达数是同一 M 行的 2 个加同一 N 列的 4 个、再减自己重复算的一次，即 M+N-1=5。tma_barrier 仍是单线程到达。初始化后 cluster_sync() 等全部 CTA 就绪。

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

一个 K-tile 里 TMA 由单线程发起，leader 和 peer 都发，各自搬自己那 128 行（或列）的半份。但 MMA 只有 leader 进：elect_one_cta 是 v==0，peer CTA 直接跳过整个计算块。

gemm 内部走 tcgen05.mma.cta_group::2.kind::f16，同样由 elect_one_sync 选一个线程发，硬件跨两 CTA 的 SMEM 读操作数拼成完整的 A、B。

MMA 读的是两个 CTA 的 SMEM，所以两个 CTA 都不能在读完前覆盖自己的 SMEM，因此 wait_barrier(mma_barrier) 放在 elect_one_cta 之外，全部 CTA 都等。count=5 保证每个 CTA 收齐 5 次到达才翻相。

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

所有 K 块算完后，epilogue 和 02/03 一样：make_tmem_copy 建 tiled copy，把 TMEM 累加器经 tcgen05.ld（SM100_TMEM_LOAD_32dp32b1x）搬回寄存器，读 C、做 `alpha*acc + beta*C`、写回 D。每个 CTA 各自把属于自己的 128×256 结果写回 GMEM。收尾仍是先 __syncthreads() 等 warp 读完 TMEM，再由当初申请的同一 warp 先 release_allocation_lock()（tcgen05.relinquish_alloc_permit.cta_group::2）放弃分配许可、再 free()（tcgen05.dealloc.cta_group::2）归还。


## 总结

04_mma_tma_2sm_sm100.cu 在 03 的基础上把 MMA 单元从一个 CTA 升级成一对 peer CTA。所有新增复杂度都来自 cluster 布局最前面那个 V=2：traits 里 A 按 M 分半、B 按 N 分半、C 按 M 分半保留完整 N，于是每 CTA 的 A 和 B 都只有 128×64；MMA 用 cta_group::2 且只由 leader 发，M 翻倍到 256；TMEM 用 Allocator2Sm 成对分配；TMA 换成 2SM 多播版本，清掉 mbar 地址的 peer 位让 peer 的完成字节也记到 leader，末尾用 umma_arrive_multicast_2x1SM 多播通知完成。而每个 CTA 的本地形状——128 行、TMEM lane 步长 65536、SMEM 128×64——和 01/03 完全一样，变的只是两个 CTA 合伙拼出一条更大的 MMA 这层组织关系。

回过头看，2SM 对数据只有一个硬性要求：MMA 执行前，leader 的 SMEM 里有 A 的上半和 B 的上半，peer 的 SMEM 里有下半，怎么把数据搬进去无所谓。可以用 multicast TMA（省跨 CTA 的重复读）；可以各 CTA 用自己的非多播 TMA 从 GMEM 独立加载；甚至可以用 cp.async / 普通 ld.global+st.shared。所以 multicast 只是省 GMEM 带宽的优化，不是必须要和 2SM 一起使用。

真正必需的是这几样：tcgen05.mma.cta_group::2（这就是 2SM 本身）、tcgen05.commit.cta_group::2（完成跟踪要和 MMA 同 group）、Allocator2Sm（累加器跨 pair，必须成对分配）、以及 A/B 按 M/N 分半放进两个 CTA 的 SMEM（这是 2SM 的固定数据布局）。.cta_group::2 的 TMA 和多播都不在必需之列：前者只影响 barrier 信号发给谁，后者只影响带宽，都不影响正确性。
