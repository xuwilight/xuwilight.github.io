---
title: CuTe 学习笔记（十六）SM100 GEMM (2) TMA Multicast
date: 2026-12-10 18:00:00
tags: [CUTLASS, CuTe, SM100]
categories: [Cutlass 学习笔记, CuTe]
description: 分析 CUTLASS 教程 03_mma_tma_multicast_sm100.cu，把多个 CTA 组成 thread block cluster，用 TMA 多播让同一 M 行的 CTA 各搬一份 A 的 1/4 再互相广播拼成整块，并详解 cluster_layout_vmnk、tma_partition 的分区、多播掩码的位含义、屏障参与者计数以及 umma_arrive_multicast 的封装。
published: true
render:
  math: mathjax
---

本文基于 CUTLASS 官方教程 [03_mma_tma_multicast_sm100.cu](https://github.com/NVIDIA/cutlass/blob/v4.7.0/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu)，它计算 $D = \beta C + \alpha A \times B$，其中 $A$、$B$ 是 FP16 的 K-major 矩阵，$C$、$D$ 是 FP32 的 N-major 矩阵。

在上一篇 02_mma_tma_sm100.cu 中，每个 CTA 各自用 TMA 搬自己那份 A、B。这一版则把多个 CTA 组成一个 thread block cluster，用 TMA 多播让同一 M 行的 CTA 共享同一份 A、同一 N 列的 CTA 共享同一份 B。UMMA 的调用方式、TMEM 累加器、epilogue 的写法都与 02 一致，改动集中在 cluster 的组织、TMA 多播的分区和随之而来的同步语义上。

## cluster 与 TMA 多播（multicast）

把一个 GEMM 按 M、N 方向切成 tile 分给各个 CTA 后，CTA (m, n) 需要第 m 行块对应的 A tile 和第 n 列块对应的 B tile。在一个 4(M)×4(N) 的 cluster 里，同一行 m 的 4 个 CTA 需要的 A tile 完全相同，同一列 n 的 4 个 CTA 需要的 B tile 完全相同。

如果沿用 02 的写法，每个 CTA 都各自从 gmem 把同一份 A 搬进自己的 smem，同一块 A 就被重复读了 4 遍，既浪费 gmem 带宽，也加重 L2 压力。TMA 多播解决的正是这件事：让同一组的 CTA 协作，把一整块数据从 gmem 只读一遍，再由硬件分发到组内每个 CTA 的 smem。

本示例的 cluster 是 4(M)×4(N)×1(K) 共 16 个 CTA，每个 CTA 独立算一个 128×256 的 MMA tile，布局如下。

```
        N →   CTA n=0   n=1   n=2   n=3
  M      ┌───────┬───────┬───────┬───────┐
  ↓ m=0  │  A00  │  A00  │  A00  │  A00  │   ← A(m=0) 沿整行 N 广播
         ├───────┼───────┼───────┼───────┤
    m=1  │  A10  │  A10  │  A10  │  A10  │
         ├───────┼───────┼───────┼───────┤
    m=2  │  A20  │  A20  │  A20  │  A20  │
         ├───────┼───────┼───────┼───────┤
    m=3  │  A30  │  A30  │  A30  │  A30  │
         └───────┴───────┴───────┴───────┘
         B(n) 沿整列 M 广播
```

A 沿 N 方向广播，B 沿 M 方向广播。这一版的整条数据流仍是 02 的那条：GMEM 经 TMA 进 SMEM，tcgen05.mma 从 SMEM 读 A、B 累加进 TMEM，tcgen05.ld 把累加结果搬回寄存器，混合 $\alpha, \beta$ 后写回 GMEM。多播只是把来源那一端的 TMA 换成了带广播的版本。

### cluster_shape

cluster 的形状在 Host 端定义为：

```cpp
auto cluster_shape = make_shape(Int<4>{}, Int<4>{}, Int<1>{});   // (ClusterM, ClusterN, ClusterK)
dim3 dimCluster(size<0>(cluster_shape),  // 4
                size<1>(cluster_shape),  // 4
                size<2>(cluster_shape)); // 1
```

它表示一个 thread block cluster 里有 4×4×1 = 16 个 CTA，按 (M=4, N=4, K=1) 的网格排布。cluster 是调度和协作单元，cluster 内的 CTA 通过 .shared::cluster 地址空间可以互访对方的 smem，这也是 TMA 多播和跨 CTA 屏障能够工作的基础。

cluster 在 PTX 层面有一个 8 CTA 的 portable 上限，超过 8 需要显式开启 non-portable cluster size。本示例用了 16，cutlass::launch_kernel_on_cluster 内部会调用 cudaFuncSetAttribute(kernel_function, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) 打开这个属性。GPU 的 SM 总数不被 16 整除（B200 是 148）不影响正确性，只影响调度时最后一波 cluster 的 SM 利用率，多出来的几个 SM 空转。

### cluster_layout_vmnk 与 V 维度

设备端和 Host 端都先把这个 (ClusterM, ClusterN, ClusterK) 形状改写成 (V, M, N, K) 四维布局：

```cpp
Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                          make_tile(typename TiledMMA::AtomThrID{}));
// cluster_layout_vmnk: ((_1),_4,_4,_1):((_0),_1,_4,_0)
```

tiled_divide 用 AtomThrID 这个 tile 去切分 cluster 的线性编号布局，切出的第一个维度 V 就是“每个 MMA 协作单元需要几个 CTA”。单 SM 的 SM100_MMA_F16BF16_SS 里 AtomThrID = Layout<_1>，所以本示例 V 大小为 1、stride 为 0，剩下 M、N、K 三维就是 cluster 在各方向上的 CTA 网格。打印出来的 ((_1),_4,_4,_1):((_0),_1,_4,_0) 里，M 方向 stride 是 1、N 方向 stride 是 4，说明 cluster 内 CTA 的线性排名（block_rank_in_cluster）按 M 最内、N 次之的方式排布，即 rank = M + 4·N。

V 这一维是为 2-SM 模式预留的。tcgen05.mma 有两种发起粒度，cta_group::1 由当前 CTA 单个线程发起，cta_group::2 由一对 CTA 协同发起。1SM 下 V=1，一个 CTA 就是完整的协作单元；到了 04 示例的 2-SM，V=2，两个相邻 CTA 组成一对，cluster 布局里就多出这一维。写成 (V, M, N, K) 让同一套代码能无缝扩到 2-SM。

## Host 端代码

Host 端的主体和 02 一样：make_tiled_mma 选指令、partition_shape 推划分形状、tile_to_mma_shape 铺 swizzle 布局。这些都不变，改动在两处，一是创建带多播的 TMA 描述符，二是 grid 与 cluster 的尺寸换算。

### 创建多播 TMA 描述符

02 用的是单播的 SM90_TMA_LOAD，这一版换成 SM90_TMA_LOAD_MULTICAST，并额外告诉它沿哪个方向广播、广播宽度是多少：

```cpp
Copy_Atom tma_atom_A = make_tma_atom(
    SM90_TMA_LOAD_MULTICAST{},       // 多播版 TMA
    mA,                              // 源 gmem 张量
    sA_layout,                       // 目标 smem 布局
    select<0,2>(mma_tiler),          // 一次搬运的 MK tile
    size<2>(cluster_layout_vmnk)     // 沿 N 方向的 CTA 数 = 4（A 广播宽度）
);
```

最后一个参数 size<2>(cluster_layout_vmnk) 是 A 沿 N 方向的广播宽度，也就是同一 M 行有多少个 CTA 共享这份 A。B 用 SM90_TMA_LOAD_MULTICAST 和 size<1>(cluster_layout_vmnk)，沿 M 方向广播，宽度同样为 4。make_tma_atom 把这个宽度编进 TMA copy atom，让后面 tma_partition 知道一条 TMA 指令要覆盖多大的多播组。

在 cutlass 中，这个宽度会改变每条 TMA 实际搬运的 box 大小。make_tma_copy_desc 会把原本一个完整 tile 的 box 除以多播数：A 的 box 从 {64,128} 变成 {64,32}，即 128 行 / 4 = 32 行；B 的 box 从 {64,256} 变成 {64,64}。也就是说每个 CTA 每次只搬整块的 1/4，四份拼起来才是完整的 tile。

### grid 与 cluster 的尺寸

dimBlock 仍是 128 线程。dimGrid 要在 cluster 粒度上取整，再换算回 CTA 数：

```cpp
dim3 dimGrid(size(ceil_div(Gemm_M, bM * size<1>(cluster_layout_vmnk))) * dimCluster.x,
             size(ceil_div(Gemm_N, bN * size<2>(cluster_layout_vmnk))) * dimCluster.y);
```

以 M 方向为例，bM * size<1>(cluster_layout_vmnk) = 128 × 4 = 512 是一个 cluster 在 M 方向覆盖的行数。ceil_div(Gemm_M, 512) 是 M 方向需要多少个 cluster，必须按 cluster 整体向上取整，因为 cluster 是调度单元，不能只调度半个。再乘 dimCluster.x（=4）是把 cluster 个数换算回 CTA 数，因为 grid 的粒度是 block。用默认的 Gemm_M=512, Gemm_N=1024 验证，M、N 方向都恰好是一个 cluster，dimGrid 为 (4, 4)，共 16 个 CTA，正好组成一个 4×4 cluster。

启动时的参数里多带了 cluster_shape 和两个 TMA atom，最后仍由 cutlass::launch_kernel_on_cluster 完成。

## Device 端代码

设备端 prologue 的前半段和 02 完全一致，选指令、切 gmem 切片、建 tCrA/tCrB/tCtAcc、分配 TMEM 的代码都没有改。区别在于 blockIdx 的拆分方式和 TMA 的分区。

### cluster 坐标与 mma 坐标

首先把 cluster 的 CTA 布局在设备端再算一遍，然后把 blockIdx 翻译成 (V, M, N, K) 坐标：

```cpp
Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                          make_tile(typename TiledMMA::AtomThrID{}));
auto mma_coord_vmnk = make_coord(blockIdx.x % size<0>(cluster_layout_vmnk), // Peer CTA 坐标
                                 blockIdx.x / size<0>(cluster_layout_vmnk), // MMA-M 坐标
                                 blockIdx.y,                                // MMA-N 坐标
                                 _);                                        // 保留所有 K 块
auto mma_coord = select<1,2,3>(mma_coord_vmnk);
```

grid 的 x 维是线性编号，CuTe 约定 cluster 相关维度里 V 在最内、M 在其外，所以 blockIdx.x % size<0> 取出 V（peer）坐标，blockIdx.x / size<0> 取出 M 坐标；N 方向直接用 blockIdx.y；K 方向保留整条，由主循环遍历。单 SM 下 size<0> 为 1，取模恒为 0，取整除就等于 blockIdx.x 本身，于是 blockIdx.x 直接就是 M 坐标，blockIdx.y 直接就是 N 坐标，与前面 dimGrid 的排布严格对应。

有了 (M, N) 坐标，后面 local_tile 就能切出本 CTA 该算的那块 A、B、C、D。接着用 Peer CTA 坐标拿 ThrMMA 切片，和 02 一致：

```cpp
ThrMMA cta_mma = tiled_mma.get_slice(get<0>(mma_coord_vmnk));
```

### TMA 分区与多播掩码

多播的核心在 tma_partition 和掩码的构造。先算出本 CTA 在 cluster 内的 (V, M, N, K) 坐标：

```cpp
auto cta_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(int(cute::block_rank_in_cluster()));
```

它把 block_rank_in_cluster（本 CTA 在 cluster 内的线性排名）反查回四维坐标。有了它，就可以分别沿 N、M 方向做 TMA 分区，并生成三张掩码：

```cpp
// A 沿 N 方向分区
auto [tAgA, tAsA] = tma_partition(tma_atom_A,
                                  get<2>(cta_in_cluster_coord_vmnk),          // 本 CTA 在 N 维的坐标
                                  make_layout(size<2>(cluster_layout_vmnk)),  // 沿 N 的 CTA 布局
                                  group_modes<0,3>(tCsA), group_modes<0,3>(tCgA));

// B 沿 M 方向分区
auto [tBgB, tBsB] = tma_partition(tma_atom_B,
                                  get<1>(cta_in_cluster_coord_vmnk),          // 本 CTA 在 M 维的坐标
                                  make_layout(size<1>(cluster_layout_vmnk)),  // 沿 M 的 CTA 布局
                                  group_modes<0,3>(tCsB), group_modes<0,3>(tCgB));

uint16_t tma_mcast_mask_a = create_tma_multicast_mask<2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
uint16_t tma_mcast_mask_b = create_tma_multicast_mask<1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
uint16_t mma_mcast_mask_c = create_tma_multicast_mask<0,1>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk) |
                            create_tma_multicast_mask<0,2>(cluster_layout_vmnk, cta_in_cluster_coord_vmnk);
```

group_modes<0,3> 把 smem 和 gmem 张量的 (MmaA, NumMma_M, NumMma_K) 合并成一个大模式，让一次 copy 搬运整个 tile，这点和 02 一样。区别在于 tma_partition 多收了两个参数：本 CTA 在广播方向上的坐标，以及该方向的 CTA 布局。tma_partition 内部据此算出 multicast_offset，把源地址偏移到本 CTA 负责的那一段。因为 box 已经被 make_tma_copy_desc 除以了多播数，每个 CTA 偏移后拿到的就是整块的 1/4。

### 多播掩码的位含义

create_tma_multicast_mask 做的事情是：把传入坐标的第 Mode 维替换成全范围，固定其它维，算出会命中哪些 cluster CTA，组成一个 16 位掩码。位的位置对应 %cluster_ctarank，mask 第 i 位为 1，表示把数据也写进 rank 为 i 的那个 CTA 的同一 smem 偏移。

```
// Each CTA with the same m-coord will load a portion of A
// Each CTA with the same n-coord will load a portion of B
//   A multicast (m=1 这一行的 4 个 CTA 都参与, 各搬 1/4, 沿 N 广播)
//    0  1  2  3             0  1  2  3
// 0  -  -  -  -          0  -  -  X  -     ← X 表示"该行/列参与加载", 不是"只有它搬"
// 1  X  X  X  X          1  -  -  X  -
// 2  -  -  -  -          2  -  -  X  -
// 3  -  -  -  -          3  -  -  X  -
// tma_multicast_mask_A = 0x2222
// tma_multicast_mask_B = 0x0F00
```

用示例选的 CTA（cluster 内 M=1、N=2）验算，rank = M + 4·N：

- A 沿 N（<2>）：固定 M=1，放开 N=0..3，rank = 1 + 4×{0,1,2,3} = {1,5,9,13}，mask = 0x2222。
- B 沿 M（<1>）：固定 N=2，放开 M=0..3，rank = {0,1,2,3} + 4×2 = {8,9,10,11}，mask = 0x0F00。
- C 的 mma 掩码：沿 V+M（<0,1>）得到的同一 M 行，与沿 V+N（<0,2>）得到的同一 N 列取并集，单 SM 下就是 0x2222 | 0x0F00 = 0x2F22。

这些值和源码注释里的 tma_multicast_mask_A = 0x2222、tma_multicast_mask_B = 0x0F00、mma_multicast_mask_C = 0x2F22 一一对应。

### 数据搬运

Cutlass 采用的搬运方式是：同一 M 行的 4 个 CTA 都发 TMA，每个 CTA 每 k_tile 发一条、各搬 A 的 1/4，四条 multicast 互相广播，把四段拼到每个 CTA 的 smem，得到完整的 128 行。

代码上，发 TMA 的外层只有 if (elect_one_warp && elect_one_thr)，并没有按 cluster rank 过滤，所以 16 个 CTA 各自选一个线程发。create_tma_multicast_mask 里的 elected_cta 只是把掩码平移到全局 cluster rank 对齐，并不会挑一个 CTA 去发。每个 CTA 的 box 已是整块的 1/4，tma_partition 按它在广播方向的坐标偏移到对应的那一段，实测同一行 4 个 CTA 的 K 起点错开 32（0、32、64、96），各负责 32 行。

数据落到各 CTA 的 smem 后，完成信号怎么通知到每一个 CTA 是另一个要点。TMA multicast 指令的 mbarrier 操作数是 CTA-relative 偏移，multicast::cluster 会按掩码在每个目标 CTA 的同一 smem 偏移处对 mbarrier 做 complete-tx。所以每个 CTA 自己 set_barrier_transaction_bytes 设期望字节数、自己 wait_barrier 等自己的那份到齐即可。A、B 两条 TMA 都 arrive 到同一个 tma_barrier，所以期望字节数是两者之和：

```cpp
int tma_transaction_bytes = sizeof(make_tensor_like(tAsA))
                          + sizeof(make_tensor_like(tBsB));
```

另一种合法写法是 "rank0 搬整块、广播给其余 CTA"（DeepGEMM 就是这么做，tma_copy.cuh:78 的 if (block_rank_in_cluster()==0)）。选哪种是实现自由，PTX 不强制。

### mbarrier 初始化

这里因为 cluster 中 TMA 会搬运多个 CTA 的数据，为了避免一个 CTA 还没有算完另外一个 CTA 就搬运数据覆盖了，这里需要等所有有数据依赖的 CTA 同步。所以这里对于一个 CTA 的 mbarrier 就是横着 4 个加上竖着 4 个再减去一个。

```cpp
if (elect_one_warp && elect_one_thr) {
  int num_mcast_participants = size<1>(cluster_layout_vmnk) + size<2>(cluster_layout_vmnk) - 1;
  cute::initialize_barrier(shared_storage.mma_barrier, /* num_ctas */ num_mcast_participants);
  cute::initialize_barrier(shared_storage.tma_barrier, /* num_threads */ 1);
}
```

mma_barrier 的期望到达数是同一 M 行的 4 个加上同一 N 列的 4 个，再减去自己重复算的一次，即 4+4-1=7。tma_barrier 仍是单线程到达。这是本例从 02 的单 CTA 同步升级到 cluster 内多方同步的体现。初始化后调 cluster_sync() 等全部 16 个 CTA 都初始化完屏障，再进主循环。

## Mainloop

主循环结构和 02 相同，仍是搬一块、算一块的同步节奏，只是 TMA 换成了多播、MMA 完成用多播 commit。

进入循环前把累加模式设为清零：

```cpp
tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;

for (int k_tile = 0; k_tile < size<3>(tCgA); ++k_tile)
{
  if (elect_one_warp && elect_one_thr) {
    cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes);
    copy(tma_atom_A.with(shared_storage.tma_barrier, tma_mcast_mask_a), tAgA(_,k_tile), tAsA);
    copy(tma_atom_B.with(shared_storage.tma_barrier, tma_mcast_mask_b), tBgB(_,k_tile), tBsB);
  }
  cute::wait_barrier(shared_storage.tma_barrier, tma_barrier_phase_bit);
  tma_barrier_phase_bit ^= 1;

  if (elect_one_warp) {
    for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
      gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc);
      tiled_mma.accumulate_ = UMMA::ScaleOut::One;
    }
    cutlass::arch::umma_arrive_multicast(&shared_storage.mma_barrier, mma_mcast_mask_c);
  }
  cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
  mma_barrier_phase_bit ^= 1;
}
```

和 02 相比，两处 copy 的 .with(...) 多了第二个参数 tma_mcast_mask_a / tma_mcast_mask_b。这个掩码让每条 TMA 在把本 CTA 的 1/4 段写进自己 smem 的同时，也写进同组其它 CTA 的 smem。四个 CTA 各搬各的 1/4、各带掩码广播，拼起来每个 CTA 都拿到完整 tile。

### umma_arrive_multicast

MMA 完成侧不再用 02 的 umma_arrive，而是 umma_arrive_multicast：

```cpp
asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one"
             ".shared::cluster.multicast::cluster.b64 [%0], %1;"
             : : "r"(bar_intptr), "h"(cta_mask));
```

tcgen05.commit 登记“此前所有 tcgen05 指令完成”的提交点，多出来的 .multicast::cluster 限定符让完成信号同时打到掩码里所有 CTA 的 mma_barrier。这里每个 CTA 的 MMA 只读自己 smem 的 A、B，但为了让同一组的 CTA 在 A、B 被覆写前确认整体进度，用多播 commit 把完成信号广播到相关 CTA。对应地，每个 CTA 的 mma_barrier 期望收到 4+4-1=7 个到达，与自己以及同一行、同一列其它 CTA 发出的 commit 数量吻合。

## Epilogue

所有 K 块算完后，epilogue 与 02 完全相同：用 make_tmem_copy 建 tiled copy，把 TMEM 累加器经 tcgen05.ld 搬回寄存器，读 C、做 `alpha*Acc + beta*C`、写回 D。

```cpp
TiledCopy tiled_t2r_copy = make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{}, tCtAcc);
ThrCopy   thr_t2r_copy   = tiled_t2r_copy.get_slice(threadIdx.x);
// ... 切 tCgC、tCgD、tCtAcc，copy(...) 完成 TMEM -> RMEM -> GMEM
```

收尾也是先 __syncthreads() 等 4 个 Warp 都把 TMEM 读完，再由当初申请的同一个 Warp 先 release_allocation_lock 放弃分配许可，再 free 归还整块 TMEM。

## 小结

03_mma_tma_multicast_sm100.cu 在 02 的基础上引入了 cluster 和 TMA 多播。cluster_shape 把 4×4 个 CTA 组织成一个协作簇，cluster_layout_vmnk 用 (V, M, N, K) 把 cluster 参数化、并给双 SM 预留 V 维。

多播体现在三处：make_tma_atom 传入广播宽度，使每条 TMA 只搬整块的 1/4；create_tma_multicast_mask 生成按 rank 排列的 16 位掩码，让同组 CTA 互相广播拼成整块；mma_barrier 的到达数改为 M+N-1，并用 umma_arrive_multicast 把 MMA 完成信号广播到整组。UMMA 指令、TMEM 累加器、epilogue 都沿用 02 的写法，改动集中在数据来源的协作方式上。
