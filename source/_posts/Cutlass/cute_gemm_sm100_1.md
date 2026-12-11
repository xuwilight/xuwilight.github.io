---
title: CuTe 学习笔记（十五）SM100 GEMM (1) TMA + UMMA
date: 2026-12-04 18:00:00
tags: [CUTLASS, CuTe, SM100]
categories: [CuTe]
description: 分析 CUTLASS 教程 02_mma_tma_sm100.cu，用 TMA 把 搬运数据，用单线程发射的 tcgen05.mma 把累加结果写入 TMEM，再由 tcgen05.ld 读回寄存器完成 epilogue，并详解 make_tiled_mma、tile_to_mma_shape、SMEM 与 TMEM 描述符以及 TmemAllocator 的封装。
published: true
render:
  math: mathjax
---

本文基于 CUTLASS 官方教程 [02_mma_tma_sm100.cu](https://github.com/NVIDIA/cutlass/blob/v4.7.0/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu)，它计算 $D = \beta C + \alpha A \times B$，其中 $A$、$B$ 是 FP16 的 K-major 矩阵，$C$、$D$ 是 FP32 的 N-major 矩阵。

相比 01_mma_sm100.cu（用 cooperative_copy 把数据搬进 smem），这一版改用 TMA 搬运，其余计算流程一致。

## SM100 硬件特性

Blackwell（SM100）上引入了一些新的硬件特性，主要是 tcgen05.mma（UMMA）和 Tensor Memory（TMEM）。

### 第五代 Tensor Core 指令 tcgen05.mma（UMMA）

SM100 的 tcgen05.mma 只需要单个线程就能发射一条 Tensor Core 指令，吞吐量相比 wgmma 可提升 2x–4x。此外，tcgen05.mma 还支持单 SM 模式（1SM / cta_group::1）与双 SM 协作模式（2SM / cta_group::2），即由 Cluster 内相邻的两个 CTA 协同完成一次更大规模的计算。具体的 PTX 指令如下所示。

```cpp
fma(uint64_t const& desc_a, uint64_t const& desc_b,
    uint32_t const& tmem_c, uint32_t const& scaleC, uint64_t const& idescE)
{
  if (cute::elect_one_sync()) {
    uint32_t mask[4] = {0, 0, 0, 0};
    asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %6, %7, %8}, p; \n\t"
      "}\n"
      :
      : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(uint32_t(idescE>>32)), "r"(scaleC),
        "r"(mask[0]), "r"(mask[1]), "r"(mask[2]), "r"(mask[3]));
  }
}
```

elect_one_sync() 保证只有一个线程真正发指令，其余线程跳过。

指令的三个输入分别是：累加器在 TMEM 中的地址 %0、A 的 SMEM 描述符 %1、B 的 SMEM 描述符 %2、指令描述符 %3（取 idescE 的高 32 位），以及末尾的谓词 p。

谓词 p 由 scaleC 决定，`setp.ne.b32 p, %4, 0` 在 scaleC 非零时把 p 置真。p 为真表示“读入原有累加器”，即执行 `D = A*B + D`；为假表示“忽略原有累加器”，直接 D = A*B。


### Tensor Memory (TMEM)

在 Ampere 和 Hopper 上，MMA 的累加器就放在线程寄存器里，寄存器压力很大。Blackwell 在 SM 内单独开辟了一块片上存储 Tensor Memory（TMEM），tcgen05.mma 可以把累加结果直接写进去，从而释放通用寄存器。

TMEM 的逻辑结构是 128 条 Datapath 通路（DP，相当于行）乘 512 列（COL），每个单元 32 位。TMEM 不像寄存器那样由编译器静态分配，而是需要通过 Warp 级 PTX 指令 tcgen05.alloc 和 tcgen05.dealloc 在运行时显式申请和释放。

访问约束来自它的分块方式：一个 Warpgroup 的 4 个 Warp 各只能访问自己那 32 条 DP，Warp 0 看 DP 0–31，Warp 1 看 32–63，依此类推。计算完成后必须用 tcgen05.ld 把数据从 TMEM 显式搬回寄存器，才能做 epilogue。

TMEM 的地址编码如下，include/cute/pointer.hpp 里的 tmem_ptr 用一个 32 位整数同时编码两个维度：

```cpp
// TMEM "Address" with active mask 0x007F.01FF
// The upper 16 bits, the 0x007F portion, refers to the 128  DP lanes
// The lower 16 bits, the 0x01FF portion, refers to the 512 COL lanes
union {
  uint32_t addr_;
  struct {
    uint16_t col_;
    uint8_t  dp_;
    uint8_t  idx_;
  };
};
```

高 16 位的低 7 位是 DP 行号，低 16 位的低 9 位是 COL 列号。所以行加 1 相当于地址加 $2^{16} = 65536$，列加 1 就是地址加 1。后面会看到，CuTe 把累加器张量的行 stride 直接写成 65536。

### 数据流

这一版 GEMM 的路径是：

$$\text{GMEM }(A, B) \xrightarrow{\text{TMA}} \text{SMEM} \xrightarrow{\text{tcgen05.mma}} \text{TMEM }(\text{Acc}) \xrightarrow{tcgen05.ld} \text{RMEM} \xrightarrow{\alpha,\beta \text{ 混合}} \text{GMEM }(D)$$

TMA 负责把 gmem 搬运到 smem，tcgen05.mma 从 smem 读 A、B 并累加进 tm，tcgen05.ld 把累加结果搬回寄存器，寄存器里做完 `alpha*Acc + beta*C` 再写回 gmem。


## Host 端代码

代码位于 02_mma_tma_sm100.cu 的 gemm_host_f16xf16_f32_f32_tnt，第 377–560 行。

### make_tiled_mma 选 UMMA 指令

选指令这一步在 Host 端由一行 make_tiled_mma 完成：

```cpp
TiledMMA tiled_mma = make_tiled_mma(SM100_MMA_F16BF16_SS<TypeA, TypeB, TypeC,
                                                         128, 256,
                                                         UMMA::Major::K, UMMA::Major::K>{});
```

SM100_MMA_F16BF16_SS 是包含 UMMA 指令的结构体。

tileshape 的大小可以从原子尺寸推出：

```cpp
auto bM = tile_size<0>(tiled_mma);             // 128
auto bN = tile_size<1>(tiled_mma);             // 256
auto bK = tile_size<2>(tiled_mma) * Int<4>{};  // 16 * 4 = 64
auto mma_tiler = make_shape(bM, bN, bK);       // (128, 256, 64)
```

M 和 N 方向直接用原子的 128 和 256，各只做一次 MMA；K 方向把原子的 16 乘 4，凑成 64，意味着一个 K tile 里连续发 4 条 tcgen05.mma 累加。


```cpp
auto mma_shape_A = partition_shape_A(tiled_mma, make_shape(size<0>(mma_tiler), size<2>(mma_tiler)));
auto mma_shape_B = partition_shape_B(tiled_mma, make_shape(size<1>(mma_tiler), size<2>(mma_tiler)));
// mma_shape_A:  ((_128,_16),_1,_4)
// mma_shape_B:  ((_256,_16),_1,_4)
```

partition_shape_A 的实现（mma_atom.hpp 第 587–598 行）是：用一个 dummy 布局，调 mma.thrfrg_A 做线程-值划分，切掉线程维，返回剩下的形状。结果是三维 (MmaAtomShape, NumMma_M, NumMma_K)。第一维恰好等于一条指令的操作数形状 (M,K) = (128,16)，第二维是 M 方向重复的指令数（这里 1），第三维是 K 方向重复的指令数（64 除以 16 等于 4）。这个形状是 UMMA 描述符的要求，每条指令一个描述符，描述符迭代器就在第三维上步进。

拿到后划分形状后，用 tile_to_mma_shape 铺出带 swizzle 的 smem 布局：

```cpp
auto sA_layout = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<TypeA>{}, mma_shape_A);
// sA_layout:  Sw<3,4,3> o smem_ptr o ((_128,_16),_1,_4):((_64,_1),_0,_16)
```

这里与 sm90 的 tile_to_shape 基本类似。

### 创建 TMA 描述符并启动内核

主机端再用 make_tma_atom 把 gmem 张量、smem 目标布局和单次搬运的 tile 绑成硬件 TMA 描述符：

```cpp
Copy_Atom tma_atom_A = make_tma_atom(
  SM90_TMA_LOAD{},        // TMA 加载
  mA,                     // 源 gmem 张量
  sA_layout,              // 目标 smem 布局
  select<0,2>(mma_tiler)  // 一次搬运的 MK tile
);
Tensor mA_tma = tma_atom_A.get_tma_tensor(shape(mA));
```

select<0,2>(mma_tiler) 取 (128, 64)，即 TMA 一次搬一个完整的 A tile 进 smem。get_tma_tensor 返回一个基于算术坐标的虚拟张量，供 TMA 按坐标寻址。B 同理，tile 取 (256, 64)。

启动前设置 dimBlock(128)。主循环里 TMA 只要一个线程，UMMA 只要一个 Warp，但 epilogue 读 TMEM 的 128 条 DP 需要 4 个 Warp 协作，所以线程块仍是 128 个线程。最后用 cutlass::launch_kernel_on_cluster 启动，参数里带上 tiled_mma、mma_tiler、cluster 形状和两个 TMA atom。

## Device 端代码

代码位于 gemm_device 的前半段，第 153–294 行。

设备端先把 blockIdx 按 cluster 的 CTA 布局拆成 (V, M, N, K) 坐标：

```cpp
Layout cluster_layout_vmnk = tiled_divide(make_layout(cluster_shape),
                                          make_tile(typename TiledMMA::AtomThrID{}));
auto mma_coord_vmnk = make_coord(blockIdx.x % size<0>(cluster_layout_vmnk), // Peer CTA 坐标
                                 blockIdx.x / size<0>(cluster_layout_vmnk), // MMA-M 坐标
                                 blockIdx.y,                                // MMA-N 坐标
                                 _);                                        // 保留所有 K 块
auto mma_coord = select<1,2,3>(mma_coord_vmnk);
```

第一维 V 是 Peer CTA 坐标，单 SM 下恒为 0，但它保留下来是为了让同一套代码无缝扩到双 SM 模式。接着用 local_tile 配合投影参数拿到本 tile 在 gmem 中的切片：

```cpp
Tensor gA = local_tile(mA, mma_tiler, mma_coord, Step<_1, X,_1>{}); // (_128,_64,4)
Tensor gB = local_tile(mB, mma_tiler, mma_coord, Step< X,_1,_1>{}); // (_256,_64,4)
Tensor gC = local_tile(mC, mma_tiler, mma_coord, Step<_1,_1, X>{}); // (_128,_256)
Tensor gD = local_tile(mD, mma_tiler, mma_coord, Step<_1,_1, X>{}); // (_128,_256)
```

Step 里的 X 表示该维不参与窗口划分。A、B 的 K 维保留成第三模式，长度是 Gemm_K / bK = 256 / 64 = 4，这就是主循环的迭代次数。

取到 Peer CTA 的切片后，用 partition_A/B/C 把 gmem 张量按 MMA 视角切分，再生成操作数：

```cpp
ThrMMA cta_mma = tiled_mma.get_slice(get<0>(mma_coord_vmnk));
Tensor tCgA = cta_mma.partition_A(gA);   // ((_128,_16),_1,_4,4)
Tensor tCgB = cta_mma.partition_B(gB);   // ((_256,_16),_1,_4,4)
Tensor tCgC = cta_mma.partition_C(gC);   // ((_128,_256),_1,_1)
Tensor tCrA = cta_mma.make_fragment_A(tCsA); // UMMA::DescriptorIterator o (_1,_1,_4):(_0,_0,_2)
Tensor tCrB = cta_mma.make_fragment_B(tCsB); // UMMA::DescriptorIterator o (_1,_1,_4):(_0,_0,_2)
```

get_slice 传的是 Peer CTA 坐标，获取每个 CTA 需要处理的 tile 范围。

tCsA 是 smem 上的实际张量，来自 shared_storage.tensor_sA()，形状是 ((_128,_16),_1,_4)。

make_fragment_A 的实现在 mma_atom.hpp 第 145–169 行：当 FrgTypeA 可解引用时（UMMA::smem_desc 就是描述符迭代器，可解引用），它直接 `make_tensor<FrgTypeA>(atensor)`，把整个 smem 张量转发过去，不分配任何寄存器。

`MakeTensor<UMMA::smem_desc<Major>>` 的定制实现（mma_traits_sm100.hpp 第 362–373 行）：

```cpp
return make_tensor(UMMA::DescriptorIterator{UMMA::make_umma_desc<MajorMode>(tensor<0>(smem_tensor))},
                   replace<0>(recast<uint128_t const>(smem_tensor).layout(), Layout<_1,_0>{}));
```

首先会取 tensor<0>(smem_tensor)，也就是单条指令的那个 (128,16) 子块，交给 make_umma_desc 构建一个 SmemDescriptor，再包进 DescriptorIterator。然后把描述符张量的布局定成“第一维收成单值、其余维沿用 recast 到 uint128 后的布局”，于是得到 (_1,_1,_4):(_0,_0,_2)。其中第三维 stride _2 是 uint128 单位，表示每推进一个 K 子块，描述符首地址前进 2 个 uint128 即 32 字节，正好是 16 个 half 元素。

所以 tCrA 和 tCrB 里装的是指向 smem 的硬件描述符，形状第三维上的 4 个位置对应 4 条指令各自的描述符。

### make_fragment_C

make_fragment_C 返回的是放在 TMEM 里的累加器张量视图：

```cpp
Tensor tCtAcc = cta_mma.make_fragment_C(tCgC);
// tCtAcc: tmem_[32b](TMEM_ADDR) o ((_128,_256),_1,_1):((_65536,_1),_0,_0)
```

make_fragment_C 的实现只有一句 `return make_tensor<FrgTypeC>(shape(ctensor));`（mma_atom.hpp 第 129–143 行），注意它只取了输入的形状，布局完全不看输入。

FrgTypeC 是 UMMA::tmem_frg_1sm<c_type>，make_tensor 遇到这个类型会调它的静态 make 方法（mma_traits_sm100.hpp 第 475–578 行）：

```cpp
using COL_ADDR = C<sizeof_bits<StorageType>::value / sizeof_bits<ValueType>::value>;
Layout tmem_restride = Layout<Shape <               _128,   _16384>,
                              Stride<TMEM::DP<ValueType>, COL_ADDR>>{};
...
Layout tmem_atom = Layout<Shape <_128,Int<N_MMA>>, Stride<  _1,     _128>>{};  // M_MMA == 128
Layout tmem_logical_layout = tiled_product(tmem_atom, make_layout(take<1,R>(tmem_shape)));
return make_tensor(make_tmem_ptr<ValueType>(), composition(tmem_restride, tmem_logical_layout));
```

对 M=128 的情形，tmem_atom 是 (128, N) 的行主布局，DP 步进 1、列步进 128，描述的是虚拟的 TMEM 坐标。tmem_restride 再把它映射到真实的 TMEM 地址编码上：`TMEM::DP<float>` 等于 shiftl(1<<16, OffsetShift)，float 的 OffsetShift 是 log2(32/32) = 0，所以 DP 的地址 stride 就是 $2^{16} = 65536$；COL_ADDR 对 float 是 32 除以 32 等于 1。复合之后，行方向 stride 65536、列方向 stride 1，正好就是 tCtAcc 打印出来的 (_65536,_1)。这正是把前面讲的“高 16 位是 DP、低 16 位是 COL”的地址编码原样写进了布局。

`make_tmem_ptr<ValueType>()` 造出的 tmem_ptr 初始地址是空的，所以此刻 tCtAcc 只有布局、没有真实地址，要等 TmemAllocator 分配完 TMEM 后才把基地址赋给它。真正的 UMMA 描述符在 make_fragment_A 和 make_fragment_B 造出的 tCrA、tCrB 里；make_fragment_C 负责的是累加器的位置和形状。

### TmemAllocator 的分配与释放

TMEM 不能静态分配，要运行时申请。代码用 cute::TMEM::Allocator1Sm：

```cpp
using TmemAllocator = cute::TMEM::Allocator1Sm;
TmemAllocator tmem_allocator{};
if (elect_one_warp) {
  tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &shared_storage.tmem_base_ptr);
}
__syncthreads();
tCtAcc.data() = shared_storage.tmem_base_ptr;
```

Allocator1Sm 的三条方法各自对应一条 PTX（tmem_allocator_sm100.hpp 第 75–111 行）：

```cpp
// allocate
"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
// free
"tcgen05.dealloc.cta_group::1.sync.aligned.b32  %0, %1;"
// release_allocation_lock
"tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
```

allocate 的第二个操作数 %1 是要申请的列数，[%0] 是一块共享内存地址，指令会把硬件分配的 TMEM 基地址写进这块共享内存。代码传入的是 &shared_storage.tmem_base_ptr，申请列数是 Sm100TmemCapacityColumns = 512，即一次性申请整块 TMEM。指令返回后 __syncthreads()，所有线程从这个共享内存读出基地址，赋给 tCtAcc.data()，累加器张量就绑定了真实位置。

这里有几条约束：必须是单个完全活跃的 Warp 来发（不能只让一个线程进分支），alloc 和 dealloc 必须是同一个 Warp，任意时刻不能有两个 Warp 并发申请。这些约束写在 Allocator1Sm 的注释里。release_allocation_lock 对应 tcgen05.relinquish_alloc_permit，它的作用是放弃“分配许可”，让后续调度到同一 SM 上的 CTA 有机会申请 TMEM；如果不主动放弃，别的 CTA 可能一直卡在分配上。

### TMA 分区与屏障初始化

主循环要用 TMA 一次搬整个 tile，所以先用 tma_partition 把 smem 和 gmem 张量整理成 TMA 视角：

```cpp
auto [tAgA, tAsA] = tma_partition(tma_atom_A, Int<0>{}, Layout<_1>{},
                                  group_modes<0,3>(tCsA), group_modes<0,3>(tCgA));
// tAsA: ((_8192,_1)):((_1,_0))
// tAgA: (((_64,_128),_1),4):(((_1@0,_1@1),_0),_64@0)
```

Int<0> 和 Layout<_1> 表示不做 TMA 多播（单播）。group_modes<0,3> 把 smem 张量的 (MmaA, NumMma_M, NumMma_K) 合并成一个大模式，让一次 copy 搬运整个 128x64 tile，对应 tAsA 的 8192 个元素（128 乘 64）。tAgA 的最后一维 4 就是 Tiles_K，主循环按它逐块取。随后算每次 TMA 传输的总字节数，由单线程初始化两个屏障：mma_barrier 的到达计数为 1 个 CTA，tma_barrier 的到达计数为 1 个线程，相位初始为 0。

## Mainloop

代码位于第 296–337 行。这一版面向入门，没有多级流水线，是同步的“搬一块、算一块”。

进入循环前把累加模式设为清零：

```cpp
tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;

for (int k_tile = 0; k_tile < size<3>(tCgA); ++k_tile)
{
  if (elect_one_warp && elect_one_thr) {
    cute::set_barrier_transaction_bytes(shared_storage.tma_barrier, tma_transaction_bytes);
    copy(tma_atom_A.with(shared_storage.tma_barrier), tAgA(_,k_tile), tAsA);
    copy(tma_atom_B.with(shared_storage.tma_barrier), tBgB(_,k_tile), tBsB);
  }
  cute::wait_barrier(shared_storage.tma_barrier, tma_barrier_phase_bit);
  tma_barrier_phase_bit ^= 1;

  if (elect_one_warp) {
    for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
      gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc);
      tiled_mma.accumulate_ = UMMA::ScaleOut::One;
    }
    cutlass::arch::umma_arrive(&shared_storage.mma_barrier);
  }
  cute::wait_barrier(shared_storage.mma_barrier, mma_barrier_phase_bit);
  mma_barrier_phase_bit ^= 1;
}
```

ScaleOut::Zero 只对进入循环前的第一条指令生效。它让第一条 tcgen05.mma 用 `A*B` 直接覆盖 TMEM，省去手动清零；

第一条发完立刻切回 ScaleOut::One，之后所有 k_block 和 k_tile 都是 Acc += A*B。accumulate_ 是 tiled_mma 的成员，设置一次后对后续所有 gemm 调用生效。TMA 加载由单个线程发起，设置好 transaction bytes 后两张 tile 共用 tma_barrier 等待。

### gemm

代码中通过 `gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCtAcc)` 在 k_block 维度上计算每一个 UMMA。

这个 gemm 会调用封装好的下面的 gemm 代码。

```cpp
// Dispatch [1]: (V) x (V) => (V)
gemm(MMA_Atom<MMA> const& mma, Tensor<TD,DLayout>& D, Tensor<TA,ALayout> const& A,
     Tensor<TB,BLayout> const& B, Tensor<TC,CLayout> const& C)
{
  mma.call(D, A, B, C);
}
```

mma.call 在 mma_atom.hpp 第 88–105 行，转调 mma_unpack(static_cast<Traits const&>(*this), D, A, B, C)。mma_unpack 在 MMA_Traits<SM100_MMA_F16BF16_SS> 里（mma_traits_sm100.hpp 第 1119–1144 行）：

```cpp
uint64_t desc_a = A[0];
uint64_t desc_b = B[0];
uint32_t tmem_c = raw_pointer_cast(D.data());
uint64_t idesc = UMMA::make_runtime_instr_desc<>(traits.idesc_);
SM100_MMA_F16BF16_SS<...>::fma(desc_a, desc_b, tmem_c, uint32_t(traits.accumulate_), idesc);
```

A[0] 对 DescriptorIterator 解引用，返回的就是前面构建的 64 位 SmemDescriptor；raw_pointer_cast(D.data()) 取出 tmem_ptr 里编码好的 32 位地址；traits.idesc_ 是 make_tiled_mma 那一步构造的指令描述符，经 make_runtime_instr_desc 塞进 idescE 高 32 位。最后调用 fma，进入前面那段 tcgen05.mma 内联 PTX。


k_block 每加一，`tCrA(_,_,k_block)` 就取描述符张量第三维的下一个元素。这一步的偏移由 DescriptorIterator::operator+ 完成（mma_traits_sm100.hpp 第 331–338 行）：

```cpp
template <class Index>
CUTE_HOST_DEVICE constexpr
DescriptorIterator operator+(Index const& offset) const
{
  return { desc_ + uint64_t(offset)};
}
```

它把偏移直接加到 64 位描述符上。由于 start_address_ 占的是最低的 [0,14) 位，只要不溢出，加一个偏移就等于给 start_address_ 加上同样的值，而 start_address_ 的单位是 16 字节。tCrA 第三维 stride 是 _2，所以每推进一个 K 子块，描述符首地址加 2，即 32 字节，正好是 16 个 half 元素，对应一条 tcgen05.mma 的 K=16。于是 4 个 k_block 分别指向 smem 中 K 方向的 4 个子块。

这套“切换指令时改描述符首地址”的思路和 wgmma 一致：两者都把起始地址编码在描述符的低位，按 K 步进时对描述符做加法。区别在编码细节。SM90 的 GMMA 描述符和 SM100 的 SmemDescriptor 位段布局不同（SM100 多了 version_、layout_type_、lbo_mode_，LBO 和 SBO 都以 16 字节为单位），CuTe 因此为 SM100 单独提供了 UMMA::DescriptorIterator。它的 operator+ 仍然是拿 64 位整数直接相加，靠的是 start_address 在低位这一巧合来实现低成本的地址推进。累加器本身不随 K 块变化，变的一直是描述符里的地址，tCtAcc 始终指向同一块 TMEM。

### umma_arrive

tcgen05.mma 是异步的，Warp 0 发完 4 条指令不代表 Tensor Core 已经读完 smem。umma_arrive 把硬件异步队列和 mma_barrier 绑定：

```cpp
void umma_arrive(uint64_t const* smem_ptr) {
  uint32_t bar_intptr = cute::cast_smem_ptr_to_uint(smem_ptr);
  if (cute::elect_one_sync()) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
      : : "r"(bar_intptr) : "memory");
  }
}
```

tcgen05.commit 登记一个“等待此前所有 tcgen05 指令完成”的提交点，完成后向 mma_barrier 发到达信号。所有线程随后 wait_barrier 等这个信号，才能放行下一轮 TMA 去覆盖 smem。没有这一步，下一轮 TMA 可能在 Tensor Core 还没读完时就改写 smem。

## Epilogue

代码位于第 339–369 行。所有 K 块算完，FP32 累加结果都在 TMEM 里，需要读回寄存器与 C 混合后写回 D。

从 TMEM 读数据要构造一个 tiled copy：

```cpp
TiledCopy tiled_t2r_copy = make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{}, tCtAcc);
ThrCopy   thr_t2r_copy   = tiled_t2r_copy.get_slice(threadIdx.x);
```

SM100_TMEM_LOAD_32dp32b1x 对应的 PTX 是 `tcgen05.ld.sync.aligned.32x32b.x1.b32`，含义是 32 条 Datapath、每次 32 位、重复 1 次，每个线程从自己负责的 DP 读一个 32 位字。make_tmem_copy 的实现（copy_traits_sm100.hpp 第 288–303 行）据此定出线程布局：

```cpp
auto atom_t_layout = Layout<Shape<_32,_4>, Stride<_0, decltype(Int<32>{} * TMEM::DP<T>{})>>{};
auto atom_v_layout = coalesce(upcast<sizeof_bits<T>::value>(typename Traits::ValID{}));
return make_cotiled_copy(atom, make_layout(atom_t_layout, atom_v_layout), tmem.layout());
```

atom_t_layout 是 (32, 4)，4 个 Warp 各占一份，Warp 之间步进 `32 * TMEM::DP<T>`，也就是让每个 Warp 跳到自己的 32 条 DP 子分区起点（Warp 0 管 DP 0–31，Warp 1 管 32–63，依此类推）。32 个线程在 Warp 内的 stride 是 0，因为它们共享同一列的同一段 32 条 DP，靠 tcgen05.ld 的硬件行为分配到各自 lane。

有了 copy 之后，用同一套线程划分去切 gmem 的 C、D 和 TMEM 的 Acc：

```cpp
Tensor tDgC = thr_t2r_copy.partition_D(tCgC);
Tensor tDrC = make_fragment_like(tDgC);
copy(tDgC, tDrC);                                  // C: GMEM -> RMEM

Tensor tDtAcc = thr_t2r_copy.partition_S(tCtAcc);
Tensor tDgD   = thr_t2r_copy.partition_D(tCgD);
using AccType = typename decltype(tCtAcc)::value_type;
Tensor tDrAcc = make_tensor<AccType>(shape(tDgD));
copy(tiled_t2r_copy, tDtAcc, tDrAcc);              // Acc: TMEM -> RMEM

axpby(alpha, tDrAcc, beta, tDrC);                  // tDrC = alpha*Acc + beta*C
copy(tDrC, tDgD);                                  // RMEM -> GMEM
```

这里用 thr_t2r_copy.partition_D 去切 gmem 的 C 和 D。tiled_t2r_copy 同时掌握了源端（TMEM，用 partition_S）和目的端（寄存器或矩阵坐标，用 partition_D）的线程映射。用同一套 partition_D 去切 tCgC 和 tCgD，就能保证每个线程从 gmem 读的 C 元素、写回的 D 元素，与它通过 tcgen05.ld 从 TMEM 拿到的 tDrAcc 元素在矩阵坐标上一一对应。

### 释放 TMEM

最后先同步、再释放：

```cpp
__syncthreads();
if (elect_one_warp) {
  tmem_allocator.release_allocation_lock();
  tmem_allocator.free(shared_storage.tmem_base_ptr, TmemAllocator::Sm100TmemCapacityColumns);
}
```

__syncthreads() 确保 4 个 Warp 都把数据从 TMEM 读完；然后由当初申请的同一个 Warp 先 relinquish_alloc_permit 放弃分配许可，再 tcgen05.dealloc 归还整块 TMEM（申请了 512 列就归还 512 列）。申请和释放必须是同一个 Warp。

## 总结

02_mma_tma_sm100.cu 展示了 Blackwell GEMM 实现方式：指令层用单线程发射的 tcgen05.mma 取代 128 线程协同的 wgmma，存储层用显式管理生命周期的 TMEM 承接累加器，epilogue 用 tcgen05.ld 搬回寄存器。