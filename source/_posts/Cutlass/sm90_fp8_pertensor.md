---
title: Cutlass 学习笔记（十三）SM90 FP8 per-tensor 算子
date: 2025-09-08 12:00:00
tags: [CUTLASS, FP8, GEMM, SM90]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 CUTLASS Sm90 FP8 GEMM 的 per-tensor 路线，从 float8 编码与 cvt.satfinite 量化讲到 sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp 的 mma、GmmaFP8Accumulation 的临时累加器与定期提升、两种 warp-specialized kernel 受 promote 的影响，以及 epilogue 的反量化与 amax 统计。
published: true
render:
  math: mathjax
---

SM90 的 FP8 GEMM 把一次矩阵乘拆成三段：A/B 以 E4M3 或 E5M2 量化存储，Tensor Core 用 WGMMA 完成 FP8 乘、FP32 累加，最后在 epilogue 把 scale 乘回去得到真实量级。per-tensor 是最简的一档，整个张量共用一个标量 scale，kernel 内部完全不碰 scale，只管把 FP8 乘积以可控的精度累加起来。相比半精度 GEMM，它多出来的全部机制，就是 GmmaFP8Accumulation 的临时累加器加定期提升。

per-tensor 的 mainloop 文件是 sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp。它的类型别名、smem 布局、producer 的 load、pipeline 推进都与半精度 warp-specialized mainloop 一致，那部分见 cooperative 那篇；本文只讲 FP8 特有的三处，Arguments 多出的提升间隔、can_implement 的对应校验、mma() 里的临时累加器与定期提升。blockwise 那一档单独成篇。

## 1. FP8 格式与 scaling 的必要性

### 1.1 E4M3 与 E5M2 的编码

FP8 只有 8 个比特，分两种编码（见 include/cutlass/float8.h:110-122）：

```
E4M3 :  7  |  6 5 4 3  |  2 1 0      sign | exponent(4) | mantissa(3)
E5M2 :  7  |  6 5 4 3 2 |  1 0       sign | exponent(5) | mantissa(2)
```

| 属性 | E4M3 | E5M2 |
|------|------|------|
| 指数位 | 4 | 5 |
| 尾数位 | 3 | 2 |
| 指数偏置 | 7 | 15 |
| 最大正常值 | 448 | 57344 |
| 是否支持 Inf | 几乎不支持（仅一个 NaN 编码） | 支持 Inf |
| 特点 | 精度高、范围小 | 范围大、精度低 |

E4M3 用 4 位指数换 3 位尾数，尾数多一位带来更高精度，代价是指数范围只有 ±8 上下，最大正常值才 448。E5M2 反过来，指数 5 位把范围撑到 57344，但尾数只剩 2 位，精度明显差。实际训练里前向激活、梯度常用 E4M3 求精度，少数动态范围极大的张量用 E5M2 求不溢出。CUTLASS 的 FP8 GEMM 两种都支持，example 里默认用 E4M3。

### 1.2 scaling 的范式

E4M3 的最大值才 448，而真实模型里张量的数值范围往往远超这个。如果直接把 FP32 数据截断成 FP8，大量数值会被饱和到 ±448，精度损失惨重。解决办法是 scaling：把一个 FP32 张量整体除以一个 scale factor，让它的数值范围压进 FP8 能表示的区间，存储 FP8；使用时再乘回 scale 还原量级。这就是 FP8 GEMM 的范式，真实值 = scale × fp8 存储值。

设 A、B 是 FP8 量化后的矩阵，二者对应的标量 scale 分别是 scale_a、scale_b，则真实的 GEMM 结果是

```
acc_real = (A * scale_a) @ (B * scale_b) = scale_a * scale_b * (A @ B)
```

其中 A @ B 由硬件 FP8 Tensor Core 完成、累加器是 FP32。scale 的应用可以放到累加之后，这正是 per-tensor 路线的做法：kernel 内部只算 A @ B，scale 在 epilogue 合并进 alpha。这样就避免了把 scale 预先吸收进 A/B 造成的精度损失和额外计算。

### 1.3 scale 粒度的折中

scale 的粒度决定了精度与开销的折中。per-tensor 是整个张量共用一个标量，最简单但精度最差；blockwise 把张量切成若干 128×128 子块、每块一个 scale，精度好得多但要额外存储和加载一个 scale 张量；per-row/groupwise 介于两者之间。本文讲的 per-tensor 是其中开销最小的一档，scale 是标量，主循环完全不感知它，全部留在 epilogue 处理。

## 2. FP8 数据类型与转换

### 2.1 float8_base 模板

include/cutlass/float8.h:124-156 定义了 `float8_base<T>` 模板基类，T 取 FloatEncoding::E4M3 或 E5M2。关键常量：

```cpp
// float8.h:124-156
static constexpr int FP8_NUM_EXPONENT_BITS = IS_E4M3 ? 4 : 5;
static constexpr int FP8_NUM_MANTISSA_BITS = IS_E4M3 ? 3 : 2;
static constexpr uint8_t  FP8_NAN = 0x7f;            // E4M3 唯一的 NaN 编码
static constexpr int FP8_MAX_EXPONENT  = IS_E4M3 ?  7 :  15;
static constexpr int FP8_MIN_EXPONENT  = IS_E4M3 ? -6 : -14;
static constexpr int FP8_EXPONENT_BIAS = IS_E4M3 ?  7 :  15;
static constexpr uint8_t  FP8_MAX_FLT = (IS_E4M3 ? 0x7e : 0x7b);
static constexpr uint32_t FP8_SAT_VAL_FP32 = 0x43800000;   // 256.0f，硬件饱和点

uint8_t storage;   // 底层就是一个字节
```

这些常量按 encoding 在编译期选定。FP8_MAX_FLT 是最大正常值的位模式，0x7e 对应 E4M3 的 448、0x7b 对应 E5M2 的 57344，量化时超范围的值就饱和到这里。FP8_SAT_VAL_FP32 是 256.0f 的 IEEE 位模式，后面讲硬件饱和会用到。float_e4m3_t 与 float_e5m2_t 就是 float8_base 的两个别名，整个类型只占 1 字节（storage 是一个 uint8_t）。

单个 FP8 只占 1 字节，但 TMA 搬运的最小对齐是 128 bit，所以实际使用中 A/B 的行宽必须按 16 个 FP8 元素对齐，example 里 AlignmentA = AlignmentB = 128/8 = 16 就是这个意思。

### 2.2 量化的软件实现

float8.h:222-308 的 convert_float_to_fp8 是软件版量化核心。它把输入的 FP32 拆成指数、尾数，逐情况处理：输入是 NaN 时输出 FP8_NAN；Inf 或超出最大指数时饱和到 FP8_MAX_FLT；落在正常范围时做 round-to-nearest-even，把尾数截断到 3 位（E4M3）或 2 位（E5M2）；数值过小时转成 subnormal；再小就舍入到 0。这套逻辑是纯软件的位运算，保证任何调用路径下的量化语义一致。

### 2.3 硬件 PTX 指令

在 SM90 且 CUDA 12.4+ 上，float_e4m3_t 的 from_float() 不会走上面那段软件路径，而是直接发 PTX 指令 cvt.rn.satfinite.e4m3x2.f32。这条指令一次吃两个 float、输出两个 FP8，带 round-to-nearest 和 satfinite 饱和。这就是 example 里看起来直接给 FP8 tensor 填随机 float 就能量化的原因：HostTensor<float_e4m3_t> 在写入 float 时隐式调用了 from_float()，后者落到这条 PTX 指令，输入输出都完成在一条指令里。软件版那条 convert_float_to_fp8 主要是给不支持该指令的设备或标量路径兜底。

### 2.4 反量化与 WGMMA 的隐式转换

反量化的 to_float() 走 convert_fp8_to_float，把 8 位扩展回 FP32：拆出符号、指数、尾数，按 encoding 还原成正常的 IEEE float。不过，在主循环这条路径上根本用不到它。WGMMA 的 FP8 指令（如 wgmma.mma_async.sync.aligned.m64n*k32.f32.e4m3.e4m3，见 cute/arch/mma_sm90_gmma.hpp）在硬件里就把 FP8 输入转成 FP32 参与乘加，kernel 内部不需要显式反量化 A/B，读出 smem 的 FP8 直接喂给指令即可。

## 3. per-tensor 与 blockwise 的路线分野

CUTLASS 的 SM90 FP8 GEMM 分两条技术路线，对应两个 mainloop 文件和两套 kernel schedule。per-tensor 的 scale_a、scale_b 是标量，builder 匹配到 MainloopSm90TmaGmmaWarpSpecializedFP8，走 sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp，scale 留到 epilogue 合并进 alpha。blockwise 的 scale 是张量，走 sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp，scale 在 mainloop 的累加器提升阶段跟着 block 一起乘进累加器。

| | per-tensor（本篇） | blockwise |
|---|---|---|
| scale 形态 | 标量 | 张量（每 128×128 一块） |
| Mainloop 文件 | ..._fp8.hpp | ..._fp8_blockwise_scaling.hpp |
| scale 应用位置 | epilogue（合并进 alpha） | mainloop 累加器提升阶段 |
| 关键机制 | GmmaFP8Accumulation（interval 默认 4） | GmmaFP8Accumulation + 每 block 的 scale_a×scale_b |

两条路线共享同一个 GmmaFP8Accumulation 机制（见 include/cutlass/gemm/collective/fp8_accumulation.hpp），scale 的来源和应用时机是它们唯一的分水岭。理解了 per-tensor 的"累加器写临时、定期提升"，blockwise 无非是在提升的那一步多乘一个张量 scale。

## 4. 临时累加器与定期提升的动机

WGMMA 的 FP8 指令把 FP8 乘积累加到 FP32 累加器。累加器本身是 FP32，但 Hopper 的 Tensor Core 在一条指令内部做多级累加时，用于对齐和舍入的尾数位有限。当 K 很大，一次 GEMM 要把成千上万个 FP8 乘积累加进同一个累加器，这种有限精度的舍入误差会随累加次数累积，最终低位逐渐失真。

CUTLASS 的做法是分块累加、定期提升：WGMMA 只写一块临时累加器，累加少数几次 MMA（默认 4 次）后，把这块小和加到主累加器 accum，临时累加器清零重来。这样每块临时累加器最多只吸收 4 次 MMA 的乘积，舍入误差被限制在小范围；主累加器用纯 FP32 加法累积这些"小批次"，精度可控。代价是每隔几次多一轮加法（promote_core）和一次清零（GMMA::ScaleOut::Zero）。

这套机制就是 per-tensor FP8 mainloop 相比半精度多出来的全部东西，也是下面代码的主线。先讲清它的动机，再看 mma() 里的临时累加器就顺理成章。

## 5. mainloop 与半精度版本的三处差异

sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp 共 587 行。它的类型别名、smem 布局与 SharedStorage、Params 与 to_underlying_arguments、常量与 transaction bytes、prefetch、producer 的 load_init/load/load_tail、mma 开头的 sA/sB 视图与 tiled_mma 分区，都与半精度 warp-specialized mainloop 完全相同，这些内容见 cooperative 那篇。FP8 特有的只有三处：include 里多出的 fp8_accumulation.hpp、Arguments 多出的 mma_promotion_interval 字段及其 can_implement 校验、mma() 内部的临时累加器机制。前者只是一行 include（:36），把 GmmaFP8Accumulation 引进来，下面重点看后两处。

### 5.1 Arguments 多出的 mma_promotion_interval

```cpp
// :162-168
struct Arguments {
  ElementA const* ptr_A;
  StrideA dA;
  ElementB const* ptr_B;
  StrideB dB;
  uint32_t mma_promotion_interval = 4;
};
```

相比普通半精度 mainloop 的 Arguments（只有 ptr_A/dA/ptr_B/dB），FP8 版在末尾加了 mma_promotion_interval，默认 4。它的含义是每发多少次 MMA 把临时累加器到主累加器提升一次，是 FP8 数值稳定性的总开关。用户一般不手动设，4 是兼顾精度与吞吐的默认值。这个字段随后被原样带进设备端的 Params，再由 mma() 传给 GmmaFP8Accumulation 的构造函数。

### 5.2 can_implement 的 promotion interval 检查

```cpp
// :238-259（节选 promotion 部分）
constexpr int tma_alignment_bits = 128;
constexpr int min_tma_aligned_elements_A = tma_alignment_bits / sizeof_bits<ElementA>::value;  // = 16
implementable = implementable && check_alignment<min_tma_aligned_elements_A>(make_shape(M,K,L), StrideA{});
/* MMA promotion interval should be a multiple of the number of MMA instructions
 * issued by each mainloop iteration. */
implementable = implementable && (args.mma_promotion_interval %
    (size<2>(TileShape{})() / TiledMma().template tile_size_mnk<2>()()) == 0);
```

这里有两个层次的检查。第一层是 TMA 对齐：min_tma_aligned_elements = 128/8 = 16，要求 M/K/L（或 N/K/L）能被 16 整除，否则 TMA 的 128 bit 搬运会对不齐，这一层半精度版本也有。第二层是 FP8 专属的 promotion interval 检查。size<2>(TileShape{}) 是 tileK=128，TiledMma().tile_size_mnk<2>() 是 WGMMA 原子的 K 维大小。对 FP8 来说原子 K 是 32（见 §2.4 的 k32 指令），所以一次 mainloop 迭代（一个 k_tile）发的 MMA 次数是 128/32 = 4，mma_promotion_interval 必须是这个数的整数倍，否则提升节奏对不齐每个 k_tile 的 MMA 数，计数逻辑会错位。默认 4 正好等于 128/32，即每个 k_tile 提升一次。

## 6. mma 方法与 GmmaFP8Accumulation

这一节是 per-tensor FP8 的全部特殊性所在。mma() 的签名、静态断言、sA/sB 视图、tiled_mma 分区都与半精度版本一样，到了建立临时累加器才开始分岔。半精度版本直接把 accum 交给 cute::gemm，WGMMA 写的就是最终累加器；FP8 版本多建一个临时累加器，WGMMA 只写它，主累加器 accum 只作为提升的目标。

### 6.1 建立临时累加器

```cpp
// :481-486
int prologue_mma_count = min(K_PIPE_MMAS, k_tile_count);

tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
auto accm_temp = cute::make_fragment_like(accum);       // 临时累加器，与 accum 同形
GmmaFP8Accumulation accumulation(accm_temp, mainloop_params.mma_promotion_interval, size<2>(tCrA));
warpgroup_fence_operand(accumulation());
```

这是 per-tensor 与半精度最大的分岔点。FP8 版本多建一个 accm_temp = make_fragment_like(accum)，形状和 accum 完全一样，然后把它包进 GmmaFP8Accumulation。往后传给 cute::gemm 的累加器是 accumulation()（即 accm_temp），WGMMA 只写临时累加器，accum 本身在 mma() 里只作为 promote 的目标。

构造 GmmaFP8Accumulation 时传入三个参数：临时累加器 accm_temp、提升间隔 mma_promotion_interval、每个 mainloop 迭代的 MMA 次数 size<2>(tCrA)。第三个参数 size<2>(tCrA) 就是 MMA_K 维的大小，即一个 k_tile 里 k_block 的个数 = tileK/atomK = 128/32 = 4，与 §5.2 的检查呼应。warpgroup_fence_operand(accumulation()) 在临时累加器上插一道编译期栅栏，防止编译器把累加器的读写重排到 WGMMA 之外。

### 6.2 prologue 循环

```cpp
// :487-512
CUTLASS_PRAGMA_UNROLL
for (int k_tile_prologue = prologue_mma_count; k_tile_prologue > 0; --k_tile_prologue) {
  auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
  pipeline.consumer_wait(smem_pipe_read, barrier_token);

  if (accumulation.prepare_if_needed()) {
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
  }
  int read_stage = smem_pipe_read.index();
  warpgroup_arrive();
  CUTLASS_PRAGMA_UNROLL
  for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
    cute::gemm(tiled_mma, tCrA(_,_,k_block,read_stage), tCrB(_,_,k_block,read_stage), accumulation());
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
  }
  warpgroup_commit_batch();
  accumulation.promote_if_needed(accum);
  ++smem_pipe_read;
}
```

K_PIPE_MMAS = 1，所以 prologue_mma_count = min(1, k_tile_count) 通常是 1，prologue 只预跑一个 tile。这一拍的作用是先填一个 wgmma 进流水，为后面主循环的 warpgroup_wait<K_PIPE_MMAS> 做准备，主循环每轮等 1 条 wgmma 完成，意味着差分上永远有 1 条在飞，而这条在飞的 wgmma 正是 prologue 预跑的那拍接力上来的。

循环体里，consumer_wait 等 TMA 把这一 stage 的 A/B 搬完。prepare_if_needed() 读上一个 k_tile 结束时的 reset_accum_flag_，如果上次 promote 已经把临时累加器清零（flag=1），这一次 gemm 就用 ScaleOut::Zero 丢弃 C 端旧值、从零开始累加进临时累加器；否则沿用 accum_temp 里已有的部分和。这里不直接写 Zero，而是靠 prepare_if_needed 把"该清零"的决策从累加器机制里取出来，因为清零时机由 promotion 节奏决定，不能像半精度那样只在最开头清一次。

内层 k_block 循环里，第一个 k_block 用当前 accumulate_（可能是 Zero 或 One），随后立刻设成 One，让后续 k_block 都累加进同一块临时累加器。这种"第一个 k_block 后翻 One"的写法把 k_block=0 的特殊性留在循环入口之前，循环体形式统一，不必在循环里判断 k_block 是否为 0。一个 k_tile 的 4 个 k_block 全累加进 accum_temp。warpgroup_commit_batch 提交这批 WGMMA。最后 promote_if_needed(accum) 检查是否到了提升节奏，到点就把 accum_temp 加到 accum 并清零，不到点就什么也不做，继续累加。

### 6.3 主循环

```cpp
// :518-557
CUTLASS_PRAGMA_NO_UNROLL
for ( ; k_tile_count > 0; --k_tile_count) {
  auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
  pipeline.consumer_wait(smem_pipe_read, barrier_token);

  int read_stage = smem_pipe_read.index();
  if (accumulation.prepare_if_needed()) {
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
  }
  warpgroup_fence_operand(accumulation());
  warpgroup_arrive();
  CUTLASS_PRAGMA_UNROLL
  for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
    cute::gemm(tiled_mma, tCrA(_,_,k_block,read_stage), tCrB(_,_,k_block,read_stage), accumulation());
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
  }
  warpgroup_commit_batch();

  warpgroup_wait<K_PIPE_MMAS>();               // 留 1 条 wgmma 在飞
  warpgroup_fence_operand(accumulation());

  accumulation.promote_if_needed(accum);
  pipeline.consumer_release(smem_pipe_release);   // 释放 smem_pipe_release
  ++smem_pipe_read;
  ++smem_pipe_release;
}
```

主循环与 prologue 结构相同，多出 warpgroup_wait、consumer_release 和两个指针推进。执行顺序是：等数据、按需清零、发 4 个 k_block 的 WGMMA、提交、wait<K_PIPE_MMAS>、promote、释放 smem、推进读写指针。

warpgroup_wait<K_PIPE_MMAS> 这里只等 1 条 wgmma 完成，留一条在飞，目的是让这条在飞的指令与本次的 smem 释放、下一轮的 consumer 等待重叠起来。这是 per-tensor 相比 blockwise 能保留的一点异步空间。不过要注意，promote_if_needed 内部真正提升那拍会调用 promote_core，而 promote_core 里有一句 warpgroup_wait<0>（见 §6.5），所以提升的那一拍仍会等满所有 wgmma 完成；不等满的好处只体现在不需要提升的那些 tile 上，它们发完指令、等 1 条就可以往下走。

promote_if_needed 之后才 consumer_release，顺序不能反：必须先把 accum_temp 的值处理完（提升或继续留着），才能让 producer 覆盖这格 smem。如果提前 release，producer 可能已经把下一拍数据写进来，而这条 wgmma 还在读旧数据，会读错。consumer_release 释放的是 smem_pipe_release 指向的 stage，它比 smem_pipe_read 慢一拍（初始相等，但 release 在循环末尾也 ++），这个滞后就是 K_PIPE_MMAS=1 留给在飞 wgmma 的缓冲。mma_tail（:565-580）在主循环结束后 wait<0> 等所有 wgmma 收尾、释放剩余 stage，结构与半精度版本一致，FP8 没有加任何东西。

### 6.4 尾部 promote_residue

```cpp
// :559-561
accumulation.promote_residue_if_needed(accum);
warpgroup_fence_operand(accumulation());
```

主循环跑完后，临时累加器里可能还残留没达到一个 promotion interval 的部分和。比如总共发了 10 次 MMA、interval 是 4，提升两次（8 次）后还剩 2 次留在 accum_temp 里没提升。promote_residue_if_needed 在 mma_count_ > 0 时再做一次 promote，把这最后几个 MMA 的乘积和也加到 accum，避免尾部残留丢失。这是 FP8 机制必需的收尾，少这一步结果就会偏小。

### 6.5 GmmaFP8Accumulation 逐函数

include/cutlass/gemm/collective/fp8_accumulation.hpp:51-294。这个类同时服务 per-tensor 和 blockwise 两条线，区别只在调用哪个方法。逐函数看。

数据成员（:58-64）：

```cpp
// fp8_accumulation.hpp:58-64
TensorAccum accum_temp_;                          // 临时累加器（WGMMA 写入）
uint32_t accum_promotion_interval_;               // 提升阈值（=4）
uint32_t mma_count_per_mainloop_iteration_;       // 每个 k_tile 发多少次 MMA（=4）
uint32_t mma_count_;                              // 当前累计的 MMA 数
uint32_t reset_accum_flag_;                       // 是否该清零+提升
```

accum_temp_ 是 WGMMA 直接写的临时累加器。mma_count_ 跟踪自上次提升以来累计了多少次 MMA。reset_accum_flag_ 标记是否到了提升点、是否该让下一次 gemm 用 Zero 清零。构造函数（:136-147）把 accm_temp、interval、per-iteration 计数存进来，mma_count_ 和 reset_accum_flag_ 都初始化为 0。构造完第一次 gemm 前，prepare_if_needed 返回 0（不强制清零），但因为 6.1 里已经预先设了 tiled_mma.accumulate_ = Zero，第一次 gemm 仍然从零开始，逻辑自洽。

promote_core（:66-76），per-tensor 的提升内核：

```cpp
// fp8_accumulation.hpp:66-76
template <class TensorAccumOrig>
CUTLASS_DEVICE void promote_core(TensorAccumOrig &accum_) {
  CUTE_STATIC_ASSERT_V(size(accum_) == size(accum_temp_));
  warpgroup_wait<0>();
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(accum_); ++i) {
    accum_(i) += accum_temp_(i);
  }
}
```

两件事：先 warpgroup_wait<0>() 等所有在飞 wgmma 完成，确保 accum_temp_ 里是最终值；再用逐元素的 FADD 把 accum_temp_ 加到 accum_。这是纯加法，没有 scale，正是 per-tensor 路线，scale 留在 epilogue，主循环里只做精度提升。CUTE_STATIC_ASSERT_V 确保两个累加器形状一致。

operator()（:153-156）返回 accum_temp_ 的引用，这就是为什么 cute::gemm 拿到的是临时累加器：

```cpp
// fp8_accumulation.hpp:153-156
CUTLASS_DEVICE TensorAccum& operator()() { return accum_temp_; }
```

prepare_if_needed（:158-162）只读 reset_accum_flag_ 返回：

```cpp
// fp8_accumulation.hpp:158-162
CUTLASS_DEVICE bool prepare_if_needed() { return reset_accum_flag_; }
```

它回答的问题是"这个 k_tile 开始时，临时累加器需不需要从零开始"。上一次 promote 把 flag 置 1，说明 accum_temp_ 已经被加到 accum_ 并（在逻辑上）该丢弃，这次 gemm 就得用 Zero。注意它不负责真正清零，清零靠下一次 gemm 的 ScaleOut::Zero 完成。

promote_if_needed（:168-178），per-tensor 的节奏控制：

```cpp
// fp8_accumulation.hpp:168-178
template <class TensorAccumOrig>
CUTLASS_DEVICE void promote_if_needed(TensorAccumOrig &accum_) {
  mma_count_ += mma_count_per_mainloop_iteration_;
  reset_accum_flag_ = __shfl_sync(0xffffffff, mma_count_ == accum_promotion_interval_, 0);
  if (reset_accum_flag_) {
    promote_core(accum_);
    mma_count_ = 0;
  }
}
```

每个 k_tile 结束时调用一次。先把 mma_count_ 加上本轮迭代的 MMA 数（4），然后判断是否达到 interval（默认 4）。判断结果用 __shfl_sync 从 lane 0 广播给整个 warp，这一步是必需的，因为 mma_count_ 是每个线程各存一份，理论上所有线程值一样，但用一个统一的 lane-0 判定能保证整个 warp 对"是否提升"的判断严格一致，避免某个线程因编译器优化或状态偏差而算错、导致有人提升有人不提升。到了 interval 就 promote_core 把 accum_temp_ 加到 accum_ 并把 mma_count_ 归零；reset_accum_flag_ 保持 1，让下一轮 prepare_if_needed 返回真、触发 ScaleOut::Zero 清零临时累加器。

promote_residue_if_needed（:180-187）是尾部补充：

```cpp
// fp8_accumulation.hpp:180-187
template <class TensorAccumOrig>
CUTLASS_DEVICE void promote_residue_if_needed(TensorAccumOrig &accum_) {
  if (__shfl_sync(0xffffffff, mma_count_ > 0, 0)) {
    promote_core(accum_);
  }
}
```

主循环结束后调用一次。如果 mma_count_ > 0（还有没凑满一个 interval 的残留 MMA），再做一次 promote_core 把残留加到 accum_。同样用 __shfl_sync 广播判定。

剩下的 scale_core / scale_if_needed / scale / scale_residue_if_needed 是 blockwise 用的 FFMA 版本（把 accum_temp_ 乘 scale 再加进 accum），per-tensor 这条线不调用它们。它们的结构与 promote 版一一对应，只是把 FADD 换成 A 乘以 scale 的 FFMA，细节见 blockwise 那篇。

### 6.6 提升间隔与 FastAccum 路径

提升频率是精度与速度的旋钮。mma_promotion_interval = 4（默认）每 4 次 MMA 提升一次，加法开销摊薄；把它调到 1（每发一次 MMA 就提升、清零）精度最高，但每次都要 warpgroup_wait<0> 等满再轮 FADD，慢。Example 54 用默认的 4。

另有一组带 FP8FastAccum 后缀的调度名（如 KernelTmaWarpSpecializedCooperativeFP8FastAccum）。它们不进入本篇这条带 GmmaFP8Accumulation 的 mainloop（_fp8.hpp），而是由 CollectiveBuilder 专门分支路由到普通的 sm90_mma_tma_gmma_ss.hpp：FP8 乘积直接累加进单个 FP32 累加器，没有临时累加器、也不做定期提升。省掉提升的等待与加法，速度更快，代价是不再有周期性的精度兜底，长时间 K 累加全靠硬件累加器自身的精度。所以 FastAccum 是"用精度换吞吐"的另选路径，不是本篇的默认路线；Example 54 写的是不带后缀的 KernelTmaWarpSpecializedCooperative，走的正是本篇的 promote 路径。

## 7. promote 对 pingpong 与 cooperative 的影响

临时累加器和 promote 的代价，落到 pingpong 与 cooperative 这两种 kernel 上表现不一样，根源是它们组织 consumer warp group 的方式不同。

先说寄存器。accm_temp = make_fragment_like(accum) 让每个线程多持有一份和 accum 同形的累加器，累加器的寄存器占用直接翻倍。cooperative 的 TiledMma 用 AtomLayoutMNK = Shape<_2,_1,_1>，把 M=128 沿结果矩阵拆给两个 128 线程的 warp group，每个线程只存一半累积：M128N128 时单份 64 regs，翻倍后 128，232 的 MMA 寄存器预算装得下。pingpong 的 TiledMma 只有一个 warp group（static_assert NumMMAThreads == 128），整个 tile 的累加器压在一个 warp group 上，M128N128 时单份就有 128 regs，翻倍 256 超过每线程 255 的上限，装不下。所以 FP8 的 pingpong 必须把 tile 缩小到 M=64（单份 64 regs、翻倍 128），用更小的 tile 换取临时累加器的空间。这也是 builder 在 M=64 时才自动选 pingpong、M>=128 选 cooperative 的原因之一。

再说 promote 的停顿。promote_core 里有一句 warpgroup_wait<0>，提升那一拍会把本 warp group 所有在飞 wgmma 等完，K_PIPE_MMAS=1 留的那点异步空间被抹平。这个停顿能不能被别的工作盖住，两种 kernel 表现不同。cooperative 的两个 consumer warp group 协作同一块 tile（沿 M 各算一半），k 循环完全同步，promote 基本同时发生，于是两个 warp group 一起进入 wait<0>、一起停顿，CTA 内没有另一路 wgmma 能填这段空档；再加上 232 regs、256 线程让每个 SM 只能驻留一个 CTA，连跨 CTA 的填充也没有，停顿直接暴露。pingpong 的两个 consumer warp group 各算各的 tile（Consumer0 拿 tile i、Consumer1 拿 tile i+1），各有独立的累加器和 promote 节奏，一个 warp group 在 wait<0> 里排空自己 wgmma 时，另一个 warp group 往往正在另一块 tile 上发自己的 wgmma，Tensor Core 不空转，停顿被错开的另一个 warp group 盖住。

归结起来，两者各有取舍。cooperative 靠 M 维对半拆省出寄存器，装得下翻倍的临时累加器，代价是两个 warp group 同步 promote、停顿暴露；pingpong 靠两个 warp group 错峰掩住 promote 停顿，代价是每个 warp group 独扛整个 tile 的累加器，临时累加器翻倍后装不下 M=128，只能退到更小的 tile。所以 M=128 的 FP8 实际走 cooperative，小 tile 才走 pingpong。

## 8. Epilogue 反量化与 amax

per-tensor 的 epilogue 用一个 FusionOperation 模板参数浓缩了整条 FP8 输出公式：

```cpp
// 54_...cu:133-134
using FusionOperation = cutlass::epilogue::fusion::ScaledLinCombPerRowBiasEltActAmaxAux<
    LayoutAux, cutlass::epilogue::thread::ReLU, ElementD, ElementCompute,
    ElementAux, ElementAmax, ElementBias, ElementC>;
```

名字里每个词对应一个环节：ScaledLinComb 是带 scale 的线性组合，PerRowBias 是逐行加 bias，EltAct 是逐元素激活（ReLU），Amax 统计绝对值最大值，Aux 是额外一路输出。展开看（operations.hpp:404-427 注释）：

```
Z = scale_a * scale_b * alpha * acc + scale_c * beta * C + per-col bias
D = ReLU(Z)
D 是 fp8:    amax_d = max(|ReLU(Z)|);  D = scale_d * ReLU(Z)
Aux 是 fp8:  amax_aux = max(|Z|);      Aux = scale_aux * Z
```

对比半精度 GEMM 的 D = alpha*acc + beta*C，FP8 版多出四件事：scale_a/scale_b 并进 alpha、scale_c 并进 beta、输出量化（乘 scale_d）、amax 统计，再加一路 aux。全塞进这一个 FusionOperation，由 EVT（Epilogue Visitor Tree）在编译期展开成一棵 visitor 树。scale_a×scale_b 在构造 epilogue 参数时就并进 alpha，scale_c 并进 beta，所以 mainloop 出来的 FP32 累加器只需做 alpha*acc + beta*C + bias、激活、再乘 scale_d 量化，主循环完全不碰 scale。

当 D 是 FP8 时，epilogue 同时算 amax_d = max(|activation(Z)|) 写到 amax_D_ptr。这个值在下一次 GEMM 前用来算新 scale = fp8_max / amax_d，实现动态 per-tensor 量化。Aux 同理，保存激活前的 Z 及 amax。把 scale_d × activation(Z) 转回 FP8 用 NumericConverter<float_e4m3_t, float>（numeric_conversion.h），底层就是 §2.3 的 cvt.rn.satfinite.e4m3x2.f32，向量化一次转 2 个，再由 TMA store 异步写回 D。

epilogue 分两层。collective 层（CollectiveEpilogue）管 TMA 加载 C、把累加器搬进 smem、发 TMA store；逐元素层（EVT 和 FusionOperation）管 Z 的计算、激活、量化、amax。非 warp-specialized 的 KernelTma 用简单 LinearCombination、没有 EVT；warp-specialized 才把整条公式编成一棵 EVT 在设备端求值。

## 9. 端到端执行流程

主机端：

```
1. 定义类型：ElementA/B/C/D = float_e4m3_t, ElementAccumulator = float
2. 选 schedule：KernelTmaWarpSpecializedCooperative（builder 按 IsFP8Input 自动匹配 FP8 mainloop）
3. CollectiveBuilder 构建：
   a. IsFP8Input 分支 → DispatchPolicy = MainloopSm90TmaGmmaWarpSpecializedFP8
   b. ss_op_selector<e4m3_t, e4m3_t, float, TileShape> → 选 wgmma...k32.f32.e4m3.e4m3
   c. Arguments 多出 mma_promotion_interval，默认 4
4. 组装 Arguments：epilogue 带 alpha/beta/scale_a/b/c/d 与各 amax 指针
5. gemm.initialize() → to_underlying_arguments() 构建 TMA descriptor
6. gemm.run() → 启动 cooperative kernel
```

设备端（每个 CTA）：

```
Warp 0 (Producer):
  for each k_tile: TMA 加载 A、B → smem_A/B[stage]（带 mcast_mask），++smem_pipe_write
  load_tail → producer_tail

Warp Group 1 (Consumer, Cooperative):
  建临时累加器 accm_temp + GmmaFP8Accumulation
  prologue: 预跑 1 个 k_tile，4 个 k_block 累加进 accum_temp
  for each k_tile:
    consumer_wait；若 prepare_if_needed: accumulate_ = Zero
    warpgroup_arrive；for k_block in 4: wgmma.k32.f32.e4m3.e4m3 → accum_temp; 之后 One
    warpgroup_commit_batch；warpgroup_wait<1>
    promote_if_needed: 每 4 次 MMA 一次 accum += accum_temp（FADD，含 wait<0>）
    consumer_release
  尾部: promote_residue_if_needed；mma_tail: wait<0> + 释放剩余 stage

Epilogue (Consumer warp group，经 EVT):
  Z = alpha * accum + beta * C + bias        (alpha 已含 scale_a*scale_b)
  D = activation(Z)
  若 D 是 fp8: amax_d = max(|activation(Z)|); D = scale_d * activation(Z); NumericConverter<fp8,float> 量化
  TMA store D → gmem
```

数据流：gmem A(fp8) → TMA → smem_A 和 gmem B(fp8) → TMA → smem_B 汇入 WGMMA → accum_temp(fp32)，每 promotion interval 提升一次到 accum(fp32)。之后 accum → epilogue 做 alpha×acc + beta×C + bias → activation，若 D 是 fp8 再 scale_d 量化加 amax，最后 TMA store → gmem D(fp8)。全程 scale_a/scale_b 不进主循环，只在 epilogue 并进 alpha 一次乘。

## 结语

per-tensor FP8 把低精度计算、高精度累加、scale 反量化三件事拆得很清楚：

1. 量化发生在数据生产时（float→FP8 的 cvt.satfinite），kernel 拿到的 A/B 已经是 FP8，scale factor 作为独立标量传入。
2. kernel 用 WGMMA 的 e4m3.e4m3.k32.f32 指令做 FP8 乘、FP32 累加。GmmaFP8Accumulation 通过临时累加器加定期提升控制累加精度，这是 FP8 相比 half 多出来的核心机制，主循环每拍多一句 promote_if_needed，尾部多一句 promote_residue_if_needed。
3. per-tensor 的 scale 是标量，留到 epilogue 合并进 alpha = alpha×scale_a×scale_b，开销最小。这是它相对 blockwise 的全部区别，后者要把 scale 张量送进 mainloop 跟着 block 走。
4. 输出再量化：若 D 是 FP8，epilogue 算 amax、乘 scale_d、用 NumericConverter 转回 FP8 写出，同时保存 amax 给下一层动态量化用。

掌握了 per-tensor 这条最简线，blockwise 那条要在 mainloop 里处理 scale 张量的路线，就是在同一个 GmmaFP8Accumulation 骨架上，把 promote 换成 scale、再叠加一层 scale 张量的双通道加载，细节见 blockwise 那篇。
