---
title: Cutlass 学习笔记（十四）SM90 FP8 blockwise scaling 算子
date: 2025-09-10 12:00:00
tags: [CUTLASS, FP8, GEMM, SM90]
categories: [Cutlass 学习笔记, Cutlass]
description: 分析 CUTLASS SM90 FP8 GEMM 的 blockwise scaling 实现，从 scale 粒度与 promotion 间隔的换算、五条静态断言约束，到 Example 67 的配置、sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp 的 load 双通道 scale 加载与 aux warp 分工、GmmaFP8Accumulation 的 scale_if_needed 乘加提升，以及 mma 内的 M 维分块和寄存器预算。
published: true
render:
  math: mathjax
---

blockwise scaling 把 per-tensor 的单个标量 scale 换成按 128×128 块各不相同的 scale 张量，精度大幅提升，代价是 mainloop 要多加载两个 scale 张量、并在累加器提升时把对应的 scale 乘进去。per-tensor 里那个只负责累加精度的 GmmaFP8Accumulation，在 blockwise 里同时承担了施加 scale 的职责。

本文围绕 CUTLASS 4.5.0 的 sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp 和 Example 67 展开，按源码顺序逐段读：先讲 scale 的布局和粒度约束，再走一遍配置，然后进 mainloop 的每个方法，把双通道加载、aux warp、M 维分块、scale 乘加这些容易看漏的细节拆开，最后到寄存器和 epilogue。per-tensor 那条线的 GmmaFP8Accumulation 基础见 per-tensor 篇，这里直接从它多出来的东西讲起。

## 1. blockwise 的配置与 scale 布局

文件：examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling/，目录里有两个文件，blockwise（每 128×128 块一个 scale）和 groupwise（M 维度每行一个 scale）。

### 1.1 类型配置

```cpp
// 67_..._blockwise_scaling.cu:93-137
using ElementA  = cutlass::float_e4m3_t;
using ElementB  = cutlass::float_e4m3_t;
using ElementC  = float;                      // 注意：C/D 是 float，不是 FP8
using ElementD  = ElementC;
using ElementAux = ElementC;
using ElementAmax = float;
using ElementBlockScale = float;              // block scale 的类型
using ElementAccumulator = float;

using TileShape  = Shape<_128,_128,_128>;
using ClusterShape = Shape<_1,_2,_1>;

using ScaleConfig = decltype(cutlass::detail::sm90_trivial_blockwise_scale_config(TileShape{}));
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8Blockwise;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecializedCooperative;
```

与 per-tensor 相比有三个区别：ElementBlockScale = float，block scale 是单独的张量；sm90_trivial_blockwise_scale_config(TileShape{}) 把 scale 粒度设成和 TileShape 一样（128×128×128），见 blockwise_scale_layout.hpp:288-291，它返回 Sm90BlockwiseScaleConfig<128,128,128>；KernelTmaWarpSpecializedCooperativeFP8Blockwise 会匹配到 MainloopSm90TmaGmmaWarpSpecializedBlockwiseFP8（sm90_gmma_builder.inl:1079-1158），即 blockwise 专用 mainloop。

### 1.2 LayoutSFA 用 stride=0 表达广播

Sm90BlockwiseScaleConfig（blockwise_scale_layout.hpp:46-181）生成的 Layout 以 SFA 为例（majorSFA = MN，默认）：

```cpp
// 以 SFA 为例
using ShapeSFA = Shape<Shape<Int<SFVecSizeM>, int32_t>,   // ((128, M/128), (128, K/128), L)
                       Shape<Int<SFVecSizeK>, int32_t>, int32_t>;
using StrideSFA = Stride<Stride<_0,_1>, Stride<_0,int32_t>, int32_t>;
//                            ^^^^                ^^^^
//                       M 维内 stride 0 → 128 个 M 共享一个 scale（广播）
```

tile_atom_to_shape_SFA（:130-151）给出形如 ((128, M/128),(128, K/128), L) 的 layout，其中内层 128 的 stride 是 0，意味着这 128 个 M 元素映射到同一个 scale offset。这是 CuTe 用 stride=0 广播表达"一个 scale 对应一个 128×128 块"的方式。filter_zeros 会把这些 stride=0 的维度压掉，得到真正存储的 scale 数量 = (M/128)×(K/128)×L。M=N=K=1024 时 SFA/SFB 各有 64 个 scale，相比 per-tensor 的 1 个大幅提升精度。

### 1.3 scale 数据与 arguments

example 里 scale 直接填 [-1,1] 随机值（67_...cu:311-347 initialize_scale_tensor）。真实场景每个 128×128 块的 scale 是 amax(block)/fp8_max，由离线或在线的 absmax 扫描算出，example 用随机值只为测正确性。这里的量化模型是真实值 = scale × fp8_value（乘回去），与某些框架的 fp8_value/scale 相反。

mainloop 的 Arguments 比 per-tensor 多出 SFA/SFB 四个字段（对应 sm90_..._blockwise_scaling.hpp:227-236）：

```cpp
// 67_..._blockwise_scaling.cu:459-470
typename Gemm::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {options.m, options.n, options.k, options.l},
    {tensor_A.device_data(), stride_A,
     tensor_B.device_data(), stride_B,
     blockscale_tensor_A.device_data(), layout_SFA,    // mainloop 里多了 SFA、SFB
     blockscale_tensor_B.device_data(), layout_SFB},
    {{}, tensor_C.device_data(), stride_C, tensor_D.device_data(), stride_D}
};
```

epilogue 的 scale_a/scale_b 此时是额外的 per-tensor 标量（默认 1.0），与 blockwise scale 是叠加关系：最终结果是 per_tensor_scale × blockwise_scale × acc。

### 1.4 groupwise 的区别

groupwise 版与 blockwise 的关键 diff：

```cpp
// groupwise 版
using ElementC = void;                         // 没有 C 矩阵（纯 A@B→D）
using ElementD = cutlass::bfloat16_t;          // 输出是 BF16，不是 FP8
using TileShape = Shape<_256,_128,_128>;       // 更大的 M tile

constexpr int ScaleGranularityM = 1;           // M 维粒度=1（per-row）
constexpr int ScaleGranularityN = 128;
constexpr int ScaleGranularityK = 128;
using ScaleConfig = cutlass::detail::Sm90BlockwiseScaleConfig<
    ScaleGranularityM, ScaleGranularityN, ScaleGranularityK,
    cute::GMMA::Major::MN, cute::GMMA::Major::K>;

using FusionOperation = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90AccFetch>;       // 极简 epilogue：直接取 acc
```

groupwise 把 SFA 的 M 粒度从 128 降到 1，即 A 矩阵每行、每 128 个 K 就一个 scale，比 blockwise 细得多，scale 张量大 128 倍。它对应 MXFP8/per-row blockwise 量化方案，典型用于权重 A 的精细量化。输出改成 BF16 是因为 groupwise 常用在推理末端、不必再量化回 FP8，epilogue 退化成 Sm90EVT<Sm90AccFetch>，几乎直通。

## 2. ScalePromotionInterval 的换算

FP8 的 WGMMA 指令累加精度有限，需要周期性把临时累加器里的结果提升进 FP32 主累加器，这个节奏就是 ScalePromotionInterval。per-tensor 的 promotion 间隔由用户指定（默认 4），blockwise 则由 scale 粒度算出来。

```cpp
// sm90_..._blockwise_scaling.hpp:125-130
static constexpr int ScaleGranularityK = size<1,0>(LayoutSFA{});
static_assert(ScaleGranularityK % size<2>(typename TiledMma::AtomShape_MNK{}) == 0);
static constexpr int ScalePromotionInterval =
    ScaleGranularityK / size<2>(typename TiledMma::AtomShape_MNK{});
```

这里涉及三个量，容易混淆的是前两个。ScaleGranularityK 是 K 方向每多少个元素共用一个 scale，是一个跨度值。它与 Scale*PerTile 这类计数不同：ScaleMsPerTile = size<0>(TileShape) / ScaleGranularityM 是"一个 tile 里有几个 scale"，而 ScaleGranularityK 是"一个 scale 覆盖多少个 K 元素"。K 方向每 128 个元素共用一个 scale 时，ScaleGranularityK 就是 128。

size<2>(AtomShape_MNK{}) 是 WGMMA 原子的 K 维。FP8 的指令是 wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3（见 mma_sm90_gmma.hpp），原子 K 为 32。常被误记成 16 的是 FP16 的 WGMMA，FP8 因为每元素一字节、寄存器打包更密，一条指令吃的 K 是 32。

因此 ScalePromotionInterval = 128 / 32 = 4，含义是一个 K 跨度 128 的 scale 块恰好被 4 条 K=32 的 WGMMA 覆盖，每做完 4 条 MMA 就做一次 promotion。这和 GmmaFP8Accumulation accumulation(accum_temp, ScalePromotionInterval, size<2>(tCrA)) 里第三个参数（一个 k_tile 的 MMA 条数）相等，所以 promotion 精确落在每个 k_tile 的边界。

## 3. scale 粒度的静态断言约束

单看 ScalePromotionInterval % 4 == 0 得出的下界偏松，五条断言联立才给出真实约束。

```cpp
// sm90_..._blockwise_scaling.hpp:127-135
static_assert(size<2>(TileShape{}) % ScaleGranularityK == 0);
static_assert(ScaleGranularityK % size<2>(typename TiledMma::AtomShape_MNK{}) == 0);
static_assert(ScalePromotionInterval % 4 == 0, "ScalePromotionInterval must be a multiple of 4.");
static_assert(ScalePromotionInterval >= size<2>(TileShape{}) / tile_size<2>(TiledMma{}));
static_assert(ScalePromotionInterval % (size<2>(TileShape{}) / tile_size<2>(TiledMma{})) == 0);
```

记原子 K 为 32，SPI = ScaleGranularityK / 32，size<2>(TileShape)/tile_size<2>(TiledMma) 就是一个 k_tile 里的 WGMMA 条数（等于 tileK/32）。逐条翻译：

| 断言 | 换算 | 含义 |
|---|---|---|
| tileK % granularityK == 0 | — | k_tile 是 scale 跨度的整数倍 |
| granularityK % 32 == 0 | — | granularityK 是原子 K 的整数倍 |
| SPI % 4 == 0 | granularityK % 128 == 0 | granularityK 是 128 的倍数 |
| SPI >= tileK/32 | granularityK >= tileK | scale 跨度不小于一个 k_tile |
| SPI % (tileK/32) == 0 | tileK 整除 granularityK | promotion 落在 k_tile 边界 |

后两条把 scale 跨度和 k_tile 夹到一起，得到 granularityK >= tileK 且 tileK 整除 granularityK，再叠加 granularityK % 128 == 0，最小可行配置是 granularityK = tileK = 128，此时 SPI = 4。tileK 取 64 无解，因为 SPI = 2 违反 %4，且 granularityK >= tileK 配合 %128 也凑不出来，所以 tileK 的下界是 128。

%4 这条断言的直接对象是 promotion 节奏，不直接针对 tileK：mma_count_ == accum_promotion_interval_（fp8_accumulation.hpp:173）是 promotion 的触发条件，让 SPI 是 4 的倍数并配合后两条，是为了保证提升动作和换 k_tile 对齐，避免在 k_tile 中途提升导致流水错位。granularityK >= 128 是它的副作用。Example 67 用 ScaleGranularityK = 128、TileShape = Shape<_256,_128,_128>，就是这个最小合法配置。

## 4. Kernel 层与线程模型

### 4.1 类层次

blockwise 的 GemmUniversal 与普通 cooperative GEMM 骨架相同，只是 mainloop 段换成 blockwise FP8 特化，并且 mainloop 的 Arguments 形态（A/B 的 Stride 变成 tuple<Stride, LayoutSF>）触发 builder 走另一条特化路径：

| 组成 | 职责 | blockwise FP8 的实际类型 |
|------|------|---------|
| ProblemShape | 问题规模 (M, N, K, L) | cute::Shape<int,int,int,int> |
| CollectiveMainloop | 加载 A/B、SFA/SFB，做 WGMMA 并 scale | CollectiveMma<MainloopSm90TmaGmmaWarpSpecializedBlockwiseFP8<Stages, Cluster, KernelTmaWarpSpecializedCooperativeFP8Blockwise>, ...> |
| CollectiveEpilogue | 加载 C、融合计算、存储 D | CollectiveEpilogue<Sm90TmaWarpSpecializedCooperative, ..., FusionOperation> |
| TileScheduler | 决定哪个 CTA 算哪个 tile | PersistentTileSchedulerSm90 |

KernelSchedule 取 KernelTmaWarpSpecializedCooperativeFP8Blockwise，走 sm90_gemm_tma_warpspecialized_cooperative.hpp。这个 kernel 的逐行解析见 cooperative 那篇，这里只挑与 blockwise 相关的线程模型和 mma 调用路径讲。

### 4.2 cooperative 与 aux warp 的线程模型

Blockwise 沿用 cooperative 的 256 线程（2 个 warp group）分工，但多开一个 aux warp 负责走 cp.async 的那一路 scale：

```
Warp Group 0（thread 0-127）= Producer
  Warp 0  0-31    Mainloop TMA Load（加载 A、B，以及走 TMA 的 scale）
  Warp 2  64-95   Epilogue TMA Load（加载 C）
Warp Group 1（thread 128-255）= Consumer，128 线程做 WGMMA + scale + Epilogue
```

aux warp 不在这个 256 线程里，它是 producer warpgroup 内部由 producer_warp_role 额外分出来的角色，只在 blockwise 这类带 auxiliary load 的 policy 下才启用，下面 §5.16 详述。Consumer 侧仍是 1 个 warp group、128 线程、AtomLayoutMNK = Shape<_2,_1,_1> 把 M=128 拆成两个 64 行子块。blockwise 之所以能这么排，靠的是后面 §8 讲的寄存器分压：cooperative 里 256 线程共享一张 tile，主累加器被摊薄，accum_temp 又能复用，才塞得下两份 FP32 累加器。

### 4.3 mma 调用路径

Kernel 层的 Consumer 循环调用 collective_mainloop.mma()，传入的累加器由 partition_fragment_C 分配，与 per-tensor 完全一样：

```cpp
// sm90_gemm_tma_warpspecialized_cooperative.hpp（Consumer 循环内）
Tensor accumulators = partition_fragment_C(tiled_mma, take<0,2>(blk_shape));
...
collective_mainloop.mma(
  mainloop_pipeline, mainloop_pipe_consumer_state, accumulators,
  k_tile_count, warp_group_thread_idx, shared_storage.tensors.mainloop,
  params.mainloop
);
```

blockwise 的全部数值特化都关在 collective_mainloop.mma() 内部，kernel 层对它一无所知，只是把 accumulators 交进去、拿回来。下面进入这个 mainloop 的逐行解析。

## 5. CollectiveMainloop 逐行解析

文件：include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp，共 1089 行。它与 per-tensor 的 sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp 同源，producer 发 TMA、consumer 发 WGMMA、PipelineTmaAsync 做流水线的骨架一模一样，差异在于：A/B 的 Stride 打包进一个 pair 连带 LayoutSF，多出两条 scale 的加载通道与 aux warp，mma 里多了 M 维分块和 scale 乘加。下面按源码顺序逐段读。

### 5.1 文件头与 include

```cpp
// :33-49
#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/fp8_accumulation.hpp"
#include "cutlass/trace.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/numeric_types.h"

#include "cute/arch/cluster_sm90.hpp"
#include "cute/arch/copy_sm80.hpp"
#include "cute/arch/copy_sm90.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/numeric/arithmetic_tuple.hpp"

#include "cutlass/detail/blockwise_scale_layout.hpp"
```

比 per-tensor 多两个 include：copy_sm80.hpp 提供 SM80_CP_ASYNC_CACHEALWAYS 这个 cp.async 原子，用于非 TMA 那一路的 scale；blockwise_scale_layout.hpp 提供 Sm90BlockwiseScaleConfig，负责把 scale 粒度换算成 gmem/smem 的 layout。fp8_accumulation.hpp 仍是精度机制所在，其余都是 warp-specialized mainloop 的标配。

### 5.2 模板特化与 StridePair

```cpp
// :59-92
template <
  int Stages, class ClusterShape, class KernelSchedule, class TileShape_,
  class ElementA_, class StridePairA_, class ElementB_, class StridePairB_,
  class TiledMma_,
  class GmemTiledCopyA_, class SmemLayoutAtomA_, class SmemCopyAtomA_, class TransformA_,
  class GmemTiledCopyB_, class SmemLayoutAtomB_, class SmemCopyAtomB_, class TransformB_>
struct CollectiveMma<
    MainloopSm90TmaGmmaWarpSpecializedBlockwiseFP8<Stages, ClusterShape, KernelSchedule>,
    TileShape_, ElementA_, StridePairA_, ElementB_, StridePairB_, TiledMma_,
    GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
    GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
```

关键差异是模板参数里 A、B 的布局从单个 Stride 变成 StridePair：一个 pair 同时携带 A 的 gmem Stride 和 scale 的 LayoutSF。这是 builder 层的约定，blockwise 的 Arguments 本就要求每个操作数带一个 scale 布局，pair 把它们一起传进来。偏特化仍然只在 DispatchPolicy 是 BlockwiseFP8 版本时才匹配，输入 FP8 blockwise 才落到这个文件。

### 5.3 类型别名

```cpp
// :96-121
using DispatchPolicy = MainloopSm90TmaGmmaWarpSpecializedBlockwiseFP8<Stages, ClusterShape, KernelSchedule>;
using TileShape = TileShape_;
using ElementA = ElementA_;
using StrideA = cute::tuple_element_t<0,StridePairA_>;
using LayoutSFA = cute::tuple_element_t<1,StridePairA_>;
using ElementB = ElementB_;
using StrideB = cute::tuple_element_t<0,StridePairB_>;
using LayoutSFB = cute::tuple_element_t<1,StridePairB_>;
using TiledMma = TiledMma_;
using ElementAccumulator = typename TiledMma::ValTypeC;
using ElementBlockScale = ElementAccumulator;
...
using GmemTiledCopyScaleTMA = cute::SM90_TMA_LOAD;
```

最值得注意的是 StrideA 和 LayoutSFA 都是从 StridePairA_ 里 tuple_element 拆出来的：第 0 个是真正的 gmem 步长，第 1 个是 scale 的布局。ElementBlockScale 直接等于 ElementAccumulator，这是有意的设计—block scale 用和累加器一样的 FP32，这样 scale 乘加全程都是 FP32，不会因为 scale 用低精度而丢精度；后面 can_implement 里还会断言这两者相等。GmemTiledCopyScaleTMA 固定是 SM90_TMA_LOAD，是 scale 走 TMA 时用的单播原子。

### 5.4 DispatchPolicy 标签

```cpp
// dispatch_policy.hpp
struct MainloopSm90TmaGmmaWarpSpecializedBlockwiseFP8
  : MainloopSm90TmaGmmaWarpSpecialized<Stages_, ClusterShape_, KernelSchedule> {};
```

与 per-tensor 的 FP8 标签同理，它继承自普通 warp-specialized mainloop、不加字段，唯一作用是让 §5.2 的偏特化匹配上。区别是它额外被 HasAuxiliaryLoad 特化为 true_type（dispatch_policy.hpp），这一处特化就是整个 aux warp 机制的开关，详见 §5.16。

### 5.5 粒度常量与静态断言

```cpp
// :123-146
static constexpr int ScaleGranularityM = size<0,0>(LayoutSFA{});
static constexpr int ScaleGranularityN = size<0,0>(LayoutSFB{});
static constexpr int ScaleGranularityK = size<1,0>(LayoutSFA{});
...
static constexpr int ScaleMsPerTile = size<0>(TileShape{}) / ScaleGranularityM;
static constexpr int ScaleNsPerTile = size<1>(TileShape{}) / ScaleGranularityN;
static constexpr bool MMajorSFA = size<0,1>(LayoutSFA{}.stride()) == 1;
static constexpr bool NMajorSFB = size<0,1>(LayoutSFB{}.stride()) == 1;

static constexpr int ScaleTmaThreshold = 32;
static constexpr bool IsTmaLoadSFA = ScaleMsPerTile >= ScaleTmaThreshold && ScaleNsPerTile < ScaleTmaThreshold && MMajorSFA;
static constexpr bool IsTmaLoadSFB = ScaleNsPerTile >= ScaleTmaThreshold && ScaleMsPerTile < ScaleTmaThreshold && NMajorSFB;
static constexpr int NumProducerThreadEvents = ((IsTmaLoadSFA && IsTmaLoadSFB)? 1 : 33);
```

这组常量是 blockwise 的数据流总图。ScaleGranularityM/N/K 是从 LayoutSFA/SFB 的形状里取出来的三个跨度：M 方向每 granularityM 行一个 scale、K 方向每 granularityK 列一个。ScaleMsPerTile/ScaleNsPerTile 是一张 tile 里 M/N 方向各要几个 scale，即 tileM/granularityM 这样的计数。MMajorSFA 判断 scale 张量在 M 方向是否连续（stride 内层是否为 1），这决定 TMA 能不能高效搬它。

ScaleTmaThreshold 把"scale 张量够不够大"量化成 32。IsTmaLoadSFA 的意思是：M 方向 scale 数量够多（≥32）、N 方向又少、且 M 方向连续，才值得为它开 TMA；否则 cp.async 更划算。IsTmaLoadSFB 对称，只是 N/M 位置互换。NumProducerThreadEvents 是 producer 往 barrier 上发到达事件的线程数：两路都走 TMA 时只有 1 个线程（lane 0 发 TMA），否则 33 个（lane 0 加 32 个发 cp.async 的线程各补一次）。这个数直接喂给 pipeline 的 producer 配额，保证同一 stage 不重复计数。

### 5.6 ScaleConfig 与 smem 布局

```cpp
// :159-194
using ScaleConfig = ::cutlass::detail::Sm90BlockwiseScaleConfig<
    ScaleGranularityM, ScaleGranularityN, ScaleGranularityK,
    MMajorSFA ? cute::GMMA::Major::MN : cute::GMMA::Major::K,
    NMajorSFB ? cute::GMMA::Major::MN : cute::GMMA::Major::K>;
using SmemLayoutAtomSFA = decltype(ScaleConfig::smem_atom_layoutSFA(TileShape{}));
using SmemLayoutAtomSFB = decltype(ScaleConfig::smem_atom_layoutSFB(TileShape{}));
...
using CopyAtomSFA = Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<ElementBlockScale>, ElementBlockScale>;

static constexpr int AlignmentSFA = IsTmaLoadSFA ? 128 / cutlass::sizeof_bits<ElementBlockScale>::value : 1;
...
using SmemLayoutSFA = decltype(make_layout(
  append(shape(SmemLayoutAtomSFA{}), Int<DispatchPolicy::Stages>{}),
  append(stride(SmemLayoutAtomSFA{}), size(filter_zeros(SmemLayoutAtomSFA{})))
));
```

ScaleConfig 把三个粒度和两个主序打包，用来生成 scale 在 smem 里的原子布局 SmemLayoutAtomSFA/SFB。主序那个参数：MMajorSFA 为真（scale 沿 M 连续）时取 GMMA::Major::MN，否则 Major::K，这决定 smem 里 scale 排布的方向，要和 gmem 的连续性对上，TMA/cp.async 才能高效写。

CopyAtomSFA/SFB 是 cp.async 通道用的拷贝原子，固定 SM80_CP_ASYNC_CACHEALWAYS，不管 scale 走不走 TMA 都声明着，只在走 cp.async 时真正用。AlignmentSFA 分两种情况：走 TMA 时要求 128bit 对齐（128/32 = 4 个 float），走 cp.async 时降到 1，因为 cp.async 是按元素粒度搬、可以容忍不对齐（做逐元素 predicate 处理部分 tile）。SmemLayoutSFA 在原子布局基础上 append 一个 Stages 维，成为 (scale_m, k, PIPE) 的多级流水缓冲，最后那个 stride 用 size(filter_zeros(...)) 是为了把 stride-0 的广播维压掉后算出真实的 stage 跨度。

### 5.7 SharedStorage

```cpp
// :211-224
struct SharedStorage {
  struct TensorStorage : cute::aligned_struct<128> {
    cute::array_aligned<typename TiledMma::ValTypeA, cute::cosize_v<SmemLayoutA>> smem_A;
    cute::array_aligned<typename TiledMma::ValTypeB, cute::cosize_v<SmemLayoutB>> smem_B;
    CUTE_ALIGNAS(128) cute::array<ElementBlockScale, cute::cosize_v<SmemLayoutSFA>> smem_SFA;
    CUTE_ALIGNAS(128) cute::array<ElementBlockScale, cute::cosize_v<SmemLayoutSFB>> smem_SFB;
  } tensors;
  using PipelineStorage = typename MainloopPipeline::SharedStorage;
  PipelineStorage pipeline;
};
```

相比 per-tensor 多了 smem_SFA 和 smem_SFB 两块。A/B 是 FP8 一字节元素，SFA/SFB 是 FP32 四字节的 scale，二者都按 128 字节对齐—TMA 写入要求 128 字节对齐，cp.async 那一路写 scale 也沿用同一块缓冲、同样受益于对齐。smem_SFA 的元素数是 cosize_v<SmemLayoutSFA>，即真实 scale 数乘以 Stages，广播维因为 stride 0 不占空间。

### 5.8 Arguments

```cpp
// :227-236
struct Arguments {
  ElementA const* ptr_A;
  StrideA dA;
  ElementB const* ptr_B;
  StrideB dB;
  ElementBlockScale const* ptr_SFA;
  LayoutSFA layout_SFA;
  ElementBlockScale const* ptr_SFB;
  LayoutSFB layout_SFB;
};
```

比 per-tensor 多出 SFA/SFB 各一对（指针加布局）。注意这里没有 mma_promotion_interval 字段，因为 blockwise 的提升节奏完全由 scale 粒度算出（§2 的 ScalePromotionInterval），不需要用户传。ptr_SFA/SFB 指向 gmem 里的 scale 张量，layout_SFA/SFB 是它那套带 stride-0 广播的布局，§5.10 会拿它配合 filter_zeros 构出真实存储的 scale 张量。

### 5.9 Params 与 getTmaSFA

```cpp
// :239-295
struct Params {
  static auto getTmaSFA() {
    if constexpr (IsTmaLoadSFA) {
      return make_tma_copy(
        GmemTiledCopyScaleTMA{},
        make_tensor(static_cast<ElementBlockScale const*>(nullptr), filter_zeros(LayoutSFA{})),
        filter_zeros(SmemLayoutSFA{}(_,_,_0{})),
        Shape<Int<ScaleMsPerTile>, Int<1>>{},
        _1{});
    }
    else {
      return nullptr;
    }
  }
  ...
  using TMA_SFA = decltype(getTmaSFA());
  TMA_SFA tma_load_sfa;
  uint32_t tma_transaction_bytes = TmaTransactionBytes;
  ElementBlockScale const* ptr_SFA;
  LayoutSFA layout_SFA;
};
```

getTmaSFA 是一个 static 函数，按 IsTmaLoadSFA 在编译期二选一返回 TMA 描述符或 nullptr，TMA_SFA 就用 decltype 从它的返回类型推导—走 TMA 时是真正的 TMA 拷贝类型，不走时退化成 nullptr_t。这正是 §5.15 里必须用 if constexpr 的原因：tma_load_sfa 在非 TMA 配置下的类型是 nullptr_t，任何把它当 TMA 对象用的代码都会编译失败，必须靠 if constexpr 在假分支整个丢弃。

make_tma_copy 的几个参数值得看：gmem 张量用 filter_zeros(LayoutSFA{}) 构造，把广播维压掉，只对真实存储的 scale 做 TMA；smem 侧 filter_zeros(SmemLayoutSFA{}(_,_,_0{})) 取第 0 个 stage 的布局再去广播维；Shape<Int<ScaleMsPerTile>, Int<1>> 是 TMA box 的大小，一次搬 ScaleMsPerTile 个 scale、跨 1 个 K；最后的 _1 是 cluster 维度，scale 的 TMA 不做 multicast（§5.15 的 mcast_mask_sf 恒为 0）。Params 里除 TMA 描述符外还带 ptr_SFA/layout_SFA 的裸拷贝，供 cp.async 通道在 load_auxiliary 里直接按 gmem 访问。

### 5.10 to_underlying_arguments

```cpp
// :301-368
template <class ProblemShape>
static constexpr Params
to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args, void* workspace) {
  (void) workspace;
  auto problem_shape_MNKL = append<4>(problem_shape, 1);
  auto [M,N,K,L] = problem_shape_MNKL;
  auto ptr_SFA = reinterpret_cast<ElementBlockScale const*>(args.ptr_SFA);
  auto ptr_SFB = reinterpret_cast<ElementBlockScale const*>(args.ptr_SFB);
  Tensor tensor_sfa = make_tensor(ptr_SFA, filter_zeros(args.layout_SFA));
  Tensor tensor_sfb = make_tensor(ptr_SFB, filter_zeros(args.layout_SFB));
  Tensor tensor_a = make_tensor(ptr_A, make_layout(make_shape(M,K,L), args.dA));
  ...
  typename Params::TMA_SFA tma_load_sfa{};
  if constexpr (IsTmaLoadSFA) {
    tma_load_sfa = make_tma_copy(
        GmemTiledCopyScaleTMA{}, tensor_sfa,
        filter_zeros(SmemLayoutSFA{})(_,_,cute::Int<0>{}),
        Shape<Int<ScaleMsPerTile>, Int<1>>{}, _1{});
  }
  ...
  uint32_t transaction_bytes = transaction_bytes_mk + transaction_bytes_nk
                             + transaction_bytes_sfa + transaction_bytes_sfb;
  return { tma_load_a, tma_load_b, tma_load_sfa, tma_load_sfb,
           transaction_bytes, transaction_bytes_mk, transaction_bytes_nk,
           args.ptr_SFA, args.ptr_SFB, args.layout_SFA, args.layout_SFB };
}
```

这是 host 端的 Arguments→Params 转换。A/B 的处理和 per-tensor 一样，重点是 scale：tensor_sfa 用 filter_zeros(args.layout_SFA) 构造，把带 stride-0 广播的布局压成真实存储的 scale 张量，这样 make_tensor 出来的就是 (M/128, K/128, L) 这个真实规模的坐标视图，而不是 (M, K, L) 的广播视图。TMA 描述符用 if constexpr 按需构建，非 TMA 配置下 tma_load_sfa 保持默认构造的 nullptr 状态。返回的 Params 里 transaction_bytes 是四个部分之和（A、B、SFA、SFB），下面 §5.12 详述。workspace 在 blockwise mainloop 里同样用不到。

### 5.11 can_implement

```cpp
// :370-400
static bool can_implement(ProblemShape const& problem_shape, Arguments const& args) {
  constexpr int tma_alignment_bits = 128;
  ...
  constexpr int min_tma_aligned_elements_A = tma_alignment_bits / cutlass::sizeof_bits<ElementA>::value;  // = 16
  if (!check_alignment<min_tma_aligned_elements_A>(make_shape(M,K,L), StrideA{})) { ... }
  ...
  constexpr int min_tma_aligned_elements_S = tma_alignment_bits / cutlass::sizeof_bits<ElementBlockScale>::value;  // = 4
  if (IsTmaLoadSFA && !check_alignment<min_tma_aligned_elements_S>(args.layout_SFA)) { ... }
  if (IsTmaLoadSFB && !check_alignment<min_tma_aligned_elements_S>(args.layout_SFB)) { ... }
  return implementable;
}
```

对齐检查分三层。A/B 和 per-tensor 一样要求 16 元素对齐（FP8 128bit = 16 字节）。新增的是 scale 对齐：min_tma_aligned_elements_S = 128/32 = 4，即走 TMA 的 scale 张量要 4 个 float 对齐。这里的关键是 IsTmaLoadSFA 作为短路条件—只有 scale 真走 TMA 时才检查它的对齐，走 cp.async 时不对对齐做要求，与 §5.6 里 AlignmentSFA 降到 1 一致。逐元素 predicate 的 cp.async 能处理不对齐的部分 tile，TMA 的固定 box 则必须对齐。

### 5.12 常量与 transaction bytes

```cpp
// :402-413
static constexpr int K_PIPE_MAX = DispatchPolicy::Stages;
static constexpr int K_PIPE_MMAS = 1;
static constexpr uint32_t TmaTransactionBytesMK = cutlass::bits_to_bytes(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) * sizeof_bits<ElementA>::value);
static constexpr uint32_t TmaTransactionBytesNK = ...;
static constexpr uint32_t TmaTransactionBytesSFA =
      (IsTmaLoadSFA? cutlass::bits_to_bytes(ScaleMsPerTile * sizeof_bits<ElementBlockScale>::value): 0);
static constexpr uint32_t TmaTransactionBytesSFB =
      (IsTmaLoadSFB? cutlass::bits_to_bytes(ScaleNsPerTile * sizeof_bits<ElementBlockScale>::value): 0);
static constexpr uint32_t TmaTransactionBytes = TmaTransactionBytesMK + TmaTransactionBytesNK + TmaTransactionBytesSFA + TmaTransactionBytesSFB;
```

这个总和被塞进 mainloop_pipeline_params.transaction_bytes（kernel 层），再由 producer_acquire 里的 full_barrier_ptr_[stage].arrive_and_expect_tx(params_.transaction_bytes) 使用（sm90_pipeline.hpp:516）。必须加的原因是 arrive_and_expect_tx(bytes) 的语义是"预期这个 stage 会通过 TMA 到达 bytes 字节，全部到齐屏障才翻转"。若只算 A+B 而漏掉走 TMA 的 scale，scale 的 TMA 落地时不参与记账，屏障会在 A/B 到齐时提前放行，消费者可能在 scale 还没到就去读。

两种 scale 通道各自记账、互斥：走 TMA 的那一路字节计入 TmaTransactionBytesSFA/SFB，由 TMA 单元完成 transaction 记账（此时 aux warp 主循环空转）；走 cp.async 的那一路记 0，改由 load_auxiliary 里的 cpasync_barrier_arrive_noinc 补一次到达（§5.16）。K_PIPE_MAX = Stages、K_PIPE_MMAS = 1 与 per-tensor 相同，含义也一样—流水最多 Stages 拍、任意时刻只留 1 条 wgmma 在飞；不过 blockwise 的 mma 里这个 1 实际上被 warpgroup_wait<0> 覆盖（§7.6），这点后面再讲。

### 5.13 prefetch_tma_descriptors

```cpp
// :415-427
static void prefetch_tma_descriptors(Params const& mainloop_params) {
  cute::prefetch_tma_descriptor(mainloop_params.tma_load_a.get_tma_descriptor());
  cute::prefetch_tma_descriptor(mainloop_params.tma_load_b.get_tma_descriptor());
  if constexpr (IsTmaLoadSFA) {
    cute::prefetch_tma_descriptor(mainloop_params.tma_load_sfa.get_tma_descriptor());
  }
  if constexpr (IsTmaLoadSFB) {
    cute::prefetch_tma_descriptor(mainloop_params.tma_load_sfb.get_tma_descriptor());
  }
}
```

A/B 的描述符照旧预取。scale 那两个用 if constexpr 包起来：走 TMA 才预取，走 cp.async 时 tma_load_sfa 是 nullptr_t、没有 get_tma_descriptor 方法，普通 if 会编译失败。这一段是 §5.9 里 if constexpr 必要性的第一个直接体现。

### 5.14 load_init

```cpp
// :434-470
template <class ProblemShape_MNKL>
CUTLASS_DEVICE auto
load_init(ProblemShape_MNKL const& problem_shape_MNKL, Params const& mainloop_params) const {
  auto [M,N,K,L] = problem_shape_MNKL;
  Tensor mA_mkl = mainloop_params.tma_load_a.get_tma_tensor(make_shape(M,K,L));
  Tensor mB_nkl = mainloop_params.tma_load_b.get_tma_tensor(make_shape(N,K,L));
  Tensor gA_mkl = local_tile(mA_mkl, TileShape{}, make_coord(_,_,_), Step<_1, X,_1>{});
  Tensor gB_nkl = local_tile(mB_nkl, TileShape{}, make_coord(_,_,_), Step< X,_1,_1>{});
  auto mSFA_mkl = [&]() {
    if constexpr (IsTmaLoadSFA) {
      return mainloop_params.tma_load_sfa.get_tma_tensor(shape(filter_zeros(mainloop_params.layout_SFA)));
    }
    else {
      return make_tensor(make_gmem_ptr(mainloop_params.ptr_SFA), mainloop_params.layout_SFA);
    }
  }();
  auto mSFB_nkl = [&]() { /* 同理 */ }();
  return cute::make_tuple(gA_mkl, gB_nkl, mSFA_mkl, mSFB_nkl);
}
```

这个函数返回四元组，比 per-tensor 多了 mSFA_mkl、mSFB_nkl。A/B 的 tile 化和 per-tensor 一样。重点是 scale 的两个立即调用 lambda：走 TMA 时用 get_tma_tensor 从描述符反构坐标视图，视图的 shape 是 filter_zeros(layout_SFA) 即真实存储规模；走 cp.async 时直接用 make_gmem_ptr(ptr_SFA) 配 layout_SFA 构一个普通 gmem 张量。两条分支返回类型不同（TMA 张量 vs 普通张量），又必须在一个 auto 变量里落地，所以套立即调用 lambda 让 auto 在分支内就地推导。返回的四个张量是 collective 与 kernel 层的契约，kernel 只透传。

### 5.15 load 与 IIFE 分派

```cpp
// :479-606
int lane_predicate = cute::elect_one_sync();
Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});
Tensor sSFA = make_tensor(cute::make_smem_ptr(shared_tensors.smem_SFA.data()), filter_zeros(SmemLayoutSFA{}));
Tensor sSFB = make_tensor(cute::make_smem_ptr(shared_tensors.smem_SFB.data()), filter_zeros(SmemLayoutSFB{}));
...
Tensor gSFA = local_tile(mSFA_mkl, make_tile(Int<ScaleMsPerTile>{}, Int<1>{}), make_coord(m_coord,_,l_coord));
Tensor gSFB = local_tile(mSFB_nkl, make_tile(Int<ScaleNsPerTile>{}, Int<1>{}), make_coord(n_coord,_,l_coord));
Tensor tAgA = block_tma_a.partition_S(gA);  Tensor tAsA = block_tma_a.partition_D(sA);
Tensor tBgB = block_tma_b.partition_S(gB);  Tensor tBsB = block_tma_b.partition_D(sB);
auto [tAgA_SFA, tAsA_SFA] = [&]() {
  if constexpr (IsTmaLoadSFA) {
    auto block_tma_sfa = mainloop_params.tma_load_sfa.get_slice(cluster_local_block_id.y);
    Tensor tAgA_SFA_ = block_tma_sfa.partition_S(gSFA);
    Tensor tAsA_SFA_ = block_tma_sfa.partition_D(sSFA);
    return cute::make_tuple(tAgA_SFA_, tAsA_SFA_);
  }
  else {
    return cute::make_tuple(0, 0);
  }
}();
```

load 是真正发 TMA 的地方，整段在 lane 0 里执行。A/B 的 smem 视图、cluster 坐标、get_slice、tile 化、partition 与 per-tensor 逐句一致。新增的是 scale 的两套 partition。sSFA/sSFB 用 filter_zeros(SmemLayoutSFA{}) 建视图，压掉广播维只留真实 scale；gSFA 用 local_tile 把 gmem 上的 scale 按 (ScaleMsPerTile, 1) 切块，即每次取一个 k_tile 对应的 ScaleMsPerTile 个 scale。

scale 的 TMA partition 包在立即调用 lambda 里。if constexpr 在这里是必需的，因为 tma_load_sfa 在 IsTmaLoadSFA 为假时类型退化为 nullptr_t（见 §5.9 的 getTmaSFA() 返回 nullptr）。写成普通 if 的话，假分支里的 partition_S 照样实例化，编译器会去找 nullptr_t 上不存在的成员。if constexpr 在编译期丢弃假分支，假分支代码不参与实例化。

套一层 lambda 是因为两个分支的返回类型不同：真分支是 cute::Tensor<...>，假分支是 (int, int)。C++ 里变量必须有编译期固定的类型，无法先在外面声明 auto tAgA_SFA; 再在 if constexpr 里赋值。而且真分支的类型由 block_tma_sfa.partition_S(gSFA) 决定，block_tma_sfa 是分支内的局部对象，外部拼写不出这个类型。IIFE 把"能推出类型的代码"关进 lambda，让 auto 在 lambda 内部就地推导返回类型，再把结果整体带出到外层作用域。else 分支返回的 (0, 0) 是两个值为 0 的 int，唯一作用是让结构化绑定的类型推导在假分支下也成立；下游用到它们的地方同样包在 if constexpr (IsTmaLoadSFA) 里，这些 int 永不会被当作张量解引用。

```cpp
// :559-605 主循环
for ( ; k_tile_count > 0; --k_tile_count) {
  pipeline.producer_acquire(smem_pipe_write);
  int write_stage = smem_pipe_write.index();
  BarrierType* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
  if (lane_predicate) copy(mainloop_params.tma_load_a.with(*tma_barrier, mcast_mask_a), tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage));
  if (lane_predicate) copy(mainloop_params.tma_load_b.with(*tma_barrier, mcast_mask_b), tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,write_stage));
  if constexpr (IsTmaLoadSFA) {
    if (lane_predicate) copy(mainloop_params.tma_load_sfa.with(*tma_barrier, mcast_mask_sf), tAgA_SFA(_,_,_,*k_tile_iter), tAsA_SFA(_,_,_,write_stage));
  }
  if constexpr (IsTmaLoadSFB) { /* tma_load_sfb 同理 */ }
  ++k_tile_iter;
  ++smem_pipe_write;
}
```

主循环每拍：producer_acquire 锁写 stage、取 barrier、发 A/B 的 TMA、按 if constexpr 发走 TMA 的 scale、推进。A/B 和走 TMA 的 scale 共用同一个 tma_barrier，合计到 TmaTransactionBytes 时屏障翻转。mcast_mask_a/b 由前面的 multicast 分支算出，mcast_mask_sf 在 scale TMA 路径保持初值 0（:555），即 scale 的 TMA 不做 multicast、只本 block 拉取，这和 scale 张量按 block 各取各段一致—不同 CTA 的 blockwise scale 本就不同，广播没有意义。走 cp.async 的那一路这里不发任何东西，留给 load_auxiliary。

### 5.16 load_auxiliary 与 cp.async 通道

```cpp
// :613-706
Tensor sSFA = make_tensor(cute::make_smem_ptr(shared_tensors.smem_SFA.data()), SmemLayoutSFA{});
Tensor iSFA_mkl = make_identity_tensor(shape(mainloop_params.layout_SFA));
Tensor gSFA_mkl = local_tile(mSFA_mkl, TileShape{}, make_coord(_,_,_), Step<_1, X,_1>{});
Tensor cSFA_mkl = local_tile(iSFA_mkl, TileShape{}, make_coord(_,_,_), Step<_1, X,_1>{});
TiledCopy scale_copy_a = make_tiled_copy(CopyAtomSFA{}, Layout<Shape<_32>>{}, Layout<Shape<_1>>{});
ThrCopy thr_scale_copy_a = scale_copy_a.get_slice(thread_idx);
...
for ( ; k_tile_count > 0; --k_tile_count) {
  pipeline.producer_acquire(smem_pipe_write);
  bool load_sfa = thread_idx < ScaleMsPerTile;
  Tensor tSFAcSFA_compact = filter_zeros(tSFAcSFA_k(_,_,_,*k_tile_iter));
  for (int i = 0; i < size(tSFApSFA); ++i) {
    tSFApSFA(i) = load_sfa && elem_less(tSFAcSFA_compact(i), SFA_shape);
  }
  ...
  if constexpr (!IsTmaLoadSFA) {
    copy_if(scale_copy_a, tSFApSFA, filter_zeros(tSFAgSFA_k(_,_,_,*k_tile_iter)), filter_zeros(tSFAsSFA(_,_,_,write_stage)));
  }
  if constexpr (!IsTmaLoadSFA || !IsTmaLoadSFB) {
    pipeline.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive_noinc);
  }
  ++k_tile_iter;
  ++smem_pipe_write;
}
```

这是走 cp.async 那条 scale 通道的 producer，由 aux warp 执行。它用 make_tiled_copy 以 32 个线程为一组做拷贝（Layout<Shape<_32>>），每个线程负责一部分 scale 元素。逐元素 predicate 的逻辑：load_sfa = thread_idx < ScaleMsPerTile，只有前 ScaleMsPerTile 个线程参与，elem_less 判断该元素是否落在 scale 张量的真实边界内，这就是 cp.async 能容忍不对齐、能做部分 tile 的原因。copy_if 按 predicate 把 gmem 的 scale 拷进 smem，filter_zeros 压掉广播维。

producer_commit 用 cpasync_barrier_arrive_noinc：cp.async 那条通道的字节不算进 transaction bytes（§5.12 记为 0），要靠这个"到达但不增加预期字节数"的提交补一次 barrier 到达，让屏障在 A/B（及 TMA scale）到齐、且 cp.async 也算完成后才翻转。注意整段被 if constexpr (!IsTmaLoadSFA) 和 if constexpr (!IsTmaLoadSFB) 包住：当两路 scale 都走 TMA 时，copy_if 和 producer_commit 全部被编译期丢弃。

aux warp 的启用是纯编译期的。producer_warp_role 由物理 warp 号直接 cast 成枚举（ProducerWarpRole(warp_idx_in_warp_group)），是固定的硬件分派；pingpong 的 producer warpgroup 有 4 个 warp，枚举 Mainloop=0, Warp1=1, Epilogue=2, MainloopAux=3，于是 warp0 跑 load、warp3 跑 load_auxiliary。IsMainloopAuxiliaryLoadNeeded 只由 DispatchPolicy 类型决定：

```cpp
// sm90_gemm_tma_warpspecialized_pingpong.hpp:137
static constexpr bool IsMainloopAuxiliaryLoadNeeded =
    detail::HasAuxiliaryLoad_v<typename CollectiveMainloop::DispatchPolicy>;
```

dispatch_policy.hpp 对 MainloopSm90TmaGmmaWarpSpecializedBlockwiseFP8 和 array-blockwise 两个 policy 把 HasAuxiliaryLoad 特化为 true_type，其余默认 false_type。所以只要用 blockwise FP8 这套 policy 就多开一个 aux warp，和运行期参数、problem size 都无关。aux warp 的骨架常驻，是为了让一套 kernel 结构覆盖多种粒度组合，具体哪一路真加载由 if constexpr 逐句裁剪。全 TMA 时 aux warp 虽进了 load_auxiliary、跑了 partition（纯寄存器和元数据计算，不碰 gmem），主循环体却是空转 k_tile_count 次后退出，没有任何真实加载，producer 事件配额也被压到 1（§5.5 的 NumProducerThreadEvents = 1）。

### 5.17 load_tail

```cpp
// :709-725
CUTLASS_DEVICE void
load_tail(MainloopPipeline pipeline, PipelineState smem_pipe_write) {
  int lane_predicate = cute::elect_one_sync();
  if (lane_predicate) {
    pipeline.producer_tail(smem_pipe_write);
  }
}
```

与 per-tensor 完全相同：产者发完所有 k_tile 后等所有 stage 被消费者释放，防止 CTA 过早退出 cluster 导致别处的 multicast 落空。blockwise 没有在这里加任何收尾逻辑。

### 5.18 scale_if_needed 包装

```cpp
// :727-759
template <class AccumSlice, class EngineAccum, class LayoutAccum, class ScaleFactor>
CUTLASS_DEVICE
void scale_if_needed(AccumSlice & accum, GmmaFP8Accumulation<EngineAccum, LayoutAccum>& accumulation, ScaleFactor scaleFactor) {
  if constexpr (ScalePromotionInterval != 4) {
    accumulation.scale_if_needed(accum, scaleFactor);
  }
  else {
    // avoid unnecessary tests when granularity is the finnest
    accumulation.scale(accum, scaleFactor);
  }
}
```

这是 mainloop 包在 GmmaFP8Accumulation 外面的一层薄壳，有两个重载（单 scale、双 scale）。它按 ScalePromotionInterval 是否等于 4 分两条路：SPI == 4 时每个 k_tile 恰好消耗一个完整 scale，promotion 必然发生、无需判断计数，直接调无条件的 scale（内部就是 scale_core）；SPI != 4 时才调带计数判断的 scale_if_needed。这是对最常见配置 granularityK = tileK = 128（SPI = 4）的一个编译期特化，省掉每拍的计数比较。两个重载分别对应单方 scale 和双方都大于 1 的场合，§7.4 会看具体调用点。

## 6. pipeline 值传递下的同步

load 和 load_auxiliary 都以值传递接收 MainloopPipeline 和 PipelineState，看起来每个函数内部都是独立副本，实际同步靠的是副本共享同一块 smem。PipelineTmaAsync 的成员只有指针：

```cpp
// sm90_pipeline.hpp:495-499
uint32_t dst_blockid_ = 0;
uint32_t is_signaling_thread_ = 0;
FullBarrier *full_barrier_ptr_  = nullptr;
EmptyBarrier *empty_barrier_ptr_ = nullptr;
Params params_;
```

构造函数把 full_barrier_ptr_ 指向 storage.full_barrier_[0]，storage 是 smem 里的屏障数组。按值拷贝 pipeline 时拷走的是两个指向同一块 smem 的地址，副本和原件指向物理上同一个屏障。对 full_barrier_ptr_[stage].arrive_and_expect_tx(...) 的操作改的是 smem 屏障本体。

PipelineState（sm90_pipeline.hpp:171）是 index_、phase_、count_ 三个整数，operator++ 里 index_ 绕回 Stages 时 phase_ ^= 1。它描述"当前操作第几个 stage、期待哪个 phase"，是各 warp 自己的工作进度，本就该各自独立，按值传递没有副作用。

三条 producer 路径（主 producer 的 load、aux warp 的 load_auxiliary）不需要互相同步游标，它们同步的是屏障本身：都 producer_acquire 在 empty_barrier_[stage] 上等消费者释放，干完都 producer_commit 在同一个 full_barrier_[stage] 上记账。只要吃的 stage 序列一致（同一初始 PipelineState、同样 advance(k_tile_count)），就以同样的 phase 序落到同一屏障的同一轮。同步靠共享屏障加一致的游标推演，而不是共享游标变量。consumer warpgroup 同样只拿指针副本，consumer_wait 在同一个 full_barrier 上 wait(phase)。

## 7. mma 里的 M 维分块与 scale 施加

### 7.1 mma 签名与 smem 广播布局

```cpp
// :766-805
template <class FrgTensorC>
CUTLASS_DEVICE void
mma(MainloopPipeline pipeline, PipelineState smem_pipe_read, FrgTensorC& accum,
    int k_tile_count, int thread_idx, TensorStorage& shared_tensors, Params const& mainloop_params) {
  ... 四条 static_assert ...
  Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
  Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});
  Tensor sSFA = make_tensor(cute::make_smem_ptr(shared_tensors.smem_SFA.data()), make_layout(
      make_shape(get<0>(shape(SmemLayoutSFA{})), get<1>(TileShape{}),
                 make_shape(get<1>(shape(SmemLayoutSFA{})), get<2>(shape(SmemLayoutSFA{})))),
      make_stride(get<0>(stride(SmemLayoutSFA{})), _0{},
                  make_stride(get<1>(stride(SmemLayoutSFA{})), get<2>(stride(SmemLayoutSFA{}))))
    ));  // (BLK_M,BLK_N,(BLK_K,P))
```

签名与静态断言和 per-tensor 一样（accum 在寄存器、smem 布局 rank 3、SmemCopyAtom 必须 void）。重点是 sSFA 的重建：它把 smem 里的 scale 重新解读成一个 (BLK_M, BLK_N, (BLK_K, PIPE)) 的视图，其中 BLK_N 方向的 stride 是 _0{}——即 SFA 沿 N 方向完全广播。这一手是为了让 sSFA 能直接喂给 tiled_mma 的 partition_C 去和累加器逐元素对齐：累加器是 (M, N) 二维的，SFA 本来只有 M 方向的 scale，通过把 N 方向设成 stride 0，SFA 就被"复制"到每一列，partition_C 切出来的 scale 张量形状才和累加器匹配。sSFB 对称，把 BLK_M 方向设成 stride _0{}。

这解释了为什么后面 §7.3 说"scale 施加在累加器而非 WGMMA"：scale 根本不进 WGMMA 指令，它是在 WGMMA 之后对累加器做的逐元素乘加，靠 partition_C 把广播后的 scale 张量和累加器元素一一对齐。

### 7.2 tiled_divide 分块与 NumSplitsM 循环

```cpp
// :864-871
using NumSplitsM_Scale = cute::conditional_t<ScaleMsPerTile == 1, _1, NumSplitsM>;
static constexpr int ScaleMsPerWave = ScaleMsPerTile == 1 ? 1 : ScaleMsPerTile / NumSplitsM{};
auto accum_tiled   = tiled_divide(accum, cute::tuple<_1, NumSplitsM>{});
auto tCrA_tiled    = tiled_divide(tCrA,  cute::tuple<_1, NumSplitsM>{});
auto tCsSFA_tiled  = tiled_divide(tCsSFA,  cute::tuple<_1, NumSplitsM_Scale>{});
auto tCrSFA_tiled  = tiled_divide(tCrSFA,  cute::tuple<_1, NumSplitsM_Scale>{});
auto tCrSFB_tiled  = tiled_divide(tCrSFB,  cute::tuple<_1, NumSplitsM_Scale>{});
```

tiled_divide(layout, tiler) 等于 zipped_divide 之后解包第二组模式（layout.hpp:1621），产出形状是 ((tile 模式), (grid 模式))。这里 tile 因子是 tuple<_1, NumSplitsM>，第 2 维（MMA_M）被沿 M 切成 NumSplitsM 块，其余维不动，于是 accum_tiled(m_split, _, _, _) 就取出第 m_split 个 M 分块。tCsSFA、tCrSFA、tCrSFB 用 NumSplitsM_Scale 因子。

NumSplitsM = get<0>(TileShape)/128（:208，且 static_assert 只能 1 或 2）。这里的 128 是一个 warpgroup 天然覆盖的 M 行数，与 ScaleGranularityM 无关。tileM=128 时 NumSplitsM=1，tileM=256 时是 2。NumSplitsM_Scale 的判断是：ScaleMsPerTile == 1 时（整个 M 方向只有一个 scale）取 _1 不拆，否则取 NumSplitsM。ScaleMsPerWave = ScaleMsPerTile / NumSplitsM 是每波分到几个 M scale。当 NumSplitsM=1 时，NumSplitsM_Scale 无论 ScaleMsPerTile 是多少都是 _1，此时 tiled_divide 用因子 1 属于退化分块，多出一个长度 1 的尾维但内容原样。

分块后按 for (int m_split = 0; m_split < NumSplitsM; ++m_split) 循环（:899-975），每轮取出自己那段 tCrA_local、tCrSFA_local、accum_local，做 K 方向 WGMMA，再各自施加该段的 scale。按 m_split 拆开是为了让每个 M 段在自己的累加器上独立做 MMA、独立做 scale，因为 scale 沿 M 方向可以不同（blockwise 的 M 粒度），不同 M 行段要乘各自的 sfa。NumSplitsM=1 时循环只跑一次，is_last 恒真，逻辑退化成不分块，与 NumSplitsM=2 共用同一份代码。

SFB 的 scale 在循环外取一次（:896），因为 B 的 scale 沿 N 方向、与 M 无关，整个 tile 所有 M 段共用一份，搬一次即可。SFA 沿 M 变，所以 copy(tCsSFA_tiled(m_split,...), tCrSFA_local) 在循环内逐段搬。

### 7.3 scale 施加在累加器而非 WGMMA

FP8 blockwise 的 scale 粒度沿 M 取 32 这类细粒度时，并不存在"一个 WGMMA 要吃两个 scale"的问题，因为 scale 不进入 WGMMA 指令内部。§7.1 已经看到 sSFA 沿 N 的 stride 为 0，scale 被广播到每一列，喂给 partition_C 与累加器对齐。

scale 的实际施在 fp8_accumulation.hpp 的 scale_core：

```cpp
// fp8_accumulation.hpp:81-87
void scale_core(TensorAccumOrig &accum_, ElementAccumulator const &scale) {
  for (int i = 0; i < size(accum_); ++i) {
    accum_(i) += accum_temp_(i) * scale;
  }
}
```

size(accum_) == size(accum_temp_)，accum_ 是整个累加器的寄存器片段，scale 逐累加器元素相乘，作用在 WGMMA 之后的 FADD/FFMA 上。WGMMA 阶段（:921-925 的 cute::gemm(...)）完全不知道 scale 的存在，只是把 fp8 的 A、B 做矩阵乘丢进 accumulation()。

所以 WGMMA 的 M 维是固定的 m64 原子（每 warpgroup 64×2=128 行），与 scale 粒度解耦。scale 粒度取 32 时，ScaleMsPerTile = tileM/32 个 M scale 被塞进 tCrSFA_local 的 MMA_M 维，scale_core 逐元素乘时通过 CuTe 的 partition_C 让 scale 张量和累加器元素一一对齐，不同 M 区间的元素各自取到对应的 scale。WGMMA 内部一行一个 fp8 点积不变，随后 128 行里不同的 32 行段各自乘各自的 scale。

### 7.4 主循环把 scale 乘进累加器

主循环（:884-1076）每个 k_tile 做的事：

```cpp
// :896  从 smem 把 SFB 读到寄存器
copy(tCsSFB(_,_,_,make_coord(_0{}, read_stage)), tCrSFB);

for (int m_split = 0; m_split < NumSplitsM{}; ++m_split) {
    // :904  把 SFA 也读到寄存器（按 m_split 切片）
    copy(tCsSFA_tiled(m_split, _, _, _, make_coord(_0{}, read_stage)), tCrSFA_local);

    // :914  每次提升后清零临时累加器
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;

    // :918-925  发 WGMMA（写 accumulation() = accum_temp）
    warpgroup_arrive();
    for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        cute::gemm(tiled_mma, tCrA_local(_,_,k_block,read_stage),
                   tCrB(_,_,k_block,read_stage), accumulation());
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
    }
    warpgroup_commit_batch();

    // :931-947  预合并：把一方的标量 scale 先吸收进另一方的张量
    if constexpr (ScaleMsPerWave == 1 && ScaleNsPerTile == 1) {
        tCrSFA_local(_0{}) = tCrSFA_local(_0{}) * tCrSFB(_0{});   // 都标量：直接相乘成一个标量
    }
    // ScaleMsPerWave>1、NsPerTile==1：sfb 标量乘进每个 sfa 元素；反之同理

    warpgroup_wait<0>();

    // :957-969  关键：把 accum_temp * scaleA * scaleB 累加到主 accum
    if constexpr (ScaleMsPerWave == 1 && ScaleNsPerTile == 1) {
        ElementBlockScale scale_ab = tCrSFA_local(_0{});
        scale_if_needed(accum_local, accumulation, scale_ab);     // accum += accum_temp * scale_ab
    } else if constexpr (ScaleMsPerWave > 1 && ScaleNsPerTile > 1) {
        scale_if_needed(accum_local, accumulation, tCrSFA_local, tCrSFB_local);  // 逐元素
    }
}
```

scale_if_needed（§5.18）最终落到 GmmaFP8Accumulation 的 FFMA 版 scale_core：accum += accum_temp × scaleA × scaleB。它是 per-tensor 的 promote_if_needed（纯累加）在 blockwise 里的替代，提升的同时把 scale 乘进去。

这里的精妙之处在于 scale 的相乘时机：它在"提升"时乘，与每次 MMA 后立刻相乘不同。因为 ScalePromotionInterval（= K 粒度 / MMA 原子 K）正好等于 accum_promotion_interval，多少次 MMA 对应一个 block scale，就多少次 MMA 提升一次。这样每次提升时，accum_temp 里累加的恰好是同一个 128×K_block 块的乘积和，乘上对应的 scale 就是这个 block 的真实贡献，加到主累加器里。数学上

```
accum = Σ_blocks ( scale_a[block] * scale_b[block] * Σ_{k in block} A[:,k]*B[k,:] )
```

这正是 blockwise 量化的正确公式，每个 block 的乘积和用 FP32 临时累加（精度好），乘上 scale 后再加到主累加器。

预合并（:931-947）只有三个分支，按 ScaleMsPerWave 和 ScaleNsPerTile 的取值编译期选一条：两者都为 1 时把 A、B 两个标量乘成一个标量；一方大于 1 时把另一方的标量吸收进这一方的张量（逐元素 filter_zeros 循环）。两者都大于 1 时无从预合并，跳过这一段。预合并的意义是省寄存器：若两边都是张量，scale_core 要同时持有两份 scale 张量做双乘；能合并成一份时只留一份。

施加 scale 的四组 if constexpr（:957-969）覆盖全部组合：两者都为 1 时传合并后的单个标量 scale_ab；一方大于 1 时传那方的张量；都为张量时同时传两个，由 scale_core 的 FFMA 逐元素把 accum_temp × sfa × sfb 加进 accum。

### 7.5 ScaleOut 的语义与 SPI 分支

Prologue 先设 tiled_mma.accumulate_ = GMMA::ScaleOut::Zero（:861），意思是这次 MMA 丢弃 C 端的旧值，只从零开始累加，把 accum_temp 当作本轮求和的起始点。

ScaleOut::One 放在 k_block 循环体内（:924），看上去是每轮都重复赋值，其实只有 k_block=0 之后那一次真正从 Zero 翻成 One。也可以改成循环外先设一次 One、让 k_block 从 1 起算，但那样要额外单独处理 k_block=0 这一拍。现在把 k_block=0 的特殊性留在循环入口之前（Zero 已在循环外设好），循环体末统一赋值 One，不必在循环里判断 k_block 是否为 0，是纯粹的写法化简，与"只在首个 k_block 后翻一次"等价。

if constexpr (ScalePromotionInterval != 4)（:907-915）不是死代码。SPI = granularityK / 32，受五条断言约束：SPI % 4 == 0、SPI >= tileK/32、SPI % (tileK/32) == 0 等。granularityK 取最小值 128、tileK=128 时 SPI=4，走 else 分支（无脑清零，因为每个 k_tile 恰好消耗一个完整 scale）；granularityK 取 256、512 时 SPI=8、16，走 if 分支，此时一个 scale 横跨多个 k_tile，需要靠 prepare_if_needed 决定本拍是否清零、以及尾部的 scale_residue_if_needed 结算残留部分和。两个分支都活，取决于配置。

### 7.6 filter_zeros 与全等待

scale 计算里出现 filter_zeros（:938-939）。filter_zeros(t) 等价于 filter_zeros(t, t)（int_tuple.hpp:541-560），把 tuple 里步长为 0 的元素替换成 1，其余保留。tCrSFA_local 经过 tiled_divide 和沿 N 的广播后，layout 里带着 _0{} 步长（broadcast 维）。直接按 size() 遍历会重复访问同一个 scale；filter_zeros 给出"去 0 步长"的紧凑视图，size() 是真正独立元素的个数，避免对广播维做无效重复乘法。

warpgroup_wait<0>（:950、:1039）恒为 0，与 per-tensor mainloop 故意留 warpgroup_wait<K_PIPE_MMAS> 让 wgmma 在飞的做法不同。这里必须等满：wgmma 一结束就要拿 accum_temp 做 scale_if_needed，正是逐元素 FFMA 读 accum_temp_；不等的话读到尚未写回的值。scale_core 内部本身也有一句 warpgroup_wait<0>（fp8_accumulation.hpp:71）。所以这个 kernel 的并行度全靠 warp specialization 加 pipeline stage（producer 预取下一 tile 与 consumer 算当前 tile 重叠），MMA 指令之间在这个循环里是串行的，这是 FP8 低频精度累加、需要周期 scale 的固有代价。

### 7.7 尾 tile 展开

主循环写成 for ( ; k_tile_count > 1; --k_tile_count)（:885），只算到剩一个 k_tile 为止，随后 if (k_tile_count)（:977）处理最后一个。这是 peel-out 展开：尾块逻辑与循环体几乎一致（consumer_wait、搬 scale、mma、commit、wait、scale），差别在循环体里两处 if (is_last) 内嵌的 pipeline 索引推进（++smem_pipe_read、++smem_pipe_release）在尾段被省掉，因为没有下一个 tile 了。把终止条件从热循环里剥出去，让主循环体干净、可预测，是 CUTLASS mainloop 的常规手法。尾段末尾那段 scale_residue_if_needed（:1057-1071）只在 SPI != 4 时存在，收尾结算 mma_count_ 里尚未 scale 的残留，SPI==4 时每 tile 整除无残留，整段被 if constexpr 剥掉。mma_tail（:1081-1082）在 blockwise 里是空函数，因为尾 tile 的逻辑已经在主循环之后的 if (k_tile_count) 段里直接处理掉了，不需要额外的收尾释放。

## 8. 寄存器预算与 cooperative 调度

FP8 需要主累加器 accum 加临时累加器 accum_temp 两份寄存器，这是决定它能用哪种调度的关键。以 cooperative 的 256×128 为例。RegsPerThread = size<0>(TileShape) * size<1>(TileShape) / NumMMAThreads = 256*128/256 = 128，主累加器每线程 128 个寄存器。accum_temp = make_fragment_like(accum_tiled(_0{}, _, _, _)) 只取一个 M 分块，即 128/2 = 64 个。合计 192，而 RegsPerThread = 128 < 208（非 heavy）时 MmaRegisterRequirement = 232，放得下。

省寄存器是两个机制叠加。其一，cooperative 用 AtomLayoutMNK = Shape<_2,_1,_1>，2 个 warpgroup（256 线程）沿 M 各拿一半协作同一张 tile，主累加器被摊薄。其二，accum_temp 只占一个可复用的 M 分块：整个 for m_split 循环共用同一个 accumulation()，m_split=0 写满 accum_temp 后 scale 进 accum_local[0]，m_split=1 时清空重用同一块，所以临时寄存器是一个分块（64）而非整份（128）。

pingpong 相反：NumMmaWarpGroups=2 但每个 warpgroup 各吃一整张独立 tile（流水），NumMMAThreads=128 是每 warpgroup 的，主累加器未被 256 线程摊薄。于是：

| 配置 | 主 accum | accum_temp | 合计 | 预算约 232/240 |
|---|---|---|---|---|
| pingpong 128×128 | 128 | 128 | 256 | 超 |
| pingpong 256×128 | 256 | 256 | 512 | 超 |
| coop 128×128 | 64 | 64 | 128 | 放得下 |
| coop 256×128 | 128 | 64 | 192 | 放得下 |

pingpong 在 128×128 就要 256，超过上限，NumSplitsM 最多 2 也拿不到"减半"好处，因为主累加器本身没被摊薄。非 blockwise 的 FP8 更甚，accm_temp = make_fragment_like(accum)（sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp:484）连 accum_temp 复用都没有，是全量副本。

API 层 CUTLASS 确实暴露了 KernelTmaWarpSpecializedPingpongFP8Blockwise（dispatch_policy.hpp:131），builder 也接受，寄存器压力才是真正的限制：常规 tile 上算出的需求量超出上限，只有极窄的退化 tile 才塞得下。Example 54 和 67 里的 FP8 都选 KernelTmaWarpSpecializedCooperative，实践上 FP8 blockwise 基本是 cooperative-only。NumSplitsM=2 首先是寄存器分压手段，顺带才带来支持每 128 行不同 scale 的能力。

## 9. Epilogue 不再处理 block scale

blockwise 版本里，scale_a × scale_b（block scale）已经在 mainloop 乘进累加器了。epilogue 收到的是已经反量化的 FP32 累加器，所以只需做 alpha×acc + beta×C、激活、若 D 是 FP8 再算 amax 加 scale_d 量化。Example 67 的 blockwise 版 ElementD = float，连量化都不用，epilogue 极简；groupwise 版 ElementD = bfloat16_t，epilogue 用 Sm90EVT<Sm90AccFetch> 几乎直通。

这和 per-tensor 的 epilogue 形成对照：per-tensor 里 scale_a × scale_b 合并进 alpha，epilogue 仍是主要的反量化发生地；blockwise 把这些工作前移到 mainloop 的提升阶段，epilogue 只剩输出侧的处理。

## 10. 端到端执行流程

主机端（Example 67 blockwise）：

```
1. 定义类型：ElementA/B = float_e4m3_t, ElementBlockScale = float, ElementD = float
2. 配置 scale 粒度：sm90_trivial_blockwise_scale_config(TileShape{128,128,128})
   → Sm90BlockwiseScaleConfig<128,128,128>
   → LayoutSFA = ((128, M/128),(128, K/128),L)，内层 stride=0 广播
3. 选 schedule：KernelTmaWarpSpecializedCooperativeFP8Blockwise
4. CollectiveBuilder 构建：
   a. builder 匹配 blockwise 分支 → DispatchPolicy = MainloopSm90TmaGmmaWarpSpecializedBlockwiseFP8
   b. ss_op_selector<float_e4m3_t, float_e4m3_t, float, TileShape> → 选 wgmma...f32.e4m3.e4m3
   c. mainloop Arguments 形态：StrideA/B 变成 StridePair<Stride, LayoutSF>
5. 初始化数据：
   a. A/B 填 [-2,2] 随机 float → 写入 float_e4m3_t 时隐式量化成 FP8
   b. blockscale_tensor_A/B 填 [-1,1] 随机（真实场景应 = absmax(block)/fp8_max）
   c. layout_SFA/SFB 用 tile_atom_to_shape_SFA/SFB 算出
6. 组装 Arguments：mainloop 含 ptr_A/B/SFA/SFB + layout_SFA/SFB；epilogue 含 alpha/beta/scale_a/b/c/d
7. gemm.initialize() → to_underlying_arguments() 构建 TMA descriptor（A/B/SFA/SFB）
8. gemm.run() → 启动 kernel
```

设备端（blockwise kernel 每个 CTA）：

```
Warp 0 (Producer):
  for each k_tile:
    producer_acquire / producer_get_barrier
    TMA 加载 A、B → smem_A/B[stage]
    若走 TMA：TMA 加载 SFA、SFB → smem_SFA/B[stage]（同 barrier）
    ++smem_pipe_write
  load_tail → producer_tail
Warp 3 (MainloopAux, 仅 cp.async 路径有真实工作):
  用 cp.async 加载走非 TMA 通道的 scale → smem_SFA/B[stage]
  producer_commit(cpasync_barrier_arrive_noinc)

Warp Group 1 (Consumer, Cooperative):
  for each k_tile:
    consumer_wait
    从 smem_SFB 读 scale 到 tCrSFB（循环外，N 方向与 M 无关）
    for m_split in NumSplitsM:
      从 smem_SFA 读本段 scale 到 tCrSFA_local
      若 SPI==4: accumulate_ = Zero  否则 prepare_if_needed 决定
      warpgroup_arrive
      for k_block in K:  wgmma.e4m3.e4m3 → accum_temp      (WGMMA 写临时累加器)
      warpgroup_commit_batch
      预合并 scaleA * scaleB（能合并时）
      warpgroup_wait<0>
      scale_if_needed: accum += accum_temp * scaleA * scaleB
      is_last: consumer_release + 推进 read/release
  尾部 tile：scale_residue_if_needed（仅 SPI != 4）

Epilogue (Consumer warp group):
  accum 已是反量化后的 FP32（含 block scale 贡献）
  Z = alpha * accum + beta * C + bias
  D = activation(Z)
  若 D 是 fp8: amax_d = max(|D|); D = scale_d * D; NumericConverter<fp8,float> 量化
  TMA store D → gmem
```

数据流：gmem A(fp8) → TMA → smem_A 和 gmem B(fp8) → TMA → smem_B 汇入 WGMMA → accum_temp(fp32)。SFA、SFB 两条链也从全局内存经 TMA 或 cp.async → smem_SFA/SFB → 寄存器 汇到同一个累加器，每 promotion interval 乘一次：accum += accum_temp × scaleA × scaleB，得到已反量化的 accum(fp32)。之后 accum → epilogue 做 alpha×acc + beta×C + bias → activation，若 D 是 fp8 再 scale_d 量化加 amax，最后 TMA store → gmem D(fp8/bf16/f32)。

## 结语

blockwise 相对 per-tensor 的一切复杂度，都来自那个要跟着 block 走的 scale 张量：

1. scale 不再是一个标量，于是多出 SFA/SFB 两个张量的加载，按规模在 TMA 与 cp.async 之间二选一，pipeline 记账要算上 scale 字节，kernel 还专开一个 aux warp 兜底 cp.async 通道。
2. promotion 间隔不再由用户随便接，而是由 scale 粒度反推：ScalePromotionInterval = ScaleGranularityK / 原子K，五条静态断言保证它和 k_tile 边界对齐，最小合法配置是 granularityK = tileK = 128。
3. 提升的语义从纯累加（promote_if_needed）变成乘加（scale_if_needed），scale 乘在每次提升时，天生对上 block 边界，数学上得到 Σ_blocks(scale_a×scale_b×Σ_{k in block} A·B)。
4. scale 施加在累加器而非 WGMMA 内部，与 M 维的 WGMMA 原子解耦，细粒度 scale 通过 partition_C 让 scale 张量与累加器元素一一对齐。
5. accum 加 accum_temp 两份寄存器加上必须等满的 warpgroup_wait<0>，让 FP8 blockwise 在常规 tile 上只能走 cooperative，pingpong 的寄存器预算塞不下。

掌握了 per-tensor 和 blockwise 这两个端点，介于其间的 groupwise（M 粒度=1）、sparse FP8、ptr-array/grouped FP8 等变体，都只是在这套骨架上调整 scale 粒度或叠加稀疏/分组维度。
