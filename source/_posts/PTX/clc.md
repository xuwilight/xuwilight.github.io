---
title: cluster launch control 指令
date: 2026-12-04 12:00:00
tags: [CUDA, PTX, Blackwell]
categories: [PTX 学习笔记]
description: 介绍 Blackwell 架构（SM100）新增的 clusterlaunchcontrol 指令，讲解 try_cancel 与 query_cancel 两组原语的语义，以及如何用它们实现硬件辅助的 CLC 动态持久化调度，并与 Hopper 的静态持久化调度逐项对比。
---


在 NVIDIA Blackwell 架构（如 B200，算力架构 SM100）中，CLC（Cluster Launch Control，簇启动控制）是一项新增的硬件级动态持久化调度机制。它把传统单 Tile 调度的负载均衡与可抢占性，和持久化 Kernel 的低启动开销与跨 Tile 流水线重叠这两个优势结合起来。

本文先讲 CLC 在 B200 上的运行机制，再把它与 Hopper（SM90）上经典的持久化 Kernel 静态调度逐项对比，最后附上两组 PTX 指令的详细说明和一个可运行的例子。

## CLC 的调度机制

在传统的非持久化 Kernel 中，有 N 个输出 Tile 就会启动 N 个 CTA，由硬件调度器（GigaThread Engine）按波次（Wave）派发。这种方式负载均衡好，但每个 Tile 都要重新支付流水线初始化（Prologue）、描述符设置等冷启动开销，也无法把前一个 Tile 的 Epilogue 与下一个 Tile 的 Mainloop 重叠。

CLC 的核心思想是硬件辅助的 **“工作窃取”** [Work Stealing](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html#work-stealing-with-cluster-launch-control)。

Kernel 启动时依然提交覆盖全部任务量的完整 Grid，但先启动的第一波常驻 Cluster 不会在算完一个 Tile 后退出，而是主动向硬件调度器发送请求，去取消（Cancel）队列中某个尚未启动的待调度 Cluster，并接管它的网格坐标（blockIdx / ClcID）继续计算。

### 核心 PTX 指令原语

CLC 依赖两组 SM100 新增的 PTX 指令。第一组是 `clusterlaunchcontrol.try_cancel`，异步发起窃取请求。

```ptx
clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes{.multicast::cluster::all}.b128 [addr], [mbar];
```

它向硬件调度器异步请求原子地取消一个尚未开始运行的 Cluster 启动，并把一个 16 字节（b128）的不透明（Opaque）响应结果写入共享内存的 [addr] 处，同时通过 mbarrier 的事务字节计数（tx_count = 16）通知完成。

第二组是 `clusterlaunchcontrol.query_cancel`，用于解码这个响应结果。

- clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 pred, response; 查询取消请求是否成功。
- clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {x, y, z, _}, response; 在成功时解码出被取消的那个 Cluster 中第一个 CTA 的 3D 网格坐标 (x, y, z)。

### 完整的运行时生命周期

一个启用 CLC 的 Kernel（以支持 2-CTA MMA 的多 CTA Cluster 为例）按以下步骤运行。

第一步是全量 Grid 启动与首块静态分配。Host 端直接按问题规模启动完整的 Grid，例如需要 1000 个 Tile 就启动覆盖 1000 个 Tile 的 Grid，无需关心 GPU 上实际有多少个 SM。硬件把它放入待启动队列，并把第一波 Cluster 派发到空闲的 SM 上。每个已启动的 Cluster 直接复用自身的原生 blockIdx 作为第一个任务坐标，因此第一个 Tile 没有任何 CLC 查询延迟。

第二步是单一线程发起异步请求并用 mbarrier 追踪事务。在运行当前 Tile 的同时，整个 Cluster 中只有选举出的 1 个线程（通常在 CTA 0 的 Scheduler Warp 中）发起 try_cancel。多个线程同时调用 try_cancel 会导致一次性取消多个未启动的 Cluster。在发起前需要通过 mbarrier 注册预期的 16 字节异步传输（expect_tx = 16），机制与 TMA 异步拷贝非常相似。

第三步是 Cluster 级硬件多播。B200 上经常使用 2x1x1 的 Cluster 配合 cta_group::2 双 CTA 协同执行 tcgen05.mma。当带有 `.multicast::cluster::all` 修饰符时，硬件调度器会把 16 字节的响应同时广播写入 Cluster 内所有 CTA 本地共享内存的相同偏移地址，并完成各个 CTA 本地 mbarrier 的事务计数。这里有一个约束，发起带有多播的 try_cancel 时必须保证 Cluster 内没有任何 CTA 已经提前退出，否则属于未定义行为。

第四步是同步等待与坐标还原。Cluster 内的工作线程在完成当前阶段或需要切换下一个 Tile 时，通过 `mbarrier.try_wait.parity` 等待 CLC 响应就绪。若 is_canceled == true，就用 get_first_ctaid 拿到被接管 Cluster 的起始 CTA 坐标 (x, y, z)。Cluster 内的每个 CTA 再加上自己在 Cluster 内的局部坐标或 Rank 偏移，即可算出各自负责的新输出 Tile 坐标，立刻进入下一个 Tile 的计算，完全省去了重新初始化线程块和硬件资源的开销。

第五步是终止条件与硬件抢占。is_canceled 返回 false 通常有两种原因。其一是任务耗尽，硬件启动队列中已经没有未启动的 Cluster。其二是高优先级抢占，GPU 上提交了一个更高优先级的 Kernel，硬件调度器拒绝继续向当前低优先级 Kernel 派发新任务，逼迫正在运行的 Cluster 在完成手头 Tile 后主动退出并让出 SM 资源；等高优先级 Kernel 运行完毕后，原 Grid 中尚未被取消也尚未运行的剩余 Cluster 会由硬件调度器重新拉起并完成收尾。

一旦观测到 is_canceled == false，Worker 必须立刻退出循环。在观测到失败后再次调用 try_cancel 或去读取 get_first_ctaid 都属于 PTX 未定义行为。

### CUTLASS SM100 Warp-Specialized 流水线中的 CLC

在 CUTLASS 对 B200 GEMM 的实现中，CLC 被设计成一条标准的生产者-消费者异步流水线（CLC Pipeline，深度通常为 2 级），以完全隐藏调度延迟。

生产者是 CTA 0 中的专用 Scheduler Warp，仅由其中 1 个线程发出 try_cancel，它可以提前若干周期为后续波次预请求 ClcID。消费者包括 Mainloop Load（TMA）Warp、MMA Warp、Epilogue Load Warp、Epilogue Warp，以及 Scheduler Warp 自己（它需要读取 is_canceled 状态来决定是否终止循环）。这样一来，TMA 预取下一块数据的准备动作甚至可以在上一个 Tile 还在计算时就拿到 ClcID，实现零气泡的 Tile 切换。

---

## 与 Hopper 静态持久化调度的对比

在 Hopper（SM90）架构的 CUTLASS 3.x 中，广泛采用的是静态持久化调度（Static Persistent Kernel）。它的做法是 Host 端先查询当前 GPU 的物理 SM 数量或最大并发 Cluster 数（num_persistent_clusters），Launch 时精确启动这么多数量的常驻 Cluster。在 Kernel 内部，每个 Cluster 维护一个软件线性索引，每次算完一个 Tile 后，通过纯粹的整型加法（linear_idx += num_persistent_clusters）静态计算出下一个要处理的 Tile 坐标，直到超出总 Tile 数后退出。

两者的核心区别如下表。

| 对比维度 | SM90 Persistent Static 调度 | B200 (SM100) CLC 动态调度 |
| :--- | :--- | :--- |
| Launch Grid 规模 | 按硬件资源启动（不超过最大并发 Cluster 数） | 按逻辑问题规模启动（总 Tile/Cluster 数，与 SM 数无关） |
| 任务分配机制 | 纯软件静态步长计算（如 Stride 循环） | 硬件调度器辅助的动态工作窃取（try_cancel） |
| SM 数量与资源感知 | 强依赖 Host 查询；受并发或资源分区影响大 | 完全硬件透明；无需感知真实可用 SM 数 |
| 负载均衡与 Tail Effect | 易出现负载不均和尾部拖尾效应 | 跑得快的 SM 自动多领任务，天然负载均衡 |
| 高优先级任务抢占 | 无法在 Tile 边界主动让出 SM，会阻塞高优任务 | 硬件通过返回失败优雅驱逐，1 到 2 个 Tile 内即可让出 SM |
| 软件实现与同步开销 | 调度指令开销几乎为零（仅整数 ALU 运算） | 需占用 SMEM 缓冲区、mbarrier 及 3-stage CLC 流水线 |
| L2 Cache 局部性 | 映射完全确定，Swizzling 策略对 L2 极其友好 | 并发窃取可能导致执行序轻度乱序，特定 shape 需调优或回退 Static |

下面展开五个核心差异。

### 对外部并发干扰、Green Contexts 及芯片 Floorsweeping 的适应性

SM90 Static 的痛点在于，在真实的推理与训练混部场景中，如果另一个并发 Kernel 占用了 100 个 SM 中的 20 个，或者使用了 CUDA Green Contexts 对 SM 做了空间切分，SM90 Static 如果仍按全部 SM 数量 Launch，多出来的常驻 CTA 只能排队等待，算完第一批后剩下的 Tile 分配就会出现严重失衡：部分 SM 干完就走，被占用的 SM 延后启动导致严重拖尾。因此在 SM90 上用 Green Contexts 必须修改 Host 端 Launch 参数去适配分区 SM 数。此外 B200 是双 Die 且存在 GPC 屏蔽（Floorsweeping），不同 GPC 内 SM 数可能不对称，静态按总 SM 数除以 Cluster 大小很容易算错，导致序列化排队。

B200 CLC 的 Launch 逻辑完全解耦物理 SM 拓扑。哪怕只有一半 SM 空闲，或者正在使用 Green Contexts，先上场的 Cluster 就会通过 try_cancel 瓜分所有工作，无需修改任何 Host 启动代码。

### 不规则计算负载下的表现

对 Dense GEMM 这类每个 Tile 计算量几乎相等的负载，Static 表现很好。但对 MoE（Grouped GEMM 中不同专家的 Token 数差异大）、带 Causal Mask 或稀疏掩码的 Attention、边界 Padding 处理等不均匀负载，Static 调度会让先算完稀疏 Tile 的 SM 干完固定配额就直接退出，留下分配到密集 Tile 的 SM 独自苦撑，也就是所谓的 CTA Drift 或 Tail Effect。在 Hopper 上如果要做动态调度，必须自己用全局内存原子变量（atomicAdd）做软件任务队列，延迟高、跨 Cluster 同步极易出错。

B200 CLC 由硬件维护原子队列，跑得快的 SM 会在空闲时立刻窃取队列里的下一个 Tile，把全局尾延迟压到最低。

### 抢占式多任务调度

在大模型训练和推理中，经常会有一个长耗时的 Persistent GEMM 在运行，此时突然来了一个延迟敏感的高优先级 AllReduce 或 ReduceScatter 通信 Kernel，或者一个高优 Decode 请求。

SM90 Static 的 Persistent CTA 会一直霸占 SM，直到手头所有静态分配的 Tile 全部算完，导致高优先级 Kernel 被阻塞到最后一个 Wave 才抢到资源，除非触发代价高昂的硬件级上下文抢占。

B200 CLC 则利用硬件返回失败来驱逐。实测表明（如近期 FSDP 通信研究），在 CLC GEMM 执行期间提交高优先级 Kernel，硬件调度器只需对后续 try_cancel 返回 false，低优 GEMM 就会在 1 到 2 个 Tile 边界内主动优雅退出让出 SM；高优通信完成后，剩余未执行的 Tile 自动恢复运行。

### 指令与同步开销

SM90 Static 切换下一个 Tile 只需几条整数算术指令，零 Shared Memory 占用，无需额外的屏障同步。

B200 CLC 每次调度都要走硬件通信协议、写 16B SMEM、做 mbarrier 同步，且多 CTA 场景需要遵守严苛的存活与退出约束。因此 CUTLASS 专门开辟了一个 Scheduler Warp 和 3 级 CLC Pipeline 来隐藏延迟。

### L2 Cache 局部性

SM90 Static 因为所有 Worker 的推进节奏和步长是严格锁定的，经典的 2D Swizzling（如按 M 或 N 方向分组光栅化）能让同一时刻活跃在全芯片 SM 上的 Tile 高度集中在矩阵的局部条带内，最大化 A/B 矩阵在 L2 Cache 中的复用。

B200 CLC 虽然在启动 Grid 时可以通过坐标映射做 Swizzling，但由于各个 SM 窃取任务是动态异步的，如果某些 SM 出现局部抖动，执行波前可能会出现轻微扩散。在一些特定尺寸且负载均衡的纯独占 Dense GEMM 上（如 Colfax Research 的评测所示），Static 调度偶尔能保持更高的 L2 命中率，因此 CUTLASS 在 B200 上依然同时保留了 StaticPersistentScheduler 和默认的 DynamicPersistentScheduler（CLC）供调优选择。

## 总结

在 B200 上，CLC 本质上是把 SM90 时代需要靠软件硬编码 SM 数量加原子锁才能勉强实现的动态持久化调度，下沉做成了原生的硬件调度原语。它解决了传统持久化 Kernel 在负载均衡、多租户与 Green Context 资源切分、高优任务抢占以及复杂芯片拓扑适应性这四个方面的顽疾，已经成为 Blackwell 架构上 GEMM、FlashAttention-4 及 MoE Megakernel 的标准调度底座。

---

## 指令详解

下面是 PTX ISA 9.7.15.18 和 9.7.15.19 两节中对这两条指令翻译。

### clusterlaunchcontrol.try_cancel

`clusterlaunchcontrol.try_cancel` 请求取消一个尚未启动的 cluster。

```cpp
clusterlaunchcontrol.try_cancel.async{.space}.completion_mechanism
    {.multicast::cluster::all}.b128 [addr], [mbar];
.completion_mechanism = { .mbarrier::complete_tx::bytes };
.space = { .shared::cta };
```

它原子地请求取消一个尚未开始运行的 cluster 的启动。该指令以异步方式向共享内存写入一个不透明的响应（opaque response），用以指示该操作是成功还是失败。该异步操作的完成通过在 .cluster 作用域上的 mbarrier 完成机制来跟踪。指令通过 generic 代理访问其 mbarrier 操作数。

成功时，该不透明响应包含被取消 cluster 的第一个 CTA 的 ctaid，并且来自同一 grid 的其他 `clusterlaunchcontrol.try_cancel` 操作的成功响应中不会再包含该 id，也就是说同一个 id 不会被重复取消成功返回。

强制的 .async 限定符表示指令以异步方式发起取消操作，控制权会在所请求的操作完成之前就返回给执行线程。

若指定了 .space 限定符，则操作数 addr 和 mbar 都必须位于 .shared::cta 状态空间，否则将假定两者都使用 generic 寻址。若任一地址操作数不落在 .shared::cta 的地址窗口内，则结果未定义。

.completion_mechanism 限定符指定，当该异步操作完成时，会对操作数 mbar 指定的 mbarrier 对象执行一次 complete-tx 操作，其 completeCount 参数等于所存储数据的字节数。之后执行线程可以用 mbarrier 指令来等待该异步操作完成。内存一致性模型中描述的其它同步机制都不能用来保证异步拷贝操作的完成。

`.multicast::cluster::all` 限定符表示，响应会被异步写入（使用弱 async-proxy 写）到请求 cluster 中每个 CTA 本地共享内存中对应的 addr 处。对某个特定 CTA 的 addr 写入的完成，通过一次 complete-tx 操作对该 CTA 共享内存上的 mbarrier 对象进行信号通知。若 cluster 中任意一个 CTA 已经退出，则带 `.multicast::cluster::all` 限定符的该指令的行为未定义。

操作数 addr 指定了一个 16 字节宽、自然对齐（naturally aligned）的共享内存位置的地址，请求的响应将写入该位置。该响应是一个 16 字节的不透明值，在这个位置可用。把它加载到 16 字节寄存器之后，就可以用 `clusterlaunchcontrol.query_cancel` 指令检查该请求是否成功，并取回被取消 cluster 的第一个 CTA 的 ctaid。

如果执行 CTA 已经观察到某条 `clusterlaunchcontrol.try_cancel` 指令的完成结果为失败，那么再发出一条后续的 `clusterlaunchcontrol.try_cancel` 指令的行为未定义。

### clusterlaunchcontrol.query_cancel

`clusterlaunchcontrol.query_cancel` 查询 `clusterlaunchcontrol.try_cancel` 操作的响应。

```cpp
clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 pred, try_cancel_response;
clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {xdim, ydim, zdim, _}, try_cancel_response;
clusterlaunchcontrol.query_cancel.get_first_ctaid{::dimension}.b32.b128 reg, try_cancel_response;
::dimension = { ::x, ::y, ::z };
```

该指令用于解码由 `clusterlaunchcontrol.try_cancel` 写入的不透明响应。把响应加载到 16 字节寄存器之后，就可以用它进一步查询。

- `clusterlaunchcontrol.query_cancel.is_canceled.pred.b128` 在 cluster 被成功取消时把谓词 p 置为 true，否则置为 false。
- 如果请求成功，则 `clusterlaunchcontrol.query_cancel.get_first_ctaid` 提取被取消 cluster 中第一个 CTA 的 CTA id。默认情况下该指令返回一个 .v4 向量，其前三个元素分别是被取消 cluster 中第一个 CTA 的 x、y、z 坐标，第 4 个元素的内容未作规定。可以使用显式的 .get_first_ctaid::x、.get_first_ctaid::y 或 .get_first_ctaid::z 限定符，把单独的 x、y 或 z 坐标提取到一个 32 位寄存器中。
- 如果请求失败，则 `clusterlaunchcontrol.query_cancel.get_first_ctaid` 的行为未定义。

## 示例

下面这个例子演示 CLC 的基本用法。为了让每个 SM 只能驻留一个 CTA，程序申请了 200KB 的动态共享内存（B200 每 SM 约 227KB），这样第一波常驻的 CTA 才会持续窃取剩余任务。每个 CTA 用一个 mbarrier 追踪 16 字节的取消响应，成功窃取后把拿到的 CTA 坐标记录到 trace 中，任务耗尽（valid == 0）时退出。

```cpp
// nvcc -O3 -arch=compute_100a -code=sm_100a clc_persistent.cu -o clc_persistent
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }

constexpr int BIG_SMEM = 200 * 1024; // 强制每 SM 只能驻留 1 个 CTA（B200 每 SM ~227KB）

__global__ void clc_persistent(int grid, int *stolen, int *trace)
{
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) uint64_t bar;
  __shared__ __align__(16) uint32_t res[4];
  (void)dyn_smem;

  if (threadIdx.x == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(&bar)));
  __syncthreads();
  if (threadIdx.x != 0)
    return;

  int *my = trace + (size_t)blockIdx.x * grid; // 每个 CTA 一段，上限 grid 个 idx
  int n = 0;
  uint32_t phase = 0;

  my[n++] = blockIdx.x;

  while (true)
  {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16;" ::"r"(smem_u32(&bar)));
    asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];" ::"r"(smem_u32(res)), "r"(smem_u32(&bar)));
    asm volatile(
        "{\n\t"
        ".reg .pred P;\n\t"
        "W%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
        "@P bra D%=;\n\t"
        "bra W%=;\n\t"
        "D%=:\n\t"
        "}" ::"r"(smem_u32(&bar)),
        "r"(phase));
    phase ^= 1;

    uint32_t x, y, z, valid;

    asm volatile(
        "{\n"
        ".reg .pred p1;\n\t"
        ".reg .b128 clc_result;\n\t"
        "ld.shared.b128 clc_result, [%4];\n\t"
        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_result;\n\t"
        "selp.u32 %3, 1, 0, p1;\n\t"
        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_result;\n\t"
        "}\n"
        : "=r"(x), "=r"(y), "=r"(z), "=r"(valid)
        : "r"(smem_u32(res))
        : "memory");

    if (!valid)
      break;          // valid==0 -> 没有可窃取的 block 了
    my[n++] = (int)x; // 1D grid：ctaid 的 x 就是线性 block idx
  }
  stolen[blockIdx.x] = n;
}

int main(int argc, char **argv)
{
  int grid = argc > 1 ? atoi(argv[1]) : 1024;

  int n_sm = 148; // b200

  int *d_s, *d_t, *h_s, *h_t;
  cudaMalloc(&d_s, n_sm * sizeof(int));
  cudaMemset(d_s, 0xFF, n_sm * sizeof(int));
  cudaMalloc(&d_t, (size_t)n_sm * grid * sizeof(int)); // 每 CTA 最多 grid 个 idx
  cudaMemset(d_t, 0, (size_t)n_sm * grid * sizeof(int));
  h_s = (int *)malloc(n_sm * sizeof(int));
  h_t = (int *)malloc((size_t)n_sm * grid * sizeof(int));

  cudaFuncSetAttribute(clc_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize, BIG_SMEM);

  clc_persistent<<<grid, 32, BIG_SMEM>>>(grid, d_s, d_t);

  cudaMemcpy(h_s, d_s, n_sm * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_t, d_t, (size_t)n_sm * grid * sizeof(int), cudaMemcpyDeviceToHost);

  int shown = 0;
  for (int i = 0; i < grid && shown < n_sm; ++i)
  {
    if (h_s[i] < 0)
      continue; // -1 表示该 block 被取消、没真正运行
    printf("CTA %d: self + stole %d ->", i, h_s[i]);
    for (int j = 0; j < h_s[i]; ++j)
      printf(" %d", h_t[(size_t)i * grid + j]);
    printf("\n");
    shown++;
  }

  free(h_s);
  free(h_t);
  cudaFree(d_s);
  cudaFree(d_t);
  return 0;
}
```

以 grid = 1024 运行两次，可以看到每个常驻 CTA 除了自己的 blockIdx 外，还窃取到若干段坐标。两次的窃取序列不同，说明分配由硬件在运行时动态决定。

第一次运行。

```
CTA 0: self + stole 7 -> 0 251 407 512 655 787 895
CTA 1: self + stole 7 -> 1 256 429 535 662 807 921
CTA 2: self + stole 8 -> 2 285 377 489 636 745 854 996
CTA 3: self + stole 8 -> 3 288 403 502 648 767 873 1012
CTA 4: self + stole 8 -> 4 246 369 484 632 742 856 1000
CTA 5: self + stole 8 -> 5 249 398 499 647 762 869 1011
CTA 6: self + stole 9 -> 6 178 296 430 524 654 770 871 1007
CTA 7: self + stole 9 -> 7 180 297 437 533 659 786 884 1016
CTA 8: self + stole 8 -> 8 241 337 472 614 727 847 988
CTA 9: self + stole 8 -> 9 245 371 486 633 744 857 1002
```

第二次运行。

```
CTA 0: self + stole 8 -> 0 264 378 507 640 759 881 1023
CTA 1: self + stole 7 -> 1 269 401 512 660 784 905
CTA 2: self + stole 8 -> 2 259 332 480 594 703 842 960
CTA 3: self + stole 8 -> 3 278 352 494 613 722 859 977
CTA 4: self + stole 8 -> 4 242 340 487 608 718 857 976
CTA 5: self + stole 8 -> 5 252 368 501 625 744 868 990
CTA 6: self + stole 9 -> 6 159 296 413 518 663 775 883 1009
CTA 7: self + stole 9 -> 7 163 298 423 528 667 778 884 1013
CTA 8: self + stole 8 -> 8 220 323 473 591 702 844 963
CTA 9: self + stole 8 -> 9 231 343 488 610 725 860 982
```
