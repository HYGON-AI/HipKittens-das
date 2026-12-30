<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->

# HipKittens-das

HipKittens-das 是独立构建的海光 HIP C++20 头文件库，沿用 HipKittens 的 tile 编程接口。当前提供 wave64 上的 BF16 和 FP16 GEMM，计算 `C = A @ Bt.T`，用 FP32 累加并按输入类型写回。支持任意合法正维度，无需调用方补齐尾块。`gfx938` 另支持 OCP FP8/BF8 缩放 GEMM。两种架构均支持 INT8 GEMM 和动态量化。两种架构都提供 RoPE、Softmax、RMSNorm、LayerNorm 和注意力前向算子。五类算子均提供 BF16 与 FP16 训练反向。另提供单潜缓存吸收式 MLA 前向以及 MoE 路由、重排和分段 GEMM。

| 目标 | 设备 | 累加与转换 |
| --- | --- | --- |
| `gfx936` | BW1000 | 基础 MMAC，整个 K 循环使用原生累加布局，写回前跨 lane 转为 `col_l`，软件 BF16 舍入，硬件 FP16 转换 |
| `gfx938` | BW1100 | MMAC 使用 `lit lts`，直接按 `col_l` 累加，部分全对齐整块采用硬件 BF16 成对转换，其中大块经 LDS 合并为 16 B 写回 |

## 构建与测试

在 Linux DTK 环境的仓库根目录执行。需要 Bash、GNU Make 及支持目标架构和 HCU MMAC 的 HIP 编译器。默认使用 `/opt/dtk/bin/hipcc`，可以通过 `DTK_ROOT` 或 `HIPCXX` 覆盖。Python 扩展另需 Python 开发头、pybind11 和运行时可用的海光版 PyTorch。核心头文件及独立 C++ 程序不依赖 PyTorch、BLAS 或上游源码。

先选择匹配的空闲设备，按目标设置一个架构。产物分别写入 `build/gfx936/` 和 `build/gfx938/`。切换架构时同步更新 `PYTHONPATH`，切换工具链后用 `make -B` 强制重编。

```bash
export HCU_ARCH=gfx936
# BW1100 改用 export HCU_ARCH=gfx938
export PYTHONPATH="$PWD/build/$HCU_ARCH"

make -j4 check
python3 kernels/hcu/gemm/bf16fp32/test_tails.py
python3 kernels/hcu/gemm/fp16fp32/test_tails.py
```

- `make -j4 check` 构建扩展与独立程序，执行[独立头和负向编译检查](tests/unit/hcu/headers.sh)、[单 wave 单测](tests/unit/hcu/wave.cpp)、[独立 GEMM](kernels/hcu/gemm/bf16fp32/standalone.cpp) 及 [Python 接口测试](kernels/hcu/gemm/bf16fp32/test.py)。两种类型均覆盖独立 GEMM 和 Python 接口，并检查两个入口头的两种包含顺序。同时测试独立程序 `ops` 与扩展 `tk_ops.so` 的五个前向算子。`gfx938` 还会运行 `gemm_fp8` 和 [FP8 Python 测试](kernels/hcu/gemm/fp8fp32/test.py)。只有一张可见卡时跳过跨卡用例。
- [尾块测试](kernels/hcu/gemm/bf16fp32/test_tails.py) 单独运行，验证小整数、随机 BF16 和 FP16、不同存储偏移、非默认 stream、NaN 守卫与重复写回。
- `make upstream` 和 `make upstream-fp16` 分别运行上游 7 组数值回归。原始 `allclose(rtol=1e-2)` 对近零值敏感，另列 `atol=0.01` 诊断。原始判据失败时命令返回非零。
- `bash tests/validate.sh` 强制重编并记录环境、反汇编、依赖及项目必测结果，再运行上游回归。日志写入 `build/$HCU_ARCH/`，重新运行前请备份需要保留的旧日志。

只构建 Python 扩展可用 `make python`。仅验证 C++ 接口和算子时可执行下列命令。

```bash
make -j4 headers unit standalone
"build/$HCU_ARCH/wave"
"build/$HCU_ARCH/gemm"
"build/$HCU_ARCH/gemm_fp16"
"build/$HCU_ARCH/ops"
"build/$HCU_ARCH/bridge"
```

## 用 HIP_KITTENS_DAS_DIR 从外部工程调用

将环境变量 `HIP_KITTENS_DAS_DIR` 指向本仓检出根目录。外部翻译单元包含 [kernels/hcu/bridge/aiter.cuh](kernels/hcu/bridge/aiter.cuh)，也可以按需包含 [MLA](kernels/hcu/bridge/mla.cuh)、[MoE](kernels/hcu/bridge/moe.cuh) 或[训练](kernels/hcu/bridge/train.cuh) 入口。以下示例在外部工程编译调用方自己的 `adapter.cpp`，构建本仓的 `bridge` 示例仍只需 `make standalone`。

```bash
: "${HIP_KITTENS_DAS_DIR:?}" "${HCU_ARCH:?}"
case "$HCU_ARCH" in gfx936|gfx938) ;; *) exit 2 ;; esac
hipcc -x hip -std=c++20 -O3 -Wall -Wextra -fPIC -c adapter.cpp \
  --offload-arch="$HCU_ARCH" -DKITTENS_HCU -D"KITTENS_${HCU_ARCH^^}" \
  -I"$HIP_KITTENS_DAS_DIR/include" -I"$HIP_KITTENS_DAS_DIR" \
  -fno-gpu-flush-denormals-to-zero -o adapter.o
```

外部包装器定义类型映射，再用 `hk_bridge::tensor(x, map)` 借用张量。见[可独立运行的类型映射、流与交叉熵示例](kernels/hcu/bridge/standalone.cpp)。[描述符](kernels/hcu/bridge/tensor.cuh) 读取 `data_ptr()`、`size(i)`、`stride(i)`、`dim()`、`numel()`、`is_contiguous()`、`device_id` 和 `dtype()`。映射器按外部枚举名字返回 `hk_bridge::dtype`，未知类型须拒绝。只有一个 FP8 枚举时由调用方另行指定 OCP E4M3FN 或 E5M2 编码，不接受 FNUZ。默认构造的描述符表示省略可选参数。张量形状与步长按元素计，通常要求连续，交叉熵允许行跨距。描述符不持有内存，重用时形状、步长和地址须稳定，底层存储须活到流执行完毕。

- `hk_bridge::context{stream, false}` 使用传入的 HIP 流，默认检查分配范围和设备归属。只有已经核验真实分配范围及设备的托管张量才可开启 `trusted_device_pointers`，仍检查形状、对齐、别名和流归属。包装器负责把框架当前流传入并在退出时恢复框架线程局部状态。跨卡调用结束后恢复原设备。
- `hk_bridge::attention` 的 `v32<T>()` 使用 CSR 页表。传 `work_indptr` 和 `work_info` 切换至持久化调度，分片缓冲直接交给 `reduce_work_splits<T>`。默认 LSE 为 token 优先。CSR 捕获多分片图时传入 `workspace` 和 `num_kv_splits`。仅 `gfx938` 提供 `v32_fp8<Q,K,O>()` 和 `v40()`，后者另传两个 RoPE 缓冲与可选 `sink`。
- `topk`、`permute`、`grouped_gemm`、`unpermute` 保持 MoE 的稳定重排和分组缩放契约。`cross_entropy` 和 `cross_entropy_backward` 接受显式标签类型。`gfx938` 还提供 `quantize_transpose_fp8`。

使用 `torch_exclude=True` 时，外部 JIT 负责引入运行时自己的张量与流定义。核对生成的最终编译命令，保留 `-fno-gpu-flush-denormals-to-zero` 以保存极小的非零梯度、路由权重和解量化值。DTK 26.04.1 与 26.10 的 `hipcc` 不接受 `-mllvm -amdgpu-coerce-illegal-types=1`，该选项仅用于支持它的 `aicc`。用 `aicc` 编译本桥接单元时添加 `--gpu-max-threads-per-block=512`，显式声明的 1024 线程直方图核保留原上限。DTK 26.10 的 `gfx936` 目标另加 `-mcode-object-version=5 -fno-slp-vectorize`。这些标志只作用于桥接翻译单元，切换编译器后重新核查资源和精度。

## Python 调用

```python
import torch
import tk_kernel

torch.manual_seed(0)
a = torch.randn(65, 35, dtype=torch.bfloat16, device="cuda")
b = torch.randn(35, 63, dtype=a.dtype, device=a.device)
bt = b.T.contiguous()
c = torch.empty(65, 63, dtype=a.dtype, device=a.device)
tk_kernel.dispatch_micro(a, bt, c)
torch.testing.assert_close(c, (a.float() @ bt.float().T).bfloat16(),
                           atol=1e-3, rtol=1e-2)
```

三个参数均为同卡、连续的二维张量，必须同为 `torch.bfloat16` 或同为 `torch.float16`，形状依次为 `A[M,K]`、`Bt[N,K]`、`C[M,N]`。C 不能与输入重叠。M、N、K 都须为正且不超过 `INT_MAX`，并满足 `ceil(M/64) * ceil(N/64) <= INT_MAX`。调用在输入设备的当前 stream 异步覆盖 C，返回 `None`。不提供自动求导或任意步长支持。

## 动态形状融合 GEMM

两种架构的 `make check` 都会构建并运行 [gemm_epilogue](kernels/hcu/gemm/epilogue/standalone.cpp) 和 [tk_epilogue.so](kernels/hcu/gemm/epilogue/binding.cpp)。扩展提供一个异步入口，在当前流写入预分配输出，返回 `None`。C++ 用 [kernel.cuh](kernels/hcu/gemm/epilogue/kernel.cuh) 中的 `hk_gemm::epilogue::launch(op, a, bt, out, options, stream)`。张量使用 `hk_ops::tensor<T>`，操作用 `op::silu` 等枚举，附加参数放入 `options<T>`。

```python
import torch
import tk_epilogue as epi

m, n, k = 17, 130, 33
x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
w = torch.randn(n, k, device=x.device, dtype=x.dtype)
h = torch.empty(m, n, device=x.device, dtype=x.dtype)
r = torch.empty(m, device=x.device, dtype=torch.float32)
partials = r.new_empty(((n + 15) // 16, m))
epi.dispatch("inv_rms", x, w, h, r=r, partials=partials)
y = h.new_empty((m, n // 2))
epi.dispatch("rmsnorm_swiglu", x, w, y, r=r)
```

设 `Z = a[M,K] @ bt[N,K].T`。M、N、K 为正整数，满足索引、分配与网格上限。输入输出均为同卡连续张量，除注明 FP32 的参数外同为 BF16 或 FP16。禁止任一输出与输入或另一输出重叠。以下参数均按需提供，额外参数会被拒绝。融合在 FP32 累加器上计算，最后按最近偶数舍入。

| `dispatch(op, a, bt, out, **kwargs)` | 关键字与语义 |
| --- | --- |
| `noop`、`silu`、`scale` | 原 GEMM、SiLU(Z)、Z 乘有限主机标量或设备 FP32 `scale[1]`。C++ 对应 `alpha` 或 `scale` |
| `bias`、`residual_add` | 分别加 `bias[N]` 或 `residual[M,N]` |
| `rmsnorm`、`rmsnorm_scale` | 乘外部 FP32 `r[M]`，后者再乘 `gamma[N]`。输入通道权重需预先应用 |
| `swiglu`、`rmsnorm_swiglu` | N 为偶数。后者先乘 r，再按前后半列得到 gate 和 up，输出 `SiLU(gate)*up`，宽 N/2 |
| `rope`、`rmsnorm_rope` | 按头旋转，后者先乘 r |
| `qkv` | `bt`、`wk`、`wv` 独立投影并乘 r，仅 Q/K 旋转。直接写 `out[M,N]`、`out_k[M,V]`、`out_v[M,V]`，两个附加权重均为 `[V,K]` |
| `inv_rms`、`residual_rms`、`residual_rms_gamma` | 令 H 为 Z，后两者再加 residual。写出 H 和 FP32 `r[M] = rsqrt(mean(H², dim=1)+eps)`。最后一项还写 `hg[M,N] = H * gamma[N]`。统计量和 hg 均使用窄化前的 H |

旋转头宽 Dh 为正偶数且整除每个投影宽度。传 `cos, sin` 各 `[M,Dh/2]` 时按分半对计算 `(x*c-y*s, y*c+x*s)`，传交错 `cos_sin[M,Dh]` 时按相邻对计算 `(x*c+y*s, y*c-x*s)`。两种表互斥。

行归约可给有限正数 `eps`（默认 1e-5）与 FP32 `partials[ceil(N/16),M]`。捕获 HIP Graph 时行归约必须显式给出 partials，形成两个节点。其余入口捕获为单核。捕获期间停用 Split-K，累加次序可能与普通流不同。普通流按容量缩减分片，使用独立事件池，每卡最多缓存四个 4 MiB 槽。超大行归约或池争用时可临时异步分配。测试见 [test.py](kernels/hcu/gemm/epilogue/test.py)。

## 双架构 W8A8 GEMM 和动态量化

[整数 GEMM](kernels/hcu/gemm/int8fp32/kernel.cuh) 和[动态量化](kernels/hcu/gemm/int8fp32/quant.cuh) 共用扩展 `tk_int8.so`。用 `make standalone` 构建 `gemm_int8`，`make python` 构建扩展，`make check` 执行两套测试。所有张量须位于同一设备，采用自然对齐的连续存储，输出与其他参数不得重叠。允许正维度、尾块和非零存储偏移。以下列主序例外仅适用于激活比例。

```python
import torch
from tk_int8 import dynamic_quant, dispatch_scaled_mm

m, n, k = 65, 131, 257
kg, ng = (k + 127) // 128, (n + 127) // 128
x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
a = torch.empty_like(x, dtype=torch.int8)
bt = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
sa = torch.empty(kg, m, device="cuda", dtype=torch.float32).T
sb = torch.full((ng, kg), 0.02, device="cuda", dtype=torch.float32)
out = torch.empty(m, n, device="cuda", dtype=x.dtype)
dynamic_quant(x, a, sa, group_k=128)
dispatch_scaled_mm(a, bt, out, sa, sb, group_k=128)
raw = torch.empty_like(out, dtype=torch.int32)
dispatch_scaled_mm(a, bt, raw)
```

两个操作均写入预分配的输出并使用当前流。C++ 入口为 `hk_int8::launch` 与 `hk_int8::dynamic_quant`，参数用 `hk_int8::matrix<T>{ptr,1,1,rows,cols}` 描述，末尾可传当前设备的流。详见[独立程序](kernels/hcu/gemm/int8fp32/standalone.cpp)。

- 输入为有符号 INT8 的 `A[M,K]` 和 `Bt[N,K]`。省略两个比例时只允许 INT32 输出，返回点积的低 32 位，按有符号补码解释。完整点积的最坏正值为 `16384*K`。不支持带比例写 INT32。
- 带比例时只允许 BF16、FP16、FP32 输出。比例均为 FP32。整张量模式用两个单元素，逐行逐列模式用 `[M,1]` 和 `[1,N]`，Python 也接受 `[M]` 和 `[N]`。两种模式的完整点积和分片归约均按上述整数规则计算，最后执行 `(float(dot)*sa)*sb`。
- 分组模式建议显式指定 `group_k=128`，特别是 K 不超过 128 时。激活比例为 `[M,kg]`，权重比例为 `[ng,kg]`（B128）或 `[N,kg]`（G128）。每组整数点积准确转换至 FP32，执行 `fma(float(dot),sa*sb,acc)`。分片时先按组在片内累加，再按片序归并，末位可能随归约顺序变化。C++ 传 `hk_int8::group_k::k128`。B128 还支持激活比例步长 `(1,M)`，C++ 传物理 `[kg,M]` 和 `k128_col_a`。捕获图时跳过工作区与分片。
- 动态量化接受 BF16 或 FP16。默认每行一组，比例输出为 `[M,1]`。按 128 分组时保留尾组，输出 `[M,kg]`，支持上述两种存储顺序。C++ 选择 `quantization::token`、`group128` 或 `group128_col`。先将非有限样本替换为零，再以 FP32 计算 `s = max(max(abs(x)), 1e-10) / limit` 和 `x/s`。INT8 以最近偶数舍入，饱和到 ±127。仅 gfx938 支持 OCP E4M3FN，饱和到 ±448。此时量化结果可供 `tk_fp8` 使用。

Wave64 原语的 `int8` 和 `uint8` 使用 16×32 行布局或 32×16 列布局。四种矩阵转置组合均要求两侧同号，累加片为 16×16 的 `int32`。同类型复制保持位模式，整数与浮点间的异型复制经 FP32 转换，写整数时采用最近偶数舍入与目标类型全范围饱和，NaN 写零。

## gfx938 缩放 FP8 GEMM

[纯 HIP 入口](kernels/hcu/gemm/fp8fp32/kernel.cuh)与独立扩展 `tk_fp8.so` 接受已量化的 OCP `E4M3FN` 和 `E5M2`，两侧可混用。C++ 对应 `kittens::fp8e4m3` 和 `kittens::bf8`。拒绝 FNUZ 和裸整型。`A[M,K]` 与 `Bt[N,K]` 的点积和缩放均以 FP32 计算，最终按最近偶数舍入到 BF16 或 FP16，也可直接输出 FP32。

所有张量须同卡、自然对齐，输出不得与任何输入重叠。除下述列主序比例外均要求行主序连续。M、N、K 为正 int，64×64 网格不能超过 `INT_MAX` 块。Python 使用输入设备的当前流。

两个 FP32 比例是反量化乘数。整张量（T）各含一个元素，行列缩放（R）分别为 `[M,1]` 与 `[1,N]`，Python 也接受 `[M]` 与 `[N]`。这两种模式在完整点积后依次乘两个比例。分组模式将 K 每 128 个元素分为一组，尾组按实际长度计算。每组点积乘该组两个比例的乘积并累加，最后统一转为输出类型。令 `mg, ng, kg` 分别为 M、N、K 除以 128 向上取整。

| 分组模式 | `scale_a` | `scale_b` |
|---|---|---|
| B128，逐行 × 权重块 | `[M,kg]` | `[ng,kg]` |
| B2D，双端块 | `[mg,kg]` | `[ng,kg]` |
| G128，逐行 × 逐列 | `[M,kg]` | `[N,kg]` |

分组比例必须是二维。K > 128 时可按形状自动识别行主序分组。K ≤ 128 时默认只接受 T/R。任意 K 均可在 Python 指定仅限关键字的 `group_k=128`（默认 `None`），或在 C++ 的比例参数之后、可选流之前传入 `hk_fp8::group_k::k128`。

B128 也支持零拷贝列主序激活比例。Python 传逻辑 `[M,kg]`、步长 `(1,M)` 的稠密视图，拒绝带空洞的切片。C++ 传物理连续 `[kg,M]` 并指定 `hk_fp8::group_k::k128_col_a`。此时第 u 行第 g 组位于 `g*M+u`。

```python
import torch
import tk_fp8

a = torch.randn(128, 4096, device="cuda").to(torch.float8_e4m3fn)
bt = torch.randn(64, 4096, device="cuda").to(torch.float8_e5m2)
out = torch.empty(128, 64, dtype=torch.bfloat16, device="cuda")
sa = torch.full((128, 1), 0.5, device="cuda")
sb = torch.ones(1, 64, device="cuda")
tk_fp8.dispatch_scaled_mm(a, bt, out, sa, sb)

sa_f = torch.full((32, 128), 0.5, device="cuda").T
sb_block = torch.ones(1, 32, device="cuda")
tk_fp8.dispatch_scaled_mm(a, bt, out, sa_f, sb_block, group_k=128)
```

```cpp
#include "kernels/hcu/gemm/fp8fp32/kernel.cuh"

void run(kittens::fp8e4m3* a, kittens::bf8* bt, kittens::bf16* out,
         float* sa, float* sb, hipStream_t stream) {
    hk_fp8::launch(hk_fp8::matrix<kittens::fp8e4m3>{a,1,1,128,4096},
                   hk_fp8::matrix<kittens::bf8>{bt,1,1,64,4096},
                   hk_fp8::matrix<kittens::bf16>{out,1,1,128,64},
                   {sa,1,1,128,1}, {sb,1,1,1,64}, stream);
}
```

任一维非 64 倍数时用 64² 掩码块。分组整块使用 128×128×64 或 64²×128/64。T/R 整块按网格和整除条件选 256×128×64、128×128×128 或 64²×128/64。T/R 大中块的 16 位输出在 16 B 对齐时合并写回。各模式在 K 为 128 的倍数时，至多 4 个 64² 块且 K ≥ 4096，或至多 32 块且 K ≥ 8192，启用确定性 Split-K。FP8 独立缓存每卡最多 4×4 MiB，用事件保护跨流复用，争用时临时异步分配。图捕获退回单核 64²×128，浮点求和次序与分片路径可能不同。

## RoPE、Softmax 和归一化

独立扩展 `tk_ops.so` 与 `tk_kernel.so` 可在同一进程中使用。所有参数张量必须连续、同卡且同为 BF16 或 FP16，包含系数表、权重和偏置。各接口异步覆盖调用方分配的输出，返回 `None`。输出不能与任何输入或另一输出重叠，包括原位调用。16 B 对齐的读写走向量路径，其余使用标量。内部统计量与运算使用 FP32，结果按最近偶数舍入。

| Python 接口 | 形状与语义 |
|---|---|
| `dispatch_rotary(x, cos, sin, out)` | `[B,H,N,D]`，D 为 16 至 256 的 16 倍数。两表均为 `[N_cs,h]`，`N_cs >= N`、`1 <= h <= D/2`。每个头按序列位置取表，前两段各 h 个元素按 `(u*cos-v*sin, v*cos+u*sin)` 旋转，剩余元素逐位复制。h 非 8 倍数时走标量 |
| `dispatch_softmax(x, out)` | 最后一维 D 为 16 至 4096 的 16 倍数。逐行减最大值后取指数并归一化，全负无穷行输出 NaN |
| `dispatch_rmsnorm(x, weight, out, eps=1e-5, residual=None, out_resid=None)` | `v * rsqrt(mean(v²)+eps) * weight`，权重为 `[D]` |
| `dispatch_layernorm(x, weight, bias, out, eps=1e-5, residual=None, out_resid=None)` | 先将 v 减去行均值，再按中心化后的均方值归一化，乘权重并加 `[D]` 偏置 |

Softmax 和归一化接受 2 至 4 维张量，支持任意合法正行数，归一化的 D 为 16 至 8192 的 16 倍数。维度和展平行数须在正 int 范围内，发射网格不超过 `INT_MAX`。归一化要求有限正 eps。没有残差时 v 为 x。提供同形状残差时，FP32 相加后先舍入到输入类型得到 v，再转 FP32 做归一化。可选的 `out_resid` 仅在提供残差时合法，保存同一个 v。无 dropout。

```python
import torch
import tk_ops

x = torch.randn(2, 3, 17, 128, dtype=torch.float16, device="cuda")
y = torch.empty_like(x)
w = x.new_ones(128)
r = torch.randn_like(x)
saved = torch.empty_like(x)
tk_ops.dispatch_rotary(x, x.new_ones(17, 64), x.new_zeros(17, 64), y)
tk_ops.dispatch_softmax(x, y)
tk_ops.dispatch_rmsnorm(x, w, y, residual=r, out_resid=saved)
tk_ops.dispatch_layernorm(x, w, x.new_zeros(128), y)
```

纯 HIP C++20 入口见 [rotary](kernels/hcu/rotary/kernel.cuh)、[softmax](kernels/hcu/softmax/kernel.cuh) 和 [layernorm / rmsnorm](kernels/hcu/layernorm/kernel.cuh)。用 `hk_ops::tensor<T>{ptr, {rows, cols}}` 描述当前设备的连续存储，可传第三个参数指定元素步长供校验。各命名空间的 `launch` 参数顺序同 Python，末尾可传同卡 `hipStream_t`，默认空流。调用方负责存储和 stream 的生命周期，详见 [独立测试](kernels/hcu/ops/standalone.cpp) 和 [Python 测试](kernels/hcu/ops/test.py)。

## RoPE、Softmax 与归一化反向

双架构均支持 BF16、FP16。仅计算指定的梯度，由调用方预分配连续输出，所有输出须彼此独立并与输入不重叠。见 [C++ 入口](kernels/hcu/ops_bwd/kernel.cuh) 中的 `hk_ops::backward` 和 [独立测试](kernels/hcu/ops_bwd/standalone.cpp)。`make check` 同时构建并测试 `ops_bwd` 和 `tk_ops_bwd.so`。

```python
import tk_ops_bwd as bwd

bwd.rotary_backward(dout, cos, sin, dx)
bwd.softmax_backward(dout, y, dx)
bwd.rmsnorm_backward(dout, x, weight, dx, eps=1e-5, dw=dw, rstd=rstd)
bwd.layernorm_backward(dout, x, weight, dx, dw=dw, db=db, mean=mean, rstd=rstd)
```

- 宽度与秩沿用对应前向。RoPE 对旋转区施加转置，尾段透传。Softmax 使用已存的同类型概率 `y`，不重新归一化。
- 归一化要求正有限 `eps`，默认 `1e-5`。可传 `residual` 复现前向同精度舍入后的和，也可直接以该和作为 `x`。可选 `d_residual` 写入与 `dx` 相同的梯度。此接口只接收归一化输出的上游梯度。
- 可省略统计量并在 FP32 重算，或传入同一前向的连续 FP32 统计量，形状为 `[rows]` 或输入去掉末维。RMSNorm 接收 `rstd`，LayerNorm 要求 `mean` 与 `rstd` 同时提供或同时省略。
- 可选 `dw` 和 LayerNorm 的 `db` 为宽度向量，各自支持输入类型或 FP32。常规流按固定次序归并分片。图捕获无需外部工作区，多行且请求列梯度时使用两个节点，其余一个节点。两条路径归约次序可能不同。

## FlashAttention / GQA 训练反向

双架构 BF16、FP16，支持 `D=32/64/128/256` 和 `H % Hkv == 0`。使用对应[前向](kernels/hcu/attn/kernel.cuh)保存的输出和 FP32 自然对数 LSE。传入相同的掩码、偏移与缩放，三个预分配梯度与对应输入同形同类型，互不重叠且不与输入重叠。

```python
import tk_ops_bwd as bwd

bwd.attention_backward(dout, q, k, v, out, lse, dq, dk, dv,
                       causal=False, causal_offset=0, scale=None,
                       window_left=-1, window_right=-1)
bwd.attention_varlen_backward(dout, q, k, v, out, lse, dq, dk, dv,
                             cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                             causal=False, scale=None, window_left=-1, window_right=-1)
```

- 稠密 Q、K 分别为 `[B,Nq,H,D]`、`[B,Nk,Hkv,D]`，LSE 为 `[B,H,Nq]` 或 `[B,H,1,Nq]`。窗口中心为 `q + causal_offset`，无窗且非因果时偏移须为零。
- 变长 Q、K 分别为 `[Tq,H,D]`、`[Tk,Hkv,D]`，LSE 为 `[H,Tq]`。设备端 int32 前缀须从零开始单调覆盖有效 token，每段不超过主机上限。按段右下对齐，允许空段和 `Tk=0`。不写前缀末项之后的预留容量。
- 负半径表示该侧无界，因果时右半径按零处理。默认比例为 `1/sqrt(D)`。仅支持有限激活与有限有效分数。全掩码行的 dQ、无查询覆盖的 dK 和 dV 均为零。
- [C++ 入口](kernels/hcu/attn/backward.cuh) 为 `hk_ops::backward::attention`、`attention_varlen`。输出参数后，前者接收因果标志、偏移、窗口、可选比例与流，后者接收两组前缀与长度上限、因果标志、窗口、可选比例与流。常规流按固定顺序归并分片，图捕获重算行点积，使用两个节点且不租工作区。两种归约顺序可能产生舍入差异。

## FlashAttention / GQA 前向

`tk_ops.dispatch_attention(q, k, v, out, causal=False, causal_offset=0, scale=None, lse=None, *, window_left=-1, window_right=-1)`
在输入设备当前流异步写入 `out` 和可选的 `lse`，返回 `None`。
[纯 HIP C++20 入口](kernels/hcu/attn/kernel.cuh) 为
`hk_ops::attention::launch(q,k,v,out,causal,causal_offset,scale,lse,stream)`。
前四项为 `hk_ops::tensor<T>`。可省略末尾的可选参数，默认值为 `false`、`0`、`std::nullopt`、空 `tensor<float>` 和 `nullptr`。

- Q、O 为 `[B,Nq,H,D]`，K、V 为 `[B,Nkv,Hkv,D]`。四者同为 BF16 或 FP16。D 可取 32、64、128、256。H 是 Hkv 的正整数倍，查询头 h 读取键值头 `h / (H / Hkv)`（整除），支持 MHA、GQA 和 MQA。
- 可选 FP32 LSE 为 `[B,H,Nq]` 或 `[B,H,1,Nq]`，保存自然对数底的 log-sum-exp。所有张量必须连续、同卡、自然对齐，禁止负视图位，输出与任何输入或其他输出不得重叠。维度均为正，序列长度最多 `2^28`，展平行数和网格块数不超过 `INT_MAX`。
- 默认缩放系数为 `1/sqrt(D)`，也可传有限正数、负数或零。要求输入、FP32 点积和缩放后的分数（含以 2 为底的指数换算）有限。快速最大值和概率舍入仅面向有限分数与内部负无穷掩码，不保证 NaN、Inf 传播或 FP32 溢出行为。
- 因果模式保留 `k_idx <= q_idx + causal_offset`，默认左上对齐。传 `Nkv-Nq` 即右下对齐。无窗时偏移按有符号 64 位裁剪至 `[-Nq,Nkv]`。全掩码行输出零和负无穷 LSE。无窗非因果调用要求偏移为零。每块均按新行最大值重缩放历史累加量，无 dropout。
- 无窗稠密输入中，当 `Nkv >= 1024`、D 为 64/128/256、Q/K/V/O 均为 16 B 对齐且单块字节跨度可用 32 位表示时，[长序列路径](kernels/hcu/attn/long.cuh) 将 K 和 V 分段直写同一块 16 KiB 共享内存，支持非整除尾块。其余输入沿用通用路径。

```python
import torch
import tk_ops

q = torch.randn(1, 17, 8, 128, dtype=torch.bfloat16, device="cuda")
k, v = [torch.randn(1, 65, 2, 128, dtype=q.dtype, device=q.device) for _ in range(2)]
out = torch.empty_like(q)
lse = torch.empty(1, 8, 17, device=q.device, dtype=torch.float32)
tk_ops.dispatch_attention(q, k, v, out, causal=True, causal_offset=65-17, lse=lse)
```

### 滑动窗口与变长序列

左右半径为负表示该侧无界，否则保留中心 `c` 两侧指定距离内的键，包含端点。因果时右半径强制为 0。稠密中心为 `q_idx + causal_offset`，启用窗口时先计算对角线边界再裁剪。C++ 在 `out` 后插入 `hk_ops::attention::window{left,right}` 即可使用窗口，原无窗重载不变。

`tk_ops.dispatch_attention_varlen(q, k, v, out, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False, scale=None, lse=None, *, window_left=-1, window_right=-1)` 按段右下对齐，中心为段内 `q_idx + nk - nq`。Q/O 为 `[Tq,H,D]`，K/V 为 `[Tk,Hkv,D]`，可选 FP32 LSE 为 `[H,Tq]`。沿用上面的类型、存储及空行规则。Tq 为正，允许 Tk 为零，二者均不超过 `2^28`。

- 两个前缀为同卡连续 int32 向量 `[B+1]`，`1 <= B <= 2^27`。调用方保证从 0 开始、单调不减、末项不超过对应容量，执行期间只读。可含空段，预分配尾部不写。主机传入的段长上界不超过 `2^28`，Q 上界为正，K 上界非负。整数参数不接受布尔值。
- C++ 用 `hk_ops::attention::launch_varlen(q,k,v,out,cu_q,cu_k,max_q,max_k,causal,win,scale,lse,stream)`。前缀传 `prefix_view{ptr,size}`，K/V 可传三阶张量或 [kv_view<T>](kernels/hcu/attn/varlen.cuh) 的连续视图 `{ptr,Tk,Hkv,D}`，空 KV 可传空指针。设备端局部越界检查不替代调用方的前缀校验。发射不回读前缀，支持单节点图捕获。
- 窗口和变长入口在上述对齐及跨度条件下，D=64 且 K 上界至少 256 或 D 为 128/256 时使用长核，其余走通用核。

```python
# 沿用上例的张量，先做稠密滑窗，再将缓冲划分成两段。
tk_ops.dispatch_attention(q, k, v, out, causal=True, causal_offset=48, window_left=15)
cq = torch.tensor([0, 1, 17], dtype=torch.int32, device=q.device)
ck = torch.tensor([0, 32, 65], dtype=torch.int32, device=q.device)
tk_ops.dispatch_attention_varlen(q[0], k[0], v[0], out[0], cq, ck, 16, 33,
                                 causal=True, window_left=15, lse=lse[0])
```

### 分页 KV 缓存

两种架构均可从只读页池计算注意力。页池和页表由调用方管理，允许请求共享前缀页。按每个请求的实际长度右下对齐，沿用上面的精度、窗口和空行语义。

```python
tk_ops.dispatch_attention_paged(q, k_cache, v_cache, out, block_table, seqlens_k,
                                max_seqlen_k, causal=True, lse=lse)
tk_ops.dispatch_attention_paged_varlen(q_flat, k_cache, v_cache, out_flat, cu_seqlens_q,
                                       block_table, seqlens_k, max_seqlen_q, max_seqlen_k,
                                       causal=True, window_left=511)
```

- 两个入口的可选参数均为 `causal=False, scale=None, lse=None, *, window_left=-1, window_right=-1`。稠密 Q/O 为 `[B,Nq,H,D]`，LSE 为 `[B,H,Nq]` 或 `[B,H,1,Nq]`。打包 Q/O 为 `[Tq,H,D]`，LSE 为 `[H,Tq]`，查询前缀沿用变长契约。查询总数、查询及键长度上界均不超过 `2^28`。
- K/V 同形连续 `[num_blocks,P,Hkv,D]`，也可直接传连续 `[num_tokens,Hkv,D]`（P=1）。页表是同卡 int32 `[B,cols]`，允许行跨距 ≥ cols 的列连续切片。连续同卡 int32 `seqlens_k[B]` 给出每行有效键数，须在 `[0,max_seqlen_k]` 内。要求 `cols ≥ ceil(max_seqlen_k/P)`，有效页号从 0 开始且小于 num_blocks，未用槽可填 -1。上界为 0 时允许空页池和零列表。
- C++ 在 [paged.cuh](kernels/hcu/attn/paged.cuh) 提供 `hk_ops::attention::launch_paged` 和 `launch_paged_varlen`。必选参数顺序同上，可选尾参为 `causal, win, scale, lse, stream`。K/V 传张量或 `cache_view<T>`，页表传 `table_view{ptr,B,cols,pitch}`（元素单位），长度传 `lengths_view{ptr,B}`。
- [子波前流式核](kernels/hcu/attn/decode.cuh) 覆盖短稠密查询（Nq ≤ 4）和打包单 token 解码（max_seqlen_q = 1）的小页、非对齐及长核不准入路径。对齐大页按查询长度、头比与并行度选择流式核或分页长核。
- 短稠密查询的 D=32/64/128/256 均支持 Split-KV，按有效跨度、并行度和容量选择分片数，按固定分片顺序归并 FP32 输出和 LSE。独立事件池每卡最多缓存 4 个 4 MiB 槽，争用时可临时异步分配。图捕获期间自动走单核，舍入可与分片路径不同。

### gfx938 OCP FP8 注意力

[FP8 接口](kernels/hcu/attn/fp8.cuh)沿用以上四种布局、掩码和页表规则。C++ 的 `launch_fp8`、`launch_varlen_fp8`、`launch_paged_fp8`、`launch_paged_varlen_fp8` 接收连续 `fp8_view{ptr, shape}`，在形状和索引参数后传 `fp8_scales{q, k, v, out}`，各项为 `descale_view{ptr, count}`。Python 在对应的 `dispatch_attention`、`dispatch_attention_varlen`、`dispatch_attention_paged`、`dispatch_attention_paged_varlen` 名称后加 `_fp8`，以关键字指定比例。例如已有同卡的紧致 Q、K、V 和输出时可调用

```python
tk_ops.dispatch_attention_varlen_fp8(q, k, v, out, cu_q, cu_k, max_q, max_k,
    causal=True, q_scale=sq, k_scale=sk, v_scale=sv, lse=lse)
```

- 仅支持 `gfx938`，D 为 64、128 或 256。Q、K、V 分别可用 E4M3FN 或 E5M2，拒绝 FNUZ。分页还接受 BF16/FP16 Q，此时省略 `q_scale`。每个 FP8 输入都必须乘以各自的反量化比例。
- 各比例独立选同卡连续 FP32 向量，长度为 1 或对应头数（Q/O 为 H，K/V 为 Hkv）。比例值须有限且为正。BF16/FP16 输出省略 `out_scale`，E4M3FN 输出必须提供，FP32 合并后除以该比例并饱和舍入。稠密查询的 FP32 LSE 仅取 `[B,H,Nq]`，打包查询取 `[H,Tq]`。
- 矩阵路径按 64 键块在线更新，分母保留 FP32，未归一化权重乘 256 后以 E4M3 参与 PV，存在量化误差。流式路径将 KV 成对解码到 FP32。短查询可复用分页工作区做确定性分片，图捕获退回单核，分片边界变化可能改变舍入和权重量化结果。

## Wave64 寄存器与共享向量

从 [kittens.cuh](include/kittens.cuh) 包含 [寄存器向量](include/hcu/types/register/rv.cuh) 和 [共享向量](include/hcu/types/shared/sv.cuh)。支持 BF16、FP16、FP32，长度为 16 的正倍数。同一 wave 的 64 个 lane 须共同参与布局转换和归约。共享向量的生产者和消费者之间由调用方同步。

| 布局 | lane 持有的逻辑下标 | 写回者 |
|---|---|---|
| `naive_l` | `64*i + lane`，尾段跳过越界位置 | 全部有效 lane |
| `ortho_l` | `16*i + lane%16` | `lane < 16` |
| `align_l` | `16*i + 4*(lane/16) + s`，`s=0..3` | `lane%16 == 0` |

[逐元素运算](include/hcu/ops/warp/register/vec/maps.cuh) 升至 FP32 计算，写回低精度时按最近偶数舍入。`max` 和 `min` 传播 NaN，异号零分别取正零和负零。[向量归约](include/hcu/ops/warp/register/vec/reductions.cuh) 忽略无效槽，结果广播到全 wave。[按行或列归约](include/hcu/ops/warp/register/tile/reductions.cuh) 支持覆盖或合入第三个参数，FP32 累加后转为目标类型。下面的示例对已加载的 tile 逐行减去最大值。

```cpp
using namespace kittens;
using X = rt_fl<32, 48, row_l>;
__device__ inline void center_rows(X& x) {
    X::col_vec peak;  // 每行一个值，长度 32
    row_max(peak, x);
    sub_row(x, x, peak);
    return;
}
```

`load<Axis>` / `store<Axis>` 的 tile 行轴可选 0、1、2，默认 2，列轴固定为 3。向量坐标只按长度缩放最后一维。单 wave RoPE、Softmax、RMSNorm 和 LayerNorm 示例位于 [wave 单测](tests/unit/hcu/wave.cpp)。

## C++ 接口与派发

通过 [kittens.cuh](include/kittens.cuh) 使用 `kittens` 命名空间，参考[单 wave 示例](tests/unit/hcu/headers.cpp)。寄存器 tile 的行列维度须为 16 的正倍数。`mma_AB`、`mma_ABt`、`mma_AtB`、`mma_AtBt` 接受同类型 BF16 或 FP16 输入，依次要求左右布局为行/列、行/行、列/列、列/行。累加器与结果均为 FP32 列布局，支持非零初值和原位累加。

[寄存器转换](include/hcu/ops/warp/register/tile/conversions.cuh)中，`swap_layout` 保留矩阵坐标，`transpose` 转置矩阵并翻转布局，`transpose_sep` 和方阵 `transpose_inplace` 转置矩阵并保留布局。`swap_layout_inplace` 返回新布局的引用，切回前只通过返回的引用访问。`subtile_inplace<Rows>(tile,idx)` 返回连续 Rows 行的视图，idx 按切片编号且须在范围内。`copy` 可直接写入可变视图，父 tile 须在视图使用期间保持有效。

[BF16 入口](kernels/hcu/gemm/bf16fp32/kernel.cuh) 与 [FP16 入口](kernels/hcu/gemm/fp16fp32/kernel.cuh) 可同时包含。分别以 `hk_gemm::matrix` 和 `hk_gemm::hf_matrix` 调用 `hk_gemm::launch(a, bt, out, stream)`。

对 M、N 为 64 的倍数且 K 为 32 的倍数的输入，若 M、N 分别为 256、128 的倍数，A、Bt 均对齐且各自元素数不超过 `INT_MAX`，K ≥ 1024 且 256×128 网格满足 `grid ≥ 128 × ceil(grid/144)`，则优先采用 [256×128×32 单缓冲](kernels/hcu/gemm/shared/block.cuh)，否则选择 64×64 小块或 128×128 大块。两种架构分别按网格、对齐及归约规模选择适用路径。大块在 A、Bt 均对齐且 K 为 64 的倍数时采用 128×128×64 单缓冲，其余大块采用 K32 双缓冲，均使用 LDS XOR 映射，A、Bt 独立选择 16 B 向量搬运或标量回退。其余合法输入进入统一的[受保护尾块内核](kernels/hcu/gemm/shared/masked.cuh)，无效输入补正零，仅写回有效元素。

对于 A、Bt 均对齐且 M、N、K 都是 64 的倍数的小网格（至多 192 个 64×64 块，512 ≤ K ≤ 8192），采用 64×64×64 单缓冲。部分小网格沿 K 分片，按固定顺序归约 FP32 部分和，舍入结果可能与不分片时略有不同。两种类型在同一个 `tk_kernel.so` 内共用 Split-K 槽位池，每卡缓存至多 4 个 4 MiB 工作区，用事件保护跨流复用，槽位争用时可临时异步分配。调用方无需传入工作区，图捕获时使用不分片的单核路径。

FP16 采用最近偶数舍入，常规测试对照 FP32 矩阵乘法转 FP16 的结果，使用 `atol=rtol=1e-3`。两种架构的部分全对齐整块复用 LDS 做 16 B 合并写回。输出偏移导致未对齐时使用标量写回。FP16 在上述小网格范围内还对至多 32 个块且 K > 6144 的输入启用确定性 Split-K。

## 吸收式 MLA 前向

[独立 C++ 入口](kernels/hcu/mla/kernel.cuh) 和 [Python 扩展](kernels/hcu/mla/binding.cpp) 只需要一份潜缓存。查询和缓存的前 512 维是吸收后的内容，末 64 维是位置分量。分数用全部 576 维做点积，值取同一缓存的前 512 维。单个折叠块内，四个 wave 分管互不重叠的列，[分块核](kernels/hcu/mla/decode.cuh) 把同一份缓存片段写入 LDS，先做点积，再通过转置读取做值聚合。其余矩阵路径在寄存器中复用片段。不同查询块可读取相同的缓存行。

用 `make standalone` 构建 `attn_mla`，`make python` 构建 `tk_mla.so`。`make check` 运行[独立程序](kernels/hcu/mla/standalone.cpp)和[参考测试](kernels/hcu/mla/test.py)。以下为单步解码示例。

```python
import torch
import tk_mla

q = torch.randn(2, 1, 16, 576, device="cuda", dtype=torch.bfloat16)
kv = torch.randn(4, 64, 576, device=q.device, dtype=q.dtype)
out = torch.empty(2, 1, 16, 512, device=q.device, dtype=q.dtype)
lse = torch.empty(2, 16, 1, device=q.device, dtype=torch.float32)
pages = torch.tensor([[2, 0], [1, 3]], device=q.device, dtype=torch.int32)
lengths = torch.tensor([97, 128], device=q.device, dtype=torch.int32)
tk_mla.dispatch_mla_paged(q, kv, out, pages, lengths, 128, causal=True, lse=lse)
```

Python 的 `dispatch_mla` 和 C++ 的 `hk_mla::launch` 均以 `q, kv, out` 开头。下表的后缀与参数按顺序追加。括号中的单头维可以省略，输出形状将查询末维改为 512。

| 后缀 | Q | KV | 其余位置参数 |
| --- | --- | --- | --- |
| 无 | [B,Nq,H,576] | [B,Nk,(1),576] | 无 |
| `_varlen` | [Tq,H,576] | [Tk,(1),576] | `cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k` |
| `_paged` | [B,Nq,H,576] | [blocks,P,(1),576] | `block_table, seqlens_k, max_seqlen_k` |
| `_paged_varlen` | [Tq,H,576] | [blocks,P,(1),576] | `cu_seqlens_q, block_table, seqlens_k, max_seqlen_q, max_seqlen_k` |
| `_paged_csr` | [Tq,H,576] | [pages,P,(1),576] | `qo_indptr, kv_indptr, kv_page_indices, kv_last_page_lens, max_seqlen_q, max_seqlen_k=-1` |
| `_work_v32` | [Tq,H,576] | [pages,P,(1),576] | `kv_page_indices, kv_last_page_lens, work_indptr, work_info_set, split_output, split_lse` |

- 两种架构都支持同型 BF16 或 FP16 输入与输出，H 和 P 为任意正整数。P 为 1 时可直接使用三维 token 池。张量须在同一设备、自然对齐且连续，页表允许单位列步长且行步长不小于列数。写入区域与其他张量不得重叠。各维和展平的有效查询行数上界须适合有符号 32 位索引，地址计算采用 64 位。
- 前缀是设备上的 int32 [B+1]，从 0 开始非递减，每段不超过对应长度上界。可含空段，Tq 必须为正。允许预分配 `cu_seqlens_q[B] <= Tq`、`cu_seqlens_k[B] <= Tk`。不读取未用的输入尾部，不写入查询终值之后的输出和 LSE，LSE 的行步长仍为 Tq。页表为 int32 [B,cols]，长度为 int32 [B]，均由调用方保证与所给上界一致。上界不超过页表容量。越界页号对应的列被屏蔽。核内解析前缀和页表，无主机回读。
- 可选关键字包括 `softmax_scale`（别名 `scale`，默认 1/24，须有限）、`causal`、`window_left`、`window_right`、`lse`。稠密位置中心为查询下标加 `causal_offset`（默认 0），其他模式按实际段长加 `nk - nq`。窗口两端均含边界，负半径表示无界，因果模式将右半径设为 0。LSE 使用自然对数和 FP32，稠密查询为 [B,H,Nq] 或 [B,H,1,Nq]，变长查询为 [H,Tq]。空 KV 或全掩码行写零，LSE 写负无穷。
- C++ 用 `hk_mla::view<T>{ptr,{...}}` 传入形状，页表可另传行步长（元素数）。末尾可传 `hk_mla::options`，包括流、缩放和掩码。Python 写入预分配输出并使用当前流。长上下文可按片序归并 FP32 结果与 LSE，分片数受单槽 16 MiB 限制。未传工作区时，图捕获只发射一个核，浮点归约顺序变化可能影响末位。
- 仅 gfx938 提供 [OCP FP8](kernels/hcu/mla/fp8.cuh)，在上述名称末尾再加 `_fp8`。KV 支持 E4M3FN 和 E5M2，拒绝 FNUZ。Python 用 FP32 设备张量 `kv_scale` [1] 乘键，`v_scale` [1] 乘值，后者默认复用前者。BF16 或 FP16 查询省略 `q_scale`，两种 FP8 查询可传 `q_scale` [1] 或 [H]。BF16 和 FP16 输出省略 `out_scale`，E4M3FN 输出可传 [1] 或 [H]，先除以比例再饱和编码。对齐的分块路径在写入 LDS 时展开 FP8，点积使用查询类型（FP8 查询展开为 FP16）。FP8 输出和仅满足 8 字节对齐的 FP8 查询矩阵路径保留原生 FP8 点积。调用方保证比例为正且有限，输入及缩放后的分数可用有限值表示。C++ 在选项之前传 `hk_mla::scales{kv,q,v,out}`，省略项用空视图。空的查询、键和输出比例均取 1，空的值比例沿用键比例。

### CSR 分页与外部工作区

`qo_indptr` 和 `kv_indptr` 是从 0 开始的非递减 int32 前缀，分别按查询和页计数。后者索引连续 int32 页号数组 `kv_page_indices`，允许复用页和空数组。每段有 `L` 页时，实际长度为 `L == 0 ? 0 : (L-1)*P + kv_last_page_lens[b]`。非空段的末页长度在 1 到 P 之间。P 为 1 时可用 `None` 或 C++ 空视图省去末页长度。非法页段按空段处理，非法页号只屏蔽该页。非负 `max_seqlen_k` 截断可见长度。负值采用页号容量乘 P 作为安全上界，以每批平均容量估算分片，均无需回读设备。

```python
# 复用上例的 q、kv、out 和 pages，两个查询各有两页。
ptr = torch.arange(3, device=q.device, dtype=torch.int32)
tail = torch.full((2,), 64, device=q.device, dtype=torch.int32)
logs = torch.empty(2, 16, device=q.device)
ws = torch.empty(tk_mla.split_workspace_floats(2, 16, 2), device=q.device)
tk_mla.dispatch_mla_paged_csr(q[:, 0], kv, out[:, 0], ptr, ptr*2, pages.flatten(),
                             tail, 1, lse=logs, lse_order="token_major",
                             workspace=ws, num_kv_splits=2, causal=True)
```

- `lse_order` 默认 `"head_major"`。选 `"token_major"` 时打包查询使用 [Tq,H]、[Tq,1,H] 或 [Tq,1,H,1]，四维查询使用 [B,Nq,H] 或 [B,Nq,H,1]。C++ 枚举为 `hk_mla::lse_layout`。
- `num_kv_splits` 为 0 时自动选取，正数按 64 和容量封顶，至少 1 片。`split_workspace_floats(active_tq,h,splits)` 返回三者乘积的 513 倍，`split_workspace_bytes` 返回字节数。打包查询用 `active_tq = min(Tq, B * max_seqlen_q)`，四维用 `B * Nq`。传入一维 FP32 `workspace` 后不使用内部池。多片时图捕获包含计算核与归并核。调用方须在流完成前保持缓冲有效，图重放期间固定其地址，并发流不得复用同一区域。
- `trusted_device_pointers` 默认关闭。仅当调用方保证同设备、分配范围和生命周期时才启用。此选项略过逐地址设备属性与分配边界查询，保留形状、对齐、输出不重叠与流检查。Python 的张量子类仍走完整校验。

### v3.2 持久化调度

[work.cuh](kernels/hcu/mla/work.cuh) 接收 int32 工作前缀 `work_indptr[workers+1]` 和 `work_info_set[works,8]`（也可展平）。每个工作者按前缀顺序遍历 32 字节记录。长度为 1 的前缀表示零个工作者，仍执行参数校验。工作者内按 16 或 32 个头分组并行，各组只写自己的头区间。字段依次为 `batch_idx, partial_qo_loc, qo_start, qo_end, kv_start, kv_end, kv_offset, padding`。两段区间均为左闭右开，查询下标和页号数组下标均为全局位置。`kv_offset` 为本片之后的词元数，只有末片使用末页长度。因果模式下第 `i` 个查询再从片尾屏蔽 `max(0, qo_end-qo_start-1-i-kv_offset)` 个词元。此入口由工作表决定分片，不接受窗口、工作区或显式分片数。

`partial_qo_loc < 0` 时直写最终结果，全部直出时可省略两个分片缓冲。否则按词元计的起始位置写入已归一化的 FP32 输出与自然对数 LSE。每槽打包 M 个查询时，连续的 `split_output` 可用 [S,M*H,512] 或 [S,M,H,512]，`split_lse` 可用 [S,M*H] 或 [S,M,H]，也可在任一种 LSE 形状末尾追加长度为 1 的维度。两者共享 S 和 M，M 为正，S*M 不超过 `INT_MAX`。M=1 即单步布局。调用方保证并发写入的行互斥，且归并只引用已生成的分片。

`tk_mla.reduce_mla_work_splits(split_output, split_lse, out, reduce_indptr, reduce_final_map, reduce_partial_map)` 对应 `hk_mla::reduce_work_splits`。每个 int32 `reduce_final_map[tiles,2]` 记录给出最终查询起止位置，`reduce_indptr[tiles+1]` 指向 `reduce_partial_map` 中各分片的首行。按表序用 LSE 加权归并，可传 `lse`、`lse_order` 和 `trusted_device_pointers`。空归并槽保留直出值，非空槽内负无穷分片权重为零。若多片 LSE 同为正无穷，则只对这些分片等权归并，最终 LSE 为正无穷。E4M3FN 归并输出可传 `out_scale`，只在最终写回时编码。

### gfx938 MLA v4.0

[纯指针头文件](kernels/hcu/mla/v40.cuh) 提供 `launch_paged_csr_v40` 与 `launch_work_v40`。仅支持 gfx938，gfx936 在编译和 Python 调用时均拒绝。以下两种调度共享前五个实参，均使用预分配输出。

```python
tk_mla.dispatch_mla_paged_csr_v40(query_nope, query_rope, kv_nope, kv_rope, out,
    qo_indptr, kv_indptr, kv_page_indices, kv_last_page_lens, max_seqlen_q,
    max_seqlen_k=-1, attn_sink=sink, causal=True, lse=lse, lse_order="token_major",
    workspace=workspace, num_kv_splits=4)
tk_mla.dispatch_mla_work_v40(query_nope, query_rope, kv_nope, kv_rope, out,
    kv_page_indices, kv_last_page_lens, work_indptr, work_info_set,
    split_output, split_lse, attn_sink=sink, causal=True, lse=lse, lse_order="token_major")
```

- 连续查询分别为 `float8_e4m3fn[T,H,512]`、`bfloat16[T,H,64]`。两个 KV 缓冲使用对应类型，形状分别为 `[pages,P,512]`、`[pages,P,64]`，各自可在末维前保留单头维。输出为 `bfloat16[T,H,512]`，两种 LSE 顺序和前缀容量规则同上。
- 每条 512 B NoPE 记录在前 448 B 存放 OCP E4M3FN，接着 14 B 按原始字节存放 E8M0 指数，每 32 元素读取一个。指数 0 表示零，255 表示正无穷，其余表示 `2^(B-127)`。64 元素共用比例时重复写两个相邻指数。最后 50 B 无需初始化。建议数据与反量化结果有限，非有限输入按照浮点运算传播。
- 解量化 NoPE 与 64 维 BF16 RoPE 拼成 512 维向量。点积和加权值均包括 RoPE。默认比例为 `1/sqrt(512)`，Python 可传 `softmax_scale`。C++ 显式传选项时用 `auto opt = hk_mla::defaults_v40();` 初始化，随后可覆盖 `opt.scale`。直接传入通用 `options{}` 会保留 v3.2 的 `1/24`。
- `attn_sink` 可省略或为连续 `float32[H]`。每头增加一个零值虚拟键，给定的 logit 不再乘比例，负无穷关闭该头的虚拟键。正无穷在真实分数有限时使输出为零且 LSE 为正无穷，NaN 传播到该头的输出与 LSE。没有可见键时输出为零，LSE 为该 logit，关闭时为负无穷。CSR 只在末片折入一次。工作表直出或在 `kv_offset == 0` 的唯一尾片折入，空片也遵守该规则。调用方须为每条被归并的查询提供恰好一个尾片，然后用 `reduce_mla_work_splits` 按 v3.2 映射归并。
- CSR 支持因果、滑窗和外部工作区图捕获。位置参数 `max_seqlen_k` 可用 `None` 表示自动上界，也可直接省略并传入 sink 张量。持久化调度沿用 32 B 记录、折叠的 FP32 分片缓冲和因果偏移，分片由表指定，不另接工作区或滑窗。两者均支持受托指针选项。非对齐、小头数、非二次幂页长或短缓存上界有流式路径。

## MoE 路由与分段 GEMM

`make standalone` 构建 `moe`，`make python` 构建 `tk_moe.so`。两个入口均在当前设备上异步执行，调用方预分配互不重叠的输出。以下示例依次执行路由、按专家重排、融合 Gate/Up、下投影和加权归并。

```python
import torch
import tk_moe as moe

T, D, N, E, K = 32, 256, 131, 8, 2
M = T*K + 7
def buf(*shape, dt=torch.bfloat16):
    return torch.empty(shape, dtype=dt, device="cuda")

x = buf(T, D).normal_()
logits = buf(T, E, dt=torch.float32).normal_()
w1 = buf(E, 2*N, D).normal_(std=0.05)
w2 = buf(E, D, N).normal_(std=0.05)
ids, weights = buf(T, K, dt=torch.int32), buf(T, K, dt=torch.float32)
offsets, rows = buf(E+1, dt=torch.int32), buf(T, K, dt=torch.int32)
a, mid, z, y = buf(M, D), buf(M, N), buf(M, D), buf(T, D)
moe.topk(logits, ids, weights, renormalize=True)
moe.permute(x, ids, a, offsets, rows)
moe.grouped_gemm(a, w1, offsets, mid, swiglu=True)
moe.grouped_gemm(mid, w2, offsets, z)
moe.unpermute(z, rows, weights, y)
```

- `topk` 接受 BF16、FP16、FP32 分数（有限值或 `-Inf` 掩码），输出 INT32 编号和 FP32 权重。路由数由输出宽度确定，范围为 1 到 E。默认 `mode="softmax"`。用 `mode="sigmoid"` 可另传有限的 FP32 `bias[E]`，按 `sigmoid(logit) + bias` 选择，返回无偏权重。无偏置时直接按原始分数排序，避免饱和或下溢改变次序。分数相同（含正负零）时优先小编号。无偏置的全 `-Inf` 行选前 K 个编号并返回零权重。`renormalize=False` 保留原权重，开启后除以所选权重之和，和为零时返回零。最后乘有限的 `routed_scaling_factor`，默认 1。
- `permute` 按展平的 token、路由顺序稳定排列各专家行，支持 BF16、FP16、INT8 及 gfx938 的 OCP FP8。越界专家不占行，对应 `rows=-1`。预留容量至少为 T×K。至多 512 个专家时按波前分段统计，前缀和排名均在设备上完成。更大的专家数走逐专家扫描。字节格式保留原始位，逐行比例需按同一映射排列。`unpermute` 支持 BF16 和 FP16，按路由下标从小到大用 FP32 累加，仅最后转换一次。跳过负数及超出容量的行号。
- `grouped_gemm` 处理连续的 `A[M,D]`、`W[E,P*N,D]`，输出 `[M,N]`。设备端 INT32 前缀 `offsets[E+1]` 须从 0 起非递减，终值至多 M，允许全部专家为空。仅写入前缀覆盖的行。单次发射不回读前缀，捕获图可更换同一缓冲区的分段。普通乘法 P=1，按专家计算 `A @ W.T`。启用 `swiglu=True` 后 P=2，权重前 N 行为 Gate，后 N 行为 Up，反量化后计算 `silu(Gate)*Up`，两半分别从第一个权重块开始。输入输出按 16 字节对齐、N 为 8 的倍数且输入每行字节数为 64 的倍数时，使用共享面板复用激活和权重。每行超过 512 字节时，即使 M/E 不超过 16 也使用共享面板。每行至多 512 字节且 M/E 不超过 16 时，以及不满足对齐或整除条件时，使用寄存器分块。
- BF16 或 FP16 的 A、W、输出同型，使用 FP32 累加，默认 `mode="none"`。INT8 及 gfx938 的 OCP E4M3FN、E5M2 要求 A 与 W 同型，输出可选 BF16 或 FP16。拒绝 FNUZ。量化输入须传 FP32 乘法因子 `scale_a`、`scale_b`。令 `G=ceil(D/128)`，`L=ceil(N/128)`。

| mode | 输入 | scale_a | scale_b |
| --- | --- | --- | --- |
| T | INT8 | [1] | [1] 或 [E] |
| R | INT8 | [M] | [E,P*N] |
| B128 | INT8 或 OCP FP8 | [M,G] | [E,P*L,G] |
| G128 | INT8 | [M,G] | [E,P*N,G] |

T、R 在全长 INT32 累加后转 FP32 并依次乘两个比例，溢出遵循二补码回绕。分组模式每 128 列先算局部点积，再按组顺序用 FP32 乘加。融合时分组权重比例也可传 `[E,2,L,G]` 或 `[E,2,N,G]`。Python 激活分组比例支持连续布局和逻辑 `[M,G]` 步长 `(1,M)`。其余张量均连续，各维为正数。

纯 HIP 接口在 [kernel.cuh](kernels/hcu/moe/kernel.cuh) 的 `hk_moe` 命名空间，使用 `view<T>{ptr,{...}}`。函数名和主张量顺序同 Python，路由参数用 `router`，缩放参数用 `scales`，列主序传物理 `[G,M]` 和 `column_a=true`，末尾可传 `hipStream_t`。gfx938 的 OCP 接口另见 [grouped_gemm_fp8](kernels/hcu/moe/fp8.cuh)。参考 [C++ 示例](kernels/hcu/moe/standalone.cpp)及[边界测试](kernels/hcu/moe/test.py)。

## 训练算子与可微接口

`make all` 构建纯 C++ 程序 `train`。`make python` 另构建 `tk_train.so`。将对应架构的构建目录及 [train](kernels/hcu/train/) 加入 Python 模块路径后，可直接使用[可微接口](kernels/hcu/train/training.py)。

```python
import training as tr

# x [T,D], gate_up [2I,D], down [D,I], head [V,D], labels [T]
z = tr.swiglu(tr.linear(x, gate_up))
logits = tr.linear(tr.linear(z, down), head)
loss = tr.cross_entropy(logits, labels, "mean", -100, 0.1, 0.0001)
loss.backward()
```

`Linear`、`BMM`、`SwiGLU`、`GeGLU`、`CrossEntropyLoss`、`FP8Linear` 为一阶 `torch.autograd.Function`。小写函数对应各自的 `apply`，按位置传参。反向接收连续梯度或单标量广播。Linear 可传一维偏置。BMM 支持单批次广播。参见组合 RMSNorm、RoPE、因果 GQA 和残差的 [Decoder](kernels/hcu/train/decoder.py) 及 [FP64 梯度对照与算子拦截测试](kernels/hcu/train/test.py)。半精度 `decoder` 将损失之前的计算封装为一个一阶自动微分节点，梯度合并顺序固定。`composed_decoder` 保留逐算子组合接口，测试逐位核对两种实现的输出及全部梯度。

### 预分配接口

[纯 HIP](kernels/hcu/train/kernel.cuh) 使用 `hk_train::view<T>{ptr,{...}}`，可传第三个参数指定第一维的元素步长。形状均为正数，最多四维，默认连续。最后可传同设备的流。Python [绑定](kernels/hcu/train/binding.cpp) 使用当前流，输出由调用方提供。除明确的原位梯度外，输出与其他存储跨度不得相交。

- `tk_train.gemm(a,b,out,mode="NT")` 与 `bmm` 支持二维和三维。模式的两个字母分别指定左右物理矩阵的变换，N 保持，T 转置。变换后为 `[M,K] @ [K,N]`。三维批次内连续，批次步长至少为单矩阵长度，输入可为零步长广播。BF16 或 FP16 同型输入，FP32 累加，输出同型或 FP32。小网格深 K 按固定顺序归并分片，图捕获或无空槽时使用单核。分片与单核因求和顺序可有舍入差异。每卡最多四个 16 MiB 懒初始化槽位。
- `glu(gate,up,out,act)`、`glu_backward(grad,gate,up,dg,du,act)` 支持 BF16 和 FP16。传 `up=None` 时沿末维对半拆分，梯度写入打包的 dg，传 `du=None`。act 取 `silu`、精确 GeGLU 的 `none` 或近似 GeGLU 的 `tanh`。
- `cross_entropy(logits,targets,loss,lse,ignore_index=-100,label_smoothing=0.,z_loss=0.)` 和 `cross_entropy_backward(grad_loss,logits,targets,lse,dlogits,...)`。BF16、FP16 或 FP32 的 `[Rows,V]` 允许行间隙。标签为 INT32 或 INT64，其余行向量为 FP32。平滑系数在 [0,1) 内，非负 z_loss 乘自然对数 LSE 的平方。越界与忽略标签的损失、梯度均为零。允许用负无穷屏蔽词表列。有效目标被屏蔽，或平滑系数为正且存在被屏蔽列时，损失为正无穷。全屏蔽行的 LSE 为负无穷，反向将概率与 z_loss 的贡献设为零，保留有效标签的负目标分布。高层支持 none、sum、mean，均值只计有效行，全忽略时返回零。低层可在反向将同一张量同时传给 dlogits 和 logits，要求起址、行距、形状和类型一致。该调用覆盖原值。

### gfx938 OCP FP8 训练

[FP8 入口](kernels/hcu/train/fp8.cuh) 支持 E4M3FN 和 E5M2，拒绝 FNUZ。比例为 FP32 反量化乘数。`gemm_fp8(a,b,out,scale_a,scale_b,mode="NT",group="T")` 和 `bmm_fp8` 接受四种编码配对，输出 BF16、FP16 或 FP32。T 用两个 [1]，R 用 [M] 和 [N]。B128 每 128 个 K 元素独立缩放，设 G 为 K 向上除以 128，比例为 [M,G] 和 [ceil(N/128),G]，右侧也支持 [N,G]。R 和 B128 的比例可独立前置批次维。

`quantize_transpose_fp8(x,y,yt,scale,scale_t,group="B128",known_scale=None)` 读取 BF16 或 FP16 的 [M,N]，写出 [M,N] 与 [N,M]。B128 在每个方向沿末维独立计算每行每 128 个元素的比例，含尾组。T 可传已知正有限 [1]，否则在调用方的比例槽内清零、并行归约非负峰值并转换比例，再生成双视图。自动 T 依次发射四个核，已知 T 和 B128 各发射一个。实测运行时通过 `hipGraphGetNodes` 枚举单次调用的捕获图时，自动 T 返回两个节点，已知 T 和 B128 各返回一个。图节点数取决于运行时。比例为有限值绝对最大值除以 448 或 57344，下限为 FP32 最小正规数，零组取 1。无穷值饱和，NaN 不参与峰值统计。`fp8_linear(x,w,"T")` 前向使用 E4，反向梯度使用 E5，执行 NT、NN、TN。选择 B128 时反向使用独立转置比例与转置视图，按 NT 执行两次乘法。

## 上游来源
本项目选择性适配 [HazyResearch/HipKittens](https://github.com/HazyResearch/HipKittens.git) 的接口和算子示例，遵循 [MIT 许可证](LICENSE)。
- 上游分支: main
- 上游 Commit: aa66af163255c742201f6c2b1dfc81b6cb9b09eb
- Modified by Hygon Information Technology Co., Ltd.
- [上游来源与适配范围](docs/upstream.md)
