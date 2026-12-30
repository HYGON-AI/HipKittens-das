<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->

# 上游来源与适配范围

本工程选择性适配 [HazyResearch/HipKittens](https://github.com/HazyResearch/HipKittens/tree/aa66af163255c742201f6c2b1dfc81b6cb9b09eb) 提交 `aa66af163255c742201f6c2b1dfc81b6cb9b09eb` 的接口和算子示例，沿用 [MIT 许可](../LICENSE)。下表上游路径相对该提交，`origin/cdna3@5cba0d2f` 仅作为示例和单测结构参考。构建及运行均不需要上游工作树。

另参考 [sim/int8 固定提交](https://github.com/HazyResearch/HipKittens/tree/f54e7a57fc4c860ceebb1e34bd7cb64d248dab4e) 的 `include/common/base_types.cuh`、`include/types/register/rt*.cuh`、`include/ops/warp/register/tile/mma.cuh` 和 `kernels/gemm/int8int32/INT8_4wave/4_wave.cu`。保留无比例 INT32 点积接口语义，按 HCU 的 16×16×32 MMAC 重新实现[整数指令](../include/hcu/arch/integer.cuh)与[分块 GEMM](../kernels/hcu/gemm/int8fp32/tile.cuh)。gfx936 采用原生累加槽位，gfx938 直接累加到列布局。分组比例、分片归约和动态激活量化为本工程扩展。验证见 [Wave64 测试](../tests/unit/hcu/integer.hpp) 和[算子测试](../kernels/hcu/gemm/int8fp32/test.py)。不引入上游二进制或构建依赖。

| 上游参考 | 本工程实现 | 适配范围 |
| --- | --- | --- |
| `kernels/cdna4/attn/{gqa_backwards,gqa_causal_backwards}/` | [注意力反向](../kernels/hcu/attn/backward.cuh)、[四波协作核](../kernels/hcu/attn/bwd_core.cuh)、[反向绑定](../kernels/hcu/ops_bwd/binding.cpp) | 双架构稠密与打包变长 GQA，支持滑动窗口和四档头维。按查询与键分两次扫描，以 FP32 定序归并替代全局浮点原子累加。图捕获无需临时分配 |
| 本工程四个前向算子的导数 | [反向聚合入口](../kernels/hcu/ops_bwd/kernel.cuh)、[RoPE](../kernels/hcu/rotary/backward.cuh)、[Softmax](../kernels/hcu/softmax/backward.cuh)、[归一化](../kernels/hcu/layernorm/backward.cuh) | 独立双架构训练模块，支持可选前向统计量、确定性列梯度归约与无外部工作区的图捕获 |
| `kernels/cdna4/epilogue_fusion/gemm_base.cuh`、`epilogues/`、`ops/` | [动态分块和确定性归并](../kernels/hcu/gemm/epilogue/tile.cuh)、[累加器写回](../kernels/hcu/gemm/epilogue/apply.cuh) | 双架构 BF16/FP16，按行映射成对权重，覆盖逐元素、广播、SwiGLU、两种 RoPE 和独立三输出 QKV。新增 bias，采用 FP32 计算与最近偶数舍入 |
| `kernels/cdna4/epilogue_fusion/aux_reduce.cuh`、`hk.py`、`tests/` | [C++ 分派](../kernels/hcu/gemm/epilogue/kernel.cuh)、[Python 聚合入口](../kernels/hcu/gemm/epilogue/binding.cpp)、[独立程序](../kernels/hcu/gemm/epilogue/standalone.cpp)、[测试](../kernels/hcu/gemm/epilogue/test.py) | 支持 inv_rms、residual_rms、residual_rms_gamma，尾列按真实宽度归约。图捕获使用调用方提供的 FP32 分块平方和缓冲。全部 15 个操作的形状和公式见 [接口说明](../README.md) |
| `include/kittens.cuh`、`include/cdna3/includes.cuh`、`kernels/common.mk` | [入口](../include/kittens.cuh)、[构建配置](../make/hcu.mk) | 显式选择 gfx936 或 gfx938，分离纯 HIP 目标和 Python 扩展，检查宏与设备编译目标 |
| `include/cdna3/common/` | [BF16 和 FP16 类型及转换](../include/hcu/common/base_types.cuh)、[gfx936](../include/hcu/arch/gfx936/intrinsics.cuh)、[gfx938](../include/hcu/arch/gfx938/intrinsics.cuh) | wave64，BF16 和 FP16 标量及成对转换，按目标选择 MMAC 与舍入实现 |
| `include/cdna3/types/` | [动态全局视图](../include/hcu/types/global/gl.cuh)、[寄存器 tile](../include/hcu/types/register/rt.cuh)、[共享 tile](../include/hcu/types/shared/st.cuh) | 保留坐标、行列布局与分块，64×32 和 32×32 的共享 tile 采用 XOR 地址映射 |
| `include/cdna3/ops/warp/register/tile/`、`include/cdna4/ops/warp/register/tile/`、`kernels/cdna4/attn/gqa/kernel.cpp` | [矩阵乘累加](../include/hcu/ops/warp/register/tile/mma.cuh)、[布局和类型转换](../include/hcu/ops/warp/register/tile/conversions.cuh)、[行列映射](../include/hcu/ops/warp/register/tile/maps.cuh) | 四种转置组合统一使用 FP32 列布局累加器。布局交换使用原始位，行切片用视图访问。以 [wave 单测](../tests/unit/hcu/wave.cpp) 核对 GQA 中的两段乘法和布局。完整前向见下项 |
| `kernels/cdna4/attn/gqa`、`kernels/cdna4/attn/gqa_causal` | [注意力前向](../kernels/hcu/attn/kernel.cuh) | 4 个 wave 共享 K/V。[长序列路径](../kernels/hcu/attn/long.cuh) 对 16 B 对齐的 Q/K/V/O、Nkv ≥ 1024、D 为 64/128/256 且单块跨度可表示时使用分段直写与矩阵转置读，其余走通用路径。两条路径均逐块精确重缩放，输出可选 FP32 自然对数 LSE。无窗稠密因果默认左上对齐，右下对齐传 `Nkv-Nq`。本地扩展[变长与滑窗](../kernels/hcu/attn/varlen.cuh)，变长按段右下对齐，设备端定位 int32 前缀，窗口按 CTA 裁剪 K 区间。扩展入口按上述对齐与跨度约束，对 D=128/256 或 D=64 且 K 上界 ≥ 256 使用长核。快速最大值和 [0,1] 概率 RNE 假定输入、点积及缩放分数有限，只允许内部负无穷掩码，不保证 NaN/Inf 传播或 FP32 溢出行为 |
| 本地扩展（双架构） | [分页 KV 注意力](../kernels/hcu/attn/paged.cuh) | C++ `launch_paged` / `launch_paged_varlen`，Python `dispatch_attention_paged` / `dispatch_attention_paged_varlen`。支持四阶连续页池、三阶单 token 页池、按行跨距寻址的 int32 页表与共享只读页。长核按 16 行单页面板直写 LDS。[流式解码](../kernels/hcu/attn/decode.cuh) 覆盖小页、非对齐短查询与打包单 token 等路径。短稠密查询的 D=32/64/128/256 均可用确定性 Split-KV，捕获时不分片 |
| 本地扩展（gfx938） | [OCP FP8 注意力](../kernels/hcu/attn/fp8.cuh) | 稠密、变长、分页与打包分页的 C++ / Python 前向入口，独立逐张量或逐头反量化，D=64/128/256，分页支持半精度 Q，输出 BF16/FP16 或显式给定比例的 E4M3FN。 |
| `include/cdna3/common/base_ops.cuh`、`include/cdna{3,4}/types/{register/rv,shared/sv}.cuh` | [基础运算](../include/hcu/common/base_ops.cuh)、[rv](../include/hcu/types/register/rv.cuh)、[sv](../include/hcu/types/shared/sv.cuh) | 以 FP32 计算并按 RNE 写回，支持标量与成对操作，向量长度为 16 的正倍数 |
| `include/cdna{3,4}/ops/warp/memory/vec/`、`include/cdna{3,4}/ops/warp/register/vec/` | [全局读写](../include/hcu/ops/warp/memory/vec/global_to_register.cuh)、[共享读写](../include/hcu/ops/warp/memory/vec/shared_to_register.cuh)、[转换](../include/hcu/ops/warp/register/vec/conversions.cuh)、[映射](../include/hcu/ops/warp/register/vec/maps.cuh) | 按 wave64 重排三种布局，重复布局只允许唯一 lane 写回，末段排除无效槽 |
| `include/cdna{3,4}/ops/warp/register/{tile,vec}/reductions.cuh` | [tile 归约](../include/hcu/ops/warp/register/tile/reductions.cuh)、[向量归约](../include/hcu/ops/warp/register/vec/reductions.cuh) | 16 lane 内用 DPP，跨四个象限用 XOR 置换。行列广播和归约兼容寄存器行切片，支持 FP32 统计量 |
| `include/cdna3/ops/warp/shared/tile/`、`include/cdna3/ops/{warp,group}/memory/tile/` | [协作加载](../include/hcu/ops/group/memory/tile/global_to_shared.cuh)、[共享块读取](../include/hcu/ops/warp/memory/tile/shared_to_register.cuh)、[寄存器读写](../include/hcu/ops/warp/memory/tile/global_to_register.cuh) | 普通指针访存，支持 4 wave 协作、整块及子块行列布局读取、行列布局写回共享 tile，按各输入对齐情况选择向量或标量搬运 |
| `analysis/bf16_gemm/mi325x/kernel_1024.cpp`、`kernels/cdna4/gemm/bf16fp32/` | [BF16](../kernels/hcu/gemm/bf16fp32/kernel.cuh)、[FP16](../kernels/hcu/gemm/fp16fp32/kernel.cuh)、[大块](../kernels/hcu/gemm/shared/block.cuh)、[尾块](../kernels/hcu/gemm/shared/masked.cuh) | 保留三参数调用和上游 7 组数值测试。两种输入类型共用 64²、128²、256×128 整块和确定性 Split-K，按目标选择缓冲、写回和网格分组。任一维有尾块时整次调用采用单缓冲掩码路径 |
| `include/pyutils/pyutils.cuh`、`kernels/cdna4/epilogue_fusion/` | [张量与设备检查](../include/pyutils/pyutils.cuh)、[绑定](../kernels/hcu/gemm/bf16fp32/binding.cpp) | 检查 dtype、形状、连续性、同卡与输出重叠，使用当前 stream 并恢复调用方设备 |
| `include/cdna3/ops/warp/register/tile/conversions.cuh` | [寄存器掩码与填充](../include/hcu/ops/warp/register/tile/conversions.cuh) | 支持两种布局、非方阵和行切片。按视图内坐标，`tril` 保留 `r-c >= row_idx`，`triu` 保留 `r-c <= row_idx`。`make_causal` 和 `make_causal_t` 分别取偏移 0。左、上填充严格小于边界的列、行，右、下填充大于等于边界的列、行。默认填 0，未遮挡处始终复制源值，支持原位。 |
| `kernels/cdna4/rotary/kernel.cpp` | [RoPE](../kernels/hcu/rotary/kernel.cuh) | 分半旋转，动态头长、表长和部分旋转，按序列位置取表，保留尾部位模式 |
| `kernels/cdna4/softmax/kernel.cpp` | [Softmax](../kernels/hcu/softmax/kernel.cuh)、[行归约](../kernels/hcu/ops/rows.cuh) | 16 lane、wave64 与多 wave 分工。FP32 最大值与指数和，支持任意合法行数 |
| `kernels/cdna{3,4}/layernorm/kernel.cpp` | [LayerNorm 与 RMSNorm](../kernels/hcu/layernorm/kernel.cuh)、[独立绑定](../kernels/hcu/ops/binding.cpp) | 去掉随机 dropout，提供可选残差。先舍入残差和再归一化，统计量使用 FP32。复用 wave64 向量，在 [Python 测试](../kernels/hcu/ops/test.py) 中对照 PyTorch |

gfx936 使用基础 MMAC。其原生累加布局与公开 `col_l` 不同，GEMM 在整个 K 循环保持原生布局，写回前转换一次。gfx938 使用带 `lit lts` 修饰符的 MMAC，直接按列布局累加。两种架构共用尾块边界判断、正零填充和受保护写回。

FP16 路径在本工程的 BF16 流水线基础上扩展，以 FP32 寄存器累加，使用最近偶数舍入写回。两种类型由同一 Python 扩展按输入类型分派，并共用有界工作区。

GEMM 的独立程序和 Python 入口支持 BF16 或 FP16 同类型输入输出、FP32 累加的 `A @ Bt.T`。gfx938 另提供 OCP 缩放 GEMM。不含分布式算子。构建命令与调用示例见 [README](../README.md)，接口和算子分别由[单 wave 单测](../tests/unit/hcu/wave.cpp)、[BF16 独立 GEMM](../kernels/hcu/gemm/bf16fp32/standalone.cpp)、[FP16 独立 GEMM](../kernels/hcu/gemm/fp16fp32/standalone.cpp) 及 [BF16 尾块](../kernels/hcu/gemm/bf16fp32/test_tails.py)、[FP16 尾块](../kernels/hcu/gemm/fp16fp32/test_tails.py) 验证。

## gfx938 的 OCP 8 位片段

仅在 `KITTENS_GFX938` 下提供 `fp8e4m3`（E4M3FN）与 `fp8e5m2`（E5M2，别名 `bf8`）。原始字节保留负零和非规格数，不能按 FNUZ 解释。数值转换显式调用 `base_types::convertor` 或 `copy`，默认采用最近偶数舍入并饱和到最大有限值（含无穷输入），NaN 仍为 NaN。`arch::encode_fp8<T,false>` 与 `copy_nonsat` 提供非饱和上溢语义。

`row_l` 基块为 16×32，`col_l` 为 32×16。每 lane 持有连续 8 个 K 元素。`transpose` 仅交换外层片段和布局，`swap_layout` 与保持布局的转置要求两轴均为 32 的倍数。64 列共享面板按 8 字节组做 XOR。四种 `mma_*` 允许两种编码任意配对，K 必须为 32 的正倍数，累加器为 FP32 `col_l`。

[缩放 GEMM](../kernels/hcu/gemm/fp8fp32/kernel.cuh) 使用上述 OCP 片段，支持整张量与行列 FP32 比例。海光扩展沿 K 每 128 个元素分组累加，提供 B128（逐行与权重块）、B2D（双端块）和 G128（逐行与逐列）。B128 支持零拷贝列主序激活比例，Python 传逻辑 `[M,kg]`、步长 `(1,M)`，C++ 传物理 `[kg,M]` 和 `group_k::k128_col_a`，其中 `kg=ceil(K/128)`。`hk_fp8::launch` 与 [`tk_fp8.dispatch_scaled_mm`](../kernels/hcu/gemm/fp8fp32/binding.cpp) 支持 BF16、FP16 或 FP32 输出。独立扩展与 `gemm_fp8` 仅为 gfx938 构建，拒绝 FNUZ。与 16 位 GEMM 共用[事件租用逻辑](../kernels/hcu/gemm/shared/workspace.cuh)，FP8 自有每卡 16 MiB 缓存上限，捕获时禁用分片。接口示例、派发和约束见 [README](../README.md)，测试见[独立程序](../kernels/hcu/gemm/fp8fp32/standalone.cpp)与[双卡测试](../kernels/hcu/gemm/fp8fp32/test.py)。

## 吸收式 MLA

上游同一提交的 `analysis/mla_decode/plot.py` 收录 [ROCm/aiter #2039](https://github.com/ROCm/aiter/pull/2039) 的解码延迟表。这里只借用其批次与上下文维度作为问题定义参考。图中的设备和计时数据不能用于判断本工程的性能。[本地实现](../kernels/hcu/mla/kernel.cuh) 将 576 维的单头缓存同时用于分数和 512 维的值聚合，独立提供稠密、变长、分页及分页变长入口。[测试](../kernels/hcu/mla/test.py) 使用显式 FP32 参考，覆盖掩码、尾块、图捕获和 gfx938 的两种 OCP 编码。

v3.2 的 [CSR 与持久化入口](../kernels/hcu/mla/work.cuh) 对照 ROCm/aiter 提交 `435819b1991d54a726295f1d801aad3cc2b07045` 中的 `csrc/include/mla.h`、`csrc/kernels/mla/hk/mi3xx_v32_fwd_decode_m16x8_fp8_fp8.cuh` 和 `csrc/include/mla_reduce_kernels.cuh`。对齐 32 字节工作记录、全局页区间、按词元计的因果偏移与两列归并映射。分页调用参考 `aiter/mla.py` 的解码与预填充接口。实现复用本仓 Wave64 分块核，工作表由调用方提供。纯指针入口无需链接框架，外部工作区支持多分片图捕获。多步解码支持将查询步与头维折叠，分片位置和归并映射仍按词元计数。各工作者的头块独立调度。测试使用 FP64 参考核对多查询步、空段及末页，并覆盖空工作表与无穷 LSE 的归并。

[v4.0 入口](../kernels/hcu/mla/v40.cuh) 对照 ROCm/aiter 同一提交的 `csrc/kernels/mla/hk/doc/hk_mla_v40_gen1_spec.md`、`hk_mla_v40_fwd_decode_gen1_common.cuh` 与 `mi35x_v40_fwd_decode_m16x8_fp8bf16_fp8bf16_gen1.cuh`（后两者在同一 hk 目录）。保留四缓冲、成对 E8M0 与尾片虚拟键语义，并允许每 32 个元素使用独立比例。gfx938 采用本仓四波协作、共享 K/V 面板与在线稳定归并。测试覆盖完整 512 维值向量、脏填充、空行及图重放。此处只实现算子接口，不依赖外部仓库的构建产物。

## MoE 前向

[设备端分段 GEMM](../kernels/hcu/moe/grouped.cuh)、[路由](../kernels/hcu/moe/routing.cuh)和[行重排](../kernels/hcu/moe/reorder.cuh)由本工程实现。沿用本仓已有 Wave64 片段和海光 MMAC 封装，未迁入上游 MoE 实现。两种架构均提供 BF16、FP16、W8A8 分段 GEMM 及 Gate/Up 融合，gfx938 另提供 OCP FP8 块缩放。单卡专家前缀和稳定行映射均在设备上生成。范围限于本地专家前向，不含跨卡通信和反向传播。用法见 [README](../README.md)，验证入口见 [C++](../kernels/hcu/moe/standalone.cpp) 和 [Python](../kernels/hcu/moe/test.py)。

## 训练闭环

[矩阵乘](../kernels/hcu/train/matrix.cuh)、[双视图量化](../kernels/hcu/train/fp8.cuh)、[门控](../kernels/hcu/train/activation.cuh) 与[交叉熵](../kernels/hcu/train/loss.cuh) 使用本工程的 Wave64 指令封装及布局。该模块由本工程独立实现。事件槽的所有权协议沿用 MLA 的设计，训练模块独立分配，争用时回退单核。[可微接口](../kernels/hcu/train/training.py) 组合本仓算子，[验证程序](../kernels/hcu/train/test.py) 使用 PyTorch 作为数值参考。范围限于一阶导数和单卡训练。

## 外部张量接入

[桥接头](../kernels/hcu/bridge/aiter.cuh) 由本工程实现，按调用方类型的公开方法提取设备指针和视图，复用本仓 MLA、MoE 和训练实现。外部枚举映射、流的获取与 JIT 注册留在调用方。桥接层不包含外部算子或框架头文件，也不要求外部结构体与本仓视图具有相同的二进制布局。[独立样例](../kernels/hcu/bridge/standalone.cpp) 用自定义类型验证这一约定，架构与编译器选项见[构建说明](../README.md)。
