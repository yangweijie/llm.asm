# Qwen3.5 / Ternary-Bonsai-2-4B-PTQ1_0 移植规格（Apple M4 Metal / arm64）

> 本规格只写可从源码与 GGUF 头指认的可执行事实。事实来源分三类：
> 1) 目标权重 `/Volumes/data/.lmstudio/models/prism-ml/Ternary-Bonsai-2-4B-gguf/Ternary-Bonsai-2-4B-PTQ1_0.gguf`（GGUF v3，426 张量，50 KV，下文「GGUF 头实测」）；
> 2) 参考实现 `/Volumes/data/git/c/llama.cpp-PrismML`（HEAD `d9963a723`，下文引用均相对此根）；
> 3) 本仓库 `/Volumes/data/git/c/llm.asm2`（`01-qwen3-inference/arm64/metal/` 下的 Qwen4 Metal 引擎）。
>
> 本文件是「照着写代码」的规格，不是性能报告。文中所有「实测」均指本会话实际执行过的只读解析/运行；未执行的项目在文末单独列出。

---

## 0. 关键标识符与一句话总览

- **架构**：`general.architecture = qwen35`，32 层；**不是** 28 层线性注意力：`qwen35.full_attention_interval = 4`，故 `(il+1) % 4 != 0` 的 24 层为 GDN 线性注意力，`(il+1) % 4 == 0` 的 8 层为全注意力（`src/models/qwen35.cpp:18-26`）。
- **GDN（线性）层**：`il ∈ {0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30}`
- **全注意力层**：`il ∈ {3,7,11,15,19,23,27,31}`
- **权重全部 Hadamard 折进**：GGUF 中 200 个折叠权重 + `token_embd.weight` 是 `W_f = W·D·H`；运行时对 matmul 激活做 `H(D·x)`；embedding 查表做逆变换 `D·(H·z)`；`tied_output=true`，无 `output.weight`。
- **量化**：`general.file_type = 143`（PTQ1_0，128 值/块，28 B/块，1.75 bpw 纯三值），201 个张量；其余 225 个为 F32；无任何 bias 除 `ssm_dt.bias`；无 MTP/nextn 张量。
- **状态**：24 层 GDN 的 conv 历史 `3×8192` f32 + SSM 状态 `32×128×128` f32；8 层全注意力的 K/V cache（F16 参考实现 / f32 本引擎实现，见 §4.3）。

---

## 1. 模型清单与完整张量表

### 1.1 超参数（GGUF KV 实测，50 项）

| KV 键 | 值 | 用途 |
|---|---|---|
| `general.architecture` | `qwen35` | 架构 |
| `general.name` / `general.size_label` | `Ternary-Bonsai-2-4B` / `4B` | 标识 |
| `general.file_type` / `general.quantization_version` | `143` (PTQ1_0) / `2` | 量化 |
| `qwen35.block_count` | `32` | 层数 L |
| `qwen35.embedding_length` | `2560` | hidden / `n_embd` |
| `qwen35.feed_forward_length` | `9216` | FFN 中间维 |
| `qwen35.attention.head_count` | `16` | q 头数 |
| `qwen35.attention.head_count_kv` | `4` | kv 头数（GQA 4:1） |
| `qwen35.attention.key_length` / `value_length` | `256` / `256` | `head_dim` |
| `qwen35.rope.dimension_count` | `64` | RoPE 维数 `n_rot` |
| `qwen35.rope.dimension_sections` | `[11,11,10,0]` | mrope 分段（text-only 退化为普通 RoPE） |
| `qwen35.rope.freq_base` | `10000000.0` (1e7) | RoPE 基频 |
| `qwen35.attention.layer_norm_rms_epsilon` | `9.999999974752427e-07` | 所有 RMS / l2norm 的 eps = 1e-6 |
| `qwen35.full_attention_interval` | `4` | 层类型划分 |
| `qwen35.ssm.conv_kernel` | `4` | 因果深度卷积 tap 数 |
| `qwen35.ssm.state_size` | `128` | `head_k_dim = head_v_dim = d_state = 128` |
| `qwen35.ssm.group_count` | `16` | `num_k_heads` (`ssm_n_group`) |
| `qwen35.ssm.time_step_rank` | `32` | `num_v_heads` (`ssm_dt_rank`) |
| `qwen35.ssm.inner_size` | `4096` | `d_inner = 32 × 128`，conv 通道 = `4096 + 2×16×128 = 8192` |
| `qwen35.context_length` | `262144` | GGUF 声明的模型最大上下文；**不是**本引擎可用上限，见 §4.3/§4.4（实现上限 `CTX=4096`，实际安全上限 `pos ≤ 2050`） |
| `prism.hadamard.version` | `2` | tied output 契约版本 |
| `prism.hadamard.tied_output` | `True` | 无 `output.weight` |
| `prism.hadamard.block_size` | `512` | FWHT 块宽 |
| `prism.hadamard.transform` | `normalized-sylvester-walsh-hadamard` | H 定义 |
| `prism.hadamard.axis` | `input-last-dimension` | 沿 `ne0` 分块 |
| `prism.hadamard.sign_mode` | `explicit` | 显式 sign 向量 |
| `prism.hadamard.gdn_v_grouped` | `True` | `ssm_out` 输入需头序重排 |
| `prism.hadamard.sign_widths` | `[2560, 4096, 9216]` | sign 切段宽度 |
| `prism.hadamard.sign_values` | 长度 `15872`，值域 `{-1, +1}` | 三段拼接的扁平符号数组 |
| `prism.hadamard.weight_names` | 长度 `200` | 折叠权重名单（不含 `token_embd.weight`） |
| `prism.hadamard.inverse_weight_names` | `['token_embd.weight']` | 逆向变换名单 |
| `tokenizer.ggml.model` / `pre` | `gpt2` / `qwen35` | pre 正则须用 qwen35 版 |
| `tokenizer.ggml.tokens` / `merges` | `248320` / `247587` | 词表 |
| `tokenizer.ggml.eos_token_id` / `bos_token_id` / `padding_token_id` | `248046` / `248044` / `248044` | 特殊 id |
| `tokenizer.ggml.add_bos_token` | `False` | 不自动加 BOS |

**GGUF 文件布局（实测）**：
- `magic = GGUF`, `version = 3`, `n_tensors = 426`, `n_kv = 50`；
- `tensor_infos_end = 11037509`，`data_section_start = 11037536`（32 字节对齐；**注意** `general.alignment` 不在 KV 中，32 是 GGUF 默认对齐值）；
- 张量记录顺序为 `[name: u64 len + bytes][ndims: u32][dims: ndims × u64][type: u32][offset: u64]`；张量字节 = `align_up(row_bytes(dim0, dtype) × ∏dim[1:], 32)`；按此公式复算 426 个 offset 与文件内记录 **0 处不符**，末字节 = `938512384` = 文件大小 `949549920` − `11037536`。

### 1.2 完整张量表（22 种名称模板，覆盖全部 426 个张量）

GGUF 维度按 `dims[0]` 最快变化（矩阵为 `[ne0=输入维 K, ne1=输出行数]`；`ssm_conv1d.weight` 为例外 `[4 taps, 8192 channels]`）。PTQ1_0 行字节 = `(K/128)×28`。

| 名称模板（`<L>` 为层号） | 数量 | 形状 `[dims]` | dtype | 单张量字节 | 出现层集合 / 说明 |
|---|---:|---|---|---:|---|
| `blk.<L>.attn_norm.weight` | 32 | `[2560]` | F32 (0) | 10240 | 全部 32 层；层输入 RMS |
| `blk.<L>.post_attention_norm.weight` | 32 | `[2560]` | F32 (0) | 10240 | 全部 32 层；FFN 前 RMS |
| `blk.<L>.ffn_gate.weight` | 32 | `[2560, 9216]` | PTQ1_0 (143) | 5160960 | 全部 32 层；折叠，sign 2560 |
| `blk.<L>.ffn_up.weight` | 32 | `[2560, 9216]` | PTQ1_0 (143) | 5160960 | 全部 32 层；折叠，sign 2560 |
| `blk.<L>.ffn_down.weight` | 32 | `[9216, 2560]` | PTQ1_0 (143) | 5160960 | 全部 32 层；折叠，sign 9216 |
| `blk.<L>.attn_qkv.weight` | 24 | `[2560, 8192]` | PTQ1_0 (143) | 4587520 | GDN 层；`[q 2048 \| k 2048 \| v 4096]`；折叠，sign 2560 |
| `blk.<L>.attn_gate.weight` | 24 | `[2560, 4096]` | PTQ1_0 (143) | 2293760 | GDN 层；`z` 门；折叠，sign 2560 |
| `blk.<L>.ssm_alpha.weight` | 24 | `[2560, 32]` | F32 (0) | 327680 | GDN 层；**未折叠**，用原始 `x` |
| `blk.<L>.ssm_beta.weight` | 24 | `[2560, 32]` | F32 (0) | 327680 | GDN 层；**未折叠**，用原始 `x` |
| `blk.<L>.ssm_a` | 24 | `[32]` | F32 (0) | 128 | GDN 层；全为负；**全 24 层实测** global min `−74.62682342529297`（blk.2、blk.12）/ max `−0.01471702940762043`，`blk.0` 仅 `−0.382534 / −0.014717`（低估近 200 倍）。`g = ssm_a*softplus(...)` 可达约 −3700，`exp(g)` 大量下溢为 0；必须保留 `softplus` 的 `x>20 ? x : log1p(exp(x))` 分支与标准 f32 `exp` 下溢语义，禁止按 `blk.0` 范围设计裁剪/低精度 exp 查表（`ggml/src/ggml-cpu/unary-ops.cpp:80-82`） |
| `blk.<L>.ssm_dt.bias` | 24 | `[32]` | F32 (0) | 128 | GDN 层 |
| `blk.<L>.ssm_conv1d.weight` | 24 | `[4, 8192]` | F32 (0) | 131072 | GDN 层；每通道 4 个 tap 连续，w[c][j] 在 `c*4+j` |
| `blk.<L>.ssm_norm.weight` | 24 | `[128]` | F32 (0) | 512 | GDN 层；逐头输出 RMS 权重 |
| `blk.<L>.ssm_out.weight` | 24 | `[4096, 2560]` | PTQ1_0 (143) | 2293760 | GDN 层；折叠，sign 4096，**输入先做头序重排** |
| `blk.<L>.attn_q.weight` | 8 | `[2560, 8192]` | PTQ1_0 (143) | 4587520 | 全注意力层；每头 `[q256\|gate256]`；折叠，sign 2560 |
| `blk.<L>.attn_k.weight` | 8 | `[2560, 1024]` | PTQ1_0 (143) | 573440 | 全注意力层；4 头 × 256；折叠，sign 2560 |
| `blk.<L>.attn_v.weight` | 8 | `[2560, 1024]` | PTQ1_0 (143) | 573440 | 全注意力层；4 头 × 256；折叠，sign 2560 |
| `blk.<L>.attn_q_norm.weight` | 8 | `[256]` | F32 (0) | 1024 | 全注意力层；逐 q 头 RMS |
| `blk.<L>.attn_k_norm.weight` | 8 | `[256]` | F32 (0) | 1024 | 全注意力层；逐 k 头 RMS |
| `blk.<L>.attn_output.weight` | 8 | `[4096, 2560]` | PTQ1_0 (143) | 2293760 | 全注意力层；`wo`；折叠，sign 4096 |
| `output_norm.weight` | 1 | `[2560]` | F32 (0) | 10240 | 最终 RMS |
| `token_embd.weight` | 1 | `[2560, 248320]` | PTQ1_0 (143) | 139059200 | **既作查表也作 tied 输出头**；560 B/行；逆向变换名单 |

- 合计：426 个张量 = 225 × F32（19,574,784 B ≈ 19.57 MB）+ 201 × PTQ1_0（918,937,600 B ≈ 918.94 MB）；payload 合计 `938,512,384 B ≈ 895.04 MiB`。
- 每层权重读取预算（按对齐后累加，逐张量复算）：GDN 层 `25,465,600 B`（PTQ1_0 `24,657,920` + F32 `807,680`）；全注意力层 `23,533,568 B`（PTQ1_0 `23,511,040` + F32 `22,528`）；输出头 `139,059,440 B`（含 `output_norm.weight`）。一个 token 的全部权重 = `24×25,465,600 + 8×23,533,568 + 139,059,440 = 938,502,144 B`；按 `47.4 t/s` 对应 `44.5 GB/s` 有效带宽（按 `938,512,384 B` 为 `44.49 GB/s`）。
- 张量名中 **不存在** `output.weight`，也 **不存在** `blk.32.*`、`nextn.*`、`eh_proj`、`enorm`、`hnorm`。`prism.hadamard.weight_names` 的 200 项 = 24 GDN 层 × 6（`attn_qkv/attn_gate/ssm_out/ffn_gate/ffn_up/ffn_down`）+ 8 全注意力层 × 7（`attn_q/attn_k/attn_v/attn_output/ffn_gate/ffn_up/ffn_down`）；`token_embd.weight` 不在其中，由 `tied_output=true` 在加载器补入 `weight_blocks`（`src/llama-model.cpp:2251-2259`）。

### 1.3 PTQ1_0 解码（可直接照抄，已与参考 C 位级对拍）

块定义 `ggml/src/ggml-common.h:234-245`：`QK=128`，`qs[24] + qh[2] + ggml_half d`，`sizeof=28 B`，`d` 在**块尾偏移 26**（与 PQ1_0/PQ2_0 的偏移 0 相反）。元素索引与 trit 提取来自 `ggml/src/ggml-quants.c:2324`（`ptq1_0_stages`）与 `:2376-2404`（`dequantize_row_ptq1_0`）（`stages={32,16,8}` 中 `c=32` 因 `j+32>24` 不执行，实际只有 16 与 8 两轮）；vec_dot 在 `ggml/src/ggml-cpu/quants.c:339-394`（该文件仅 1593 行；仓库内 `scripts/qwen4_quants.py:285-313` 已给出正确路径）：

```
qs[j]   (j=0..15) : 元素 16*n + j,     n=0..4     # 共 80
qs[16+m](m=0..7)  : 元素 80 + 8*n + m, n=0..4     # 共 40
qh[h]   (h=0..1)  : 元素 120 + 2*n + h, n=0..3    # 共 8，第 5 个 trit 为填充 0
pow3 = (1, 3, 9, 27, 81)
byte = qs[...] 或 qh[...]                          # uint8，必须保留 8 位回绕
q  = (uint16)byte * pow3[n]
q &= 0xFF                                          # 关键：不可省略
xi = (q * 3) >> 8                                  # xi ∈ {0,1,2}
x  = (float)(xi - 1) * d                           # d = fp16 @ offset 26
```

`q4_gemv` 的通用块步长 `bsz=256`（每块 56 B，内部 `for (sb=0; sb<2; ++sb)` 处理两个 128 子块），`nb=K/bsz`，要求 `K%256==0`；本模型 `K ∈ {2560, 4096, 9216}` 全部满足（`kernels_qwen4.msl:167-186,510-543,585-588`）。注意 `q4_dot_block_sg / q4_dot_block_sg2`（warp-per-row）**没有** dtype 142/143/144 分支，会静默返回 0，不得把 PTQ1_0 路由到 `q4_gemv_sg`（`kernels_qwen4.msl:2956-3046`）。

本仓库已有四份位级一致实现：`tools/bonsai-proto/dequant.py`、`scripts/qwen4_quants.py:285-313`、`01-qwen3-inference/arm64/q4exp.S:210-278`（`dequant_row_ptq1_0`）、`kernels_qwen4.msl:510-543`（Metal `q4_dot_block` case 143）。实测三值零占比 32.7%，块 scale `0.01019 ~ 0.01891`（fp16），按块 `d` 归一后 12800 个抽样值全部落在 `{-d_b, 0, +d_b}`。

### 1.4 分词器

- `tokenizer.ggml.model='gpt2'`、`pre='qwen35'`、`tokens=248320`、`merges=247587`、`add_bos_token=false`、`eos=248046`。`qwen4_text.Tokenizer` 只需 tokens+merges 即可读取，BPE 与 byte→unicode 已实现。
- **必须替换 pre 正则**为 qwen35 版（`src/llama-vocab.cpp:400-405`）：

```
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
| [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
| \s*[\r\n]+ | \s+(?!\S) | \s+
```

  本仓库 `qwen4_text.py:21-23` 用的是 qwen2 的 `\p{L}+`（缺 `\p{M}`）；11 条测试串中唯一差异 `'नमस्ते दुनिया'`（仓库 10 id vs 参考 6 id `[58069, 84237, 150104, 153348, 184642, 235886]`），仅替换正则后 11/11 一致。`clean_spaces = false`（`src/llama-vocab.cpp:2545-2546`）。
- `token_type` 非全 normal：`248044 normal(1) / 243 unused(5) / 27 control(3) / 6 user_defined(4)`，后 276 个 id 为特殊/占位 token；`qwen4_text.Tokenizer` 不做特殊 token 切分（chat 模板需自行处理 `<|im_start|>` / `<|im_end|>`）。

---

## 2. 两类层的精确算子序列

记号：`x` 为 2560 维残差流（primal 基），`rms(v,w) = v / sqrt(mean(v²)+1e-6) * w`，`silu(v) = v/(1+exp(-v))`，`FWD_K(v)` 为 §3 定义的前向 Hadamard 变换（含按宽度选 sign），`PERM_GDN(v)` 为 §3.4 的头序重排。所有 F32 中间量。

**`FWD_K` 缓存键（必须按张量身份，不可按宽度）**：参考缓存键是 `{cur, rot}`（`src/llama-graph.cpp:1600-1607,1695,1711`），即「本次待变换激活张量的身份 + 旋转矩阵」。本模型同层内 `hn`、`hn2`、`hn_final` 宽度都是 2560 但内容不同（`src/models/qwen35.cpp:206,214,233,287,310`），因此 `FWD_2560(hn)`、`FWD_2560(hn2)`、`FWD_2560(hn_final)` 必须各自独立计算并缓存；只可在**同一个激活张量**被多个折叠权重复用时复用（如 `hx` 供 `attn_qkv`/`attn_gate`，`hx2` 供 `ffn_gate`/`ffn_up`，`ho` 供单个 `ssm_out` 或 `attn_output`）。详见 §3.2。

### 2.0 全层公共前导与 FFN（`src/models/qwen35.cpp:202-248`、`src/models/qwen35.cpp:619-632`）

> 引用更正：旧稿此处引的 `src/models/qwen35.cpp:1177` 属于 MTP 图的 `mtp_attn_norm`，trunk FFN 在 `:619-632` 的 `build_layer_ffn`。

```
# 进入每层：
hn = rms(x, blk.<L>.attn_norm.weight, 2560)          # [2560] f32
# 根据层类型分派到 §2.1 (GDN) 或 §2.2 (全注意力)，得到 delta_attn [2560]
x  = x + delta_attn                                   # 残差 1
x_ffn_res = x                                         # 保存 norm 之前的残差
hn2 = rms(x, blk.<L>.post_attention_norm.weight, 2560)# [2560] f32，作用于残差流
hx2 = FWD_2560(hn2)                                   # [2560]，ffn_gate/ffn_up 共享
g9  = W_ffn_gate @ hx2                                # [9216]（权重 [2560,9216]）
u9  = W_ffn_up   @ hx2                                # [9216]
gu  = silu(g9) * u9                                   # [9216]
hgu = FWD_9216(gu)                                    # [9216]
x   = x_ffn_res + W_ffn_down @ hgu                    # [2560]（权重 [9216,2560]）
```

### 2.1 GDN 线性注意力层（24 层，`src/models/qwen35.cpp:424-615`）

```
# 输入 hn [2560]（已 attn_norm）
hx  = FWD_2560(hn)                                     # [2560]，供 qkv/gate 用（缓存一次）
qkv = W_attn_qkv @ hx                                  # [8192] = q[0:2048] | k[2048:4096] | v[4096:8192]
z   = W_attn_gate @ hx                                 # [4096] = 32 头 × 128
b   = W_ssm_beta  @ hn                                 # [32] F32；用未旋转的 hn
a   = W_ssm_alpha @ hn                                 # [32] F32；用未旋转的 hn
# 注：参考图里 alpha/beta 与 qkv 拿同一个 cur 张量，旋转由 build_lora_mm 按权重分别施加
#     （llama-graph.cpp:1715-1721）；未折叠权重自然不触发变换。

# 门控（每 v 头 h=0..31）
beta[h] = sigmoid(b[h])
g[h]    = ssm_a[h] * softplus(a[h] + ssm_dt.bias[h])   # softplus(t) = t>20 ? t : log1p(exp(t))
                                                       # ssm_a 已是 -exp(A_log) < 0，故 g[h] < 0；勿再取负
                                                       # 全 24 层 ssm_a∈[-74.6268,-0.01472] => g 可达 ~-3700，exp(g) 下溢为 0 属正常

# 4-tap 因果深度卷积（C=8192，逐通道 c）
win = (conv_state[0][c], conv_state[1][c], conv_state[2][c], qkv[c])  # 最老→最新
y[c] = silu( Σ_{j=0..3} W_ssm_conv1d[c*4+j] * win[j] )                # w[3] 乘当前帧
conv_state ← (conv_state[1], conv_state[2], qkv)                       # 存 qkv 原始值，非 silu 后

# 拆头 + l2 归一化（每头 128 维；不乘额外缩放）
q[hk][i] = y[   0 + 128*hk + i], hk=0..15, i=0..127
k[hk][i] = y[2048 + 128*hk + i], hk=0..15
v[hv][j] = y[4096 + 128*hv + j], hv=0..31, j=0..127
l2(u) = u / max(sqrt(Σ u²), 1e-6)                      # eps 在 max 外，不是 sqrt(Σ+eps)
q = l2(q); k = l2(k);                                  # v 不归一化

# GDN 单步递推（每个 v 头 hv，k 头 hk = hv % 16 —— 分块重复，不是 hv//2）
# 复用 q4_gdn_rec 时：eg 参数直接传原始 g（log-decay），内核内部算 decay=exp(eg[h])
#（kernels_qwen4.msl:874）；切勿把 e=exp(g) 再传进去，否则变成 exp(exp(g))。
# 本引擎状态按 j 连续存放：S_h[i][j] -> hv*16384 + i*128 + j（见 §4.2，与参考转置）
S_h[i][j] *= exp(g[hv])                                # 逻辑 S[i][j]：i=key/q 维，j=v 维
sk[j] = Σ_i S_h[i][j] * k[hk][i]                       # 用衰减后的 S
d[j]  = (v[hv][j] - sk[j]) * beta[hv]
S_h[i][j] += k[hk][i] * d[j]                           # 外积 k⊗d
o[hv][j] = (Σ_i S_h[i][j] * q[hk][i]) * (1/sqrt(128))  # 1/sqrt(128)=0.08838834764831845

# 输出逐头门控归一化（顺序固定：先 RMS*w，再乘 silu(z)）
r[hv] = 1 / sqrt(mean_j(o[hv][j]²) + 1e-6)
u[128*hv + j] = silu(z[128*hv + j]) * (o[hv][j] * r[hv] * ssm_norm[j])   # [4096]，头优先

# ssm_out 输入变换：先头序重排，再 sign，再 FWHT
u_perm = PERM_GDN(u)                                   # [4096]，[hd=128,nk=16,rep=2]→[128,2,16]
ho = FWD_4096(u_perm)                                  # [4096]
delta_attn = W_ssm_out @ ho                            # [2560]（权重 [4096,2560]）
```

**形状要点**：`qkv` 8192 = `q(16×128=2048) + k(16×128=2048) + v(32×128=4096)`；`conv_channels = 4096 + 2×16×128 = 8192`；`z` 4096 = `32×128`；`ssm_out` 输入 4096、输出 2560。

### 2.2 全注意力层（8 层，`src/models/qwen35.cpp:345-418`）

```
# 输入 hn [2560]（已 attn_norm）
hx = FWD_2560(hn)                                      # [2560]，q/k/v 三个投影共享
qg = W_attn_q @ hx                                     # [8192]，按头为每头 [q256 | gate256] 交错
kk = W_attn_k @ hx                                     # [1024] = 4 头 × 256
vv = W_attn_v @ hx                                     # [1024] = 4 头 × 256
# 注：三份独立权重，各自一次 matmul（llama-graph.cpp:1949-1998），
#     不是从 10240 宽融合输出中切 8192/1024/1024。

for h in 0..15:                                        # 按头交错拆分 qg
    q[h][d]    = qg[512*h + d]       d=0..255
    gate[h][d] = qg[512*h + 256 + d] d=0..255
for kvh in 0..3: k[kvh][d] = kk[256*kvh + d]; v[kvh][d] = vv[256*kvh + d]

# 逐头 RMSNorm（256 维，作用于 RoPE 之前；gate 不做 norm）
for h in 0..15:  q[h][:] = rms_256(q[h][:], attn_q_norm.weight)   # 权重已含 +1，勿再加 1
for kvh in 0..3: k[kvh][:] = rms_256(k[kvh][:], attn_k_norm.weight)

# RoPE：text-only 单序列下 mrope 退化为 64 维 NEOX 半旋转（配对 (i, i+32)）
a_i = p * 1e7^(-i/32.0),  i=0..31                      # theta_scale = 1e7^(-2/64)，无 YaRN/mscale
for h in 0..15: rotate_half64(q[h][:64], cos, sin)     # (i,i+32)，通道 64..255 原样
for kvh in 0..3: rotate_half64(k[kvh][:64], cos, sin)  # K 存 rope 后的值；V 不做 rope

# KV cache 写入（当前位置 p）与因果 GQA 注意力
K_cache[L][p, 0..3, :] = k;  V_cache[L][p, 0..3, :] = v
kq_scale = 1/sqrt(256) = 0.0625                        # 无 softcap / alibi / sliding window
for h in 0..15:
    kvh = h / 4                                        # 0-3→kv0, 4-7→kv1, 8-11→kv2, 12-15→kv3
    s_j = 0.0625 * dot(q[h][:], K_cache[L][j, kvh, :]) for j=0..p
    o[h][:] = Σ_j softmax_j(s) * V_cache[L][j, kvh, :]
o_flat[256*h + d] = o[h][d] * sigmoid(gate[h][d])      # [4096]，sigmoid 在 wo 之前
ho = FWD_4096(o_flat)                                  # [4096]
delta_attn = W_attn_output @ ho                        # [2560]（权重 [4096,2560]）
```

### 2.3 输出头（tied）

```
hn_final = rms(x, output_norm.weight, 2560)            # [2560]
y = FWD_2560(hn_final)                                 # [2560]，先 sign 再 H
logits[v] = Σ_{k=0..2559} token_embd_f[v][k] * y[k]    # v ∈ [0,248320)，与查表共用同一存储行
```

### 2.4 查表 / embedding（逆向变换，顺序相反）

```
z = dequant_row_ptq1_0(token_embd.weight + tok*560, K=2560)   # [2560] f32， latent 行
for b in 0..4: z[b*512:(b+1)*512] = H_512 @ z[b*512:(b+1)*512] # 先 H（无 sign）
h = z * s_2560                                                 # 后乘 sign → primal 基
```

---

## 3. Hadamard 可照抄公式与符号表查表规则

全部事实来自 `src/llama-model.cpp:2133-2161,2184-2185,2251-2259,2352-2368,2379-2384,2423-2428`、`src/llama-impl.h:57-76`、`src/llama-graph.cpp:1694-1721,2676-2692`、`src/models/qwen35.cpp:51-56,310`、`ggml/src/ggml-cpu/ops.cpp:12803-12862`。

### 3.1 契约与公式

折进权重 `W_f = W·D·H`（`D` 为 ±1 对角符号，`H` 为归一化块 Hadamard，`H*H = I`、`D*D = I`），因此 `W·x = W_f·(H·(D·x))`。

```
B = 512                                     # prism.hadamard.block_size
H[r][c] = (popcount(r & c) & 1 ? -1 : +1) / sqrt(512.0)    # r,c ∈ [0,512)
# H = H^T，H·H = I（已归一化，不再有 1/B 因子），自然序 Sylvester（非 sequency 序）

# 全部块共用同一个 H；块号只用来选 sign 窗口
# 前向（激活喂给折叠权重）：先乘 s，再逐块做 FWHT_512
FWD(x, K, s):                               # K ∈ {2560,4096,9216}，s 长度 K
    y = x * s                               # D·x，s 与特征同序
    for j in 0 .. K/512 - 1:                # 2560→5 块, 4096→8 块, 9216→18 块
        a[c] = y[512*j + c] * (1/sqrt(512)), c=0..511
        for len in (1,2,4,...,256):         # 标准蝶形：自然序 FWHT
            for i in range(0, 512, 2*len):
                for k in range(len):
                    u,v = a[i+k], a[i+k+len]
                    a[i+k] = u+v; a[i+k+len] = u-v
        y[512*j : 512*(j+1)] = a
    return y                                # y = H·(D·x)，再与 W_f 做 matmul

# 逆向（embedding 查表后）：先逐块 FWHT_512，再乘 s；同一 s、同一 H，顺序相反
INV(e, K=2560, s=s_2560):
    y = e
    for j in 0..4: y[512*j:512*(j+1)] = FWHT_512(e[512*j:512*(j+1)])   # 含 1/sqrt(512)，不乘 s
    return y * s_2560                       # h = D·(H·e)
```

**校验恒等式**（numpy 实测误差 ≤ 1.3e-15）：`FWD(INV(e)) == e`；`INV(FWD(x)) == x`；`W_f·FWD(h) == W·h`（其中 `W_f = W·D·H`）。错误顺序 `W_f·(D·H·h)` 误差达 132.7——前向/逆向不可互换，因为 H 与对角 D 不交换。

### 3.2 符号表查表规则（按权重输入宽度 `ne0`，不按权重名/层号）

```
off = 0
SIGN = {}
for w in sign_widths:            # 按数组顺序 [2560, 4096, 9216]
    SIGN[w] = sign_values[off : off+w]
    off += w
assert off == 15872 == len(sign_values)
# 每个权重 w 用 SIGN[w.ne0]；同宽权重共用同一向量；块 j 用 SIGN[w.ne0][512*j : 512*(j+1)]
```

| 宽度 | sign 区间 | 块数 | 使用的权重 |
|---|---|---|---|
| 2560 | `sign_values[0:2560]` | 5 | `attn_qkv`, `attn_gate`, `attn_q`, `attn_k`, `attn_v`, `ffn_gate`, `ffn_up`, `token_embd`（`FWD` 输出头 + `INV` 查表） |
| 4096 | `sign_values[2560:6656]` | 8 | `ssm_out`（先 `PERM_GDN`）, `attn_output` |
| 9216 | `sign_values[6656:15872]` | 18 | `ffn_down` |

加载校验：`width % 512 == 0`、所有 sign 为 ±1、`off == len(sign_values)`（`src/llama-model.cpp:2141-2161`）。

**缓存键结论（F2 修正）**：参考实现的缓存键是 `(cur, rot)`，即**本次归一化输出张量的身份 + 旋转矩阵**（`src/llama-graph.cpp:1600-1607,1695,1711`），**不是** `(width, buffer)`，也**不是** `(宽度, 权重所在的 nocopy 权重缓冲)`。具体到本模型：`hn`、`hn2`、`hn_final` 都是 2560 宽且来自同一个 mmap 权重缓冲，但内容不同，必须分别算 `FWD_2560(hn)` / `FWD_2560(hn2)` / `FWD_2560(hn_final)`，不得互相复用；只有在同一个激活张量被多个折叠权重读取时才复用（`hn→qkv/gate`、`hn2→ffn_gate/up`、`u_perm→ssm_out`、`o_flat→attn_output`）。实现上以「激活缓冲对象（含其内容版本号）+ 旋转矩阵/宽度」为键，或直接为各激活分配独立 scratch 缓冲（§4.4），不使用权重缓冲作键。

### 3.3 tied output

`output.weight` 不存在时 `model.output` 以 `TENSOR_DUPLICATED` 指向 `token_embd.weight`（`src/models/qwen35.cpp:51-56`）；加载器因 `version=2 + tied_output=true + token_embd 在 inverse_weight_names` 把 `token_embd.weight` 加入 `weight_blocks`（`src/llama-model.cpp:2251-2259,2293-2298`）。故输出头 = 一次 `FWD_2560(rmsnorm(x_final))` + 一次 `248320×2560` matmul；查表 = `INV(dequant_row(tok))`。

### 3.4 `ssm_out` 头序重排（仅 24 个 GDN 层，必须在 sign/H 之前）

`gdn_v_grouped=true` 时对名字含 `.ssm_out.` 的权重设 `perm_hd = ne0/n_v = 4096/32 = 128`、`perm_nk = n_k = 16`、`perm_rep = n_v/n_k = 2`（`src/llama-model.cpp:2423-2428`、`src/llama-model.h:685-700`）。图上 `reshape_4d(x, 128,16,2,rest) → permute(0,2,1,3) → reshape` 等价于：

```
for hd in 0..127, grp in 0..15, rep in 0..1:
    g[hd + 128*(rep + 2*grp)] = u[hd + 128*(grp + 16*rep)]
```

即 `v_head_tiled = grp + 16*rep` → `v_head_grouped = rep + 2*grp`。**不可**用「在加载时按 128 元素为粒度置换 `ssm_out` 的 K 维并同步置换 sign」替代：数值反例显示 `P·H·P^T` 在 512 分块下不是块对角，误差 126.8（正确运行时置换误差 1.1e-13）。

### 3.5 不可混淆项

- KV cache 的 `self_k_rot/self_v_rot`（`src/llama-kv-cache.cpp:415-421`）是独立机制，不属于 `prism.hadamard`，本模型不需要。
- 参考实现的 decode 融合（ADD+RMS_NORM+MUL+sign+FWHT）有两个独立条件：`ggml/src/ggml-metal/ggml-metal-ops.cpp:5152-5153` 要求激活宽度 `n = add->ne[0]` 满足 `n % 1024 == 0 && n/1024 ∈ {4,5,6,8}`（即 `n ∈ {4096,5120,6144,8192}`）；`:5187` 要求 `mm->src[0]->ne[0] == 1024`（**旋转/Hadamard 块宽**，不是激活宽度）且 `signs->ne[0] == n`。本模型激活宽度 2560 不满足第一式，旋转块宽 512 ≠ 1024，故确实不触发；照抄时不可写成「`ne0 == 1024`」或「4096 宽即可触发」，两者必须同时满足。
- Metal 融合模式 `MUL(signs) + RESHAPE + MUL_MAT(hint)` 与 `GLU+signs+FWHT` 可照抄（`ggml/src/ggml-metal/ggml-metal-fusion.cpp:721-771,786-815`）。
- 后端在 hinted `MUL_MAT` 中读 `src0->ne[0]` 取块宽与 `signs->ne[0]/N` 取 `n_blk`，忽略的是 `src0` 的**数值**而非形状（`ggml/src/ggml-metal/ggml-metal-ops.cpp:2797-2803`、`ggml/src/ggml-cuda/fwht.cu:273-295`）。

---

## 4. 状态与缓存布局

全部状态在新建序列时清零（`src/llama-memory-recurrent.cpp:171` 调 `ggml_backend_buffer_clear(buf, 0)`）。仅 24 个 GDN 层有 conv/SSM 状态；8 个全注意力层有 KV cache。

### 4.1 conv 状态

- 逻辑形状 `[3, 8192]` f32 / 层 / seq，即 `24,576 float = 96 KiB`（`src/llama-hparams.cpp:229`：`n_conv = (d_conv-1)*(d_inner + 2*n_group*d_state) = 3*8192`）。
- 索引 `0` 最老、`2` 上一帧；窗口 `(st[0], st[1], st[2], qkv_current)`，与 `W_ssm_conv1d[c*4+j]` 点积（`j=3` 乘当前帧），silu 后写回 `st ← (st[1], st[2], qkv_current)`（`src/models/delta-net-base.cpp:468-505`、`ggml/src/ggml-metal/kernels/ssm.metal:522-535`）。存 **qkv 原始投影**，不是 silu 后值。
- 24 层合计 `24 × 96 KiB = 2.25 MiB`（本引擎若采用 `q4_gdn_conv_step` 的 4 行历史实现，每层 4×8192 f32 = 128 KiB，合计 3 MiB，语义等价）。

### 4.2 SSM 状态 `S`（F1 矛盾裁决：以本引擎 `j` 连续为准，复用 `q4_gdn_rec`，不转置、不另写新内核）

- **可执行结论**：逻辑 `S[hv][i][j]`（`hv=0..31` v 头，`i=0..127` key/q 维，`j=0..127` v 维）在本引擎中一律按 **`j` 连续**存放：
  ```
  引擎布局（q4_gdn_rec / q4_gdn_rec_io）：
    offset_bytes(gdn, hv, i, j) = gdn * 2097152 + hv * 65536 + i * 512 + j * 4
                                = (gdn * 32 + hv) * 16384 * 4 + (i * 128 + j) * 4
    # 即 S[hv][i][j] 落在 hv*16384 + i*128 + j（float 下标）
  ```
  依据是 `kernels_qwen4.msl:868-891`：`j = gid.x`、`h = gid.y`、`Sh = S + h*128*128`、两遍循环均读 `Sh[i*128u + j]`（`:877,885,889`），`out[h*128u + j]`（`:891`）；`q4_gdn_rec_io`（`:897-920`）同布局。调用方 `qwen4_host.py:714-715` 直接把 `[30*32*128*128]` 的 `ssm` 以 `sbase = idx*32*128*128*4` 字节偏移传入，**不做转置**。
- **与参考实现的差异（必须知晓）**：参考实现是 `i` 连续，`s_out[j*S_v + i] = S[i][j]`（`ggml/src/ggml-cpu/ops.cpp:11532-11533`；`ggml/src/ggml-metal/kernels/gated_delta_net.metal:55-59`），字节公式为 `gdn*2097152 + hv*65536 + j*512 + i*4`。两者互为转置且**不能混用**：按参考布局分配/清零/回填后调用 `q4_gdn_rec` 会使 `sk`、`d`、`S` 更新与 `o` 全错并污染后续 token。因此：
  - 本引擎内分配、清零、状态快照/回滚、与 `q4_gdn_rec` 交互**全部**用上面的引擎布局，不做运行时转置；
  - 只有当需要把本引擎 `S` 与参考导出的中间张量逐元素对拍时，才在**比较器里**转置：`S_ref[hv][j][i] = S_engine[hv][i][j]`（每头 64 KiB）；
  - 若未来要求严格复刻参考布局，则必须**另写新内核**（每线程负责固定 `i`、遍历 `j`，并把 `q4_gdn_rec` 的两遍代数重排全部重做），或在每次 `q4_gdn_rec` 前后各转置每头 64 KiB（不推荐）。
- 每头每 seq `128×128 f32 = 64 KiB`；每层 `32×64 KiB = 2 MiB`（`524288 float`）；24 层合计 `48 MiB`。参考日志 `R (f32): 2.25 MiB, S (f32): 48.00 MiB, size = 50.25 MiB` 与此一致。
- GDN 输出 `o` 为头优先 `[32,128]`：`channel = hv*128 + j`（`q4_gdn_rec` 的 `out[h*128u + j]`），参考 `[S_v=128, H_v=32, T, seq]` 中 token 步长 `32×128 = 4096`。`q4_gdn_rec` 已内置 `kh = hv % 16`、`1/sqrt(128) = 0.08838834764831845`，以及 `decay = exp(eg[h])`（`kernels_qwen4.msl:870,874,891`）。
- **F6 参数约定**：`eg` 传 §2.1 的**原始 `g`（log-decay，负值）**，不是 `e = exp(g)`；内核内部才会算 `exp(eg[h])`（`:874,909`），传 `e` 会得到 `exp(exp(g))`。第二遍用 `acc + delta*qk` 的代数重排（`:879-891`）等价于参考的「先 `S←S·e`、再 `S+=k⊗d`、最后 `o=(S·q)/√128`」（`ggml/src/ggml-cpu/ops.cpp:11544-11565`）。

### 4.3 KV cache、执行方式与有效上下文（F4 补齐）

- 每层 `[CTX][n_head_kv=4][head_dim=256]` 的 K 和 V 各一份。参考实现默认 K/V 均为 F16（`src/llama-context.cpp:4593-4594`），K 存 **RoPE 之后**的值，V 不旋转。
- 本引擎 `q4_cache_kv` 可用 f32 布局 `[CTX][4][256]`；`CTX=4096` 时每层每块 `4096×1024×4 B = 16 MiB`，8 层 K+V 合计 `256 MiB`。`q4_cache_kv` 的 `o0 = pos * nkv * hd` 是**浮点下标**，而 dispatch 的 `offsets` 是**字节偏移**（层基址 `ql*CTX*nkv*hd*4`），单位不同不可混用。
- `q4_qsa_attn` 的 `nkv` 为运行时参数，传 `nh=16, nkv=4, hd=256, scale=0.0625`，`cells = arange(0..pos)` 即 dense 因果。
- **prefill 执行方式（不必实现 batched prefill）**：§2 的单 token 递推逐位执行即可满足 §6.1——19 个 prompt id 按 `pos = 0..18` 连续跑 19 次单 token 步，再追加 greedy `top1` 跑第 20 步。审读材料实测逐 token 与一次 `llama_batch_get_one(ids, 19)` 的末位 logits 差为 `maxabs 0.0036330223 / mean 0.0004108845 / p99 0.0013599396`、argmax 同为 9419；step1 `maxabs 0.0020656586 / mean 0.00022485189`、argmax 同为 1017（均在 §6.1 容差 `0.10 / 0.02` 内）。因此不要求实现 batched prefill；若日后实现 batch，须另写内核并重新标定。
- **有效上下文上限（消除 §1.1 `262144` 与 `CTX=4096` 的矛盾）**：`qwen35.context_length = 262144` 是 GGUF 声明的模型容量，不是本引擎可用长度。本引擎按 `CTX=4096` 分配 KV，但 `qwen4_host.py:556-567` 的 `cells` 缓冲只有 2051 项（`np.full(2051, 0x7FFFFFFF, np.uint32)`），且 `q4_cache_kv`（`kernels_qwen4.msl:1145-1152`）**没有边界检查**。故当前实现的安全上限是 `pos ≤ 2050`（约 2050 token）；超过 2050 必须同时把 `cells` 扩到 `CTX`（4096）并在 `q4_cache_kv` 加 `o0 + i < CTX*n` 越界保护，否则会越界写设备内存。§6.1 的 19-id 门只需 `pos ≤ 19`，不受此限制。

### 4.4 层号→紧凑槽位映射、分配总表与 mmap 对齐（F3/F4/F7 补齐）

**层号→紧凑槽位映射（必须按此索引，不可直接拿 `il` 当槽位）**：由 `src/models/qwen35.cpp:19-24` 的 `is_recr_impl[i] = (i < n_layer) && ((i+1) % 4 != 0)` 推出（`il = 0..31`）：

```
全注意力：((il+1) % 4 == 0)  <=>  il ∈ {3,7,11,15,19,23,27,31}
    ql  = il // 4                      # 0..7
    KV 字节基址 = ql * CTX * 4 * 256 * 4 = ql * 16777216
GDN 线性：((il+1) % 4 != 0)  <=>  其余 24 层
    gdn = il - (il+1) // 4             # 0..23
    ssm 字节基址 = gdn * 32 * 128 * 128 * 4 = gdn * 2097152
    conv 字节基址 = gdn * 3 * 8192 * 4 = gdn * 98304   # 4 行实现则 gdn * 131072
```
例：`il=0,1,2 → gdn=0,1,2`；`il=3 → ql=0`；`il=4,5,6 → gdn=3,4,5`；`il=7 → ql=1`；…；`il=30 → gdn=23`；`il=31 → ql=7`。

**分配总表（f32，本引擎，`CTX=4096`）**：

| 缓冲 | 形状 / 元素数 | 字节数 |
|---|---|---:|
| `kcache`, `vcache` | 各 `8 × CTX × 4 × 256` f32 | 各 134,217,728 B（128 MiB） |
| `ssm`（§4.2 引擎 `j` 连续布局） | `24 × 32 × 128 × 128` f32 | 50,331,648 B（48 MiB） |
| `conv_state` | `24 × 3 × 8192` f32（或 4 行） | 2,359,296 B（2.25 MiB；4 行 3 MiB） |
| 公共激活 scratch | `x/hn/hx/hn2/hx2/hn_final/y_head/delta_attn` 各 `[2560]` | 8 × 10,240 = 81,920 B |
| GDN scratch | `qkv[8192], z[4096], conv[8192], q[2048], k[2048], o[4096], u[4096], u_perm[4096], ho[4096], ba[64], beta[32], g[32]` | 164,352 B |
| 全注意力 scratch | `qg[8192], kk[1024], vv[1024], q_norm[4096], k_norm[1024], o_attn[4096], o_flat[4096]`（`ho` 与上表共用） | 94,208 B |
| FFN scratch | `g9/u9/gu/hgu` 各 `[9216]`（`hgu` 即 `FWD_9216` 输出） | 4 × 36,864 = 147,456 B |
| RoPE scratch | `cos[64], sin[64]` | 512 B |
| `cells` | `[CTX=4096]` u32 | 16,384 B |
| **scratch 小计（不含 logits）** | 上述全部激活 + `cells` | **504,832 B ≈ 0.481 MiB** |
| `logits` | `[248320]` f32 | 993,280 B ≈ 0.947 MiB |

说明：旧表「约 1.1 MiB + logits 0.95 MiB」与列项不符，且漏掉 `FWD_2560`/`FWD_4096`/`FWD_9216` 输出、`PERM_GDN` 输出 `u_perm`、GDN core 输出 `o` 与门控输出 `u`，含义不明的 `ao/ho` 已拆成上表具名缓冲。上表按**不别名**保守分配，覆盖了 §3.2 缓存键所需的全部独立激活张量（`hx`、`hx2`、`ho`、`hgu`、`y_head` 等）；总 scratch（含 `cells` 与 `logits`）= `1,498,112 B ≈ 1.429 MiB`。

**权重 mmap / `buffer_nocopy` 页对齐（F3 结论）**：`data_section_start = 11037536` 只满足 32 B 对齐（`%4096 = 2912`、`%16384 = 11104`、`%32 = 0`），**不是页对齐**，不可直接把 `base_ptr + 11037536` 传给 `newBufferWithBytesNoCopy:length:options:deallocator:`（`qwen4_host.py:231-236`）。正确做法与 `ggml/src/ggml-metal/ggml-metal-device.m:2234-2256` 一致：

```
page         = sysconf(_SC_PAGESIZE)                 # Apple Silicon = 16384
base         = data_section_start & ~(page - 1)      # = 11026432（向低页对齐）
delta        = data_section_start - base             # = 11104
size         = file_size - base                      # = 949549920 - 11026432 = 938523488
size_aligned = align_up(size, page)                  # = 938524672（末页多 1184 B < 1 页，由 mmap 零填充）
buf = gpu.buffer_nocopy(mmap_base + base, size_aligned)
# 每个张量在 buf 内的字节偏移 = delta + tensor.offset = 11104 + tensor.offset
# 断言：delta + tensor.offset + tensor.bytes <= size（最后一个张量
# blk.31.post_attention_norm.weight 到 938502144+10240=938512384 恰好等于 file_size-data_section_start）
```
若驱动拒绝 `size_aligned` 超出文件尾的 1184 B，先把文件按 `align_up(file_size, page) = 949551104` 零填充到整页再 mmap。**不可**像 qwen4 的 `qwen4_host.py:382-388` 那样对长度做 `len &= ~0x3FFF` 向下对齐：那会截断尾部 15200 B，破坏 `blk.31.post_attention_norm.weight` 与 `blk.31.ffn_up.weight`。另外 PTQ1_0 行字节 `(K/128)*28`（K=2560 → **560 B，仅 16 B 对齐**），不得假定逐行 32 B 对齐，也不得跨行做 32/64 位向量读取；张量整体 payload 仍按 32 B 对齐补齐，末尾最多 31 B 填充不可当作有效权重。

本 GGUF 无 nextn/MTP 块，故 qwen4 的 `ssm_swap` / `snap_conv` 投机回滚 ping-pong 不需要；`~895 MiB` 权重须用 `buffer_nocopy` mmap，不能 `M4Metal.buffer()` 拷贝。

---

## 5. 数值约定

1. **eps = 1e-6**（`qwen35.attention.layer_norm_rms_epsilon = 9.999999974752427e-07`），用于：
   - 所有 RMSNorm：`1/sqrt(mean(v²) + 1e-6)`；
   - GDN 的 q/k l2 归一化：`u / max(sqrt(Σu²), 1e-6)`（**eps 在 max 外，不是`sqrt(Σ+eps)`**，`ggml/src/ggml-cpu/ops.cpp:4615`）；
   - HF 侧 q/k norm 写的是 `output*(1+w)`，但 `conversion/qwen.py:411-412` 已 `data_torch + 1` 折进 GGUF；实测 `blk.3.attn_q_norm.weight` mean 1.36460、`attn_k_norm` mean 1.35078、`attn_norm` mean 1.25948、`post_attention_norm` mean 0.94266。**内核必须标准 RMS×w，绝不可再 `(1+w)`**。
2. **RoPE**：`n_rot=64`、`freq_base=1e7`、`freq_scale=1.0`、`ext_factor=0`、`attn_factor=1.0`、no YaRN/mscale；`LLAMA_ROPE_TYPE_IMROPE`（ggml mode 40，`src/llama-model.cpp:3713-3720`）。text-only 单序列下位置展开为 `[p,p,p,0]`，`sections=[11,11,10,0]` 使 32 个 sector 全落 t/h/w，第 4 个位置恒为 0 且不使用 ⇒ 完全退化为 64 维 NEOX 半旋转：
   ```
   a_i = p * 1e7^(-i/32.0), i=0..31
   (x_i, x_{i+32}) → (x_i cos a_i - x_{i+32} sin a_i, x_i sin a_i + x_{i+32} cos a_i)
   ```
   配对是 **(i, i+32)** 而非 (2i,2i+1)；通道 64..255 原样保留；`gate` 不做 norm/RoPE；`q_norm/k_norm` 在 RoPE 之前。
3. **accumulation 顺序**（逐式固定，勿重排）：
   - GDN：`S ← S·exp(g)` → `sk = S·k`（用衰减后的 S）→ `d = (v-sk)*beta` → `S ← S + k⊗d` → `o = (S·q)/sqrt(128)`（`ggml/src/ggml-cpu/ops.cpp:11544-11565`、`gated_delta_net.metal:104-152`）；`g` 是 log-decay（负值，`exp(g)` 在参考中作为 `delta` 预计算，`:11535-11540`），`softplus` 必须保留 `x>20 ? x : log1p(exp(x))` 分支（`ggml/src/ggml-cpu/unary-ops.cpp:80-82`）。复用 `q4_gdn_rec` 时 `eg` 传**原始 `g`**而非 `exp(g)`，内核内部做 `exp(eg[h])` 并以 `(acc + delta*qk)*0.08838834764831845f` 代数重排实现同一递推（`kernels_qwen4.msl:874,879-891`）；状态按 §4.2 的 `j` 连续布局，与参考 `i` 连续互为转置。
   - 输出门控：`out = silu(z) * (rmsnorm_per_head(o) * ssm_norm)`，先归一化再乘门（`src/models/qwen35.cpp:332-341,603-606`、`ggml/src/ggml-cpu/vec.cpp:418-425`）。**qwen35 的 z 门是 silu(z)**，不是 qwen4 的 `sigmoid(z)`；复用 `q4_gdn_norm_gate` 必须新写。
   - conv 状态写回用卷积前的 `qkv` 原始帧。
4. **精度**：Hadamard 蝶形全程 F32：先乘 `1/sqrt(512)` 再做蝶形（`ggml/src/ggml-metal/kernels/misc.metal:559,578-606`、`ggml/src/ggml-cpu/ops.cpp:12811,12825-12862`）；H 已归一化，`H·H=I`。激活变换在归一化之后；`ffn_gate/ffn_up`、`q/k/v` 共享同一次变换结果。
5. **kq_scale** = `1/sqrt(256) = 0.0625`（`src/models/qwen35.cpp:405`），无 softcap/alibi/SWA。
6. **GQA**：`kv_head = q_head / 4`（连续分组）；GDN 的 k→v 头是 `hk = hv % 16`（分块重复）。
7. **PTQ1_0**：uint8 回绕 `(byte*3^n)&0xFF` 不可省；`qh` 只取 `n=0..3`；`d` 在偏移 26；`K%256==0`。

---

## 6. 验收方法

### 6.1 与 llama.cpp 的 logits 对拍（参考 oracle）

- 参考二进制：`/Volumes/data/git/c/llama.cpp-PrismML/build/bin/libllama.0.7.0.dylib`（导出 `llama_model_load_from_file` / `llama_init_from_model` / `llama_batch_get_one` / `llama_decode` / `llama_get_logits_ith` / `llama_vocab_n_tokens`）。已有可复用 C 程序 `/tmp/q35_probe/q35_logits.c`（83 行），编译命令：
  ```
  clang -O2 -I /Volumes/data/git/c/llama.cpp-PrismML/include \
       -I /Volumes/data/git/c/llama.cpp-PrismML/ggml/include \
       /tmp/q35_probe/q35_logits.c \
       -L /Volumes/data/git/c/llama.cpp-PrismML/build/bin -lllama \
       -o /tmp/q35_probe/q35_logits
  ```
  用法：`Q35_NGL=99 /tmp/q35_probe/q35_logits <gguf> <out.bin> [tok...]`；不传 tok 时用 `scripts/qwen35/golden_2b.json` 的 19 个 prompt id：
  `P = [248045,846,198,44240,15131,303,220,20,4105,13,248046,198,248045,74455,198,248068,271,248069,271]`。
  程序对最后一个位置写全 `248320` 个 f32 logits 到 `out.bin`，再追加喂入 `top1` 单 token 一步并写 `out.bin.step1`。
- **实测参考值**（`n_vocab=248320`）：
  `top1 9419 (22.660095)`, `top2 12675 (21.728146)`, `top3 44240 (18.952394)`, `top4 18103 (18.225439)`, `top5 8160 (17.558567)`；`step1 id=1017 (18.531754)`。
- **容差标定**（本会话执行 `Q35_NGL=99` 与 `Q35_NGL=0` 两组 oracle 后用 numpy 比较 `/tmp/q35_probe/recheck_gpu.bin` vs `recheck_cpu.bin`，输出逐字）：
  `n 248320 maxabs 0.08978701 mean 0.012853818 p99 0.0434387`；`argmax gpu/cpu 9419 9419`；`top5 gpu [9419,12675,44240,18103,8160]` / `cpu [9419,12675,44240,18103,8160]`；`step1 maxabs 0.087543845 argmax 1017 1017`。
- **验收门（与 Metal oracle 的 19-id 末位 logits 比较）**：
  - `max|Δ| ≤ 0.10`、`mean|Δ| ≤ 0.02`；
  - `argmax` 严格相等（9419），`top-5` id 集合严格相等；
  - 把 `top1` 追加一步的 `step1` logits 同样满足上述容差（argmax 1017）。
  说明：门槛来自 llama.cpp 自身 Metal vs CPU 的数值差，设成 `1e-3` 会必然失败；不可用 `scripts/qwen35/ref_numpy.py` 作 Bonsai oracle（那是 Qwen/Qwen3.5-2B 的 HF safetensors 参考，H=2048/L=24/无 Hadamard/rmsnorm 乘 1+w）。
- **辅助对拍**：`tokenizer` 11 条串与 `llama_tokenize` 逐 id 一致；PTQ1_0 反量化 71500 块 / 9,152,000 元素 0 处不匹配（`cd tools/bonsai-proto && python3 -I check_dequant.py --ref /Volumes/data/git/c/llama.cpp-PrismML`）；量化 7 组 112 B/组逐字节相同（`check_quantize.py`）；ARM64 汇编 `q4exp.S` bit-exact（`cd 01-qwen3-inference/arm64 && python3 test_q4exp_quants.py`）；现有 Metal kernel `q4_gemv dtype=143` relerr 2.971e-07（`cd 01-qwen3-inference/arm64/metal && python3 test_qwen4_kernels.py`）。

### 6.2 吞吐基准方法

- **单 token 明文 decode**（本 GGUF 无 MTP，不使用投机解码）：固定同一 prompt 与 greedy id 链，预热一次后连续生成 N token，报告 `ms_per_token = (t_end - t_start)/N` 与 `t/s = 1000/ms_per_token`，取 best-of-3（参考 `.auto/measure.sh` 的 best-of-3 + `assert ids == WANT` + `METRIC ms_per_token=...` 模式，但把其中的 `generate_mtp` 换成明文单 token 步）。
- **对手基线**：任务给定 **47.4 t/s ≈ 21.1 ms/token**（`1000/47.4 = 21.097`）；对应有效带宽 `938,512,384 B × 47.4 ≈ 44.5 GB/s`（即 895 MiB/token 须在 21.1 ms 内读完）。
- **测量注意**：llama-cli 的 Generation t/s 受机器负载影响明显（在 load1≈5.9 时同参数 `-n 8` 实测 43.5 t/s、`-n 32` 实测 42.9 t/s；空闲时曾达 47+ t/s）；因此基准须记录 `uptime` 负载、固定 `-t`/`-ngl`/`-n`、多次取中位数或 best-of-3，并与同机参考实现同时段对比，不要把单次数字当成稳定常数。
- **脚手架复用**：`.auto/checks.sh`（5 个 python 测试）、`.auto/measure.sh`、`bench_qwen4.py`（`noise/long/soak/oracle/roofline/verify/ab` 模式）可直接改造为本模型的检查与基准入口。

---

## 7. 分阶段实现计划（每阶段一个可独立验证的门）

| 阶段 | 实现内容 | 独立验证门（必须实际运行） |
|---|---|---|
| **S1. GGUF 解析 + PTQ1_0 + 分词器** | 解析 50 KV / 426 张量表，`data_start=11037536`、32 B 对齐；实现 PTQ1_0 反量化与 `q4_gemv` case 143；qwen35 pre 正则 | 全部 426 个 offset 对齐 0 误差、payload 总和 `938,512,384`；`check_dequant.py --ref ...` 与 `test_qwen4_kernels.py` PASS；11 条 tokenizer 串与 `llama_tokenize` 逐 id 一致（含 `'नमस्ते दुनिया'` 6 id） |
| **S2. Hadamard 与 tied embedding** | 512×512 归一化 Sylvester H（自然序），`FWD_K` / `INV_2560`，sign 三段查表，`ssm_out` 的 `PERM_GDN`；tied 输出头 | numpy 与参考 C 的 FWHT 对拍 `max err < 1e-5`；`FWD(INV(e))==e`、`INV(FWD(x))==x`、`W_f·FWD(h)==W·h`（误差 ~1e-13）；`PERM_GDN` 与 `reshape[128,16,2]→permute(0,2,1,3)` 逐元素相等 |
| **S3. 单层 FFN + 全注意力层（8 层）** | 公共前导/FFN、`q/k/v` 独立投影、每头 `[q256\|gate256]` 拆分、q/k 逐头 RMS、64 维 NEOX RoPE、F16/f32 KV cache、GQA 4:1 `scale=0.0625`、`sigmoid(gate)`、`FWD_4096` + `attn_output` | 单层输出与 llama.cpp 中间张量（可借 `cb(...)` 回调导出）逐元素比对，或直接跑 19-id prompt 且全注意力层输入/输出 `max|Δ| ≤ 0.10`；`q_norm/k_norm` 仅 RMS×w（无 +1） |
| **S4. GDN 线性层（24 层）** | `attn_qkv`/`attn_gate`、未折叠 `ssm_alpha/beta`、4-tap conv+SiLU、q/k l2norm、delta 递推（`hv%16`、**引擎 `j` 连续 state，复用 `q4_gdn_rec` 不转置、不另写内核**、`eg` 传原始 `g`）、**silu(z) 门控**、头序重排 + `FWD_4096` + `ssm_out`；19-id prompt 按 §4.3 逐 token 步进（`pos=0..18`） | 按 §4.2 字节公式 `gdn*2097152 + hv*65536 + i*512 + j*4` 检查 `ssm` 布局与清零、按 §4.4 公式核对 `ql/gdn` 槽位映射；`ssm_a` 全 24 层范围与 `softplus`/`exp` 下溢语义；19-id 逐 token 链末位 logits `max\|Δ\| ≤ 0.10`、`mean ≤ 0.02`、argmax 9419、top-5 集合相等、step1 argmax 1017（不需要 batched prefill） |
| **S5. 端到端性能达标** | `buffer_nocopy` mmap 权重（按 §4.4 页对齐 `base=11026432`、`delta=11104`、`size_aligned=938524672`）、融合 dispatch、`prepare/encode_prepared` + C shim 降 host 开销、**`FWD_K` 按激活张量身份缓存（§3.2，非 `(宽度,buffer)`）** | 与 S4 同精度门仍全绿；同一 greedy 链 best-of-3 `ms_per_token ≤ 21.1`（≥ 47.4 t/s），同时记录负载与同机 llama.cpp 对照值；权重字节预算 `938,502,144 B/token` 与 `44.5 GB/s` roofline 对照；`pos ≤ 2050` 有效上下文约束或被扩大 `cells` 后重新验证 |

---

## 8. 未运行 / 尚未验证的项目（如实记录）

- 本规格未构建或运行任何 qwen35 的 Metal/arm64 端到端实现（仓库内尚不存在），故 §2–§3 的算子序列与 Hadamard 顺序为源码 + GGUF 元数据 + numpy 代数复现的结果，尚未做逐算子中间张量对拍。
- `tests/test-backend-ops` 与 `tests/test-prism-hadamard-skip` 的二进制未在参考树 `build/bin` 生成，本会话未编译、未运行。
- `W_f = W·D·H` 的**离线折进方向**只能在源码注释（`src/llama-model.cpp:2184-2185`）与代数一致性上确认：仓库外的 `hadamard_packing.json` 与未折进原始权重不在本仓库内，无法直接验证产物生成过程；但运行时契约是源码明示的，按 `W_f` 原样使用、变换激活即可与 llama.cpp 一致。
- 吞吐数字为负载相关测量；本会话未在当前负载下复测 47.4 t/s 的对手基线，仅以任务给定值作为目标，并记录 load1≈5.9 时实测 43.5/42.9 t/s 的波动事实。
- 本次实际执行的检查（均通过）：(1) `python3 -I` 只读解析 GGUF 的全部 50 KV / 426 张量、offset 与字节预算（§1.1/§1.2）；(2) numpy 比较 `/tmp/q35_probe/recheck_gpu.bin` vs `recheck_cpu.bin` 的 Metal/CPU logits 容差（§6.1）；(3) `cd tools/bonsai-proto && python3 -I check_dequant.py --ref /Volumes/data/git/c/llama.cpp-PrismML` → `RESULT: PASS`（`ptq1_0 type=143 blocks=71500 elements=9152000 mismatches=0`）；(4) `python3 -I check_quantize.py --ref /Volumes/data/git/c/llama.cpp-PrismML` → `RESULT: PASS`（dtype=143 七组各 112 bytes identical）；(5) `cd 01-qwen3-inference/arm64 && python3 test_q4exp_quants.py` → `PASS all qwen4 GGML dequant and matmul kernels bit-exact`；(6) `cd 01-qwen3-inference/arm64/metal && python3 test_qwen4_kernels.py` → `PASS q4_gemv dtype=143 K=2048 rows=4 (synthetic bonsai): relerr=2.971e-07`、`PASS all 18 qwen4 Metal gemv cases`。
- 分词器 11 条串与 `llama_tokenize` 的对照、以及 load1≈5.9 时 llama-cli 43.5/42.9 t/s 的测量来自本任务提供的复核材料；本次未重跑这两个程序。
- **F1–F9 修订轮次实际执行的检查**：只读核对了 `kernels_qwen4.msl:868-920,1145-1152`、`qwen4_host.py:231-236,382-388,556-567,714-715`、`src/llama-graph.cpp:1600-1607,1695-1711`、`src/models/qwen35.cpp:19-24,206-248,619-632,1177`、`ggml-metal-ops.cpp:5152-5153,5187`、`ggml-metal-device.m:2234-2256`、`ggml-quants.c:2324,2376-2404`、`ggml-cpu/quants.c:339-394`、`ggml-cpu/unary-ops.cpp:80-82`、`ggml-cpu/ops.cpp:11532-11565`；以 `python3 -I` 只读解析 GGUF 全 24 层 `ssm_a`（global min `-74.62682342529297` / max `-0.01471702940762043`）与页对齐、scratch 字节数（§1.2、§4.3、§4.4）。§4.3 的逐 token vs 19-token batch 对拍数字引自本轮审读材料，本轮**未重跑** oracle 或任何 qwen35 端到端实现。
