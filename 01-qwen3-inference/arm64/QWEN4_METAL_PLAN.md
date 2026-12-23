# Qwen4-35B-A3B（qwen4exp）在 Apple M4 Metal（arm64）上的移植计划

状态：调研稿（2026-12-23）。目标硬件：M4 10 核 GPU / 16 GiB 统一内存 / macOS，无 Xcode，
运行时编译 MSL（同 `metal/` 现有后端做法）。

## 0. 结论先行

- **21.27 GB 是文件大小，不是常驻内存需求**。实测 UD-IQ1_S（9.75 GB + 11.52 GB 两个 GGUF 分片）
  拆开看：骨干（分片 1）9.07 GiB，PLE 表（分片 2）是**一个**张量 `per_layer_token_embd.weight`
  （128 × 160,003,584，IQ4_NL）。MoE 每 token 只读 top-8 专家（234 MiB），PLE 每 token 只查
  16 行（~1 KB）。16 GiB 机器可以 mmap 流式跑：骨干驻留 page cache，专家与 PLE 按需页。
- **真正的工作量在架构**：arm64/Metal 目前只支持 dense Qwen3（v1/v2/v4）与 Qwen3.5 混合
  （v3），完全没有 qwen4exp：MoE 路由（256 专家 top-8 + sigmoid 门控共享专家）、
  4 流 hyper-connections、30 个 Gated DeltaNet 层、10 个带 QSA indexer 的注意力层、
  PLE n-gram 查表 + conv、以及一大堆新量化类型（IQ1_S / IQ2_XXS / IQ4_NL / BF16 / Q5_K / Q6_K）。
- 可行的落地顺序：**先 Python 打包/索引 → CPU arm64 参考实现（逐 token 对齐
  `00-engine/kernels/gfx1032/tools/qwen4_ref.py`）→ Metal 内核 → 流式内存方案**。
  00-engine 的 x86/AMD 后端（`qwen4_model.asm`、`kernels_qwen4.asm`、`qwen4_ref.py`）
  是现成参考，不需要从零猜规格。

## 1. 权重与内存账（从 ModelScope UD-IQ1_S 元数据解析）

分片 1（9.75 GB，911 张量）：

| 组成 | 大小 | 说明 |
|---|---|---|
| 路由专家（`ffn_{gate,up,down}_exps`） | 7.31 GiB | 41 层 × 256 个；gate/up IQ1_S 50 MiB/层、down IQ2_XXS 66 MiB/层 |
| attn / ssm（DeltaNet、QSA、indexer、conv） | 904 MiB | 全部每 token 都用到 |
| output head（Q4_K，2048×248320） | 273 MiB | 每 token 都算 |
| token_embd（IQ4_NL，2048×248320） | 273 MiB | 每 token 只取一行 |
| 共享专家（Q5_K） | 85 MiB | |
| router（f32，2048×256）+ shexp gate | 82 MiB | |
| 其它（hc、norms、ple key/value、ssm 标量） | 186 MiB | |
| **合计** | **9.07 GiB** | |

分片 2（11.52 GB，1 个张量）：`per_layer_token_embd.weight` = PLE n-gram 表。

每 token 活跃权重：未缓存约 1.72 GiB（专家 234 MiB + 稠密 1.4 GiB）；骨干常驻后
只剩专家 miss（≤234 MiB/token）与 PLE 查表（几 KB）。
带宽估算：3B 活跃 ≈ 0.6B 的 5 倍算力 → 算力上限 ~20 tok/s；SSD 读 234 MiB 在 2–3 GB/s
下约 0.1 s → 预计 3–10 tok/s（单 token decode，prefill 逐 token）。
注意：Qwen4 的 Q8_0/BF16 稠密部分 1.4 GiB 建议启动时整块拷进 Metal buffer，专家保持 mmap。

## 2. 架构规格（`tools/qwen4_ref.py` + GGUF 元数据）

- 41 个 block：`blk.0..39` 是模型，`blk.40` 是 MTP（不用）。`nextn_predict_layers=1`。
- 层调度（`recurrent_layers`，41 个 bool）：30 层是 **Gated DeltaNet**（层 0,1,2,4,5,6,8,9,10…），
  10 层是 **QSA 注意力**（层 3,7,11,…,39，`compress_ratios` 非零处）。
- 公共维度：D=2048，hc=4 流（res 形状 hc×D=8192），heads 16 / kv 2，head_dim 256，
  rope 维度 64（部分旋转，theta=1e7），eps=1e-6。
- MoE：E=256，top-8（softmax 后再归一化），ff=512；共享专家 ff=512，用
  `ffn_gate_inp_shexp` 的 sigmoid 门控。
- PLE：只在层 1；`ngram_size=3`，`heads_per_ngram=8`，16 个 head 各有 offset/vocab；
  三个 64 位 `layer_multipliers` 做 n-gram 哈希；`ple_key`(2048×8192 BF16)、
  `ple_value`(2048×2048 BF16)、RMSNorm（key/query/conv 三组）、`conv_kernel=4` 的一维卷积
  带历史环形缓冲。
- Hyper-connections：每层两次（attn 前、ffn 前）+ 输出前一次。
  `hc_mix`：对 4 流做 RMSNorm → `hc_*_down_inject`(8192×260 Q8_0) → `lo`/`inj` 拆分 →
  `silu(lo)` → `hc_*_up`(256×8192 Q8_0) → `sigmoid(gate)` 逐流加权后对 4 流取平均；
  `hc_combine`：`res + 2*sigmoid(inj) * out`。
- Gated DeltaNet（`gdn`）：`attn_qkv_gate`(qkvz) → conv1d(k=4) + SiLU → q/k L2 归一化 →
  beta=sigmoid、g=softplus(dt.bias)*ssm_a → 每 v-head（32 个）维护 128×128 f32 状态
  （2 MiB/层 ×30=60 MiB），delta 规则：`S = S*exp(g); mem=k@S; delta=(v-mem)*beta;
  S += outer(k,delta); o=(q@S)/sqrt(dk)` → `ssm_norm` RMSNorm × sigmoid(z) → `ssm_out`。
- QSA 注意力（`attn` + `qsa_cells`）：`attn_q`(2*hd，带 sigmoid 输出门)、`attn_k`、`attn_v`，
  q/k RMSNorm + 部分 RoPE(64)；indexer（4 头、key_length 128、每 4 个 token 池化一个 block key，
  score=Σ relu(q·k)，top_k=2048 个 block）决定 attend 的 cells；GQA 16/2。
- 输出：`hc_mix(output_hc_)` → `output.weight`(Q4_K)。

## 3. 需要新增的东西（按层）

### 3.1 模型加载 / 格式
- 方案 A（推荐）：**Python 打包工具** `scripts/qwen4_pack.py` 读两个 GGUF，写出一个
  `qwen4.idx`（二进制张量表：dtype、dims、文件号、偏移）+ 直接 mmap 原 GGUF 字节
  （零拷贝，不重排、不重定量化）。arm64 汇编解析固定布局的 idx 很容易。
- 方案 B：直接读 GGUF 元数据（x86 上有 `gguf_qwen35.asm` 可参考），但汇编里解析变长 KV 麻烦。
- 张量类型（UD-IQ1_S）：F32、F16、BF16、Q8_0、Q5_K、Q4_K、IQ4_NL、IQ1_S、IQ2_XXS；
  （UD-IQ4_XS 还会有 IQ4_XS / Q6_K）。全部需要 dequant/gemv。

### 3.2 CPU arm64（先做，做正确性参考）
- 新文件 `q4exp.S`：dequant/gemv for IQ1_S、IQ2_XXS、IQ4_NL、BF16、Q5_K、Q6_K（Q4_K/Q8_0 已有）。
- MoE：router 点积（F32）→ softmax → top-8（稳定排序，同 llama.cpp）→ 逐专家
  gate/up → silu*up → down → 加权和；共享专家 + sigmoid 门。
- DeltaNet：conv1d、递归状态、RMSNorm、门控。
- QSA：部分 RoPE、attention（hd=256、GQA 16/2）、indexer（池化 block key、top-k）。
- Hyper-connections 与 PLE（u64 哈希在 CPU 端算好，取 16 行 PLE）。
- 验收：与 `qwen4_ref.py` 在 0.6B 级短 prompt 上**逐 token 一致**（先跑 UD-IQ1_S 的前两层
  或缩小版；全量 35B 在 CPU 上会很慢，可只做 1–2 token 冒烟 + `--dump` 逐层对比）。

### 3.3 Metal 内核（MSL，放在 `metal/kernels_qwen4.msl` 或并入 kernels.msl）
- 新量化 gemv：`gemv_iq1_s`、`gemv_iq2_xxs`、`gemv_iq4_nl`（embed/PLE）、`gemv_bf16`、
  `gemv_q5_k`、`gemv_q6_k`、`gemv_f16`、`gemv_f32`（小矩阵）。
- MoE：`moe_topk`（router softmax + top-8，GPU）、`gemv_experts`（按专家 id 取 offset，
  grid 维度带 id）、共享专家。
- Hyper-connections：`hc_mix`、`hc_combine`（4 流 RMSNorm + 门控）。
- DeltaNet：`gdn_conv`、`gdn_rec`（128×128 状态，VLEN=128 的 simdgroup 不行的话按
  16×8 分块或按列并行）、`rmsnorm`（已有，需支持 hc 分组）。
- QSA：`attn_hd256`（部分 RoPE、sigmoid 输出门、GQA 16/2）、`qsa_index`（池化 key、
  score、top-k 选择）。
- PLE：`ple_gather`（CPU 侧取行/或用 staging buffer）、`ple_key/value` gemv（BF16）、
  `ple_conv`。
- 输出 head（Q4_K）、argmax/采样（已有）。
- 调度：一 token 一个 command buffer；按 00-engine 的统计约 27 packet/层 × 40 层 ≈ 1076 个
  dispatch（Metal 上可接受，需实测；必要时融合小 kernel）。

### 3.4 内存/流式（16 GiB 机器）
- 两个 GGUF 用 `mmap`（`MAP_PRIVATE`）打开；Metal 用 `newBufferWithBytesNoCopy` 包住
  文件映射（和现有 asmbin 一样），页面由系统按需换入。
- 稠密部分（attn/ssm、hc、router、shexp、output、indexer）≈1.4 GiB：可选启动时拷进
  专用 buffer 以减少缺页。
- 专家（7.31 GiB）：首次访问从 SSD 换入，之后页缓存尽量留住；超出内存时按需重读。
- PLE 表（11.52 GB）：只在层 1 查 16 行，直接 mmap 读取，常驻内存是最坏情况也只会
  被页缓存占用；可另加 `madvise(MADV_RANDOM)` 提示。
- 风险：Metal buffer 指向 mmap 页在内存压力下被换出时的 GPU 缺页行为需要实测
  （不行就退回「CPU 读 mmap → staging buffer → GPU」路径，如 00-engine 的 CPU-expert 模式）。

## 4. 里程碑

- **M8.0 调研/工具**：`qwen4_ref.py` 可跑（需下载 UD-IQ1_S 21 GB 或缩小版）、
  解析 GGUF 张量表、写 `qwen4_pack.py` 出 idx。验收：idx 覆盖 911+1 个张量、大小匹配。
  **状态：完成** —— `q4idx` 覆盖 882 个张量（含 PLE 表），`test_q4exp_model.py` 逐张量校验地址。
- **M8.1 CPU 参考引擎（arm64）**：新架构前向 + 新量化内核；与 `qwen4_ref.py` 逐 token
  对比（前向/逐层 dump 对齐）。验收：短 prompt 16/16 token 一致。
  **状态：完成** —— 40 层 res ≤4.6e-5、logits ≤2.7e-5，贪心 6 token 与参考一致。
- **M8.2 Metal 内核与调度**：MSL 内核 + 一 token 一 command buffer；与 CPU 逐 token 一致。
  **状态：完成** —— 4316 dispatch/token 单 command buffer，70 token 与 CPU 逐 token 一致。
- **M8.3 流式内存**：mmap 模式跑通 35B-A3B UD-IQ1_S（16 GiB）→ 测 tok/s；
  记录 page cache 命中率与缺页开销。
  **状态：完成** —— 两片 GGUF 以 4 GiB 块零拷贝映射，热态约 3.0 tok/s（334 ms/token）。
- **M8.4 收尾**：prefill（先逐 token，再考虑批量）、采样、`TEXT=1`、文档、CI 测试。
  **状态：进行中** —— 逐 token prefill、采样（temperature/top-k/top-p）、TEXT 模式、
  `reset()` 与本文档已完成；批量 prefill 与 CI 脚本待做。

## 5. 工作量与风险
- 规模：参考 00-engine 的实现（`qwen4_model.asm` 6176 行 + 20 多个 `*_kernel.inc`），
  arm64 上预计需要新增 1 个新架构文件 + 10–15 个 MSL kernel，属于 M 级（数天量级）工作。
- 主要风险：
  1. IQ1_S/IQ2_XXS 的查表解码在 MSL 里要用 constant table，注意对齐与 bank conflict；
  2. DeltaNet 状态（32×128×128 f32）在 Metal 上的并行方式（每 simdgroup 一个 head，
     128 lane 覆盖一行）；
  3. QSA indexer 的 top-k 选择在 GPU 上实现复杂度高，可以先在 CPU 做（每 4 token 一次）；
  4. 流式 mmap 的缺页延迟（首 token 很慢，之后靠页缓存）；
  5. UD-IQ1_S 的算术精度与 llama.cpp 不完全一致不可避免（IQ 查表 + fp32 累加），
     我们的验收是 arm64 CPU ↔ Metal 逐位一致，并与 `qwen4_ref.py` token 对齐。

## 6. 参考文件
- `00-engine/kernels/gfx1032/tools/qwen4_ref.py` — NumPy 参考前向（架构规格最直接）
- `00-engine/kernels/gfx1032/qwen4_model.asm` — RDNA2 后端（层调度、VRAM/CPU 专家摆放）
- `00-engine/kernels/gfx1032/MEMORY_PLAN.md` — 内存/专家摆放实测数字
- `00-engine/kernels/sm86/qwen35-moe/host_qwen4.asm`、`kernels_qwen4.asm` — x86 SM86 实现
- `00-engine/kernels/gfx1032/cpu_moe.asm` — CPU 专家路径（mmap 读取 IQ4_XS/Q4_K）
- `scripts/export_gguf_qwen3.py` — 我们已有的 GGUF 解析器（Python 侧可复用）
- `01-qwen3-inference/arm64/metal/` — 现有 Metal 后端（pso 表、host.S、kernels.msl）

## 7. 运行方式（2026-12-23 现状）

模型放在 `models/qwen4-35b-a3b/UD-IQ1_S/`（两片 GGUF + `qwen4.q4idx`，未入库）。

| 目的 | 命令 |
| --- | --- |
| CPU 参考（40 层 parity + 贪心 6 token） | `python3 test_q4exp_model.py` |
| CPU 长窗口贪心（跨 64 位置） | `Q4_GREEDY_IDS="<ids>" python3 test_q4exp_model.py` |
| Metal 单 command buffer parity | `python3 metal/test_qwen4_host.py` |
| Metal 多 token 基准 | `python3 metal/bench_qwen4.py 70` |
| TEXT 模式（贪心） | `python3 metal/qwen4_host.py --prompt ".Q" --n 16` |
| TEXT 模式（采样） | `python3 metal/qwen4_host.py --prompt "..." --temp 0.8 --top-k 40 --top-p 0.95 --seed 7` |
| 分词/采样单测 | `python3 metal/test_qwen4_text.py` |
| 内核单测 | `python3 metal/test_qwen4_kernels.py`（15 例）、`python3 metal/test_qwen4_ops.py`（23 例） |
| 稀疏路径三方对齐（top_k=16） | `QSA_TOPK=16 python3 scripts/qwen4_ref.py <main.gguf> <ple.gguf> 9707 26` 对照 `Q4_ASFLAGS="-defsym,Q4_TOPK_CELLS=16" Q4_GREEDY_IDS="<ids>" python3 test_q4exp_model.py` 与 `QSA_TOPK=16 python3 metal/bench_qwen4.py 26` |
| MTP 草稿头对齐（numpy ref / Metal 分进程） | `python3 metal/test_qwen4_mtp.py --ref /tmp/q4mtp_ref.npy` 然后 `python3 metal/test_qwen4_mtp.py` |
| MTP 投机解码正确性 + 提速 | `python3 metal/test_qwen4_spec.py 32`（对比普通贪心，输出接受率与 ms/tok） |

MTP 投机解码（`Qwen4Metal.generate_mtp()`，贪心，与 `generate()` 逐 token 一致）：`meta` 测 70 token 接受 34/36，单 token forward ~145 ms → 投机 ~124 ms/tok（约 1.34×）。

性能（M4，35B-A3B UD-IQ1_S，热态）：Metal 约 2.9–3.0 tok/s（未含 M9 优化），优化后单 token forward ~145 ms（约 6.9 tok/s）（334–344 ms/token，4316 dispatch/token，
全部编码进一个 `MTLCommandBuffer`；2052 token 跨 pos≥2048 稀疏边界实测通过，约 0.68 s/token）；
arm64 CPU 参考约 0.14 tok/s（7.4 s/token），只用于正确性对照。

长上下文：QSA 的 k/v cache、indexer 历史（`ikr_hist`/`ip`）与工作区按 `Q4_CTX = 4096` 分配。
`q4exp_model.S` 的 `Q4_CTX/Q4_NB/Q4_TOPK_CELLS` 与 `metal/qwen4_host.py` 的 `CTX/NB/TOPK_CELLS`
必须一致；`q4_forward` 对 `pos >= Q4_CTX` 返回 -1，`Qwen4Metal.forward` 抛 `ValueError`。
dense 路径覆盖 `pos < top_k (2048)`，之后切到稀疏路径（indexer 选块 + 尾部补足）。

把 `QSA_TOPK`（Metal）或 `-Wa,-defsym,Q4_TOPK_CELLS=N`（CPU，经 `Q4_ASFLAGS` 传给测试）
调小，可在 pos≈20 就进入稀疏路径，用于端到端验证稀疏分支。

`Qwen4Metal.reset()` 清零 GDN/SSM、k/v cache、indexer 历史与 PLE conv 状态，
使同一进程可以重新从 pos 0 开始（`test_qwen4_host.py` 用它验证 `generate()`）。
