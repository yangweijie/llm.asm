# Metal 当前状态分项性能剖析（Qwen3-0.6B Q8_0, Apple M4）

本文取代 `PROFILE.md` 的旧数字（那份是融合内核之前的 decode 拆解）。全部数字由
`prof2.py` 实测，测量对象是**当前** `host.S` 的 dispatch 结构：

- decode：`transformer_forward` —— 每 token 一个 command buffer，**255 个 dispatch / 254 个 barrier**
- prefill：`metal_prefill` —— 每 4-token chunk 一个 command buffer，**253 个 dispatch / 253 个 barrier**

模型形状：dim=1024，hidden=3072，q_dim=2048，kv_dim=1024，head_dim=128，heads 16/8，
max_seq=1024，vocab=151936，layers=28，Q8_0（fp16 scale，1.0625 B/权重）。
权重流量 633.2 MB/token（28×16.71 MB + lm_head 165.31 MB），与 asmbin 的
633,233,408 B 权重区逐字节吻合（层步长 16,711,680 B）。

剖析时的 `kernels.msl` 版本：sha256 前缀 `052f0c68`、size 124,655、mtime 2026-12-23 07:57:42
（该文件正被并行任务持续修改，数字只对应该快照；dispatch 结构未变）。

## 1. 测量方法

`prof2.py` 用 ctypes 复用 `test_kernels.Metal`，运行时编译 `kernels.msl`，按 `host.S` 的
参数表逐字段填 `setBytes` 与 grid：

| 项 | 做法 |
|---|---|
| 计时 | `MTLCommandBuffer.GPUStartTime/GPUEndTime`（GPU 侧跨度，天然不含 CPU encode/commit/wait） |
| 结构 | 每个 command buffer 一个 compute encoder，dispatch 之间插 `memoryBarrierWithScope(MTLBarrierScopeBuffers)`，与 `cb_begin`/`barrier` 一致 |
| 权重 | 单个 633,233,408 B buffer，**按 asmbin 的层主序布局**（每层 qkv→o→gate_up→down，层步长 16,711,680 B，末尾 lm_head），用真实偏移 `w_off = L*16,711,680 + proj_off` 寻址 |
| 取样 | 每样本 = 一个 cb 内连发 `reps` 份；报 median / min / p25，**结论一律用 min** |

**三个口径（差别很大，必须分开看）**

1. **isolated**：同一个 dispatch 在 cb 内连发 `reps` 次。权重只有 2–7 MB，会驻留 SLC →
   小形状偏乐观约 1.5×（qkv 测出 100+ GB/s，超过 DRAM 能力）。只用于比较内核本身。
2. **链内 · 持续时钟**（本文的分解依据）：28 层 × 4 趟乱序 = **112 个 dispatch / cb**，
   每趟用不同乱序读 28 个层偏移（避免 SLC 复用），除以 112。链长 8–30 ms。
3. **完整链**：把 `transformer_forward` / `metal_prefill` 的 dispatch 序列原样重放。

**两个必须知道的系统性效应（本次实测发现）**

- **boost → 持续时钟跳变**：同一份 28-dispatch 链，在 1.5 ms 的 cb 里是 52 µs/dispatch，
  在 7.8 ms 的 cb 里变成 71–76 µs/dispatch（**+42%**）。拐点在链长约 4–6 ms。
  所以「isolated / 短链」的 per-dispatch 数字不能直接拿来加总成 token 时间；
  真实 token（12–13 ms）跑在持续时钟上。本文件的分项数字都取 112-dispatch 持续链。
- **机器共享**：测量期间另一个 Worker 在同一台机器上跑基准（`bench_quiet.py`、
  `test_gemv_q8_x4_16b_proto.py`），把中位数拉高 1.2–3×。因此这里只信 min；
  同一天不同次运行之间仍有 ±10% 漂移。

## 2. 单内核实测（isolated，µs）

### 2.1 decode 内核

| kernel | shape | grid × threads | median | min | 备注（min 对应带宽） |
|---|---|---|---:|---:|---|
| gemv_q8_0 qkv | 4096×1024 | 512×128 | 44.30 | 35.69 | 4.46 MB，100.6 GB/s（SLC 命中） |
| gemv_q8_0 o | 1024×2048 | 128×128 | 18.49 | 18.36 | 2.23 MB，120.5 GB/s |
| gemv_q8_0 gate_up | 6144×1024 | 512×128 | 77.63 | 68.00 | 6.68 MB，86.1 GB/s |
| gemv_q8_0 down | 1024×3072 | 128×128 | 29.15 | 28.62 | 3.34 MB，114.7 GB/s |
| gemv_q8_0 lm_head | 151936×1024 | 512×128 | 2459.86 | 2273.37 | 165.31 MB，67.2 GB/s（不驻留 SLC） |
| qk_norm_rope | pos=64 | 24×32 | 1.76 | 1.75 | 16+8 heads |
| attn_decode_quantize | pos=64 | 16×128 | 10.55 | 10.31 | n=65 |
| attn_decode_quantize | pos=256 | 16×128 | 33.95 | 33.49 | n=257 |
| attn_decode_quantize | pos=512 | 16×128 | 91.85 | 85.92 | n=513 |
| rmsnorm_quantize | n=1024 | 1×256 | 2.80 | 2.78 | layer 0 专用 |
| silu_mul_quantize | K=3072 | 96×32 | 1.40 | 1.37 | |
| residual_rmsnorm_quantize_128 | n=1024 | 1×128 | 11.14 | 10.63 | 每层 2 次 |
| argmax_f32 | n=151936 | 1×1024 | 27.56 | 27.00 | |

### 2.2 prefill 4-token 批量内核（isolated）

| kernel | shape (4 tok) | grid × threads | median | min | 备注 |
|---|---|---|---:|---:|---|
| gemv_q8_0_x4 | 4096×1024 | 512×128 | 88.25 | 80.99 | 4.46 MB/4tok，50.5 GB/s |
| gemv_q8_0_x4 | 1024×2048 | 128×128 | 43.98 | 43.12 | 2.23 MB，50.7 GB/s |
| gemv_q8_0_x4 | 6144×1024 | 512×128 | 154.01 | 117.95 | 6.68 MB，43.4 GB/s |
| gemv_q8_0_x4 | 1024×3072 | 128×128 | 94.35 | 68.08 | 3.34 MB，35.4 GB/s |
| gemv_q4_0_x4 | 4096×1024 | 128×128 | 86.40 | 73.25 | 2.36 MB，27.3 GB/s |
| gemv_q4_0_x4 | 1024×2048 | 32×128 | 50.40 | 49.93 | 1.18 MB，23.4 GB/s |
| gemv_q4_0_x4 | 6144×1024 | 192×128 | 122.60 | 111.48 | 3.54 MB，28.9 GB/s |
| gemv_q4_0_x4 | 1024×3072 | 32×128 | 74.67 | 73.82 | 1.77 MB，23.7 GB/s |
| rmsnorm_quantize_rows | 4 rows, n=1024 | 4×256 | 2.93 | 2.90 | |
| residual_rmsnorm_quantize_rows | 4 rows, n=1024 | 4×256 | 4.08 | 3.59 | |
| silu_mul_quantize_batch | 4 rows, hidden=3072 | 384×32 | 3.14 | 2.57 | |
| attn_decode_quantize_batch | base_pos=60 | 64×128 | 13.02 | 12.56 | |
| attn_decode_quantize_batch | base_pos=252 | 64×128 | 45.36 | 44.00 | |
| qk_norm_rope_batch | base_pos=60 | 96×32 | 2.60 | 2.38 | |
| qk_norm_rope_batch | base_pos=252 | 96×32 | 2.40 | 2.37 | |

### 2.3 dispatch / barrier 开销

| 项 | median | min | 说明 |
|---|---:|---:|---|
| hello（1 tg × 32）+ barrier | 0.52 | 0.52 | 每 dispatch 边际成本 |
| hello（1 tg × 32）无 barrier | 0.52 | 0.51 | 有无 barrier 相同 → barrier 本身几乎免费 |
| vec_add n=64 + barrier | 0.73 | 0.72 | |

→ 255 个 dispatch 的纯调度成本 ≈ 254 × 0.52 ≈ **132 µs/token（≈1%）**。
**dispatch/barrier 数量不是瓶颈**，融合更多内核的收益上限就是这 132 µs。

## 3. 链内持续时钟 · 每 dispatch（分解依据，µs）

28 层 × 4 趟乱序 = 112 dispatch / cb，除以 112；min。

| kernel | 每 dispatch | 次数/token | 合计 µs | 等效带宽 | 占比 |
|---|---:|---:|---:|---:|---:|
| gemv_q8_0 qkv 4096×1024 | 71.3 | 28 | 1997 | 62.5 GB/s | 18.4% |
| gemv_q8_0 o 1024×2048 | 33.3 | 28 | 932 | 67.0 GB/s | 8.6% |
| gemv_q8_0 gate_up 6144×1024 | 111.0 | 28 | 3109 | 60.2 GB/s | 28.7% |
| gemv_q8_0 down 1024×3072 | 51.6 | 28 | 1446 | 64.7 GB/s | 13.3% |
| gemv_q8_0 lm_head 151936×1024 | 2153.9 | 1 | 2154 | 76.7 GB/s | 19.9% |
| qk_norm_rope | 1.72 | 28 | 48 | | 0.4% |
| attn_decode_quantize pos=64 | 19.3 | 28 | 540 | | 5.0% |
| silu_mul_quantize | 1.15 | 28 | 32 | | 0.3% |
| residual_rmsnorm_quantize_128 | 9.97 | 56 | 558 | | 5.1% |
| rmsnorm_quantize (layer 0) | 2.9 | 1 | 3 | | 0.0% |
| argmax_f32 | 27.0 | 1 | 27 | | 0.2% |
| **合计** | | **255** | **10846** | 633 MB / 10.85 ms = 58 GB/s | 100% |

prefill 侧（同一口径，112 dispatch / cb）：

| kernel | 每 dispatch | 次数/chunk | 合计 µs | 等效带宽 | 占比 |
|---|---:|---:|---:|---:|---:|
| gemv_q8_0_x4 qkv 4096×1024 | 105.6 | 28 | 2956 | 42.2 GB/s | 23.6% |
| gemv_q8_0_x4 o 1024×2048 | 54.8 | 28 | 1533 | 40.7 GB/s | 12.2% |
| gemv_q8_0_x4 gate_up 6144×1024 | 161.2 | 28 | 4514 | 41.4 GB/s | 36.0% |
| gemv_q8_0_x4 down 1024×3072 | 93.8 | 28 | 2626 | 35.6 GB/s | 20.9% |
| qk_norm_rope_batch | 2.37 | 28 | 66 | | 0.5% |
| attn_decode_quantize_batch base=60 | 22.2 | 28 | 622 | | 5.0% |
| silu_mul_quantize_batch | 2.30 | 28 | 64 | | 0.5% |
| residual_rmsnorm_quantize_rows | 3.04 | 55 | 167 | | 1.3% |
| rmsnorm_quantize_rows (layer 0) | 2.9 | 1 | 3 | | 0.0% |
| vec_add (4×dim, 最后一层) | 0.8 | 1 | 1 | | 0.0% |
| **合计** | | **253** | **12552** | 633 MB / 12.55 ms = 50 GB/s | 100% |

## 4. 完整链实测与端到端对照

| 链 | dispatch | median µs | min µs | 备注 |
|---|---:|---:|---:|---|
| decode 全链 pos=64（1 tok/cb） | 255 | 12497 | 11528 | 12.3–13.4 ms 区间 |
| decode 全链 pos=64 · 持续（4 tok/cb） | 1020 | 15263 | 13444 | **13.4 ms/token** |
| decode 全链 pos=512 · 持续（4 tok/cb） | 1020 | 18014 | 16229 | 16.2 ms/token |
| decode gemv-only（112+lm_head） | 113 | 10969 | 10497 | 85% |
| decode 非 gemv（qk/attn/rrq/smq/argmax） | 142 | 1575 | 1153 | 9% |
| prefill 全链 base=60（1 chunk/cb） | 253 | 14788 | 13455 | 13.5 ms/chunk |
| prefill 全链 base=60 · 持续（4 chunk/cb） | 1012 | 14654 | 14364 | **14.4 ms/chunk** |
| prefill 全链 base=252 | 253 | 16171 | 15466 | 长 prompt 后半段 |
| prefill gemv_x4 112 交错 | 112 | 11924 | 11870 | 88% |
| prefill 非 gemv | 141 | 1036 | 802 | 6% |

**闭合**：decode gemv-only + 非 gemv = 10497 + 1153 = 11650 vs 全链 11528（+1%）；
逐项（持续）= 10846 vs 全链 11528（+6%），vs 持续全链 13444（+24%，差距来自
「逐项链 8–30 ms」与「4 token 连跑 52 ms」之间还有一档时钟差）。
prefill：逐项 12552 vs 全链 13455（+7%），vs 持续全链 14364（+14%）。

**端到端**（`build/asm-llm-metal -m ../../../models/qwen3-0.6b/model.asmbin --print-tokens`，3 次取 min）：

| 场景 | 实测 | 换算 |
|---|---|---|
| decode，prompt=1，n=32 / n=128 | 0.557 s / 1.990 s | 斜率 **14.93 ms/token**（≈67 tok/s） |
| prefill 16 / 128 / 384 (+n=8) | 0.307 s / 0.658 s / 1.876 s | 128→384 边际 **4.27 ms/token = 17.1 ms/chunk** |

对照：GPU 链 13.4 ms/token（decode）与 14.4 ms/chunk（prefill base=60）。
e2e 比链高 **1.5 ms/token**（decode）和 **~2.7 ms/chunk**（prefill，按 384 prompt 平均
位置 base≈190 估链 ~15.5 ms），差额是 CPU 侧每步工作：embed 反量化、rope cos/sin、
255/253 次 encode、cb commit+wait，以及长时间负载下的时钟再降一档。

## 5. 结论：剩余热点排序

1. **gemv 带宽（decode 85% / prefill 88%）**。633 MB/token 是硬下限，实测持续带宽
   58–64 GB/s（逐投影 60–67，lm_head 76.7）。isolated（SLC 命中）能到 90–120 GB/s，
   说明内核本身不慢，是 DRAM 喂不饱 + 每次 dispatch 的启动/收尾开销（按 o/dn 拟合
   ≈ 4 µs/dispatch，qkv/gate_up 还要多 ~13 µs）。
   - **lm_head 单独占 19.9%（2154 µs）**，165 MB @ 76.7 GB/s——已接近 DRAM 上限，
     单独优化空间有限；**但它是 Q4_0 化收益最大的一块**（165 MB → 87 MB）。
   - 28 层 × 4 投影 = 7484 µs（69%），是真正的「体量」所在。
2. **x4 gemv 是 compute-bound（prefill 88%，11629 µs/chunk）**。权重只读一次但
   4 个 token 的点积要算 4 遍：等效 42 GB/s vs decode gemv 的 64 GB/s；
   4 个 token 花掉 1.2 个 decode token 的时间（理想纯带宽应是 1.0×）。
   实测 **Q4_0 x4 并不比 Q8_0 x4 快**（322.6 vs 318.2 µs/层，+1.4%），
   证实瓶颈在算力/发射而不是带宽。
3. **长上下文 attention**：attn_decode_quantize 16–19 µs（pos=64）→ 100–115 µs
   （pos=512），28 层从 0.45 ms 涨到 ~2.9 ms；decode 全链 pos 64→512 从 12.3 涨到 16.2 ms。
4. **residual_rmsnorm_quantize_128（56 次 × 10 µs = 558 µs，5.1%）**：比同类
   rmsnorm_quantize（256 线程，2.8 µs）慢 3.5× —— 它用 128 线程做 vec_add，
   但 norm+quantize 只有 **32 个线程**（1 个 simdgroup）串行扫 32 个 block。
5. **不是热点**：dispatch+barrier（132 µs，1%）、argmax（27 µs）、
   qk_norm_rope + silu_mul_quantize（80 µs）、RMSNorm 类（<1%）。
   把 gemv 的 grid cap 从 512 放开**更慢**（lm_head 2965 vs 2434 isolated），
   旧 PROFILE.md 的第 1 条建议作废。

## 6. 最值得做的优化（按预期收益排序）

**① gemv_q8_0 冲带宽上限（decode 预期省 1.0–1.5 ms/token，+10–12% tok/s）**
- 现状：qkv/gate_up 只跑 60–62 GB/s，lm_head 76.7 GB/s，差距在「每 dispatch 固定开销」。
- 做法：① 8 字节 `int2` 加载换 **16 字节 `uint4`**（每 lane 一次取 16 B，ngroups 循环
  减半）；② 展开 ngroups 2× 双累加器提高 outstanding loads；③ o/down 只有 128 tg，
  改 4 行/tg 或 16 行/tg 把 grid 提到 256–512 提高占用；④ gate_up 的 512 上限导致
  1.5 波（6144/8=768 tg），要么放开上限要么让每 tg 行数可配。
- 预期：四投影 60→70 GB/s → 7484 → ~6400 µs；lm_head 76.7→80 → 2154→2060 µs。

**② x4 gemv 减算力开销（prefill 预期省 1–2 ms/chunk，384-prompt 1.88 s → ~1.7 s）**
- 现状：x4 等效 42 GB/s，4 token 花 1.2 个 decode token 的时间；Q4 无收益证明是算力瓶颈。
- 做法：① 同样上 16 字节加载（权重一次 16 B 喂 4 个 token）；② 每 token 的点积
  用 4 个独立累加器并让编译器交错发射，减少 simd_shuffle 归约次数（当前每 group
  每 token 2 次 xor 归约）；③ 更彻底：`simdgroup_matrix` GEMM tile（int8 权重 ×
  q8 激活）或把 chunk 从 4 提到 8/16，把权重读取摊薄到 8–16 token（prefill 无状态
  依赖，可安全加大 chunk，只需同步改 `bs_xq`/`bscr` 的 stride）。
- 预期：x4 从 42 → 55–60 GB/s → 11629 → 8500–9000 µs/chunk。

**③ residual_rmsnorm_quantize_128 换 256 线程 block-interleaved（decode 省 ~0.35 ms，3%）**
- 照搬 `rmsnorm_quantize_rows` 的 nsg=8 方案（每 simdgroup 交错负责 block，
  phase 0 用全 256 线程做 vec_add），把 56 次 × 10 µs 压到 ~3.5 µs。
- 顺带：prefill 的 `residual_rmsnorm_quantize_rows`（3.0 µs）已是这个方案，
  decode 路径只是没跟上。

**④（bonus，收益最大但需精度许可）decode 路径 Q4_0 权重**
- 633 MB → 356 MB，gemv 链 9.6 → ~5.6 ms（按 64 GB/s），decode 12.3 → ~8.3 ms，
  e2e 14.9 → ~11 ms/token（1.35×）。`host.S` 已有 `m_q4_mask` + `gemv_q4_0` /
  `gemv_q4_0_16b` 路径，且 `gemv_q4_0_16b` 也是 16 字节加载版本。
- 注意：**只对 decode 有效**；prefill 的 x4 是 compute-bound，实测 Q4_0 x4 反而慢 1.4%。

**⑤ 长上下文 attention（pos=512 时省 1.5–2 ms，12%）**
- 现在每 head 只有 1 个 128 线程 threadgroup（共 16 个 tg），key 维串行。
  按 key 区间切 2–4 个 tg 做两阶段（partial max/sum + 合并），或让 16 个 tg 的
  score 循环按 4 个 key 批量展开（已有 t,t+4,t+8,t+12 展开，可再加宽到 8）。

## 7. 快照之后的 dispatch 变化（host.S 08:03 之后）

剖析快照（`host.S` 07:46 / `kernels.msl` 052f0c68）里 prefill 的 4 个 x4 投影全部走
`gemv_q8_0_x4`（8 字节加载，8 行/tg，grid=ceil(rows/8) 上限 512）。
之后 `host.S` 加了分支：**rows ≥ 4096 走新的 `gemv_q8_0_x4_16b`**（16 字节加载，
32 行/tg，grid=ceil(rows/32) 上限 512），即 qkv 与 gate_up 已切到 16b 版，
o/down 仍走 `gemv_q8_0_x4`；Q4 侧新增 `gemv_q4_0_x4_w8`（rows < 4096）。

对这两个形状做了持续链对照（112 dispatch / cb，min）：

| 形状 | gemv_q8_0_x4 (w8) | gemv_q8_0_x4_16b | 变化 |
|---|---:|---:|---:|
| qkv 4096×1024 | 103.51 µs（43.1 GB/s） | **96.98 µs（46.0 GB/s）** | −6.3% |
| gate_up 6144×1024 | **141.49 µs（47.2 GB/s）** | 152.33 µs（43.9 GB/s） | +7.6% |

→ 16b 对 qkv 有小幅正收益，对 gate_up 反而慢 8%（它的 grid 只有 6144/32 = 192 tg，
比 w8 的 512 tg 少得多，占用率不够；若把每 tg 行数调小或放开 512 上限可再测）。
所以「16 字节加载」这条建议在 x4 上不是普适的，必须配合 grid 形状一起看。

## 8. 复现

```sh
cd 01-qwen3-inference/arm64/metal
python3 prof2.py          # 全量（约 3–4 分钟）；--quick 为 7 samples / 8 reps
```

`prof2.py` 不写任何文件，只读 `kernels.msl` 与 `test_kernels.py`；输出直接是 Markdown 表格。
表头会打印 `kernels.msl` 的 sha256 前缀与 mtime，便于对照内核版本。
