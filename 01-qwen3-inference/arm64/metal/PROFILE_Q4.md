# Q4_0 decode 分项剖析（Qwen3-0.6B Q4_0, Apple M4）

本文剖析 Q4_0 模型（`/tmp/qwen3-0.6b/model-q4.asmbin`，423,268,544 B，`q4_mask=0x7F`，
Q8_0 tied embed/lm_head）在**当前 `host.S` decode 路径**（`transformer_forward`，255 个
dispatch / 254 个 barrier）上的 GPU 时间，全部数字由 `prof_q4.py` 实测。

剖析时的 `kernels.msl` 版本：sha256 前缀 `079c622e`、size 136,452、
mtime 2026-12-23 08:05:08（该文件被并行任务持续修改，数字只对该快照有效）。

## 0. 结论摘要

- **Q4 decode GPU 链 ≈ 7.05 ms/token（boost，min）/ 8.8–9.5 ms/token（持续时钟，4 tok/cb）**。
  端到端 10.9 ms/token → CPU 侧每步 ~1.4–2 ms（embed 反量化、rope cos/sin、255 次 encode、
  commit+wait），与 Q8 的「链 13.4 ms + CPU 1.5 ms = e2e 14.9 ms」结构一致。
- 权重流量 **413.03 MB/token**（28×8.85 MB Q4 投影 + 165.31 MB Q8 lm_head），是 Q8 的 65%。
- **gemv 占 87%**（6307 µs）：28×4 个 Q4 投影 4.03 ms，Q8 lm_head 单独 2275 µs（31.5%）。
  非 gemv 907 µs（13%），其中 pos=64 的 attention 591 µs、`residual_rmsnorm_quantize_128` 215 µs。
- **gemv 等效带宽 65.5 GB/s；实测流式上限 80–84 GB/s**（`rows ≥ 8192` 时 Q4 两种内核都打满）。
  按 82 GB/s 算，gemv 还有 **~1.27 ms/token** 的理论空间，**最大单点是 gate_up（61.3 GB/s，407 µs）
  和 down（55.0 GB/s，295 µs）**，lm_head 也有 259 µs；qkv（67.4，82% 上限）和 o（61.6，75%）
  离上限也不远。
- **Q4 解包不是链内瓶颈，但确实是算力代价**：isolated（权重驻留 SLC）时 Q4 的耗时只比 Q8 少
  5–34%，而字节数少 47% —— 单字节时间约 2×；但链内 DRAM 受限，Q4 带宽只比 Q8 低 0–30%
  （qkv 反而更高：67.4 vs 59–63 GB/s；gate_up 61.3 vs 62–70；down 最低：55.0 vs 67–79）。
- **8b/16b 阈值**：host 的 `rows ≥ 4096 → gemv_q4_0_16b` 对 0.6B 的形状**无害但不必要**：
  qkv（16b/8b = 1.03）、gate_up（0.99）是 ±3% 的平手，o（1.13）/down（1.06）8b 明显更好；
  `rows ≥ 8192` 两者都打满 DRAM（0.96–1.02）。链级 paired 中位数显示**全 8b 比当前混合快
  5–13%**（三次运行 0.872 / 0.905 / 0.952），但单投影层面无法完全解释，建议按 §7 的 A/B 确认后再改。

## 1. 模型与布局（从 asmbin 头读出的实际值）

`prof_q4.py` 直接解析 128 B 头，不写死常量：

| 字段 | 值 |
|---|---|
| version / magic | 4 / `ASML` |
| dim, hidden, layers | 1024, 3072, 28 |
| heads / kv_heads / head_dim | 16 / 8 / 128（q_dim 2048, kv_dim 1024） |
| vocab / max_seq（header） | 151936 / 4096 |
| flags（off 60） | 15 = TIED_EMB(1) \| QK_NORM(2) \| FP16_SCALES(4) \| Q4_LAYERS(8) |
| q4_mask（off 120） | 0x7F = q,k,v,o,gate,up,down 全 Q4_0 |
| q4_embed | **False**（flags 无 16、mask bit7=0）→ embed / tied lm_head 是 **Q8_0** |
| off_layers / layer_stride | 175,280,320 / 8,856,576（与按行步长算出的值逐字节一致） |
| off_final_norm / file_size | 423,264,448 / 423,268,544 |

Q4_0 行布局：`K/2` packed + `K/32` fp16 scale，行步长 `K/2 + K/16`。层内布局（host.S 按此寻址）：

| 层内段 | rows × K | 行步长 B | 字节 | 层内偏移 |
|---|---|---:|---:|---:|
| in_norm/q_norm/k_norm/post_norm | f32 | — | 9,216 | 0 |
| qkv | 4096 × 1024 | 576 | 2,359,296 | 9,216 |
| o | 1024 × 2048 | 1152 | 1,179,648 | 2,368,512 |
| gate_up | 6144 × 1024 | 576 | 3,538,944 | 3,548,160 |
| down | 1024 × 3072 | 1728 | 1,769,472 | 7,087,104 |
| **层合计** | | | **8,856,576** | |

lm_head（tied，Q8_0）：151,936 × 1024，行步长 1088 B，165,306,368 B。

**每 token 权重流量** = 28 × 8,847,360（投影）+ 165,306,368（lm_head）= **413,032,448 B = 413.03 MB**
（Q8 模型 633.23 MB → 65.2%）。

decode 的 dispatch 结构（与 Q8 相同，255 个）：1 × `rmsnorm_quantize`(layer 0) +
28 × [qkv, `qk_norm_rope`, `attn_decode_quantize`, o, `residual_rmsnorm_quantize_128`, gate_up,
`silu_mul_quantize`, down, `residual_rmsnorm_quantize_128`] + 1 × `residual_rmsnorm_quantize_128`(final)
+ 1 × `gemv_q8_0`(lm_head) + 1 × `argmax_f32`。

## 2. 测量方法

`prof_q4.py` 用 ctypes 复用 `test_kernels.Metal`（与 `prof2.py` 同一套 harness），运行时编译
`kernels.msl`，按 `host.S` 的参数表逐字段 `setBytes` 与 grid：

| 项 | 做法 |
|---|---|
| 计时 | `MTLCommandBuffer.GPUStartTime/GPUEndTime`（GPU 侧跨度，不含 CPU encode/commit/wait） |
| 结构 | 每 cb 一个 compute encoder，dispatch 之间插 `memoryBarrierWithScope`，与 `cb_start`/`barrier` 一致 |
| 权重 | 248 MB buffer 按 asmbin 的真实层布局（层步长 8,856,576、上表偏移）；lm_head 单独 165 MB buffer |
| 口径 1 · isolated | 同一 dispatch 在 cb 内连发 `reps`(20) 次，权重驻留 SLC → 偏乐观，只用于比较内核本身 |
| 口径 2 · 链内 | 28 层 × 4 趟乱序 = **112 dispatch / cb**，每趟按不同乱序读 28 个真实层偏移（避免 SLC 复用），除以 112 |
| 采样 | 每样本一个 cb；报 median / min / p25，**结论用 min**；8b vs 16b 用**交替配对采样**（同一轮里各跑一次，轮次轮换先后），报 **per-round 比值的中位数** `16b/8b`（抗机器漂移） |
| 机器共享 | 测量期间有其他 Worker 在同一台机器跑基准；同一天不同次运行之间 ±5–10% 漂移，绝对值以「多次运行区间」给出 |

**三个必须分开看的口径**（与 PROFILE2.md 一致）：

1. isolated：权重 1–4 MB 驻留 SLC，Q4 能跑到 67–81 GB/s（SLC 命中）；
2. 链内（本文分解依据）：112 dispatch 连续冷读，boost 时钟；
3. 完整链：255 dispatch 原样重放，单 cb（boost）或 4 token/cb（持续时钟）。

KV cache 的 `max_seq` 取 1024（与 PROFILE2.md、任务给定的 0.6B 形状一致）；header 里写的是
4096，而 `transformer.S model_init` 实际取 `CTX_MAX_SEQ = min(header, prompt+gen)`，所以真实
n=128 的 decode 用的是 ~130，比 1024 更小。实测 pos=64/512 的 attn 数字在 max_seq=1024 与 4096
下相差 <2%，不影响分解。

## 3. gemv_q4_0 内核 · isolated（µs）

权重驻留 SLC，只看内核本身。`gemv_q4_0` = 8 字节加载、4 lane/行、4 行/warp（16 行/tg）；
`gemv_q4_0_16b` = 16 字节加载、2 lane/行、8 行/warp（32 行/tg）。有效 GB/s 用 min 时间与权重字节
`rows*(K/2+K/16)` 计算。

| kernel | shape | grid × 128 | median | min | 有效 GB/s | 备注 |
|---|---|---|---:|---:|---:|---|
| gemv_q4_0 | qkv 4096×1024 | 512 | 44.82 | 35.85 | 65.8 | |
| gemv_q4_0_16b | qkv 4096×1024 | 128 | 33.86 | **30.64** | 77.0 | host 选它 |
| gemv_q4_0 | o 1024×2048 | 256 | 17.58 | **17.47** | 67.5 | host 选它 |
| gemv_q4_0_16b | o 1024×2048 | 32 | 19.90 | 19.76 | 59.7 | grid 太小 |
| gemv_q4_0 | gate_up 6144×1024 | 512 | 43.74 | **43.50** | 81.4 | host 选 16b |
| gemv_q4_0_16b | gate_up 6144×1024 | 192 | 44.69 | 44.49 | 79.5 | |
| gemv_q4_0 | down 1024×3072 | 256 | 25.49 | **25.40** | 69.7 | host 选它 |
| gemv_q4_0_16b | down 1024×3072 | 32 | 29.22 | 28.96 | 61.1 | grid 太小 |
| gemv_q4_0 | lm_head（Q4 假设）151936×1024 | 512 | 1455.60 | 1206.80 | 72.5 | 本模型不用 |
| gemv_q4_0_16b | lm_head（Q4 假设）151936×1024 | 512 | 1342.13 | 1244.00 | 70.3 | |
| gemv_q8_0 | lm_head（实际，Q8 tied）151936×1024 | 512 | 2354.67 | 2098.49 | 78.8 | 165.31 MB |

isolated 下 16b 只在 qkv 上明显更快（30.6 vs 35.9，−15%）；o/down 因为 16b 只有 32 个 tg 反而慢
12–14%；gate_up 两者持平（~80 GB/s）。注意 isolated 里 Q4 的单字节时间约为 Q8 的 2 倍
（Q4 o 17.47 µs/1.18 MB vs Q8 o 18.36 µs/2.23 MB，PROFILE2），即**解包有真实的算力代价**，
只是链内 DRAM 受限时被掩盖。

## 4. gemv_q4_0 链内（28 层冷读链，每 dispatch µs）

| kernel | 投影 | 8b min | 16b min | 16b/8b（paired med） | host 选择 | 判定 |
|---|---|---:|---:|---:|---|---|
| gemv_q4_0 / _16b | qkv 4096×1024 | 34.12 | 35.00 | 1.03 | 16b | 8b 略好（±3%） |
| gemv_q4_0 / _16b | o 1024×2048 | 19.15 | 21.50 | **1.13** | 8b | 8b 好 13% |
| gemv_q4_0 / _16b | gate_up 6144×1024 | 60.07 | 57.72 | 0.99 | 16b | 平手 |
| gemv_q4_0 / _16b | down 1024×3072 | 32.15 | 36.37 | **1.06** | 8b | 8b 好 6% |
| gemv_q4_0 / _16b | lm_head（Q4 假设）151936×1024 | 1170.15 | 1102.41 | 0.96 | — | 16b 好 4% |
| gemv_q8_0 | lm_head（实际 Q8 tied）151936×1024 | 2274.57 | — | — | — | 72.7 GB/s |

（同一形状在四次完整运行里的 min 离散度：qkv 33.6–35.9、o 19.2–19.7、gate_up 57.7–66.8、
down 31.0–33.7、lm_head Q8 2053–2333 µs。）

**同链 Q8 对照**（同一个 112 dispatch 冷读链、同一个 cb；两次运行取区间）：

| 投影 | Q8 min µs | Q8 GB/s | Q4 min µs | Q8/Q4 | 字节比 |
|---|---:|---:|---:|---:|---:|
| qkv 4096×1024 | 71.4–75.4 | 59–63 | 35.0 | 2.04–2.10× | 1.89× |
| o 1024×2048 | 33.3–47.2 | 47–67 | 19.2 | 1.73–2.46× | 1.89× |
| gate_up 6144×1024 | 95.3–107.9 | 62–70 | 57.7 | 1.65× | 1.89× |
| down 1024×3072 | 42.6–50.0 | 67–79 | 32.2 | 1.32–1.61× | 1.89× |

Q4 的链内等效带宽比 Q8 低 0–30%（qkv 反而更高：67.4 vs 59–63 GB/s；down 最低：55.0 vs 67–79）。
这就是解包在真实链里暴露出来的全部代价——比字节比 1.89× 换来的 1.6–2.0× 时间加速要小。

## 5. 非 gemv 内核（按当前 host 配置；µs）

| kernel | 参数 / grid | isolated min | 链内 min | 备注 |
|---|---|---:|---:|---|
| qk_norm_rope | pos=64, 24 × 32 | 1.75 | 1.71 | 28 次 = 48 µs |
| attn_decode_quantize | pos=64 (n=65), 16 × 128 | 10.38 | 21.11 | 28 次 = 591 µs |
| attn_decode_quantize | pos=256 (n=257), 16 × 128 | 37.46 | — | |
| attn_decode_quantize | pos=512 (n=513), 16 × 128 | 86.03 | 122.45 | 28 次 = 3,429 µs |
| rmsnorm_quantize | n=1024, 1 × 256 | 2.81 | 2.91 | 1 次（layer 0） |
| silu_mul_quantize | K=3072, 96 × 32 | 1.36 | 1.15 | 28 次 = 32 µs |
| residual_rmsnorm_quantize_128 | n=1024, 1 × 128 | 4.55 | 3.84 | 56 次 = 215 µs（median 7.07，噪声大） |
| argmax_f32 | n=151936, 1 × 1024 | 17.36 | 18.06 | 1 次 |

这些内核与 Q8 路径完全相同，数字与 PROFILE2.md 一致（同一 `kernels.msl` 版本）。

## 6. 每 token 分解与闭合（链内 min，host 当前 8b/16b 选择）

| 部分 | 每 dispatch µs | 次数 | 每 token µs | 占比 | 等效 GB/s |
|---|---:|---:|---:|---:|---:|
| gemv_q4_0_16b qkv 4096×1024 | 35.00 | 28 | 980 | 13.6% | 67.4 |
| gemv_q4_0 o 1024×2048 | 19.15 | 28 | 536 | 7.4% | 61.6 |
| gemv_q4_0_16b gate_up 6144×1024 | 57.72 | 28 | 1616 | 22.4% | 61.3 |
| gemv_q4_0 down 1024×3072 | 32.15 | 28 | 900 | 12.5% | 55.0 |
| gemv_q8_0 lm_head 151936×1024（Q8 tied） | 2274.57 | 1 | 2275 | 31.5% | 72.7 |
| qk_norm_rope | 1.71 | 28 | 48 | 0.7% | |
| attn_decode_quantize pos=64 | 21.11 | 28 | 591 | 8.2% | |
| silu_mul_quantize | 1.15 | 28 | 32 | 0.4% | |
| residual_rmsnorm_quantize_128 | 3.84 | 56 | 215 | 3.0% | |
| rmsnorm_quantize（layer 0） | 2.91 | 1 | 3 | 0.0% | |
| argmax_f32 | 18.06 | 1 | 18 | 0.3% | |
| **合计（逐项）** | | **255** | **7215** | 100% | |

- gemv 小计 6307 µs（65.5 GB/s 等效），非 gemv 小计 907 µs（13%）。
- 四次完整运行的逐项合计：7001 / 7187 / 7215 / 7355 µs（±5%）；gemv 小计 6096–6603 µs。

**完整链闭合**（同一 `transformer_forward` 顺序，255 dispatch）：

| 链 | min µs | median µs | 说明 |
|---|---:|---:|---|
| Q4 decode 全链 pos=64（host 选择） | 7052 | 8780 | 逐项和 7215，差 −2.3% |
| Q4 decode 全链 pos=512（host 选择） | 10914 | 11658 | 长上下文 +3.9 ms（attention） |
| Q4 decode gemv-only pos=64（113 dispatch） | 5534 | 6936 | 78% |
| Q4 decode 非 gemv pos=64（142 dispatch） | 798 | 974 | 11% |
| Q4 decode 全链 pos=64 · 全 8b | 6627 | 7625 | paired 0.872× host |
| Q4 decode 全链 pos=64 · 全 16b | 7307 | 8718 | paired 1.006× host |
| Q4 decode 全链 pos=64 · 持续（4 tok/cb） | 8833 | 9528 | **持续时钟 8.8–9.5 ms/token** |

端到端对照：e2e 10.9 ms/token（n=128）− 持续 GPU 链 8.8–9.5 ms = **CPU 侧 1.4–2.1 ms/token**
（embed 反量化、rope cos/sin、255 次 encode、cb commit+wait），与 Q8 的「13.4 ms 链 + 1.5 ms
CPU = 14.9 ms e2e」同构。

## 7. 8b vs 16b 阈值（实测）

host.S `k_gemv_q4`：`rows >= 4096 → gemv_q4_0_16b`（grid `ceil(rows/32)`，上限 512），
否则 `gemv_q4_0`（grid `ceil(rows/4)`，上限 512；注意 8b 每个 tg 实际覆盖 16 行，
所以 3/4 的 tg 是空转退出）。`16b/8b` 是交替配对采样的 per-round 比值中位数（<1 表示 16b 快）。

**A. K=1024，28 层冷读链（µs/dispatch）**

| rows | 8b min | 16b min | 16b/8b | 更优 |
|---:|---:|---:|---:|---|
| 256 | 4.86 | 5.53 | 1.19 | 8b |
| 512 | 6.87 | 7.47 | 1.26 | 8b |
| 1024 | 10.57 | 11.62 | 1.11 | 8b |
| 2048 | 17.96 | 18.77 | 1.04 | 8b |
| 4096 | 34.51 | 34.54 | 1.02 | 平手 |
| 6144 | 55.79 | 57.33 | 0.97 | 平手 |

**B. 大 rows（lm_head 缓冲，同 cb 连发 4 次；µs/dispatch）**

| rows | 8b min | 16b min | 16b/8b | GB/s（8b / 16b） |
|---:|---:|---:|---:|---|
| 8192 | 57.64 | 57.98 | 1.00 | 81.9 / 81.4 |
| 16384 | 117.98 | 120.53 | 1.02 | 80.0 / 78.3 |
| 32768 | 236.53 | 232.16 | 0.98 | 79.8 / 81.3 |
| 65536 | 493.29 | 472.31 | 1.02 | 76.5 / 79.9 |
| 151936 | 1250.34 | 1150.15 | 0.98 | 70.0 / 76.1 |

**C. grid 实验**：把 8b 的 grid 从 host 的 `ceil(rows/4)` 改成实际需要的 `ceil(rows/16)`
（qkv 512→256、o 256→64、gate_up 512→384、down 256→64）后，**没有任何可测差异**
（中位数：39.87 vs 38.93、22.11 vs 22.99、72.45 vs 72.21、35.75 vs 35.38 µs）——
空转 tg 立即退出，不占带宽。

**结论与建议阈值**

1. **0.6B 的四个层投影（rows 1024 / 4096 / 6144）全部用 8b 至少不差**：
   rows=1024（o、down）8b 好 6–13%；rows=4096（qkv）和 6144（gate_up）两种是 ±3% 的平手；
   16b 的唯一明确优势在 `rows ≥ 32768`（0.98，噪声内）和 isolated/SLC 驻留的 qkv（−15%）。
2. 因此建议阈值：**`rows >= 32768 → 16b，否则 8b`**（或直接保持现状也无害：对 0.6B 只影响
   qkv/gate_up，且实测为平手）。若改，只需改 `k_gemv_q4` 的 `cmp x4, #4096` 这一条比较。
3. 链级实测支持 8b：全 8b 链比当前 host 混合快 5–13%（paired 中位数 0.872 / 0.905 / 0.952，
   三次独立运行），全 16b 链与 host 持平或略慢（1.006 / 1.000 / 1.015）。单投影层面 qkv/gate_up
   的平手解释不了全部差额，建议改动后用 `prof_q4.py` 的「全 8b 链 vs host 链」paired 比值做 A/B 确认。
4. 16b 在 rows=1024 时只有 32 个 threadgroup（10 个 GPU core 上严重欠饱和），这是它慢的主因；
   若将来要保留 16b 用于小 rows，需要把每 tg 行数从 32 降下来（内核改动，不在本次范围）。

## 8. 剩余空间（按收益排序）

**① gemv 带宽效率：理论 1.27 ms/token（约 12% e2e）**

实测流式上限 80–84 GB/s（§7-B，Q4 两种内核都能打满）；按 82 GB/s，413.03 MB 只需 5037 µs，
当前 gemv 6307 µs。逐投影的差额（按 82 GB/s 计）：

| 投影 | 当前 µs | 82 GB/s 下限 | 可省 µs/token |
|---|---:|---:|---:|
| gate_up 6144×1024 ×28 | 1616 | 1209 | **407** |
| down 1024×3072 ×28 | 900 | 605 | 295 |
| lm_head Q8 ×1 | 2275 | 2016 | 259 |
| qkv 4096×1024 ×28 | 980 | 805 | 175 |
| o 1024×2048 ×28 | 536 | 403 | 133 |
| **合计** | **6307** | **5037** | **1269** |

gate_up 和 down 是最大单点（链内 61.3 / 55.0 GB/s，最低；Q8 基线里 gate_up 同样最差，62–70 GB/s）。
gate_up 与 qkv 字节相同、只多 1.5× 行数，却多花 1.65× 时间。候选方向（需实验确认）：
提高每 dispatch 的在途 load 数 / 占用率（16b 在 gate_up 只有 192 个 tg，8b 384 个但仍是平手，
说明不是 tg 数量本身）、把 K 循环再展开、或让 16b 的每 tg 行数可配（如 16 行/tg → 384 tg）。

**② lm_head 换成 Q4_0（可选，需精度许可）：省 ~1.1 ms/token**

本文件的 embed/lm_head 是 Q8_0（`q4_embed=False`，165.31 MB）。若导出时用 `--embed-quant q4_0`
（tied 模型允许，flags 加 Q4_EMBED、mask bit7），lm_head 变 87.52 MB：实测 Q4 lm_head
**1102–1170 µs**（vs Q8 2275 µs），**省 1.1–1.17 ms/token**，e2e 10.9 → ~9.8 ms。
这是 Q4 decode 剩余空间里最大且最确定的一块，代价是 logits 精度（embed 行 Q4_0）。

**③ 长上下文 attention：pos=512 时 3.43 ms（28 × 122.45 µs）**

pos=64 时 0.59 ms，pos=512 时 3.43 ms；全链 pos 64→512 从 7.05 涨到 10.91 ms。PROFILE2.md
的「按 key 区间切 tg / 加宽展开」建议仍然适用，且它现在占长上下文 token 的 31%。

**④ residual_rmsnorm_quantize_128：56 次 × 3.84–7.07 µs = 0.22–0.40 ms（3–5%）**

仍用 128 线程、norm+quantize 只跑 32 线程；PROFILE2.md 的 256 线程方案未落地，可省 0.15–0.3 ms。

**⑤ 非 GPU 部分：~1.4–2.1 ms/token（13–19%）**

e2e 10.9 ms − 持续 GPU 链 8.8–9.5 ms。主要是 255 次 encode、embed 反量化、rope cos/sin
与 cb commit+wait；与 gemv 带宽同等量级，值得单独剖析（CPU 侧 profile）。

**不是目标**：dispatch+barrier（254 × ~0.52 µs ≈ 132 µs，~2%）、qk_norm_rope + silu_mul_quantize
（80 µs）、argmax（18 µs）、rmsnorm_quantize（3 µs）。

## 9. 复现与注意事项

```sh
cd 01-qwen3-inference/arm64/metal
python3 prof_q4.py            # 全量，约 60–90 s
python3 prof_q4.py --quick    # 5 samples / 8 reps，约 15 s
```

`prof_q4.py` 只读 `kernels.msl`、`test_kernels.py` 与 `/tmp/qwen3-0.6b/model-q4.asmbin` 的
128 B 头，不写任何文件；输出直接是 Markdown 表格。表头会打印 `kernels.msl` 的 sha256 前缀与
mtime，便于对照内核版本。

注意事项：
- 机器与其他 Worker 共享，绝对值有 ±5–10% 的漂移，所以 8b/16b 的判断一律用**交替配对
  采样 + per-round 比值中位数**，不要用单次 min 直接比较。
- 链内（112 dispatch / cb，4–8 ms）与完整链（255 dispatch）都在 boost 时钟；真实 token
  跑在持续时钟上（4 tok/cb，8.8–9.5 ms），加总分解请用链内数字，跨口径比较请用完整链。
- header 的 `max_seq` 是 4096，但剖析按 1024 建模（PROFILE2.md / 任务形状）；host 运行时实际
  取 `min(header, prompt+gen)`，n=128 时约 130。pos=64/512 的 attn 时间在 max_seq=1024 与 4096
  下相差 <2%。
- 本模型 `q4_mask=0x7F` 覆盖 q/k/v/o/gate/up/down 全部层投影，但 **lm_head / embed 是 Q8_0**；
  文中的「lm_head（Q4 假设）」一列只用于评估换成 Q4 embed 的收益，不参与分解合计。
