# Metal decode 时间拆解（Qwen3-0.6B Q8_0, Apple M4）

模型：`models/qwen3-0.6b/model.asmbin`（仓库根 models/，已 gitignore；643,469,504 B；权重 633,233,408 B + ~10.2 MB 非权重），28 层，dim=1024，hidden=3072，vocab=151936，GQA 16/8，head_dim=128。
权重布局（按 kernel `gemv_q8_0` 与文件大小核对）：每行 = K 个 int8 + K/32 个 fp16 scale → 每行 `K + K/32*2` 字节 = **1.0625 B/权重**。
所有数字均为本机实测（ctypes 驱动 `kernels.msl`，`test_kernels.Metal`；e2e 为 `build/asm-llm-metal`），标注「估算」者为推算。

## 1. 每 token 权重读取量与理论下限

| 投影 | rows × K | 行字节 | 字节数 | ×28 层 |
|---|---|---|---|---|
| qkv（q+k+v 融合） | 4096 × 1024 | 1088 | 4.46 MB | 124.8 MB |
| o | 1024 × 2048 | 2176 | 2.23 MB | 62.4 MB |
| gate_up | 6144 × 1024 | 1088 | 6.68 MB | 187.2 MB |
| down | 1024 × 3072 | 3264 | 3.34 MB | 93.6 MB |
| lm_head（tied embed） | 151936 × 1024 | 1088 | 165.31 MB | 165.3 MB |

每 token 合计 **633.2 MB**（28×16.71 MB + 165.31 MB）。
按实测 GPU 流式读 ~63 GB/s：**理论下限 10.05 ms/token → 99.5 tok/s**（gemv 部分；权重不可复用，这是硬上限）。

## 2. 实测 gemv_q8_0 单次 dispatch（cap 512 threadgroups，与 host.S 一致）

测量方式：同一 command buffer 内连发 20 次同形状 gemv，`commit+wait` 总时长减 encode 时长再 /20（编码开销已扣除，中位数，12 次试验）；括号为另一次运行的范围，GPU 时钟有波动。

| 形状 | 字节 | in-stream 单次 | 有效带宽 |
|---|---|---|---|
| qkv 4096×1024 | 4.46 MB | 0.082–0.094 ms | 48–54 GB/s |
| o 1024×2048 | 2.23 MB | 0.035–0.051 ms | 44–64 GB/s |
| gate_up 6144×1024 | 6.68 MB | 0.112–0.152 ms | 44–60 GB/s |
| down 1024×3072 | 3.34 MB | 0.054–0.091 ms | 37–62 GB/s |
| lm_head 151936×1024 | 165.31 MB | 2.81–3.23 ms | 51–59 GB/s |

- 单次隔离调用（`tk.Metal.run`，含 commit+wait）：qkv 0.44、o 0.28、gate_up 0.36、down 0.29、lm_head 2.60 ms（中位数；空 cb commit+wait 实测 0.036 ms，单个 tiny dispatch 往返 0.18–0.33 ms 波动，故隔离值不可直接对比，仅作参考）。
- **整 token gemv 链**（28 层 × 4 + lm_head，单 cb，encode 已扣除）：**13.18 ms/token**（两次实测 13.18 / 13.26），等效 **48.0 GB/s** = 理论下限的 76%。
- 调度开销：同一 cb 内 tiny dispatch 边际成本 2.0–3.0 µs/个（实测 10/50 连发差分）；367 个 dispatch/token（28×13 + 3）→ 纯 dispatch 约 1.1 ms（估算）。

## 3. 非 gemv 部分（实测链式，单 cb，encode 已扣除）

28 层 × 9 个小内核 + final rq + argmax = 254 dispatch：**4.54 ms/token**（pos≈64）。
按 `~4.5µs × 254` 的纯 dispatch 估算只有 1.1 ms，实测远高，说明瓶颈是小内核自身延迟（grid 太小、占不满 GPU）：

| 内核 | 单次 GPU | 每 token 次数 | 小计 |
|---|---|---|---|
| rmsnorm_quantize (dim=1024, 1 tg×32 线程) | 30.0 µs | 29 | 0.87 ms |
| qk_norm_rope (24 tg×32 线程) | 36.3 µs | 28 | 1.02 ms |
| attn_decode (pos=64, 16 tg×128 线程) | 37.1 µs | 28 | 1.04 ms |
| quantize_q8_0 (k=2048) / vec_add (n=1024) / silu_mul (n=3072) | 4.3 / 4.3 / 6.5 µs | 56 / 56 / 28 | 0.66 ms |
| argmax_f32 (151936, 1 tg×128 线程) | 343 µs | 1 | 0.34 ms |

- 注意：**argmax 已在 GPU**（`k_argmax` 派发 `argmax_f32`，README 里「CPU argmax」已过时），但只用了 1 个 threadgroup，343 µs 比 NumPy CPU 还慢。参考实测：Python 纯循环扫 151936 floats 3.49 ms，`np.argmax` 0.055 ms。
- attn_decode 随 pos 线性变慢：pos=256 时 159 µs（28 层 → +3.4 ms/token），这是长生成掉速的来源。
- CPU 侧只剩 embed 行反量化 + rope cos/sin + 组 cb，量级 <0.1 ms（估算，未单独计时）。

## 4. 与端到端对比

实测 `build/asm-llm-metal -m model.asmbin --tokens 9707 -n N`（取 3 次最小值，subprocess 计时）：
n=8 → 0.235 s，n=64 → 1.143 s，n=192 → 3.554 s。
- 斜率 8→64：**16.2 ms/token（61.7 tok/s）**；64→192：**18.8 ms/token（53.1 tok/s）**；全程 8→192：18.0 ms/token（55.4 tok/s）。
- 模型闭合：gemv 13.18 + 非 gemv 4.54 = **17.72 ms → 56.4 tok/s**，与端到端 16–19 ms/token 一致；差异来自 pos 相关的 attention 增长（~0.6 µs/pos × 28 层 ≈ 18 µs/token/pos）。
- 缺口拆解（相对 10.05 ms 理论下限的 7.7 ms）：gemv 低效 **3.13 ms** + 非 gemv **4.54 ms**；gemv 中 lm_head（165 MB，26% 流量）已到 51–59 GB/s，剩余差距主要在 28 层的小形状（o/down 只有 37–44 GB/s）与固定开销。

## 5. 后续优化 top-3（按预期收益）

1. **把 gemv 推到 63 GB/s 流式上限（预期省 2–3 ms，56 → ~68–72 tok/s）**：整链 48 GB/s vs 单核峰值 59.7 GB/s。① 取消 host.S 的 512 threadgroup 上限（lm_head 实测 uncapped 3.305 vs capped 3.459 ms，约快 4%）；② 小形状（o/down，仅 256 tg）改用更大并行度（每 simdgroup 多行 / 共享 xq / int4 16B 读代替 4B 读），gate_up 已达 60 GB/s（≈95% 上限）说明内核本身能跑满。
2. **压缩非 gemv 的 4.54 ms（预期省 2–3 ms）**：① attn_decode 37 µs→159 µs（pos 64→256），只 16 个 tg，按 head 拆 key 维或每 head 多线程；② rmsnorm_quantize 单 32 线程 tg 处理 1024 元素（30 µs，29 次=0.87 ms）、qk_norm_rope 24×32 线程（36 µs×28=1.02 ms），扩线程数/float4 向量化或并入 gemv 前导。
3. **argmax_f32 并行化（省 ~0.3 ms，+~2%）**：343 µs 单 tg → 多 tg + 规约，或回 CPU NEON（参考 NumPy 55 µs）。顺带把 vec_add 融进 rmsnorm_quantize（已读 x 写 x），每层少 1 个 dispatch（28 个/token）。

**已到硬件上限**：单核峰值流式读 ~60 GB/s（gate_up）≈ 实测 63 GB/s 天花板；lm_head 51–59 GB/s ≈ 81–94%；权重总量 633 MB/token 决定了 10.05 ms / 99.5 tok/s 的绝对下限，当前 56 tok/s 已达该上限的 56%。
