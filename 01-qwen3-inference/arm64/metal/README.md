# Apple M4 Metal 后端

在 Apple Silicon（M4）上通过 macOS 用户态 Metal 跑 Qwen3 推理：纯 arm64 汇编宿主
（`host.S`）调 Metal，MSL 内核（`kernels.msl`）替换 arm64 CPU 引擎的
`transformer_forward`（decode）与 `metal_prefill`（4-token 批量 prefill）。
MSL 在运行时由 `newLibraryWithSource:` 编译——只装 Xcode Command Line Tools、
没有 `xcrun metal` 也能跑，整个后端不需要一行 C/C++。

## 现状 / 特性

- **量化**：支持 Q8_0（asmbin v1/v2）、Q4_0（asmbin v4，含 Q4 embed / tied
  lm_head，按 header 的 `q4_mask` 逐投影混合）与 **Q4_K**（asmbin v4 + flag 32，
  层投影用 Q4_K、tied embed/lm_head 仍 Q4_0；逐位复刻 arm64 CPU `matmul_q4_k`
  的 F/G 双累加器顺序）。Q5_K / Q6_K / IQ4_XS 未做。
- **decode**：每 token 一个 command buffer，**255 dispatch / 254 barrier**；
  一次 `cb_begin` → 全部层 + final norm + lm_head + argmax → `cb_wait`。
- **prefill**：固定 4-token 批量（`metal_prefill`），每 chunk 一个 command
  buffer，**253 dispatch / 253 barrier**；`main.S`（`.ifdef METAL`）对 prompt 的
  每 4 个非末尾 token 分块，最后一个 token 仍走单 token 路径产生 logits。
- **文本模式**：`text.S` 与带 `-defsym,TEXT=1` 的 `main.S` 已编入 metal 构建，
  CLI 同时支持 `--tokens ID,... --print-tokens` 与 `-p "text" [--raw] -n N`。
- **零拷贝**：模型 mmap 与 CPU arena 用 `newBufferWithBytesNoCopy` 直接包成
  MTLBuffer（统一内存，无 DMA、无拷贝），内核用显式字节偏移寻址。
- **逐位一致**：复刻 CPU 累加顺序与舍入（`#pragma clang fp reassociate(off)`
  / `contract(off)`、`tree32`、`precise::divide` / `precise::sqrt`、同序 FMA、
  同 `fast_expf` 多项式、同量化阈值分支），token ID / logits 与 CPU 构建一致。
- **GPU argmax**：`argmax_f32` 1024 线程两层归约（旧文档「CPU argmax」已过时）。
- **调试**：`METAL_DEBUG=1` 时逐阶段向 stderr dump 16 字节原始 float，可与 CPU
  逐位比对。
- **设备选择 / 内存预算**：`METAL_DEVICE=<n>` 从 `MTLCopyAllDevices` 取第 n 个设备
  （越界或未设则用系统默认）；`metal_init` 会把 model+arena+batch 缓冲总大小与
  `recommendedMaxWorkingSetSize` 比较，超出时向 stderr 打 warning。

## 文件清单

| 文件 | 职责 |
|---|---|
| `host.S` | Metal 版 `transformer_forward`（decode）、`metal_prefill`（4-token 批量）、`metal_init`（设备/队列/运行时编译 MSL/30 个 pipeline/buffer 表）、`cb_begin`/`cb_wait`/`barrier`、`encode_dispatch`、各内核包装（`k_gemv`、`k_proj`、`k_attn`、`k_rrq`、`k_smq`、`k_gemv_x4`、`k_rqb`、`k_attnb_b`、`k_argmax`…）与 `metal_argmax`。 |
| `hello.S` | M1 独立宿主骨架：只用 ObjC runtime + Metal 跑 `hello` 内核，stdout 输出 32 个原始 float。 |
| `kernels.msl` | 全部 MSL 内核源码，汇编时以 `.incbin` 嵌入二进制。 |
| `Makefile` | 构建 `build/metal-hello` / `build/asm-llm-metal` / `build/test_logits`，以及 `smoke` / `test-kernels` / `parity` / `logits` 目标。 |
| `test_metal.py` | `make smoke`：检查 `metal-hello` 的 32 个输出。 |
| `test_kernels.py` | `make test-kernels`：ctypes 驱动 Metal，逐内核与 NumPy 参考对比（bit-exact、字节偏移回归、批量内核、Q4 内核）。 |
| `bench_real.py`、`prof2.py`、`prof_q4.py` | 实测/剖析脚本（见「文档索引」）。 |
| `kernels_*_proto.msl`、`test_*_proto.py`、`PROFILE*.md` | 历史原型与剖析快照，**不是 API**。 |

构建依赖：`shared/arm64/`（`math.S`、`matmul.S`、`attention.S`、`transformer.S`、
`main.S`、`text.S`、`q4.S`…）与 `constants.inc`；`-framework Metal -lobjc -lSystem`。

## 构建与运行

```sh
cd 01-qwen3-inference/arm64/metal
make                 # build/metal-hello（M1）与 build/asm-llm-metal（引擎）
make smoke           # M1 hello 内核校验（32/32）
make test-kernels    # 逐内核单元测试（含 Q4）
make parity          # Qwen3 合成模型 token parity（test_parity.py --smoke）
make logits          # build/test_logits：prefill logits 逐位对比
```

从 arm64 目录委派也可：

```sh
make -C 01-qwen3-inference/arm64 -f Makefile.macos METAL=1 smoke
```

同一个 `asm-llm-metal` 同时跑 Q8_0 v1/v2 与 Q4_0 v4（`host.o`/`transformer.o`/
`q4.o` 都带 `-defsym,Q4=1`，按模型 header 的 `q4_mask` 与 `Q4_EMBED` 分派）：

```sh
# 模型放在仓库根的 models/（已 gitignore），从 metal/ 目录用相对路径访问
# 0.6B（fp16 scale）：Q8_0 / Q4e（Q4 embed+lm_head）/ Q4_Ke（Q4_K 层 + Q4 embed）
MODELS=../../../models
M=$MODELS/qwen3-0.6b/model.asmbin
build/asm-llm-metal -m $M --tokens 9707 -n 128 --print-tokens
build/asm-llm-metal -m $MODELS/qwen3-0.6b/model-q4e.asmbin --tokens 9707 -n 128 --print-tokens
build/asm-llm-metal -m $MODELS/qwen3-0.6b/model-q4ke.asmbin --tokens 9707 -n 128 --print-tokens
# 1.7B（28 层，Q4_K + Q4 embed，978 MB）
build/asm-llm-metal -m $MODELS/qwen3-1.7b/model-q4ke.asmbin --tokens 9707 -n 64 --print-tokens

# 采样：--temperature T --top-k K --top-p P --seed S（默认贪心；--temperature 0 即贪心）
build/asm-llm-metal -m $M --tokens 9707 -n 64 --print-tokens --temperature 0.7 --top-k 20 --top-p 0.9 --seed 123
# TEXT 模式（-p 走 Qwen3 单 user turn + 空 thinking；--raw 为续写）
build/asm-llm-metal -m $M -p "用一句话解释 Metal。" -n 64
build/asm-llm-metal -m $M -p "The capital of France is" --raw -n 16

# 调试：逐阶段 dump 原始 float 到 stderr
METAL_DEBUG=1 build/asm-llm-metal -m $M --tokens 9707 -n 1 --print-tokens
```

导出 Q4 模型（可选 `--embed-quant q4_0` 得到 345 MB 的 Q4e）：

```sh
python3 scripts/export_weights.py --model-dir "$MODEL_DIR" --quant q4_0 --out model-q4.asmbin
```

## 内核清单

`host.S` 的 `pso_names` 共 28 个（`metal_init` 逐个 `newFunctionWithName:` +
`newComputePipelineStateWithFunction:error:`），`kernels.msl` 另有一个不建 pipeline
的 `hello`。所有内核的参数都是 `constant ulong &off` 字节偏移 + `setBytes`
传标量，buffer 由 host 整块绑定。

### 线性投影（decode，单 token）

| 内核 | 何时用 | 要点 |
|---|---|---|
| `gemv_q8_0` | Q8_0 / Q8 lm_head / Q8 embed 投影 | w8：8 字节 `int2` 加载，16 lane/行（2 行/simdgroup，8 行/128 线程 tg），grid-stride，`tree32` 归约，逐位复刻 CPU `matmul_q8_0`（fp16 scale 第 14 位取 `half`）。 |
| `gemv_q4_0` | Q4_0 投影，`rows < 32768` | w8 字节加载，4 lane/行（16 行/tg），fp16 scale，`dot` 顺序同 CPU `matmul_q4_0`。 |
| `gemv_q4_0_16b` | Q4_0 投影，`rows ≥ 32768` | 16 字节 `uint4` 加载，2 lane/行（32 行/tg）；0.6B 的所有层投影不触发（见下）。 |
| `gemv_q4_k` | Q4_K 层投影（`CTX_Q4_TYPE==2` 且 mask 位 ≠ 7） | 8 lane/行（16 行/tg），16 字节加载，x 码预转 float 放 16 KB threadgroup 共享缓存（K≤4096，否则设备回退）；F/G 双累加器顺序同 CPU `matmul_q4_k`。 |

### 线性投影（prefill，4 token 共用一次权重读取）

| 内核 | 何时用 | 要点 |
|---|---|---|
| `gemv_q8_0_x4` | Q8_0，`rows < 4096`（o / down） | w8，8 行/tg，权重读一次算 4 个精确点积，`y[tok*y_stride+row]`。 |
| `gemv_q8_0_x4_16b` | Q8_0，`rows ≥ 4096`（qkv / gate_up） | 16 字节加载，32 行/tg。 |
| `gemv_q4_0_x4` | Q4_0，`rows > 2048` | 16 字节加载，32 行/tg。 |
| `gemv_q4_0_x4_w8` | Q4_0，`rows ≤ 2048` | w8，16 行/tg（grid 更大，避免欠饱和）。 |
| `gemv_q4_k_x4` | Q4_K 层投影 | 4 token 共享权重读，每 token F/G 累加器；threadgroup float x 缓存 K≤1024，否则设备回退；grid = ceil(rows/16)。 |

### Attention 与归一化

| 内核 | 用途 |
|---|---|
| `attn_decode` | 单 token GQA decode attention：复刻 CPU `attention.S` 的 `dot_f32` / softmax / `saxpy_f32`；128 线程/tg（4 个 simdgroup 切分 key 维），每次迭代 4 个 key（t, t+4, t+8, t+12）重叠加载。 |
| `attn_decode_quantize` | 融合 attention + `attn_out` 的 Q8_0 量化写进 `xq`（省一次 `quantize_q8_0`）；gqa 比例任意。 |
| `attn_decode_quantize_gqa2_t256` | `gqa_ratio == 2` 专用快路径：256 线程/tg，grid = `n_kv_heads`，一个 tg 同时处理 2 个 q head。0.6B（16/8）走它。 |
| `attn_decode_quantize_batch` | 4-token 批量 attention + 量化（按位置顺序展开，绝不读未来 KV）。 |
| `qk_norm_rope` | 融合 per-head Q/K RMSNorm + split-half RoPE + KV cache 写入；grid = `n_heads + n_kv_heads`（0.6B 为 24）× 32 线程。 |
| `qk_norm_rope_batch` | 批量版，grid = tokens × (n_heads + n_kv_heads)。 |
| `rmsnorm_quantize` | 融合 RMSNorm + `quantize_x_q8_0`（单行，n 为 32 的倍数）；256 线程（8 simdgroup，按 block 交错，phase 1 冗余算 inv 免 barrier）。 |
| `rmsnorm_quantize_rows` | 批量版，每行一个 256 线程 tg。 |
| `residual_rmsnorm_quantize_128` | 融合 `vec_add + rmsnorm_quantize`（decode 的残差 + 下一层 in-norm），512 线程启动，逐位等同两者串联。 |
| `residual_rmsnorm_quantize_rows` | 批量版（4 行，256 线程）。 |
| `rmsnorm`、`rope_apply`、`kv_store` | 早期非融合版本，仍建 pipeline，当前 decode/prefill 路径不调用。 |

### MLP / 量化 / 杂项

| 内核 | 用途 |
|---|---|
| `silu_mul` | SwiGLU `silu(g)*up`，`fast_expf` 与 CPU 同多项式。 |
| `silu_mul_quantize` | 融合 `silu_mul + quantize_q8_0`（decode，96 tg × 32 线程）。 |
| `silu_mul_quantize_batch` | 4-token 批量版（384 tg × 32 线程）。 |
| `silu_mul_batch` | 批量版 `silu_mul`（非量化），保留但 prefill 走 `silu_mul_quantize_batch`。 |
| `quantize_q8_0` | CPU `quantize_x_q8_0` 逐位复刻；`precise::divide` + `amax < 2^-120` 阈值分支，保证与 CPU 同舍入。 |
| `quantize_q8_0_batch` | 批量版：grid = tokens × (K/32) blocks。 |
| `vec_add` | 残差加 `dst[i] += src[i]`（prefill 最后一层用）。 |
| `argmax_f32` | GPU argmax：1024 线程 strided 扫描 → simdgroup 归约 → simdgroup 0 合并 32 个候选；严格 `>`、升序索引、NaN 不赢，语义同 CPU `argmax_f32`。 |
| `hello` | M1 smoke：`out[i] = i*3 + 1`，不建 pipeline。 |

## 一次 decode 的流程（Q8 路径，255 dispatch）

1. `main.S` 解析 argv，`transformer.S` 的 CPU loader 建好 `g_ctx`。
2. `metal_init`（首次 forward 懒初始化）：`MTLCreateSystemDefaultDevice` →
   `newCommandQueue` → `newLibraryWithSource:`（`.incbin` 嵌入的 MSL）→ 28 个
   pipeline → `newBufferWithBytesNoCopy` 包住模型 mmap 与 arena（长度按 16 KB
   向上取整）+ 若干 `newBufferWithLength:options:`（aux 8 KB、4-token batch
   缓冲、batch attention scratch）。
3. `transformer_forward`：CPU 做 embed 行反量化（`dequant_row_q8_0` /
   `dequant_row_q4_0`，Q4 看 `q4_mask` bit7）与 RoPE cos/sin，然后 `cb_begin`：
   - `rmsnorm_quantize`（layer 0 in-norm，1 × 256）
   - 每层 9 个 dispatch：qkv `gemv`（`k_proj` bit0）→ `qk_norm_rope` →
     `attn_decode_quantize*` → o `gemv`（bit3）→ `residual_rmsnorm_quantize_128`
     → gate/up `gemv`（bit4）→ `silu_mul_quantize` → down `gemv`（bit6）→
     `residual_rmsnorm_quantize_128`（下一层 in-norm，最后一层推迟）
   - final：`residual_rmsnorm_quantize_128`（final norm）→ lm_head `gemv`（bit7）
     → `argmax_f32`
   - 每步后 `barrier`（`memoryBarrierWithScope(MTLBarrierScopeBuffers)`），
     最后 `cb_wait`（检查 `MTLCommandBuffer.status == 4`）。
4. CPU 只读 `metal_argmax` 的 `aux[0]` 索引；`logits=0` 的 prefill 步只做最后
   残差（`vec_add`）不跑 head。

prefill（`metal_prefill`）同一结构但全部走 batch 内核：layer 0
`rmsnorm_quantize_rows` → 每层 `gemv_*_x4`(qkv) → `qk_norm_rope_batch` →
`attn_decode_quantize_batch` → `gemv_*_x4`(o) → `residual_rmsnorm_quantize_rows`
→ `gemv_*_x4`(gate_up) → `silu_mul_quantize_batch` → `gemv_*_x4`(down) →
`residual_rmsnorm_quantize_rows`，最后一层 `vec_add`。

## 性能（Qwen3-0.6B，Apple M4 10 核 GPU，2026-12-23）

模型形状：28 层，dim=1024，hidden=3072，vocab=151936，GQA 16/8，head_dim=128。

| 模型 | 文件大小 | 权重流量/token | decode n=128 | prefill 128 | prefill 384 |
|---|---:|---:|---|---|---|
| Q8_0（fp16 scale） | 643 MB | 633.2 MB | **~67–89 tok/s**（11.3–14.9 ms/tok） | ~0.55–0.64 s | ~1.37–1.70 s |
| Q4_0（`q4_mask=0x7F`，Q8 lm_head） | 423 MB | 413.0 MB | **~94–109 tok/s**（9.2–10.6 ms/tok） | ~0.51–0.60 s | ~1.42–1.70 s |
| Q4_0 + Q4e（Q4 embed/lm_head） | 345 MB | ~335.2 MB | **~107–125 tok/s**（8.0–9.3 ms/tok） | ~0.50 s | ~1.40 s |
| Q4_K（层 Q4_K，Q8 lm_head） | 423 MB | 413.0 MB | **~100–115 tok/s**（8.7–10 ms/tok） | ~0.52–0.58 s | ~1.47–1.60 s |
| Q4_K + Q4e（层 Q4_K，Q4 embed/lm_head） | 345 MB | ~335.2 MB | **~125–130 tok/s**（7.7–8.0 ms/tok） | ~0.52–0.57 s | ~1.47–1.50 s |
| CPU arm64 参考（Q8_0） | — | — | ~56 tok/s（55.7） | — | — |

### 更大模型（Q4_K 层 + Q4 embed/lm_head）

| 模型 | 层 / dim / hidden | 文件 | decode n=64 | prefill 128 | 说明 |
|---|---|---|---|---|---|
| Qwen3-1.7B Q4_K+Q4e | 28 / 2048 / 6144 | 978 MB | **~49 tok/s**（20.5 ms/tok） | ~1.58 s | token 与 CPU Q4 构建一致（1/32-token prompt）；权重 ~977 MB，@63 GB/s 下限 15.5 ms → 76% |
| Qwen3-4B Q4_K+Q4e | 36 / 2560 / 9728 | 2.27 GB | **~20 tok/s**（49.5 ms/tok） | ~4.59 s | token 与 CPU 一致（1/32-token prompt），logits 逐位一致（607744 B）；@63 GB/s 下限 36.1 ms → 73%；text 输出 `The capital of France is **Paris**.` |

**测量口径**：机器 GPU 时钟抖动大（同一 dispatch 在 1.5 ms 的 cb 里 52 µs、
7.8 ms 的 cb 里 71–76 µs，持续负载再降一档），所以端到端数字是「安静机、
3 次取 min」的最好值；同机有其他负载时中位数会低 10–30%。单内核收益必须用
**同进程配对微测**（`MTLCommandBuffer.GPUStartTime/GPUEndTime`，交替配对取
per-round 比值中位数），不要拿单次 min 比。prefill 的 384-token 包含 96 个
4-token chunk，没有单独测 Q4e 的 prefill。

### 带宽下限分析

decode 每 token 必须读完**全部**权重（不可复用），这是硬下限：

| 模型 | 流量 | @ 63 GB/s | 下限速率 | 实测 | 已达下限 |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 633.2 MB | 10.05 ms | 99.5 tok/s | 67 tok/s | ~67% |
| Q4_0 | 413.0 MB | 6.56 ms | 152 tok/s | 94 tok/s | ~62% |
| Q4e | ~335.2 MB | 5.32 ms | 188 tok/s | 107 tok/s | ~57% |
| Q4_K | 413.0 MB | 6.56 ms | 152 tok/s | 115 tok/s | ~76% |

- 633.2 MB = 28 × (qkv 4.46 + o 2.23 + gate_up 6.68 + down 3.34 MB = 16.71 MB)
  + lm_head 165.31 MB（tied embed，Q8）。
- 413.0 MB = 28 × 8.85 MB（Q4 投影）+ 165.31 MB（Q8 lm_head）。
- 335.2 MB = 28 × 8.85 MB + 87.5 MB（Q4 lm_head）。
- 63 GB/s 是 Q8 路径实测的持续流式带宽（§PROFILE2）；Q4 内核在大 rows 下实测
  能到 80–84 GB/s（PROFILE_Q4），因此 Q4 行的下限只是同口径对比。
- 缺口来源：① gemv 在层内小形状（o/down）上只到 55–67 GB/s；② 非 gemv 部分
  （attention 随 `pos` 线性增长：pos 64→512 全链 +3.9 ms/token）；③ CPU 侧每
  token 1.4–2.1 ms（embed 反量化、rope cos/sin、255 次 encode、commit+wait）。
- dispatch/barrier 本身不是瓶颈：254 × ~0.52 µs ≈ 132 µs（~1%）。

## 验证

| 命令 | 覆盖 |
|---|---|
| `make smoke` | `metal-hello` 32/32 输出（运行时编译 + 派发链路）。 |
| `make test-kernels` | 各内核与 NumPy 参考逐位/容差对比：`gemv_q8_0`（fp16/fp32 scale、多形状）、`gemv_q4_0` / `_16b` / `_x4` / `_x4_w8`、`gemv_q8_0_x4` / `_16b`、`attn_decode*`（含 gqa2）、`qk_norm_rope(_batch)`、`rmsnorm(_quantize*)`、`residual_rmsnorm_quantize*`、`silu_mul*`、`quantize_q8_0(_batch)`、`argmax_f32`、字节偏移回归。 |
| `make parity` | `test_parity.py --smoke`：合成模型 **7 prompts / 56 token IDs**，与记录的 x86-64 参考一致。 |
| `python3 01-qwen3-inference/arm64/test_q4.py --smoke 01-qwen3-inference/arm64/metal/build/asm-llm-metal` | Q4_0 合成模型（4 个小模型：全 Q4 / 混合 mask / Q4 embed / 含 Q8 投影）prefill logits 与 token ID。 |
| `make logits` | `build/test_logits`（`-defsym,DARWIN_TEST_LOGITS=1`）：prefill logits 与 CPU 逐位一致；tiny / Q4 模型 logits 逐位一致。 |
| `python3 01-qwen3-inference/arm64/test_q4k.py` | Q4_K 内核（`q4k.S` 的 `matmul_q4_k` / `dequant_row_q4_k`）72 例逐位一致（base + DOTPROD 构建）。 |
| `python3 01-qwen3-inference/arm64/test_sample.py` | `sample_token`：贪心 == argmax、243 次采样与 float32 参考一致、按 seed 确定且分布合理。 |
| 0.6B 实机 | 0.6B 的 Q8 / Q4 / Q4e / Q4_K 生成 token 与 CPU 构建一致（含 logits 逐位一致）；TEXT 模式 `-p` / `--raw` 输出与 CPU TEXT 构建（`make -C 01-qwen3-inference/arm64 -f Makefile.macos TEXT=1`）一致。 |

## 已知限制

- **K-quant 仅做了 Q4_K**：Q5_K / Q6_K / IQ4_XS 无内核（CPU arm64 引擎也不支持）。
  Q4_K 的层投影用 Q4_K、tied embed/lm_head 仍 Q4_0；`gemv_q4_k` 的共享缓存只在
  K≤4096 生效（更大 K 走设备加载回退）。
- **采样**：`--temperature/--top-k/--top-p/--seed`（`sample.S` 的 `sample_token`）：
  temperature 0 走原有 argmax；>0 时在 top-64 候选内做 softmax + top_k/top_p +
  xorshift64* 采样（候选上限 64，`--top-k 0` 表示不额外截断但仍限 64）。
- **单 buffer 上限约 9.5 GB**（`newBufferWithBytesNoCopy` 的长度限制），16 GB
  机器的建议工作集约 13.6 GB；更大的权重需要按张量切片或分段建 buffer（当前
  没有做）。
- **GQA2 快路径只对 `gqa_ratio == 2`**（`n_heads / n_kv_heads == 2`）；其他比例
  自动回退到通用的 `attn_decode_quantize`（128 线程/head）。
- **prefill chunk 固定 4**（x4 内核）；更大的 chunk 或 `simdgroup_matrix` GEMM
  tile 未实现。Q4 的 x4 在 0.6B 上是 compute-bound，换量化收益有限。
- **4-token batch 的 `bs_xq` stride 是编译期按 max(dim, hidden, q_dim) 算的
  对齐值**，所有 batch 内核必须用同一个 `bs_xq` 作 `xq_stride`（见
  `PORTING_APPLE_M4.md`）。
- **时钟抖动**：本机 GPU 频率随负载/温度漂移，绝对值只作「安静机 best」参考。
- **首次 forward 有运行时编译 MSL 的延迟**（百毫秒级），未用 `MTLBinaryArchive`
  持久化缓存。
- **host.S 的 grid 上限 512 threadgroup**（`csel ... #512`），超出部分内核自身
  grid-stride；放开上限在 Q8 decode 上反而更慢（PROFILE2 §5），不要盲目改。
- **Q4 8b/16b 阈值**：当前 `k_gemv_q4` 用 `rows ≥ 32768 → gemv_q4_0_16b`，否则
  8b；`gemv_q4_0_x4` 用 `rows > 2048 → 16b`，否则 `_w8`。这些阈值来自
  PROFILE_Q4 的实测，改比值前请重跑配对微测。
- **METAL_DEBUG** 的 dump 顺序是原文（final x、attn_out、gate、logits），不是
  每层逐层；需要逐层对比请配合 `prof2.py`/`prof_q4.py` 的 harness 或临时加
  `dbg`。
- **Linux 上不可构建**：Darwin Mach-O、`-framework Metal`、ObjC runtime 调用
  （`sel_registerName` / `objc_msgSend`）与 Darwin syscall 编号都是 macOS 专属。

## 文档索引

| 文件 | 内容 | 状态 |
|---|---|---|
| `README.md`（本文件） | 现状、构建/运行、内核清单、性能、验证、限制。 | 当前 |
| `../PORTING_APPLE_M4.md` | 移植笔记：架构、逐位一致要点、踩坑、调优路径与收益。 | 当前 |
| `PROFILE.md` | 最早的 decode 拆解（融合内核之前，Q8、CPU argmax 还在）。 | **历史** |
| `PROFILE2.md` | 当前 dispatch 结构（255/253）的 Q8 分项剖析、三口径说明、持续时钟效应。 | 剖析快照（2026-12-23） |
| `PROFILE_Q4.md` | Q4_0 decode 分项、8b/16b 阈值、lm_head Q4 化收益。 | 剖析快照（2026-12-23） |
| `prof2.py` / `prof_q4.py` / `bench_real.py` | 上述剖析与端到端计时的脚本。 | 工具 |
| `kernels_*_proto.msl`、`test_*_proto.py` | 优化过程中的单内核原型（gqa2、kvt、rqb、q4 等）。 | **历史，不要当 API** |
| `hello.S` | M1 独立 smoke 宿主。 | 当前 |

`PROFILE*.md` 里的数字对应各自快照时的 `kernels.msl` / `host.S`（文头有 sha256
前缀与 mtime），`host.S` 与 `kernels.msl` 此后仍在改；分项数字用来看结构与
优先级，不要拿去当当前性能承诺。
