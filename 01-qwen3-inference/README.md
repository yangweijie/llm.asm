# Phase 1: Qwen3-0.6B Inference in a 33 KB Pure x86-64 ELF

A complete inference engine for **Qwen/Qwen3-0.6B** written in **100% pure x86-64 NASM assembly** for Linux.

- **33,248 bytes** stripped static ELF executable (`FAST_Q8=1`, default: `.text` = 22,127 B, `.rodata` = 10,525 B, `.bss` = 631,872 B) or **26,680 bytes** (`FAST_Q8=0`, legacy FP32-activation mode).
- **Zero runtime dependencies:** no `gcc`, no `libc`, no `libm`, no dynamic linker, no `.so` files.
- **Full Qwen3 architecture:** GQA (`16Q / 8KV`, `head_dim = 128`), per-head QK-Norm (`RMSNorm` on Q and K before RoPE), split-half NeoX RoPE (`rope_theta = 1e6`), SwiGLU MLP, tied embeddings / LM head, persistent multi-turn KV-cache (`--chat`), greedy and temperature/top-p sampling.
- **Built-in BPE tokenizer in assembly:** Fibonacci-hashed open-addressing merge table (`524,288` slots, 100% token-exact match with HuggingFace `AutoTokenizer`), UTF-8 prompt encoding (English, Cyrillic, code, numbers), Qwen3 chat template (default no-think and `--think` reasoning mode), and raw `write()` streaming to stdout.
- **`FAST_Q8=1` INT8xINT8 AVX2 + F16C engine + zero-libc thread pool:** quantizes activations to Q8_0 once per matmul, runs a 1-row sequential 4-block (`128B`) `vpabsb`+`vpsignb`+`vpmaddubsw`+`vpmaddwd` kernel with monotonic next-row prefetch, auto-detects `.asmbin` v2 FP16 scales (`vcvtph2ps`) and legacy v1 FP32 scales, runs parallel GQA attention over a contiguous head-major KV-cache, and synchronizes workers via a hybrid spin-then-futex lock-free thread pool (`0%` idle CPU in `--chat`). **126.8 tok/s** peak decode (**20.7 tok/s** 1T) on AMD EPYC 7642, **+18% to +36% faster than `llama.cpp` CPU (`Q8_0`) across `1..40T`**, bit-exact across all thread counts.

---

## Prerequisites

- Linux x86-64 CPU with **AVX2 + FMA + F16C** (Intel Haswell / AMD Excavator or newer; no AVX-512 or VNNI required), or AVX + SSE4.1 only with `make inference AVX1=1` (Sandy / Ivy Bridge; see [AVX1 build](#avx1-build-for-sandy-bridge--ivy-bridge-avx11)), or any x86-64 CPU with `make inference SSE2=1` (see [SSE2 build](#sse2-build-for-any-x86-64-cpu-sse21)).
- Build tools:
  ```bash
  sudo apt install nasm binutils
  ```
- Offline weight export (one-time, Python only; never needed at runtime):
  ```bash
  pip install numpy huggingface_hub
  ```

---

## Import a GGUF offline (Q8_0, Q4_0, Q4_K, Q6_K)

Use the published [Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q8_0.gguf)
or a community K-quant such as Qwen3-0.6B-Q4_K_M.gguf, or another compatible local GGUF. The importer needs Python and NumPy. It reads the tokenizer from the GGUF, so you do not need safetensors, a separate tokenizer file, or network access during conversion.

```bash
python3 scripts/export_gguf_qwen3.py \
  --gguf models/Qwen3-0.6B-Q8_0.gguf \
  --out models/qwen3-0.6b-q8_0.asmbin
make inference
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --pretok -p "What is 17 * 23?" -n 32 -t 1
```

The importer accepts a single little endian GGUF v3 with dense Qwen3 tensors, F32 norms, full attention, unscaled RoPE, and the stock `gpt2` / `qwen2` byte BPE tokenizer. It detects the matrix types from the tensors. A tied embedding can be Q8_0 or Q4_0. If the file has a separate `output.weight`, both the embedding and the output must be Q8_0.

Each projection group (Q/K/V, attention output, gate/up, down) may be Q8_0, Q4_0, or a K-quant set (Q4_K with optional Q6_K). All matrices in a group must use a compatible type across all layers. Q4_0 rows need a multiple of 64 weights, Q4_K rows a multiple of 256. The importer repacks GGML blocks into `.asmbin` v4 rows: Q8_0/Q4_0 pairs without changing any codes or FP16 scales, Q4_K losslessly (the 128 qs bytes are kept, the 12 packed 6-bit scale bytes are re-encoded as the asm super-block header), setting `FLAG_Q4K`. A group containing Q6_K (llama.cpp Q4_K_M / Q4_K_S mixes) becomes Q4_K: the Q6_K tensors are decoded and requantized to Q4_K. A Q4_K or Q6_K `token_embd.weight` (and untied `output.weight`) is requantized to Q8_0, between the embedding and the output, because the engine has no Q6_K / Q4_K-embedding kernel yet. Run these models with `FAST_Q8=1` (the default).

Attention and KV head counts can be scalars or arrays with the same count in every layer. If `qwen3.rope.freq_base` is absent, the base defaults to 10,000 as in llama.cpp. Any declared EOT or EOM must use one of the engine's two stop tokens: `<|im_end|>` (151645) or `<|endoftext|>` (151643).

All-Q8_0 models still use `.asmbin` v2. The importer copies Q8_0 scales and signed weight bytes without requantizing and rejects the code `-128` because the engine supports `-127` through `127`. It copies F32 norms as is. The runtime uses its built-in Qwen3 chat template. Use `--pretok` for Qwen prompt splitting. The engine does not apply the GGUF chat template or text normalization.

The output context defaults to the smaller of 4,096 and the GGUF context length. Set `--max-seq-len N` to choose a different limit. The engine's `-c` flag sets the context for a run, up to the limit in the file.

The importer refuses merge tables that are full or require more than 128 probes to insert a merge. Invalid input and I/O errors exit with status 2 and leave an existing output file in place.

For an offline check with a synthetic GGUF, run `python3 scripts/test_export_gguf_qwen3.py`. Add `--engine build/asm-llm` to exercise the loader and tokenizer. `make export-check` runs both the GGUF and safetensors checks with the engine.

### Reproduce the CPU comparison

On Linux x86-64, use the [pinned Qwen3-0.6B Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf)
and convert it above with the default context. Extract the [llama.cpp b13093 Ubuntu x64 CPU archive](https://github.com/ggml-org/llama.cpp/releases/download/b13093/llama-b13093-bin-ubuntu-x64.tar.gz) and keep its shared libraries next to `llama-bench`. The archive SHA-256 is
`3fd8d1d38eb8e02025edbd4a9e4ce2f68ed35ea8436c1608e68212058abf53ff`.

```bash
scripts/bench_compare.sh --qwen3-q8 \
  --asm-bin build/asm-llm --llama-bench "$LLAMA_BENCH" \
  -m models/qwen3-0.6b-q8_0.asmbin -g models/Qwen3-0.6B-Q8_0.gguf \
  -p 34 -n 64 -t 1,2 -r 3 --out results/qwen3-q8 --report results/qwen3-q8/run.json
```

Append `--check-tools` to check the files, hashes, and executable paths without
running the benchmark. Use a new filename for each JSON report. It records the CPU, thread counts, the
[release build flags](https://github.com/ggml-org/llama.cpp/blob/6e782a1e679bc9dcc1d9ea65b0f97baa97666008/.github/workflows/release.yml#L222-L232),
the four input paths and SHA-256 hashes, the actual command arguments, and
timings for each accepted repetition. Prefill is recorded without a speedup
because the engines use different batch schedules. The decode column
starts from one seeded position in asm-llm and zero cached positions in
llama-bench; the table labels the residual difference. The JSON report requires
matching workloads and complete samples from both tools. Keep it with the
table and use the same CPU and thread counts when comparing runs.

On older CPUs, point `--asm-bin` at the matching `AVX1=1` or `SSE2=1`
build. Each binary handles its own CPU requirements. The harness exits with
an error if no thread count yields usable decode observations from both
engines. The Markdown fallback is unscored because it lacks thread metadata.

## Run Bonsai Q1_0 at short context

The [Bonsai 1.7B](https://huggingface.co/prism-ml/Bonsai-1.7B-gguf) and [Bonsai 8B](https://huggingface.co/prism-ml/Bonsai-8B-gguf) Q1_0 files use YaRN for long context. For a short context run, explicitly disable YaRN. The importer then limits the file context to the original training length and preserves the native 1-bit blocks, including the 8B model's separate output matrix.

```bash
python3 scripts/export_gguf_qwen3.py \
  --gguf models/Bonsai-1.7B-Q1_0.gguf --out models/bonsai-1.7b-q1.asmbin \
  --unscaled-rope --max-seq-len 128
make inference
./build/asm-llm -m models/bonsai-1.7b-q1.asmbin --raw --pretok -c 64 -p 'The capital of France is' -n 3 -t 1
```

Q1_0 needs the default Phase 1 Linux build with AVX2, FMA, F16C and `FAST_Q8=1`. The engine uses its own prompt handling. To compare with llama.cpp, use the same prompt and context and pass `--rope-scaling none --rope-freq-scale 1`.

The Q1_0 dot product follows the AVX2 Q8_0 accumulation order: it sums each 32-value dot product in integers before scaling and adding it. `python3 scripts/test_q1.py --base-bin /path/to/main/build/asm-llm` checks packed logits and greedy tokens against an equivalent Q8_0 model on a separate build of `main`.

## Step-by-Step Guide

### 1. Download `Qwen/Qwen3-0.6B`

Using the Hugging Face CLI (`hf` or `huggingface-cli`):

```bash
mkdir -p models
hf download Qwen/Qwen3-0.6B \
  config.json model.safetensors tokenizer.json \
  --local-dir models/qwen3-0.6b-bf16
```

*(If you have the older CLI installed, replace `hf download` with `huggingface-cli download`.)*

### 2. Export Weights to `.asmbin` (Q8_0)

Convert the BF16 safetensors and `tokenizer.json` into a single 64-byte aligned, directly `mmap()`-able `.asmbin` file:

```bash
# Compact v2 format with IEEE-754 FP16 block scales (default, 613.66 MiB - saves ~35.5 MiB/tok RAM bandwidth)
python3 scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q8_0.asmbin \
  --scale-dtype fp16

# Legacy v1 format with FP32 block scales (649.18 MiB)
python3 scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q8_0-fp32s.asmbin \
  --scale-dtype fp32
```

Both formats are auto-detected at load time (`model_init`) by `HDR_VERSION` / `HDR_FLAGS` in both `FAST_Q8=1` and `FAST_Q8=0` builds.

The exporter also reads sharded checkpoints (`model-0000N-of-0000M.safetensors`, with or without `model.safetensors.index.json`), such as `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B`: point `--model-dir` at the download. It quantizes a block of rows at a time, so peak RAM stays far below the checkpoint size, and it exports an untied `lm_head` (`Qwen3-8B`) as a separate Q8_0 matrix whose offset is stored at header byte 112 (0 for tied models). `make export-check` runs it on fabricated checkpoints (no real weights needed).

Q4_0 and Q4_K use `.asmbin` v4 (`HDR_FLAG_Q4_LAYERS`, optional `HDR_FLAG_Q4_EMBED` / `HDR_FLAG_Q4K`). Offset 112 is `HDR_OFF_LM_HEAD` (u64 offset of an untied Q8_0 lm_head, 0 = tied embeddings); the Q4 mask is a u32 at offset 120, and bytes 124..127 are reserved. v3 is reserved for Qwen3.5 hybrid and is rejected. The same kernel still loads v1/v2 Q8_0 files. Default Q4_K export uses the committed importance matrix when present, and still streams one row-block at a time:

```bash
# Q4_K (same row stride as Q4_0, 4.5 bits/weight; 0.6B is 404 MiB)
python3 scripts/export_weights.py   --model-dir models/qwen3-0.6b-bf16   --out models/qwen3-0.6b-q4_k.asmbin   --quant q4_k   --imatrix scripts/imatrix/qwen3-0.6b.npz

# Q4_0, optionally keep some projection groups as Q8_0 (`--q8-keep qkv,o`)
python3 scripts/export_weights.py   --model-dir models/qwen3-0.6b-bf16   --out models/qwen3-0.6b-q4_0.asmbin   --quant q4_0
```

`make test-q4` compares the Q4_0 / Q4_K matmul and dequant kernels against NumPy. `scripts/eval_quant.py` can dump per-position logits and score a Q4 file against a BF16 reference.

### 3. Build the Pure x86-64 Binary

From the repository root, choose the compile-time `FAST_Q8` mode (`FAST_Q8=1` is the default):

```bash
# Default fast path: INT8xINT8 AVX2+F16C matmul + parallel GQA attention + contiguous KV-cache (33,248 B)
make inference test-math FAST_Q8=1
make check

# Legacy reference path: exact Q8_0 x FP32 activations (18,296 B)
make inference test-math FAST_Q8=0
```

Expected ELF inspection output (`FAST_Q8=1`):

```text
-rwxr-xr-x 1 user user 29424 build/asm-llm
build/asm-llm: ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked, stripped
There is no dynamic section in this file.
```

### 4. Run Inference

```bash
# Default Qwen3 chat (direct no-think answer, greedy, 16 threads)
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin \
  -p "Explain how a CPU cache works in 3 concise sentences." -n 128 -t 16

# Interactive multi-turn chat preserving KV-cache across turns (/clear, /think, /nothink, /quit)
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16

# Enable Qwen3 <think> reasoning mode
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin \
  -p "What is 17 * 23?" -n 512 -t 16 --think

# Temperature + top-p sampling
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin \
  -p "Write a one-sentence motto for a systems programmer." \
  -n 64 -t 16 --temp 0.6 --topp 0.95 --seed 1337

# Russian / raw UTF-8 prompt and output
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin \
  -p "Объясни в двух предложениях, как работает стек вызовов в процессоре." -n 128 -t 16
```

Chat accepts up to 65,535 bytes per input line. It rejects a line containing
a NUL byte, a longer line, or a turn whose tokens exceed the context, and
keeps the previous conversation. A terminal may impose a smaller line limit.

> **Note: `<think>` blocks stay in chat history (known deviation, #12):**
> In `--chat`, the KV cache is append-only, so the prompt tokens of each
> assistant turn stay in the history of every later turn. In no-think mode
> that includes the empty `<think>\n\n</think>\n\n` block that the Qwen3
> template adds to the *current* generation prompt, and with `/think` it
> includes the full reasoning text of earlier turns. The official Qwen3
> chat template renders past assistant turns *without* the think block
> and strips reasoning from history, so the context here differs from
> the official format, and reasoning text also uses up the 2048-token
> context faster. This is a trade-off of the append-only KV-cache
> design, not an engine bug: the cached history is token-identical to
> a full recompute of the same tokens. Use `/clear` to start a fresh
> history when the context fills up.

**Tip - run the model from huge pages (#66):** Phase 2's speed edge over Phase 1 comes largely from its 2 MiB page mapping. On Linux you can get most of that back with no code change by putting the model file on a huge-page tmpfs and pinning the threads:

```bash
mount -t tmpfs -o huge=always,size=1g tmpfs /mnt/llmhuge
cp models/qwen3-0.6b-q8_0.asmbin /mnt/llmhuge/
taskset -c 0-15 ./build/asm-llm -m /mnt/llmhuge/qwen3-0.6b-q8_0.asmbin \
  -p "..." -n 128 -t 16
```

Reported in #66 on a Xeon Gold 5418Y (single-DIMM, memory-bandwidth bound): huge pages alone were worth ~6-9% at 4-16 threads, bringing Phase 1 within ~1% of the bare-metal OS on that machine. Results will vary with memory channels and NUMA layout; output was identical in every configuration.

---

## CLI Reference

| Flag | Default | Description |
|---|---:|---|
| `-m <path>` | *(required)* | Path to `.asmbin` weight file |
| `-p <text>` | built-in | User prompt (UTF-8). A prompt whose tokens do not fit in the 8192-token prompt buffer is refused with `error: prompt too long` and exit status 3; it used to be cut at byte 8192 without a message. `make long-prompt-check` tests prompts of more than 8192 bytes |
| `-n <int>` | `128` | Maximum generated tokens |
| `-t <int>` | `auto` | Worker thread count (`clone()` + `futex()` pool). Defaults to `min(32, max(1, avail_cpus - 1))` (leaving 1 headroom core on multi-core hosts), where `avail_cpus` is the `sched_getaffinity` count capped by the cgroup CPU quota (`cpu.max` or `cpu.cfs_quota_us`, e.g. `docker --cpus`), with adaptive spin-then-futex/`sched_yield` contention backoff (#9, #10, #38) |
| `-c <int>` | `2048` | KV-cache context length |
| `--chat` | off | Interactive multi-turn chat via raw Linux `read(0)`/`write(1)` syscalls; preserves KV-cache across turns, supports `/clear` (`/new`, `/reset`), `/think`, `/nothink`, `/quit` (`/exit`, Ctrl-D), and prints `ctx=X/2048` |
| `--think` | off | Enable Qwen3 `<think>...</think>` reasoning mode |
| `--raw` | off | Skip Qwen3 chat template, encode prompt bytes directly |
| `--tokens <csv>` | none | Feed comma-separated token IDs directly |
| `--temp <float>` | `0.0` | Sampling temperature (`0.0` = greedy argmax) |
| `--topp <float>` | `0.95` | Nucleus (top-p) sampling threshold |
| `--seed <uint>` | `42` | PRNG seed for sampling |
| `--dump-logits <path>` | none | Dump final prefill logits (`[vocab_size]` FP32) to file |
| `--no-batch` | off | Prefill token by token instead of batched prefill (chunks of 32 tokens, bit-identical logits) |
| `--print-tokens` | off | Print `PROMPT_TOKENS:` and `GEN_TOKENS:` CSV lines to stderr |
| `--pretok` | off | Cut the prompt into the pieces of the Qwen tokenizer's regex pre-tokenizer before BPE (`shared/pretok.asm`), so no merge crosses a piece and code, indentation, digits and contractions get the ids `AutoTokenizer` gives them. Off by default because it changes the token ids of such prompts; without it the tokenizer is unchanged. Linux engine only (not in the bare-metal OS); no NFC normalization. `make pretok-check` compares both modes with Hugging Face `tokenizers` |
| `-h`, `--help` | - | Print usage and exit |

---

## `.asmbin` Binary Format (v1/v2 Q8, v4 Q4 or Q1)

Designed for zero-copy `mmap()` with **64-byte alignment** for sections and tensor starts. Rows are packed without padding:

- **Header (128 bytes):** magic `"ASML"`, version `2` (FP16 scales, `HDR_FLAG_FP16_SCALES = 4`), `1` (legacy FP32 scales), or `4` (v2 plus the Q4 or Q1 layouts below). `HDR_OFF_LM_HEAD` at offset 112 points to the untied head: Q1_0 for Q1 models, Q8_0 otherwise; zero means tied. Offset 120 holds the per-projection Q4 mask. Version `3` is reserved for Qwen3.5 hybrid and is rejected by this engine. The header also contains dimensions, RMS epsilon, RoPE base, EOS token IDs, the hash table mask, flags, and 64-byte aligned section offsets.
- **Tokenizer section (~9.5 MiB):** `byte_to_tok[256]`, `tok_offsets[vocab_size+1]`, raw UTF-8 `tok_bytes` pool (`976,309` B), and a pre-built `524,288`-slot open-addressing merge table (`151,387` merges, load factor `0.289`, avg probe `1.20`).
- **Tied Embeddings / LM Head (`[151936, 1024]` Q8_0):** verified bit-identical in BF16 (`max_diff = 0.0`), stored once (`157.65 MiB` in v2 / `166.92 MiB` in v1).
- **28 Transformer Layers (`stride = 16,720,896 B` v2 / `17,703,936 B` v1):** 4 FP32 norm vectors (`input_layernorm`, `q_norm`, `k_norm`, `post_attention_layernorm`) followed by 7 per-row split Q8_0 matrices (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Contiguous layout allows fused QKV (`[4096, 1024]`) and gate+up (`[6144, 1024]`) matmuls in a single thread-pool barrier.
- **Per-row split Q8_0:** each row of `K` weights stores `[K int8 in -127..127][K/32 scales]`. For `K in {1024, 2048, 3072}`, row strides are `{1088, 2176, 3264}` B in v2 (`--scale-dtype fp16`) and `{1152, 2304, 3456}` B in v1 (`--scale-dtype fp32`), all exact multiples of 64 bytes.
- **Total size:** `643,469,504` bytes (`613.66 MiB`) in v2 (`680,718,528` B / `649.18 MiB` in v1) vs `1.40 GiB` BF16 safetensors. A full Q4_0 or Q4_K 0.6B file is `423,268,544` bytes (`404 MiB` as printed on the OS banner).
- **v4 Q4 row layout:** each Q4 projection row is `K/2 + K/16` bytes (packed nibbles plus fp16 scales). Q4_K uses the same stride with 256-weight super-blocks (`d`, `dmin`, 6-bit scales). The tied embedding / LM head stays Q8_0 unless `--embed-quant q4_0` (refused on an untied model; an untied lm_head is always Q8_0). This kernel still runs v1/v2 Q8_0 unchanged, and rejects v3 (reserved for Qwen3.5) and pre-v4 Q4 files that used version 3 with the mask at offset 112.
- **v4 Q1 row layout:** Set `HDR_FLAG_Q1 = 64` and the FP16 scale flag. The three Q4 flag bits and `HDR_Q4_MASK` must be zero. Every matrix (embedding, seven projections, and untied LM head if present) uses native GGML Q1_0 blocks: a little-endian FP16 scale `d` followed by 16 sign bytes. Bit `j`, LSB first, selects `+d` when set and `-d` when clear. The row is `(K / 128) * 18` bytes and `K` must be a multiple of 128. Layer starts and `layer_stride` must be 64-byte aligned. Tensor order, FP32 norms, and tokenizer layout are unchanged.

Q1_0 uses unscaled RoPE and prefills one token at a time.

---

## Verification

### 1. Pure-Assembly Math & SIMD Unit Tests

```bash
python3 scripts/test_math.py build/test_math
```

`python3 scripts/test_q1.py --bin build/asm-llm` builds small tied and untied
fixtures and compares every prompt position and the greedy decode with the
same weights in Q8_0. It also reports both model file sizes and checks
malformed Q1 headers. Use `--threads all` to exercise all 64 thread counts.

| Kernel | Metric | Measured Error | Target |
|---|---|---:|---:|
| `fast_expf_avx2` | Max relative error (`[-120, +80]`) | `1.394e-07` | `< 1e-6` |
| `fast_sincosf` (sin) | Max abs error (`[-4096, +12345]`) | `2.940e-08` | `< 1e-6` |
| `fast_sincosf` (cos) | Max abs error (`[-4096, +12345]`) | `2.928e-08` | `< 1e-6` |
| `init_rope_freqs` (FP64) | Max abs error (`theta=1e6`, 64 freqs) | `4.366e-14` | `< 1e-12` |
| `rmsnorm_avx2` | Max abs error (`n=128`) | `2.056e-07` | `< 1e-6` |
| `silu_mul_avx2` | Max rel error (`[-150, +150]`, overflow-free) | `6.774e-08` | `< 1e-6` |
| `matmul_q8_0_range` (`FAST_Q8=1`, v1/v2) | Max abs error vs exact Q8_0xQ8_0 ref | `9.537e-07` / `5.960e-07` | `< 1e-5` |
| `matmul_q8_0_range` (`FAST_Q8=0`, v1/v2) | Max abs error vs exact Q8_0xFP32 ref | `9.537e-07` / `9.537e-07` | `< 1e-5` |

### 2. End-to-End Logits & 64-Token Greedy Parity

```bash
python3 scripts/verify_ref.py \
  --model models/qwen3-0.6b-q8_0.asmbin \
  --ref-dir models/qwen3-0.6b-bf16 \
  --compare-asm build/asm-llm \
  --threads 16
```

Prompt: `"Explain the difference between L1, L2, and L3 CPU caches and why cache locality matters."` (`34` prompt tokens, `64` generated tokens, `.asmbin` v2 FP16 scales):

| Comparison | Tokenizer Match | `max_abs_diff` | `mean_abs_diff` | `cosine_similarity` | Greedy Match |
|---|---|---:|---:|---:|---|
| **`asm-llm` (`FAST_Q8=1`, INT8xINT8) vs PyTorch FP32** | **Exact (34/34)** | `0.603448` | `0.099726` | **`0.9996517`** | **64/64 tokens (100%)** |
| **`asm-llm` (`FAST_Q8=1`, INT8xINT8) vs Python v2 Q8_0 ref** | **Exact (34/34)** | `0.583087` | `0.121621` | **`0.9996510`** | **64/64 tokens (100%)** |
| **`asm-llm` (`FAST_Q8=0`, Q8_0xFP32) vs Python v2 Q8_0 ref** | **Exact (34/34)** | **`0.0000153`** | **`0.0000024`** | **`1.000000000`** | **64/64 tokens (100%)** |
| Python `.asmbin` v2 (FP16 scales) vs PyTorch FP32 | **Exact (34/34)** | `0.452851` | `0.080212` | `0.9998394` | **64/64 tokens (100%)** |

All configurations (PyTorch FP32, Python Q8_0 reference, `FAST_Q8=0`, and `FAST_Q8=1`) produce the exact same 64 greedy tokens, and outputs are bit-for-bit identical across `1..40` threads.

---

## Benchmarks: `llm.asm` vs `llama.cpp` CPU (`Q8_0`, AMD EPYC 7642)

Head-to-head decode comparison on **AMD EPYC 7642** (47C online, 256 MiB L3, DDR4, CPU-only `-ngl 0`), `Qwen3-0.6B Q8_0`, `34` prompt tokens / `64` generated tokens, `3`-run mean (greedy, bit-for-bit identical across all thread counts):

| Threads | `asm-llm` `FAST_Q8=0` (v1 FP32s) | `llama.cpp` `llama-bench -ngl 0` (`Q8_0`) | **`asm-llm` `FAST_Q8=1` (v2 FP16s)** | **Speedup vs `FAST_Q8=0`** | **vs `llama.cpp`** | Determinism |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 7.18 tok/s | 16.63 ± 0.04 tok/s | **20.70 tok/s** | **2.88x** | **1.24x (+24.5%)** | Exact (64/64) |
| 4 | 28.12 tok/s | 51.08 ± 0.31 tok/s | **69.24 tok/s** | **2.46x** | **1.36x (+35.6%)** | Exact (64/64) |
| 8 | 53.09 tok/s | 80.79 ± 0.68 tok/s | **103.64 tok/s** | **1.95x** | **1.28x (+28.3%)** | Exact (64/64) |
| 16 | 77.50 tok/s | 103.03 ± 0.09 tok/s | **121.86 tok/s** | **1.57x** | **1.18x (+18.3%)** | Exact (64/64) |
| 24 | 91.88 tok/s | 104.11 ± 0.18 tok/s | **123.72 tok/s** | **1.35x** | **1.19x (+18.8%)** | Exact (64/64) |
| 32 | 96.63 tok/s | 103.82 ± 0.64 tok/s | **122.51 tok/s** | **1.27x** | **1.18x (+18.0%)** | Exact (64/64) |
| **40** | **98.50 tok/s** | **105.08 ± 0.08 tok/s** | **125.86 tok/s** *(peak 126.81)* | **1.28x** | **1.20x (+19.8%)** | **Exact (64/64)** |

*(Prefill note: `llama-bench` `pp34` uses batched GEMM (`56..1113 tok/s`), while `asm-llm` runs token-by-token GEMV (`26.7..160.8 tok/s` prefill at `1..40T`).)*

---

## AVX1 build for Sandy Bridge / Ivy Bridge (`AVX1=1`)

Phases 1 and 2, with `FAST_Q8=1` or `FAST_Q8=0`, can be built for CPUs without AVX2, FMA and F16C:

```bash
make inference os AVX1=1              # add FAST_Q8=0 for FP32 activations
make isa-check AVX1=1     # objdump scan of the AVX1 binaries for the AVX2 / FMA / F16C / BMI forms listed in scripts/check_isa.py
python3 scripts/test_math.py build/test_math   # after make test-math AVX1=1
```

- `FAST_Q8=1`: the INT8xINT8 Q8_0 kernel runs each 32-byte block as two VEX-128 halves (`vpsignb` / `vpabsb` / `vpmaddubsw` / `vpmaddwd`), halves summed in int32 before the fp32 scale. `FAST_Q8=0`: the 4-row Q8_0 x FP32 kernel keeps its structure, with each 8-wide int8 load as two 128-bit sign extensions.
- FMA becomes `vmulps` + `vaddps` (`shared/isa.inc` macros); fp16 block scales are converted in software (exact for all 63,488 finite halves, subnormals included), so `.asmbin` v2 and v1 both work.
- AVX2-only integer ops elsewhere (`expf` exponent rebuild, `argmax` indices, broadcasts) use 128-bit or fp32 equivalents. The bare-metal kernel checks CPUID for AVX + SSSE3 + SSE4.1 + XSAVE instead of AVX2 + FMA + F16C.
- `test_math.py` covers the matmul with K = 160 (one 128-byte 4-block body and one 32-byte tail) over rows 0–5 and 5–8 (the `FAST_Q8=0` 4-row body and 1-row tail), for v1 and v2 scales, in all four build modes.
- Results do not depend on the thread count within a build. Across builds, AVX2 uses FMA (one rounding), while AVX1 rounds the product and the sum separately. With `FAST_Q8=1`, rounding can also affect the next layer's int8 activation quantization and change greedy token choices.
- `make train AVX1=1` stops with an error: Phase 3 keeps its AVX2 + FMA kernels.
- With `FAST_Q8=1`, AVX1 supports v4 Q4_0 projections and tied Q4_0 embeddings / LM head. Q4_K still requires AVX2; `FAST_Q8=0` still only loads v1/v2 Q8_0. The SSE2 build supports Q4_0 too (below).
- Both Q4_0 kernels sum each 32-value dot product exactly in int32. They multiply the weight and activation scales in fp32, then accumulate the scaled dot with FMA on AVX2 or a separate multiply and add on AVX1. Compare Q4_0 results across builds with a tolerance for rounding. Bitwise logit parity is not guaranteed.
- `make test-q4 AVX1=1` checks Q4_0 matmul and dequantization. On Linux with QEMU user mode, build with `make AVX1=1 build/test_q4` and run `python3 scripts/test_q4.py --avx1 --runner 'qemu-x86_64 -cpu SandyBridge'`.
- Verified under `qemu-x86_64 -cpu SandyBridge` (full Linux ELF forward pass) and `qemu-system-x86_64 -accel tcg -cpu SandyBridge -smp 2` (OS boots, all APs online, chat answers); the stock build stops there with `error: CPU lacks AVX2, FMA or F16C support` (exit 4) / `[FATAL] CPU lacks AVX2+FMA+XSAVE`. `python3 scripts/test_cpu_check.py` runs the Linux ELF's startup check of either build under `qemu-x86_64` CPU models.

## SSE2 build for any x86-64 CPU (`SSE2=1`)

Phase 1 can also be built from x86-64 baseline instructions only (no AVX / AVX2 / FMA / F16C / SSSE3 / SSE4), like the bare-metal OS: for Core 2, Athlon 64 / Phenom, Nehalem / Westmere, Atom / Celeron / Pentium Silver class CPUs, and VMs whose CPU model hides AVX.

```bash
make inference SSE2=1                # implies FAST_Q8=1, links shared/matmul_sse2.asm
make isa-check SSE2=1                # Phase 1 + Phase 2 binaries against the SSE2 profile
python3 scripts/test_cpu_check.py    # (qemu-user) the SSE2 build runs on every CPU model
make test-q4 SSE2=1                  # Q4_0 matmul and dequantization vs NumPy
```

- Reuses the SSE2 kernels of the bare-metal build (`shared/matmul_sse2.asm`, the `%if SSE2` paths of `math.asm` / `transformer.asm`); the scalar VEX code of `main.asm` / `syscalls.asm` is lowered by `shared/sse2_compat.inc`. There is no startup CPU check: SSE2 is part of x86-64.
- Loads Q8_0 (`.asmbin` v1 / v2) and v4 Q4_0 (projections, and the tied embedding / LM head). Q4_K needs AVX2 and is rejected at load time with `error: Q4_K requires the AVX2 build; SSE2 supports Q4_0`. `make test-math SSE2=1` (its harness drives the AVX2 kernels), `test-q8r` and `train` stop with an error.
- The SSE2 Q4_0 kernel (`matmul_q4_0_range` in `shared/matmul_sse2.asm`) uses the AVX1 kernel's arithmetic: an exact int32 sum per block, then the same multiplies, adds and reduction order. Its matmul and dequantization output is bit-identical to the AVX1 build's.
- Results do not depend on the thread count or the CPU. Like the AVX1 build they are not bit-exact against the AVX2 build (see above).

## Live Generation Samples (`build/asm-llm`, `-t 32`)

**1. Technical explanation:**
> *Prompt:* `Explain how a CPU cache works in 3 concise sentences.`  
> *Output (154.28 tok/s prefill, 103.40 tok/s decode):*  
> A CPU cache is a small amount of memory used to store frequently accessed data and instructions. It reduces the need for more memory by storing data that is accessed again quickly. This improves performance by minimizing the number of times data needs to be retrieved from main memory.

**2. Logic / arithmetic (direct mode):**
> *Prompt:* `If Alice has 3 apples and Bob gives her 4 more, then she eats 2, how many apples does Alice have?`  
> *Output (147.98 tok/s prefill, 90.06 tok/s decode):*  
> Let's break it down step by step:  
> - Alice starts with **3 apples**.  
> - Bob gives her **4 more apples**, so she now has: `3 + 4 = 7 apples`  
> - Then she eats **2 apples**, so the final number of apples she has is: `7 - 2 = 5`  
> **Answer:** Alice has **5 apples**.

**3. Russian UTF-8 (native UTF-8 BPE encode and stdout decode in assembly):**
> *Prompt:* `Объясни в двух предложениях, как работает стек вызовов в процессоре.`  
> *Output (149.49 tok/s prefill, 96.09 tok/s decode):*  
> Стек вызовов - это линейная последовательность вызовов, в которой каждый вызов ссылается на предыдущий, создавая цепочку выполнения. Он позволяет процессору эффективно обрабатывать задачи, обеспечивая стабильность и оптимизацию выполнения.

**4. Reasoning mode (`--think`):**
> *Prompt:* `What is 17 * 23?`  
> Breaks down `(10 + 7) * 23 = 230 + 161 = 391` and cross-checks `17 * 20 + 17 * 3 = 340 + 51 = 391` inside `<think>...</think>`.

**5. Sampling (`--temp 0.6 --topp 0.95 --seed 1337`):**
> *Prompt:* `Write a one-sentence motto for a systems programmer.`  
> *Output (146.74 tok/s prefill, 102.09 tok/s decode):*  
> A systems programmer thrives in the intersection of complexity and precision, building the foundation of innovation.
