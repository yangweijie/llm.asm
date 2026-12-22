# AMD RDNA2 (`gfx1032`, RX 6600 / RX 6600M) — Linux-static engine

Pure x86-64 NASM driver over raw `amdkfd` ioctls plus hand-assembled RDNA2
kernels, and a dense Qwen3 inference engine on top of them. Targets `gfx1032`
(Navi 23): the desktop RX 6600 and the laptop RX 6600M. No libc, libhsakmt,
ROCr, or clang. `llvm-mc` is used only to check encodings.

```sh
make            # tests + build/asm-llm-rdna2 (static, ~65 KB), GPU only
make build/asm-llm-qwen4   # Qwen4-35B-A3B backend (qwen4_model.asm), ~105 KB
make build/asm-llm-qwen4 Q4DBG=1  # + per-layer dump to ./q4dbg.bin, one packet at a time

make test-hello # queue smoke test on the first supported GPU (./build/test_hello <index> for another)
make test-gemv  # Q8_0 GEMV: exact vs CPU, then bandwidth from VRAM and from RAM
make test-gemv-k # Q4_K / Q5_K / Q6_K / IQ4_XS GEMV: exact vs CPU, then bandwidth from VRAM
make bench-bw   # GPU read bandwidth: VRAM vs GTT vs USERPTR
make verify-isa # hand-assembled bytes == llvm-mc -mcpu=gfx1032
make test-select # --gpu scan rules on the host: supported RDNA2 dGPUs vs skipped APUs

build/asm-llm-rdna2 -m Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 32
build/asm-llm-rdna2 -m Qwen3-8B-Q4_K_M.gguf --chat           # fits in VRAM
# Qwen4-35B-A3B: give the first split; the PLE shard (-00002-of-00002) is found next to it
build/asm-llm-qwen4 -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -p "The capital of France is" -n 32
# Note: the VRAM expert cache (`KA_PUBLIC`) needs CPU-visible VRAM (Resizable BAR).
# Without Resizable BAR a ~256 MB window still holds a partial cache; with no
# CPU-visible VRAM at all, Qwen4 logs a note and falls back to CPU MoE.
# The first long prefill (>= 128 tokens) incurs a one-time ~600 ms cache warmup
# (`hc_repart` + expert upload) before decode runs from VRAM.
```

## Engine

`asm-llm-rdna2` is the `sm86/dense` host (CLI, chat, GGUF loader, BPE
tokenizer) linked with this directory's `gpu_model.asm` in place of the
NVIDIA backend. One decode step is a pre-baked chain of about `9 * layers + 5`
barrier-ordered AQL packets behind one doorbell write. The host writes
`{token, pos, cos, sin}` and the token's embedding row (dequantized on the
CPU from the mmapped GGUF) to GTT pages per step and reads back the argmax.
The embedding table therefore never takes VRAM unless it is also the LM head.
The kernels and the kernargs of the chain are in VRAM.

Weights are repacked at upload, per tensor, by quant type:

- **Q8_0**: SoA, all quants then all f16 scales. GGUF's packed 34-byte blocks
  put half the blocks at `addr % 4 == 2`; dword loads from there returned
  wrong data on this queue. The SoA copy also lets each lane fetch a block
  with two 16-byte loads.
- **Q4_K / Q5_K / Q6_K** (as mixed in Q4_K_M / Q5_K_M files): every 32-value sub-block keeps
  its low 4 bits in 16 bytes (byte `j` = value `j` | value `16+j` << 4), so a
  lane reads one aligned `dwordx4` and gets 8 bytes of nibbles per mask.
  Scales, mins, the Q5_K/Q6_K high bits and the f16 `d` live in separate
  regions (layouts in `tools/gen_gemv_k.py`). Q4_K costs 4.625 bits per
  weight instead of 4.5, Q5_K 5.625 instead of 5.5; Q6_K keeps 6.5625.
- **IQ4_XS**: its 16-byte nibble groups already have that order, so upload
  copies them and only unpacks the 6-bit scales to one i8 per 32 values
  (4.3125 bits per weight, as in the file). The kernel maps nibbles through
  the non-linear 16-entry table with two `v_perm_b32` and a `v_bfi_b32`.

q, k and v (and gate, up) share one GEMV when their types match; a Q4_K_M
layer with a Q6_K `attn_v` gets a separate GEMV for it.

**VRAM budget.** Free VRAM is the smaller of KFD's `AVAILABLE_MEMORY` and
the card size minus the device-wide `mem_info_vram_used` (which includes the
desktop compositor), and 1 GiB of it is always left free. A model that does
not fit is refused with a message.

Kernels (`*_kernel.inc`, each checked byte-for-byte by `verify-isa`):

| Kernel | Work |
|---|---|
| `gemv_q8` | `y (+)= W x`, one wave per 4 rows, `v_cvt_f32_ubyte` + FMA, 218 GB/s on a 165 MB matrix |
| `gemv_q4k` | same for Q4_K: `d*sc*Σqx - dmin*m*Σx` per sub-block, 201 GB/s on a 77 MB matrix |
| `gemv_q5k` | Q4_K plus bit 4 from one dword per sub-block via `v_and_or_b32`, 204 GB/s on 94 MB |
| `gemv_iq4xs` | IQ4_XS: table lookup by `v_perm_b32`, 197 GB/s on 69 MB |
| `gemv_q6k` | same for Q6_K: top 2 bits merged with `v_and_or_b32`, two i8 scales per sub-block, 205 GB/s on 110 MB |
| `rmsnorm` | one 256-thread group, LDS cross-wave sum |
| `qkrope` | per-head QK-RMSNorm, NeoX RoPE (host cos/sin), K/V append to the cache |
| `attn` | one q head per group: scores in LDS, softmax, `P·V` |
| `swiglu` | `silu(g) * u` with `v_exp_f32` / `v_rcp_f32` |
| `argmax` | two passes, lowest index wins ties |

### Verified (RX 6600, Qwen3-0.6B Q8_0, greedy)

- Token-for-token equal to a NumPy reference of the same GGUF: 8/8 tokens on
  "The capital of France is", 48/48 tokens after a 41-token prompt, 16/16
  after a 712-token prompt.
- 20/20 repeated runs identical.

| Placement | Decode | Prefill (serial) |
|---|---:|---:|
| all 28 layers on GPU | **225 tok/s** (short context), 155 tok/s at 712 tokens | 257 tok/s |

Verified on RX 6600 (`1002:73ff`, Navi 23, 28 CUs, 8 GiB), Linux 7.2, amdgpu/KFD 1.23:

```
[OK] KFD gpu_id=1955 gfx_target_version=100302 CUs=28 VRAM MiB=8176 AQL queue id=0
[PASS] M1: 256/256 work-items exact. out[0]=0x1000 out[last]=0x12fd
[PASS] M2: 65536/65536 work-items exact via VRAM. out[65535]=0x30ffd
```

No root is needed: `/dev/kfd` and `/dev/dri/renderD*` are world-accessible on Arch.

### RX 6600M laptops and hybrid graphics

The RX 6600M is the same Navi 23 die as the desktop RX 6600: `gfx1032`, 28
CUs, 8 GiB, PCI ID `1002:73ff` on both (`pci.ids`: Navi 23 [Radeon RX
6600/6600 XT/6600M]), so the kernels and instruction stream are identical.
The 6600M boost clock is lower (~2177 MHz vs 2491 MHz) and the card runs
under a laptop power limit, so it is somewhat slower. **All measured numbers
in this README were taken on a desktop RX 6600; the RX 6600M has not been
measured.**

- **Hybrid laptops (iGPU + dGPU).** `--gpu N` selects the N-th *supported*
  GPU, not the N-th KFD node. `kfd_init` scans every KFD node: `gfx1032`
  (100302) comes first, and the other RDNA2 discrete GPUs 100300 (`gfx1030`),
  100301 (`gfx1031`) and 100304 (`gfx1034`) are accepted; APUs / integrated
  graphics (100303 `gfx1033` Van Gogh, 100305 `gfx1035` Rembrandt, 100306
  `gfx1036` Raphael, ...) are skipped. On an iGPU + RX 6600M laptop `--gpu 0`
  therefore picks the 6600M (it used to pick the iGPU or fail). Expected
  `make test-hello` output:

  ```
  [OK] KFD gpu_id=... gfx_target_version=100302 CUs=28 VRAM MiB=8176 AQL queue id=0
  ```

  `make test-select` checks the scan rules on a synthetic KFD topology
  (`test_select.asm` + `tools/test_select.py`).
- **Waking a runtime-suspended dGPU.** After opening the render node,
  `kfd_init` issues one `AMDGPU_INFO` ioctl before `ACQUIRE_VM`. DRM ioctls
  take a runtime-PM reference, so a dGPU suspended to D3cold is woken before
  the first GPUVM update; KFD's `ACQUIRE_VM`/`ALLOC`/`MAP` do not do that.
- **No Resizable BAR.** The VRAM expert cache is allocated with `KA_PUBLIC`
  (CPU-visible VRAM), which on a laptop without ReBAR is only ~256 MB, less
  than one whole expert layer (~424 MiB), so whole-layer expert placement is
  skipped. The cache now allocates adaptively in small chunks and keeps a
  partial cache in the window that is available (enabled from 2 slots per
  layer; it used to require 8). Only when there is no usable CPU-visible
  VRAM (or too little for 2 slots per layer) does Qwen4 print a note and
  fall back to pure CPU MoE. See [`MEMORY_PLAN.md`](MEMORY_PLAN.md).

### K-quants and IQ4_XS: Q4_K_M (Q4_K + Q6_K per tensor), Q5_K_M (Q5_K + Q6_K), IQ4_XS

| Model | Placement | Decode | Check vs `tools/qwen3_ref.py` |
|---|---|---:|---|
| Qwen3-0.6B Q4_K_M (397 MB) | 28/28 layers on GPU, 378 MiB weights | 289 tok/s | 16/16 tokens; 48/48 after a 22-token prompt (closest top-2 gap 0.015) |
| Qwen3-0.6B Q5_K_M (444 MB) | 28/28 layers on GPU, 423 MiB weights | 273 tok/s | 32/32 after a 22-token prompt (closest top-2 gap 0.005) |
| Qwen3-0.6B IQ4_XS (368 MB) | 28/28 layers on GPU, 348 MiB weights | 272 tok/s | 32/32 after a 22-token prompt (closest top-2 gap 0.001) |
| Qwen3-8B Q4_K_M (5.0 GB) | 36/36 layers on GPU, 4543 MiB weights, peak VRAM 5.3 of 8 GiB | **35 tok/s** | 16/16 tokens (closest top-2 gap 0.168) |

The 8B Q4_K_M runs 3–5× faster than the 8B Q8_0, which needs 7 layers on
the CPU. Three repeated runs gave identical tokens, and a 200-token
generation stayed coherent at 34.8 tok/s.

### Comparison and the target model

| Model | Weights | Runs on RX 6600 | Decode |
|---|---:|---|---:|
| Qwen3-0.6B Q8_0 | 0.6 GB | all in VRAM | 225 tok/s |
| Qwen3-0.6B Q4_K_M | 0.4 GB | all in VRAM | 289 tok/s |
| Qwen3-8B Q4_K_M | 5.0 GB | all in VRAM | 35 tok/s |
| **Qwen4-35B-A3B** UD-IQ4_XS (the repo's flagship) | 20.5 GB + 11.5 GB PLE shard | dense part + 7–8/40 expert layers in VRAM, the other expert layers on the CPU from the mmapped GGUF | **24 tok/s** (16 tok/s at 4.5K context, measured before the huge-page change) |

For reference, the flagship runs bare-metal on an RTX 3090 at 145–150 tok/s
with all ~22 GB in VRAM (see the top-level README).

### Qwen4-35B-A3B on the RX 6600 and RX 6600M (`asm-llm-qwen4`)

`qwen4_model.asm` is a second backend for the same `sm86/dense` host (built
with `-DQWEN4`: `gg_parse` reads only the tokenizer and global keys for
`qwen4exp`; the backend indexes the tensors itself). Placement:

- **VRAM (2.4 GiB):** hyper-connection norms/down-inject (Q8_0) and up
  (f16), Gated DeltaNet qkvz (Q5_K), beta/alpha and out (Q8_0), conv and
  scalars (f32), QSA q|k|v and out (Q8_0), router + shared-expert gate row
  (f32, 257 rows), shared expert (gate|up Q8_0, down f16), PLE key/value
  (BF16 → f32), output HC (Q8_0/f16), LM head (Q6_K), the recurrent states
  (2 MiB per DeltaNet layer), the f32 KV cache (`--max-seq`, default 4096,
  up to 131072), the QSA indexer weights (BF16) and key caches, and the PLE
  conv ring.
- **Routed experts:** layers that fit while 1 GiB of VRAM stays free (7–8
  on this desktop, depending on what the compositor holds) are repacked into
  VRAM, 424 MiB per layer. The other layers run on the CPU like llama.cpp's
  `--n-cpu-moe` (`cpu_moe.asm`): IQ4_XS gate|up and Q4_K down are read in
  place from the mmapped GGUF and computed in f32 with AVX2/FMA by 8
  threads. Per layer the GPU runs the router and top-8, copies x | ids |
  weights to host memory and signals the CPU. It then runs the shared expert
  and waits on a BARRIER_AND packet for the CPU's completion signal. The CPU
  part is memory-bound. At load the experts' page cache is collapsed into 2 MiB
  folios (`MADV_COLLAPSE`, ext4 large folios), which lifts the CPU from ≈17.5
  to ≈25 GB/s. The folios stay cached, so the next load is still ~4 s.
  VRAM headroom: 1 GiB while another process uses the card (the desktop),
  256 MiB when the card is ours alone (`KWIN_DRM_DEVICES` set to the iGPU).
- **CPU per token:** the Q5_K embedding row and the PLE n-gram rows (16
  IQ4_NL rows from the mmapped shard, ~1 KB), RoPE cos/sin.

One decode step is one chain of 1076 AQL packets (27 per layer). Kernels added
for it: `gemv_f32`, `gemv_f16`, `gemv_iq4xs_moe` / `gemv_q4k_moe512` (expert
id read on the GPU), `moe_topk`, `q4ew` (SiLU, HC mix/combine, SwiGLU ×8, MoE
combine, broadcast, DeltaNet conv, PLE conv, zero), `rmsrows` (grouped/gated
RMSNorm), `gdn_rec` (the 128×128 delta-rule state in VGPRs), `qsaprep` +
`attn256` (head_dim 256, partial RoPE, sigmoid output gate), `plegate`,
and the QSA indexer: `gemv_bf16` (q_proj | k_proj), `qsaidx` (RMSNorm +
RoPE of the indexer query; raw key cache; every 4th token pools the block's
4 raw keys into one normed, rotated key), `qsascore` (score = Σ over 4 heads
of relu(q·k) per complete block) and `qsasel` (the top 512 blocks by a
bitwise threshold search in LDS, ties in block order, plus the incomplete
tail block, as a cell list). `attn256` attends to the cells of that list.
Up to 2048 tokens every block is kept, so the list is 0..pos and nothing
changes. Past that each QSA layer attends to at most 2051 cells.

Checked against `tools/qwen4_ref.py` (NumPy, written from llama.cpp's
`qwen4exp.cpp`): `res` after each of the 40 layers matches to a relative
error of 3–8e-5 with the same 8 experts in every layer (`tools/qwen4_cmp.py`
on a `Q4DBG=1` dump). "The capital of France is" → " Paris. The capital of
France is not London. Therefore, the capital of the": 16/16 tokens identical
to the reference (closest top-2 gap 0.12).
The indexer is checked with a small top_k (`-DQSA_TOPK=16`, the reference
reads the env var `QSA_TOPK`): 30/30 tokens match the reference, including
token 15, where the selection makes the output leave the dense-attention
path. With the real top_k and a 4458-token prompt (the top-level README) the
answer is a correct one-line summary.

Load takes about 4 s with the GGUF in the page cache. Decode runs at 24
tok/s with a warm page cache (the first run after a reboot reads the experts
from disk and starts at a few tok/s). A step is ≈ 36.5 ms: 20 ms of CPU
experts (33 layers) and 16–17 ms of GPU work, strictly one after the other.
`Q4KPROF=1`-style builds (`-DQ4KPROF`) time every packet on its own. Each
launch costs ~9 µs alone, and the big GEMVs run at 200–220 GB/s of the
card's 224.
Letting the GPU read some of the experts over PCIe at the same time gives
nothing, because both sides then share the same DRAM bandwidth
(`MEMORY_PLAN.md`).


## Files

| File | Role |
|---|---|
| `kfd.asm` | Driver: topology scan and `--gpu` selection (supported RDNA2 dGPUs; APUs skipped), `AMDGPU_INFO` wake-up, `ACQUIRE_VM`, shared CPU/GPU VA window, BO alloc/map, AQL queue, single dispatch or batched enqueue + one doorbell, signal wait |
| `gpu_model.asm` | Engine backend: GGUF → VRAM upload per quant type, VRAM budget, decode chain, `gpu_forward` |
| `qwen4_model.asm` | Qwen4-35B-A3B backend: own GGUF index, PLE shard, expert placement VRAM/RAM, 1076-packet decode chain |
| `q4_hcache.inc` | VRAM expert cache for the CPU expert layers: `KA_PUBLIC` slot pool with adaptive allocation, per-layer slot partition, background upload |
| `rdna2_common.inc` | Upload and packet helpers shared by both backends |
| `kquant_host.asm` | Q4_K / Q5_K / Q6_K / IQ4_XS repacking for upload, CPU dequantization of one row (the embedding) |
| `kfd_consts.inc` | `kfd_ioctl.h` ioctl numbers, struct offsets, AQL packet constants |
| `rdna2.inc` | NASM macros that emit RDNA2 machine code (SOPP/SOPK/SOP1/SOP2/SOPC/SMEM/VOP1/VOP2/VOPC/VOP3/DS/GLOBAL) and the 64-byte HSA kernel descriptor |
| `*_kernel.inc` / `*_kernel.s` | Hand-assembled kernels and their llvm-mc reference sources |
| `tools/s2inc.py` | Writes a `.inc` from a `.s`: splits llvm-mc's encodings into `rdna2.inc` macro fields |
| `tools/gen_gemv_k.py` | Writes `gemv_q4k/q5k/q6k/iq4xs_kernel.s` (unrolled; documents the layouts) |
| `tools/qwen4_ref.py`, `tools/qwen4_cmp.py` | Qwen4 NumPy reference (`--dump DIR`: per-layer vectors) and the comparison with a `Q4DBG=1` run |
| `tools/gen_gdn.py`, `tools/gen_topk.py` | Write `gdn_rec_kernel.s`, `moe_topk_kernel.s` |
| `tools/qwen3_ref.py` | NumPy reference (own GGUF reader, F32/F16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS) that the token checks compare against |
| `test_hello.asm` | M1 (GTT output) + M2 (VRAM output, GPU copy back) smoke test |
| `test_select.asm` + `tools/test_select.py` | Host-side check of the `--gpu` scan rules over synthetic KFD topology trees (supported RDNA2 dGPUs accepted, APUs skipped); `make test-select` |
| `test_gemv.asm` | `gemv_q8` exactness (all rows of 4096×2048) + lm_head-shape bandwidth |
| `test_gemv_k.asm` | `gemv_q4k` / `gemv_q5k` / `gemv_q6k` / `gemv_iq4xs` exactness vs a scalar CPU dequantization + bandwidth past the 32 MB Infinity Cache |
| `test_bw.asm` + `bw_kernel.inc` | Read bandwidth by placement: VRAM 219.7 GB/s, GTT/USERPTR 6.8 GB/s (PCIe 3.0 x8) |
| `MEMORY_PLAN.md` | llama.cpp-style RAM/VRAM placement plan built on the measured numbers |

## Queue bring-up notes (learned the hard way)

- Issue one amdgpu DRM ioctl on the render node (`AMDGPU_INFO`) **before** `ACQUIRE_VM`. DRM ioctls take a runtime-PM reference and wake the GPU; KFD's `ACQUIRE_VM`/`ALLOC`/`MAP` do not. Without it, a GPU that had autosuspended (or was left in a bad state by a process that died with a GPU fault) loses our first page-table updates, and the CP takes a "not present" fault (`CPF`, `PERMISSION_FAULTS 0x3`) on the rptr/wptr page as soon as the queue is mapped. ROCr gets this for free from libdrm's device init. Before the fix: 0–90 % pass depending on GPU state. After: 0 faults in 250+ runs, including runs right after a faulted ROCr process.
- `GET_PROCESS_APERTURES_NEW`: first pass `num_of_nodes = 0` to get the count. Any larger value returns `EINVAL`.
- The AQL ring and the EOP buffer must be mapped `EXECUTABLE`. The CP fetcher raises a no-execute fault (`PERMISSION_FAULTS 0x8`) otherwise.
- Fill `amd_queue_t` (the rptr/wptr page) like ROCr does. The CP microcode locates it from the rptr address through `read_dispatch_id_field_base_byte_offset` (+0x88). wptr sits at +0x38 and rptr at +0x80.
- Initialise every ring slot to an INVALID packet (header type 1). A zero header is a VENDOR_SPECIFIC packet.
- The CWSR area is `cwsr_size + ALIGN(CUs * 32 waves * 32 B, 64)`. The kernel checks the exact mapping size, `ctx_save_restore_size == cwsr_size` and `ctl_stack_size` against topology.
- The doorbell is the process's 8 KiB slice, mmapped from `/dev/kfd` at `doorbell_offset & ~8191`. Write the packet index to it after bumping `write_dispatch_id`.
- Keep the queue's rptr/wptr page (`amd_queue_t`) in a GTT BO, not USERPTR as ROCr does. Under memory pressure (an 8.7 GB GGUF in the page cache) the kernel moves or reclaims USERPTR pages, the mapping is dropped and the CP faults.
- **Never fill VRAM to the last few hundred MiB.** The desktop compositor (`kwin_wayland`) also submits work to this card even though the monitor hangs off the Intel iGPU. With 34–35 Qwen3-8B layers in VRAM (≈ 7.9 of 8 GiB), TTM evictions stalled kwin's gfx ring, the driver went through repeated ring and MODE1 resets ("VRAM is lost"), and our queue took CPF faults. Forcing evictions through debugfs (`amdgpu_evict_vram`) while a KFD queue ran froze the desktop entirely. The 1 GiB reserve and the device-wide usage check in the VRAM budget exist because of this.
- The AQL ring holds 1024 packets. A longer chain (Qwen4: 1076) used to deadlock: `kfd_enqueue` waited for the CP to free slots without ringing the doorbell for the packets already queued. It now publishes them first.
- A USERPTR page that the GPU maps has to be write-faulted by the CPU first. Otherwise the GPU pins the shared zero page, and the first CPU store (COW) invalidates the mapping.

## Limits and next steps

- Greedy decoding only (`--temp 0`); the GPU top-k sampler is not ported yet.
- Weights: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS (+ F32/F16/BF16 and IQ4_NL for Qwen4).
- Qwen4: CPU experts and GPU work run one after the other within a token; only multi-token work (MTP speculative decoding, batched prefill) can overlap them. No MTP yet. Context up to 131072 (`qsasel` keeps max_seq/4 scores in LDS). Indexer top_k is a build define (`QSA_TOPK`, 2048 as in the GGUF).
- Prefill runs token by token; a batched GEMM would lift it well past 257 tok/s.
- Attention uses one workgroup per head, so long contexts lose speed (155 tok/s at 712 tokens). Splitting over positions is the fix.
- Bare-metal UEFI driver (PSP/SMU/MEC/SDMA firmware, GPUVM) behind `baremetal/hal/gpu_ops.inc`.
