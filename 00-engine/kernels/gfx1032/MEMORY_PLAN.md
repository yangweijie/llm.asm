# RAM/VRAM placement for RX 6600 / RX 6600M (llama.cpp-style hybrid)

## Measured on this box

| Path | Bandwidth | How |
|---|---|---|
| GPU ← VRAM | **219.7 GB/s** (98 % of 224 GB/s spec) | `make bench-bw` (hand-assembled `bw_kernel`) |
| GPU ← system RAM (GTT) | **6.8 GB/s** | same kernel, GTT BO |
| GPU ← system RAM (USERPTR, e.g. mmapped GGUF) | **6.7 GB/s** | same kernel, zero-copy process memory |
| CPU ← system RAM | **26.5 GB/s** (8 threads, AVX2) | streaming read probe |

The PCIe link is the cap: i7-9700K root port, **PCIe 3.0 x8** (7.88 GB/s raw), so 6.8 GB/s is 86 % of the wire.
VRAM is 8 GiB. System RAM is 27 GiB.

Laptop note (RX 6600M): the numbers above were measured on the desktop RX 6600. A 6600M without
Resizable BAR exposes only ~256 MB of CPU-visible VRAM (`KA_PUBLIC`), which cannot hold a whole expert
layer (~424 MiB), so whole-layer expert placement is skipped. The VRAM expert cache allocates adaptively
in small chunks inside that window instead of being disabled (enabled from 2 slots per layer); only when
there is no usable CPU-visible VRAM (or too little for 2 slots per layer) does Qwen4 print a note and
fall back to pure CPU MoE.

## Consequence

A weight read from RAM costs about **32×** more GPU time than the same weight in VRAM. The CPU reads the same RAM **4×** faster than the GPU can pull it over PCIe. So llama.cpp's choice is the right one here as well:

- **Hot tensors live in VRAM and run on the GPU.**
- **Cold tensors stay in RAM and the CPU computes them in place.** They are never streamed over PCIe. Only activations cross the bus, a few KB per layer.

## Placement policy (auto-fit, like `-ngl` + `-ot exps=CPU`)

Fill VRAM in this priority order until the budget is used (budget = free VRAM − reserve for KV cache and scratch):

1. Activations, scratch, logits buffers
2. KV cache for the requested context (it grows per token and is read every step, so it must be in VRAM)
3. Per-layer dense weights that every token reads: attention `q/k/v/o`, norms, MoE router/gate, shared expert
4. Output head (`lm_head`, vocab × hidden, read every token)
5. Routed MoE experts, as many whole layers as still fit

Everything that did not fit stays in RAM, mmapped from the GGUF (no copy), and runs on the CPU with the existing AVX2 kernels from `01-qwen3-inference`. The token embedding lookup is a single row gather, so it stays in RAM even when VRAM is free.

## Per-token flow for an MoE layer whose experts are in RAM

```
GPU: rmsnorm → attention (KV in VRAM) → residual → rmsnorm → router top-k
  └─ copy hidden (hidden_dim × 4 B ≈ 8 KB) + top-k ids → pinned GTT buffer
CPU: k routed experts (gate/up/down GEMV, AVX2) reading weights in RAM
  └─ write expert output → pinned GTT buffer
GPU: shared expert (VRAM) + combine + residual → next layer
```

The GPU and CPU signal each other through an AQL completion signal and a shared GTT flag, with no syscalls in the loop. Layers whose experts fit in VRAM skip the CPU hop entirely.

## Rough decode estimate: Qwen3.5-35B-A3B, Q4_K (~0.56 B/param)

- About 3 B active params per token, so about 1.7 GB read per token.
- Suppose the dense part plus the shared expert (~0.8 GB/token) sits in VRAM: 0.8 / 219.7 ≈ **3.6 ms**.
- Routed experts (~0.9 GB/token) in RAM, on the CPU: 0.9 / 26.5 ≈ **34 ms**.
- Streaming the same experts to the GPU instead would take 0.9 / 6.8 ≈ 132 ms, about 4× slower.

Expected result: ~25 tok/s, bound by CPU memory bandwidth, against ~7 tok/s if the GPU streamed weights over PCIe. A dense model that fits (e.g. Qwen3-0.6B/4B Q8_0) runs entirely from VRAM.

## Work order

1. ✅ KFD queue driver, stable (`test_hello`, 250+ runs)
2. ✅ Bandwidth probe (`test_bw`)
3. ✅ RDNA2 decode kernels: `gemv_q8` (218 GB/s on a 165 MB matrix, 99 % of the probe), `gemv_q4k` / `gemv_q5k` / `gemv_q6k` / `gemv_iq4xs` (201 / 204 / 205 / 197 GB/s), `rmsnorm`, `qkrope`, `attn`, `swiglu`, `argmax`. The token embedding is dequantized on the CPU.
4. ✅ Dense model end to end on the GPU (`asm-llm-rdna2`, Qwen3-0.6B Q8_0, 225 tok/s), token-exact against a NumPy reference
5. Layer-granular placement for dense models (first layers on the CPU, `-ngl` style): prototyped, not kept; the MoE models below place per tensor instead
6. ✅ Q4_K_M dense models: Qwen3-8B Q4_K_M fits in VRAM and decodes at 35 tok/s, token-exact against the NumPy reference
7. MoE hybrid for the target, Qwen4-35B-A3B (and Qwen3.5-35B-A3B): experts on the CPU (AVX2) for layers that did not fit; needs a BF16 kernel, the router, Gated DeltaNet and gated attention on RDNA2, and for Qwen4 the hyper-connections and PLE gather

## Measured on Qwen4-35B-A3B (2026-12-12)

- Routed experts on the CPU (`cpu_moe.asm`, from the mmapped GGUF): 32 layers × 8 experts × 1.74 MB = 445 MB per token in ≈26 ms, i.e. **≈17.5 GB/s**. Five to eight threads give the same time, and software prefetch or copying into huge pages does not help, so this is the DRAM limit for this access pattern.
- Letting the GPU read 2 of the 8 experts over PCIe in parallel (pinned repacked copies) brought **no gain**: PCIe reads use the same DRAM, so CPU + GPU together still see ≈18 GB/s. It also cost 50 s of load time and 14 GiB pinned next to the page cache (zram pressure). Dropped.
- Remaining decode step ≈ 44 ms: CPU experts 26 ms, GPU 17.6 ms (layers 0–8: 4.6 ms, 31 × 0.36 ms between CPU layers, LM head 2 ms). The two halves cannot overlap within one token; only multi-token work (speculative decoding with the MTP layer) would hide one behind the other.
- The 17.5 GB/s above was a 4 KiB-page effect. Collapsing the GGUF page cache under the experts into 2 MiB folios (`MADV_COLLAPSE` on the file mapping, ext4 on kernel 7.3) gives **≈25 GB/s**: 33 layers of experts in 18–19 ms instead of 23.5 ms. An anonymous huge-page copy gets the same speed, but it costs 14 GB of RAM and a 34 s load from the SATA SSD on every run. The collapsed folios stay in the page cache.
