# `00-engine/kernels/` — GPU ISA Kernel Packs

All hand-assembled GPU machine-code backends live here, organized by target GPU ISA so new architectures drop in cleanly without touching host runtime or bare-metal boot code.

| ISA Folder | Target Hardware | Engines Included | Status |
|---|---|---|---|
| `sm86/` | NVIDIA Ampere (`RTX 3060`–`3090 Ti`, `A40`, `A4000`–`A6000`) | `dense/` (Qwen3), `qwen35-moe/` (Qwen3.5 MoE + DeltaNet), `multi-arch/` (Llama 3 / Qwen2.5 / Qwen3), `quant-lab/` | **Production** (beats `llama.cpp` CUDA 28/28 tests) |
| `sm70/` | NVIDIA Volta GV100 (`Tesla V100` SXM2/PCIe, `Titan V`) | `dense/` (Qwen3 single-GPU Linux-static, [`sm70/dense/README.md`](sm70/dense/README.md)) | **Linux-static verified** (Tesla V100-SXM2, stock clocks, ECC-on) |
| `sm37/` | NVIDIA Kepler GK210 (Tesla K80) | `k_smoke` only, for now ([`sm37/README.md`](sm37/README.md)) | **In progress** (no driver path yet; nothing has run on a K80) |
| `sm89/` | NVIDIA Ada Lovelace (`RTX 4070`–`4090`, `L40S`) | — | **Help Wanted** (encoding base already in `tools/sass-toolchain/`) |
| `sm120/` | NVIDIA Blackwell (`RTX 5080`–`5090`) | — | **Help Wanted** |
| `gfx803/` | AMD Polaris (`RX 470`–`590`, GCN4) | `decode_base.s`: vec_add, RMSNorm, F32 GEMV, argmax. `decode_qwen35.s`: Q8_0 embed/GEMV/SwiGLU, conv4, delta128, gated RMSNorm, QK-norm + RoPE + KV, gated attention (same args as SASS) | **M3a/M3b**: verified bare-metal on an RX 580 ([`PORTING_POLARIS.md`](../PORTING_POLARIS.md)) |
| [`gfx1032/`](gfx1032/README.md) | AMD RDNA 2 (`RX 6600` / `RX 6600M`, Navi 23) | `asm-llm-rdna2` (dense Qwen3 GGUF), `asm-llm-qwen4` (Qwen4-35B-A3B) | **Linux-static verified** on an RX 6600; the RX 6600M shares the same ISA — hybrid-laptop path implemented, not yet measured |
| [`gfx1100/`](gfx1100/README.md) | AMD RDNA 3 (`RX 7900 XTX`) | `asm-llm-rdna3` (dense Qwen3 GGUF), `asm-llm-qwen4` (Qwen4-35B-A3B) | **Linux-static verified** on one RX 7900 XTX |
| [`gfx1201/`](gfx1201/README.md) | AMD RDNA 4 (Radeon AI PRO R9700) | `asm-llm-rdna4` (dense Qwen3 GGUF) | **Linux-static verified** on one R9700 |

See [`../PORTING_GPU.md`](../PORTING_GPU.md) for how to contribute a new ISA kernel pack.
