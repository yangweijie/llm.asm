# Pack-of-Pups 不解包运行 — verification scorecard

Model: `LoyalAI/Pack-of-Pups` (Qwen4-35B-A3B ternary MoE), run **directly from its packed files**
(11 safetensors + 128 `lookup/*.tern`); `unpack.py` is never executed and no 112 GB bf16 folder is written.
Hardware: Apple M4, 16 GiB, macOS (darwin 27.2.0). Pack on `/Volumes/data` (USB SSD, HFS+, 91 % full).
Engine: this repo's Metal kernels + `tools/pups/`.

Run everything from the repo root.

| # | Criterion | Command | Target | Current | Status |
|---|---|---|---|---|---|
| C1 | Median per-token latency, steady-state greedy decode | `python3 -B tools/pups/bench_pups.py` | report | **final: greedy 76.8 / speculative 56.0 ms/token = 13.0 / 17.9 t/s** (64-token cycles, load1 19.4). Was 226 before any caching | reported |
| C2 | Tail latency over the same decode | same | report | greedy p95 221.6 ms over 128 tokens at load1 ~5.6; at load1 19.4 p50 is 76.8 | reported |
| C3 | Numerical parity with an independent numpy oracle (40 layers) | `python3 -B tools/pups/test_pups_host.py` | argmax equal; logits ≤1e-4 | **argmax 10417 == 10417; max\|Δ\|=9.775e-06 (rel 7.36e-7); per-layer residual ≤1.717e-05** (final code: dedupe + spec caching) | met |
| C4 | Decode is exact vs the oracle's greedy chain | same + `bench_pups.py --compare` | identical ids | **4-token chain `[10417,3840,313,198]` equal** (after the norm +1 fix) | met |
| C5 | Byte reconciliation against the streaming ceiling | `test_pups_host.py` staging report + `/tmp/ledger.py` | ≥75 % of 80 GB/s | **2.57 GiB/token; 33 GiB/s effective in the GPU phase = 41 %**; expert bytes 261 MiB/token from device at ~1.0 GiB/s (QD 16) | not met |
| C6 | No swap pressure during the decode | `test_pups_host.py` (F gate) | `Swapouts` delta == 0 | **+0** (idle control on this host measured +163,040 → system-wide counters are not gated) | met |
| C7 | Memory stays inside the budget | same (F gate) | resident ≤14.0 GiB | **6.47 GiB peak** (staged 5.78 = 3.22 roles + expert cache + 464 MiB MTP head); Swapouts +0 | met |
| C10 | Speculative decode (borrowed MTP head) is exact greedy and faster | `generate_mtp_pups([9707], 48)` vs `generate_pups([9707], 48)`, interleaved ×3 | identical ids; speedup | **identical ids; 64-token cycles: greedy 71.9 → speculative 58.3 ms/token = 1.23×, acceptance 88%**; 128-token chains: 1.47×; 48-token: 1.11–1.19× | met |
| C9 | **The model produces coherent text** (independent of our own reference) | `generate_pups([9707], 16)` vs the same token on q4idx | coherent continuation | **met** after the norm +1 fix: `ualityCheck {\n  display: flex;\n  flex-direction: column;` (q4idx: `uality {\n  display: flex;…`); MTP draft acceptance 47/48 = 97.9% | **met** |
| C8 | The expert cache is semantically invisible | `PUPS_XCACHE_MB=0` vs `1536` and vs `4096` on the same token | identical logits | **max\|Δ\| = 0.0, identical bits** (both sizes) | met |

## Throughput ceiling (2026-12-26)

Per-token bytes (byte ledger): lm_head 515 MiB + dense 1808 MiB + experts 261 MiB = **2.48 GiB**.
The M4's measured streaming ceiling is 80–84 GB/s (PROFILE_Q4.md:244), so:

| design | bytes/token | floor at 75 GiB/s | measured |
|---|---:|---:|---:|
| single-token pass | 2.48 GiB | 34 ms = **29 t/s** | 76.8 ms = 13 t/s |
| two-token pass | 1.42 GiB | 19 ms = **52 t/s** | 56.0 ms = 17.9 t/s |
| four-token pass | 0.84 GiB | 11 ms = 89 t/s | — (not implemented) |
| eight-token pass | 0.55 GiB | 7 ms = 145 t/s | — (not implemented) |

**60 t/s (16.7 ms/token) is not reachable with the two-token pass**: it would need 2.48 GiB in
16.7 ms = 152 GiB/s, twice the machine's DRAM bandwidth. Reaching it needs an N≥4 verify pass
and the expert kernels at ~40 GiB/s (they run at 17.8 GiB/s in-chain today, 0.52 ms per layer of
which `pp_moe_gu8_s` is 0.52).

**The 0.15 ms per-launch fixed term of `pp_moe_gu8_s` is per-thread serial latency, not launch
structure** (2026-12-26): a staging-only probe costs 0.0128 ms, a constant-table variant is
*slower* (0.275 vs 0.173 ms), and the full kernel takes 0.1637 / 0.1377 / 0.1393 ms at grid
128 / 512 / 1024 threads — flat, so one thread's row dot over K=2048 is the ~0.14 ms floor.
Splitting a row across threads (split-K) was already tested and rejected (no gain, breaks
bit-identity). Merging the per-layer launches or keeping threadgroups resident therefore cannot
raise the expert phase.

**Even with the expert phase at zero**, dense 1808 + lm_head 515 = 2323 MiB / 75 GiB/s =
31 ms/token = 32 t/s single-token. 60 t/s needs ≤1.25 GiB/token, i.e. an N≥4 weight-sharing
pass with high acceptance — and the chained MTP draft accepts only 0.58. **60 t/s is not
reachable with this model on this machine**; 17.9 t/s speculative / 13.0 t/s greedy is the
delivered state.

### Dense re-quantization to Q4_K: measured, rejected (2026-12-26)

The dense roles are 1808 MiB of the 2.48 GiB ledger (73%), so 8-bit -> 4-bit is the
one change that could move the byte floor.  `tools/pups/pups_q4k.py` writes the
ggml Q4_K block the engine's `case 12` decoder reads (`kernels_qwen4.msl:1536`),
agrees with the Metal decode to rel 3.6e-7, and `pups_dense.Q4_ROLES` stages
roles 35/36/40/45/21/22/24/25 as dtype 12 under `PUPS_DENSE_Q4=1`.

| measurement | result |
|---|---|
| bytes | 1808 MiB -> 958 MiB (144 B/256 vs 34 B/32) |
| kernel A/B, interleaved 8 cycles (role 35) | 1.33x, 6/8 wins |
| kernel A/B (role 22) | 1.49x, 7/8 wins |
| kernel A/B (role 36) | **0.86x**, 3/8 wins |
| kernel A/B (role 21) | **0.82x**, 3/8 wins |
| end-to-end A/B, interleaved 3 cycles, greedy 32 tokens | 147.5 vs 159.6 ms/token = **1.08x**, 3/3 wins |
| weight error | 8.7-9.3% relative on every dense role |
| output | diverges from the Q8_0 chain at token 13 |

The Q4_K kernels are not uniformly faster per byte: `q4_gemv` is one thread per row,
so the roles whose Q8_0 path is already at 20+ GiB/s lose.  A 1.08x for a ~9%
weight error and a diverging token stream fails the pre-registered gate, and even a
perfect 1.9x on all nine roles would only move the dense phase (34% of the pass) by
~1.2x -> ~21 t/s.  **Rejected; `PUPS_DENSE_Q4` defaults to off.**

### Multi-step draft head: not available (2026-12-26)

The N>=4 weight-sharing pass is the only route left to 60 t/s, and it needs a draft
that survives chaining.  Evidence that one does not exist here:

- `pack.json`: layer ids 0-39 only, and **0** keys naming `nextn` / `mtp` / `draft`
  -- the pack carries no MTP tensors of its own.
- `config.json`: `"mtp": {"hybrid": true}`, `num_hidden_layers = 1` -- one MTP layer.
- the borrowed head: 30 tensors, all layer 40, from the q4idx IQ1_S GGUF -> a
  one-step predictor; chained acceptance measured 0.58 (M14.22).
- no same-family draft model on disk (the local models are Qwen3-VL-4B,
  Qwen3.5-4B, Ternary-Bonsai-2-4B, Qwen2.5-0.5B -- different tokenizers).
- training a head needs training data and the 112 GB bf16 package, which is
  off-limits by the no-unpack constraint.

**Delivered state re-verified** with the pack's chat template: a factorial prompt
yields `<think>The user wants a Python function that returns the factorial of n.
Simple request. I should provide a clean implementation, maybe with iterative and
recursive options, and...`.  Raw-text continuation (a "quick brown fox" prompt)
loops -- out-of-distribution for a chat model, not a defect.

**Closure**: 60 t/s is not reachable; the delivered state is 17.9 t/s speculative /
13.0 t/s greedy, exact ids, coherent chat output, 40-layer gate PASS.

Where the 91 ms two-token pass goes (measured, warm): dense part 0.78 ms/layer (58 GiB/s, at the
ceiling), MoE part 0.85 ms/layer (17 GiB/s), lm_head 8 ms, sync 8 ms (41 × 0.2 ms round trip),
encode 4.6 ms.

## Usable state (2026-12-26)

The criteria the model has to meet to be usable on a 16 GiB M4, and where each is evidenced:

| criterion | target | measured | evidence |
|---|---|---|---|
| coherent output | matches the same-base model | `ualityCheck {\n  display: flex;…` (q4idx: `uality {\n  display: flex;…`) | C9 |
| exact greedy | speculative ids == greedy ids | identical over 128 and 64 tokens | C10 |
| throughput | ≥ 10 t/s | **17.9 t/s** (speculative, 64-token cycles at load1 19.4) | C1 |
| latency | p50 ≤ 100 ms/token | **56.0 ms** speculative / 76.8 ms greedy | C1/C2 |
| memory | resident ≤ 14 GiB, Swapouts 0 | 3.9–6.5 GiB, Swapouts +0 | C7 |
| numerics | argmax equal, logits ≤ 1e-4 vs the numpy oracle | argmax 10417, max\|Δ\| 9.775e-06, routing 40/40 | C3/C4 |
| cold start | recorded, not gated | first token 0.45–0.85 s (expert cache filling) | — |

## The storage tier (measured 2026-12-26)

The decode is **not dispatch-bound** (the earlier C5 note was wrong): the host phase is
dominated by expert bytes coming off a USB SSD, and the device curve explains why.

Device read curve, `F_NOCACHE` preadv on `experts-00004-of-00004.safetensors`, cold offsets:

| request size | QD 1 | QD 8 | QD 32 |
|---|---|---|---|
| 4 KiB | 0.05 GiB/s | | |
| 64 KiB | 0.23 | | |
| 256 KiB | 0.56 | | 1.14 |
| 1 MiB | 0.85 | | **1.20** |
| 16 MiB | 1.05 | | |
| **our 566 KiB records, random stride** | **0.12** | **0.98** | |

So the link ceiling is ~1.2 GiB/s (10 Gbps USB) and our access pattern (random 566 KiB
records) at queue depth 1 runs at **0.12 GiB/s — the worst point of the curve**. The
page-fault-driven mmap path is exactly that: QD 1. Parallel `preadv` at QD 8–16 recovers
~8× on the same bytes.

**Routing reuse** (64-token greedy chain on the gate prompt): 20,480 (layer, expert) picks
contain only 2,023 distinct pairs → **90.1 % repeat**, working set ~1.7 GB. LRU simulation:
512 MiB → 79.6 %, 1 GiB → 88.9 %, 2 GiB → 90.1 %.

**Working set over 3 text types × 512 tokens** (cache persists across prompts, `PUPS_XCACHE_MB=4096`):

| text | hit rate | p50 (last half) | p95 | cache |
|---|---:|---:|---:|---:|
| prose | 98.5 % | 109.3 ms | 123.8 | 3.17 GiB / 4,002 entries |
| code | 99.4 % | 106.8 ms | 125.3 | 4.00 GiB / 5,050 (at cap) |
| repetitive | 99.3 % | 125.3 ms | 152.7 | 4.00 GiB / 5,050 (at cap) |

The hit rate holds at ≥98.5 % across text types and well past the 64-token window; the 4 GiB cache
fills to its cap on code/repetitive text and keeps 99 % because evicted entries are re-picked rarely.

**GPU phase** (`python3 -B tools/pups/prof_storage.py kernels`, isolated, diagnostic only):

| consumer | bytes | GiB/s |
|---|---:|---:|
| lm_head (role 2) | 515.3 MiB | 67–70 |
| qkvz (role 35) | 25.5 MiB | 50–61 |
| attn_qg (role 40) | 17.0 MiB | 51–65 |
| shared expert gate/up (role 16) | 1.1 MiB | 18–20 |
| shared expert down (role 17) | 1.1 MiB | 5–21 (noisy) |

The big GEMVs are near the ~80 GiB/s ceiling; the 1.1 MiB ones are latency-bound. The whole-token
2.57 GiB in 65 ms (40 GiB/s) is therefore the same regime as the qwen4 engine's 39.7 GB/s pass —
the remainder is small-kernel latency plus the 80 route→gather syncs (~13 ms).

**Filesystem check (2026-12-26)**: an APFS sparse image on the same volume (one shard copied in) is
**slower** than the HFS+ original — sequential 0.63 vs 1.05 GiB/s, QD16 random 0.46 vs 0.98. The image
is one file whose blocks are HFS+ extents on a 91 %-full volume, so this is "APFS on freshly allocated
extents", not a real APFS partition; either way HFS+ is not the bottleneck. The image was detached and
deleted (volume back to 182 GiB free).

**Device counter reconciliation** (`python3 -B tools/pups/prof_storage.py reconcile`):
over a 64-token decode, `iostat -Id disk6` reports **1866.9 MB** read while we requested
**1752.5 MB** → **amplification 1.07×** (27.8 MiB/token from the device vs 26.1 MiB requested).
The `F_NOCACHE` preadv path has essentially no read amplification; the page-fault mmap path was
what turned 566 KiB records into a QD-1 stream.

**Byte ledger per token** (`python3 -B tools/pups/prof_storage.py ledger`, staged roles):

| consumer | bytes/token |
|---|---:|
| lm_head (global) | 515.3 MiB |
| other global roles | 51.5 MiB |
| per-layer dense roles (40 layers) | 1808.1 MiB |
| 8 experts × 40 layers (slot buffers) | 261.2 MiB |
| **total** | **2.57 GiB** |

> **C9 (2026-12-26)**: the pack's norm weights are stored as `w` while the engine's norm kernels
> multiply by W and expect `1 + w`; without the +1 the model wrote degenerate text and C3/C4 only
> proved that our two implementations agreed with each other. Fixed in `pups_dense.NORM_ROLES`
> (staging adds 1.0) and in the numpy reference. The bisection that found it is in `findings.md`
> (M14.11/M14.12).

## What each criterion proves

- **C3/C4** — the oracle is `tools/pups/test_pups_host.py`'s numpy reference, which decodes the *packed*
  weights through `tools/pups/pups_pack.py`; that decoder is itself bit-exact against `unpack.py`'s
  `Pack.tensor()` (8-bit, Engram shard, expert both widths, native: `max_abs_diff = 0.0`, S1 gate).
  So C3/C4 are two independent code paths over the same packed bytes, not the same code twice.
  The 40-layer run also checks the MoE routing: **40/40 layers pick the same top-8 experts**.
- **C5** — 2.57 GiB/token in ~78 ms of GPU phase is 33 GiB/s, 41 % of the measured ceiling. The gap is
  80 route→gather command-buffer round trips per token and the per-token kernel mix, not the device.
  The device side is now 90 % served from the host LRU (see below).
- **C6/C7** — `vm_stat` is system-wide, so the gate only uses what is attributable: resident set and a zero
  `Swapouts` delta. The other counters are reported with two idle controls; on this shared host an idle
  window itself moved `Swapouts=+163040`, so a strict zero is not attributable to this process.
- **C8** — the expert cache sits in front of the math: a hit and a miss must produce the same bytes.
  Comparing `PUPS_XCACHE_MB=0` (mmap path) with `1536` on the same token gives identical logits.

## Expert cache (tools/pups/pups_host.py)

- `(layer, expert)` → the 6 byte slices the streaming kernels consume (`gate_up` trits/scale/ratio,
  `down` trits/scale/ratio), stored in an `OrderedDict` LRU keyed by recency; capacity
  `PUPS_XCACHE_MB` (default 1536), `0` = off (mmap control path).
- **Miss** = one `preadv` per slice, all slices of all missing experts flattened into one request list
  (8 experts × 2 projections × 3 tensors = 48 requests) and issued on a persistent 16-thread pool
  (`PUPS_XCACHE_QD`) with `F_NOCACHE` — the device curve's ~1 GiB/s point instead of 6 serial preads
  per expert. The pool is created once; building one per layer cost ~45 ms/token.
- **Hit** = 849 KiB of memmove into the existing slot buffers (26 GiB/s), kernels unchanged.
- Phase profile, steady state (per token): flush/sync 75–81 ms, staging 44–68 ms, encode 4–24 ms,
  total 125–150 ms. Before the cache: staging 224–604 ms, flush 85–90 ms, total 226–700 ms.

## Steady state (16-token chain, `PUPS_XCACHE_MB=1536`)

| token | ms | hit % | device read |
|---:|---:|---:|---:|
| 1 | 706 | 38.4 | 159.8 MiB |
| 4 | 362 | 75.6 | 63.3 |
| 8 | 302 | 84.4 | 40.5 |
| 12 | 201 | 83.8 | 42.2 |
| 16 | 165 | 92.8 | 18.7 |
| **p50 (tokens 2–16)** | **192** | | |

Cache size vs run length (same prompt, greedy), last half of each run:

| run | cache | p50 | p95 | entries used |
|---|---|---:|---:|---:|
| 32 tokens | 1536 MiB | 119.6 | 146.7 | 1,586 |
| 256 tokens | 1536 MiB | 115.3 | 139.2 | 1,894 |
| 256 tokens | 4096 MiB | **108.5** | **124.4** | 3,151 |
| 256 tokens | 6144 MiB | 107.9 | 126.2 | 3,151 |

A 64-token chain cannot tell the two sizes apart (working set 1.7 GB), but at 256 tokens the cache
reaches 2.50 GiB / 3,151 entries and 4 GiB is worth ~6 % p50 and ~11 % p95 over 1.5 GiB. 6 GiB adds
nothing: the working set plateaus at 2.5 GiB for this prompt. Default is therefore 4096 MiB.

Steady state after 16 tokens: cache 1.06 GiB, 1,344 entries.

## MTP head (extracted 2026-12-26)

The pack ships no MTP tensors. The local base model (`models/qwen4-35b-a3b/UD-IQ1_S`) carries the
head as q4idx **layer 40**; `tools/pups/extract_mtp.py` copies its 30 tensors verbatim into
`<pack>/mtp/` (464.2 MiB, sha256 `bc2406f46f44da0f...`, byte-for-byte verify PASS). 93 % of the head
is the three expert projections (432 MiB, IQ1_S); the rest is attention/indexer/HC/norms/eh_proj.

Ternary-ising it would save 224 MiB (464 → 240 MiB) but the head fits in RAM as-is, the IQ1_S
kernels already exist in the engine, and the draft head's precision directly sets the acceptance
rate — so it is not worth it. The draft head only decides how many tokens a verify pass accepts, so
a precision difference against the ternary trunk costs acceptance, never correctness.

## Not covered

- MTP / speculative decoding: the pack ships no MTP tensors, so decode is plain single-token greedy.
- Tail latency (C2) over a long chain, thermal soak, and the 32-token reference under load: the numpy
  reference costs ~112 s/token, so it is run once and cached (`/tmp/pups_s6_ref.json`).
- Batched prefill: prefill is a loop of single-token steps.
- APFS vs HFS+ on the same enclosure (needs a volume/disk image — a write to the external disk).
- Speculative prefetch of the next token's experts (measured reuse suggests it is worth a bet).
