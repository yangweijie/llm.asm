# Pack-of-Pups 不解包运行 — verification scorecard

Model: `LoyalAI/Pack-of-Pups` (Qwen4-35B-A3B ternary MoE), run **directly from its packed files**
(11 safetensors + 128 `lookup/*.tern`); `unpack.py` is never executed and no 112 GB bf16 folder is written.
Hardware: Apple M4, 16 GiB, macOS (darwin 27.2.0). Engine: this repo's Metal kernels + `tools/pups/`.

Run everything from the repo root.

| # | Criterion | Command | Target | Current | Status |
|---|---|---|---|---|---|
| C1 | Median per-token latency, 32-token greedy decode | `python3 -B tools/pups/bench_pups.py --compare /tmp/pups_s6_ref.json` | report | **244.3 ms/token** (load1 7.39, 1276 dispatches/token) | reported |
| C2 | Tail latency over the same decode | same | report | not measured | not run |
| C3 | Numerical parity with an independent numpy oracle (40 layers) | `python3 -B tools/pups/test_pups_host.py` | argmax equal; logits ≤1e-4 | **argmax 96932 == 96932; max\|Δ\|=1.81e-5 (rel 1.58e-6); per-layer residual ≤5.19e-6** | met |
| C4 | Decode is exact vs the oracle's greedy chain | same + `bench_pups.py --compare` | identical ids | **4-token chain `[96932,14981,1698,660]` equal; 32-token chain equal** | met |
| C5 | Byte reconciliation against the streaming ceiling | `test_pups_host.py` staging report | ≥75 % of 80 GB/s | **≈2.5 GB/token, 10.2 GB/s = 13 %** (dispatch-bound, not bandwidth-bound) | not met |
| C6 | No swap pressure during the decode | `test_pups_host.py` (F gate) | `Swapouts` delta == 0 | **+0** (idle control on this host measured +163,040 → system-wide counters are not gated) | met |
| C7 | Memory stays inside the budget | same (F gate) | resident ≤14.0 GiB | **4.79 GiB peak** (staged 4.03) | met |

## What each criterion proves

- **C3/C4** — the oracle is `tools/pups/test_pups_host.py`'s numpy reference, which decodes the *packed*
  weights through `tools/pups/pups_pack.py`; that decoder is itself bit-exact against `unpack.py`'s
  `Pack.tensor()` (8-bit, Engram shard, expert both widths, native: `max_abs_diff = 0.0`, S1 gate).
  So C3/C4 are two independent code paths over the same packed bytes, not the same code twice.
  The 40-layer run also checks the MoE routing: **40/40 layers pick the same top-8 experts**.
- **C5** — bytes are the dense staged roles (2.32 GiB) plus 8 experts/layer plus the Engram rows touched.
  244 ms/token for ~2.5 GB is 10.2 GB/s, i.e. 13 % of this GPU's measured streaming ceiling: the host is
  **dispatch/latency bound** (1276 dispatches/token), which is where the next optimization belongs.
- **C6/C7** — `vm_stat` is system-wide, so the gate only uses what is attributable: resident set and a zero
  `Swapouts` delta. The other counters are reported with two idle controls; on this shared host an idle
  window itself moved `Swapouts=+163040`, so a strict zero is not attributable to this process.

## Not covered

- MTP / speculative decoding: the pack ships no MTP tensors, so decode is plain single-token greedy.
- Tail latency (C2), thermal soak, and the 32-token reference under load: the numpy reference costs
  ~112 s/token, so it is run once and cached (`/tmp/pups_s6_ref.json`).
- Batched prefill: prefill is a loop of single-token steps.
