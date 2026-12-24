# Qwen4 Metal — verification scorecard

The goal is a **falsifiable** definition of "usable", so that a claim like "Qwen4 runs at ~34 ms/token"
can be checked by someone else instead of taken on trust. Every criterion below is one command, and
every number is reproducible on the same hardware + commit.

Hardware: Apple M4, 16 GB, macOS (darwin 27.2.0). Model: Qwen4-35B-A3B (`qwen4exp`) packed by
`qwen4_pack.py` into the `q4idx` mmap sidecar. Decode path: MTP speculative decoding, greedy, one
`MTLCommandBuffer` per round.

Run everything from `01-qwen3-inference/arm64/metal`.

## Criteria

| # | Criterion | Command | Target | Current | Status |
|---|---|---|---|---|---|
| C1 | Median per-token latency over a 128-token decode | `python3 bench_qwen4.py long -n 128` | p50 ≤ 30 ms | **39.97 ms** | not met |
| C2 | Tail latency over the same decode | same | p95 ≤ 40 ms | **50.02 ms** | not met |
| C3 | CPU reference parity (independent implementation + independent arithmetic) | `python3 bench_qwen4.py oracle` | 40-layer parity, greedy ids match, `pos ≥ CTX` rejected | PASS (top1 gap 1.727, 6 greedy ids match) | met |
| C4 | Speculative decoding is exact vs greedy | `python3 bench_qwen4.py oracle` | identical ids for 32 tokens | PASS (32 tokens, 1.38x, 15/17) | met |
| C5 | Byte reconciliation against the streaming ceiling | `python3 bench_qwen4.py roofline` | ≥ 75 % of the measured 60.9 GB/s ceiling | **59.6 %** (2.005 GB/pass, 36.3 GB/s) | not met |
| C6 | No thermal drift | `python3 bench_qwen4.py soak -m 30` | drift within ±5 %, no scheduler limit | 3 min pilot −3.6 %; 10 min −7.0 % (load falling 6.7→3.1), `pmset` clean | pilot met |
| C7 | Measurement noise is stated, not hidden | `python3 bench_qwen4.py noise -n 5` | report spread | median 34.575, spread 3.0 % (best-of-3 statistic) | met |

`C1/C2` are measured on a single 128-token decode (67 verify passes), timing each `forward2` and
`_mtp_draft` separately, so the number excludes prompt prefill and does not use best-of-N. The frozen
benchmark's `34.2 ms/token` is a best-of-3 figure for a 16-token window and is optimistic: the same code
sits at p50 40 / p95 50 ms/token over a longer window.

## What each criterion actually proves

* **C3/C4** — the CPU path (`test_q4exp_model.py`) is a separate implementation with different arithmetic
  (numpy, fp32, different summation order). Agreement on the 40-layer forward, the greedy token ids and
  the per-op bit-exact dequant/projection checks is the strongest oracle available here; it is not a
  third-party implementation (see limitations).
* **C5** — the byte ledger is derived from the model index (dtype, shape, row bytes) rather than written
  by hand, and compared against the *measured* streaming ceiling of this GPU. It says the decode pass
  must move ~2.0 GB and currently achieves 60 % of the ceiling; the remaining gap is attributed in
  `findings.md` (low-bit block transaction efficiency, QSA small-op latency chain).
* **C6/C7** — a 3 % spread on the best-of-3 statistic and 13 % cross-session drift is why every
  optimization decision in this repo is judged by an interleaved A/B median
  (`bench_qwen4.py ab`), not by comparing two sessions' headline numbers.

## Limitations (recorded deliberately)

* **No third-party oracle.** llama.cpp / MLX cannot run this architecture (GDN + QSA are non-standard,
  and the weights live in a custom `q4idx` sidecar), so the oracle is the repo's own CPU reference.
  A genuinely independent check would require exporting to a format a second engine supports.
* **No hardware byte counters.** Apple GPUs do not expose DRAM byte counters to applications, `xctrace`
  has no Metal template on this machine, and `powermetrics` needs root. C5 therefore reconciles three
  software-visible quantities (index-derived bytes, wall time, measured ceiling) instead of hardware
  counters.
* **Latency depends on the workload**, through the speculative accept rate: 0.78 on the 16-token
  benchmark window, 0.91-0.94 on longer continuations of the same prompt. `long` and `soak` report
  accept and tokens/round next to ms/token so the two effects are not confused.

## Baseline for regressions

`a601e5f` — 8-block unrolled hc down (bit-exact). `checks.sh` green, all criteria above measured at that
commit.

## Hazard

`log_experiment(status="discard")` reverts the **entire working tree**. Uncommitted work (this file, the
bench) is destroyed by a discard — commit or copy it out before logging a discard.
