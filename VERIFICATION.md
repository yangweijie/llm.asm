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
| C1 | Median per-token latency over a 128-token decode | `python3 bench_qwen4.py long -n 128` | p50 ≤ 30 ms | **32.10 ms** | not met |
| C2 | Tail latency over the same decode | same | p95 ≤ 40 ms | **36.09 ms** | met |
| C3 | Independent implementation parity (numpy reference + ARM64 assembly + Metal) | `python3 bench_qwen4.py oracle` | all three agree; `pos ≥ CTX` rejected | PASS: numpy 40-layer parity (top1 gap 1.727, 6 greedy ids), Metal vs **hand-written `q4exp_model.S`** agree for 8/32 tokens | met |
| C4 | Speculative decoding is exact vs greedy | `python3 bench_qwen4.py oracle` | identical ids for 32 tokens | PASS (32 tokens, 1.38x, 15/17) | met |
| C5 | Byte reconciliation against the streaming ceiling | `python3 bench_qwen4.py roofline` | ≥ 75 % of the measured 60.9 GB/s ceiling | **59.6 %** (2.005 GB/pass, 36.3 GB/s) | not met |
| C6 | No thermal drift | `python3 bench_qwen4.py soak -m 30` | drift within ±5 %, no scheduler limit | 3 min pilot −3.6 %; 10 min −7.0 % (load falling 6.7→3.1), `pmset` clean | pilot met |
| C7 | Measurement noise is stated, not hidden | `python3 bench_qwen4.py noise -n 5` | report spread | median 33.198, spread 6.0 % (best-of-3 statistic) | met |

`C1/C2` are measured on a single 128-token decode (68 rounds), pairing each draft window with its pass
window so the number excludes prompt prefill and does not use best-of-N. Conditions matter: the numbers
above were taken at load1 4.5 (`pmset` clean); the same code measured p50 40.0 / p95 50.0 at load1 ~4.8
with Finder at 99 % CPU, and the frozen benchmark's best-of-3 figure for a 16-token window reads
32.2-33.9 depending on the same drift. Always report `load1` with a latency number.

## What each criterion actually proves

* **C3/C4** — three implementations of the same forward pass are compared: the numpy reference
  (`test_q4exp_model.py`, fp32, different summation order), the hand-written ARM64 assembly
  (`q4exp_model.S`, reached through `oracle_three_way.py`) and Metal. Metal and the assembly agree
  token-for-token on the same `q4idx` weights, which is a genuine cross-implementation check: two
  unrelated code paths, two memory layouts, same output. It is still not a third-party engine (see
  limitations).
* **C5** — the byte ledger is derived from the model index (dtype, shape, row bytes) rather than written
  by hand, and compared against the *measured* streaming ceiling of this GPU. It says the decode pass
  must move ~2.0 GB and currently achieves 60 % of the ceiling; the remaining gap is attributed in
  `findings.md` (low-bit block transaction efficiency, QSA small-op latency chain).
* **C6/C7** — a 3 % spread on the best-of-3 statistic and 13 % cross-session drift is why every
  optimization decision in this repo is judged by an interleaved A/B median
  (`bench_qwen4.py ab`), not by comparing two sessions' headline numbers.

## Limitations (recorded deliberately)

* **No third-party oracle.** llama.cpp / MLX cannot run this architecture (GDN + QSA are non-standard,
  and the weights live in a custom `q4idx` sidecar). The strongest check available is three in-repo
  implementations agreeing (numpy, ARM64 assembly, Metal); a truly external check would need an export
  format a second engine supports.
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
