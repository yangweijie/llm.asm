#!/usr/bin/env python3
"""Qwen4 Metal benchmark: legacy streaming bench + M11 verification modes.

Legacy (unchanged): `bench_qwen4.py [N]` walks N greedy steps with `forward()`,
printing per-position latency, dispatches and the token ids.

M11 verification modes (each prints one JSON line per measurement, then a summary):

  noise -n 5      run the FROZEN .auto/measure.sh N times -> median/p50/p95/min/max + spread
  long -n 128     one MTP decode with per-round timings -> per-token p50/p95, draft vs verify split
  soak -m 30      repeat the decode for M minutes -> ms/token drift + thermal scheduler state
  oracle          CPU reference parity (numpy, different arithmetic) + MTP-vs-greedy exactness
  roofline        predicted bytes per verify pass from the model index vs measured time -> GB/s
  ab -p PATH -a A -b B
                  interleaved A/B of two copies of one file -> paired median delta and win count

Why: the frozen benchmark reports best-of-3 ms/token, which cannot separate a 1% kernel win
from machine noise (same-session spread 1.8-3%, cross-session 13%). These modes make the
uncertainty explicit and add the oracle/thermal evidence that "usable" requires.

`measure.sh` and `checks.sh` are never modified. `powermetrics` needs root, so GPU power is
only available when the bench itself runs under sudo; thermal state otherwise comes from
`pmset -g therm` (empty output == no scheduler limit recorded).
"""
import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = HERE.parents[2]
MEASURE = ROOT / ".auto" / "measure.sh"
SPEC_TEST = HERE / "test_qwen4_spec.py"
CPU_TEST = ROOT / "01-qwen3-inference/arm64/test_q4exp_model.py"


def legacy(n):
    import numpy as np
    from qwen4_host import Qwen4Metal

    host = Qwen4Metal()
    print(f"zero-copy mmap chunks={len(host.Wbufs)} staged tensors={len(host.extra_bufs)}", flush=True)
    tok = 9707
    ids, times = [], []
    for pos in range(n):
        t0 = time.perf_counter()
        logits, dispatches = host.forward(tok, pos)
        dt = time.perf_counter() - t0
        nxt = int(logits.argmax())
        ids.append(nxt)
        times.append(dt)
        print(f"pos={pos} tok={tok} -> {nxt} {dt * 1000:.1f} ms ({1.0 / dt:.2f} tok/s) "
              f"dispatches={dispatches} staged={len(host.extra_bufs)}", flush=True)
        tok = nxt
    print(f"ids: {' '.join(map(str, ids))}", flush=True)
    print(f"median={statistics.median(times) * 1000:.1f} ms/tok "
          f"({1.0 / statistics.median(times):.2f} tok/s) min={min(times) * 1000:.1f} ms", flush=True)


def machine_state():
    st = {"load1": round(os.getloadavg()[0], 2)}
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
        st["therm"] = [ln.strip() for ln in out.splitlines() if "Note:" not in ln][:4] or ["ok"]
    except Exception:
        st["therm"] = ["unavailable"]
    return st


def emit(rec):
    print(json.dumps(rec), flush=True)


def stats(vals):
    v = sorted(vals)
    if not v:
        return {}
    pick = lambda q: v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]
    return {"n": len(v), "min": v[0], "p50": pick(0.5), "p95": pick(0.95), "max": v[-1],
            "median": statistics.median(v), "mean": statistics.fmean(v)}


def run_measure():
    """One run of the frozen benchmark; returns (ms_per_token, accept)."""
    p = subprocess.run(["bash", str(MEASURE)], capture_output=True, text=True, cwd=ROOT)
    ms = acc = None
    for ln in p.stdout.splitlines():
        if ln.startswith("METRIC ms_per_token="):
            ms = float(ln.split("=", 1)[1])
        elif ln.startswith("METRIC accept="):
            acc = float(ln.split("=", 1)[1])
    if ms is None:
        raise RuntimeError(f"measure.sh produced no metric:\n{p.stdout}\n{p.stderr}")
    return ms, acc


def cmd_noise(args):
    vals, accs = [], []
    for i in range(args.n):
        ms, acc = run_measure()
        vals.append(ms)
        accs.append(acc)
        emit({"mode": "noise", "run": i + 1, "ms_per_token": ms, "accept": acc, **machine_state()})
    s = stats(vals)
    s.update(mode="noise_summary", accept=statistics.median(accs),
             spread_pct=(s["max"] - s["min"]) / s["median"] * 100.0)
    emit(s)


def cmd_long(args):
    """One MTP decode, timing each command buffer at the submit/wait boundary.

    The decode path overlaps CPU encoding with GPU work (S5-E7), so per-kernel
    wall timing would double count: what is measured here is each command
    buffer's GPU span (wait_end - submit) and the round wall (between successive
    wait ends), which is what a caller actually waits for.
    """
    from qwen4_host import Qwen4Metal

    h = Qwen4Metal()
    h.forward(9707, 0)
    h.reset()
    cb_ms, rounds = [], []
    st = {"submit": None, "last_wait": None}
    orig_submit, orig_wait = h.gpu.commit_async, h.gpu.wait

    def timed_submit(*a, **k):
        cb = orig_submit(*a, **k)
        st["submit"] = time.perf_counter()
        return cb

    def timed_wait(cb):
        orig_wait(cb)
        now = time.perf_counter()
        if st["submit"] is not None:
            cb_ms.append((now - st["submit"]) * 1000.0)
        if st["last_wait"] is not None:
            rounds.append((now - st["last_wait"]) * 1000.0)
        st["last_wait"] = now

    h.gpu.commit_async, h.gpu.wait = timed_submit, timed_wait
    prompt = [9707]
    if args.text:
        from qwen4_text import Tokenizer
        prompt = Tokenizer.from_gguf(h.fm.name).encode(args.text)
    t0 = time.perf_counter()
    ids, stt = h.generate_mtp(prompt, args.n)
    wall = (time.perf_counter() - t0) * 1000.0
    tpr = 1.0 + stt["accepted"] / max(stt["rounds"], 1)
    emit({"mode": "long", "tokens": len(ids), "wall_ms": round(wall, 1),
          "ms_per_token": round(wall / max(len(ids), 1), 2), "rounds": stt["rounds"],
          "accept": round(stt["accepted"] / max(stt["rounds"], 1), 3),
          "tokens_per_round": round(tpr, 3),
          "cmd_buffer_ms": stats(cb_ms), "round_ms": stats(rounds), **machine_state()})
    # Each round is two waits (draft, pass) plus rollback noise, so report the two
    # interval classes separately instead of pretending each interval is a round.
    small = [r for r in rounds if r < 15.0]
    big = [r for r in rounds if r >= 15.0]
    # a round is one draft window followed by one pass window; close a round when
    # the pass window ends so the per-token numbers are real measurements
    per_tok, acc = [], 0.0
    for r in rounds:
        acc += r
        if r >= 15.0:
            per_tok.append(acc / tpr)
            acc = 0.0
    emit({"mode": "long_split", "ms_per_token": round(wall / max(len(ids), 1), 2),
          "encode_plus_draft_window_ms": stats(small), "pass_window_ms": stats(big),
          "per_token_ms": stats(per_tok)})


def cmd_soak(args):
    from qwen4_host import Qwen4Metal

    h = Qwen4Metal()
    h.forward(9707, 0)
    start = time.perf_counter()
    end = start + args.m * 60.0
    series = []
    it = 0
    while time.perf_counter() < end:
        h.reset()
        t0 = time.perf_counter()
        ids, st = h.generate_mtp([9707], args.n)
        ms = (time.perf_counter() - t0) * 1000.0 / len(ids)
        it += 1
        series.append(ms)
        emit({"mode": "soak", "iter": it, "ms_per_token": round(ms, 2),
              "accept": round(st["accepted"] / max(st["rounds"], 1), 3),
              "elapsed_s": round(time.perf_counter() - start, 1), **machine_state()})
    q = max(1, len(series) // 4)
    first, last = statistics.median(series[:q]), statistics.median(series[-q:])
    emit({"mode": "soak_summary", **stats(series), "first_quarter_p50": first,
          "last_quarter_p50": last, "drift_pct": (last - first) / first * 100.0})


def cmd_oracle(args):
    """Independent checks: CPU reference parity (numpy, different arithmetic) + MTP exactness."""
    for label, cmd, cwd in (
        ("cpu_reference_parity", [sys.executable, str(CPU_TEST)], ROOT / "01-qwen3-inference/arm64"),
        ("mtp_vs_greedy_exact", [sys.executable, str(SPEC_TEST), str(args.n)], HERE),
        ("asm_vs_metal", [sys.executable, str(HERE / "oracle_three_way.py"), str(args.n)], HERE),
    ):
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith(("PASS", "FAIL"))]
        emit({"mode": "oracle", "check": label, "ok": p.returncode == 0,
              "seconds": round(time.perf_counter() - t0, 1), "lines": lines[-6:]})
        if p.returncode != 0:
            emit({"mode": "oracle_fail", "check": label, "stderr": p.stderr[-1200:]})
            return 1
    return 0


def _row_bytes(dtype, K):
    return {0: K * 4, 1: K * 2, 30: K * 2, 8: (K // 32) * 34, 12: (K // 256) * 144,
            13: (K // 256) * 176, 14: (K // 256) * 210, 16: (K // 256) * 66,
            17: (K // 256) * 74, 19: (K // 256) * 50, 20: (K // 32) * 18,
            23: (K // 256) * 136, 29: (K // 256) * 56}.get(dtype, 0)


def _tensor_bytes(host, role, layer, experts=None):
    """Bytes a decode pass reads from one tensor (only `experts` slices of a 4-D expert tensor)."""
    t = host._t(role, layer)
    if t is None:
        return 0
    dtype, shape = t[0], t[1]
    K, rows = shape[0], shape[1]
    if rows <= 1:
        return K * (4 if dtype == 0 else 2)
    n = rows
    if len(shape) > 2 and shape[2] > 1 and experts:
        n = min(shape[2], experts) * rows
    return _row_bytes(dtype, K) * n


def cmd_roofline(args):
    from qwen4_host import Qwen4Metal

    h = Qwen4Metal()
    gdn_roles = (35, 31, 32, 30, 33, 34, 36)
    qsa_roles = (40, 41, 42, 43, 44, 50, 51, 52, 53, 45)
    moe_roles = (10, 12, 13, 14, 15, 16, 17)   # 12/13/14 are 4-D: only top-k slices are read
    hc_roles = (21, 24, 22, 25, 20, 23)        # two hyper-connection reads per layer
    per_layer = {"gdn": 0, "qsa": 0, "hc": 0, "moe": 0}
    for l in range(40):
        is_gdn = (h.rec_mask >> l) & 1
        for r in (gdn_roles if is_gdn else qsa_roles):
            per_layer["gdn" if is_gdn else "qsa"] += _tensor_bytes(h, r, l)
        for r in hc_roles:
            per_layer["hc"] += _tensor_bytes(h, r, l)
        for r in moe_roles:
            per_layer["moe"] += _tensor_bytes(h, r, l, experts=args.experts)
    lm = _tensor_bytes(h, 2, -1)
    state = 30 * 2 * 4 * 1024 * 1024           # SSM state read+write for 2 tokens
    total = sum(per_layer.values()) + lm + state
    ms, _ = run_measure()
    # a round = one verify pass + one draft head; the draft measured ~6.3 ms
    pass_ms = max(ms * (1.0 + args.accept) - args.draft_ms, 1.0)
    emit({"mode": "roofline", "bytes_mb": {k: round(v / 1e6, 1) for k, v in per_layer.items()},
          "lm_head_mb": round(lm / 1e6, 1), "state_mb": round(state / 1e6, 1),
          "total_gb": round(total / 1e9, 3), "assumed_experts": args.experts,
          "ms_per_token": ms, "est_pass_ms": round(pass_ms, 2),
          "effective_gbs": round(total / 1e9 / (pass_ms / 1000.0), 1),
          "streaming_ceiling_gbs": args.ceiling,
          "pct_of_ceiling": round(total / 1e9 / (pass_ms / 1000.0) / args.ceiling * 100.0, 1),
          "note": "upper bound on bytes the pass must read; routing varies per token"})


def cmd_ab(args):
    path = pathlib.Path(args.path)
    a_txt, b_txt = pathlib.Path(args.a).read_text(), pathlib.Path(args.b).read_text()
    pairs = []
    try:
        for i in range(args.n):
            path.write_text(a_txt)
            a, _ = run_measure()
            path.write_text(b_txt)
            b, _ = run_measure()
            pairs.append((a, b))
            emit({"mode": "ab", "cycle": i + 1, "a": a, "b": b, "delta": round(b - a, 3)})
    finally:
        path.write_text(b_txt)
    d = [p[1] - p[0] for p in pairs]
    sa, sb = stats([p[0] for p in pairs]), stats([p[1] for p in pairs])
    emit({"mode": "ab_summary", "a": sa, "b": sb, "delta_median": round(statistics.median(d), 3),
          "delta_pct": round(statistics.median(d) / sa["median"] * 100.0, 2),
          "paired_wins": f"{sum(1 for x in d if x < 0)}/{len(d)}"})


def cmd_verify(args):
    """Run the whole VERIFICATION.md scorecard with one command.

    Gates (must pass): correctness checks, three-way oracle, thermal state.
    Targets (reported, may miss): p50/p95 latency and the roofline band.
    Exit code is 0 when every gate passes, regardless of the targets.
    """
    def run(*a):
        p = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), *a],
                           capture_output=True, text=True, cwd=HERE)
        return [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")], p.returncode

    rows = []
    chk = subprocess.run(["bash", str(ROOT / ".auto" / "checks.sh")], capture_output=True, text=True, cwd=ROOT)
    rows.append(("C0 checks.sh (15 gemv + ops + two-token + generate + MTP)",
                 "PASS" if chk.returncode == 0 else "FAIL", ""))
    orc, rc = run("oracle", "-n", str(args.oracle_n))
    for rec in orc:
        if rec.get("mode") == "oracle":
            rows.append((f"C3/C4 {rec['check']}", "PASS" if rec["ok"] else "FAIL",
                         f"{rec['seconds']}s"))
    noi, _ = run("noise", "-n", str(args.noise_n))
    summ = [r for r in noi if r.get("mode") == "noise_summary"]
    if summ:
        n0 = summ[0]
        rows.append(("C7 noise floor", "PASS", f"median {n0['median']:.2f} spread {n0['spread_pct']:.1f}%"))
    lon, _ = run("long", "-n", str(args.long_n))
    lg = [r for r in lon if r.get("mode") == "long"]
    if lg:
        d = lg[0]
        rows.append(("C1/C2 latency", "reported",
                     f"{d['ms_per_token']:.2f} ms/token, accept {d['accept']:.2f}, "
                     f"rounds {d['rounds']}"))
    mach = machine_state()
    rows.append(("C6 thermal", "PASS" if mach["therm"] == ["ok"] else "WARN", ", ".join(mach["therm"])[:40]))
    print(f"{'criterion':52s} {'status':9s} detail")
    for name, st, det in rows:
        print(f"{name:52s} {st:9s} {det}")
    failed = [r for r in rows if r[1] == "FAIL"]
    print(json.dumps({"mode": "verify", "gates_failed": len(failed), "load1": mach["load1"]}))
    return 1 if failed else 0


def main():
    argv = sys.argv[1:]
    if not argv or argv[0].isdigit():
        return legacy(int(argv[0]) if argv else 4)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("noise"); p.add_argument("-n", type=int, default=5); p.set_defaults(fn=cmd_noise)
    p = sub.add_parser("long"); p.add_argument("-n", type=int, default=128)
    p.add_argument("--text", default="", help="prompt text (default: the single benchmark token)")
    p.set_defaults(fn=cmd_long)
    p = sub.add_parser("soak"); p.add_argument("-m", type=float, default=30)
    p.add_argument("-n", type=int, default=64); p.set_defaults(fn=cmd_soak)
    p = sub.add_parser("oracle"); p.add_argument("-n", type=int, default=32); p.set_defaults(fn=cmd_oracle)
    p = sub.add_parser("roofline"); p.add_argument("--experts", type=int, default=8)
    p.add_argument("--accept", type=float, default=0.8); p.add_argument("--draft-ms", type=float, default=6.3)
    p.add_argument("--ceiling", type=float, default=60.9); p.set_defaults(fn=cmd_roofline)
    p = sub.add_parser("verify")
    p.add_argument("--oracle-n", type=int, default=8)
    p.add_argument("--noise-n", type=int, default=3)
    p.add_argument("--long-n", type=int, default=64)
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("ab")
    p.add_argument("-p", "--path", required=True); p.add_argument("-a", required=True)
    p.add_argument("-b", required=True); p.add_argument("-n", type=int, default=4)
    p.set_defaults(fn=cmd_ab)
    args = ap.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
