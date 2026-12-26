#!/usr/bin/env python3
"""S6 gate: >=32-token greedy decode of Pack-of-Pups on Metal, timed, vs numpy.

The prompt comes from the pack's own `tokenizer.json` (`qwen4_text.Tokenizer`),
so the chain the model is asked to continue is the chain its tokenizer produced.
The decode is greedy (`pups_host.PupsMetal.forward_pups`).  With `--mtp` it
runs the speculative path (`generate_mtp_pups`) using the MTP head extracted
into `<pack>/mtp/` by tools/pups/extract_mtp.py; the ids are the same greedy
chain, only the number of verify passes changes.

The oracle is the S5 numpy reference, imported from `test_pups_host.Ref` --
not re-derived here and not compared against any `q4idx` WANT sequence.

Modes:
    python3 -B tools/pups/bench_pups.py                     # Metal chain + timing
    python3 -B tools/pups/bench_pups.py --ref R.json        # numpy chain -> R.json
    python3 -B tools/pups/bench_pups.py --compare R.json    # ids vs a saved chain
    python3 -B tools/pups/bench_pups.py --ref R.json --compare R.json   # both

`--ref` runs in its own process (the reference keeps its own weights resident, so
sharing the RSS would corrupt the latency figure) and rewrites `R.json` after
every token, so a long reference run survives an interruption.

Options: --n N (default 32, must be >= 32 for the gate), --prompt TEXT,
--ids a,b,c (explicit prompt ids), --pack DIR.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METAL = ROOT / "01-qwen3-inference" / "arm64" / "metal"
sys.path.insert(0, str(METAL))
sys.path.insert(0, str(HERE))

from pups_pack import DEFAULT  # noqa: E402

GATE_N = 32
DEFAULT_PROMPT = "The quick brown fox jumps over 13 lazy dogs."


def arg(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def load1():
    return float(os.getloadavg()[0])


def eos_id(folder):
    c = json.loads((pathlib.Path(folder) / "config.json").read_text())
    return int(c.get("text_config", c).get("eos_token_id", 248044))


def resolve_prompt(folder):
    """Prompt ids: `--ids` verbatim, else the pack tokenizer on `--prompt`."""
    raw = arg("--ids")
    if raw is not None:
        return [int(t) for t in raw.split(",") if t.strip()]
    text = arg("--prompt", DEFAULT_PROMPT)
    from qwen4_text import Tokenizer
    tok = Tokenizer.from_tokenizer_json(pathlib.Path(folder) / "tokenizer.json")
    return tok.encode(text)


def save(path, obj):
    path = pathlib.Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# numpy chain (S5 reference, its own process)
# ---------------------------------------------------------------------------
def run_ref(prompt, n, path):
    from test_pups_host import Ref, RefState

    R, st = Ref(), RefState()
    t0 = time.perf_counter()
    logits = None
    for pos, t in enumerate(prompt):
        logits = R.forward(st, t, pos)["logits"]
    t_prefill = time.perf_counter() - t0
    pos, ids, ms = len(prompt), [], []
    for _ in range(n):
        t = int(np.argmax(logits))
        if t == R.eos:
            break
        ids.append(t)
        t1 = time.perf_counter()
        logits = R.forward(st, t, pos)["logits"]
        ms.append(1000.0 * (time.perf_counter() - t1))
        pos += 1
        save(path, {"prompt": list(prompt), "ids": ids, "n": n, "backend": "numpy",
                    "ms_per_token": float(np.mean(ms)) if ms else None,
                    "ms_per_token_max": float(np.max(ms)) if ms else None,
                    "prefill_s": t_prefill, "load1": load1()})
        print(f"  numpy token {len(ids):3d}/{n} id={t} {ms[-1]:.0f} ms "
              f"(mean {np.mean(ms):.0f} ms)", flush=True)
    print(f"numpy chain: {len(ids)} ids, {np.mean(ms):.0f} ms/token mean "
          f"(prefill {t_prefill:.1f}s) -> {path}")
    return 0


# ---------------------------------------------------------------------------
# Metal chain
# ---------------------------------------------------------------------------
def run_metal(prompt, n, eos, mtp=False):
    from pups_host import PupsMetal

    t0 = time.perf_counter()
    host = PupsMetal()
    t_build = time.perf_counter() - t0
    if mtp:
        t1 = time.perf_counter()
        ids, stats = host.generate_mtp_pups(prompt, n, stop_ids={eos})
        dt = 1000.0 * (time.perf_counter() - t1)
        return ids, [dt / max(len(ids), 1)] * len(ids), 0, t_build, stats
    host.reset()
    logits = None
    for pos, t in enumerate(prompt):
        logits = host.forward_pups(int(t), pos)["logits"]
    pos, ids, ms, nd = len(prompt), [], [], 0
    for _ in range(n):
        t = int(np.argmax(logits))
        if t == eos:
            break
        ids.append(t)
        t1 = time.perf_counter()
        r = host.forward_pups(t, pos)
        logits, nd = r["logits"], r["dispatches"]
        ms.append(1000.0 * (time.perf_counter() - t1))
        pos += 1
    return ids, ms, nd, t_build, None


def main():
    args = sys.argv[1:]
    folder = pathlib.Path(arg("--pack", DEFAULT))
    n = int(arg("--n", GATE_N))
    prompt = resolve_prompt(folder)
    ref_path = arg("--ref")
    cmp_path = arg("--compare")
    if "--ref-only" in args:                      # the subprocess entry point
        return run_ref(prompt, n, ref_path)

    print(f"warm-up: {int(arg('--warm', 32))} tokens (untimed, fills the expert cache)")
    print(f"prompt: {len(prompt)} ids {prompt[:12]}{'...' if len(prompt) > 12 else ''}")
    ids, ms, nd, t_build, stats = run_metal(prompt, n, eos_id(folder), mtp="--mtp" in args)
    dt = sum(ms)
    print(f"METRIC ms_per_token={dt / max(len(ids), 1):.1f}")
    print(f"METRIC load1={load1():.2f}")
    extra = ""
    if stats:
        extra = (f", accept {stats['accepted']}/{stats['drafts']} = "
                 f"{stats['accepted'] / max(stats['drafts'], 1) * 100:.0f}% "
                 f"({stats['rounds']} verify passes)")
    print(f"metal: {len(ids)}/{n} ids, {dt / 1000:.2f}s for the chain "
          f"({dt / max(len(ids), 1):.0f} ms/token, {nd} dispatches/token{extra}, "
          f"host built in {t_build:.1f}s), load1 {load1():.2f}")
    print(f"metal ids={ids}")

    if ref_path:
        cmd = [sys.executable, "-B", str(HERE / "bench_pups.py"), "--ref-only",
               "--ref", ref_path, "--n", str(n), "--ids",
               ",".join(str(t) for t in prompt)]
        if "--pack" in args:
            cmd += ["--pack", str(folder)]
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        print(f"reference process {time.perf_counter() - t0:.0f}s")

    if cmp_path:
        ref = json.loads(pathlib.Path(cmp_path).read_text())
        if [int(t) for t in ref["prompt"]] != prompt:
            print(f"FAIL compare: reference was built from a different prompt "
                  f"({len(ref['prompt'])} ids)")
            return 1
        rids = [int(t) for t in ref["ids"]]
        same = len(ids) == len(rids) and all(a == b for a, b in zip(ids, rids))
        bad = next((i for i, (a, b) in enumerate(zip(ids, rids)) if a != b), None)
        print(f"{'PASS' if same else 'FAIL'} S6 greedy chain: metal {len(ids)} ids vs "
              f"numpy {len(rids)} ids"
              + ("" if same else f", first divergence at {bad}: "
                 f"metal={ids[bad] if bad is not None and bad < len(ids) else None} "
                 f"numpy={rids[bad] if bad is not None and bad < len(rids) else None}"))
        if same and len(ids) < GATE_N:
            print(f"FAIL S6 gate needs >= {GATE_N} tokens, the chain stopped at "
                  f"{len(ids)} (EOS) -- use another --prompt")
            return 1
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
