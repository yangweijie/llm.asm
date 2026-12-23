#!/usr/bin/env python3
"""bench_real.py - CPU vs Metal benchmark for the asm-llm engines.

Runs the CPU arm64 engine and the Apple Metal engine on the same model /
prompt, parses the GEN_TOKENS line from stderr, checks token-for-token
agreement and reports throughput.

CLI of both binaries:
    BIN -m MODEL.asmbin --tokens ID,ID,... -n COUNT --print-tokens

Standard library only.
"""

import argparse
import os
import re
import subprocess
import sys
import time

GEN_RE = re.compile(r"GEN_TOKENS:\s*([0-9,\s]*)")

# Models live in the repo-root models/ directory (gitignored).
_REPO = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_MODELS = os.path.join(_REPO, "models", "qwen3-0.6b")

DEFAULT_MODELS = [
    os.path.join(_MODELS, "model.asmbin"),       # Q8_0
    os.path.join(_MODELS, "model-q4e.asmbin"),   # Q4_0 + Q4 embed/lm_head
    os.path.join(_MODELS, "model-q4ke.asmbin"),  # Q4_K + Q4 embed/lm_head
]

DEFAULT_PROMPT_LENS = [1, 32, 128]
DEFAULT_N = 32
DEFAULT_REPS = 3


# --------------------------------------------------------------------------
# core
# --------------------------------------------------------------------------
def make_prompt(length):
    """Build a comma-separated list of valid token ids of the given length."""
    if length <= 1:
        return "9707"
    return ",".join(str(100 + (i % 50)) for i in range(length))


def _tail(text, n=800):
    text = (text or "").strip()
    if len(text) <= n:
        return text
    return "..." + text[-n:]


def run(binpath, model, prompt, n):
    """Run one generation.

    Returns (elapsed_seconds, token_ids). Raises RuntimeError on failure with
    the tail of stderr included.
    """
    cmd = [
        binpath,
        "-m", model,
        "--tokens", prompt,
        "-n", str(n),
        "--print-tokens",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            "command failed (exit %d): %s\nstderr tail:\n%s"
            % (proc.returncode, " ".join(cmd), _tail(proc.stderr))
        )

    match = None
    for match in GEN_RE.finditer(proc.stderr or ""):
        pass
    if match is None:
        for match in GEN_RE.finditer(proc.stdout or ""):
            pass
    if match is None:
        raise RuntimeError(
            "no GEN_TOKENS line found: %s\nstderr tail:\n%s"
            % (" ".join(cmd), _tail(proc.stderr))
        )

    ids = [int(x) for x in match.group(1).split(",") if x.strip() != ""]
    return elapsed, ids


def run_best(binpath, model, prompt, n, reps):
    """Run `reps` times, keep the fastest elapsed time and its tokens."""
    best_elapsed = None
    best_ids = None
    for _ in range(max(1, reps)):
        elapsed, ids = run(binpath, model, prompt, n)
        if best_elapsed is None or elapsed < best_elapsed:
            best_elapsed = elapsed
            best_ids = ids
    return best_elapsed, best_ids


# --------------------------------------------------------------------------
# reporting helpers
# --------------------------------------------------------------------------
def fmt_rate(n, elapsed):
    if elapsed <= 0:
        return float("inf")
    return n / elapsed


def compare_tokens(a, b):
    return a == b


def report_summary(rows):
    """rows: list of dicts with model, prompt_len, metal_tok_s, cpu_tok_s, match, ms_fwd."""
    print()
    print("=" * 88)
    print("SUMMARY")
    print("=" * 88)
    header = "%-32s %6s %12s %12s %10s %8s %8s" % (
        "model", "plen", "metal tok/s", "cpu tok/s", "metal ms/f", "match", "speedup"
    )
    print(header)
    print("-" * 88)
    for r in rows:
        speedup = (r["metal_tok_s"] / r["cpu_tok_s"]) if r["cpu_tok_s"] else float("inf")
        print("%-32s %6d %12.2f %12.2f %10.3f %8s %7.2fx" % (
            os.path.basename(r["model"]),
            r["prompt_len"],
            r["metal_tok_s"],
            r["cpu_tok_s"],
            r["ms_fwd"],
            "OK" if r["match"] else "DIFF",
            speedup,
        ))
    print("-" * 88)
    all_ok = all(r["match"] for r in rows)
    print("token agreement: %s" % ("ALL MATCH" if all_ok else "MISMATCH"))
    print("=" * 88)


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------
def do_check_only(models, prompt_lens, n, bin_metal, bin_cpu):
    ok = True
    print("%-28s %6s %-9s %-9s %s" % ("model", "plen", "metal", "cpu", "status"))
    print("-" * 78)
    for model in models:
        for plen in prompt_lens:
            prompt = make_prompt(plen)
            m_elapsed, m_ids = run(bin_metal, model, prompt, n)
            c_elapsed, c_ids = run(bin_cpu, model, prompt, n)
            match = compare_tokens(m_ids, c_ids)
            if not match:
                ok = False
            print("%-28s %6d %-9s %-9s %s" % (
                os.path.basename(model),
                plen,
                "%d tok" % len(m_ids),
                "%d tok" % len(c_ids),
                "MATCH" if match else "MISMATCH",
            ))
            if not match:
                print("    metal tokens: %s" % ",".join(map(str, m_ids)))
                print("    cpu   tokens: %s" % ",".join(map(str, c_ids)))
    print("-" * 78)
    print("check-only result: %s" % ("ALL MATCH" if ok else "MISMATCH FOUND"))
    return 0 if ok else 1


def do_bench(models, prompt_lens, n, reps, bin_metal, bin_cpu):
    rows = []
    print("%-24s %5s %10s %10s %10s %10s %10s %7s" % (
        "model", "plen", "metal t/s", "cpu t/s", "metal ms/f", "cpu ms/f", "tokens", "match"
    ))
    print("-" * 100)
    for model in models:
        for plen in prompt_lens:
            prompt = make_prompt(plen)
            m_elapsed, m_ids = run_best(bin_metal, model, prompt, n, reps)
            c_elapsed, c_ids = run_best(bin_cpu, model, prompt, n, reps)
            match = compare_tokens(m_ids, c_ids)
            total_forwards = plen + n
            m_rate = fmt_rate(n, m_elapsed)
            c_rate = fmt_rate(n, c_elapsed)
            ms_fwd = (m_elapsed / total_forwards) * 1000.0 if total_forwards > 0 else 0.0
            print("%-24s %5d %10.2f %10.2f %10.3f %10.3f %10s %7s" % (
                os.path.basename(model),
                plen,
                m_rate,
                c_rate,
                ms_fwd,
                (c_elapsed / total_forwards) * 1000.0 if total_forwards > 0 else 0.0,
                "%d/%d" % (len(m_ids), len(c_ids)),
                "OK" if match else "DIFF",
            ))
            rows.append({
                "model": model,
                "prompt_len": plen,
                "metal_tok_s": m_rate,
                "cpu_tok_s": c_rate,
                "ms_fwd": ms_fwd,
                "match": match,
            })
    report_summary(rows)
    return 0


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------
def parse_args(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    default_metal = os.path.join(here, "build", "asm-llm-metal")
    default_cpu = os.path.normpath(os.path.join(here, "..", "build", "macos", "asm-llm"))
    # The Q4 build (Q4=1) loads Q8_0 v1/v2 as well as Q4_0/Q4_K v4 models.
    q4_cpu = os.path.normpath(os.path.join(here, "..", "build", "macos", "q4", "asm-llm"))
    if os.path.exists(q4_cpu):
        default_cpu = q4_cpu

    p = argparse.ArgumentParser(
        description="CPU vs Metal benchmark for the asm-llm engines."
    )
    p.add_argument("--check-only", action="store_true",
                   help="only verify token agreement, no throughput numbers")
    p.add_argument("--reps", type=int, default=DEFAULT_REPS,
                   help="repetitions per measurement, fastest wins (default %d)" % DEFAULT_REPS)
    p.add_argument("--n", type=int, default=DEFAULT_N,
                   help="number of tokens to generate (default %d)" % DEFAULT_N)
    p.add_argument("--prompt-lens", type=str, default=None,
                   help="comma-separated prompt lengths (default 1,32,128)")
    p.add_argument("--models", type=str, default=None,
                   help="comma-separated model paths (default: try known fixtures)")
    p.add_argument("--bin-metal", type=str, default=default_metal,
                   help="path to the Metal engine binary")
    p.add_argument("--bin-cpu", type=str, default=default_cpu,
                   help="path to the CPU arm64 engine binary")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.prompt_lens:
        prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    else:
        prompt_lens = list(DEFAULT_PROMPT_LENS)

    if args.models:
        candidates = [x.strip() for x in args.models.split(",") if x.strip()]
    else:
        candidates = list(DEFAULT_MODELS)

    if not os.path.isfile(args.bin_metal):
        print("Metal binary not found: %s" % args.bin_metal)
        print("Build it first (e.g. `make` in the metal directory).")
        return 2
    if not os.path.isfile(args.bin_cpu):
        print("CPU binary not found: %s" % args.bin_cpu)
        return 2

    models = []
    for path in candidates:
        if os.path.isfile(path):
            models.append(path)
        else:
            print("skip (missing model): %s" % path)

    if not models:
        print("No model files found; nothing to do.")
        return 1

    print("metal bin : %s" % args.bin_metal)
    print("cpu   bin : %s" % args.bin_cpu)
    print("models    : %s" % ", ".join(models))
    print("prompts   : %s" % ", ".join(str(x) for x in prompt_lens))
    print("n=%d reps=%d check_only=%s" % (args.n, args.reps, args.check_only))
    print()

    if args.check_only:
        return do_check_only(models, prompt_lens, args.n, args.bin_metal, args.bin_cpu)
    return do_bench(models, prompt_lens, args.n, args.reps, args.bin_metal, args.bin_cpu)


if __name__ == "__main__":
    sys.exit(main())
