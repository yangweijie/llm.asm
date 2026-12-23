#!/usr/bin/env python3
"""Exactness + speed test for MTP speculative decoding on the Metal host.

Checks that generate_mtp() produces the same greedy token sequence as
generate() and reports the acceptance rate and per-token time.
"""
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_host import Qwen4Metal  # noqa: E402

PROMPT = [9707]
N = 16


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N
    host = Qwen4Metal()
    # warm all pipelines so the timings exclude first-use shader compilation
    host.forward(PROMPT[0], 0)
    host.reset()
    # reference: plain greedy decode; MTP speculative decode. Each is run twice
    # (interleaved) and the best time kept to reduce thermal/load bias.
    ref, ids, stats = None, None, None
    dt_ref = dt_mtp = None
    for _ in range(2):
        host.reset()
        t0 = time.perf_counter()
        r, _ = host.generate(PROMPT, n)
        d = time.perf_counter() - t0
        dt_ref = d if dt_ref is None else min(dt_ref, d)
        ref = r
        host.reset()
        t0 = time.perf_counter()
        i2, st = host.generate_mtp(PROMPT, n)
        d = time.perf_counter() - t0
        dt_mtp = d if dt_mtp is None else min(dt_mtp, d)
        ids, stats = i2, st
    print(f"greedy: {len(ref)} tokens in {dt_ref * 1000:.0f} ms "
          f"({dt_ref / len(ref) * 1000:.0f} ms/tok)", flush=True)
    print(f"mtp:    {len(ids)} tokens in {dt_mtp * 1000:.0f} ms "
          f"({dt_mtp / len(ids) * 1000:.0f} ms/tok) stats={stats}", flush=True)
    assert ids == ref, f"mtp ids {ids} != greedy {ref}"
    print(f"PASS generate_mtp exact ({n} tokens), speedup={dt_ref / dt_mtp:.2f}x, "
          f"accept={stats['accepted']}/{stats['rounds']}")


if __name__ == "__main__":
    main()
