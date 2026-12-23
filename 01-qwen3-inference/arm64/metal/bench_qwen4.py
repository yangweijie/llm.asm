#!/usr/bin/env python3
"""Streaming-mmap Metal benchmark and multi-token greedy parity for qwen4exp."""
import pathlib
import statistics
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_host import Qwen4Metal  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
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


if __name__ == "__main__":
    main()
