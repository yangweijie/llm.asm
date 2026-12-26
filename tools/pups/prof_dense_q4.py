#!/usr/bin/env python3
"""Interleaved A/B: Q4_K (dtype 12) vs Q8_0 (dtype 8) on the pack's real dense roles.

Isolated single-role timings swing 2x between runs on this machine (role 35
measured 1.66x and 0.84x in consecutive runs), so this follows the repo's own
protocol (OPTIMIZATION_PLAYBOOK.md section 4.5): interleave the two kernels
inside one session and compare per-cycle medians.

Usage: python3 tools/pups/prof_dense_q4.py [--cycles 8] [--repeat 12]
"""
from __future__ import annotations

import argparse
import ctypes
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "pups"))
sys.path.insert(0, str(ROOT / "01-qwen3-inference" / "arm64" / "metal"))

import pups_dense as pd                                            # noqa: E402
import pups_host as ph                                             # noqa: E402
import pups_q4k as pq                                              # noqa: E402

c_uint = ctypes.c_uint
ROLES = (35, 36, 40, 21, 22, 45)


def time_batch(host, kernel, bufs, scalars, grid, threads, offsets, repeat):
    host.gpu.begin()
    for _ in range(repeat):
        host._ctx_encode(kernel, bufs, scalars, grid, threads=threads, offsets=offsets)
    t0 = time.perf_counter()
    host.gpu.commit()
    return (time.perf_counter() - t0) / repeat * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=12)
    ap.add_argument("--roles", type=int, nargs="+", default=list(ROLES))
    args = ap.parse_args()

    host = ph.PupsMetal(verbose=False)
    host.generate_pups([9707], 4)
    print(f"{'role':>5} {'rows':>7} {'K':>5} {'Q8 MiB':>8} {'Q4K MiB':>8} "
          f"{'q8 med':>7} {'q4 med':>7} {'speedup':>8} {'GiB/s q8':>9} "
          f"{'GiB/s q4':>9} {'wins':>6} {'rel':>9}")
    for role in args.roles:
        try:
            st = pd.stage_role(host.pack, role, 0)
        except Exception as e:
            print(f"{role:5d} layer 0: {type(e).__name__}, skipped")
            continue
        if st.dtype != "q8_0":
            continue
        rows, K = st.rows, st.K
        if K % pq.QK_K:
            print(f"{role:5d} K={K} not a Q4_K multiple, skipped")
            continue
        w32 = pd.decode_q8_0(st.data).astype(np.float32)
        q4 = pq.quantize(w32, rows, K)
        x = (np.random.default_rng(1).standard_normal(K) * 0.02).astype(np.float32)

        wbuf8, _ = ph._new_buffer(host.gpu, st.data.nbytes)
        ph._upload(host.gpu, ph.q4h._send(wbuf8, "contents", ctypes.c_void_p, []),
                   np.ascontiguousarray(st.data))
        wbuf4, _ = ph._new_buffer(host.gpu, q4.nbytes)
        ph._upload(host.gpu, ph.q4h._send(wbuf4, "contents", ctypes.c_void_p, []),
                   np.ascontiguousarray(q4))
        xb, _ = ph._new_buffer(host.gpu, K * 4)
        ph._upload(host.gpu, ph.q4h._send(xb, "contents", ctypes.c_void_p, []), x)
        o8, _ = ph._new_buffer(host.gpu, rows * 4)
        o4, _ = ph._new_buffer(host.gpu, rows * 4)

        k4 = "q4_gemv_split" if (K % 512 == 0 and rows <= 2048) else "q4_gemv"
        grid4 = [2 * rows, 1, 1] if k4 == "q4_gemv_split" else [rows, 1, 1]

        # correctness of the Metal decode against the numpy decode
        ref = pq.decode(q4, rows, K) @ x
        host.gpu.begin()
        host._ctx_encode(k4, [wbuf4, xb, o4], [c_uint(rows), c_uint(K), c_uint(12), c_uint(0)],
                         grid4, offsets=[0, 0, 0])
        host.gpu.commit()
        got = np.frombuffer(host.gpu.read(o4, rows * 4), dtype=np.float32).copy()
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))

        a8, a4, wins = [], [], 0
        for _ in range(args.cycles):
            a8.append(time_batch(host, "q4_gemv_sg4", [wbuf8, xb, o8],
                                 [c_uint(rows), c_uint(K), c_uint(8), c_uint(0)],
                                 [(rows + 3) // 4, 1, 1], (32, 1, 1), [0, 0, 0], args.repeat))
            a4.append(time_batch(host, k4, [wbuf4, xb, o4],
                                 [c_uint(rows), c_uint(K), c_uint(12), c_uint(0)],
                                 grid4, None, [0, 0, 0], args.repeat))
            wins += a4[-1] < a8[-1]
        m8, m4 = float(np.median(a8)), float(np.median(a4))
        b8, b4 = st.data.nbytes, q4.nbytes
        print(f"{role:5d} {rows:7d} {K:5d} {b8/2**20:8.1f} {b4/2**20:8.1f} "
              f"{m8:7.3f} {m4:7.3f} {m8/m4:8.2f} {b8/m8/1e6:9.1f} {b4/m4/1e6:9.1f} "
              f"{wins}/{args.cycles:2d} {rel:9.1e}")
        del wbuf8, wbuf4, xb, o8, o4, w32, q4


if __name__ == "__main__":
    main()
