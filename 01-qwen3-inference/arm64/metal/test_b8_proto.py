#!/usr/bin/env python3
"""B=8 batch-prefill GEMV prototype: bit-exactness + throughput vs B=4.

Compiles kernels_b8_proto.msl (gemv_q8_0_x8) and kernels.msl (gemv_q8_0 /
gemv_q8_0_x4) through the ctypes Metal harness in test_kernels.py.

Usage: python3 test_b8_proto.py
"""
import sys
import time
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

B8 = 8


def _align64(n):
    return (n + 63) & ~63


def _xq_stride(k):
    """Token stride used by the batch path: K bytes + K/32 fp32 scales, 64-aligned."""
    return _align64(k + (k // 32) * 4)


def _ntg(rows):
    return min((rows + 3) // 4, 512)


# ---------------------------------------------------------------------------
# Bit-exactness: gemv_q8_0_x8 == 8 independent gemv_q8_0 runs (and == x4 x 2)
# ---------------------------------------------------------------------------
def _ref_singles(m, wb, qs, rows, k, fp16, w_off=0):
    out = []
    for _, _, xq_bytes in qs:
        xb = m.buffer(xq_bytes)
        yb = m.buffer(bytes(rows * 4))
        m.run("gemv_q8_0", [wb, xb, yb],
              [c_uint64(w_off), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
               c_uint(1 if fp16 else 0)],
              ((rows + 3) // 4, 1, 1), (128, 1, 1))
        out.append(np.frombuffer(m.read(yb, rows * 4), dtype=np.float32))
    return out


def _run_x4(m, wb, xqb, rows, k, fp16, xq_stride, y_stride, xq_off=0, w_off=0):
    yb = m.buffer(bytes(4 * y_stride * 4))
    m.run("gemv_q8_0_x4", [wb, xqb, yb],
          [c_uint64(w_off), c_uint64(xq_off), c_uint64(0), c_uint(k), c_uint(rows),
           c_uint(1 if fp16 else 0), c_uint(xq_stride), c_uint(y_stride)],
          (_ntg(rows), 1, 1), (128, 1, 1))
    return np.frombuffer(m.read(yb, 4 * y_stride * 4), dtype=np.float32).reshape(4, y_stride)


def _run_x8(m, wb, xqb, rows, k, fp16, xq_stride, y_stride):
    yb = m.buffer(bytes(8 * y_stride * 4))
    m.run("gemv_q8_0_x8", [wb, xqb, yb],
          [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
           c_uint(1 if fp16 else 0), c_uint(xq_stride), c_uint(y_stride)],
          (_ntg(rows), 1, 1), (128, 1, 1))
    return np.frombuffer(m.read(yb, 8 * y_stride * 4), dtype=np.float32).reshape(8, y_stride)


def check_case(m_ref, m8, rng, rows, k, fp16, w_prefix=0, xq_extra=0, y_extra=0):
    xs = [rng.standard_normal(k).astype(np.float32) for _ in range(B8)]
    qs = [tk.quantize_q8_0(x) for x in xs]
    stride = _xq_stride(k) + xq_extra
    y_stride = rows + y_extra
    xq_all = bytearray(stride * B8)
    for t, (_, _, xq_bytes) in enumerate(qs):
        xq_all[t * stride:t * stride + len(xq_bytes)] = xq_bytes
    w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, fp16)

    wb_ref = m_ref.buffer(bytes(w_prefix) + w_bytes)     # same w_off for the reference
    ref = _ref_singles(m_ref, wb_ref, qs, rows, k, fp16, w_off=w_prefix)

    wb8 = m8.buffer(bytes(w_prefix) + w_bytes)           # w_off = w_prefix
    xqb8 = m8.buffer(bytes(xq_all))
    yb8 = m8.buffer(bytes(8 * y_stride * 4))
    m8.run("gemv_q8_0_x8", [wb8, xqb8, yb8],
           [c_uint64(w_prefix), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
            c_uint(1 if fp16 else 0), c_uint(stride), c_uint(y_stride)],
           (_ntg(rows), 1, 1), (128, 1, 1))
    got = np.frombuffer(m8.read(yb8, 8 * y_stride * 4), dtype=np.float32).reshape(8, y_stride)

    label = (f"rows={rows} K={k} {'fp16' if fp16 else 'fp32'} w_off={w_prefix} "
             f"xq_stride={stride} y_stride={y_stride}")
    for t in range(B8):
        if not np.array_equal(got[t, :rows].view("u4"), ref[t].view("u4")):
            bad = np.flatnonzero(got[t, :rows].view("u4") != ref[t].view("u4"))
            print(f"FAIL gemv_q8_0_x8 {label} tok={t}: {bad.size} mismatches, "
                  f"first row {bad[0]} got {got[t, bad[0]]} want {ref[t][bad[0]]}")
            raise SystemExit(1)

    # cross-check against x4 (two 4-token launches) on the same weights/tokens
    wb4 = m_ref.buffer(bytes(w_prefix) + w_bytes)
    xqb4 = m_ref.buffer(bytes(xq_all))
    x4a = _run_x4(m_ref, wb4, xqb4, rows, k, fp16, stride, y_stride, 0, w_off=w_prefix)
    x4b = _run_x4(m_ref, wb4, xqb4, rows, k, fp16, stride, y_stride, 4 * stride, w_off=w_prefix)
    for t in range(4):
        if not np.array_equal(got[t, :rows].view("u4"), x4a[t, :rows].view("u4")) or \
           not np.array_equal(got[t + 4, :rows].view("u4"), x4b[t, :rows].view("u4")):
            print(f"FAIL gemv_q8_0_x8 vs x4 {label} tok={t}")
            raise SystemExit(1)
    print(f"PASS gemv_q8_0_x8 bit-exact {label}")
    return True


def test_bit_exact(m_ref, m8, rng):
    cases = [
        # required coverage: K=64/96/128/1024, fp16/fp32, tail and unaligned rows
        dict(rows=5, k=128, fp16=True),                       # groups only, aligned
        dict(rows=6, k=96, fp16=True),                        # pure tail, unaligned stride (102 B)
        dict(rows=5, k=128, fp16=False),                      # fp32 scales
        dict(rows=4, k=64, fp16=True),                        # pure tail (nb=2)
        dict(rows=7, k=1024, fp16=True),                      # ngroups=8
        dict(rows=7, k=1024, fp16=False),                     # ngroups=8, fp32 scales
        # extra edge coverage
        dict(rows=7, k=160, fp16=True),                       # 1 group + tail 1
        dict(rows=5, k=32, fp16=True),                        # tail 1 only
        dict(rows=5, k=128, fp16=True, w_prefix=1),           # every row unaligned (w_off=1)
        dict(rows=6, k=96, fp16=True, w_prefix=3),            # unaligned stride + w_off
        dict(rows=6, k=96, fp16=True, xq_extra=64, y_extra=5),  # custom xq/y strides
    ]
    for c in cases:
        check_case(m_ref, m8, rng, **c)


# ---------------------------------------------------------------------------
# Throughput: x4 (4 tokens/launch) vs x8 (8 tokens/launch)
# ---------------------------------------------------------------------------
def _timeit(fn, iters, warmup=10):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters


def _encode_cb(m, name, buffers, params, grid, threads, reps, commit):
    """Encode `reps` back-to-back dispatches into ONE command buffer.

    Mirrors the real prefill path (host.S cb_begin .. cb_wait): many dispatches
    per command buffer, so commit+wait is amortized instead of paid per launch.
    """
    cb = tk._send(m.queue, "commandBuffer", tk.c_void_p, [])
    pso = m._pipeline(name)
    for _ in range(reps):
        enc = tk._send(cb, "computeCommandEncoder", tk.c_void_p, [])
        tk._send(enc, "setComputePipelineState:", None, [tk.c_void_p], pso)
        for index, buf in enumerate(buffers):
            tk._send(enc, "setBuffer:offset:atIndex:", None,
                     [tk.c_void_p, tk.c_uint64, tk.c_uint64], buf, 0, index)
        base = len(buffers)
        for j, value in enumerate(params):
            tk._send(enc, "setBytes:length:atIndex:", None,
                     [tk.c_void_p, tk.c_uint64, tk.c_uint64],
                     tk.cast(tk.byref(value), tk.c_void_p), tk.sizeof(value), base + j)
        tk._send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None,
                 [tk.MTLSize, tk.MTLSize], tk.MTLSize(*grid), tk.MTLSize(*threads))
        tk._send(enc, "memoryBarrierWithScope:", None, [tk.c_uint], 1)
        tk._send(enc, "endEncoding", None, [])
    if commit:
        tk._send(cb, "commit", None, [])
        tk._send(cb, "waitUntilCompleted", None, [])
    return cb


def _gpu_one(m, name, buffers, params, grid, threads, reps):
    """GPU time per dispatch (s) for one command buffer of `reps` dispatches."""
    cb = _encode_cb(m, name, buffers, params, grid, threads, reps, commit=True)
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def _gpu_pair_time(m4, name4, b4, p4, m8, name8, b8, p8, grid, threads,
                   reps=50, pairs=21):
    """Alternating x4/x8 GPU-time samples (A/B interleaved, order flipped each pair).

    The host is shared and its load drifts, so pairing cancels drift: the median
    of per-pair ratios is the reported speedup.
    """
    m4.run(name4, b4, p4, grid, threads)                              # build pipelines
    m8.run(name8, b8, p8, grid, threads)
    _encode_cb(m4, name4, b4, p4, grid, threads, reps, commit=True)  # warm
    _encode_cb(m8, name8, b8, p8, grid, threads, reps, commit=True)
    t4, t8 = [], []
    for i in range(pairs):
        if i % 2 == 0:
            t4.append(_gpu_one(m4, name4, b4, p4, grid, threads, reps))
            t8.append(_gpu_one(m8, name8, b8, p8, grid, threads, reps))
        else:
            t8.append(_gpu_one(m8, name8, b8, p8, grid, threads, reps))
            t4.append(_gpu_one(m4, name4, b4, p4, grid, threads, reps))
    return t4, t8


def bench(m_ref, m8, rng, rows=4096, k=1024, fp16=True, iters=200):
    nb = k // 32
    row_stride = k + nb * (2 if fp16 else 4)
    w_bytes_total = rows * row_stride
    stride = _xq_stride(k)
    xs = [rng.standard_normal(k).astype(np.float32) for _ in range(B8)]
    qs = [tk.quantize_q8_0(x) for x in xs]
    xq_all = bytearray(stride * B8)
    for t, (_, _, b) in enumerate(qs):
        xq_all[t * stride:t * stride + len(b)] = b
    w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, fp16)

    # ---- buffers ----
    wb4 = m_ref.buffer(w_bytes)
    xqb4 = m_ref.buffer(bytes(xq_all[:4 * stride]))
    yb4 = m_ref.buffer(bytes(4 * rows * 4))
    wb8 = m8.buffer(w_bytes)
    xqb8 = m8.buffer(bytes(xq_all))
    yb8 = m8.buffer(bytes(8 * rows * 4))
    tiny = m_ref.buffer(bytes(256))

    ntg = _ntg(rows)
    p4 = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
          c_uint(1 if fp16 else 0), c_uint(stride), c_uint(rows)]
    p8 = list(p4)
    grid = (ntg, 1, 1)
    t128 = (128, 1, 1)

    # bit-exact sanity at the benchmark shape: x8 == x4 x2
    m_ref.run("gemv_q8_0_x4", [wb4, xqb4, yb4], p4, grid, t128)
    ref4 = np.frombuffer(m_ref.read(yb4, 4 * rows * 4), dtype=np.float32).reshape(4, rows)
    m8.run("gemv_q8_0_x8", [wb8, xqb8, yb8], p8, grid, t128)
    got8 = np.frombuffer(m8.read(yb8, 8 * rows * 4), dtype=np.float32).reshape(8, rows)
    for t in range(4):
        if not np.array_equal(got8[t].view("u4"), ref4[t].view("u4")):
            print(f"FAIL bench-shape x8 vs x4 tok={t}")
            raise SystemExit(1)
    print(f"PASS bench-shape bit-exact x8 == x4 (rows={rows} K={k} {'fp16' if fp16 else 'fp32'})")

    # ---- timing ----
    def run_x4():
        m_ref.run("gemv_q8_0_x4", [wb4, xqb4, yb4], p4, grid, t128)

    def run_x8():
        m8.run("gemv_q8_0_x8", [wb8, xqb8, yb8], p8, grid, t128)

    def run_noop():
        m_ref.run("hello", [tiny], [], (1, 1, 1), (32, 1, 1))

    def _median_timeit(fn, n=100, batches=3):
        return float(np.median([_timeit(fn, n) for _ in range(batches)]))

    t_over = _median_timeit(run_noop)
    t_x4 = _median_timeit(run_x4)
    t_x8 = _median_timeit(run_x8)

    # primary metric: GPU timestamps (pure kernel, no encode / commit / wait),
    # x4/x8 alternated in pairs so host-load drift cancels out
    s4, s8 = _gpu_pair_time(m_ref, "gemv_q8_0_x4", [wb4, xqb4, yb4], p4,
                            m8, "gemv_q8_0_x8", [wb8, xqb8, yb8], p8, grid, t128)
    p_x4 = float(np.median(s4))
    p_x8 = float(np.median(s8))
    ratios = [(a / 4) / (b / 8) for a, b in zip(s4, s8)]
    med_ratio = float(np.median(ratios))

    def row(name, launch_s, tokens):
        tok_us = launch_s / tokens * 1e6
        gbs = w_bytes_total / launch_s / 1e9
        gbs_tok = (w_bytes_total / tokens) / launch_s / 1e9
        return name, launch_s, tokens, tok_us, gbs, gbs_tok

    rows_tbl = [
        row("x4 (4 tok)", p_x4, 4),
        row("x8 (8 tok)", p_x8, 8),
    ]
    print()
    print(f"benchmark: rows={rows} K={k} {'fp16' if fp16 else 'fp32'} scales, "
          f"ntg={ntg}, weight bytes/launch={w_bytes_total / 1e6:.3f} MB")
    print(f"  primary: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime "
          f"(50 dispatches/cb, 21 interleaved pairs, median; excludes encode + commit + wait)")
    print(f"  {'kernel':<12} {'launch us':>10} {'us/tok':>9} {'weight GB/s':>12} {'GB/s/tok':>10}")
    for name, launch_s, tokens, tok_us, gbs, gbs_tok in rows_tbl:
        print(f"  {name:<12} {launch_s * 1e6:>10.1f} {tok_us:>9.2f} {gbs:>12.1f} {gbs_tok:>10.2f}")
    print(f"  sample spread: x4 {min(s4) * 1e6:.1f}-{max(s4) * 1e6:.1f} us, "
          f"x8 {min(s8) * 1e6:.1f}-{max(s8) * 1e6:.1f} us")
    print(f"  secondary: single launch wall clock incl. encode + commit + wait "
          f"(median of 3 x 100 launches) -- dominated by commit+wait latency; "
          f"real prefill pays it once per chunk, not per dispatch")
    print(f"  {'kernel':<12} {'launch us':>10} {'us/tok':>9}")
    for name, launch_s, tokens in (("x4 (4 tok)", t_x4, 4), ("x8 (8 tok)", t_x8, 8)):
        print(f"  {name:<12} {launch_s * 1e6:>10.1f} {launch_s / tokens * 1e6:>9.2f}")
    print(f"  no-op (hello) commit+wait wall clock: {t_over * 1e6:.1f} us")
    sp = (p_x4 / 4) / (p_x8 / 8)
    print(f"  x8 vs x4 per-token speedup (GPU kernel): median-of-ratios {med_ratio:.3f}x, "
          f"ratio-of-medians {sp:.3f}x ({'x8 faster' if sp > 1 else 'x4 faster' if sp < 1 else 'tie'})")
    print(f"  throughput (tokens/s, GPU kernel): x4 {4 / p_x4:.0f}, x8 {8 / p_x8:.0f}")
    print(f"  8 tokens: 2 x4 launches = {2 * p_x4 * 1e6:.1f} us, 1 x8 launch = {p_x8 * 1e6:.1f} us "
          f"({2 * p_x4 / p_x8:.3f}x)")
    return dict(t_over=t_over, t_x4=t_x4, t_x8=t_x8, p_x4=p_x4, p_x8=p_x8)


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m8 = tk.Metal((HERE / "kernels_b8_proto.msl").read_text())
    rng = np.random.default_rng(20261223)
    test_bit_exact(m_ref, m8, rng)
    print("PASS all gemv_q8_0_x8 bit-exact cases")
    bench(m_ref, m8, rng, rows=4096, k=1024, fp16=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
