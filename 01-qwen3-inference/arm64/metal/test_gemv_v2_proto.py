#!/usr/bin/env python3
"""gemv_q8_0_v2 prototype: vectorized 4-byte int8 dot (float4 path) vs gemv_q8_0.

Compiles kernels_gemv_v2_proto.msl (gemv_q8_0_v2) and kernels.msl (gemv_q8_0)
through the ctypes Metal harness in test_kernels.py.

1. Bit-exactness: gemv_q8_0_v2 output must equal gemv_q8_0 bit-for-bit on every
   case (K=64/96/128/1024, fp16/fp32 scales, rows=5..7, tail blocks and
   unaligned rows via w_off / row stride, plus nonzero xq_off / y_off).
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   many dispatches inside one command buffer (encode/commit/wait excluded),
   baseline and v2 interleaved in pairs, median reported.

Usage: python3 test_gemv_v2_proto.py
"""
import sys
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

# (rows, K) benchmark shapes; scales are fp16 (q8_0 layout used by the model).
BENCH_SHAPES = [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072), (151936, 1024)]


def _ntg(rows):
    return min((rows + 3) // 4, 512)


def _weight_bytes(rows, k, fp16=True):
    nb = k // 32
    return rows * (k + nb * (2 if fp16 else 4))


# ---------------------------------------------------------------------------
# Bit-exactness: gemv_q8_0_v2 == gemv_q8_0 (same inputs, same offsets)
# ---------------------------------------------------------------------------
def _run_gemv(m, name, w_buf, xq_buf, y_buf, rows, k, fp16, w_off=0, xq_off=0, y_off=0):
    m.run(name, [w_buf, xq_buf, y_buf],
          [c_uint64(w_off), c_uint64(xq_off), c_uint64(y_off),
           c_uint(k), c_uint(rows), c_uint(1 if fp16 else 0)],
          (_ntg(rows), 1, 1), (128, 1, 1))


def check_case(m_ref, m_v2, rng, rows, k, fp16, w_prefix=0, xq_off=0, y_off=0):
    x = (rng.standard_normal(k) * 0.7).astype(np.float32)
    _, _, xq_bytes = tk.quantize_q8_0(x)
    w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, fp16)
    w_all = bytes(w_prefix) + w_bytes
    xq_all = bytes(xq_off) + xq_bytes
    y_nbytes = y_off + rows * 4

    wb_r = m_ref.buffer(w_all)
    xb_r = m_ref.buffer(xq_all)
    yb_r = m_ref.buffer(bytes(y_nbytes))
    _run_gemv(m_ref, "gemv_q8_0", wb_r, xb_r, yb_r, rows, k, fp16, w_prefix, xq_off, y_off)
    ref = np.frombuffer(m_ref.read(yb_r, y_nbytes)[y_off:y_off + rows * 4], dtype=np.float32)

    wb_v = m_v2.buffer(w_all)
    xb_v = m_v2.buffer(xq_all)
    yb_v = m_v2.buffer(bytes(y_nbytes))
    _run_gemv(m_v2, "gemv_q8_0_v2", wb_v, xb_v, yb_v, rows, k, fp16, w_prefix, xq_off, y_off)
    got = np.frombuffer(m_v2.read(yb_v, y_nbytes)[y_off:y_off + rows * 4], dtype=np.float32)

    label = (f"rows={rows} K={k} {'fp16' if fp16 else 'fp32'} w_off={w_prefix} "
             f"xq_off={xq_off} y_off={y_off}")
    if not np.array_equal(got.view("u4"), ref.view("u4")):
        bad = np.flatnonzero(got.view("u4") != ref.view("u4"))
        print(f"FAIL gemv_q8_0_v2 {label}: {bad.size} mismatches, first row {bad[0]} "
              f"got {got[bad[0]]!r} want {ref[bad[0]]!r}")
        raise SystemExit(1)
    print(f"PASS gemv_q8_0_v2 bit-exact {label}")


def test_bit_exact(m_ref, m_v2, rng):
    cases = [
        # required coverage: K=64/96/128/1024, fp16/fp32, tail and unaligned rows
        dict(rows=5, k=128, fp16=True),                  # groups only, aligned rows
        dict(rows=6, k=96, fp16=True),                   # pure tail (nb=3), unaligned stride 102 B
        dict(rows=5, k=128, fp16=False),                 # fp32 scales, aligned rows
        dict(rows=4, k=64, fp16=True),                   # pure tail (nb=2), rows=4
        dict(rows=7, k=1024, fp16=True),                 # ngroups=8, tail 0
        dict(rows=7, k=1024, fp16=False),                # ngroups=8, fp32 scales
        dict(rows=7, k=64, fp16=False),                  # pure tail, fp32
        dict(rows=6, k=96, fp16=False),                  # pure tail, fp32, unaligned stride
        # unaligned row base via w_off (every row falls back to byte loads)
        dict(rows=5, k=128, fp16=True, w_prefix=1),
        dict(rows=6, k=96, fp16=True, w_prefix=3),
        dict(rows=7, k=1024, fp16=True, w_prefix=2),
        # nonzero xq/y offsets (4-aligned: kernel loads ints from xq and stores floats to y)
        dict(rows=6, k=96, fp16=True, xq_off=16, y_off=12),
        dict(rows=7, k=1024, fp16=False, w_prefix=1, xq_off=4, y_off=8),
    ]
    for c in cases:
        check_case(m_ref, m_v2, rng, **c)
    print(f"PASS all {len(cases)} gemv_q8_0_v2 bit-exact cases")


# ---------------------------------------------------------------------------
# Throughput: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, params, grid, threads, reps):
    """Encode `reps` back-to-back dispatches into ONE command buffer.

    Mirrors the real decode path (host.S cb_begin .. cb_wait): many dispatches
    per command buffer, so encode/commit/wait are amortized and the GPU
    timestamps measure pure kernel time.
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
    tk._send(cb, "commit", None, [])
    tk._send(cb, "waitUntilCompleted", None, [])
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def bench_shape(m_ref, m_v2, rng, rows, k, fp16=True, reps=40, pairs=31):
    nb = k // 32
    row_stride = k + nb * (2 if fp16 else 4)
    x = (rng.standard_normal(k) * 0.7).astype(np.float32)
    _, _, xq_bytes = tk.quantize_q8_0(x)
    w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, fp16)
    ntg = _ntg(rows)
    params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
              c_uint(1 if fp16 else 0)]
    grid, threads = (ntg, 1, 1), (128, 1, 1)

    wb_r = m_ref.buffer(w_bytes); xb_r = m_ref.buffer(xq_bytes); yb_r = m_ref.buffer(bytes(rows * 4))
    wb_v = m_v2.buffer(w_bytes); xb_v = m_v2.buffer(xq_bytes); yb_v = m_v2.buffer(bytes(rows * 4))

    # sanity: bit-exact at the benchmark shape too
    _run_gemv(m_ref, "gemv_q8_0", wb_r, xb_r, yb_r, rows, k, fp16)
    _run_gemv(m_v2, "gemv_q8_0_v2", wb_v, xb_v, yb_v, rows, k, fp16)
    ref = np.frombuffer(m_ref.read(yb_r, rows * 4), dtype=np.float32)
    got = np.frombuffer(m_v2.read(yb_v, rows * 4), dtype=np.float32)
    if not np.array_equal(got.view("u4"), ref.view("u4")):
        bad = np.flatnonzero(got.view("u4") != ref.view("u4"))
        print(f"FAIL bench-shape bit-exact rows={rows} K={k}: {bad.size} mismatches, "
              f"first row {bad[0]} got {got[bad[0]]!r} want {ref[bad[0]]!r}")
        raise SystemExit(1)

    bufs_r = [wb_r, xb_r, yb_r]
    bufs_v = [wb_v, xb_v, yb_v]
    # warm up (build pipelines, prime caches)
    _encode_cb(m_ref, "gemv_q8_0", bufs_r, params, grid, threads, reps)
    _encode_cb(m_v2, "gemv_q8_0_v2", bufs_v, params, grid, threads, reps)

    s_ref, s_v2 = [], []
    for i in range(pairs):
        if i % 2 == 0:
            s_ref.append(_encode_cb(m_ref, "gemv_q8_0", bufs_r, params, grid, threads, reps))
            s_v2.append(_encode_cb(m_v2, "gemv_q8_0_v2", bufs_v, params, grid, threads, reps))
        else:
            s_v2.append(_encode_cb(m_v2, "gemv_q8_0_v2", bufs_v, params, grid, threads, reps))
            s_ref.append(_encode_cb(m_ref, "gemv_q8_0", bufs_r, params, grid, threads, reps))

    wbytes = rows * row_stride
    med_ref = float(np.median(s_ref))
    med_v2 = float(np.median(s_v2))
    ratio = float(np.median([a / b for a, b in zip(s_v2, s_ref)]))
    print(f"shape rows={rows} K={k} {'fp16' if fp16 else 'fp32'} ntg={ntg} "
          f"weight={wbytes / 1e6:.2f} MB  reps={reps} pairs={pairs}")
    print(f"  gemv_q8_0    : {med_ref * 1e6:9.1f} us  {wbytes / med_ref / 1e9:6.1f} GB/s  "
          f"(min {min(s_ref) * 1e6:.1f} max {max(s_ref) * 1e6:.1f} us)")
    print(f"  gemv_q8_0_v2 : {med_v2 * 1e6:9.1f} us  {wbytes / med_v2 / 1e9:6.1f} GB/s  "
          f"(min {min(s_v2) * 1e6:.1f} max {max(s_v2) * 1e6:.1f} us)")
    print(f"  v2 vs base   : median-of-ratios {ratio:.3f}x, ratio-of-medians "
          f"{med_ref / med_v2:.3f}x ({'v2 faster' if med_v2 < med_ref else 'base faster'})")
    return dict(rows=rows, k=k, ref_us=med_ref * 1e6, v2_us=med_v2 * 1e6,
                ref_gbs=wbytes / med_ref / 1e9, v2_gbs=wbytes / med_v2 / 1e9, ratio=ratio)


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_v2 = tk.Metal((HERE / "kernels_gemv_v2_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    test_bit_exact(m_ref, m_v2, rng)

    print("\nGPU kernel time (MTLCommandBuffer GPUStartTime/GPUEndTime, "
          "40 dispatches/cb, 31 interleaved pairs, median):")
    results = []
    for rows, k in BENCH_SHAPES:
        results.append(bench_shape(m_ref, m_v2, rng, rows, k, fp16=True))

    print("\nsummary:")
    hdr = "shape (rows,K)"
    print(f"  {hdr:<18} {'base us':>9} {'base GB/s':>10} {'v2 us':>9} {'v2 GB/s':>10} {'speedup':>8}")
    for r in results:
        label = "({},{})".format(r["rows"], r["k"])
        print(f"  {label:<18} {r['ref_us']:>9.1f} {r['ref_gbs']:>10.1f} "
              f"{r['v2_us']:>9.1f} {r['v2_gbs']:>10.1f} {r['ref_us'] / r['v2_us']:>7.3f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
