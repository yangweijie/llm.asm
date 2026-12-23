#!/usr/bin/env python3
"""gemv_q8_0_x4_16b prototype: 16-byte-load 4-token Q8_0 GEMV vs gemv_q8_0_x4.

kernels_gemv_q8_x4_16b_proto.msl adds gemv_q8_0_x4_16b with the same parameter
list as kernels.msl:gemv_q8_0_x4: 4 lanes/row, 8 rows/simdgroup, 32 rows per
128-thread threadgroup, grid-stride (rp += ntg*32), two 16-byte weight loads
per lane per 128-value group, one xor-1 shuffle per block, one xor-2 shuffle
for the final ((a0+a1)+(a2+a3)) tree.

1. Bit-exactness: the whole y buffer (u4 compare, including untouched padding
   sentinels) must equal gemv_q8_0_x4 bit for bit, and y[tok*y_stride + row]
   must equal 4 independent gemv_q8_0 runs. Cases: K=64/96/128/160/1024,
   fp16/fp32 scales, rows=4..9 plus 33/64 (32-row threadgroup boundary and
   grid-stride rounds), w_off 0/1/2/4/8 (16-byte / 8-byte / 4-byte / byte-wise
   weight fallback), custom xq_stride (tight, 4/8/16/64-aligned), xq_off and y_off,
   y_stride = rows + pad, forced small ntg (grid-stride) and oversized ntg
   (idle threadgroups), plus real row counts 1024/2051.
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   30 dispatches back-to-back inside ONE command buffer, baseline/prototype
   interleaved in alternating order, median reported; 4-token launch us and
   effective GB/s (weight bytes = rows * (K + K/32*2), fp16 scales) for
   (4096,1024), (6144,1024), (1024,2048), (1024,3072). Each kernel uses its
   own full-coverage grid capped at 512 threadgroups (host.S cap):
   baseline min(ceil(rows/8),512), prototype min(ceil(rows/32),512). Also
   times 4 back-to-back gemv_q8_0 (single-token w8) dispatches as context.

Usage: python3 test_gemv_q8_x4_16b_proto.py
"""
import sys
import time
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

REF_NAME = "gemv_q8_0_x4"
NEW_NAME = "gemv_q8_0_x4_16b"
REF_RPT = 8              # rows per 128-thread threadgroup (gemv_q8_0_x4)
NEW_RPT = 32             # rows per 128-thread threadgroup (gemv_q8_0_x4_16b)
SINGLE_RPT = 8           # rows per 128-thread threadgroup (gemv_q8_0)
THREADS = 128
GRID_CAP = 512           # host.S threadgroup cap
SENTINEL_WORD = 0x5A5A5A5A
BENCH_SHAPES = [(4096, 1024), (6144, 1024), (1024, 2048), (1024, 3072)]


def _align64(n):
    return (n + 63) & ~63


def _ceil_div(a, b):
    return (a + b - 1) // b


def _ntg(rows, rpt, cap=GRID_CAP):
    return min(_ceil_div(rows, rpt), cap)


def _sentinel(nbytes):
    return np.full(nbytes // 4, SENTINEL_WORD, dtype=np.uint32).tobytes()


def _xq_batch(rng, k, stride, xq_off=0):
    """4 quantized tokens at xq_off + t * stride (K bytes + K/32 fp32 scales)."""
    xs = [rng.standard_normal(k).astype(np.float32) * 0.7 for _ in range(4)]
    qs = [tk.quantize_q8_0(x) for x in xs]
    buf = bytearray(xq_off + 4 * stride)
    for t, (_, _, b) in enumerate(qs):
        buf[xq_off + t * stride:xq_off + t * stride + len(b)] = b
    return bytes(buf)


def _run(m, name, w_all, xq_all, y_init, params, grid, threads=(THREADS, 1, 1)):
    wb = m.buffer(w_all)
    xb = m.buffer(xq_all)
    yb = m.buffer(y_init)
    m.run(name, [wb, xb, yb], params, grid, threads)
    return m.read(yb, len(y_init))


def _check_bufs(ref_bytes, got_bytes, init_bytes, rows, y_off, y_stride, label):
    ref = np.frombuffer(ref_bytes, dtype=np.uint32)
    got = np.frombuffer(got_bytes, dtype=np.uint32)
    init = np.frombuffer(init_bytes, dtype=np.uint32)
    written = np.zeros(ref.size, dtype=bool)
    base = y_off // 4
    for t in range(4):
        written[base + t * y_stride:base + t * y_stride + rows] = True
    if not np.array_equal(got[~written], init[~written]):
        bad = np.flatnonzero((got != init) & ~written)
        print(f"FAIL {label}: y padding modified at word {bad[0]} "
              f"got {got[bad[0]]:#010x} init {init[bad[0]]:#010x}")
        raise SystemExit(1)
    if not np.array_equal(got, ref):
        bad = np.flatnonzero(got != ref)
        w = int(bad[0])
        print(f"FAIL {label}: {bad.size} mismatches, first word {w} "
              f"(tok {(w - base) // y_stride}, row {(w - base) % y_stride}) "
              f"got {got[w]:#010x} want {ref[w]:#010x}")
        raise SystemExit(1)


def check_case(m_ref, m_new, rng, rows, k, fp16=True, w_prefix=0, xq_off=0, y_off=0,
               stride_extra=0, y_pad=3, ntg_ref=None, ntg_new=None):
    nb = k // 32
    stride = k + nb * 4 + stride_extra
    w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, fp16)
    w_all = bytes(w_prefix) + w_bytes
    xq_all = _xq_batch(rng, k, stride, xq_off)
    y_stride = rows + y_pad
    y_init = _sentinel(y_off + 4 * y_stride * 4 + 16)
    ntg_ref = _ntg(rows, REF_RPT) if ntg_ref is None else ntg_ref
    ntg_new = _ntg(rows, NEW_RPT) if ntg_new is None else ntg_new
    params = [c_uint64(w_prefix), c_uint64(xq_off), c_uint64(y_off), c_uint(k), c_uint(rows),
              c_uint(1 if fp16 else 0), c_uint(stride), c_uint(y_stride)]
    ref = _run(m_ref, REF_NAME, w_all, xq_all, y_init, params, (ntg_ref, 1, 1))
    got = _run(m_new, NEW_NAME, w_all, xq_all, y_init, params, (ntg_new, 1, 1))
    label = (f"rows={rows} K={k} {'fp16' if fp16 else 'fp32'} w_off={w_prefix} "
             f"xq_off={xq_off} xq_stride={stride} y_off={y_off} y_stride={y_stride} "
             f"ntg_ref={ntg_ref} ntg_new={ntg_new}")
    _check_bufs(ref, got, y_init, rows, y_off, y_stride, NEW_NAME + " " + label)


def test_bit_exact(m_ref, m_new, rng):
    n = 0
    # 1) K sweep x fp16/fp32 x rows 4..9; w_off cycles 0/1/2/4/8/4 so the
    #   16-byte, 8-byte, 4-byte and byte-wise weight loaders are all exercised.
    w_by_row = {4: 0, 5: 1, 6: 2, 7: 4, 8: 8, 9: 4}
    for k in (64, 96, 128, 160, 1024):
        for fp16 in (True, False):
            for rows in range(4, 10):
                wp = w_by_row[rows]
                check_case(m_ref, m_new, rng, rows=rows, k=k, fp16=fp16, w_prefix=wp,
                           xq_off=0 if rows % 2 == 0 else 4,
                           y_off=0 if rows % 2 == 0 else 8)
                n += 1
    # 2) 32-row threadgroup boundary (rows=33: second tg has 1 row; rows=64:
    #    exactly two full tgs), every w_off fallback class.
    for k in (64, 96, 160, 1024):
        for fp16 in (True, False):
            for rows in (33, 64):
                for wp in (0, 1, 2, 4, 8):
                    check_case(m_ref, m_new, rng, rows=rows, k=k, fp16=fp16, w_prefix=wp,
                               xq_off=0 if wp % 8 == 0 else 4,
                               y_off=0 if wp % 4 == 0 else 12,
                               y_pad=1 if wp % 2 else 3)
                    n += 1
    # 3) custom xq_stride / xq_off / y_off / y_stride (token rows at mixed
    #   16-byte, 4-byte and byte-only alignment).
    for c in (
        dict(rows=9, k=1024, fp16=True, stride_extra=4),                 # t0 16B, t1 4B
        dict(rows=9, k=1024, fp16=True, stride_extra=8, xq_off=8),       # all 8B-aligned
        dict(rows=5, k=1024, fp16=True, stride_extra=1, xq_off=2),       # byte-wise x
        dict(rows=7, k=160, fp16=True, stride_extra=4, xq_off=12, y_off=4),
        dict(rows=6, k=96, fp16=False, stride_extra=8, xq_off=8, y_off=12, y_pad=5),
        dict(rows=33, k=1024, fp16=True, stride_extra=64, xq_off=16),    # all 16B
        dict(rows=8, k=128, fp16=True, stride_extra=0, xq_off=0, y_pad=0),
        dict(rows=64, k=160, fp16=True, stride_extra=4, xq_off=4, y_pad=2),
    ):
        check_case(m_ref, m_new, rng, **c)
        n += 1
    # 4) grid-stride: forced tiny grids over 33/64 rows, and oversized grids
    #    (idle threadgroups).
    for c in (
        dict(rows=33, k=160, fp16=True, ntg_new=1, w_prefix=1),
        dict(rows=33, k=64, fp16=True, ntg_new=1),
        dict(rows=64, k=128, fp16=True, ntg_new=1),
        dict(rows=64, k=1024, fp16=False, ntg_new=1, w_prefix=4),
        dict(rows=64, k=96, fp16=True, ntg_new=2),
        dict(rows=33, k=1024, fp16=True, ntg_new=2, ntg_ref=1),
        dict(rows=9, k=128, fp16=True, ntg_new=64),
        dict(rows=9, k=160, fp16=True, ntg_new=1, ntg_ref=1, w_prefix=2),
    ):
        check_case(m_ref, m_new, rng, **c)
        n += 1
    # 5) real row counts with unaligned offsets.
    for c in (
        dict(rows=1024, k=1024, fp16=True, w_prefix=1),
        dict(rows=1024, k=1024, fp16=True, w_prefix=2, xq_off=4, y_off=64),
        dict(rows=1024, k=1024, fp16=True, w_prefix=4),
        dict(rows=1024, k=1024, fp16=False, w_prefix=8, y_off=4),
        dict(rows=1024, k=2048, fp16=True, w_prefix=2, y_off=0),
        dict(rows=1024, k=3072, fp16=True, w_prefix=0, xq_off=8),
        dict(rows=2051, k=160, fp16=True, w_prefix=1, xq_off=4, stride_extra=4),
        dict(rows=2051, k=1024, fp16=True, w_prefix=16),
    ):
        check_case(m_ref, m_new, rng, **c)
        n += 1
    print(f"PASS bit-exact: {n} cases, {NEW_NAME} == {REF_NAME} bit-for-bit "
          f"(K=64/96/128/160/1024, fp16/fp32, rows=4..9/33/64/1024/2051, "
          f"w_off 0/1/2/4/8/16, custom xq_stride/xq_off/y_off/y_stride, "
          f"grid-stride ntg=1/2 and idle ntg=64, y padding sentinels)")


def test_vs_single(m_ref, m_new, rng):
    """Extra: gemv_q8_0_x4_16b == 4 independent gemv_q8_0 runs (single-token w8)."""
    for rows, k, fp16 in ((5, 160, True), (9, 1024, True), (6, 1024, False),
                          (64, 96, True), (33, 64, True)):
        nb = k // 32
        stride = _align64(k + nb * 4)
        w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, fp16)
        qs = [tk.quantize_q8_0(rng.standard_normal(k).astype(np.float32) * 0.7)
              for _ in range(4)]
        xq_all = bytearray(stride * 4)
        for t, (_, _, b) in enumerate(qs):
            xq_all[t * stride:t * stride + len(b)] = b
        wb = m_ref.buffer(w_bytes)
        ref = []
        for _, _, b in qs:
            xb = m_ref.buffer(b)
            yb = m_ref.buffer(bytes(rows * 4))
            m_ref.run("gemv_q8_0", [wb, xb, yb],
                      [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
                       c_uint(1 if fp16 else 0)], (_ntg(rows, SINGLE_RPT, 65535), 1, 1),
                      (THREADS, 1, 1))
            ref.append(np.frombuffer(m_ref.read(yb, rows * 4), dtype=np.uint32))
        params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
                  c_uint(1 if fp16 else 0), c_uint(stride), c_uint(rows)]
        got = np.frombuffer(_run(m_new, NEW_NAME, w_bytes, bytes(xq_all),
                                 bytes(4 * rows * 4), params, (_ntg(rows, NEW_RPT), 1, 1)),
                            dtype=np.uint32).reshape(4, rows)
        for t in range(4):
            if not np.array_equal(got[t], ref[t]):
                print(f"FAIL {NEW_NAME} vs 4x gemv_q8_0 rows={rows} K={k} "
                      f"fp16={fp16} tok={t}")
                raise SystemExit(1)
        print(f"PASS {NEW_NAME} == 4x gemv_q8_0 rows={rows} K={k} "
              f"{'fp16' if fp16 else 'fp32'}")


# ---------------------------------------------------------------------------
# Throughput: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
# ---------------------------------------------------------------------------
def _encode_cb(m, calls, reps):
    """Encode `reps` repeats of a dispatch sequence into ONE command buffer and
    return the average GPU seconds per repeat."""
    cb = tk._send(m.queue, "commandBuffer", tk.c_void_p, [])
    psos = [(m._pipeline(name), name, buffers, params, grid, threads)
            for name, buffers, params, grid, threads in calls]
    for _ in range(reps):
        for pso, name, buffers, params, grid, threads in psos:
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


def _pair_samples(m_ref, calls_ref, m_new, calls_new, reps, pairs):
    ta, tb = [], []
    for i in range(pairs):
        if i % 2 == 0:
            ta.append(_encode_cb(m_ref, calls_ref, reps))
            tb.append(_encode_cb(m_new, calls_new, reps))
        else:
            tb.append(_encode_cb(m_new, calls_new, reps))
            ta.append(_encode_cb(m_ref, calls_ref, reps))
    return np.asarray(ta), np.asarray(tb)


def bench_shape(m_ref, m_new, rng, rows, k, reps=30, pairs=61, ctx_pairs=31):
    nb = k // 32
    stride = _align64(k + nb * 4)
    wbytes = rows * (k + nb * 2)
    w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, True)
    xq_all = _xq_batch(rng, k, stride)
    threads = (THREADS, 1, 1)
    params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
              c_uint(1), c_uint(stride), c_uint(rows)]
    ntg_ref = _ntg(rows, REF_RPT)
    ntg_new = _ntg(rows, NEW_RPT)
    y_nbytes = 4 * rows * 4

    wb_r, xb_r, yb_r = m_ref.buffer(w_bytes), m_ref.buffer(xq_all), m_ref.buffer(bytes(y_nbytes))
    wb_n, xb_n, yb_n = m_new.buffer(w_bytes), m_new.buffer(xq_all), m_new.buffer(bytes(y_nbytes))
    bufs_r, bufs_n = [wb_r, xb_r, yb_r], [wb_n, xb_n, yb_n]

    # sanity: bit-exact at the benchmark shape too
    calls_ref = [(REF_NAME, bufs_r, params, (ntg_ref, 1, 1), threads)]
    calls_new = [(NEW_NAME, bufs_n, params, (ntg_new, 1, 1), threads)]
    m_ref.run(REF_NAME, bufs_r, params, (ntg_ref, 1, 1), threads)
    m_new.run(NEW_NAME, bufs_n, params, (ntg_new, 1, 1), threads)
    ref_y = np.frombuffer(m_ref.read(yb_r, y_nbytes), dtype=np.uint32)
    got_y = np.frombuffer(m_new.read(yb_n, y_nbytes), dtype=np.uint32)
    if not np.array_equal(ref_y, got_y):
        bad = np.flatnonzero(ref_y != got_y)
        print(f"FAIL bench-shape {NEW_NAME} rows={rows} K={k}: {bad.size} mismatches, "
              f"first word {bad[0]} got {got_y[bad[0]]:#010x} want {ref_y[bad[0]]:#010x}")
        raise SystemExit(1)

    # 4x gemv_q8_0 (single-token w8, 4 dispatches per repeat) as context
    calls_single = []
    for t in range(4):
        p = [c_uint64(0), c_uint64(t * stride), c_uint64(t * rows * 4), c_uint(k),
             c_uint(rows), c_uint(1)]
        calls_single.append(("gemv_q8_0", bufs_r, p, (_ntg(rows, SINGLE_RPT), 1, 1), threads))
    yb_single = m_ref.buffer(bytes(y_nbytes))
    for t in range(4):
        m_ref.run("gemv_q8_0", [wb_r, xb_r, yb_single], calls_single[t][2],
                  (_ntg(rows, SINGLE_RPT), 1, 1), threads)
    single_y = np.frombuffer(m_ref.read(yb_single, y_nbytes), dtype=np.uint32)
    if not np.array_equal(got_y, single_y):
        print(f"FAIL bench-shape {NEW_NAME} vs 4x gemv_q8_0 rows={rows} K={k}")
        raise SystemExit(1)

    # alt grid for the proto: 512 threadgroups, grid-stride rounds
    alt_calls_new = None
    if ntg_new < GRID_CAP:
        alt_calls_new = [(NEW_NAME, bufs_n, params, (GRID_CAP, 1, 1), threads)]

    # GPU clock warm-up: ~1 s of alternating dispatches before sampling.
    warm = time.perf_counter() + 1.0
    while time.perf_counter() < warm:
        _encode_cb(m_ref, calls_ref, reps)
        _encode_cb(m_new, calls_new, reps)

    ta, tb = _pair_samples(m_ref, calls_ref, m_new, calls_new, reps, pairs)
    med_r, med_n = float(np.median(ta)), float(np.median(tb))
    ratio = float(np.median(tb / ta))
    rq = np.percentile(tb / ta, [25, 75])
    # GPU clock state is bimodal on this machine (peak-clock samples ~0.7x of
    # the median), so the all-pairs median-of-ratios is noisy. Report the
    # fast-state medians (samples within 15% of each kernel's own minimum) as
    # the stable comparison; the min times themselves reproduce to ~1%.
    fast_r = ta[ta <= ta.min() * 1.15]
    fast_n = tb[tb <= tb.min() * 1.15]
    n_fast_r, n_fast_n = int(fast_r.size), int(fast_n.size)
    fast_med_r, fast_med_n = float(np.median(fast_r)), float(np.median(fast_n))
    rec = dict(rows=rows, k=k, wbytes=wbytes, ntg_ref=ntg_ref, ntg_new=ntg_new,
               ratio_q25=float(rq[0]), ratio_q75=float(rq[1]),
               ref_us=med_r * 1e6, new_us=med_n * 1e6,
               ref_gbs=wbytes / med_r / 1e9, new_gbs=wbytes / med_n / 1e9,
               speedup=1.0 / ratio, ratio_of_medians=med_r / med_n,
               ref_min_us=float(np.min(ta)) * 1e6, new_min_us=float(np.min(tb)) * 1e6,
               ref_max_us=float(np.max(ta)) * 1e6, new_max_us=float(np.max(tb)) * 1e6,
               n_fast_r=n_fast_r, n_fast_n=n_fast_n,
               fast_ref_us=fast_med_r * 1e6, fast_new_us=fast_med_n * 1e6,
               fast_ref_gbs=wbytes / fast_med_r / 1e9, fast_new_gbs=wbytes / fast_med_n / 1e9,
               fast_ratio=fast_med_r / fast_med_n,
               ref_min_gbs=wbytes / float(np.min(ta)) / 1e9,
               new_min_gbs=wbytes / float(np.min(tb)) / 1e9)
    rec["alt"] = None
    if alt_calls_new is not None:
        ta2, tb2 = _pair_samples(m_ref, calls_ref, m_new, alt_calls_new, reps, ctx_pairs)
        med_r2, med_n2 = float(np.median(ta2)), float(np.median(tb2))
        rec["alt"] = dict(ntg_new=GRID_CAP,
                          new_us=med_n2 * 1e6, new_gbs=wbytes / med_n2 / 1e9,
                          speedup=float(np.median(ta2 / tb2)),
                          ratio_of_medians=med_r2 / med_n2)

    # 4x gemv_q8_0 context series (paired against the proto)
    ts, tn = _pair_samples(m_ref, calls_single, m_new, calls_new, reps, ctx_pairs)
    med_s = float(np.median(ts))
    rec["single_us"] = med_s * 1e6
    rec["single_gbs"] = wbytes / med_s / 1e9
    rec["vs_single"] = float(np.median(ts / tn))

    print()
    print(f"shape rows={rows} K={k} fp16 scales, weight={wbytes / 1e6:.2f} MB, "
          f"reps/cb={reps}, pairs={pairs}")
    print(f"  {'kernel':<24} {'ntg':>5} {'us/4tok med':>12} {'min':>7} {'max':>7} "
          f"{'GB/s':>7}")
    for name, us, mn, mx, gbs, ntg in (
            (REF_NAME, rec["ref_us"], rec["ref_min_us"], rec["ref_max_us"],
             rec["ref_gbs"], ntg_ref),
            (NEW_NAME, rec["new_us"], rec["new_min_us"], rec["new_max_us"],
             rec["new_gbs"], ntg_new),
            ("4x gemv_q8_0 (4 disp)", rec["single_us"], 0.0, 0.0, rec["single_gbs"], "-")):
        print(f"  {name:<24} {str(ntg):>5} {us:>12.1f} {mn:>7.1f} {mx:>7.1f} {gbs:>7.1f}")
    print(f"  speedup {NEW_NAME} vs {REF_NAME}: paired median-of-ratios "
          f"{rec['speedup']:.3f}x (IQR {1.0 / rec['ratio_q75']:.3f}-{1.0 / rec['ratio_q25']:.3f}x), "
          f"ratio-of-medians {rec['ratio_of_medians']:.3f}x; "
          f"vs 4x gemv_q8_0: {rec['vs_single']:.3f}x")
    print(f"  fast-state (samples within 15% of min; n={rec['n_fast_r']}/{rec['n_fast_n']}): "
          f"{REF_NAME} {rec['fast_ref_us']:.1f} us ({rec['fast_ref_gbs']:.1f} GB/s) vs "
          f"{NEW_NAME} {rec['fast_new_us']:.1f} us ({rec['fast_new_gbs']:.1f} GB/s), "
          f"ratio {rec['fast_ratio']:.3f}x")
    if rec["alt"] is not None:
        print(f"  alt grid ntg={GRID_CAP} (grid-stride): {rec['alt']['new_us']:.1f} us/4tok  "
              f"{rec['alt']['new_gbs']:.1f} GB/s  paired {rec['alt']['speedup']:.3f}x")
    return rec


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_new = tk.Metal((HERE / "kernels_gemv_q8_x4_16b_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    test_bit_exact(m_ref, m_new, rng)
    test_vs_single(m_ref, m_new, rng)

    print("\nGPU kernel time (MTLCommandBuffer GPUStartTime/GPUEndTime, "
          "30 dispatches/cb, 25 interleaved pairs; median, min, max):")
    results = [bench_shape(m_ref, m_new, rng, rows, k) for rows, k in BENCH_SHAPES]

    print("\nsummary (4-token launch, fp16 scales, weight = rows*(K + K/32*2)):")
    print(f"  {'shape (rows,K)':<14} {'ntg':>9} {'x4 us':>8} {'x4 GB/s':>8} "
          f"{'16b us':>8} {'16b GB/s':>9} {'paired':>7} {'medians':>8} "
          f"{'4xw8 us':>8} {'vs 4xw8':>8}")
    for r in results:
        shape = "({},{})".format(r["rows"], r["k"])
        print(f"  {shape:<14} {r['ntg_ref']:>4}->{r['ntg_new']:<4} {r['ref_us']:>8.1f} "
              f"{r['ref_gbs']:>8.1f} {r['new_us']:>8.1f} {r['new_gbs']:>9.1f} "
              f"{r['speedup']:>6.3f}x {r['ratio_of_medians']:>7.3f}x "
              f"{r['single_us']:>8.1f} {r['vs_single']:>7.2f}x")
    print("\nfast-state summary (median of samples within 15% of each kernel's min):")
    print(f"  {'shape (rows,K)':<14} {'x4 us':>7} {'x4 GB/s':>8} {'16b us':>7} "
          f"{'16b GB/s':>9} {'ratio':>7} {'min ratio':>10}")
    for r in results:
        shape = "({},{})".format(r["rows"], r["k"])
        print(f"  {shape:<14} {r['fast_ref_us']:>7.1f} {r['fast_ref_gbs']:>8.1f} "
              f"{r['fast_new_us']:>7.1f} {r['fast_new_gbs']:>9.1f} "
              f"{r['fast_ratio']:>6.3f}x {r['ref_min_us'] / r['new_min_us']:>9.3f}x")
    print("\nmin-clock (best sample over 61 pairs):")
    print(f"  {'shape (rows,K)':<14} {'x4 min us':>9} {'x4 GB/s':>8} {'16b min us':>10} "
          f"{'16b GB/s':>9} {'min ratio':>9}")
    for r in results:
        shape = "({},{})".format(r["rows"], r["k"])
        print(f"  {shape:<14} {r['ref_min_us']:>9.1f} {r['ref_min_gbs']:>8.1f} "
              f"{r['new_min_us']:>10.1f} {r['new_min_gbs']:>9.1f} "
              f"{r['ref_min_us'] / r['new_min_us']:>8.3f}x")
    if any(r["alt"] is not None for r in results):
        print("\nproto with cap-512 grid (grid-stride):")
        print(f"  {'shape (rows,K)':<14} {'16b us':>8} {'16b GB/s':>9} {'paired':>7}")
        for r in results:
            if r["alt"] is not None:
                shape = "({},{})".format(r["rows"], r["k"])
                print(f"  {shape:<14} {r['alt']['new_us']:>8.1f} "
                      f"{r['alt']['new_gbs']:>9.1f} {r['alt']['speedup']:>6.3f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
