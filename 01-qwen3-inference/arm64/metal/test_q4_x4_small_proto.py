#!/usr/bin/env python3
"""gemv_q4_0_x4_w8 prototype: 8-byte-load 4-token Q4_0 GEMV vs gemv_q4_0_x4.

kernels_q4_x4_small_proto.msl adds gemv_q4_0_x4_w8 with the same parameter
list as kernels.msl:gemv_q4_0_x4: 8 lanes/row, 4 rows/simdgroup, 16 rows per
128-thread threadgroup, grid-stride (rp += ntg*16) -> ceil(rows/16) tgs, i.e.
64 tgs at 1024 rows (the 16-byte kernel uses 32 rows/tg -> 32 tgs).

1. Bit-exactness: the whole y buffer (u4 compare, including untouched padding
   sentinels) must equal gemv_q4_0_x4 bit for bit, and y[tok*y_stride + row]
   must equal 4 independent gemv_q4_0 runs. Cases: K=64/128/192/1024,
   rows=4..9 plus 17/33/64 (16-row threadgroup boundary and grid-stride
   rounds), w_off 0/1/2/4/8 (8-byte / 4-byte / half-only / byte-wise weight
   fallbacks), custom xq_stride (4/8/16/64-aligned, byte-only), xq_off and
   y_off, y_stride = rows + pad, forced small ntg (grid-stride) and oversized
   ntg (idle threadgroups), plus real row counts 1024/2051.
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   30 dispatches back-to-back inside ONE command buffer, baseline/prototype
   interleaved in alternating order, median reported; 4-token launch us and
   effective GB/s (weight bytes = rows*(K/2 + K/16), fp16 scales) for
   (1024,2048), (1024,3072), (4096,1024), (6144,1024). Baseline grid
   min(ceil(rows/32),512), prototype min(ceil(rows/16),512). Also times 4
   back-to-back gemv_q4_0 (single-token w8) dispatches as context.

Usage: python3 test_q4_x4_small_proto.py
"""
import sys
import time
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

REF_NAME = "gemv_q4_0_x4"
NEW_NAME = "gemv_q4_0_x4_w8"
REF_RPT = 32             # rows per 128-thread threadgroup (gemv_q4_0_x4)
NEW_RPT = 16             # rows per 128-thread threadgroup (gemv_q4_0_x4_w8)
SINGLE_RPT = 16          # rows per 128-thread threadgroup (gemv_q4_0)
THREADS = 128
GRID_CAP = 512           # host.S threadgroup cap
SENTINEL_WORD = 0x5A5A5A5A
BENCH_SHAPES = [(1024, 2048), (1024, 3072), (4096, 1024), (6144, 1024)]


def _ceil_div(a, b):
    return (a + b - 1) // b


def _ntg(rows, rpt, cap=GRID_CAP):
    return min(_ceil_div(rows, rpt), cap)


def _sentinel(nbytes):
    return np.full(nbytes // 4, SENTINEL_WORD, dtype=np.uint32).tobytes()


def make_q4_0_weights(rows, k, rng):
    """Q4_0 asmbin v4 packing: per 64-value chunk 32 bytes (low nibble =
    block 2c, high nibble = block 2c+1), then nb fp16 scales at k/2.
    Row stride = K/2 + K/16."""
    nb = k // 32
    codes = rng.integers(-8, 8, size=(rows, nb, 32))
    nib = (codes + 8).astype(np.uint8)
    chunks = nib.reshape(rows, k // 64, 2, 32)
    packed = (chunks[:, :, 0, :] | (chunks[:, :, 1, :] << 4)).reshape(rows, k // 2)
    sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
    raw = np.concatenate([packed, sc.astype("<f2").view(np.uint8).reshape(rows, nb * 2)],
                         axis=1)
    return raw.tobytes()


def _xq_batch(rng, k, stride, xq_off=0):
    """4 quantized tokens at xq_off + t * stride (K bytes + K/32 fp32 scales)."""
    xs = [rng.standard_normal(k).astype(np.float32) * 0.7 for _ in range(4)]
    qs = [tk.quantize_q8_0(x) for x in xs]
    buf = bytearray(xq_off + 4 * stride)
    for t, (_, _, b) in enumerate(qs):
        buf[xq_off + t * stride:xq_off + t * stride + len(b)] = b
    return bytes(buf), qs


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


def _params(w_prefix, xq_off, y_off, k, rows, stride, y_stride):
    return [c_uint64(w_prefix), c_uint64(xq_off), c_uint64(y_off), c_uint(k),
            c_uint(rows), c_uint(stride), c_uint(y_stride)]


def check_case(m_ref, m_new, rng, rows, k, w_prefix=0, xq_off=0, y_off=0,
               stride_extra=0, y_pad=3, ntg_ref=None, ntg_new=None):
    nb = k // 32
    stride = k + nb * 4 + stride_extra
    w_all = bytes(w_prefix) + make_q4_0_weights(rows, k, rng)
    xq_all, _ = _xq_batch(rng, k, stride, xq_off)
    y_stride = rows + y_pad
    y_init = _sentinel(y_off + 4 * y_stride * 4 + 16)
    params = _params(w_prefix, xq_off, y_off, k, rows, stride, y_stride)
    ntg_ref = _ntg(rows, REF_RPT) if ntg_ref is None else ntg_ref
    ntg_new = _ntg(rows, NEW_RPT) if ntg_new is None else ntg_new
    ref = _run(m_ref, REF_NAME, w_all, xq_all, y_init, params, (ntg_ref, 1, 1))
    got = _run(m_new, NEW_NAME, w_all, xq_all, y_init, params, (ntg_new, 1, 1))
    label = (f"rows={rows} K={k} w_off={w_prefix} xq_off={xq_off} "
             f"xq_stride={stride} y_off={y_off} y_stride={y_stride} "
             f"ntg_ref={ntg_ref} ntg_new={ntg_new}")
    _check_bufs(ref, got, y_init, rows, y_off, y_stride, NEW_NAME + " " + label)


def test_bit_exact(m_ref, m_new, rng):
    n = 0
    # 1) K sweep x rows 4..9; w_off cycles 0/4/2/1/8/2 so the 8-byte,
    #    4-byte, 2-byte-only (half scales) and byte-wise loaders all run;
    #    xq_off/y_off cycle through 8/4/byte-only alignment.
    w_by_row = {4: 0, 5: 4, 6: 2, 7: 1, 8: 8, 9: 2}
    x_by_row = {4: 0, 5: 8, 6: 4, 7: 2, 8: 8, 9: 4}
    y_by_row = {4: 0, 5: 4, 6: 8, 7: 12, 8: 0, 9: 4}
    for k in (64, 128, 192, 1024):
        for rows in range(4, 10):
            check_case(m_ref, m_new, rng, rows=rows, k=k, w_prefix=w_by_row[rows],
                       xq_off=x_by_row[rows], y_off=y_by_row[rows],
                       y_pad=3 if rows % 2 else 1)
            n += 1
    # 2) 16-row threadgroup boundary: rows=17 (second tg has 1 row), 33, 64.
    for k in (64, 192, 1024):
        for rows in (17, 33, 64):
            for wp in (0, 1, 2, 4, 8):
                check_case(m_ref, m_new, rng, rows=rows, k=k, w_prefix=wp,
                           xq_off=0 if wp % 8 == 0 else (4 if wp % 4 == 0 else 2),
                           y_off=0 if wp % 4 == 0 else 12,
                           y_pad=1 if wp % 2 else 3)
                n += 1
    # 3) custom xq_stride / xq_off / y_off / y_stride (token rows at mixed
    #    8-byte, 4-byte and byte-only alignment).
    for c in (
        dict(rows=9, k=1024, stride_extra=4),                          # t0 8B, t1 4B
        dict(rows=9, k=1024, stride_extra=8, xq_off=8),                # all 8B
        dict(rows=5, k=1024, stride_extra=1, xq_off=2),                # byte-wise x
        dict(rows=7, k=192, stride_extra=4, xq_off=12, y_off=4),
        dict(rows=6, k=128, stride_extra=8, xq_off=8, y_off=12, y_pad=5),
        dict(rows=33, k=1024, stride_extra=64, xq_off=16),             # all 8B
        dict(rows=8, k=128, stride_extra=0, xq_off=0, y_pad=0),
        dict(rows=64, k=192, stride_extra=4, xq_off=4, y_pad=2),
    ):
        check_case(m_ref, m_new, rng, **c)
        n += 1
    # 4) grid-stride: forced tiny grids over 17/33/64 rows, oversized grids.
    for c in (
        dict(rows=33, k=192, ntg_new=1, w_prefix=1),
        dict(rows=33, k=64, ntg_new=1),
        dict(rows=64, k=128, ntg_new=1),
        dict(rows=64, k=1024, ntg_new=1, w_prefix=4),
        dict(rows=64, k=192, ntg_new=2),
        dict(rows=33, k=1024, ntg_new=2, ntg_ref=1),
        dict(rows=9, k=128, ntg_new=64),
        dict(rows=17, k=64, ntg_new=1, ntg_ref=1, w_prefix=2),
    ):
        check_case(m_ref, m_new, rng, **c)
        n += 1
    # 5) real row counts with unaligned offsets.
    for c in (
        dict(rows=1024, k=1024, w_prefix=1),
        dict(rows=1024, k=1024, w_prefix=2, xq_off=4, y_off=64),
        dict(rows=1024, k=1024, w_prefix=4),
        dict(rows=1024, k=2048, w_prefix=8, y_off=4),
        dict(rows=1024, k=3072, w_prefix=2),
        dict(rows=1024, k=3072, w_prefix=0, xq_off=8),
        dict(rows=2051, k=192, w_prefix=1, xq_off=4, stride_extra=4),
        dict(rows=2051, k=1024, w_prefix=16),
    ):
        check_case(m_ref, m_new, rng, **c)
        n += 1
    print(f"PASS bit-exact: {n} cases, {NEW_NAME} == {REF_NAME} bit-for-bit "
          f"(K=64/128/192/1024, rows=4..9/17/33/64/1024/2051, "
          f"w_off 0/1/2/4/8/16, custom xq_stride/xq_off/y_off/y_stride, "
          f"grid-stride ntg=1/2 and idle ntg=64, y padding sentinels)")


def test_vs_single(m_ref, m_new, rng):
    """Extra: gemv_q4_0_x4_w8 == 4 independent gemv_q4_0 runs (single-token w8)."""
    for rows, k in ((5, 192), (9, 1024), (17, 64), (64, 128), (33, 1024)):
        stride = k + (k // 32) * 4
        w_bytes = make_q4_0_weights(rows, k, rng)
        xq_all, qs = _xq_batch(rng, k, stride)
        wb = m_ref.buffer(w_bytes)
        ref = []
        for _, _, b in qs:
            xb = m_ref.buffer(b)
            yb = m_ref.buffer(bytes(rows * 4))
            m_ref.run("gemv_q4_0", [wb, xb, yb],
                      [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows)],
                      (_ntg(rows, SINGLE_RPT, 65535), 1, 1), (THREADS, 1, 1))
            ref.append(np.frombuffer(m_ref.read(yb, rows * 4), dtype=np.uint32))
        params = _params(0, 0, 0, k, rows, stride, rows)
        got = np.frombuffer(_run(m_new, NEW_NAME, w_bytes, xq_all,
                                 bytes(4 * rows * 4), params,
                                 (_ntg(rows, NEW_RPT), 1, 1)), dtype=np.uint32).reshape(4, rows)
        for t in range(4):
            if not np.array_equal(got[t], ref[t]):
                print(f"FAIL {NEW_NAME} vs 4x gemv_q4_0 rows={rows} K={k} tok={t}")
                raise SystemExit(1)
    print(f"PASS {NEW_NAME} == 4x gemv_q4_0 rows=5/9/17/33/64 K=64/128/192/1024")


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


def bench_shape(m_ref, m_new, rng, rows, k, reps=30, pairs=41, ctx_pairs=21):
    nb = k // 32
    stride = (k + nb * 4 + 63) & ~63
    wbytes = rows * (k // 2 + k // 16)
    w_bytes = make_q4_0_weights(rows, k, rng)
    xq_all, _ = _xq_batch(rng, k, stride)
    threads = (THREADS, 1, 1)
    params = _params(0, 0, 0, k, rows, stride, rows)
    ntg_ref = _ntg(rows, REF_RPT)
    ntg_new = _ntg(rows, NEW_RPT)
    y_nbytes = 4 * rows * 4

    wb_r, xb_r, yb_r = m_ref.buffer(w_bytes), m_ref.buffer(xq_all), m_ref.buffer(bytes(y_nbytes))
    wb_n, xb_n, yb_n = m_new.buffer(w_bytes), m_new.buffer(xq_all), m_new.buffer(bytes(y_nbytes))
    bufs_r, bufs_n = [wb_r, xb_r, yb_r], [wb_n, xb_n, yb_n]
    calls_ref = [(REF_NAME, bufs_r, params, (ntg_ref, 1, 1), threads)]
    calls_new = [(NEW_NAME, bufs_n, params, (ntg_new, 1, 1), threads)]

    # sanity: bit-exact at the benchmark shape too
    m_ref.run(REF_NAME, bufs_r, params, (ntg_ref, 1, 1), threads)
    m_new.run(NEW_NAME, bufs_n, params, (ntg_new, 1, 1), threads)
    ref_y = np.frombuffer(m_ref.read(yb_r, y_nbytes), dtype=np.uint32)
    got_y = np.frombuffer(m_new.read(yb_n, y_nbytes), dtype=np.uint32)
    if not np.array_equal(ref_y, got_y):
        bad = np.flatnonzero(ref_y != got_y)
        print(f"FAIL bench-shape {NEW_NAME} rows={rows} K={k}: {bad.size} mismatches, "
              f"first word {bad[0]} got {got_y[bad[0]]:#010x} want {ref_y[bad[0]]:#010x}")
        raise SystemExit(1)

    # 4x gemv_q4_0 (single-token w8, 4 dispatches per repeat) as context
    yb_single = m_ref.buffer(bytes(y_nbytes))
    calls_single = []
    for t in range(4):
        p = [c_uint64(0), c_uint64(t * stride), c_uint64(t * rows * 4), c_uint(k),
             c_uint(rows)]
        calls_single.append(("gemv_q4_0", [wb_r, xb_r, yb_single], p,
                             (_ntg(rows, SINGLE_RPT), 1, 1), threads))
        m_ref.run("gemv_q4_0", calls_single[t][1], p, (_ntg(rows, SINGLE_RPT), 1, 1), threads)
    single_y = np.frombuffer(m_ref.read(yb_single, y_nbytes), dtype=np.uint32)
    if not np.array_equal(got_y, single_y):
        print(f"FAIL bench-shape {NEW_NAME} vs 4x gemv_q4_0 rows={rows} K={k}")
        raise SystemExit(1)

    # GPU clock warm-up: ~1 s of alternating dispatches before sampling.
    warm = time.perf_counter() + 1.0
    while time.perf_counter() < warm:
        _encode_cb(m_ref, calls_ref, reps)
        _encode_cb(m_new, calls_new, reps)

    ta, tb = _pair_samples(m_ref, calls_ref, m_new, calls_new, reps, pairs)
    med_r, med_n = float(np.median(ta)), float(np.median(tb))
    ratio = float(np.median(tb / ta))
    rq = np.percentile(tb / ta, [25, 75])
    # GPU clock state is bimodal on this machine; report the fast-state
    # medians (samples within 15% of each kernel's own minimum) too.
    fast_r = ta[ta <= ta.min() * 1.15]
    fast_n = tb[tb <= tb.min() * 1.15]
    fast_med_r, fast_med_n = float(np.median(fast_r)), float(np.median(fast_n))

    ts, tn = _pair_samples(m_ref, calls_single, m_new, calls_new, reps, ctx_pairs)
    med_s = float(np.median(ts))

    rec = dict(rows=rows, k=k, wbytes=wbytes, ntg_ref=ntg_ref, ntg_new=ntg_new,
               ref_us=med_r * 1e6, new_us=med_n * 1e6,
               ref_gbs=wbytes / med_r / 1e9, new_gbs=wbytes / med_n / 1e9,
               speedup=1.0 / ratio, ratio_q25=float(rq[0]), ratio_q75=float(rq[1]),
               ratio_of_medians=med_r / med_n,
               ref_min_us=float(np.min(ta)) * 1e6, new_min_us=float(np.min(tb)) * 1e6,
               ref_min_gbs=wbytes / float(np.min(ta)) / 1e9,
               new_min_gbs=wbytes / float(np.min(tb)) / 1e9,
               fast_ref_us=fast_med_r * 1e6, fast_new_us=fast_med_n * 1e6,
               fast_ref_gbs=wbytes / fast_med_r / 1e9,
               fast_new_gbs=wbytes / fast_med_n / 1e9,
               fast_ratio=fast_med_r / fast_med_n,
               single_us=med_s * 1e6, single_gbs=wbytes / med_s / 1e9,
               vs_single=float(np.median(ts / tn)))

    print()
    print(f"shape rows={rows} K={k} fp16 scales, weight={wbytes / 1e6:.2f} MB, "
          f"reps/cb={reps}, pairs={pairs}")
    print(f"  {'kernel':<24} {'ntg':>5} {'us/4tok med':>12} {'min':>7} {'GB/s':>7}")
    for name, us, mn, gbs, ntg in (
            (REF_NAME, rec["ref_us"], rec["ref_min_us"], rec["ref_gbs"], ntg_ref),
            (NEW_NAME, rec["new_us"], rec["new_min_us"], rec["new_gbs"], ntg_new),
            ("4x gemv_q4_0 (4 disp)", rec["single_us"], 0.0, rec["single_gbs"], "-")):
        print(f"  {name:<24} {str(ntg):>5} {us:>12.1f} {mn:>7.1f} {gbs:>7.1f}")
    print(f"  speedup {NEW_NAME} vs {REF_NAME}: paired median-of-ratios "
          f"{rec['speedup']:.3f}x (IQR {1.0 / rec['ratio_q75']:.3f}-{1.0 / rec['ratio_q25']:.3f}x), "
          f"ratio-of-medians {rec['ratio_of_medians']:.3f}x; "
          f"vs 4x gemv_q4_0: {rec['vs_single']:.3f}x")
    print(f"  fast-state (within 15% of min): {REF_NAME} {rec['fast_ref_us']:.1f} us "
          f"({rec['fast_ref_gbs']:.1f} GB/s) vs {NEW_NAME} {rec['fast_new_us']:.1f} us "
          f"({rec['fast_new_gbs']:.1f} GB/s), ratio {rec['fast_ratio']:.3f}x")
    return rec


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_new = tk.Metal((HERE / "kernels_q4_x4_small_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    test_bit_exact(m_ref, m_new, rng)
    test_vs_single(m_ref, m_new, rng)

    print("\nGPU kernel time (MTLCommandBuffer GPUStartTime/GPUEndTime, "
          f"{30} dispatches/cb, interleaved pairs; median/min):")
    results = [bench_shape(m_ref, m_new, rng, rows, k) for rows, k in BENCH_SHAPES]

    print("\nsummary (4-token launch, fp16 scales, weight = rows*(K/2 + K/16)):")
    print(f"  {'shape (rows,K)':<14} {'ntg 16b->w8':>12} {'16b us':>8} {'16b GB/s':>8} "
          f"{'w8 us':>8} {'w8 GB/s':>8} {'paired':>7} {'medians':>8} {'4xw8 us':>8} {'vs 4xw8':>7}")
    for r in results:
        shape = "({},{})".format(r["rows"], r["k"])
        print(f"  {shape:<14} {str(r['ntg_ref']) + '->' + str(r['ntg_new']):>12} "
              f"{r['ref_us']:>8.1f} {r['ref_gbs']:>8.1f} {r['new_us']:>8.1f} "
              f"{r['new_gbs']:>8.1f} {r['speedup']:>6.3f}x "
              f"{r['ratio_of_medians']:>7.3f}x {r['single_us']:>8.1f} {r['vs_single']:>6.2f}x")
    print("\nfast-state summary (median of samples within 15% of each kernel's min):")
    print(f"  {'shape (rows,K)':<14} {'16b us':>7} {'16b GB/s':>8} {'w8 us':>7} "
          f"{'w8 GB/s':>8} {'ratio':>7} {'min ratio':>10}")
    for r in results:
        shape = "({},{})".format(r["rows"], r["k"])
        print(f"  {shape:<14} {r['fast_ref_us']:>7.1f} {r['fast_ref_gbs']:>8.1f} "
              f"{r['fast_new_us']:>7.1f} {r['fast_new_gbs']:>8.1f} "
              f"{r['fast_ratio']:>6.3f}x {r['ref_min_us'] / r['new_min_us']:>9.3f}x")
    print("\nmin-clock (best sample over all pairs):")
    print(f"  {'shape (rows,K)':<14} {'16b min us':>10} {'16b GB/s':>8} {'w8 min us':>9} "
          f"{'w8 GB/s':>8} {'min ratio':>9}")
    for r in results:
        shape = "({},{})".format(r["rows"], r["k"])
        print(f"  {shape:<14} {r['ref_min_us']:>10.1f} {r['ref_min_gbs']:>8.1f} "
              f"{r['new_min_us']:>9.1f} {r['new_min_gbs']:>8.1f} "
              f"{r['ref_min_us'] / r['new_min_us']:>8.3f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
