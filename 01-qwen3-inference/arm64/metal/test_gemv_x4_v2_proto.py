#!/usr/bin/env python3
"""gemv_q8_0_x4_w8 / gemv_q4_0_x4_16b prototypes: wide-load 4-token batch GEMV.

Compiles kernels_gemv_x4_v2_proto.msl (gemv_q8_0_x4_w8, gemv_q4_0_x4_16b) and
kernels.msl (gemv_q8_0_x4, gemv_q4_0_x4) through the ctypes Metal harness in
test_kernels.py.

1. Bit-exactness: the new kernels must equal the existing x4 kernels bit for
   bit (u4 compare of the whole y buffer, including untouched padding
   sentinels):
     - gemv_q8_0_x4_w8 vs gemv_q8_0_x4: K=64/96/128/160/1024, fp16/fp32 scales,
       rows=4..9 (plus 17/33 for multi-round grid-stride), custom xq_stride
       (tight / 4-aligned / 64-aligned), y_stride = rows + pad, unaligned
       w_off (1/2/3), xq_off 4-aligned but not 8-aligned, y_off, and small
       ntg so the grid-stride loop runs several rounds.
     - gemv_q4_0_x4_16b vs gemv_q4_0_x4: K=64/128/192/1024, rows=4..9 (plus 17),
       custom xq_stride / y_stride, w_off 0/2 (the reference uses ushort loads,
       so odd w_off is not comparable), xq_off/y_off, small ntg.
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   30 dispatches back-to-back inside ONE command buffer, old/new interleaved
   in alternating pairs, median reported; 4-token launch us per shape.

Usage: python3 test_gemv_x4_v2_proto.py
"""
import sys
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

PROTO = "kernels_gemv_x4_v2_proto.msl"
GRID_CAP = 512           # host.S threadgroup cap
SENTINEL_WORD = 0x5A5A5A5A
BENCH_SHAPES = [(4096, 1024), (6144, 1024), (1024, 2048), (1024, 3072)]


def _align64(n):
    return (n + 63) & ~63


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


def make_q4_rows(rows, k, rng):
    """Random Q4_0 rows: K/2 packed bytes (low nibble = block 2c, high = 2c+1)
    then nb fp16 scales; row stride K/2 + K/16 (same as test_q4_v2_proto)."""
    nb = k // 32
    codes = rng.integers(-8, 8, size=(rows, nb, 32))
    nib = (codes + 8).astype(np.uint8)
    chunks = nib.reshape(rows, k // 64, 2, 32)
    packed = (chunks[:, :, 0, :] | (chunks[:, :, 1, :] << 4)).reshape(rows, k // 2)
    sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
    raw = np.concatenate([packed, sc.astype("<f2").view(np.uint8).reshape(rows, nb * 2)],
                         axis=1)
    return raw.tobytes()


def _run(m, name, w_all, xq_all, y_init, params, grid, threads=(128, 1, 1)):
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


def check_q8_case(m_ref, m_new, rng, rows, k, fp16=True, w_prefix=0, xq_off=0, y_off=0,
                  stride_extra=0, y_pad=3, ntg=None):
    nb = k // 32
    stride = k + nb * 4 + stride_extra
    w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, fp16)
    w_all = bytes(w_prefix) + w_bytes
    xq_all = _xq_batch(rng, k, stride, xq_off)
    y_stride = rows + y_pad
    y_init = _sentinel(y_off + 4 * y_stride * 4 + 16)
    if ntg is None:
        ntg = min((rows + 7) // 8, GRID_CAP)
    params = [c_uint64(w_prefix), c_uint64(xq_off), c_uint64(y_off), c_uint(k), c_uint(rows),
              c_uint(1 if fp16 else 0), c_uint(stride), c_uint(y_stride)]
    grid = (ntg, 1, 1)
    ref = _run(m_ref, "gemv_q8_0_x4", w_all, xq_all, y_init, params, grid)
    got = _run(m_new, "gemv_q8_0_x4_w8", w_all, xq_all, y_init, params, grid)
    label = (f"rows={rows} K={k} {'fp16' if fp16 else 'fp32'} w_off={w_prefix} "
             f"xq_off={xq_off} xq_stride={stride} y_off={y_off} y_stride={y_stride} ntg={ntg}")
    _check_bufs(ref, got, y_init, rows, y_off, y_stride, "gemv_q8_0_x4_w8 " + label)
    print("PASS gemv_q8_0_x4_w8 bit-exact " + label)


def test_q8_bit_exact(m_ref, m_new, rng):
    cases = [
        dict(rows=4, k=64, fp16=True),                              # pure tail nb=2
        dict(rows=5, k=96, fp16=True, w_prefix=1),                  # tail nb=3, odd w_off
        dict(rows=6, k=128, fp16=True),                             # groups only
        dict(rows=7, k=160, fp16=True, w_prefix=3),                 # ngroups=1 + tail 1
        dict(rows=8, k=128, fp16=False),                            # fp32 scales
        dict(rows=9, k=1024, fp16=True),                            # ngroups=8, tail 0
        dict(rows=9, k=1024, fp16=False, w_prefix=2, xq_off=16, y_off=12),
        dict(rows=6, k=64, fp16=False, w_prefix=3),                 # pure tail fp32, odd w_off
        dict(rows=5, k=128, fp16=True, xq_off=4, y_off=4),          # xq 4-aligned not 8
        dict(rows=7, k=160, fp16=True, xq_off=12, stride_extra=4),  # stride 4-aligned not 8
        dict(rows=6, k=96, fp16=True, stride_extra=8),
        dict(rows=4, k=96, fp16=True, ntg=1),
        dict(rows=9, k=160, fp16=True, ntg=1),                      # grid-stride 2 rounds
        dict(rows=17, k=128, fp16=True, ntg=2),                     # grid-stride 2 rounds
        dict(rows=33, k=128, fp16=True, ntg=3),                     # grid-stride 3 rounds
        dict(rows=5, k=1024, fp16=True, ntg=1, w_prefix=1),
        dict(rows=9, k=128, fp16=True, ntg=64),                     # ntg > rows/8: idle tgs
    ]
    for c in cases:
        check_q8_case(m_ref, m_new, rng, **c)
    print(f"PASS all {len(cases)} gemv_q8_0_x4_w8 bit-exact cases")


def check_q4_case(m_ref, m_new, rng, rows, k, w_prefix=0, xq_off=0, y_off=0,
                  stride_extra=0, y_pad=3, ntg=None):
    nb = k // 32
    stride = k + nb * 4 + stride_extra
    w_bytes = make_q4_rows(rows, k, rng)
    w_all = bytes(w_prefix) + w_bytes
    xq_all = _xq_batch(rng, k, stride, xq_off)
    y_stride = rows + y_pad
    y_init = _sentinel(y_off + 4 * y_stride * 4 + 16)
    if ntg is None:
        ntg = min((rows + 31) // 32, GRID_CAP)
    params = [c_uint64(w_prefix), c_uint64(xq_off), c_uint64(y_off), c_uint(k), c_uint(rows),
              c_uint(stride), c_uint(y_stride)]
    grid = (ntg, 1, 1)
    ref = _run(m_ref, "gemv_q4_0_x4", w_all, xq_all, y_init, params, grid)
    got = _run(m_new, "gemv_q4_0_x4_16b", w_all, xq_all, y_init, params, grid)
    label = (f"rows={rows} K={k} w_off={w_prefix} xq_off={xq_off} xq_stride={stride} "
             f"y_off={y_off} y_stride={y_stride} ntg={ntg}")
    _check_bufs(ref, got, y_init, rows, y_off, y_stride, "gemv_q4_0_x4_16b " + label)
    print("PASS gemv_q4_0_x4_16b bit-exact " + label)


def test_q8_vs_single(m_ref, m_new, rng):
    """Extra: gemv_q8_0_x4_w8 == 4 independent gemv_q8_0 runs (not only x4)."""
    for rows, k, fp16 in ((5, 160, True), (9, 1024, True), (6, 1024, False)):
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
                       c_uint(1 if fp16 else 0)], ((rows + 3) // 4, 1, 1), (128, 1, 1))
            ref.append(np.frombuffer(m_ref.read(yb, rows * 4), dtype=np.uint32))
        params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
                  c_uint(1 if fp16 else 0), c_uint(stride), c_uint(rows)]
        ntg = min((rows + 7) // 8, GRID_CAP)
        got = np.frombuffer(_run(m_new, "gemv_q8_0_x4_w8", w_bytes, bytes(xq_all),
                                 bytes(4 * rows * 4), params, (ntg, 1, 1)),
                            dtype=np.uint32).reshape(4, rows)
        for t in range(4):
            if not np.array_equal(got[t], ref[t]):
                print(f"FAIL gemv_q8_0_x4_w8 vs single gemv_q8_0 rows={rows} K={k} tok={t}")
                raise SystemExit(1)
        print(f"PASS gemv_q8_0_x4_w8 == 4x gemv_q8_0 rows={rows} K={k} "
              f"{'fp16' if fp16 else 'fp32'}")


def test_q4_vs_single(m_ref, m_new, rng):
    """Extra: gemv_q4_0_x4_16b == 4 independent gemv_q4_0_16b runs."""
    for rows, k in ((5, 192), (9, 1024)):
        nb = k // 32
        stride = _align64(k + nb * 4)
        w_bytes = make_q4_rows(rows, k, rng)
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
            m_ref.run("gemv_q4_0_16b", [wb, xb, yb],
                      [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows)],
                      ((rows + 31) // 32, 1, 1), (128, 1, 1))
            ref.append(np.frombuffer(m_ref.read(yb, rows * 4), dtype=np.uint32))
        params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
                  c_uint(stride), c_uint(rows)]
        ntg = min((rows + 31) // 32, GRID_CAP)
        got = np.frombuffer(_run(m_new, "gemv_q4_0_x4_16b", w_bytes, bytes(xq_all),
                                 bytes(4 * rows * 4), params, (ntg, 1, 1)),
                            dtype=np.uint32).reshape(4, rows)
        for t in range(4):
            if not np.array_equal(got[t], ref[t]):
                print(f"FAIL gemv_q4_0_x4_16b vs single gemv_q4_0_16b rows={rows} K={k} tok={t}")
                raise SystemExit(1)
        print(f"PASS gemv_q4_0_x4_16b == 4x gemv_q4_0_16b rows={rows} K={k}")


def test_q4_bit_exact(m_ref, m_new, rng):
    cases = [
        dict(rows=4, k=64),                                   # tail pair (K&64)
        dict(rows=5, k=128),                                  # groups only
        dict(rows=6, k=192),                                  # group + tail pair
        dict(rows=7, k=1024),
        dict(rows=9, k=1024, w_prefix=2, xq_off=16, y_off=8),  # 2-aligned rows, offsets
        dict(rows=5, k=64, w_prefix=2, stride_extra=8),
        dict(rows=8, k=128, stride_extra=4, xq_off=8),        # xq 8-aligned not 16
        dict(rows=6, k=128, ntg=1),
        dict(rows=9, k=192, ntg=1),                           # grid-stride 2 rounds
        dict(rows=17, k=128, ntg=1),                          # grid-stride 2 rounds
        dict(rows=9, k=64, ntg=64),                           # ntg > rows/32: idle tgs
    ]
    for c in cases:
        check_q4_case(m_ref, m_new, rng, **c)
    print(f"PASS all {len(cases)} gemv_q4_0_x4_16b bit-exact cases")


# ---------------------------------------------------------------------------
# Throughput: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, params, grid, threads, reps):
    """Encode `reps` back-to-back dispatches into ONE command buffer."""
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


def bench_pair(m_ref, ref_name, m_new, new_name, rng, rows, k, kind, reps=30, pairs=21):
    nb = k // 32
    stride = _align64(k + nb * 4)
    xq_all = _xq_batch(rng, k, stride)
    threads = (128, 1, 1)
    if kind == "q8":
        w_bytes, _, _ = tk.make_q8_0_weights(rows, k, rng, True)
        wbytes = rows * (k + nb * 2)
        params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
                  c_uint(1), c_uint(stride), c_uint(rows)]
        ntg_ref = min((rows + 3) // 4, GRID_CAP)
        ntg_new = min((rows + 7) // 8, GRID_CAP)
    else:
        w_bytes = make_q4_rows(rows, k, rng)
        wbytes = rows * (k // 2 + nb * 2)
        params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
                  c_uint(stride), c_uint(rows)]
        ntg_ref = min((rows + 3) // 4, GRID_CAP)
        ntg_new = min((rows + 31) // 32, GRID_CAP)
    y_nbytes = 4 * rows * 4
    grid_r, grid_n = (ntg_ref, 1, 1), (ntg_new, 1, 1)
    wb_r, xb_r, yb_r = m_ref.buffer(w_bytes), m_ref.buffer(xq_all), m_ref.buffer(bytes(y_nbytes))
    wb_n, xb_n, yb_n = m_new.buffer(w_bytes), m_new.buffer(xq_all), m_new.buffer(bytes(y_nbytes))
    bufs_r, bufs_n = [wb_r, xb_r, yb_r], [wb_n, xb_n, yb_n]

    # sanity: bit-exact at the benchmark shape too
    m_ref.run(ref_name, bufs_r, params, grid_r, threads)
    m_new.run(new_name, bufs_n, params, grid_n, threads)
    ref_y = np.frombuffer(m_ref.read(yb_r, y_nbytes), dtype=np.uint32)
    got_y = np.frombuffer(m_new.read(yb_n, y_nbytes), dtype=np.uint32)
    if not np.array_equal(ref_y, got_y):
        bad = np.flatnonzero(ref_y != got_y)
        print(f"FAIL bench-shape {new_name} rows={rows} K={k}: {bad.size} mismatches, "
              f"first word {bad[0]} got {got_y[bad[0]]:#010x} want {ref_y[bad[0]]:#010x}")
        raise SystemExit(1)

    _encode_cb(m_ref, ref_name, bufs_r, params, grid_r, threads, reps)
    _encode_cb(m_new, new_name, bufs_n, params, grid_n, threads, reps)
    s_ref, s_new = [], []
    for i in range(pairs):
        if i % 2 == 0:
            s_ref.append(_encode_cb(m_ref, ref_name, bufs_r, params, grid_r, threads, reps))
            s_new.append(_encode_cb(m_new, new_name, bufs_n, params, grid_n, threads, reps))
        else:
            s_new.append(_encode_cb(m_new, new_name, bufs_n, params, grid_n, threads, reps))
            s_ref.append(_encode_cb(m_ref, ref_name, bufs_r, params, grid_r, threads, reps))
    med_ref, med_new = float(np.median(s_ref)), float(np.median(s_new))
    ratio = float(np.median([a / b for a, b in zip(s_new, s_ref)]))
    print(f"{kind} rows={rows} K={k} fp16 weight={wbytes / 1e6:.2f} MB "
          f"ntg {ntg_ref}->{ntg_new} reps={reps} pairs={pairs}")
    print(f"  {ref_name:<16}: {med_ref * 1e6:8.1f} us/4tok  {wbytes / med_ref / 1e9:6.1f} GB/s  "
          f"(min {min(s_ref) * 1e6:.1f} max {max(s_ref) * 1e6:.1f})")
    print(f"  {new_name:<16}: {med_new * 1e6:8.1f} us/4tok  {wbytes / med_new / 1e9:6.1f} GB/s  "
          f"(min {min(s_new) * 1e6:.1f} max {max(s_new) * 1e6:.1f})")
    print(f"  speedup: paired median-of-ratios {1.0 / ratio:.3f}x, "
          f"ratio-of-medians {med_ref / med_new:.3f}x")
    return dict(kind=kind, rows=rows, k=k, ref_us=med_ref * 1e6, new_us=med_new * 1e6,
                ref_gbs=wbytes / med_ref / 1e9, new_gbs=wbytes / med_new / 1e9,
                speedup=1.0 / ratio, ratio_of_medians=med_ref / med_new)


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_new = tk.Metal((HERE / PROTO).read_text())
    rng = np.random.default_rng(20261223)

    test_q8_bit_exact(m_ref, m_new, rng)
    test_q4_bit_exact(m_ref, m_new, rng)
    test_q8_vs_single(m_ref, m_new, rng)
    test_q4_vs_single(m_ref, m_new, rng)

    print("\nGPU kernel time (MTLCommandBuffer GPUStartTime/GPUEndTime, "
          "30 dispatches/cb, 21 interleaved pairs, median):")
    results = []
    for kind, ref_name, new_name in (("q8", "gemv_q8_0_x4", "gemv_q8_0_x4_w8"),
                                     ("q4", "gemv_q4_0_x4", "gemv_q4_0_x4_16b")):
        for rows, k in BENCH_SHAPES:
            results.append(bench_pair(m_ref, ref_name, m_new, new_name, rng, rows, k, kind))

    print("\nsummary (4-token launch, median us):")
    print(f"  {'kind':<4} {'shape (rows,K)':<16} {'old us':>8} {'old GB/s':>9} "
          f"{'new us':>8} {'new GB/s':>9} {'paired':>8} {'medians':>8}")
    for r in results:
        label = "({},{})".format(r["rows"], r["k"])
        print(f"  {r['kind']:<4} {label:<16} {r['ref_us']:>8.1f} "
              f"{r['ref_gbs']:>9.1f} {r['new_us']:>8.1f} {r['new_gbs']:>9.1f} "
              f"{r['speedup']:>7.3f}x {r['ratio_of_medians']:>7.3f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
