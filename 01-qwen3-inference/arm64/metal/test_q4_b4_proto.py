#!/usr/bin/env python3
"""gemv_q4_0_x4 prototype: 4-token batched Q4_0 GEMV vs 4x single-token gemv_q4_0.

Compiles kernels_q4_b4_proto.msl (gemv_q4_0_x4) and kernels.msl (gemv_q4_0)
through the ctypes Metal harness in test_kernels.py.

1. Bit-exactness: y[tok*y_stride + row] from one gemv_q4_0_x4 dispatch must equal
   the concatenation of 4 single-token gemv_q4_0 dispatches (token t at
   xq_off + t*xq_stride, output at y_off + (t*y_stride + row)*4 bytes),
   bit-for-bit, including the untouched padding bytes of the y buffer.
   Coverage: K=64/128/192/256/320/384/448/1024 (tail pair when K&64; the
   Q4_0 pair-packed layout requires K % 64 == 0), rows=4..9 (non-multiples
   of 4), custom xq_stride / y_stride, unaligned w_off, nonzero xq_off / y_off.
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime.
   Baseline = 4 single-token dispatches per repetition inside one command
   buffer; x4 = 1 dispatch per repetition. Baseline and x4 are interleaved in
   pairs and the median is reported, both as total us per 4 tokens and per
   token.

Usage: python3 test_q4_b4_proto.py
"""
import sys
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

# (rows, K) benchmark shapes.
BENCH_SHAPES = [(4096, 1024), (6144, 1024), (1024, 3072)]


def _ntg(rows):
    return min((rows + 3) // 4, 512)


def make_q4_rows(rows, k, rng):
    """Random Q4_0 rows: K/2 packed bytes (low nibble = block 2c, high = 2c+1)
    then nb fp16 scales; row stride K/2 + K/16.  K must be a multiple of 64:
    the 2-blocks-per-32-byte-chunk packing has no layout for an odd block count."""
    assert k % 64 == 0, "Q4_0 pair-packed layout needs K % 64 == 0"
    nb = k // 32
    codes = rng.integers(-8, 8, size=(rows, nb, 32))
    nib = (codes + 8).astype(np.uint8)
    chunks = nib.reshape(rows, k // 64, 2, 32)
    packed = (chunks[:, :, 0, :] | (chunks[:, :, 1, :] << 4)).reshape(rows, k // 2)
    sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
    raw = np.concatenate([packed, sc.astype("<f2").view(np.uint8).reshape(rows, nb * 2)],
                         axis=1)
    return raw.tobytes()


def make_xq_tokens(rng, k, xq_stride, xq_off, ntok=4):
    """4 quantized activation rows placed at xq_off + t*xq_stride."""
    nb = k // 32
    tok_bytes = k + nb * 4
    assert xq_stride >= tok_bytes and xq_stride % 4 == 0 and xq_off % 4 == 0
    total = xq_off + (ntok - 1) * xq_stride + tok_bytes
    buf = bytearray(total)
    for t in range(ntok):
        x = (rng.standard_normal(k) * 0.7).astype(np.float32)
        _, _, xq_bytes = tk.quantize_q8_0(x)
        assert len(xq_bytes) == tok_bytes
        start = xq_off + t * xq_stride
        buf[start:start + tok_bytes] = xq_bytes
    return bytes(buf)


def _run_single(m, wb, xb, yb, rows, k, w_off, xq_off, y_off):
    m.run("gemv_q4_0", [wb, xb, yb],
          [c_uint64(w_off), c_uint64(xq_off), c_uint64(y_off), c_uint(k), c_uint(rows)],
          ((rows + 3) // 4, 1, 1), (128, 1, 1))


def _run_x4(m, wb, xb, yb, rows, k, w_off, xq_off, y_off, xq_stride, y_stride):
    m.run("gemv_q4_0_x4", [wb, xb, yb],
          [c_uint64(w_off), c_uint64(xq_off), c_uint64(y_off),
           c_uint(k), c_uint(rows), c_uint(xq_stride), c_uint(y_stride)],
          (_ntg(rows), 1, 1), (128, 1, 1))


# ---------------------------------------------------------------------------
# Bit-exactness: one gemv_q4_0_x4 == 4x single-token gemv_q4_0
# ---------------------------------------------------------------------------
def check_case(m_ref, m_x4, rng, rows, k, w_prefix=0, xq_off=0, y_off=0,
               xq_stride_extra=0, y_stride_extra=0):
    nb = k // 32
    tok_bytes = k + nb * 4
    xq_stride = tok_bytes + xq_stride_extra
    y_stride = rows + y_stride_extra
    w_bytes = make_q4_rows(rows, k, rng)
    w_all = bytes(w_prefix) + w_bytes
    xq_all = make_xq_tokens(rng, k, xq_stride, xq_off)
    y_nfloats = y_off + 3 * y_stride + rows
    y_nbytes = y_nfloats * 4
    sentinel = np.full(y_nfloats, np.uint32(0xA5A5A5A5), dtype=np.uint32).view(np.float32).tobytes()

    # reference: 4 separate single-token dispatches into the same y buffer
    wb_r = m_ref.buffer(w_all)
    xb_r = m_ref.buffer(xq_all)
    yb_r = m_ref.buffer(sentinel)
    for t in range(4):
        _run_single(m_ref, wb_r, xb_r, yb_r, rows, k, w_prefix,
                    xq_off + t * xq_stride, y_off + t * y_stride * 4)
    ref_raw = m_ref.read(yb_r, y_nbytes)

    # x4: one dispatch
    wb_x = m_x4.buffer(w_all)
    xb_x = m_x4.buffer(xq_all)
    yb_x = m_x4.buffer(sentinel)
    _run_x4(m_x4, wb_x, xb_x, yb_x, rows, k, w_prefix, xq_off, y_off, xq_stride, y_stride)
    got_raw = m_x4.read(yb_x, y_nbytes)

    label = (f"rows={rows} K={k} w_off={w_prefix} xq_off={xq_off} y_off={y_off} "
             f"xq_stride={xq_stride} y_stride={y_stride}")
    ref = np.frombuffer(ref_raw, dtype=np.float32)
    got = np.frombuffer(got_raw, dtype=np.float32)
    if not np.array_equal(got.view("u4"), ref.view("u4")):
        bad = np.flatnonzero(got.view("u4") != ref.view("u4"))
        i = int(bad[0])
        where = f"token {(i - y_off) // y_stride} row {(i - y_off) % y_stride}" if i >= y_off else "prefix"
        print(f"FAIL gemv_q4_0_x4 {label}: {bad.size} mismatches, first at float idx {i} "
              f"({where}) got {got[i]!r} want {ref[i]!r}")
        raise SystemExit(1)
    # per-token sanity: when the reference is finite, outputs are non-trivial
    # and differ between tokens.  With a misaligned w_off the single-token
    # gemv_q4_0 itself does unaligned ushort/half loads and yields non-finite
    # values; x4 reproduces them bit-for-bit (same load pattern), so the check
    # is informational there.
    toks = [got[y_off + t * y_stride:y_off + t * y_stride + rows] for t in range(4)]
    if np.isfinite(ref).all():
        assert all(np.isfinite(tk_).all() for tk_ in toks)
        assert not np.array_equal(toks[0], toks[1])
        print(f"PASS gemv_q4_0_x4 bit-exact {label}")
    else:
        print(f"PASS gemv_q4_0_x4 bit-exact {label}  (ref non-finite: unaligned "
              f"w_off is unsupported by single-token gemv_q4_0 too)")


def test_bit_exact(m_ref, m_x4, rng):
    cases = [
        # K coverage: K&64 tail pair (64, 192, 320, 448) and groups-only
        # (128, 256, 384, 1024).  K % 64 == 0 is required by the Q4_0 layout.
        dict(rows=4, k=64),                          # pure tail, rows=4
        dict(rows=5, k=64),                          # pure tail, rows not multiple of 4
        dict(rows=6, k=128),                         # 1 group, no tail
        dict(rows=7, k=192),                         # 1 group + tail
        dict(rows=5, k=256),                         # 2 groups, no tail
        dict(rows=6, k=320),                         # 2 groups + tail
        dict(rows=5, k=384),                         # 3 groups, no tail
        dict(rows=7, k=448),                         # 3 groups + tail
        dict(rows=9, k=1024),                        # 8 groups, rows=9
        dict(rows=8, k=64),                          # pure tail, rows multiple of 4
        # custom strides (xq_stride / y_stride padded beyond the minimum)
        dict(rows=5, k=192, xq_stride_extra=16, y_stride_extra=3),
        dict(rows=6, k=128, xq_stride_extra=4, y_stride_extra=1),
        dict(rows=7, k=192, xq_stride_extra=32, y_stride_extra=5),
        dict(rows=5, k=256, xq_stride_extra=48, y_stride_extra=8),
        dict(rows=9, k=1024, xq_stride_extra=16, y_stride_extra=12),
        # unaligned w_off (bit-exact with single-token, which itself yields
        # non-finite values here because it does direct ushort/half loads)
        dict(rows=5, k=128, w_prefix=1),
        dict(rows=6, k=192, w_prefix=3),
        dict(rows=7, k=192, w_prefix=2),
        dict(rows=4, k=64, w_prefix=1),
        # nonzero xq_off / y_off
        dict(rows=5, k=128, xq_off=16, y_off=12),
        dict(rows=6, k=192, w_prefix=1, xq_off=8, y_off=4, xq_stride_extra=16, y_stride_extra=7),
        dict(rows=7, k=64, w_prefix=3, xq_off=4, y_off=20, xq_stride_extra=4, y_stride_extra=4),
        dict(rows=9, k=1024, w_prefix=2, xq_off=64, y_off=8, xq_stride_extra=32, y_stride_extra=9),
    ]
    for c in cases:
        check_case(m_ref, m_x4, rng, **c)
    print(f"PASS all {len(cases)} gemv_q4_0_x4 bit-exact cases")


# ---------------------------------------------------------------------------
# Throughput: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, param_sets, grid, threads, reps):
    """Encode `reps` repetitions of `param_sets` back-to-back into ONE command
    buffer and return the average GPU seconds per repetition."""
    cb = tk._send(m.queue, "commandBuffer", tk.c_void_p, [])
    pso = m._pipeline(name)
    for _ in range(reps):
        for params in param_sets:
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


def bench_shape(m_ref, m_x4, rng, rows, k, reps_base=20, reps_x4=20, pairs=61, warmup=4):
    nb = k // 32
    row_stride = k // 2 + k // 16
    xq_stride = k + nb * 4
    y_stride = rows
    w_bytes = make_q4_rows(rows, k, rng)
    xq_bytes = make_xq_tokens(rng, k, xq_stride, 0)
    y_nbytes = 4 * y_stride * rows

    wb_r = m_ref.buffer(w_bytes); xb_r = m_ref.buffer(xq_bytes); yb_r = m_ref.buffer(bytes(y_nbytes))
    wb_x = m_x4.buffer(w_bytes); xb_x = m_x4.buffer(xq_bytes); yb_x = m_x4.buffer(bytes(y_nbytes))

    # sanity: bit-exact at the benchmark shape too
    for t in range(4):
        _run_single(m_ref, wb_r, xb_r, yb_r, rows, k, 0, t * xq_stride, t * y_stride * 4)
    ref = np.frombuffer(m_ref.read(yb_r, y_nbytes), dtype=np.float32)
    _run_x4(m_x4, wb_x, xb_x, yb_x, rows, k, 0, 0, 0, xq_stride, y_stride)
    got = np.frombuffer(m_x4.read(yb_x, y_nbytes), dtype=np.float32)
    if not np.array_equal(got.view("u4"), ref.view("u4")):
        bad = np.flatnonzero(got.view("u4") != ref.view("u4"))
        i = int(bad[0])
        print(f"FAIL bench-shape bit-exact rows={rows} K={k}: {bad.size} mismatches, "
              f"first at float idx {i} got {got[i]!r} want {ref[i]!r}")
        raise SystemExit(1)
    print(f"PASS bench-shape bit-exact rows={rows} K={k}")

    base_param_sets = [
        [c_uint64(0), c_uint64(t * xq_stride), c_uint64(t * y_stride * 4), c_uint(k), c_uint(rows)]
        for t in range(4)
    ]
    x4_params = [[c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
                  c_uint(xq_stride), c_uint(y_stride)]]
    ntg = _ntg(rows)
    grid, threads = (ntg, 1, 1), (128, 1, 1)
    bufs_r = [wb_r, xb_r, yb_r]
    bufs_x = [wb_x, xb_x, yb_x]

    # warm up (build pipelines, prime caches, settle clocks); discarded
    for _ in range(warmup):
        _encode_cb(m_ref, "gemv_q4_0", bufs_r, base_param_sets, grid, threads, reps_base)
        _encode_cb(m_x4, "gemv_q4_0_x4", bufs_x, x4_params, grid, threads, reps_x4)

    s_base, s_x4 = [], []
    for i in range(pairs):
        if i % 2 == 0:
            s_base.append(_encode_cb(m_ref, "gemv_q4_0", bufs_r, base_param_sets,
                                     grid, threads, reps_base))
            s_x4.append(_encode_cb(m_x4, "gemv_q4_0_x4", bufs_x, x4_params,
                                   grid, threads, reps_x4))
        else:
            s_x4.append(_encode_cb(m_x4, "gemv_q4_0_x4", bufs_x, x4_params,
                                   grid, threads, reps_x4))
            s_base.append(_encode_cb(m_ref, "gemv_q4_0", bufs_r, base_param_sets,
                                     grid, threads, reps_base))

    wbytes = rows * row_stride
    med_base = float(np.median(s_base))
    med_x4 = float(np.median(s_x4))
    ratio = float(np.median([a / b for a, b in zip(s_x4, s_base)]))
    print(f"shape rows={rows} K={k} ntg={ntg} weight={wbytes / 1e6:.2f} MB "
          f"reps_base={reps_base}x4 disp reps_x4={reps_x4} pairs={pairs}")
    print(f"  4x gemv_q4_0     : {med_base * 1e6:9.1f} us/4tok  {med_base * 1e6 / 4:7.2f} us/tok  "
          f"{4 * wbytes / med_base / 1e9:6.1f} GB/s eff  "
          f"(min {min(s_base) * 1e6:.1f} max {max(s_base) * 1e6:.1f} us)")
    print(f"  1x gemv_q4_0_x4  : {med_x4 * 1e6:9.1f} us/4tok  {med_x4 * 1e6 / 4:7.2f} us/tok  "
          f"{wbytes / med_x4 / 1e9:6.1f} GB/s eff  "
          f"(min {min(s_x4) * 1e6:.1f} max {max(s_x4) * 1e6:.1f} us)")
    min_base, min_x4 = float(min(s_base)), float(min(s_x4))
    print(f"  x4 vs 4x single  : paired median speedup {1.0 / ratio:.3f}x, "
          f"ratio-of-medians {med_base / med_x4:.3f}x, min-based {min_base / min_x4:.3f}x "
          f"({'x4 faster' if med_x4 < med_base else 'single faster'})")
    return dict(rows=rows, k=k, base_us=med_base * 1e6, x4_us=med_x4 * 1e6,
                base_gbs=4 * wbytes / med_base / 1e9, x4_gbs=wbytes / med_x4 / 1e9,
                ratio=ratio, min_speedup=min_base / min_x4)


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_x4 = tk.Metal((HERE / "kernels_q4_b4_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    test_bit_exact(m_ref, m_x4, rng)

    print("\nGPU kernel time (MTLCommandBuffer GPUStartTime/GPUEndTime, "
          "interleaved pairs, median):")
    results = []
    for rows, k in BENCH_SHAPES:
        results.append(bench_shape(m_ref, m_x4, rng, rows, k))

    print("\nsummary (4 tokens = one 4-token chunk):")
    hdr = "shape (rows,K)"
    print(f"  {hdr:<18} {'4x single us':>12} {'x4 us':>9} {'us/tok base':>11} "
          f"{'us/tok x4':>10} {'speedup':>8}")
    for r in results:
        label = "({},{})".format(r["rows"], r["k"])
        print(f"  {label:<18} {r['base_us']:>12.1f} {r['x4_us']:>9.1f} "
              f"{r['base_us'] / 4:>11.2f} {r['x4_us'] / 4:>10.2f} "
              f"{1.0 / r['ratio']:>7.3f}x  (min-based {r['min_speedup']:.3f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
