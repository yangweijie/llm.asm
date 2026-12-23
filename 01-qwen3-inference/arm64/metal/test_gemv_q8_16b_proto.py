#!/usr/bin/env python3
"""gemv_q8_0_16b prototype: 16-byte-load Q8_0 GEMV vs kernels.msl:gemv_q8_0.

kernels_gemv_q8_16b_proto.msl adds gemv_q8_0_16b with the same parameter list
as gemv_q8_0: 4 lanes/row, 2 lanes/block (16 bytes each), 8 rows/simdgroup,
32 rows per 128-thread threadgroup, grid-stride (base += ntg*32).

1. Bit-exactness: every output row must equal gemv_q8_0 bit-for-bit (same
   float order: 4-block group fma into acc0..3, tail fma into tl, then
   ((a0+a1)+(a2+a3)) + tl), with untouched y padding sentinels. Covers
   K=32/64/96/128/160/1024, fp16/fp32 scales, rows=4..9 plus 33/64 (32-row
   threadgroup boundary and grid-stride), unaligned w_off 0/1/2/4/8, nonzero
   xq_off / y_off.
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   20-40 dispatches back-to-back inside ONE command buffer, baseline and
   prototype interleaved in alternating order, median reported; effective GB/s
   uses weight bytes = rows * (K + K/32 * 2) (fp16 scales). grid =
   ceil(rows/rows_per_tg) capped at 512 (host.S cap) and 65535.

Usage: python3 test_gemv_q8_16b_proto.py
"""
import sys
import time
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

REF = ("gemv_q8_0", 8)              # rows per 128-thread threadgroup
PROTO = ("gemv_q8_0_16b", 32)
THREADS = 128
BENCH_SHAPES = [(151936, 1024), (6144, 1024), (4096, 1024), (1024, 3072), (1024, 2048)]
GRID_CAPS = (512, 65535)


def _ceil_div(a, b):
    return (a + b - 1) // b


def _ntg(rows, rpt, cap=65535):
    return min(_ceil_div(rows, rpt), cap)


def _params(w_off, xq_off, y_off, k, rows, fp16):
    return [c_uint64(w_off), c_uint64(xq_off), c_uint64(y_off), c_uint(k), c_uint(rows),
            c_uint(1 if fp16 else 0)]


def _make_weights(rows, k, fp16, rng, chunk=4096):
    """Valid q8_0 weights (random int8 body + positive finite scales), chunked."""
    nb = k // 32
    sb = 2 if fp16 else 4
    stride = k + nb * sb
    raw = np.empty((rows, stride), dtype=np.uint8)
    sc_dtype = np.float16 if fp16 else np.float32
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        n = r1 - r0
        raw[r0:r1, :k] = rng.integers(-127, 128, size=(n, k), dtype=np.int32).astype(np.int8).view(np.uint8)
        sc = (rng.random((n, nb), dtype=np.float32) * 0.05 + 0.001).astype(sc_dtype)
        raw[r0:r1, k:] = sc.view(np.uint8).reshape(n, nb * sb)
    return raw.tobytes()


# ---------------------------------------------------------------------------
# Bit-exactness: proto output == gemv_q8_0 output, y padding untouched
# ---------------------------------------------------------------------------
def check_case(m_ref, m_proto, rng, rows, k, fp16, w_prefix=0, xq_prefix=0, y_prefix=0,
               ntg_force=None):
    x = rng.standard_normal(k).astype(np.float32)
    _, _, xq_bytes = tk.quantize_q8_0(x)
    w_bytes = _make_weights(rows, k, fp16, rng)
    pad = 64
    y_total = y_prefix + rows * 4 + pad
    sentinel = np.full(y_total // 4, np.float32(12345.5), dtype=np.float32).view(np.uint8).copy()
    w_all = bytes(w_prefix) + w_bytes
    xq_all = bytes(xq_prefix) + xq_bytes
    params = _params(w_prefix, xq_prefix, y_prefix, k, rows, fp16)

    def run_one(m, name, rpt, ntg):
        wb = m.buffer(w_all)
        xqb = m.buffer(xq_all)
        yb = m.buffer(sentinel)
        m.run(name, [wb, xqb, yb], params, (ntg, 1, 1), (THREADS, 1, 1))
        out = np.frombuffer(m.read(yb, y_total), dtype=np.uint8)
        tail = y_prefix + rows * 4
        pad_ok = (np.array_equal(out[:y_prefix], sentinel[:y_prefix]) and
                  np.array_equal(out[tail:], sentinel[tail:]))
        vals = np.frombuffer(out[y_prefix:tail].tobytes(), dtype=np.float32).copy()
        return vals, pad_ok

    ref_ntg = _ntg(rows, REF[1]) if ntg_force is None else ntg_force
    ref, ref_pad = run_one(m_ref, REF[0], REF[1], ref_ntg)
    if not ref_pad:
        print(f"FAIL reference clobbered y padding rows={rows} K={k}")
        raise SystemExit(1)

    proto_ntg = _ntg(rows, PROTO[1]) if ntg_force is None else ntg_force
    got, pad_ok = run_one(m_proto, PROTO[0], PROTO[1], proto_ntg)
    label = (f"rows={rows} K={k} {'fp16' if fp16 else 'fp32'} w_off={w_prefix} "
             f"xq_off={xq_prefix} y_off={y_prefix} ntg={ntg_force if ntg_force is not None else 'auto'}")
    if not pad_ok:
        print(f"FAIL {PROTO[0]} clobbered y padding {label}")
        raise SystemExit(1)
    if not np.array_equal(got.view("u4"), ref.view("u4")):
        bad = np.flatnonzero(got.view("u4") != ref.view("u4"))
        i = int(bad[0])
        print(f"FAIL {PROTO[0]} {label}: {bad.size} mismatches, first row {i} "
              f"got {got[i]!r} want {ref[i]!r}")
        raise SystemExit(1)


def test_bit_exact(m_ref, m_proto, rng):
    n = 0
    # K sweep (tail_n = nb & 3: K=32 -> 1, 64 -> 2, 96 -> 3, 128/160/1024 -> 0/1/0),
    # fp16/fp32 scales, rows 4..9, w_off 0/1/2/4/8/4, xq_off and y_off nonzero.
    w_by_row = {4: 0, 5: 1, 6: 2, 7: 4, 8: 8, 9: 4}
    for k in (32, 64, 96, 128, 160, 1024):
        for fp16 in (True, False):
            for rows in range(4, 10):
                wp = w_by_row[rows]
                xq_off = 0 if wp % 8 == 0 else 4
                y_off = 64 if (rows + k) % 2 == 0 else 0
                check_case(m_ref, m_proto, rng, rows=rows, k=k, fp16=fp16,
                           w_prefix=wp, xq_prefix=xq_off, y_prefix=y_off)
                n += 1
    # 32-row threadgroup boundary: rows=33 (2nd tg has 1 row), rows=64 (exact 2 tg)
    for k in (32, 96, 160, 1024):
        for fp16 in (True, False):
            for rows, wp in ((33, 0), (33, 1), (64, 2), (64, 4), (64, 8)):
                check_case(m_ref, m_proto, rng, rows=rows, k=k, fp16=fp16, w_prefix=wp,
                           xq_prefix=0 if wp % 8 == 0 else 4, y_prefix=0)
                n += 1
    # grid-stride: forced tiny grids (1 and 2 threadgroups) over 33/64 rows
    for k in (32, 160, 1024):
        for fp16 in (True, False):
            for rows in (33, 64):
                for ntg in (1, 2):
                    check_case(m_ref, m_proto, rng, rows=rows, k=k, fp16=fp16,
                               w_prefix=3, xq_prefix=4, y_prefix=0, ntg_force=ntg)
                    n += 1
    # larger shapes: real row counts with unaligned w_off / xq_off / y_off
    for rows, k, fp16, wp, xqo, yo in ((1024, 1024, True, 2, 4, 64),
                                       (1024, 1024, False, 0, 0, 0),
                                       (1024, 2048, True, 4, 16, 0),
                                       (1024, 3072, True, 0, 8, 4),
                                       (2051, 160, True, 1, 4, 0)):
        check_case(m_ref, m_proto, rng, rows=rows, k=k, fp16=fp16, w_prefix=wp,
                   xq_prefix=xqo, y_prefix=yo)
        n += 1
    print(f"PASS bit-exact: {n} cases, gemv_q8_0_16b == gemv_q8_0 bit-for-bit "
          f"(K=32..1024, fp16/fp32, rows=4..9/33/64/1024/2051, w_off 0/1/2/4/8, "
          f"xq_off, y_off, grid-stride ntg=1/2, y padding sentinels)")


# ---------------------------------------------------------------------------
# GPU timing (MTLCommandBuffer GPUStartTime/GPUEndTime, interleaved A/B pairs)
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, params, grid, threads, reps):
    """Encode `reps` back-to-back dispatches into ONE command buffer and return
    the average GPU seconds per dispatch."""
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


def _pair_samples(m_a, name_a, b_a, p_a, grid_a,
                  m_b, name_b, b_b, p_b, grid_b, reps, pairs):
    threads = (THREADS, 1, 1)
    m_a.run(name_a, b_a, p_a, grid_a, threads)
    m_b.run(name_b, b_b, p_b, grid_b, threads)
    _encode_cb(m_a, name_a, b_a, p_a, grid_a, threads, reps)
    _encode_cb(m_b, name_b, b_b, p_b, grid_b, threads, reps)
    ta, tb = [], []
    for i in range(pairs):
        if i % 2 == 0:
            ta.append(_encode_cb(m_a, name_a, b_a, p_a, grid_a, threads, reps))
            tb.append(_encode_cb(m_b, name_b, b_b, p_b, grid_b, threads, reps))
        else:
            tb.append(_encode_cb(m_b, name_b, b_b, p_b, grid_b, threads, reps))
            ta.append(_encode_cb(m_a, name_a, b_a, p_a, grid_a, threads, reps))
    return np.asarray(ta), np.asarray(tb)


def bench_shape(m_ref, m_proto, rng, rows, k, reps=None, pairs=41):
    fp16 = True
    nb = k // 32
    wbytes = rows * (k + nb * 2)
    reps = reps if reps is not None else (20 if rows >= 100000 else 40)
    w_bytes = _make_weights(rows, k, fp16, rng)
    x = rng.standard_normal(k).astype(np.float32)
    _, _, xq_bytes = tk.quantize_q8_0(x)
    params = _params(0, 0, 0, k, rows, fp16)
    share = (m_ref.device == m_proto.device)
    wb = m_ref.buffer(w_bytes)
    xqb = m_ref.buffer(xq_bytes)
    yb = m_ref.buffer(bytes(rows * 4))
    del w_bytes
    if share:
        wbp, xqbp, ybp = wb, xqb, yb
    else:
        wbp = m_proto.buffer(m_ref.read(wb, rows * (k + nb * 2)))
        xqbp = m_proto.buffer(m_ref.read(xqb, k + nb * 4))
        ybp = m_proto.buffer(bytes(rows * 4))

    # bench-shape bit-exactness before timing (cap 512 grids)
    m_ref.run(REF[0], [wb, xqb, yb], params, (_ntg(rows, REF[1], 512), 1, 1), (THREADS, 1, 1))
    ref = np.frombuffer(m_ref.read(yb, rows * 4), dtype=np.float32).copy()
    m_proto.run(PROTO[0], [wbp, xqbp, ybp], params, (_ntg(rows, PROTO[1], 512), 1, 1),
                (THREADS, 1, 1))
    got = np.frombuffer(m_proto.read(ybp, rows * 4), dtype=np.float32).copy()
    if not np.array_equal(got.view("u4"), ref.view("u4")):
        bad = np.flatnonzero(got.view("u4") != ref.view("u4"))
        print(f"FAIL bench-shape bit-exact rows={rows} K={k}: {bad.size} mismatches, "
              f"first row {bad[0]}")
        raise SystemExit(1)

    # GPU clock warm-up: ~0.3 s of alternating ref/proto dispatches before
    # sampling, so both kernels are measured at the same steady clock.
    warm = time.perf_counter() + 0.3
    while time.perf_counter() < warm:
        _encode_cb(m_ref, REF[0], [wb, xqb, yb], params, (_ntg(rows, REF[1], 512), 1, 1),
                   (THREADS, 1, 1), reps)
        _encode_cb(m_proto, PROTO[0], [wbp, xqbp, ybp], params,
                   (_ntg(rows, PROTO[1], 512), 1, 1), (THREADS, 1, 1), reps)

    print()
    print(f"shape rows={rows} K={k} fp16 scales, weight={wbytes / 1e6:.2f} MB, "
          f"reps/cb={reps}, pairs={pairs}")
    print(f"  {'cap':>5} {'kernel':<16} {'ntg':>6} {'us med':>9} {'us min':>9} "
          f"{'GB/s med':>8} {'med-sp':>7} {'min-sp':>7}")
    out = {"rows": rows, "k": k, "wbytes": wbytes, "caps": {}}
    for cap in GRID_CAPS:
        g_ref = (_ntg(rows, REF[1], cap), 1, 1)
        g_pro = (_ntg(rows, PROTO[1], cap), 1, 1)
        ta, tb = _pair_samples(m_ref, REF[0], [wb, xqb, yb], params, g_ref,
                               m_proto, PROTO[0], [wbp, xqbp, ybp], params, g_pro,
                               reps, pairs)
        # median of per-pair ratios cancels slow drift; min ratio is the
        # uncontended estimate (the box runs a display + remote desktop).
        sp = float(np.median(ta / tb))
        sp_min = float(np.min(ta) / np.min(tb))
        for name, ts, g in ((REF[0], ta, g_ref), (PROTO[0], tb, g_pro)):
            med = float(np.median(ts))
            print(f"  {cap:>5} {name:<16} {g[0]:>6} {med * 1e6:>9.1f} "
                  f"{float(np.min(ts)) * 1e6:>9.1f} {wbytes / med / 1e9:>8.1f} "
                  f"{(1.0 if name == REF[0] else sp):>6.2f}x "
                  f"{(1.0 if name == REF[0] else sp_min):>6.2f}x")
        out["caps"][cap] = dict(ref_us=float(np.median(ta)) * 1e6,
                                proto_us=float(np.median(tb)) * 1e6,
                                ref_us_min=float(np.min(ta)) * 1e6,
                                proto_us_min=float(np.min(tb)) * 1e6,
                                ref_gbs=wbytes / float(np.median(ta)) / 1e9,
                                proto_gbs=wbytes / float(np.median(tb)) / 1e9,
                                ref_gbs_min=wbytes / float(np.min(ta)) / 1e9,
                                proto_gbs_min=wbytes / float(np.min(tb)) / 1e9,
                                speedup=sp, speedup_min=sp_min)
    return out


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_proto = tk.Metal((HERE / "kernels_gemv_q8_16b_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    test_bit_exact(m_ref, m_proto, rng)

    print("\nGPU kernel time (MTLCommandBuffer GPUStartTime/GPUEndTime, "
          "20-40 dispatches/cb, 41 interleaved pairs; med = median, min = fastest sample):")
    results = [bench_shape(m_ref, m_proto, rng, rows, k) for rows, k in BENCH_SHAPES]

    print("\nsummary (fp16 scales, weight = rows*(K + K/32*2)):")
    print(f"  {'shape':<14} {'cap':>5} {'ref us':>9} {'proto us':>9} {'ref GB/s':>9} "
          f"{'proto GB/s':>10} {'med-sp':>7} {'min-sp':>7}")
    for r in results:
        shape = "%dx%d" % (r["rows"], r["k"])
        for cap in GRID_CAPS:
            c = r["caps"][cap]
            print(f"  {shape:<14} {cap:>5} {c['ref_us']:>9.1f} {c['proto_us']:>9.1f} "
                  f"{c['ref_gbs']:>9.1f} {c['proto_gbs']:>10.1f} {c['speedup']:>6.2f}x "
                  f"{c['speedup_min']:>6.2f}x")
    print("\nmin-based (uncontended) view:")
    print(f"  {'shape':<14} {'cap':>5} {'ref min us':>10} {'proto min us':>12} "
          f"{'ref GB/s':>9} {'proto GB/s':>10} {'min-sp':>7}")
    for r in results:
        shape = "%dx%d" % (r["rows"], r["k"])
        for cap in GRID_CAPS:
            c = r["caps"][cap]
            print(f"  {shape:<14} {cap:>5} {c['ref_us_min']:>10.1f} {c['proto_us_min']:>12.1f} "
                  f"{c['ref_gbs_min']:>9.1f} {c['proto_gbs_min']:>10.1f} "
                  f"{c['speedup_min']:>6.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
