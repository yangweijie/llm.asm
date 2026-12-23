#!/usr/bin/env python3
"""gemv_q4_0_v2 prototype: 4-byte-load / 3-shuffle Q4_0 GEMV vs gemv_q4_0.

Compiles kernels_q4_v2_proto.msl (gemv_q4_0_v2, plus the experimental
gemv_q4_0_v2_2row / gemv_q4_0_v2_8b / gemv_q4_0_v2_16b) and kernels.msl
(gemv_q4_0) through the ctypes Metal harness in test_kernels.py.

1. Bit-exactness: every v2 kernel must equal the CPU matmul_q4_0 order (and
   kernels.msl:gemv_q4_0 where that kernel is correct) bit-for-bit, with
   untouched y padding bytes, covering K=64/128/192/256/1024 (K&64 tail pair
   present or not), rows=4..9, unaligned w_off (byte-wise load fallback),
   nonzero xq_off / y_off, and grid-stride runs (small ntg, and the
   512-threadgroup host cap). Note: kernels.msl:gemv_q4_0 itself loads
   ushort/half at an odd w_off and returns garbage there, so odd-w_off cases
   are checked against the CPU reference and the reference failure is noted.
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   20-30 dispatches back-to-back inside ONE command buffer, baseline and
   variants interleaved in alternating order, median reported; effective GB/s
   uses weight bytes = rows * (K/2 + K/16).

Usage: python3 test_q4_v2_proto.py
"""
import sys
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

BENCH_SHAPES = [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072), (151936, 1024)]
REF = "gemv_q4_0"
# kernel name -> output rows handled by one 128-thread threadgroup
ROWS_PER_TG = {"gemv_q4_0": 4, "gemv_q4_0_v2": 4, "gemv_q4_0_v2_2row": 8,
               "gemv_q4_0_v2_8b": 16, "gemv_q4_0_v2_16b": 32}
VARIANTS = ["gemv_q4_0_v2", "gemv_q4_0_v2_2row", "gemv_q4_0_v2_8b", "gemv_q4_0_v2_16b"]
GRID_CAP = 512  # host.S threadgroup cap


def make_q4_rows(rows, k, rng):
    """Random Q4_0 rows: K/2 packed bytes (low nibble = block 2c, high = 2c+1)
    then nb fp16 scales; row stride K/2 + K/16."""
    nb = k // 32
    codes = rng.integers(-8, 8, size=(rows, nb, 32))
    nib = (codes + 8).astype(np.uint8)
    chunks = nib.reshape(rows, k // 64, 2, 32)
    packed = (chunks[:, :, 0, :] | (chunks[:, :, 1, :] << 4)).reshape(rows, k // 2)
    sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
    raw = np.concatenate([packed, sc.astype("<f2").view(np.uint8).reshape(rows, nb * 2)],
                         axis=1)
    return raw.tobytes()


def _ntg(rows, rows_per_tg):
    return min((rows + rows_per_tg - 1) // rows_per_tg, GRID_CAP)


def _fma32(a, b, c):
    from fractions import Fraction
    return np.float32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def cpu_q4_gemv(w_all, w_off, rows, k, xq_all, xq_off):
    """CPU matmul_q4_0 order, same as test_kernels.test_gemv_q4."""
    nb = k // 32
    stride = k // 2 + k // 16
    raw = np.frombuffer(w_all, dtype=np.uint8, offset=w_off,
                        count=rows * stride).reshape(rows, stride)
    qxi = np.frombuffer(xq_all, dtype=np.int8, offset=xq_off, count=k).astype(np.int64)
    xs = np.frombuffer(xq_all, dtype="<f4", offset=xq_off + k, count=nb)
    ng = nb // 4
    tail = (k & 64) != 0
    out = np.zeros(rows, np.float32)
    for r in range(rows):
        packed = raw[r, :k // 2].reshape(k // 64, 32)
        codes = np.zeros((nb, 32), np.int64)
        for c in range(k // 64):
            codes[2 * c] = (packed[c] & 15).astype(np.int64) - 8
            codes[2 * c + 1] = (packed[c] >> 4).astype(np.int64) - 8
        ws = np.frombuffer(raw[r, k // 2:].tobytes(), dtype=np.float16).astype(np.float32)
        a = [np.float32(0)] * 4
        for g in range(ng):
            for l in range(4):
                b = 4 * g + l
                d = int(np.dot(codes[b], qxi[b * 32:(b + 1) * 32]))
                a[l] = _fma32(np.float32(d), np.float32(ws[b] * xs[b]), a[l])
        tl = np.float32(0)
        if tail:
            b0 = 4 * ng
            for bb in (b0, b0 + 1):
                d = int(np.dot(codes[bb], qxi[bb * 32:(bb + 1) * 32]))
                tl = _fma32(np.float32(d), np.float32(ws[bb] * xs[bb]), tl)
        out[r] = np.float32(np.float32(np.float32(a[0] + a[1]) + np.float32(a[2] + a[3])) + tl)
    return out


def _run(m, name, wb, xb, yb, rows, k, w_off, xq_off, y_off, ntg):
    m.run(name, [wb, xb, yb],
          [c_uint64(w_off), c_uint64(xq_off), c_uint64(y_off), c_uint(k), c_uint(rows)],
          (ntg, 1, 1), (128, 1, 1))


# ---------------------------------------------------------------------------
# Bit-exactness: v2 kernels == CPU matmul_q4_0 == kernels.msl:gemv_q4_0
# ---------------------------------------------------------------------------
# Note: kernels.msl:gemv_q4_0 loads weights/scales as ushort/half, which
# assumes a 2-byte aligned row base. At an odd w_off it reads misaligned
# words and returns garbage, so odd-w_off cases are checked against the CPU
# reference instead (and the reference kernel's failure is reported).
def check_case(m_ref, m_proto, rng, rows, k, w_prefix=0, xq_off=0, y_off=0, ntg=None):
    w_bytes = make_q4_rows(rows, k, rng)
    w_all = bytes(w_prefix) + w_bytes
    x = (rng.standard_normal(k) * 0.7).astype(np.float32)
    _, _, xq_bytes = tk.quantize_q8_0(x)
    xq_all = bytes(xq_off) + xq_bytes
    y_nbytes = y_off + rows * 4
    # sentinel padding after the rows: neither kernel may write past rows
    pad = 32
    sentinel = bytes([0xA5]) * (y_nbytes + pad)

    want = cpu_q4_gemv(w_all, w_prefix, rows, k, xq_all, xq_off)

    ntg_ref = ntg if ntg is not None else _ntg(rows, ROWS_PER_TG[REF])
    wb_r, xb_r, yb_r = m_ref.buffer(w_all), m_ref.buffer(xq_all), m_ref.buffer(sentinel)
    _run(m_ref, REF, wb_r, xb_r, yb_r, rows, k, w_prefix, xq_off, y_off, ntg_ref)
    ref_raw = m_ref.read(yb_r, y_nbytes + pad)
    y0 = y_off // 4
    ref = np.frombuffer(ref_raw, dtype=np.float32)[y0:y0 + rows]
    ref_ok = np.array_equal(ref.view("u4"), want.view("u4"))

    wb_p, xb_p = m_proto.buffer(w_all), m_proto.buffer(xq_all)
    label = (f"rows={rows} K={k} w_off={w_prefix} xq_off={xq_off} y_off={y_off} "
             f"ntg={ntg if ntg is not None else 'auto'}")
    for name in VARIANTS:
        ntg_v = ntg if ntg is not None else _ntg(rows, ROWS_PER_TG[name])
        yb_p = m_proto.buffer(sentinel)
        _run(m_proto, name, wb_p, xb_p, yb_p, rows, k, w_prefix, xq_off, y_off, ntg_v)
        got_raw = m_proto.read(yb_p, y_nbytes + pad)
        got = np.frombuffer(got_raw, dtype=np.float32)[y0:y0 + rows]
        if not np.array_equal(got.view("u4"), want.view("u4")):
            bad = np.flatnonzero(got.view("u4") != want.view("u4"))
            i = int(bad[0])
            print(f"FAIL {name} {label}: {bad.size} mismatches vs CPU, first at row {i} "
                  f"got {got[i]!r} want {want[i]!r}")
            raise SystemExit(1)
        if got_raw[y_nbytes:] != sentinel[y_nbytes:]:
            print(f"FAIL {name} {label}: wrote past rows (padding clobbered)")
            raise SystemExit(1)
        if got_raw[:y_off] != sentinel[:y_off]:
            print(f"FAIL {name} {label}: wrote before y_off")
            raise SystemExit(1)
    note = "" if ref_ok else "  [gemv_q4_0 ref kernel itself is wrong at this w_off]"
    print(f"PASS {len(VARIANTS)} kernels bit-exact vs CPU/ref {label}{note}")


def test_bit_exact(m_ref, m_proto, rng):
    cases = [
        # K coverage: tail pair (64, 192) and groups only (128, 256, 1024)
        dict(rows=4, k=64),                          # pure tail, rows=4
        dict(rows=5, k=64),
        dict(rows=6, k=128),                         # 1 group, no tail
        dict(rows=7, k=192),                         # 1 group + tail
        dict(rows=8, k=256),                         # 2 groups, no tail
        dict(rows=9, k=1024),                        # 8 groups, rows=9
        # unaligned w_off: row base falls back to byte-wise loads
        dict(rows=5, k=128, w_prefix=1),
        dict(rows=6, k=192, w_prefix=2),
        dict(rows=7, k=64, w_prefix=3),
        dict(rows=9, k=256, w_prefix=1),
        # nonzero xq_off / y_off
        dict(rows=5, k=128, xq_off=16, y_off=12),
        dict(rows=6, k=192, w_prefix=3, xq_off=8, y_off=4),
        dict(rows=7, k=1024, w_prefix=2, xq_off=64, y_off=8),
        # grid-stride: tiny grid forces multiple row passes in every kernel
        dict(rows=9, k=1024, ntg=1),
        dict(rows=9, k=192, ntg=2),
        dict(rows=7, k=256, w_prefix=1, ntg=1),
        dict(rows=5, k=64, ntg=1),
        # host grid cap (512 threadgroups): ref/v2 loop over 2048-row chunks
        dict(rows=2051, k=64),
        dict(rows=2051, k=192, w_prefix=1),
    ]
    for c in cases:
        check_case(m_ref, m_proto, rng, **c)
    print(f"PASS all {len(cases)} cases x {len(VARIANTS)} kernels bit-exact")


# ---------------------------------------------------------------------------
# Throughput: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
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


def bench_shape(m_ref, m_proto, rng, rows, k, pairs=25):
    reps = 20 if rows >= 100000 else 30
    w_bytes = make_q4_rows(rows, k, rng)
    x = (rng.standard_normal(k) * 0.7).astype(np.float32)
    _, _, xq_bytes = tk.quantize_q8_0(x)
    y_nbytes = rows * 4
    params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows)]
    threads = (128, 1, 1)
    names = [REF] + VARIANTS
    kernels = {}  # name -> (Metal instance, buffers, grid)

    for name in names:
        m = m_ref if name == REF else m_proto
        wb, xb, yb = m.buffer(w_bytes), m.buffer(xq_bytes), m.buffer(bytes(y_nbytes))
        ntg = _ntg(rows, ROWS_PER_TG[name])
        kernels[name] = (m, [wb, xb, yb], (ntg, 1, 1), ntg)

    # sanity: bit-exact at the benchmark shape too
    _run(m_ref, REF, *kernels[REF][1], rows, k, 0, 0, 0, kernels[REF][3])
    ref = np.frombuffer(m_ref.read(kernels[REF][1][2], y_nbytes), dtype=np.float32)
    for name in VARIANTS:
        m, bufs, grid, ntg = kernels[name]
        _run(m, name, *bufs, rows, k, 0, 0, 0, ntg)
        got = np.frombuffer(m.read(bufs[2], y_nbytes), dtype=np.float32)
        if not np.array_equal(got.view("u4"), ref.view("u4")):
            bad = np.flatnonzero(got.view("u4") != ref.view("u4"))
            print(f"FAIL bench-shape bit-exact {name} rows={rows} K={k}: "
                  f"{bad.size} mismatches, first row {bad[0]}")
            raise SystemExit(1)

    # warm up (build pipelines, prime caches)
    for name in names:
        m, bufs, grid, _ = kernels[name]
        _encode_cb(m, name, bufs, params, grid, threads, reps)

    samples = {name: [] for name in names}
    for i in range(pairs):
        order = names if i % 2 == 0 else names[::-1]
        for name in order:
            m, bufs, grid, _ = kernels[name]
            samples[name].append(_encode_cb(m, name, bufs, params, grid, threads, reps))

    wbytes = rows * (k // 2 + k // 16)
    med = {name: float(np.median(samples[name])) for name in names}
    base = med[REF]
    print(f"shape rows={rows} K={k} weight={wbytes / 1e6:.2f} MB reps={reps} pairs={pairs}")
    for name in names:
        ntg = kernels[name][3]
        print(f"  {name:<20} ntg={ntg:<4} {med[name] * 1e6:9.1f} us  "
              f"{wbytes / med[name] / 1e9:6.1f} GB/s  {base / med[name]:5.2f}x  "
              f"(min {min(samples[name]) * 1e6:.1f} max {max(samples[name]) * 1e6:.1f} us)")
    return dict(rows=rows, k=k, wbytes=wbytes,
                med=med, samples=samples)


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_proto = tk.Metal((HERE / "kernels_q4_v2_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    test_bit_exact(m_ref, m_proto, rng)

    print("\nGPU kernel time (MTLCommandBuffer GPUStartTime/GPUEndTime, "
          "20-30 dispatches/cb, 25 interleaved pairs, median):")
    results = [bench_shape(m_ref, m_proto, rng, rows, k) for rows, k in BENCH_SHAPES]

    print("\nsummary (us / effective GB/s, weight = rows*(K/2+K/16)):")
    print(f"  {'shape':<14} {'kernel':<20} {'us':>9} {'GB/s':>7} {'speedup':>8}")
    for r in results:
        base = r["med"][REF]
        for name in [REF] + VARIANTS:
            t = r["med"][name]
            print(f"  {'({},{})'.format(r['rows'], r['k']):<14} {name:<20} "
                  f"{t * 1e6:>9.1f} {r['wbytes'] / t / 1e9:>7.1f} {base / t:>7.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
