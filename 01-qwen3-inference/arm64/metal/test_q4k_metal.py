#!/usr/bin/env python3
"""Prototype test for gemv_q4_k (kernels_q4k_proto.msl): Metal Q4_K x Q8_0.

The Python reference is ported from ../test_q4k.py (the arm64 q4k.S unit
test): quantize_x_q8_0, the Q4_K row-split parser / decoder, the bit-exact
matmul_q4_k accumulation order (Q4-A5), the crafted edge-row builder and the
random row generator (scripts/export_weights.py quantize_matrix_q4k_row_split).

1. Bit-exactness: gemv_q4_k output must equal the reference bit-for-bit (u4)
   for K=256/512/1024, rows=4..9/33, w_off=0/1/2/4/8, nonzero xq_off/y_off,
   forced small grids (grid-stride), zero/negative/outlier activations,
   crafted zero/subnormal/max fp16 scales and 6-bit scale/min patterns,
   the K>4096 device-memory fallback (K=8192), and rows=0 (no output writes).
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   many dispatches inside one command buffer (encode/commit/wait excluded),
   gemv_q4_0 (kernels.msl) and gemv_q4_k interleaved in pairs, median
   reported, same dispatch shape for both: grid=min(ceil(rows/4),512) x 128.

Usage: python3 test_q4k_metal.py
"""
import ctypes
import struct
import sys
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
import test_kernels as tk  # noqa: E402  (reuse Metal harness)
import export_weights as ew  # noqa: E402  (random Q4_K rows)

BENCH_SHAPES = [(4096, 1024), (6144, 1024), (1024, 2048), (1024, 3072), (151936, 1024)]

# ---------------------------------------------------------------------------
# Exact FP32 helpers (ported from test_q4k.py)
# ---------------------------------------------------------------------------
_libsys = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_fmaf = _libsys.fmaf
_fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_fmaf.restype = ctypes.c_float


def fma32(a, b, c):
    """Correctly rounded float32 fma (libm fmaf)."""
    return np.float32(_fmaf(float(a), float(b), float(c)))


def f32(x):
    return np.float32(x)


INV127 = f32(1.0) / f32(127.0)


def quantize_x_q8_0(x):
    """Replica of shared/arm64/matmul.S quantize_x_q8_0 (ported verbatim).

    Returns (codes int8 [K], scales float32 [K/32], packed bytes K + K/8).
    """
    x = np.asarray(x, dtype=np.float32)
    K = x.size
    blocks = x.reshape(K // 32, 32)
    codes = np.zeros((K // 32, 32), dtype=np.int8)
    xs = np.zeros(K // 32, dtype=np.float32)
    for i in range(K // 32):
        blk = blocks[i]
        amax = f32(np.max(np.abs(blk)))
        xs[i] = f32(amax * INV127)
        if amax == 0.0:
            continue
        if int(amax.view(np.uint32)) < (6 << 23):      # 2^-121 tiny path
            q = np.rint((blk / amax) * f32(127.0))
        else:
            q = np.rint(blk * (f32(127.0) / amax))
        codes[i] = np.clip(q, -127, 127).astype(np.int8)
    packed = codes.reshape(K).tobytes() + xs.tobytes()
    return codes.reshape(K), xs, packed


def parse_rows(buf, M, K):
    """Split Q4_K row-split bytes into codes and per-sub-block scales."""
    nsb = K // 256
    a = np.frombuffer(buf, dtype=np.uint8).reshape(M, K // 2 + K // 16)
    packed = a[:, : K // 2].reshape(M, K // 64, 32)
    q = np.stack([packed & 0x0F, packed >> 4], axis=2).reshape(M, nsb, 8, 32)
    h = a[:, K // 2:].reshape(M, nsb, 16)
    d = h[:, :, 0:2].copy().view("<f2").astype(np.float32)[..., 0]
    dm = h[:, :, 2:4].copy().view("<f2").astype(np.float32)[..., 0]
    b = h[:, :, 4:12].astype(np.uint32)
    hb = h[:, :, 12:16].copy().view("<u4").astype(np.uint32)
    sh = np.arange(8, dtype=np.uint32) * 2
    sc = ((b & 15) | (((hb >> sh) & 3) << 4)).astype(np.uint32)
    mn = ((b >> 4) | (((hb >> (sh + 16)) & 3) << 4)).astype(np.uint32)
    return q, d, dm, sc, mn


def dequant_ref(buf, M, K):
    q, d, dm, sc, mn = parse_rows(buf, M, K)
    s = d[:, :, None, None] * sc.astype(np.float32)[:, :, :, None]   # fl(d * sc)
    m = dm[:, :, None, None] * mn.astype(np.float32)[:, :, :, None]  # fl(dm * mn)
    w = q.astype(np.float32) * s - m               # fl(fl(q*s) - m)
    return w.reshape(M, K).astype(np.float32)


def matmul_ref(buf, packed_x, M, K):
    """q4k.S matmul_q4_k / x86-64 matmul_q4k_range order, bit-exact."""
    q, d, dm, sc, mn = parse_rows(buf, M, K)
    codes = np.frombuffer(packed_x, dtype=np.int8, count=K).astype(np.int64)
    xs = np.frombuffer(packed_x, dtype=np.float32, count=K // 32, offset=K)
    nb = K // 32
    cb = codes.reshape(nb, 32)
    xsum = np.array([f32(f32(cb[b].sum()) * xs[b]) for b in range(nb)], np.float32)
    nsb = K // 256
    out = np.zeros(M, dtype=np.float32)
    for r in range(M):
        F = np.zeros(4, dtype=np.float32)
        G = np.zeros(4, dtype=np.float32)
        for sb in range(nsb):
            T = [int(np.sum(q[r, sb, j].astype(np.int64) * cb[sb * 8 + j])) for j in range(8)]
            S = [f32(f32(sc[r, sb, j].astype(np.float32) * d[r, sb]) * xs[sb * 8 + j])
                 for j in range(8)]
            Mv = [f32(mn[r, sb, j].astype(np.float32) * dm[r, sb]) for j in range(8)]
            for l in range(4):
                G[l] = fma32(Mv[l], xsum[sb * 8 + l], G[l])
                G[l] = fma32(Mv[l + 4], xsum[sb * 8 + l + 4], G[l])
                F[l] = fma32(f32(T[l]), S[l], F[l])
                F[l] = fma32(f32(T[l + 4]), S[l + 4], F[l])
        ff = f32(f32(F[0] + F[1]) + f32(F[2] + F[3]))
        gg = f32(f32(G[0] + G[1]) + f32(G[2] + G[3]))
        out[r] = f32(ff - gg)
    return out


def craft_rows(rows_spec, K):
    """Build Q4_K row-split bytes from explicit super-block specs (ported)."""
    out = bytearray()
    for row in rows_spec:
        packed = bytearray()
        hdr = bytearray()
        for (d, dm, sc, mn, q) in row:
            for c in range(4):
                for j in range(32):
                    packed.append((q[2 * c][j] & 15) | ((q[2 * c + 1][j] & 15) << 4))
            hb = 0
            for j in range(8):
                hb |= ((sc[j] >> 4) & 3) << (2 * j)
                hb |= ((mn[j] >> 4) & 3) << (16 + 2 * j)
            hdr += struct.pack("<ee", d, dm)
            hdr += bytes((sc[j] & 15) | ((mn[j] & 15) << 4) for j in range(8))
            hdr += struct.pack("<I", hb)
        out += packed + hdr
    assert len(out) == len(rows_spec) * (K // 2 + K // 16)
    return bytes(out)


def edge_specs(rng, nsb):
    """Super-block specs: zero/subnormal/max fp16 scales, 6-bit patterns."""
    def q_pat(kind):
        if kind == "zero":
            return [[0] * 32 for _ in range(8)]
        if kind == "max":
            return [[15] * 32 for _ in range(8)]
        if kind == "ramp":
            return [[(j * 32 + i) % 16 for i in range(32)] for j in range(8)]
        if kind == "onehot":
            q = [[0] * 32 for _ in range(8)]
            for j in range(8):
                q[j][j] = 1
                q[j][31 - j] = 15
            return q
        return [[int(rng.integers(0, 16)) for _ in range(32)] for _ in range(8)]

    specs = [
        (0.0, 0.0, [63] * 8, [63] * 8, q_pat("max")),
        (0.0, 1.0, [63] * 8, [63] * 8, q_pat("ramp")),
        (1.0, 0.0, [63] * 8, [0] * 8, q_pat("ramp")),
        (65504.0, 65504.0, [63] * 8, [63] * 8, q_pat("onehot")),
        (2.0 ** -24, 2.0 ** -24, [63] * 8, [63] * 8, q_pat("ramp")),
        (0.5, 0.25, [0, 16, 32, 48, 63, 17, 33, 49], [15, 31, 47, 63, 1, 2, 3, 4],
         q_pat("random")),
        (1.0, 1.0, [0, 1, 0, 63, 0, 15, 0, 32], [0, 0, 1, 0, 63, 0, 7, 0], q_pat("ramp")),
        (0.125, 0.0625, [int(v) for v in rng.integers(0, 64, 8)],
         [int(v) for v in rng.integers(0, 64, 8)], q_pat("random")),
    ]
    rows = []
    for r in range(5):
        rows.append([specs[(r * 3 + sb) % len(specs)] for sb in range(nsb)])
    return rows


def edge_x_vectors(rng, K):
    xs = []
    x = rng.standard_normal(K).astype(np.float32) * 0.7
    xs.append(("normal", x))
    z = x.copy()
    z[:32] = 0.0
    z[K - 32:] = 0.0
    xs.append(("zero_blocks", z))
    xs.append(("zero", np.zeros(K, dtype=np.float32)))
    xs.append(("negative", -np.abs(x)))
    big = x.copy()
    big[32:64] *= 500.0
    xs.append(("outlier", big))
    return xs


def random_case(rng, rows, K, scale=0.02, x_mode="normal"):
    w = (rng.standard_normal((rows, K)) * scale).astype(np.float32)
    w[:, rng.integers(0, K, 3)] *= 10
    wb = ew.quantize_matrix_q4k_row_split(w)
    x = rng.standard_normal(K).astype(np.float32)
    x[rng.integers(0, K, 4)] *= 20
    if x_mode == "zero_block":
        x[:32] = 0.0
        x[K // 2: K // 2 + 32] = 0.0
    elif x_mode == "zero":
        x[:] = 0.0
    elif x_mode == "negative":
        x = -np.abs(x)
    return wb, x


# ---------------------------------------------------------------------------
# Fast random weight builders for benchmark shapes
# ---------------------------------------------------------------------------
def make_q4k_rows(rows, K, rng):
    """Random Q4_K row-split bytes (valid headers, realistic magnitudes)."""
    nsb = K // 256
    packed = rng.integers(0, 256, size=(rows, K // 2), dtype=np.uint8)
    hdr = np.zeros((rows, nsb, 16), dtype=np.uint8)
    d = (rng.random((rows, nsb), dtype=np.float32) * 0.02 + 0.001).astype(np.float16)
    dm = (rng.random((rows, nsb), dtype=np.float32) * 0.02 + 0.001).astype(np.float16)
    hdr[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    hdr[:, :, 2:4] = dm.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    sc = rng.integers(0, 64, size=(rows, nsb, 8), dtype=np.uint8)
    mn = rng.integers(0, 64, size=(rows, nsb, 8), dtype=np.uint8)
    hdr[:, :, 4:12] = (sc & 15) | ((mn & 15) << 4)
    sh = np.arange(8, dtype=np.uint32) * 2
    hi = (np.sum(((sc.astype(np.uint32) >> 4) & 3) << sh, axis=-1)
          + np.sum(((mn.astype(np.uint32) >> 4) & 3) << (sh + 16), axis=-1))
    hdr[:, :, 12:16] = hi.astype("<u4").view(np.uint8).reshape(rows, nsb, 4)
    return np.concatenate([packed, hdr.reshape(rows, nsb * 16)], axis=1).tobytes()


def make_q4_0_rows(rows, K, rng):
    """Random Q4_0 row-split bytes for the gemv_q4_0 baseline."""
    nb = K // 32
    packed = rng.integers(0, 256, size=(rows, K // 2), dtype=np.uint8)
    sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
    return np.concatenate([packed, sc.astype("<f2").view(np.uint8).reshape(rows, nb * 2)],
                          axis=1).tobytes()


# ---------------------------------------------------------------------------
# Dispatch helpers (same parameter table / dispatch shape as gemv_q4_0)
# ---------------------------------------------------------------------------
def _ntg(rows):
    """host.S k_gemv_q4 grid: min(ceil(rows / 4), 512), 128 threads."""
    return max(1, min((rows + 3) // 4, 512))


def _params(w_off, xq_off, y_off, K, rows):
    return [c_uint64(w_off), c_uint64(xq_off), c_uint64(y_off),
            c_uint(K), c_uint(rows)]


def _run(m, name, bufs, w_off, xq_off, y_off, K, rows, ntg=None):
    ntg = _ntg(rows) if ntg is None else ntg
    m.run(name, bufs, _params(w_off, xq_off, y_off, K, rows),
          (ntg, 1, 1), (128, 1, 1))


PASSED = 0


def check_case(m, label, w_bytes, x_vec, rows, K, w_off=0, xq_off=0, y_off=0, ntg=None):
    """Run gemv_q4_k and compare against the bit-exact Python reference."""
    global PASSED
    xq_off = int(xq_off)
    y_off = int(y_off)
    assert xq_off % 4 == 0 and y_off % 4 == 0
    _, _, packed_x = quantize_x_q8_0(x_vec)
    want = matmul_ref(w_bytes, packed_x, rows, K).view(np.uint32)
    w_all = bytes(w_off) + w_bytes
    xq_all = bytes(xq_off) + packed_x
    head = y_off // 4
    nw = head + rows + 8
    y_init = np.full(nw, 0xDEADBEEF, dtype=np.uint32)
    wb = m.buffer(w_all)
    xb = m.buffer(xq_all)
    yb = m.buffer(y_init.tobytes())
    _run(m, "gemv_q4_k", [wb, xb, yb], w_off, xq_off, y_off, K, rows, ntg)
    out = np.frombuffer(m.read(yb, nw * 4), dtype=np.uint32).copy()
    if not np.all(out[:head] == 0xDEADBEEF):
        raise AssertionError(f"{label}: wrote before y_off")
    if not np.all(out[head + rows:] == 0xDEADBEEF):
        raise AssertionError(f"{label}: wrote past rows")
    got = out[head: head + rows]
    if not np.array_equal(got, want):
        bad = np.flatnonzero(got != want)
        i = int(bad[0])
        raise AssertionError(
            f"{label}: {bad.size}/{rows} mismatches, first row {i}: "
            f"got {got.view(np.float32)[i]!r} ({got[i]:#010x}) "
            f"want {want.view(np.float32)[i]!r} ({int(want[i]):#010x})")
    PASSED += 1


# ---------------------------------------------------------------------------
# 1. Bit-exactness
# ---------------------------------------------------------------------------
def test_reference_sanity(rng):
    """Ported reference agrees with export_weights' own decoder."""
    wb, x = random_case(rng, 5, 1024)
    ref_dq = dequant_ref(wb, 5, 1024)
    ew_dq = ew.dequantize_q4k_rows(wb, 5, 1024)
    if not np.allclose(ref_dq, ew_dq, rtol=1e-6, atol=0):
        raise AssertionError("ported dequant_ref disagrees with export_weights")
    # craft_rows round-trips through the reference parser
    wb2 = craft_rows(edge_specs(rng, 4), 1024)
    assert len(wb2) == 5 * (512 + 64)
    q, d, dm, sc, mn = parse_rows(wb2, 5, 1024)
    assert q.shape == (5, 4, 8, 32) and sc.max() <= 63 and mn.max() <= 63
    print("PASS reference sanity (dequant_ref == export_weights.dequantize_q4k_rows)")


def test_bit_exact(m, rng):
    n0 = PASSED
    # 1. export_weights-quantized random rows: K=256/512/1024, rows=4..9/33
    for K in (256, 512, 1024):
        for rows in (4, 5, 6, 7, 8, 9, 33):
            wb, x = random_case(rng, rows, K)
            check_case(m, f"random K={K} rows={rows}", wb, x, rows, K)
    # 2. w_off 0/1/2/4/8 (unaligned rows -> byte-wise load fallback)
    for K, rows in ((256, 5), (512, 6), (1024, 9), (1024, 33)):
        wb, x = random_case(rng, rows, K)
        for w_off in (0, 1, 2, 4, 8):
            check_case(m, f"w_off={w_off} K={K} rows={rows}", wb, x, rows, K, w_off=w_off)
    # 3. grid-stride: forced small grids (1/2/3 threadgroups) over many rows
    for K, rows, ntg in ((1024, 33, 1), (1024, 33, 2), (1024, 33, 3),
                         (512, 9, 1), (256, 4, 1), (1024, 9, 1), (512, 33, 1),
                         (1024, 33, 4)):
        wb, x = random_case(rng, rows, K)
        check_case(m, f"grid-stride ntg={ntg} K={K} rows={rows}", wb, x, rows, K, ntg=ntg)
    # 4. nonzero xq_off / y_off (4-aligned; y guarded before and after)
    for K, rows in ((256, 5), (512, 7), (1024, 9)):
        wb, x = random_case(rng, rows, K)
        check_case(m, f"xq_off=4 y_off=8 K={K} rows={rows}", wb, x, rows, K,
                   xq_off=4, y_off=8)
        check_case(m, f"w_off=1 xq_off=12 y_off=16 ntg=1 K={K} rows={rows}", wb, x,
                   rows, K, w_off=1, xq_off=12, y_off=16, ntg=1)
    # 5. zero / negative activation blocks
    for K, rows in ((256, 4), (512, 5), (1024, 9)):
        for mode in ("zero_block", "negative", "zero"):
            wb, x = random_case(rng, rows, K, x_mode=mode)
            check_case(m, f"{mode} K={K} rows={rows}", wb, x, rows, K)
    # 6. crafted edge rows: zero/subnormal/max fp16 scales, 6-bit patterns
    for K in (256, 512, 1024):
        rows = 5
        wb = craft_rows(edge_specs(rng, K // 256), K)
        for name, x in edge_x_vectors(rng, K):
            check_case(m, f"edge-{name} K={K} rows={rows}", wb, x, rows, K)
    # 7. device-memory fallback path (K > 4096 shared-cache limit)
    wb, x = random_case(rng, 4, 8192)
    check_case(m, "fallback K=8192 rows=4", wb, x, 4, 8192)
    # 8. rows = 0: must not write anything
    wb, x = random_case(rng, 1, 256)
    check_case(m, "rows=0", b"", x, 0, 256)
    print(f"PASS gemv_q4_k bit-exact: {PASSED - n0} cases (u4), guards intact")


# ---------------------------------------------------------------------------
# 2. Throughput: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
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


def bench_shape(m0, mk, rng, rows, k, reps=None, pairs=31):
    if reps is None:
        reps = 20 if rows >= 100000 else 30
    w0_bytes = make_q4_0_rows(rows, k, rng)
    wk_bytes = make_q4k_rows(rows, k, rng)
    x = (rng.standard_normal(k) * 0.7).astype(np.float32)
    _, _, xq_bytes = quantize_x_q8_0(x)
    ntg = _ntg(rows)
    params = _params(0, 0, 0, k, rows)
    grid, threads = (ntg, 1, 1), (128, 1, 1)

    wb0, xb0, yb0 = m0.buffer(w0_bytes), m0.buffer(xq_bytes), m0.buffer(bytes(rows * 4))
    wbk, xbk, ybk = mk.buffer(wk_bytes), mk.buffer(xq_bytes), mk.buffer(bytes(rows * 4))
    bufs0, bufsk = [wb0, xb0, yb0], [wbk, xbk, ybk]

    # sanity: bench-shape output matches the float64 dequant reference
    _run(mk, "gemv_q4_k", bufsk, 0, 0, 0, k, rows)
    y = np.frombuffer(mk.read(ybk, rows * 4), dtype=np.float32).copy()
    if not np.all(np.isfinite(y)):
        raise AssertionError(f"gemv_q4_k rows={rows} K={k}: non-finite output")
    stride = k // 2 + k // 16
    codes, xs, _ = quantize_x_q8_0(x)
    xd = (codes.astype(np.float64).reshape(k // 32, 32)
          * xs.astype(np.float64)[:, None]).reshape(k)
    for r in (0, 1, rows // 2, rows - 1):
        row_ref = dequant_ref(wk_bytes[r * stride:(r + 1) * stride], 1, k).reshape(k)
        want = float(row_ref.astype(np.float64) @ xd)
        rel = abs(float(y[r]) - want) / (abs(want) + 1e-30)
        if rel > 2e-4:
            raise AssertionError(f"gemv_q4_k rows={rows} K={k} row {r}: "
                                 f"got {y[r]!r} fp64 ref {want!r} rel {rel:.2e}")

    # warm up (build pipelines, prime caches)
    _encode_cb(m0, "gemv_q4_0", bufs0, params, grid, threads, reps)
    _encode_cb(mk, "gemv_q4_k", bufsk, params, grid, threads, reps)

    s0, sk = [], []
    for i in range(pairs):
        if i % 2 == 0:
            s0.append(_encode_cb(m0, "gemv_q4_0", bufs0, params, grid, threads, reps))
            sk.append(_encode_cb(mk, "gemv_q4_k", bufsk, params, grid, threads, reps))
        else:
            sk.append(_encode_cb(mk, "gemv_q4_k", bufsk, params, grid, threads, reps))
            s0.append(_encode_cb(m0, "gemv_q4_0", bufs0, params, grid, threads, reps))

    wbytes = rows * stride
    m0_us = float(np.median(s0)) * 1e6
    mk_us = float(np.median(sk)) * 1e6
    ratio_pairs = float(np.median([a / b for a, b in zip(sk, s0)]))
    print(f"shape rows={rows} K={k} weight={wbytes / 1e6:.2f} MB ntg={ntg} "
          f"reps={reps} pairs={pairs}")
    print(f"  gemv_q4_0  : {m0_us:9.1f} us  {wbytes / (m0_us * 1e-6) / 1e9:6.1f} GB/s  "
          f"(min {min(s0) * 1e6:.1f} max {max(s0) * 1e6:.1f} us)")
    print(f"  gemv_q4_k  : {mk_us:9.1f} us  {wbytes / (mk_us * 1e-6) / 1e9:6.1f} GB/s  "
          f"(min {min(sk) * 1e6:.1f} max {max(sk) * 1e6:.1f} us)")
    print(f"  q4_k vs q4_0: median-of-ratios {ratio_pairs:.3f}x, ratio-of-medians "
          f"{m0_us / mk_us:.3f}x ({'q4_k faster' if mk_us < m0_us else 'q4_0 faster'})")
    return dict(rows=rows, k=k, wbytes=wbytes,
                q4_0_us=m0_us, q4_k_us=mk_us,
                q4_0_gbs=wbytes / (m0_us * 1e-6) / 1e9,
                q4_k_gbs=wbytes / (mk_us * 1e-6) / 1e9,
                speedup=m0_us / mk_us)


def main() -> int:
    m0 = tk.Metal((HERE / "kernels.msl").read_text())
    mk = tk.Metal((HERE / "kernels_q4k_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    test_reference_sanity(rng)
    test_bit_exact(mk, rng)

    print("\nGPU kernel time (MTLCommandBuffer GPUStartTime/GPUEndTime, "
          "30 reps/cb (20 for rows>=100k), 31 interleaved pairs, median; "
          "weight = rows*(K/2+K/16)):")
    results = [bench_shape(m0, mk, rng, rows, k) for rows, k in BENCH_SHAPES]

    print("\nsummary:")
    print(f"  {'shape (rows,K)':<18} {'q4_0 us':>9} {'q4_0 GB/s':>10} "
          f"{'q4_k us':>9} {'q4_k GB/s':>10} {'q4_0/q4_k':>10}")
    for r in results:
        label = "({},{})".format(r["rows"], r["k"])
        print(f"  {label:<18} {r['q4_0_us']:>9.1f} {r['q4_0_gbs']:>10.1f} "
              f"{r['q4_k_us']:>9.1f} {r['q4_k_gbs']:>10.1f} {r['speedup']:>9.3f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
