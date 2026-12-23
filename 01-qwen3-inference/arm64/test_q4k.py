#!/usr/bin/env python3
"""Unit test for the arm64 Q4_K prototype kernels in q4k.S (no libc, pure asm).

The kernel is assembled with clang (Mach-O arm64) and wrapped in a tiny
generated C shim so ctypes can call the asm symbols
(dequant_row_q4_k / matmul_q4_k, exported without the Mach-O leading
underscore like q4.S does).  Everything numeric is checked bit-for-bit:

  dequant_row_q4_k:  out = fl(fl(q * fl(d*sc)) - fl(dm*mn)) using the
                     export_weights.py Q4_K layout (also cross-checked against
                     export_weights.dequantize_q4k_rows).
  matmul_q4_k:       the x86-64 AVX2 matmul_q4k_range accumulation order
                     (shared/matmul.asm, Q4-A5): exact integer block dots T_b,
                     S_j = fl(fl(sc_j*d)*xs_j), M_j = fl(mn_j*dmin),
                     xsum_b = fl(xs_b * float(sum of block codes)),
                     per super-block lanes l=0..3, F[l] = fma(T_l,S_l,F[l])
                     then fma(T_l+4,S_l+4,F[l]); G likewise with M and xsum;
                     out = ((F0+F1)+(F2+F3)) - ((G0+G1)+(G2+G3)).
                     Input x is packed like quantize_x_q8_0: K int8 + K/32 fp32
                     scales (shared/arm64/matmul.S).

Coverage: K = 256/512/1024/16384, rows = 1..5, random export_weights rows,
zero / subnormal / max FP16 scales, 6-bit scale/min high-bit patterns, zero
and max codes, zero / negative / extreme activation blocks, rows = 0, guard
bytes, and the DOTPROD=1 build when the CPU supports it.
"""
import ctypes
import os
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import export_weights as ew  # noqa: E402

Q4K_S = os.path.join(HERE, "q4k.S")

# The asm exports the bare names (like q4.S); C would mangle them with a
# leading underscore, so bind the C declarations to the exact asm symbols.
SHIM = """
typedef unsigned long u64;
extern void dequant_row_q4_k(const void *row, float *out, u64 K)
    __asm__("dequant_row_q4_k");
extern void matmul_q4_k(const void *W, const void *x, float *out, u64 rows, u64 K)
    __asm__("matmul_q4_k");
void t_dequant(const void *row, float *out, u64 K) { dequant_row_q4_k(row, out, K); }
void t_matmul(const void *W, const void *x, float *out, u64 rows, u64 K) {
    matmul_q4_k(W, x, out, rows, K);
}
"""

# ---------------------------------------------------------------------------
# Exact FP32 helpers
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


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------
INV127 = f32(1.0) / f32(127.0)


def quantize_x_q8_0(x):
    """Replica of shared/arm64/matmul.S quantize_x_q8_0.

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
    h = a[:, K // 2 :].reshape(M, nsb, 16)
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
    """x86-64 matmul_q4k_range order, bit-exact."""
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
    """Build Q4_K row-split bytes from explicit super-block specs.

    rows_spec: [row][sb] = (d_fp16, dm_fp16, sc[8], mn[8], q[8][32]).
    """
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


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
class Kernels:
    def __init__(self, tmp, dotprod=False):
        name = "q4k_dotprod" if dotprod else "q4k"
        obj = tmp / f"{name}.o"
        flags = ["-arch", "arm64", "-Wa,-defsym,DARWIN=1"]
        if dotprod:
            flags += ["-march=armv8.2-a+dotprod", "-Wa,-defsym,DOTPROD=1"]
        subprocess.run(["clang", *flags, "-x", "assembler", "-c", Q4K_S, "-o", str(obj)],
                       check=True)
        shim = tmp / "shim.c"
        if not shim.exists():
            shim.write_text(SHIM)
        dylib = tmp / f"lib{name}.dylib"
        subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", "-o", str(dylib),
                        str(obj), str(shim), "-lSystem"], check=True)
        self.lib = ctypes.CDLL(str(dylib))
        self.lib.t_dequant.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        self.lib.t_matmul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.c_uint64, ctypes.c_uint64]

    def dequant(self, row_bytes, K, guard=8):
        src = np.frombuffer(row_bytes, dtype=np.uint8).copy()
        out = np.full(K + guard, np.uint32(0xDEADBEEF), dtype=np.uint32).view(np.float32)
        self.lib.t_dequant(src.ctypes.data, out.ctypes.data, K)
        assert np.all(out[K:].view(np.uint32) == 0xDEADBEEF), "dequant wrote past K"
        return out[:K].copy()

    def matmul(self, w_bytes, packed_x, rows, K, guard=8):
        w = np.frombuffer(w_bytes, dtype=np.uint8).copy()
        x = np.frombuffer(packed_x, dtype=np.uint8).copy()
        out = np.full(rows + guard, np.uint32(0xDEADBEEF), dtype=np.uint32).view(np.float32)
        self.lib.t_matmul(w.ctypes.data, x.ctypes.data, out.ctypes.data, rows, K)
        assert np.all(out[rows:].view(np.uint32) == 0xDEADBEEF), "matmul wrote past rows"
        return out[:rows].copy()


PASSED = 0


def check_bits(kernels, label, w_bytes, x_vec, rows, K):
    """dequant + matmul bit-exact vs references; also cross-check ew decoder."""
    global PASSED
    _, _, packed_x = quantize_x_q8_0(x_vec)
    # dequant, row by row (row-split layout)
    stride = K // 2 + K // 16
    dq = np.concatenate([kernels.dequant(w_bytes[r * stride:(r + 1) * stride], K)
                         for r in range(rows)])
    want_dq = dequant_ref(w_bytes, rows, K).reshape(-1)
    if not np.array_equal(dq.view(np.uint32), want_dq.view(np.uint32)):
        bad = np.flatnonzero(dq.view(np.uint32) != want_dq.view(np.uint32))[:4]
        raise AssertionError(f"{label}: dequant mismatch at {bad}: "
                             f"{dq[bad]} vs {want_dq[bad]}")
    ew_dq = ew.dequantize_q4k_rows(w_bytes, rows, K)
    if not np.allclose(dq.reshape(rows, K), ew_dq, rtol=1e-6, atol=0):
        raise AssertionError(f"{label}: dequant vs export_weights decoder "
                             f"max rel {np.max(np.abs(dq.reshape(rows, K) - ew_dq) / np.maximum(np.abs(ew_dq), 1e-30)):.2e}")
    # matmul
    got = kernels.matmul(w_bytes, packed_x, rows, K)
    want = matmul_ref(w_bytes, packed_x, rows, K)
    if not np.array_equal(got.view(np.uint32), want.view(np.uint32)):
        diff = np.abs(got - want)
        i = int(np.argmax(diff))
        raise AssertionError(f"{label}: matmul mismatch row {i}: "
                             f"got {got[i]!r} want {want[i]!r} "
                             f"(max abs {diff.max():.3e}, "
                             f"ulps {np.abs(got.view(np.int32).astype(np.int64) - want.view(np.int32)).max()})")
    # float64 sanity: dequantized weights x dequantized activations
    codes, xs, _ = quantize_x_q8_0(x_vec)
    xd = (codes.astype(np.float64).reshape(K // 32, 32) * xs.astype(np.float64)[:, None]).reshape(K)
    ref64 = ew_dq.astype(np.float64) @ xd
    rel = np.max(np.abs(got - ref64)) / (np.max(np.abs(ref64)) + 1e-30)
    if not (rel < 1e-5 or np.max(np.abs(ref64)) < 1e-30):
        raise AssertionError(f"{label}: matmul rel err vs fp64 {rel:.2e}")
    PASSED += 1
    return got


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


def edge_specs(rng, nsb):
    """Super-block specs covering zero/subnormal/max scales and bit patterns."""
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
        # d = dmin = 0: everything decodes to +0
        (0.0, 0.0, [63] * 8, [63] * 8, q_pat("max")),
        # d = 0, dmin = 1: pure min term
        (0.0, 1.0, [63] * 8, [63] * 8, q_pat("ramp")),
        # d = 1, dmin = 0: pure scale term
        (1.0, 0.0, [63] * 8, [0] * 8, q_pat("ramp")),
        # max FP16 d / dmin with max 6-bit scales
        (65504.0, 65504.0, [63] * 8, [63] * 8, q_pat("onehot")),
        # min FP16 subnormal (2^-24)
        (2.0 ** -24, 2.0 ** -24, [63] * 8, [63] * 8, q_pat("ramp")),
        # high-bit patterns: sc/mn high 2 bits 0,1,2,3 in every position
        (0.5, 0.25, [0, 16, 32, 48, 63, 17, 33, 49], [15, 31, 47, 63, 1, 2, 3, 4],
         q_pat("random")),
        # mixed zero scales per sub-block, codes 0..15
        (1.0, 1.0, [0, 1, 0, 63, 0, 15, 0, 32], [0, 0, 1, 0, 63, 0, 7, 0], q_pat("ramp")),
        # random headers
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


def test_all(kernels, tag, rng):
    # 1. export_weights-quantized random rows
    for K, rows in ((256, 1), (256, 2), (256, 5), (512, 1), (512, 3), (512, 5),
                    (1024, 1), (1024, 2), (1024, 4), (1024, 5), (16384, 2)):
        wb, x = random_case(rng, rows, K)
        check_bits(kernels, f"{tag} random K={K} rows={rows}", wb, x, rows, K)
    # 2. zero / outlier activation blocks
    for K, rows in ((256, 3), (512, 4), (1024, 5)):
        for mode in ("zero_block", "negative", "zero"):
            wb, x = random_case(rng, rows, K, x_mode=mode)
            check_bits(kernels, f"{tag} {mode} K={K} rows={rows}", wb, x, rows, K)
    # 3. crafted edge rows (zero / subnormal / max scales, 6-bit patterns)
    for K in (256, 512, 1024):
        rows = 5
        wb = craft_rows(edge_specs(rng, K // 256), K)
        for name, x in edge_x_vectors(rng, K):
            check_bits(kernels, f"{tag} edge-{name} K={K} rows={rows}", wb, x, rows, K)
    # 4. rows = 0 must not write anything (guard check inside matmul)
    K = 256
    wb, x = random_case(rng, 1, K)
    _, _, packed = quantize_x_q8_0(x)
    out = np.full(4, np.uint32(0xDEADBEEF), dtype=np.uint32)
    w = np.frombuffer(wb, dtype=np.uint8).copy()
    xx = np.frombuffer(packed, dtype=np.uint8).copy()
    kernels.lib.t_matmul(w.ctypes.data, xx.ctypes.data, out.ctypes.data, 0, K)
    assert np.all(out == 0xDEADBEEF), "rows=0 wrote output"
    global PASSED
    PASSED += 1


def bench(kernels):
    rng = np.random.default_rng(7)
    rows, K = 8192, 1024
    w = (rng.standard_normal((rows, K)) * 0.02).astype(np.float32)
    wb = ew.quantize_matrix_q4k_row_split(w)
    x = rng.standard_normal(K).astype(np.float32)
    _, _, packed = quantize_x_q8_0(x)
    wbuf = np.frombuffer(wb, dtype=np.uint8).copy()
    xbuf = np.frombuffer(packed, dtype=np.uint8).copy()
    out = np.zeros(rows, dtype=np.float32)
    iters = 50
    for _ in range(5):
        kernels.lib.t_matmul(wbuf.ctypes.data, xbuf.ctypes.data, out.ctypes.data, rows, K)
    t0 = time.perf_counter()
    for _ in range(iters):
        kernels.lib.t_matmul(wbuf.ctypes.data, xbuf.ctypes.data, out.ctypes.data, rows, K)
    dt = (time.perf_counter() - t0) / iters
    nbytes = rows * (K // 2 + K // 16)
    print(f"bench: rows={rows} K={K}  {dt * 1e3:.3f} ms/row-set  "
          f"{nbytes / dt / 1e9:.2f} GB/s weights  {2 * rows * K / dt / 1e9:.2f} GFLOP/s")


def has_dotprod():
    try:
        r = subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_DotProd"],
                           capture_output=True, text=True, check=True)
        return r.stdout.strip() == "1"
    except Exception:
        return False


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tmp = __import__("pathlib").Path(td)
        rng = np.random.default_rng(1234)
        base = Kernels(tmp, dotprod=False)
        test_all(base, "base", rng)
        print(f"PASS base build: {PASSED} cases bit-exact (dequant + matmul)")
        bench(base)
        if has_dotprod():
            n0 = PASSED
            dot = Kernels(tmp, dotprod=True)
            test_all(dot, "dotprod", rng)
            print(f"PASS DOTPROD build: {PASSED - n0} cases bit-exact")
        else:
            print("SKIP DOTPROD build: CPU lacks FEAT_DotProd")
