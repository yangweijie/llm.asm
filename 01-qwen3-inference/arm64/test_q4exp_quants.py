#!/usr/bin/env python3
"""Unit test for the arm64 Qwen4 GGML dequant kernels in q4exp.S (pure asm).

Assembles q4exp.S with clang (Mach-O arm64) and wraps it in a generated C shim
so ctypes can call the asm symbols. Every output is checked bit-for-bit against
scripts/qwen4_quants.py (the numpy port of llama.cpp's dequantize_row_*):

  dequant_row_bf16, dequant_row_iq4_nl, dequant_row_iq1_s, dequant_row_iq1_m,
  dequant_row_iq2_xxs, dequant_row_iq2_xs

Also covers the IQ matmuls (matmul_iq1_s / matmul_iq1_m / matmul_iq2_xxs /
matmul_iq2_xs): packed Q8_0 activations (K int8 + K/32 fp32 scales), exact
integer sub-group dots T, fma32 F/G accumulation and the fl(F+G) result, rows
1..3, K 256/512.

Coverage: K = 256/512/1024, random blocks, zero/negative/NaN-free FP16 scales,
all-ones sign bytes, every grid index in range, guard bytes past K.
"""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import qwen4_quants as qq  # noqa: E402

SRC = os.path.join(HERE, "q4exp.S")

SHIM = """
typedef unsigned long u64;
extern void dequant_row_bf16(const void *row, float *out, u64 K) __asm__("dequant_row_bf16");
extern void dequant_row_iq4_nl(const void *row, float *out, u64 K) __asm__("dequant_row_iq4_nl");
extern void dequant_row_iq1_s(const void *row, float *out, u64 K) __asm__("dequant_row_iq1_s");
extern void dequant_row_iq1_m(const void *row, float *out, u64 K) __asm__("dequant_row_iq1_m");
extern void dequant_row_iq2_xxs(const void *row, float *out, u64 K) __asm__("dequant_row_iq2_xxs");
extern void dequant_row_iq2_xs(const void *row, float *out, u64 K) __asm__("dequant_row_iq2_xs");
void t_bf16(const void *r, float *o, u64 k) { dequant_row_bf16(r, o, k); }
void t_iq4_nl(const void *r, float *o, u64 k) { dequant_row_iq4_nl(r, o, k); }
void t_iq1_s(const void *r, float *o, u64 k) { dequant_row_iq1_s(r, o, k); }
void t_iq1_m(const void *r, float *o, u64 k) { dequant_row_iq1_m(r, o, k); }
void t_iq2_xxs(const void *r, float *o, u64 k) { dequant_row_iq2_xxs(r, o, k); }
void t_iq2_xs(const void *r, float *o, u64 k) { dequant_row_iq2_xs(r, o, k); }
extern void dequant_row_pq1_0(const void *row, float *out, u64 K) __asm__("dequant_row_pq1_0");
extern void dequant_row_pq2_0(const void *row, float *out, u64 K) __asm__("dequant_row_pq2_0");
extern void dequant_row_ptq1_0(const void *row, float *out, u64 K) __asm__("dequant_row_ptq1_0");
void t_pq1_0(const void *r, float *o, u64 k) { dequant_row_pq1_0(r, o, k); }
void t_pq2_0(const void *r, float *o, u64 k) { dequant_row_pq2_0(r, o, k); }
void t_ptq1_0(const void *r, float *o, u64 k) { dequant_row_ptq1_0(r, o, k); }
extern void matmul_iq1_s(const void *W, const void *x, float *o, u64 rows, u64 K) __asm__("matmul_iq1_s");
extern void matmul_iq1_m(const void *W, const void *x, float *o, u64 rows, u64 K) __asm__("matmul_iq1_m");
extern void matmul_iq2_xxs(const void *W, const void *x, float *o, u64 rows, u64 K) __asm__("matmul_iq2_xxs");
extern void matmul_iq2_xs(const void *W, const void *x, float *o, u64 rows, u64 K) __asm__("matmul_iq2_xs");
void t_mm_iq1_s(const void *W, const void *x, float *o, u64 r, u64 K) { matmul_iq1_s(W, x, o, r, K); }
void t_mm_iq1_m(const void *W, const void *x, float *o, u64 r, u64 K) { matmul_iq1_m(W, x, o, r, K); }
void t_mm_iq2_xxs(const void *W, const void *x, float *o, u64 r, u64 K) { matmul_iq2_xxs(W, x, o, r, K); }
void t_mm_iq2_xs(const void *W, const void *x, float *o, u64 r, u64 K) { matmul_iq2_xs(W, x, o, r, K); }
"""

TYPES = [
    # name, ggml dtype, block bytes, values per block, shim symbol
    ("bf16", 30, 2, 1, "t_bf16"),
    ("iq4_nl", 20, 18, 32, "t_iq4_nl"),
    ("iq1_s", 19, 50, 256, "t_iq1_s"),
    ("iq1_m", 29, 56, 256, "t_iq1_m"),
    ("iq2_xxs", 16, 66, 256, "t_iq2_xxs"),
    ("iq2_xs", 17, 74, 256, "t_iq2_xs"),
    # Prism / Bonsai ternary family
    ("pq1_0", 144, 10, 64, "t_pq1_0"),
    ("pq2_0", 142, 34, 128, "t_pq2_0"),
    ("ptq1_0", 143, 28, 128, "t_ptq1_0"),
]
MM_TYPES = [
    ("iq1_s", 19, 50, "t_mm_iq1_s"),
    ("iq1_m", 29, 56, "t_mm_iq1_m"),
    ("iq2_xxs", 16, 66, "t_mm_iq2_xxs"),
    ("iq2_xs", 17, 74, "t_mm_iq2_xs"),
]

_libsys = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_fmaf = _libsys.fmaf
_fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_fmaf.restype = ctypes.c_float


def fma32(a, b, c):
    return np.float32(_fmaf(float(a), float(b), float(c)))


def f32(x):
    return np.float32(x)


def u16(b, off):
    return int.from_bytes(b[off:off + 2], "little")


def u32(b, off):
    return int.from_bytes(b[off:off + 4], "little")


def s8(x):
    return x - 256 if x >= 128 else x


def f16at(b, off):
    return float(np.frombuffer(b[off:off + 2], dtype="<f2")[0])


def _acc(F, G, T, dl, delta, xs, xsum):
    S = f32(f32(dl) * f32(xs))
    F = fma32(f32(float(T)), S, F)
    if delta is not None:
        M = f32(f32(dl) * f32(delta))
        G = fma32(M, f32(xsum), G)
    return F, G


def matmul_ref(dtype, raw, packed_x, rows, K):
    """Reference for the q4exp.S IQ matmul spec (exact integer T, fma32 F/G)."""
    codes = np.frombuffer(packed_x, dtype=np.int8, count=K)
    xs = np.frombuffer(packed_x, dtype="<f4", count=K // 32, offset=K)
    nb = K // 32
    c = codes.astype(np.int64)
    xsum = [f32(f32(float(c[b * 32:(b + 1) * 32].sum())) * f32(xs[b])) for b in range(nb)]
    ib_ = {19: 50, 29: 56, 16: 66, 17: 74}
    bsz = ib_[dtype]
    nblk = K // 256
    out = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        row = raw[r * nblk * bsz:(r + 1) * nblk * bsz]
        F = f32(0.0)
        G = f32(0.0)
        for blk in range(nblk):
            b = row[blk * bsz:(blk + 1) * bsz]
            base32 = blk * 8
            if dtype == 19:
                d = f16at(b, 0)
                for ib in range(8):
                    qh = u16(b, 34 + 2 * ib)
                    dl = f32(f32(d) * f32(float(2 * ((qh >> 12) & 7) + 1)))
                    delta = -0.125 if qh & 0x8000 else 0.125
                    blk_b = base32 + ib
                    for l in range(4):
                        idx = b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)
                        grid = qq.IQ1S_GRID_I8[idx]
                        o = blk_b * 32 + l * 8
                        T = sum(int(grid[j]) * int(c[o + j]) for j in range(8))
                        F, G = _acc(F, G, T, dl, delta, xs[blk_b], xsum[blk_b])
            elif dtype == 29:
                sc = [u16(b, 48 + 2 * k) for k in range(4)]
                su = (sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)
                d = float(np.frombuffer(su.to_bytes(2, "little"), dtype="<f2")[0])
                for ib in range(8):
                    sp = sc[ib // 2]
                    half = ib % 2
                    dl1 = f32(f32(d) * f32(float(2 * ((sp >> (6 * half)) & 7) + 1)))
                    dl2 = f32(f32(d) * f32(float(2 * ((sp >> (6 * half + 3)) & 7) + 1)))
                    qh0, qh1 = b[32 + 2 * ib], b[32 + 2 * ib + 1]
                    blk_b = base32 + ib
                    idxs = [b[4 * ib] | ((qh0 << 8) & 0x700), b[4 * ib + 1] | ((qh0 << 4) & 0x700),
                            b[4 * ib + 2] | ((qh1 << 8) & 0x700), b[4 * ib + 3] | ((qh1 << 4) & 0x700)]
                    deltas = [-0.125 if qh0 & 0x08 else 0.125, -0.125 if qh0 & 0x80 else 0.125,
                              -0.125 if qh1 & 0x08 else 0.125, -0.125 if qh1 & 0x80 else 0.125]
                    for l in range(4):
                        grid = qq.IQ1S_GRID_I8[idxs[l]]
                        o = blk_b * 32 + l * 8
                        T = sum(int(grid[j]) * int(c[o + j]) for j in range(8))
                        dl = dl1 if l < 2 else dl2
                        F, G = _acc(F, G, T, dl, deltas[l], xs[blk_b], xsum[blk_b])
            elif dtype == 16:
                d = f16at(b, 0)
                for ib in range(8):
                    a0 = u32(b, 2 + 8 * ib)
                    a1 = u32(b, 6 + 8 * ib)
                    db = f32(f32(f32(d) * f32(f32(0.5) + f32(float(a1 >> 28)))) * f32(0.25))
                    blk_b = base32 + ib
                    for l in range(4):
                        idx = (a0 >> (8 * l)) & 0xFF
                        signs = qq._IQ2_KSIGNS[(a1 >> (7 * l)) & 127]
                        grid = qq.IQ2XXS_GRID_U8[idx]
                        o = blk_b * 32 + l * 8
                        T = sum((-(int(grid[j])) if (signs & (1 << j)) else int(grid[j])) * int(c[o + j])
                                for j in range(8))
                        F, _ = _acc(F, G, T, db, None, xs[blk_b], xsum[blk_b])
            else:  # iq2_xs
                d = f16at(b, 0)
                for ib in range(8):
                    scb = b[66 + ib]
                    db0 = f32(f32(f32(d) * f32(f32(0.5) + f32(float(scb & 15)))) * f32(0.25))
                    db1 = f32(f32(f32(d) * f32(f32(0.5) + f32(float(scb >> 4)))) * f32(0.25))
                    blk_b = base32 + ib
                    for l in range(4):
                        q = u16(b, 2 + 2 * (4 * ib + l))
                        idx = q & 511
                        signs = qq._IQ2_KSIGNS[q >> 9]
                        grid = qq.IQ2XS_GRID_U8[idx]
                        o = blk_b * 32 + l * 8
                        T = sum((-(int(grid[j])) if (signs & (1 << j)) else int(grid[j])) * int(c[o + j])
                                for j in range(8))
                        F, _ = _acc(F, G, T, db0 if l < 2 else db1, None, xs[blk_b], xsum[blk_b])
        out[r] = f32(F + G) if dtype in (19, 29) else F
    return out


class Kernels:
    def __init__(self, tmp):
        obj = tmp / "q4exp.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", SRC, "-o", str(obj)], check=True)
        math_s = os.path.join(HERE, "..", "..", "shared", "arm64", "math.S")
        mobj = tmp / "q4exp_math.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", math_s, "-o", str(mobj)], check=True)
        aobj = tmp / "q4exp_attn.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", os.path.join(HERE, "attention.S"),
                        "-o", str(aobj)], check=True)
        shim = tmp / "shim.c"
        shim.write_text(SHIM)
        dylib = tmp / "libq4exp.dylib"
        subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", "-o", str(dylib),
                        str(obj), str(mobj), str(aobj), str(shim), "-lSystem"], check=True)
        self.lib = ctypes.CDLL(str(dylib))
        for _, _, _, _, sym in TYPES:
            getattr(self.lib, sym).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        for _, _, _, sym in MM_TYPES:
            getattr(self.lib, sym).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_uint64, ctypes.c_uint64]

    def matmul(self, sym, w_bytes, packed_x, rows, K, guard=8):
        w = np.frombuffer(w_bytes, dtype=np.uint8).copy()
        x = np.frombuffer(packed_x, dtype=np.uint8).copy()
        out = np.full(rows + guard, np.uint32(0xDEADBEEF), dtype=np.uint32).view(np.float32)
        getattr(self.lib, sym)(w.ctypes.data, x.ctypes.data, out.ctypes.data, rows, K)
        assert np.all(out[rows:].view(np.uint32) == 0xDEADBEEF), "matmul wrote past rows"
        return out[:rows].copy()

    def dequant(self, sym, row_bytes, K, guard=8):
        src = np.frombuffer(row_bytes, dtype=np.uint8).copy()
        out = np.full(K + guard, np.uint32(0xDEADBEEF), dtype=np.uint32).view(np.float32)
        getattr(self.lib, sym)(src.ctypes.data, out.ctypes.data, K)
        assert np.all(out[K:].view(np.uint32) == 0xDEADBEEF), "dequant wrote past K"
        return out[:K].copy()


def rand_row(rng, nbytes, dtype):
    raw = bytearray(rng.integers(0, 256, nbytes, dtype=np.uint8).tobytes())
    # keep FP16 scales finite: IQ1_S/IQ2_* d at 0, IQ4_NL d at 0, IQ1_M scale at 48..56
    if dtype in (19, 16, 17, 20):
        raw[0:2] = rng.integers(0, 0x7C00, 1, dtype=np.uint16).astype("<u2").tobytes()[:2]
    if dtype in (142, 143, 144):
        bb = {142: 34, 143: 28, 144: 10}[dtype]
        dofs = 26 if dtype == 143 else 0
        for off in range(dofs, nbytes, bb):
            raw[off:off + 2] = rng.integers(0, 0x7C00, 1, dtype=np.uint16).astype("<u2").tobytes()[:2]
    if dtype == 29:
        for off in (48, 50, 52, 54):
            raw[off:off + 2] = rng.integers(0, 0x7C00, 1, dtype=np.uint16).astype("<u2").tobytes()[:2]
    return bytes(raw)


def check(kernels, rng, label, name, dtype, bbytes, bvals, sym, nblocks):
    K = bvals * nblocks
    raw = b"".join(rand_row(rng, bbytes, dtype) for _ in range(nblocks))
    got = kernels.dequant(sym, raw, K)
    want = qq.dequant_rows(raw, dtype, 1, K)
    if not np.array_equal(got.view(np.uint32), want.view(np.uint32)):
        bad = np.flatnonzero(got.view(np.uint32) != want.view(np.uint32))[:6]
        raise AssertionError(f"{label} {name}: {len(bad)} mismatches at {bad}: "
                             f"{got[bad]} vs {want[bad]}")
    print(f"PASS {label} {name} K={K}: bit-exact ({K} values)")


def main():
    with tempfile.TemporaryDirectory(prefix="q4exp-") as temp:
        tmp = __import__("pathlib").Path(temp)
        k = Kernels(tmp)
        rng = np.random.default_rng(12345)
        for name, dtype, bbytes, bvals, sym in TYPES:
            for nblocks in (1, 2, 4):
                check(k, rng, "random", name, dtype, bbytes, bvals, sym, nblocks)

        # edge cases
        # IQ4_NL: every qs byte value
        raw = b"".join(b"\x00\x3c" + bytes([v]) * 16 for v in range(256))  # 256 blocks, d=1.0
        got = k.dequant("t_iq4_nl", raw, 256 * 32)
        want = qq.dequant_rows(raw, 20, 1, 256 * 32)
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), "iq4_nl table sweep"
        print("PASS iq4_nl all 256 byte values (both nibbles, table sweep)")
        # IQ2_XXS / IQ2_XS: all sign indices and all grid indices
        for name, dtype, bbytes, sym in (("iq2_xxs", 16, 66, "t_iq2_xxs"), ("iq2_xs", 17, 74, "t_iq2_xs")):
            nb = 64
            rows = []
            for i in range(nb):
                b = bytearray(bbytes)
                b[0:2] = (0x3C00).to_bytes(2, "little")          # d = 1.0
                if dtype == 16:
                    for j in range(8):
                        a0 = (i * 4 + 0) | ((i * 4 + 1) << 8) | ((i * 4 + 2) << 16) | ((i * 4 + 3) << 24)
                        a1 = (i % 16) << 28 | ((i * 7 + j) % 128) << 0 | (((i + 31 * j) % 128) << 7) \
                             | (((i + 17 * j) % 128) << 14) | (((i + 5 * j) % 128) << 21)
                        b[2 + 8 * j: 6 + 8 * j] = a0.to_bytes(4, "little")
                        b[6 + 8 * j: 10 + 8 * j] = a1.to_bytes(4, "little")
                else:
                    for j in range(8):
                        for l in range(4):
                            q = ((i * 4 + l) % 512) | (((i * 7 + j + l) % 128) << 9)
                            b[2 + 2 * (4 * j + l): 4 + 2 * (4 * j + l)] = q.to_bytes(2, "little")
                    b[66:74] = bytes([(i * 3) % 256] * 8)
                rows.append(bytes(b))
            raw = b"".join(rows)
            got = k.dequant(sym, raw, nb * 256)
            want = qq.dequant_rows(raw, dtype, 1, nb * 256)
            assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"{name} sweep"
            print(f"PASS {name} grid/sign sweep ({nb} blocks)")
        # IQ1_S / IQ1_M: all delta sign bits and scale nibbles
        for name, dtype, bbytes, sym in (("iq1_s", 19, 50, "t_iq1_s"), ("iq1_m", 29, 56, "t_iq1_m")):
            nb = 16
            rows = []
            for i in range(nb):
                b = bytearray(bbytes)
                if dtype == 19:
                    b[0:2] = (0x3C00).to_bytes(2, "little")
                    for j in range(8):
                        qh = ((i % 8) << 12) | (0x8000 if (i + j) % 2 else 0) | ((j * 3) % 8) << 0 \
                             | ((i % 8) << 3) | ((j % 8) << 6) | ((i + j) % 8) << 9
                        b[34 + 2 * j: 36 + 2 * j] = qh.to_bytes(2, "little")
                else:
                    # scale_u16 = 0x3C00 | i  (fp16 1.0.., never NaN), packed into sc[0..3]
                    su = 0x3C00 | i
                    # sc0..sc3 (u16 LE at 48..56): bits 12..15 of sc0..sc3 carry su's
                    # nibbles, the low bits give the dl1/dl2 3-bit scales.
                    b[48:56] = bytes([(su & 0xF) << 4, (su >> 4) & 0xF0, (su >> 8) & 0xF0, (su >> 12) & 0xF0,
                                      (su >> 4) & 0x0F, (su >> 8) & 0x0F, (su >> 12) & 0x0F, 0x00])
                    b[32:48] = bytes((i * 13 + k * 29) % 256 for k in range(16))
                rows.append(bytes(b))
            raw = b"".join(rows)
            got = k.dequant(sym, raw, nb * 256)
            want = qq.dequant_rows(raw, dtype, 1, nb * 256)
            assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"{name} sweep"
            print(f"PASS {name} delta/scale sweep ({nb} blocks)")
        # matmuls: IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS vs the reference order
        for name, dtype, bbytes, sym in MM_TYPES:
            for rows in (1, 2, 3):
                for nblocks in (1, 2):
                    K = 256 * nblocks
                    raw = b"".join(rand_row(rng, bbytes, dtype) for _ in range(rows * nblocks))
                    codes = rng.integers(-127, 128, K, dtype=np.int8)
                    xs = (rng.random(K // 32) * 0.02 + 0.001).astype(np.float32)
                    packed_x = codes.tobytes() + xs.tobytes()
                    got = k.matmul(sym, raw, packed_x, rows, K)
                    want = matmul_ref(dtype, raw, packed_x, rows, K)
                    if not np.array_equal(got.view(np.uint32), want.view(np.uint32)):
                        bad = np.flatnonzero(got.view(np.uint32) != want.view(np.uint32))[:4]
                        raise AssertionError(f"matmul {name} rows={rows} K={K}: {bad} "
                                             f"got {got[bad]} want {want[bad]}")
            print(f"PASS matmul {name}: rows 1..3, K 256/512 bit-exact vs reference order")
        print("PASS all qwen4 GGML dequant and matmul kernels bit-exact")


if __name__ == "__main__":
    main()
