#!/usr/bin/env python3
"""Bit-exact tests for GGML K-quant dequant rows + unified f32 x Q8_0 dot."""
import ctypes
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import qwen4_quants as qq  # noqa: E402

SRC = os.path.join(HERE, "q4exp.S")
SHIM = """
extern void dequant_row_q4_k_ggml(const void *row, float *out, unsigned long K) __asm__("dequant_row_q4_k_ggml");
extern void dequant_row_q5_k_ggml(const void *row, float *out, unsigned long K) __asm__("dequant_row_q5_k_ggml");
extern void matmul_f32_q8_0(const float *W, const void *x, float *out, unsigned long rows, unsigned long K) __asm__("matmul_f32_q8_0");
void t_deq4(const void *row, float *out, unsigned long K) { dequant_row_q4_k_ggml(row, out, K); }
void t_deq5(const void *row, float *out, unsigned long K) { dequant_row_q5_k_ggml(row, out, K); }
void t_mm_f32q8(const float *W, const void *x, float *out, unsigned long rows, unsigned long K) { matmul_f32_q8_0(W, x, out, rows, K); }
"""
_libsys = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_fmaf = _libsys.fmaf
_fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_fmaf.restype = ctypes.c_float


def fma32(a, b, c):
    return np.float32(_fmaf(float(a), float(b), float(c)))


class Lib:
    def __init__(self, tmp):
        obj = tmp / "q4exp.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", SRC, "-o", str(obj)], check=True)
        mobj = tmp / "math.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c",
                        os.path.join(HERE, "..", "..", "shared", "arm64", "math.S"),
                        "-o", str(mobj)], check=True)
        aobj = tmp / "attention.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", os.path.join(HERE, "attention.S"),
                        "-o", str(aobj)], check=True)
        shim = tmp / "shim.c"
        shim.write_text(SHIM)
        dylib = tmp / "libq4exp_kq.dylib"
        subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", "-o", str(dylib),
                        str(obj), str(mobj), str(aobj), str(shim), "-lSystem"], check=True)
        self.lib = ctypes.CDLL(str(dylib))
        self.lib.t_deq4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        self.lib.t_deq5.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        self.lib.t_mm_f32q8.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64, ctypes.c_uint64]


def make_qkrand(rng, dtype, nb):
    """Random GGML Q4_K / Q5_K blocks (valid fp16 d/dmin, arbitrary scale bytes)."""
    bsz = 144 if dtype == 12 else 176
    raw = bytearray()
    for _ in range(nb):
        blk = bytearray(rng.integers(0, 256, bsz, dtype=np.uint8).tobytes())
        d = np.float16(rng.uniform(0.005, 0.15)).astype("<f2").tobytes()
        dmin = np.float16(rng.uniform(0.005, 0.15)).astype("<f2").tobytes()
        blk[0:2] = d
        blk[2:4] = dmin
        raw += blk
    return bytes(raw)


def deq_qk_f32(raw, dtype, nb):
    """Explicit float32-rounded oracle for the arm64 dequant_row_*_k_ggml spec."""
    bsz = 144 if dtype == 12 else 176
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, bsz)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
    dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)[:, 0]
    sc = b[:, 4:16].astype(np.int32)
    s = np.zeros((nb, 8), np.int32)
    m = np.zeros((nb, 8), np.int32)
    s[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 15) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    qs = b[:, (16 if dtype == 12 else 48):].reshape(nb, 4, 32).astype(np.int32)
    q = np.empty((nb, 8, 32), np.int32)
    q[:, 0::2] = qs & 15
    q[:, 1::2] = qs >> 4
    if dtype == 13:
        qh = b[:, 16:48].astype(np.int32)
        for c in range(4):
            q[:, 2 * c] |= ((qh >> (2 * c)) & 1) << 4
            q[:, 2 * c + 1] |= ((qh >> (2 * c + 1)) & 1) << 4
    ds = (d[:, None, None] * s[:, :, None].astype(np.float32)).astype(np.float32)
    dm = (dmin[:, None, None] * m[:, :, None].astype(np.float32)).astype(np.float32)
    v = (ds * q.astype(np.float32)).astype(np.float32) - dm
    return v.astype(np.float32).reshape(nb * 256)


def check_deq(lib, rng, dtype, nb):
    raw = make_qkrand(rng, dtype, nb)
    want = deq_qk_f32(raw, dtype, nb)
    out = np.zeros(nb * 256, np.float32)
    fn = lib.lib.t_deq4 if dtype == 12 else lib.lib.t_deq5
    fn(raw, out.ctypes.data, nb * 256)
    if not np.array_equal(out.view(np.uint32), want.view(np.uint32)):
        bad = np.flatnonzero(out.view(np.uint32) != want.view(np.uint32))[:4]
        name = "Q4_K" if dtype == 12 else "Q5_K"
        raise AssertionError(f"deq_{name} nb={nb}: {bad} {out[bad]} vs {want[bad]}")
    print(f"PASS dequant_row_{'q4' if dtype == 12 else 'q5'}_k_ggml nb={nb}: bit-exact")


def mm_f32_q8_ref(W, packed_x, rows, K):
    codes = np.frombuffer(packed_x, dtype=np.int8, count=K)
    xs = np.frombuffer(packed_x, dtype="<f4", count=K // 32, offset=K)
    out = np.zeros(rows, np.float32)
    for r in range(rows):
        F = np.float32(0.0)
        for b in range(K // 32):
            T = np.float32(0.0)
            for k in range(32):
                T = fma32(W[r, 32 * b + k], np.float32(int(codes[32 * b + k])), T)
            F = fma32(T, xs[b], F)
        out[r] = F
    return out


def check_mm(lib, rng, rows, K):
    W = rng.normal(0, 0.05, (rows, K)).astype(np.float32)
    x = rng.normal(0, 1.0, K).astype(np.float32)
    xs = rng.uniform(0.005, 0.05, K // 32).astype(np.float32)
    q = np.clip(np.rint(x / xs.repeat(32)), -127, 127).astype(np.int8)
    packed = q.tobytes() + xs.tobytes()
    out = np.zeros(rows, np.float32)
    lib.lib.t_mm_f32q8(W.ctypes.data, packed, out.ctypes.data, rows, K)
    want = mm_f32_q8_ref(W, packed, rows, K)
    if not np.array_equal(out.view(np.uint32), want.view(np.uint32)):
        bad = np.flatnonzero(out.view(np.uint32) != want.view(np.uint32))[:4]
        raise AssertionError(f"matmul_f32_q8_0 rows={rows} K={K}: {bad} {out[bad]} vs {want[bad]}")
    print(f"PASS matmul_f32_q8_0 rows={rows} K={K}: bit-exact")


def main():
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(prefix="q4exp-kq-") as temp:
        lib = Lib(pathlib.Path(temp))
        for nb in (1, 3, 8):
            check_deq(lib, rng, 12, nb)
            check_deq(lib, rng, 13, nb)
        for rows, K in ((1, 256), (3, 1024), (4, 2048)):
            check_mm(lib, rng, rows, K)
        print("PASS all qwen4 GGML K-quant dequant + unified dot bit-exact")


if __name__ == "__main__":
    main()
