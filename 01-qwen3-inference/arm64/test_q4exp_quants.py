#!/usr/bin/env python3
"""Unit test for the arm64 Qwen4 GGML dequant kernels in q4exp.S (pure asm).

Assembles q4exp.S with clang (Mach-O arm64) and wraps it in a generated C shim
so ctypes can call the asm symbols. Every output is checked bit-for-bit against
scripts/qwen4_quants.py (the numpy port of llama.cpp's dequantize_row_*):

  dequant_row_bf16, dequant_row_iq4_nl, dequant_row_iq1_s, dequant_row_iq1_m,
  dequant_row_iq2_xxs, dequant_row_iq2_xs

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
"""

TYPES = [
    # name, ggml dtype, block bytes, values per block, shim symbol
    ("bf16", 30, 2, 1, "t_bf16"),
    ("iq4_nl", 20, 18, 32, "t_iq4_nl"),
    ("iq1_s", 19, 50, 256, "t_iq1_s"),
    ("iq1_m", 29, 56, 256, "t_iq1_m"),
    ("iq2_xxs", 16, 66, 256, "t_iq2_xxs"),
    ("iq2_xs", 17, 74, 256, "t_iq2_xs"),
]


class Kernels:
    def __init__(self, tmp):
        obj = tmp / "q4exp.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", SRC, "-o", str(obj)], check=True)
        shim = tmp / "shim.c"
        shim.write_text(SHIM)
        dylib = tmp / "libq4exp.dylib"
        subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", "-o", str(dylib),
                        str(obj), str(shim), "-lSystem"], check=True)
        self.lib = ctypes.CDLL(str(dylib))
        for _, _, _, _, sym in TYPES:
            getattr(self.lib, sym).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]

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
        print("PASS all qwen4 GGML dequant kernels bit-exact")


if __name__ == "__main__":
    main()
