#!/usr/bin/env python3
"""Harness for q4exp_model.S: q4idx loader, dequant dispatcher, projection."""
import ctypes
import mmap
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import qwen4_quants as qq  # noqa: E402

SHIM = """
extern int q4_init(const void*, const void*, const void*) __asm__("q4_init");
extern const void *q4_tensor(unsigned long role, unsigned long layer) __asm__("q4_tensor");
extern unsigned long q4_tensor_dtype(unsigned long role, unsigned long layer) __asm__("q4_tensor_dtype");
extern unsigned long q4_row_bytes(unsigned long dtype, unsigned long K) __asm__("q4_row_bytes");
extern void q4_dequant_row(unsigned long dtype, const void*, float*, unsigned long) __asm__("q4_dequant_row");
extern void q4_proj_q8(const void*, const void*, float*, unsigned long, unsigned long, unsigned long, float*) __asm__("q4_proj_q8");
extern void quantize_x_q8_0(const float*, void*, unsigned long) __asm__("quantize_x_q8_0");
int t_init(const void*a,const void*b,const void*c){return q4_init(a,b,c);}
const void*t_tensor(unsigned long r,unsigned long l){return q4_tensor(r,l);}
unsigned long t_dtype(unsigned long r,unsigned long l){return q4_tensor_dtype(r,l);}
unsigned long t_rowb(unsigned long d,unsigned long K){return q4_row_bytes(d,K);}
void t_deq(unsigned long d,const void*w,float*o,unsigned long K){q4_dequant_row(d,w,o,K);}
void t_proj(const void*W,const void*x,float*o,unsigned long rows,unsigned long K,unsigned long d,float*t){q4_proj_q8(W,x,o,rows,K,d,t);}
void t_quant(const float*x,void*o,unsigned long K){quantize_x_q8_0(x,o,K);}
"""


class Lib:
    def __init__(self, tmp):
        for src, obj in (("q4exp_model.S", "model.o"), ("q4exp.S", "q4exp.o"),
                         ("../../shared/arm64/math.S", "math.o"),
                         ("../../shared/arm64/matmul.S", "matmul.o"),
                         ("attention.S", "attention.o")):
            subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                            "-x", "assembler", "-c", os.path.join(HERE, src),
                            "-o", str(tmp / obj)], check=True)
        shim = tmp / "shim.c"
        shim.write_text(SHIM)
        dylib = tmp / "libq4exp_model.dylib"
        subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", "-o", str(dylib),
                        *[str(tmp / o) for o in ("model.o", "q4exp.o", "math.o", "matmul.o", "attention.o")],
                        str(shim), "-lSystem"], check=True)
        self.lib = ctypes.CDLL(str(dylib))
        self.lib.t_init.argtypes = [ctypes.c_void_p] * 3
        self.lib.t_init.restype = ctypes.c_int
        self.lib.t_tensor.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.t_tensor.restype = ctypes.c_void_p
        self.lib.t_dtype.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.t_dtype.restype = ctypes.c_uint64
        self.lib.t_rowb.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.t_rowb.restype = ctypes.c_uint64
        self.lib.t_deq.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        self.lib.t_proj.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_void_p] + [ctypes.c_uint64] * 3 + [ctypes.c_void_p]
        self.lib.t_quant.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_uint64]


def mmap_file(path):
    f = open(path, "rb")
    return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), f


def main():
    base = os.path.join(ROOT, "models", "qwen4-35b-a3b", "UD-IQ1_S")
    idx_path = os.path.join(base, "qwen4.q4idx")
    main_path = os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf")
    ple_path = os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf")
    idx, fi = mmap_file(idx_path)
    f0, fm = mmap_file(main_path)
    f1, fp = mmap_file(ple_path)
    idx_addr = np.frombuffer(idx, dtype=np.uint8).ctypes.data
    f0_addr = np.frombuffer(f0, dtype=np.uint8).ctypes.data
    f1_addr = np.frombuffer(f1, dtype=np.uint8).ctypes.data
    with tempfile.TemporaryDirectory(prefix="q4exp-model-") as temp:
        lib = Lib(pathlib.Path(temp))
        assert lib.lib.t_init(idx_addr, f0_addr, f1_addr) == 0, "q4_init failed"
        print("PASS q4_init")
        nt = struct.unpack_from("<I", idx, 8)[0]
        # verify every entry's pointer and dtype
        checked = 0
        for i in range(nt):
            role, layer, dtype, ndims = struct.unpack_from("<IIII", idx, 512 + i * 64)
            dims = struct.unpack_from("<4Q", idx, 512 + i * 64 + 16)
            file_id, _, off = struct.unpack_from("<IIQ", idx, 512 + i * 64 + 48)
            want = (f1_addr if file_id else f0_addr) + off
            L = -1 if layer == 0xFFFFFFFF else layer
            got = lib.lib.t_tensor(role, L)
            gd = lib.lib.t_dtype(role, L)
            assert got == want, (i, role, layer, hex(got), hex(want))
            assert gd == dtype, (i, role, layer, gd, dtype)
            K = dims[0]
            rb = lib.lib.t_rowb(dtype, K)
            bv, bb = qq.BLOCK_VALS[dtype], qq.BLOCK_BYTES[dtype]
            assert rb == (K // bv) * bb, (dtype, K, rb)
            checked += 1
        print(f"PASS q4_tensor / q4_tensor_dtype / q4_row_bytes for {checked} tensors")

        # dequant_row dispatch on one row of every quantized dtype
        seen = set()
        for i in range(nt):
            role, layer, dtype, ndims = struct.unpack_from("<IIII", idx, 512 + i * 64)
            dims = struct.unpack_from("<4Q", idx, 512 + i * 64 + 16)
            L = -1 if layer == 0xFFFFFFFF else layer
            if dtype in seen or dtype == 0 or layer != 0:
                continue
            seen.add(dtype)
            K = dims[0]
            if K > 2048:
                continue
            W = lib.lib.t_tensor(role, L)
            got = np.zeros(K, np.float32)
            lib.lib.t_deq(dtype, W, got.ctypes.data, K)
            raw = (f1 if struct.unpack_from("<I", idx, 512 + i * 64 + 48)[0] else f0)[
                struct.unpack_from("<Q", idx, 512 + i * 64 + 56)[0]:
                struct.unpack_from("<Q", idx, 512 + i * 64 + 56)[0] + (K // qq.BLOCK_VALS[dtype]) * qq.BLOCK_BYTES[dtype]]
            want = qq.dequant_row(raw, dtype, K).astype(np.float32)
            assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), (
                f"dequant dtype={dtype} role={role} layer={layer}: "
                f"{got[:4]} vs {want[:4]}")
            print(f"PASS q4_dequant_row dtype={dtype}: bit-exact ({K} vals)")

        # projection dispatcher on real weight rows (Q8_0 and IQ1_S)
        _fmaf = ctypes.CDLL("/usr/lib/libSystem.B.dylib").fmaf
        _fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
        _fmaf.restype = ctypes.c_float
        def fma32(a, b, c):
            return np.float32(_fmaf(float(a), float(b), float(c)))
        rng = np.random.default_rng(7)
        for role, rows, K, dtype in ((21, 8, 8192, 8), (12, 3, 2048, 19)):
            W = lib.lib.t_tensor(role, 0)
            rb = lib.lib.t_rowb(dtype, K)
            x = rng.normal(0, 0.5, K).astype(np.float32)
            xs = np.maximum(np.abs(x).reshape(-1, 32).max(axis=1) / 127.0, 1e-8).astype(np.float32)
            codes = np.clip(np.rint(x.reshape(-1, 32) / xs[:, None]), -127, 127).astype(np.int8)
            packed = np.concatenate([codes.ravel().view(np.uint8), xs.view(np.uint8)]).copy()
            out = np.zeros(rows, np.float32)
            tmp = np.zeros(K, np.float32)
            lib.lib.t_proj(W, packed.ctypes.data, out.ctypes.data, rows, K, dtype, tmp.ctypes.data)
            q8 = codes.ravel().astype(np.int32)
            want = np.zeros(rows, np.float32)
            start = W - f0_addr
            for r in range(rows):
                raw = f0[start + r * rb: start + (r + 1) * rb]
                if dtype == 8:
                    F = np.float32(0.0)
                    for b in range(K // 32):
                        d = np.frombuffer(raw[34 * b: 34 * b + 2], dtype="<f2")[0]
                        T = int(np.dot(np.frombuffer(raw[34 * b + 2: 34 * b + 34], dtype=np.int8).astype(np.int64),
                                       q8[32 * b: 32 * b + 32]))
                        F = fma32(np.float32(T), np.float32(np.float32(d) * xs[b]), F)
                    want[r] = F
                else:
                    Wf = qq.dequant_row(raw, dtype, K).astype(np.float32)
                    F = np.float32(0.0)
                    for b in range(K // 32):
                        T = np.float32(0.0)
                        for k in range(32):
                            T = fma32(Wf[32 * b + k], np.float32(q8[32 * b + k]), T)
                        F = fma32(T, xs[b], F)
                    want[r] = F
            assert np.array_equal(out.view(np.uint32), want.view(np.uint32)), (
                f"q4_proj_q8 role={role} dtype={dtype}: {out[:4]} vs {want[:4]}")
            print(f"PASS q4_proj_q8 role={role} dtype={dtype} rows={rows} K={K}: bit-exact")
        print("PASS q4exp_model loader + dispatcher + projection")


if __name__ == "__main__":
    main()
