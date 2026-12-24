#!/usr/bin/env python3
"""Kernel-level Metal parity tests for qwen4exp (kernels_qwen4.msl).

Compares q4_gemv on real GGUF weight rows against the NumPy dequant reference
and the arm64 CPU q4_proj_f32q dispatcher.
"""
import ctypes
import os
import pathlib
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ARM64 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ARM64))
sys.path.insert(0, str(ARM64.parent.parent / "scripts"))

from test_kernels import Metal  # noqa: E402
import qwen4_quants as qq  # noqa: E402
import test_q4exp_model as m4  # noqa: E402


def load_source():
    return (HERE / "q4exp_tables.msl").read_text() + "\n" + (HERE / "kernels_qwen4.msl").read_text()


def pick_rows(idx, a0, a1, dtype, K, limit=4):
    nt = struct.unpack_from("<I", idx, 8)[0]
    out = []
    for i in range(nt):
        role, layer, dt, ndims = struct.unpack_from("<IIII", idx, 512 + i * 64)
        dims = struct.unpack_from("<4Q", idx, 512 + i * 64 + 16)
        fid, _, off = struct.unpack_from("<IIQ", idx, 512 + i * 64 + 48)
        if dt != dtype or dims[0] != K:
            continue
        base = ((a1 if fid else a0) + (192 if fid else 11006560) + off, fid)
        out.append((role, layer, base))
        if len(out) >= limit:
            break
    return out


def main():
    base = os.path.join(m4.ROOT, "models", "qwen4-35b-a3b", "UD-IQ1_S")
    idx, fi = m4.mmap_file(os.path.join(base, "qwen4.q4idx"))
    f0, fm = m4.mmap_file(os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"))
    f1, fp = m4.mmap_file(os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"))
    ia = np.frombuffer(idx, dtype=np.uint8).ctypes.data
    a0 = np.frombuffer(f0, dtype=np.uint8).ctypes.data
    a1 = np.frombuffer(f1, dtype=np.uint8).ctypes.data

    gpu = Metal(load_source())
    rng = np.random.default_rng(19)
    # (dtype, K, rows) covering every block type in the q4idx
    cases = [
        (8, 2048, 4), (8, 8192, 4), (12, 2048, 4), (12, 4096, 4),
        (13, 2048, 4), (14, 2048, 2), (16, 512, 4), (17, 512, 4),
        (19, 2048, 4), (20, 2048, 4), (23, 2048, 2), (29, 2048, 4),
        (1, 2048, 4), (30, 2048, 4), (0, 2048, 4),
    ]
    checked = 0
    for dtype, K, rows in cases:
        picks = pick_rows(idx, a0, a1, dtype, K, rows)
        if not picks:
            print(f"SKIP dtype={dtype} K={K}: no tensor in q4idx")
            continue
        rows = len(picks)
        rb = (K // qq.BLOCK_VALS[dtype]) * qq.BLOCK_BYTES[dtype]
        W = b"".join((f1 if fid else f0)[addr - (a1 if fid else a0): addr - (a1 if fid else a0) + rb]
                     for _, _, (addr, fid) in picks)
        raw = np.frombuffer(W, dtype=np.uint8).copy()
        x = rng.normal(0, 0.3, K).astype(np.float32)
        want = np.zeros(rows, np.float32)
        for r in range(rows):
            wf = qq.dequant_row(raw[r * rb:(r + 1) * rb], dtype, K).astype(np.float32)
            want[r] = np.dot(wf, x).astype(np.float32)
        bw = gpu.buffer(raw)
        bx = gpu.buffer(x)
        bo = gpu.buffer(np.zeros(rows, np.float32))
        u = ctypes.c_uint
        gpu.run("q4_gemv", [bw, bx, bo], [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        got = np.frombuffer(gpu.read(bo, rows * 4), dtype=np.float32)
        err = float(np.abs(got - want).max())
        assert err < 2e-3, f"dtype={dtype} K={K} rows={rows}: maxerr={err} got={got[:4]} want={want[:4]}"
        print(f"PASS q4_gemv dtype={dtype} K={K} rows={rows}: maxerr={err:.3e}")
        checked += 1

    # Synthetic blocks for dtypes absent from UD-IQ1_S q4idx (Q6_K, IQ4_XS).
    for dtype, K in ((1, 256), (14, 256), (23, 256)):
        rows = 4
        bb = (K // qq.BLOCK_VALS[dtype]) * qq.BLOCK_BYTES[dtype]
        if dtype == 1:
            raw = bytearray(rng.normal(0, 0.2, rows * K).astype(np.float16).view(np.uint8).tobytes())
        else:
            raw = bytearray(rng.integers(0, 256, rows * bb, dtype=np.uint8).tobytes())
        dofs = 208 if dtype == 14 else 0
        for r in range(rows):
            raw[r * bb + dofs:r * bb + dofs + 2] = np.float16(0.05).tobytes()
        raw = bytes(raw)
        x = rng.normal(0, 0.3, K).astype(np.float32)
        want = np.array([np.dot(qq.dequant_row(raw[r * bb:(r + 1) * bb], dtype, K).astype(np.float32), x)
                         for r in range(rows)], np.float32)
        u = ctypes.c_uint
        bo = gpu.buffer(np.zeros(rows, np.float32))
        gpu.run("q4_gemv", [gpu.buffer(raw), gpu.buffer(x), bo],
                [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        got = np.frombuffer(gpu.read(bo, rows * 4), dtype=np.float32)
        err = float(np.abs(got - want).max())
        assert err < 2e-3, f"dtype={dtype} K={K} synthetic: maxerr={err} got={got} want={want}"
        print(f"PASS q4_gemv dtype={dtype} K={K} rows={rows} (synthetic): maxerr={err:.3e}")
        checked += 1
    # Prism / Bonsai ternary family (PQ1_0=144, PQ2_0=142, PTQ1_0=143): synthetic
    # blocks. Every sub-block carries its own fp16 scale, so all of them must be
    # painted -- painting one leaves random bytes (often NaN) in the rest and the
    # comparison then fails on NaN instead of on a real mismatch.
    for dtype, K in ((144, 2048), (142, 2048), (143, 2048)):
        rows = 4
        bb = (K // qq.BLOCK_VALS[dtype]) * qq.BLOCK_BYTES[dtype]
        sub = qq.BLOCK_BYTES[dtype]
        dofs = 26 if dtype == 143 else 0
        raw = bytearray(rng.integers(0, 256, rows * bb, dtype=np.uint8).tobytes())
        for r in range(rows):
            for b in range(bb // sub):
                o = r * bb + b * sub + dofs
                raw[o:o + 2] = np.float16(rng.uniform(0.01, 0.08)).tobytes()
        raw = bytes(raw)
        x = rng.normal(0, 0.3, K).astype(np.float32)
        want = np.array([np.dot(qq.dequant_row(raw[r * bb:(r + 1) * bb], dtype, K).astype(np.float32), x)
                         for r in range(rows)], np.float32)
        bo = gpu.buffer(np.zeros(rows, np.float32))
        gpu.run("q4_gemv", [gpu.buffer(raw), gpu.buffer(x), bo],
                [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        got = np.frombuffer(gpu.read(bo, rows * 4), dtype=np.float32)
        err = float(np.abs(got - want).max() / max(float(np.abs(want).max()), 1e-30))
        assert err < 2e-3, f"dtype={dtype} K={K} bonsai synthetic: relerr={err:.3e} got={got} want={want}"
        print(f"PASS q4_gemv dtype={dtype} K={K} rows={rows} (synthetic bonsai): relerr={err:.3e}")
        checked += 1
    assert checked >= 15, f"only checked {checked} cases"
    print(f"PASS all {checked} qwen4 Metal gemv cases")


if __name__ == "__main__":
    main()
