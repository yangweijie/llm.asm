#!/usr/bin/env python3
"""Verify the ARM64 NEON PTQ1_0 GEMV kernel in q35_asm.S against the numpy reference.

Builds a small Mach-O dylib from q35_asm.S and compares real GGUF PTQ1_0 rows
against qwen35_ref.BonsaiWeights.ptq1_0_gemv / dequant_row_ptq1_0.
"""
import ctypes
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "metal"))
import qwen35_ref as ref  # noqa: E402


def build_lib():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="q35-asm-"))
    obj, dylib = tmp / "q35_asm.o", tmp / "q35_asm.dylib"
    subprocess.run(["xcrun", "clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                    "-c", str(HERE / "q35_asm.S"), "-o", str(obj)], check=True)
    subprocess.run(["xcrun", "clang", "-arch", "arm64", "-dynamiclib",
                    "-o", str(dylib), str(obj)], check=True)
    lib = ctypes.CDLL(str(dylib))
    fn = lib.q35_gemv_ptq1_0_asm
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_uint64, ctypes.c_uint64]
    fn.restype = None
    return fn


def main():
    fn = build_lib()
    rng = np.random.default_rng(35)
    weights = ref.BonsaiWeights()
    cases = [
        ("blk.0.ffn_gate.weight", 9216, 2560, 16),
        ("blk.0.ffn_down.weight", 2560, 9216, 16),
        ("blk.0.attn_qkv.weight", 8192, 2560, 16),
        ("token_embd.weight", 248320, 2560, 8),
    ]
    for name, rows, k, nrows in cases:
        info = weights.by_name[name]
        raw_all = weights.raw(name)
        rb = (k // 128) * 28
        raw = np.frombuffer(raw_all[:nrows * rb], dtype=np.uint8).copy()
        x = rng.normal(0, 0.3, k).astype(np.float32)
        out = np.zeros(nrows, dtype=np.float32)
        fn(raw.ctypes.data, x.ctypes.data, out.ctypes.data, nrows, k)
        want = np.array([weights.dequant_row(name, r) @ x for r in range(nrows)],
                        dtype=np.float32)
        d = np.abs(out - want)
        rel = float(np.linalg.norm(out - want) / np.linalg.norm(want))
        print(f"{name} [{rows},{k}] n={nrows}: max|Δ|={d.max():.3e} relerr={rel:.3e}")
        assert rel < 1e-5, (name, rel)
    print("PASS arm64 NEON PTQ1_0 GEMV")

    # Throughput probe on 256 rows of ffn_gate (2560-wide)
    name, k, nrows = "blk.0.ffn_gate.weight", 2560, 256
    rb = (k // 128) * 28
    raw = np.frombuffer(weights.raw(name)[:nrows * rb], dtype=np.uint8).copy()
    x = rng.normal(0, 0.3, k).astype(np.float32)
    out = np.zeros(nrows, dtype=np.float32)
    N = 50
    t0 = time.perf_counter()
    for _ in range(N):
        fn(raw.ctypes.data, x.ctypes.data, out.ctypes.data, nrows, k)
    ms = (time.perf_counter() - t0) * 1000 / N
    print(f"asm NEON {nrows}x{k}: {ms:.4f} ms -> {(nrows * rb) / 1e9 / (ms / 1000):.1f} GB/s")
    t0 = time.perf_counter()
    for _ in range(5):
        want = np.array([weights.dequant_row(name, r) @ x for r in range(nrows)], dtype=np.float32)
    nms = (time.perf_counter() - t0) * 1000 / 5
    print(f"numpy ref {nrows}x{k}: {nms:.4f} ms -> speedup {nms / ms:.2f}x")
    del raw, x, out, want
    # mmap released on process exit (raw views may still be exported)


if __name__ == "__main__":
    main()
