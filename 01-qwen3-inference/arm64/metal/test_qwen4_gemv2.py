#!/usr/bin/env python3
"""Bit-exactness tests for the two-token (MTP verify) Metal kernels.

Each 2-token kernel must reproduce the two single-token kernels bit for bit:
q4_gemv2, q4_gemv2_idx, q4_rmsnorm_shared2, q4_silu_mul2, q4_saxpy_idx2.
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
from test_qwen4_kernels import load_source, pick_rows  # noqa: E402
import qwen4_quants as qq  # noqa: E402
import test_q4exp_model as m4  # noqa: E402


def bits(a):
    return np.asarray(a, np.float32).view(np.uint32)


def main():
    base = os.path.join(m4.ROOT, "models", "qwen4-35b-a3b", "UD-IQ1_S")
    idx, fi = m4.mmap_file(os.path.join(base, "qwen4.q4idx"))
    f0, fm = m4.mmap_file(os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"))
    f1, fp = m4.mmap_file(os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"))
    a0 = np.frombuffer(f0, dtype=np.uint8).ctypes.data
    a1 = np.frombuffer(f1, dtype=np.uint8).ctypes.data
    gpu = Metal(load_source())
    rng = np.random.default_rng(23)
    u = ctypes.c_uint

    # q4_gemv2 vs two q4_gemv calls, every dtype present in the q4idx
    cases = [(8, 2048), (12, 2048), (12, 4096), (13, 2048), (14, 2048),
             (16, 512), (17, 512), (19, 2048), (20, 2048), (23, 2048),
             (29, 2048), (1, 2048), (30, 2048), (0, 2048)]
    checked = 0
    for dtype, K in cases:
        picks = pick_rows(idx, a0, a1, dtype, K, 4)
        if not picks:
            print(f"SKIP dtype={dtype} K={K}: no tensor in q4idx")
            continue
        rows = len(picks)
        rb = {8: (K // 32) * 34, 12: (K // 256) * 144, 13: (K // 256) * 176,
              14: (K // 256) * 210, 16: (K // 256) * 66, 17: (K // 256) * 74,
              19: (K // 256) * 50, 20: (K // 32) * 18, 23: (K // 256) * 136,
              29: (K // 256) * 56, 0: K * 4, 1: K * 2, 30: K * 2}[dtype]
        W = b"".join((f1 if fid else f0)[addr - (a1 if fid else a0): addr - (a1 if fid else a0) + rb]
                     for _, _, (addr, fid) in picks)
        bw = gpu.buffer(np.frombuffer(W, np.uint8).copy())
        x0 = rng.normal(0, 0.3, K).astype(np.float32)
        x1 = rng.normal(0, 0.3, K).astype(np.float32)
        bx0, bx1 = gpu.buffer(x0), gpu.buffer(x1)
        want0 = gpu.buffer(np.zeros(rows, np.float32))
        want1 = gpu.buffer(np.zeros(rows, np.float32))
        gpu.run("q4_gemv", [bw, bx0, want0], [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        gpu.run("q4_gemv", [bw, bx1, want1], [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        got0 = gpu.buffer(np.zeros(rows, np.float32))
        got1 = gpu.buffer(np.zeros(rows, np.float32))
        gpu.run("q4_gemv2", [bw, bx0, bx1, got0, got1],
                [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        w0 = np.frombuffer(gpu.read(want0, rows * 4), np.float32)
        w1 = np.frombuffer(gpu.read(want1, rows * 4), np.float32)
        g0 = np.frombuffer(gpu.read(got0, rows * 4), np.float32)
        g1 = np.frombuffer(gpu.read(got1, rows * 4), np.float32)
        assert np.array_equal(bits(g0), bits(w0)) and np.array_equal(bits(g1), bits(w1)), (
            f"q4_gemv2 dtype={dtype} K={K} not bit-exact: {g0[:2]} vs {w0[:2]} / {g1[:2]} vs {w1[:2]}")
        print(f"PASS q4_gemv2 dtype={dtype} K={K} rows={rows}: bit-exact")
        checked += 1
    assert checked >= 11

    # synthetic F16 / Q6_K / IQ4_XS blocks (not present in the UD-IQ1_S q4idx)
    for dtype, K in ((1, 256), (14, 256), (23, 256)):
        rows = 4
        vals, blk = qq.BLOCK_VALS[dtype], qq.BLOCK_BYTES[dtype]
        bb = (K // vals) * blk
        if dtype == 1:
            raw = bytearray(rng.normal(0, 0.2, rows * K).astype(np.float16).view(np.uint8).tobytes())
        else:
            raw = bytearray(rng.integers(0, 256, rows * bb, dtype=np.uint8).tobytes())
        dofs = 208 if dtype == 14 else 0
        for r in range(4):
            raw[r * bb + dofs:r * bb + dofs + 2] = np.float16(0.05).tobytes()
        raw = bytes(raw)
        bw = gpu.buffer(raw)
        x0 = rng.normal(0, 0.3, K).astype(np.float32)
        x1 = rng.normal(0, 0.3, K).astype(np.float32)
        bx0, bx1 = gpu.buffer(x0), gpu.buffer(x1)
        w0b = gpu.buffer(np.zeros(rows, np.float32))
        w1b = gpu.buffer(np.zeros(rows, np.float32))
        gpu.run("q4_gemv", [bw, bx0, w0b], [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        gpu.run("q4_gemv", [bw, bx1, w1b], [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        g0b = gpu.buffer(np.zeros(rows, np.float32))
        g1b = gpu.buffer(np.zeros(rows, np.float32))
        gpu.run("q4_gemv2", [bw, bx0, bx1, g0b, g1b],
                [u(rows), u(K), u(dtype), u(0)], [rows, 1, 1], [1, 1, 1])
        assert np.array_equal(bits(np.frombuffer(gpu.read(g0b, rows * 4), np.float32)),
                              bits(np.frombuffer(gpu.read(w0b, rows * 4), np.float32)))
        assert np.array_equal(bits(np.frombuffer(gpu.read(g1b, rows * 4), np.float32)),
                              bits(np.frombuffer(gpu.read(w1b, rows * 4), np.float32)))
        print(f"PASS q4_gemv2 dtype={dtype} K={K} (synthetic): bit-exact")

    # q4_gemv2_idx vs two q4_gemv_idx calls (2 experts x 4 rows)
    dtype, K, rpi, neigh = 19, 2048, 512, 2
    rb = (K // 256) * 50
    rows = 16
    raw = bytearray(rng.integers(0, 256, neigh * rpi * rb, dtype=np.uint8).tobytes())
    # set finite scales (f16 0.05) at every IQ1_S block start
    for i in range(neigh * rpi * (K // 256)):
        raw[i * rb:i * rb + 2] = np.float16(0.05).tobytes()
    bw = gpu.buffer(raw)
    sel0 = gpu.buffer(np.array([0, 1, 0, 1, 0, 1, 0, 1], np.uint32))
    sel1 = gpu.buffer(np.array([1, 0, 1, 0, 1, 0, 1, 0], np.uint32))
    x0 = rng.normal(0, 0.3, K).astype(np.float32)
    x1 = rng.normal(0, 0.3, K).astype(np.float32)
    bx0, bx1 = gpu.buffer(x0), gpu.buffer(x1)
    k = 3
    want0 = gpu.buffer(np.zeros(rpi, np.float32))
    want1 = gpu.buffer(np.zeros(rpi, np.float32))
    gpu.run("q4_gemv_idx", [bw, bx0, want0, sel0],
            [u(rpi), u(K), u(dtype), u(k), u(rpi)], [rpi, 1, 1], [1, 1, 1])
    gpu.run("q4_gemv_idx", [bw, bx1, want1, sel1],
            [u(rpi), u(K), u(dtype), u(k), u(rpi)], [rpi, 1, 1], [1, 1, 1])
    got0 = gpu.buffer(np.zeros(rpi, np.float32))
    got1 = gpu.buffer(np.zeros(rpi, np.float32))
    gpu.run("q4_gemv2_idx", [bw, bx0, bx1, got0, got1, sel0, sel1],
            [u(rpi), u(K), u(dtype), u(k), u(rpi)], [rpi, 1, 1], [1, 1, 1])
    w0 = np.frombuffer(gpu.read(want0, rpi * 4), np.float32)
    w1 = np.frombuffer(gpu.read(want1, rpi * 4), np.float32)
    g0 = np.frombuffer(gpu.read(got0, rpi * 4), np.float32)
    g1 = np.frombuffer(gpu.read(got1, rpi * 4), np.float32)
    assert np.array_equal(bits(g0), bits(w0)) and np.array_equal(bits(g1), bits(w1)), "q4_gemv2_idx not bit-exact"
    print("PASS q4_gemv2_idx: bit-exact")

    # q4_rmsnorm_shared2
    n, nh = 256, 4
    x0 = rng.normal(0, 0.5, (nh, n)).astype(np.float32)
    x1 = rng.normal(0, 0.5, (nh, n)).astype(np.float32)
    w = rng.normal(1, 0.1, n).astype(np.float32)
    bx0, bx1, bwp = gpu.buffer(x0.reshape(-1)), gpu.buffer(x1.reshape(-1)), gpu.buffer(w)
    o0 = gpu.buffer(np.zeros(nh * n, np.float32))
    o1 = gpu.buffer(np.zeros(nh * n, np.float32))
    eps = 1e-6
    gpu.run("q4_rmsnorm_shared2", [bx0, bx1, bwp, o0, o1],
            [u(n), ctypes.c_float(eps)], [nh, 1, 1], [1, 1, 1])
    g0 = np.frombuffer(gpu.read(o0, nh * n * 4), np.float32)
    g1 = np.frombuffer(gpu.read(o1, nh * n * 4), np.float32)
    s0 = gpu.buffer(np.zeros(nh * n, np.float32))
    s1 = gpu.buffer(np.zeros(nh * n, np.float32))
    gpu.run("q4_rmsnorm_shared", [bx0, bwp, s0], [u(n), ctypes.c_float(eps)], [nh, 1, 1], [1, 1, 1])
    gpu.run("q4_rmsnorm_shared", [bx1, bwp, s1], [u(n), ctypes.c_float(eps)], [nh, 1, 1], [1, 1, 1])
    assert np.array_equal(bits(g0), bits(np.frombuffer(gpu.read(s0, nh * n * 4), np.float32)))
    assert np.array_equal(bits(g1), bits(np.frombuffer(gpu.read(s1, nh * n * 4), np.float32)))
    print("PASS q4_rmsnorm_shared2: bit-exact")

    # q4_silu_mul2
    a0 = rng.normal(0, 1, 64).astype(np.float32)
    b0 = rng.normal(0, 1, 64).astype(np.float32)
    a1 = rng.normal(0, 1, 64).astype(np.float32)
    b1 = rng.normal(0, 1, 64).astype(np.float32)
    o0 = gpu.buffer(np.zeros(64, np.float32))
    o1 = gpu.buffer(np.zeros(64, np.float32))
    gpu.run("q4_silu_mul2", [gpu.buffer(a0), gpu.buffer(b0), o0,
                             gpu.buffer(a1), gpu.buffer(b1), o1],
            [u(64)], [64, 1, 1], [1, 1, 1])
    got0 = np.frombuffer(gpu.read(o0, 256), np.float32)
    got1 = np.frombuffer(gpu.read(o1, 256), np.float32)
    s0 = gpu.buffer(np.zeros(64, np.float32)); s1 = gpu.buffer(np.zeros(64, np.float32))
    gpu.run("q4_silu_mul", [gpu.buffer(a0), gpu.buffer(b0), s0], [u(64)], [64, 1, 1], [1, 1, 1])
    gpu.run("q4_silu_mul", [gpu.buffer(a1), gpu.buffer(b1), s1], [u(64)], [64, 1, 1], [1, 1, 1])
    assert np.array_equal(bits(got0), bits(np.frombuffer(gpu.read(s0, 256), np.float32)))
    assert np.array_equal(bits(got1), bits(np.frombuffer(gpu.read(s1, 256), np.float32)))
    print("PASS q4_silu_mul2: bit-exact")

    # q4_saxpy_idx2
    y0 = rng.normal(0, 1, 64).astype(np.float32)
    y1 = rng.normal(0, 1, 64).astype(np.float32)
    xx0 = rng.normal(0, 1, 64).astype(np.float32)
    xx1 = rng.normal(0, 1, 64).astype(np.float32)
    ww0 = gpu.buffer(np.array([0.5, 0.25], np.float32))
    ww1 = gpu.buffer(np.array([0.75, 0.125], np.float32))
    by0, by1 = gpu.buffer(y0), gpu.buffer(y1)
    bx0, bx1 = gpu.buffer(xx0), gpu.buffer(xx1)
    gpu.run("q4_saxpy_idx2", [by0, bx0, ww0, by1, bx1, ww1], [u(64), u(1)], [64, 1, 1], [1, 1, 1])
    got0 = np.frombuffer(gpu.read(by0, 256), np.float32)
    got1 = np.frombuffer(gpu.read(by1, 256), np.float32)
    w0o = gpu.buffer(y0.copy())
    w1o = gpu.buffer(y1.copy())
    gpu.run("q4_saxpy_idx", [w0o, bx0, ww0], [u(64), u(1)], [64, 1, 1], [1, 1, 1])
    gpu.run("q4_saxpy_idx", [w1o, bx1, ww1], [u(64), u(1)], [64, 1, 1], [1, 1, 1])
    assert np.array_equal(bits(got0), bits(np.frombuffer(gpu.read(w0o, 256), np.float32)))
    assert np.array_equal(bits(got1), bits(np.frombuffer(gpu.read(w1o, 256), np.float32)))
    print("PASS q4_saxpy_idx2: bit-exact")

    # batched MoE expert kernels (all 8 experts in one dispatch) vs per-expert loop
    topk, rows, K, rp_g, rp_d = 8, 512, 2048, 512, 2048
    nexp = 16
    dtype = 19  # IQ1_S
    rb_g = (K // 256) * 50
    rb_d = (512 // 256) * 50
    raw_g = bytearray(rng.integers(0, 256, nexp * rp_g * rb_g, dtype=np.uint8).tobytes())
    for i in range(nexp * rp_g * (K // 256)):
        raw_g[i * rb_g:i * rb_g + 2] = np.float16(0.05).tobytes()
    raw_d = bytearray(rng.integers(0, 256, nexp * rp_d * rb_d, dtype=np.uint8).tobytes())
    for i in range(nexp * rp_d * (512 // 256)):
        raw_d[i * rb_d:i * rb_d + 2] = np.float16(0.05).tobytes()
    bWg, bWu, bWd = gpu.buffer(bytes(raw_g)), gpu.buffer(bytes(raw_g)), gpu.buffer(bytes(raw_d))
    x = rng.normal(0, 0.3, K).astype(np.float32)
    bx = gpu.buffer(x)
    sel = np.array([3, 0, 7, 1, 2, 5, 4, 6], np.uint32)
    wts = np.array([0.3, 0.2, 0.15, 0.1, 0.1, 0.05, 0.05, 0.05], np.float32)
    bsel, bw = gpu.buffer(sel), gpu.buffer(wts)

    # reference: 8 separate gemv_idx + silu_mul + 8 down + saxpy_idx
    gt = np.zeros((topk, rows), np.float32)
    up = np.zeros((topk, rows), np.float32)
    gu = np.zeros((topk, rows), np.float32)
    down = np.zeros((topk, rp_d), np.float32)
    o_ref = np.zeros(rp_d, np.float32)
    bot = gpu.buffer(o_ref.copy())
    bgt, bup = gpu.buffer(np.zeros(rows, np.float32)), gpu.buffer(np.zeros(rows, np.float32))
    bgu, bdown = gpu.buffer(np.zeros(rows, np.float32)), gpu.buffer(np.zeros(rp_d, np.float32))
    for k in range(topk):
        gpu.run("q4_gemv_idx", [bWg, bx, bgt, bsel],
                [u(rows), u(K), u(dtype), u(k), u(rp_g)], [rows, 1, 1], [1, 1, 1])
        gpu.run("q4_gemv_idx", [bWu, bx, bup, bsel],
                [u(rows), u(K), u(dtype), u(k), u(rp_g)], [rows, 1, 1], [1, 1, 1])
        gpu.run("q4_silu_mul", [bgt, bup, bgu], [u(rows)], [rows, 1, 1], [1, 1, 1])
        gpu.run("q4_gemv_idx", [bWd, bgu, bdown, bsel],
                [u(rp_d), u(rows), u(dtype), u(k), u(rp_d)], [rp_d, 1, 1], [1, 1, 1])
        gpu.run("q4_saxpy_idx", [bot, bdown, bw], [u(rp_d), u(k)], [rp_d, 1, 1], [1, 1, 1])
    o_ref = np.frombuffer(gpu.read(bot, rp_d * 4), np.float32)

    # batched: gu8 + silu_mul + down8 + combine8
    bgt8, bup8, bgu8 = (gpu.buffer(np.zeros(topk * rows, np.float32)) for _ in range(3))
    bdown8 = gpu.buffer(np.zeros(topk * rp_d, np.float32))
    bot2 = gpu.buffer(np.zeros(rp_d, np.float32))
    gpu.run("q4_moe_gu8", [bWg, bWu, bx, bgt8, bup8, bsel],
            [u(rows), u(K), u(dtype), u(dtype), u(topk), u(rp_g)], [topk * 2 * rows, 1, 1], [1, 1, 1])
    gpu.run("q4_silu_mul", [bgt8, bup8, bgu8], [u(topk * rows)], [topk * rows, 1, 1], [1, 1, 1])
    gpu.run("q4_moe_down8", [bWd, bgu8, bdown8, bsel],
            [u(rp_d), u(rows), u(dtype), u(topk), u(rp_d)], [topk * rp_d, 1, 1], [1, 1, 1])
    gpu.run("q4_moe_combine8", [bot2, bdown8, bw], [u(rp_d), u(topk)], [rp_d, 1, 1], [1, 1, 1])
    o_bat = np.frombuffer(gpu.read(bot2, rp_d * 4), np.float32)
    assert np.array_equal(bits(o_bat), bits(o_ref)), "q4_moe_*8 not bit-exact"
    print("PASS q4_moe_gu8/down8/combine8: bit-exact")
    print("PASS all qwen4 two-token kernel cases")


if __name__ == "__main__":
    main()
