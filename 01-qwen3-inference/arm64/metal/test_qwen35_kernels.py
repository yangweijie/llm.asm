#!/usr/bin/env python3
"""Kernel-level Metal parity tests for the qwen35-specific MSL kernels."""
import ctypes
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from test_kernels import Metal  # noqa: E402
import qwen35_hadamard as qh  # noqa: E402


def load_source():
    return "\n".join(
        (HERE / name).read_text()
        for name in ("q4exp_tables.msl", "kptq1_table.msl", "kernels_qwen4.msl", "kernels_qwen35.msl")
    )


def run_fwht(gpu, x, signs, inverse=0, perm=0):
    n = len(x)
    assert n % 512 == 0
    out = gpu.buffer(np.zeros(n, np.float32))
    gpu.run(
        "q35_fwht_sign",
        [gpu.buffer(x.astype(np.float32)), gpu.buffer(signs.astype(np.float32)), out],
        [ctypes.c_uint(n), ctypes.c_uint(inverse), ctypes.c_uint(perm)],
        (n // 512, 1, 1),
        (256, 1, 1),
    )
    return np.frombuffer(gpu.read(out, n * 4), dtype=np.float32).copy()


def main():
    gpu = Metal(load_source())
    rng = np.random.default_rng(35)
    signs, _ = qh.load_signs(qh.DEFAULT_GGUF)
    checked = 0

    for width in (2560, 4096, 9216):
        x = rng.normal(0, 0.3, width).astype(np.float32)
        s = signs[width]
        got = run_fwht(gpu, x, s)
        want = qh.FWD_K(x, width, signs)
        err = float(np.max(np.abs(got - want)))
        print(f"FWD_{width}: maxerr={err:.3e}")
        assert err < 2e-5, (width, err)
        checked += 1

    e = rng.normal(0, 0.3, 2560).astype(np.float32)
    got = run_fwht(gpu, e, signs[2560], inverse=1)
    want = qh.INV_2560(e, signs)
    err = float(np.max(np.abs(got - want)))
    print(f"INV_2560: maxerr={err:.3e}")
    assert err < 2e-5, err
    checked += 1

    u = rng.normal(0, 0.3, 4096).astype(np.float32)
    got = run_fwht(gpu, u, signs[4096], perm=1)
    want = qh.FWD_K(qh.PERM_GDN(u), 4096, signs)
    err = float(np.max(np.abs(got - want)))
    print(f"PERM_GDN+FWD_4096: maxerr={err:.3e}")
    assert err < 2e-5, err
    checked += 1

    # q35_gdn_norm_gate: 32 heads x 128 values, RMS x w x silu(z)
    heads, n = 32, 128
    x = rng.normal(0, 0.5, heads * n).astype(np.float32)
    w = rng.normal(1, 0.3, n).astype(np.float32)
    z = rng.normal(0, 0.5, heads * n).astype(np.float32)
    out = gpu.buffer(np.zeros(heads * n, np.float32))
    gpu.run(
        "q35_gdn_norm_gate",
        [gpu.buffer(x), gpu.buffer(w), out, gpu.buffer(z)],
        [ctypes.c_uint(n), ctypes.c_float(1e-6)],
        (heads, 1, 1),
        (32, 1, 1),
    )
    got = np.frombuffer(gpu.read(out, heads * n * 4), dtype=np.float32).reshape(heads, n)
    xr = x.reshape(heads, n)
    zr = z.reshape(heads, n)
    inv = 1.0 / np.sqrt(np.mean(xr * xr, axis=-1, keepdims=True) + 1e-6)
    want = (xr * inv * w) * (zr / (1.0 + np.exp(-zr)))
    err = float(np.max(np.abs(got - want)))
    print(f"q35_gdn_norm_gate: maxerr={err:.3e}")
    assert err < 2e-5, err
    checked += 1

    print(f"PASS {checked} qwen35 Metal kernel cases")


if __name__ == "__main__":
    main()
