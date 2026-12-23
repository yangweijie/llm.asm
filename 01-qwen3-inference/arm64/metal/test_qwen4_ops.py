#!/usr/bin/env python3
"""Parity tests for qwen4 Metal norm / activation / hyper-connection kernels."""
import ctypes
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_kernels import Metal  # noqa: E402
from test_qwen4_kernels import load_source  # noqa: E402


def sig(x):
    return (1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))).astype(np.float32)


def rms(x, w, eps):
    return ((x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w).astype(np.float32)


def check(name, got, want, tol=2e-5):
    err = float(np.abs(got - want).max())
    assert err < tol, f"{name}: maxerr={err}"
    print(f"PASS {name}: maxerr={err:.3e}")


def main():
    gpu = Metal(load_source())
    rng = np.random.default_rng(31)
    u = ctypes.c_uint
    fl = ctypes.c_float

    # vector activations
    x = rng.normal(0, 1.5, 257).astype(np.float32)
    out = gpu.buffer(np.zeros_like(x))
    for name, fn in (("q4_vec_silu", lambda a: a * sig(a)),
                     ("q4_vec_sigmoid", sig),
                     ("q4_vec_softplus", lambda a: np.where(a > 20, a, np.log1p(np.exp(np.minimum(a, 20)))))):
        gpu.run(name, [gpu.buffer(x), out], [u(x.size)], [x.size, 1, 1], [1, 1, 1])
        check(name, np.frombuffer(gpu.read(out, x.nbytes), np.float32), fn(x))

    # hc_scale4
    v = rng.normal(0, 2, 260).astype(np.float32)
    s = np.float32(0.25)
    bv = gpu.buffer(v.copy())
    gpu.run("q4_hc_scale4", [bv], [u(v.size), fl(s)], [v.size, 1, 1], [1, 1, 1])
    check("q4_hc_scale4", np.frombuffer(gpu.read(bv, v.nbytes), np.float32), v * s)

    # rmsnorm_f32 / hc_norm4
    D, hc, eps = 2048, 4, 1e-6
    res = rng.normal(0, 0.5, (hc, D)).astype(np.float32)
    w = rng.normal(1, 0.1, (hc, D)).astype(np.float32)
    xn = np.zeros_like(res)
    bxn = gpu.buffer(xn)
    gpu.run("q4_hc_norm4", [gpu.buffer(res), gpu.buffer(w), bxn],
            [u(D), fl(eps)], [hc, 1, 1], [1, 1, 1])
    xn[:] = np.frombuffer(gpu.read(bxn, xn.nbytes), np.float32).reshape(hc, D)
    check("q4_hc_norm4", xn, rms(res, w, eps))

    x1 = rng.normal(0, 1, (3, D)).astype(np.float32)
    w1 = rng.normal(1, 0.1, (3, D)).astype(np.float32)
    o1 = np.zeros_like(x1)
    bo1 = gpu.buffer(o1)
    gpu.run("q4_rmsnorm", [gpu.buffer(x1), gpu.buffer(w1), bo1],
            [u(D), fl(eps)], [3, 1, 1], [1, 1, 1])
    o1[:] = np.frombuffer(gpu.read(bo1, o1.nbytes), np.float32).reshape(3, D)
    check("q4_rmsnorm", o1, rms(x1, w1, eps))

    # hc_mix
    gate = rng.normal(0, 2, (hc, D)).astype(np.float32)
    mixed = np.zeros(D, np.float32)
    bmix = gpu.buffer(mixed)
    gpu.run("q4_hc_mix", [gpu.buffer(xn), gpu.buffer(gate), bmix],
            [u(D), u(hc)], [D, 1, 1], [1, 1, 1])
    mixed[:] = np.frombuffer(gpu.read(bmix, mixed.nbytes), np.float32)
    check("q4_hc_mix", mixed, (xn * sig(gate)).mean(axis=0))

    # hc_combine
    mo = rng.normal(0, 1, D).astype(np.float32)
    inj = rng.normal(0, 2, hc).astype(np.float32)
    rc = res.copy()
    bro = gpu.buffer(rc)
    gpu.run("q4_hc_combine", [bro, gpu.buffer(mo), gpu.buffer(inj)],
            [u(D), u(hc)], [hc * D, 1, 1], [1, 1, 1])
    want_c = rc + (2.0 * sig(inj))[:, None] * mo[None, :]
    check("q4_hc_combine", np.frombuffer(gpu.read(bro, rc.nbytes), np.float32).reshape(hc, D), want_c)

    # rope_partial
    nh, hd, rdim = 16, 256, 64
    q = rng.normal(0, 1, (nh, hd)).astype(np.float32)
    cos = np.cos(np.arange(rdim // 2, dtype=np.float32) * 0.01).astype(np.float32)
    sin = np.sin(np.arange(rdim // 2, dtype=np.float32) * 0.01).astype(np.float32)
    qref = q.copy()
    a, b = q[:, :rdim // 2], q[:, rdim // 2:rdim]
    qref[:, :rdim // 2] = a * cos - b * sin
    qref[:, rdim // 2:rdim] = a * sin + b * cos
    bq = gpu.buffer(q.copy())
    gpu.run("q4_rope_partial", [bq, gpu.buffer(cos), gpu.buffer(sin)],
            [u(nh), u(hd), u(rdim)], [nh * (rdim // 2), 1, 1], [1, 1, 1])
    check("q4_rope_partial", np.frombuffer(gpu.read(bq, q.nbytes), np.float32).reshape(nh, hd), qref)

    # l2norm_rows
    nr, d = 16, 128
    ql = rng.normal(0, 2, (nr, d)).astype(np.float32)
    wl = rng.normal(1, 0.1, (nr, d)).astype(np.float32)
    for weighted in (0, 1):
        ol = np.zeros_like(ql)
        bol = gpu.buffer(ol)
        gpu.run("q4_l2norm_rows", [gpu.buffer(ql), gpu.buffer(wl), bol],
                [u(nr), u(d), fl(eps), u(weighted)], [nr, 1, 1], [1, 1, 1])
        ol[:] = np.frombuffer(gpu.read(bol, ol.nbytes), np.float32).reshape(nr, d)
        norm = ql / np.maximum(np.sqrt((ql * ql).sum(axis=1, keepdims=True)), eps)
        want_l = norm * wl if weighted else norm
        check(f"q4_l2norm_rows weighted={weighted}", ol, want_l)

    # ple_gate
    key = rng.normal(0, 1, (hc, D)).astype(np.float32)
    qry = rng.normal(0, 1, (hc, D)).astype(np.float32)
    val = rng.normal(0, 1, D).astype(np.float32)
    gated = np.zeros((hc, D), np.float32)
    bg = gpu.buffer(gated)
    gpu.run("q4_ple_gate", [gpu.buffer(key), gpu.buffer(qry), gpu.buffer(val), bg],
            [u(D), u(hc)], [hc, 1, 1], [1, 1, 1])
    gated[:] = np.frombuffer(gpu.read(bg, gated.nbytes), np.float32).reshape(hc, D)
    s = (key * qry).sum(axis=1) / np.sqrt(D)
    g = sig(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
    check("q4_ple_gate", gated, val[None, :] * g[:, None])
    print("PASS all qwen4 Metal norm/activation/hc/ple ops")


if __name__ == "__main__":
    main()
