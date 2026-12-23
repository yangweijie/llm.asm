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
                [u(nr), u(d), fl(eps), u(weighted)], [nr, 1, 1], [32, 1, 1])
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
            [u(D), u(hc)], [hc, 1, 1], [32, 1, 1])
    gated[:] = np.frombuffer(gpu.read(bg, gated.nbytes), np.float32).reshape(hc, D)
    s = (key * qry).sum(axis=1) / np.sqrt(D)
    g = sig(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
    check("q4_ple_gate", gated, val[None, :] * g[:, None])

    # conv1d_silu (GDN)
    C = 8192
    seq = rng.normal(0, 0.5, (4, C)).astype(np.float32)
    ww = rng.normal(0, 0.2, (C, 4)).astype(np.float32)
    co = np.zeros(C, np.float32)
    bco = gpu.buffer(co)
    gpu.run("q4_conv1d_silu", [gpu.buffer(seq), gpu.buffer(ww), bco], [u(C)], [C, 1, 1], [1, 1, 1])
    co[:] = np.frombuffer(gpu.read(bco, co.nbytes), np.float32)
    acc = sum(ww[:, k] * seq[k, :] for k in range(4))
    check("q4_conv1d_silu", co, acc * sig(acc))

    # ple_conv (dilated)
    ww2 = rng.normal(0, 0.2, (C, 4)).astype(np.float32)
    po = np.zeros(C, np.float32)
    seq10 = rng.normal(0, 0.5, (10, C)).astype(np.float32)
    bpo = gpu.buffer(po)
    gpu.run("q4_ple_conv", [gpu.buffer(seq10), gpu.buffer(ww2), bpo], [u(C)], [C, 1, 1], [1, 1, 1])
    po[:] = np.frombuffer(gpu.read(bpo, po.nbytes), np.float32)
    acc2 = sum(ww2[:, k] * seq10[3 * k, :] for k in range(4))
    check("q4_ple_conv", po, acc2 * sig(acc2))

    # gdn_rec (32 heads, 128x128 state, beta/g per head)
    qq = rng.normal(0, 0.5, (16, 128)).astype(np.float32)
    kk = rng.normal(0, 0.5, (16, 128)).astype(np.float32)
    vv = rng.normal(0, 0.5, (32, 128)).astype(np.float32)
    S = rng.normal(0, 0.1, (32, 128, 128)).astype(np.float32)
    beta = rng.uniform(0.1, 0.9, 32).astype(np.float32)
    eg = rng.uniform(0.8, 1.0, 32).astype(np.float32)
    bS = gpu.buffer(S.copy()); bo2 = gpu.buffer(np.zeros((32, 128), np.float32))
    gpu.run("q4_gdn_rec", [bS, gpu.buffer(qq), gpu.buffer(kk), gpu.buffer(vv), bo2,
                           gpu.buffer(beta), gpu.buffer(eg)], [], [128, 32, 1], [1, 1, 1])
    Sr = S * np.exp(eg[:, None, None])
    mem = np.array([kk[h % 16] @ Sr[h] for h in range(32)])
    delta = (vv - mem) * beta[:, None]
    Sr = Sr + np.array([np.outer(kk[h % 16], delta[h]) for h in range(32)])
    out2 = np.array([qq[h % 16] @ Sr[h] for h in range(32)]) * np.float32(1.0 / np.sqrt(128.0))
    check("q4_gdn_rec out", np.frombuffer(gpu.read(bo2, 32 * 128 * 4), np.float32).reshape(32, 128), out2)
    check("q4_gdn_rec S", np.frombuffer(gpu.read(bS, S.nbytes), np.float32).reshape(32, 128, 128), Sr)

    # moe_route
    E, topk = 256, 8
    lg = rng.normal(0, 3, E).astype(np.float32)
    sel = np.zeros(topk, np.uint32); ww3 = np.zeros(topk, np.float32)
    bsel = gpu.buffer(sel); bw3 = gpu.buffer(ww3)
    gpu.run("q4_moe_route", [gpu.buffer(lg), bsel, bw3], [u(E), u(topk)], [1, 1, 1], [32, 1, 1])
    sel[:] = np.frombuffer(gpu.read(bsel, sel.nbytes), np.uint32)
    ww3[:] = np.frombuffer(gpu.read(bw3, ww3.nbytes), np.float32)
    p = np.exp(lg - lg.max()).astype(np.float64); p /= p.sum()
    order = np.argsort(-p, kind="stable")[:topk]
    wr = p[order] / p[order].sum()
    assert np.array_equal(sel, order), f"moe_route sel {sel} vs {order}"
    check("q4_moe_route w", ww3, wr.astype(np.float32))

    # qsa_attn
    qh_nh, qh_nkv, qh_hd, cl = 16, 2, 256, 5
    qq2 = rng.normal(0, 0.5, (qh_nh, qh_hd)).astype(np.float32)
    gg2 = rng.normal(0, 1, (qh_nh, qh_hd)).astype(np.float32)
    kc = rng.normal(0, 0.5, (8, qh_nkv, qh_hd)).astype(np.float32)
    vc = rng.normal(0, 0.5, (8, qh_nkv, qh_hd)).astype(np.float32)
    cells = np.array([0, 2, 3, 5, 7], np.uint32)
    scale = np.float32(0.0625)
    grp = qh_nh // qh_nkv
    want_a = np.zeros((qh_nh, qh_hd), np.float32)
    for h in range(qh_nh):
        kv = h // grp
        sc = np.array([np.dot(kc[t, kv], qq2[h]) * scale for t in cells], np.float32)
        p = np.exp(sc - sc.max()); p /= p.sum()
        o = sum(p[i] * vc[cells[i], kv] for i in range(cl))
        want_a[h] = o * sig(gg2[h])
    bqo = gpu.buffer(np.zeros((qh_nh, qh_hd), np.float32))
    gpu.run("q4_qsa_attn", [gpu.buffer(qq2), gpu.buffer(gg2), gpu.buffer(kc), gpu.buffer(vc),
                            gpu.buffer(cells), bqo],
            [u(cl), u(qh_nh), u(qh_nkv), u(qh_hd), fl(scale)], [qh_nh, 1, 1], [32, 1, 1])
    check("q4_qsa_attn", np.frombuffer(gpu.read(bqo, qh_nh * qh_hd * 4), np.float32).reshape(qh_nh, qh_hd), want_a)

    # indexer_scores: P is [block][head][key] -- one vector per head per block
    nv, ih, ikr = 17, 4, 32
    P = rng.normal(0, 0.5, (nv, ih, ikr)).astype(np.float32)
    iq = rng.normal(0, 0.5, (ih, ikr)).astype(np.float32)
    bsc = np.zeros(nv, np.float32)
    bbsc = gpu.buffer(bsc)
    gpu.run("q4_indexer_scores", [gpu.buffer(P), gpu.buffer(iq), bbsc],
            [u(nv), u(ih), u(ikr)], [nv, 1, 1], [1, 1, 1])
    bsc[:] = np.frombuffer(gpu.read(bbsc, bsc.nbytes), np.float32)
    want_is = np.array([sum(np.maximum(np.dot(P[b, h], iq[h]), 0.0)
                            for h in range(ih)) for b in range(nv)], np.float32)
    check("q4_indexer_scores", bsc, want_is)

    # topk_blocks
    ntop = 5
    sel = np.zeros(ntop, np.uint32)
    used = np.zeros(nv, np.uint8)
    bsel2 = gpu.buffer(sel); bused = gpu.buffer(used)
    gpu.run("q4_topk_blocks", [gpu.buffer(bsc), bsel2, bused],
            [u(nv), u(ntop)], [1, 1, 1], [1, 1, 1])
    sel[:] = np.frombuffer(gpu.read(bsel2, sel.nbytes), np.uint32)
    used[:] = np.frombuffer(gpu.read(bused, used.nbytes), np.uint8)
    order = np.argsort(-bsc, kind="stable")[:ntop]
    want_sel = np.sort(order).astype(np.uint32)
    assert np.array_equal(sel, want_sel), f"topk_blocks {sel} vs {want_sel}"
    assert used.sum() == ntop
    print("PASS q4_topk_blocks: exact")

    # expand_cells (sparse): topk cells from selected blocks + tail [4*nv, pos]
    topk, pos = 20, 70
    cells = np.full(2051, 0x7FFFFFFF, np.uint32)
    bcells = gpu.buffer(cells)
    gpu.run("q4_expand_cells", [bsel2, bcells], [u(pos), u(nv), u(topk)],
            [2051, 1, 1], [1, 1, 1])
    cells[:] = np.frombuffer(gpu.read(bcells, cells.nbytes), np.uint32)
    want_c = np.full(2051, 0x7FFFFFFF, np.uint32)
    want_c[:topk] = 4 * np.repeat(sel, 4)[:topk] + np.arange(topk) % 4
    tail = np.arange(4 * nv, pos + 1, dtype=np.uint32)
    want_c[topk:topk + tail.size] = tail
    assert np.array_equal(cells, want_c), f"expand_cells {cells[:topk + 4]} vs {want_c[:topk + 4]}"
    print("PASS q4_expand_cells: exact")

    # every block already marked used: the pick must fall back to 0, never -1
    bused2 = gpu.buffer(np.ones(nv, np.uint8))
    bsel3 = gpu.buffer(np.zeros(ntop, np.uint32))
    gpu.run("q4_topk_blocks", [gpu.buffer(bsc), bsel3, bused2], [u(nv), u(ntop)],
            [1, 1, 1], [1, 1, 1])
    got = np.frombuffer(gpu.read(bsel3, 4 * ntop), np.uint32)
    assert np.array_equal(got, np.zeros(ntop, np.uint32)), f"exhausted topk {got}"
    print("PASS q4_topk_blocks exhausted: no -1 index")
    print("PASS all qwen4 Metal norm/activation/hc/ple/gdn/moe/qsa/indexer ops")


if __name__ == "__main__":
    main()
