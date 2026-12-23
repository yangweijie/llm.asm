#!/usr/bin/env python3
"""Fused-kernel prototypes (kernels_fuse_proto.msl) vs the existing kernels.

1. Bit-exactness (u4 / raw bytes equality):
   - residual_rmsnorm_quantize (32-thread tg) and the extra experiment
     residual_rmsnorm_quantize_128 (128-thread tg) == vec_add -> rmsnorm_quantize
     at n = 64 / 1024 / 3072 (random res/add/w/eps, plus offset variants),
     comparing the updated res, o, q bytes + scales, and all padding.
   - silu_mul_quantize == silu_mul -> quantize_q8_0
     at K = 1024 / 3072 (gate and up in one buffer, stride = K), comparing
     the whole gate buffer and the q bytes + scales.
2. GPU time: MTLCommandBuffer GPUStartTime/GPUEndTime over 50 back-to-back
   dispatches in ONE command buffer, alternating order per pair, median:
   - vec_add + rmsnorm_quantize (2 dispatches) vs 1 residual_rmsnorm_quantize
     (and the 128-thread experiment) at n = 1024
   - silu_mul + quantize_q8_0 (2 dispatches) vs 1 silu_mul_quantize
     at K = 3072

Usage: python3 test_fuse_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse the Metal ctypes harness)

SENT = 0xA5


def _pad(prefix, tail=32):
    return bytes([SENT]) * prefix, bytes([SENT]) * tail


# ---------------------------------------------------------------------------
# dispatch helpers
# ---------------------------------------------------------------------------
def run_vec_add(m, res_buf, add_buf, res_off, add_off, n):
    m.run("vec_add", [res_buf, add_buf],
          [c_uint64(res_off), c_uint64(add_off), c_uint(n)],
          ((n + 63) // 64, 1, 1), (64, 1, 1))


def run_rmsnorm_quantize(m, x_buf, w_buf, o_buf, q_buf,
                         x_off, w_off, o_off, q_off, n, eps):
    m.run("rmsnorm_quantize", [x_buf, w_buf, o_buf, q_buf],
          [c_uint64(x_off), c_uint64(w_off), c_uint64(o_off), c_uint64(q_off),
           c_uint(n), c_float(float(eps))],
          (1, 1, 1), (32, 1, 1))


def run_residual_fused(m, res_buf, add_buf, w_buf, o_buf, q_buf,
                       res_off, add_off, w_off, o_off, q_off, n, eps,
                       name="residual_rmsnorm_quantize", threads=32):
    m.run(name, [res_buf, add_buf, w_buf, o_buf, q_buf],
          [c_uint64(res_off), c_uint64(add_off), c_uint64(w_off), c_uint64(o_off),
           c_uint64(q_off), c_uint(n), c_float(float(eps))],
          (1, 1, 1), (threads, 1, 1))


def run_silu_mul(m, g_buf, u_buf, g_off, u_off, n):
    m.run("silu_mul", [g_buf, u_buf], [c_uint64(g_off), c_uint64(u_off), c_uint(n)],
          ((n + 63) // 64, 1, 1), (64, 1, 1))


def run_quantize(m, x_buf, o_buf, x_off, o_off, K):
    m.run("quantize_q8_0", [x_buf, o_buf],
          [c_uint64(x_off), c_uint64(o_off), c_uint(K)],
          (K // 32, 1, 1), (32, 1, 1))


def run_silu_fused(m, g_buf, q_buf, g_off, q_off, stride, K):
    m.run("silu_mul_quantize", [g_buf, q_buf],
          [c_uint64(g_off), c_uint64(q_off), c_uint(stride), c_uint(K)],
          (K // 32, 1, 1), (32, 1, 1))


# ---------------------------------------------------------------------------
# 1a. residual_rmsnorm_quantize bit-exactness
# ---------------------------------------------------------------------------
def check_residual(m_ref, m_proto, rng, n, eps=None, offs=(0, 0, 0, 0, 0),
                   add_zero_blocks=False):
    """Compare fused vs (vec_add then rmsnorm_quantize) byte-for-byte on all
    five buffers (res, add, w, o, q). offs = (res, add, w, o, q) byte prefixes."""
    res_off, add_off, w_off, o_off, q_off = offs
    res = (rng.standard_normal(n) * 0.8).astype(np.float32)
    add = (rng.standard_normal(n) * 0.8).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    if add_zero_blocks:
        # make one updated block zero (amax == 0 path) and one tiny block
        res[n // 2:n // 2 + 32] = 0.0
        add[n // 2:n // 2 + 32] = 0.0
        res[n - 32:] = np.float32(1e-39)
        add[n - 32:] = np.float32(0.0)
    if eps is None:
        eps = np.float32(10.0 ** rng.uniform(-7.0, -5.0))

    qlen = n + (n // 32) * 4
    tail = 32
    pre_r, _ = _pad(res_off)
    pre_a, _ = _pad(add_off)
    pre_w, _ = _pad(w_off)
    pre_o, _ = _pad(o_off)
    pre_q, _ = _pad(q_off)
    tail_b = bytes([SENT]) * tail

    res_all = pre_r + res.tobytes() + tail_b
    add_all = pre_a + add.tobytes() + tail_b
    w_all = pre_w + w.tobytes() + tail_b
    o_all = pre_o + bytes(n * 4) + tail_b
    q_all = pre_q + bytes(qlen) + tail_b

    # reference: vec_add then rmsnorm_quantize, separate command buffers
    rb, ab, wb, ob, qb = (m_ref.buffer(res_all), m_ref.buffer(add_all),
                          m_ref.buffer(w_all), m_ref.buffer(o_all),
                          m_ref.buffer(q_all))
    run_vec_add(m_ref, rb, ab, res_off, add_off, n)
    run_rmsnorm_quantize(m_ref, rb, wb, ob, qb, res_off, w_off, o_off, q_off, n, eps)
    ref = [m_ref.read(b, len(x)) for b, x in ((rb, res_all), (ab, add_all),
                                              (wb, w_all), (ob, o_all),
                                              (qb, q_all))]

    # fused variants (32-thread required kernel + 128-thread experiment)
    names = ("res", "add", "w", "o", "q")
    for kname, threads in (("residual_rmsnorm_quantize", 32),
                           ("residual_rmsnorm_quantize_128", 128)):
        rb2, ab2, wb2, ob2, qb2 = (m_proto.buffer(res_all), m_proto.buffer(add_all),
                                   m_proto.buffer(w_all), m_proto.buffer(o_all),
                                   m_proto.buffer(q_all))
        run_residual_fused(m_proto, rb2, ab2, wb2, ob2, qb2,
                           res_off, add_off, w_off, o_off, q_off, n, eps,
                           name=kname, threads=threads)
        got = [m_proto.read(b, len(x)) for b, x in ((rb2, res_all), (ab2, add_all),
                                                    (wb2, w_all), (ob2, o_all),
                                                    (qb2, q_all))]
        label = (f"{kname} n={n} eps={float(eps):.3e} offs={offs}"
                 f"{' zero/tiny-blocks' if add_zero_blocks else ''}")
        _compare_residual(label, names, ref, got, n, res_off, o_off, q_off)
        print(f"PASS {label} (res/o/q/padding all bit-exact)")


def _compare_residual(label, names, ref, got, n, res_off, o_off, q_off):
    for name, r, g in zip(names, ref, got):
        if r == g:
            continue
        if len(r) != len(g):
            print(f"FAIL {label}: {name} length {len(g)} vs {len(r)}")
            raise SystemExit(1)
        bad = [k for k in range(len(r)) if r[k] != g[k]]
        print(f"FAIL {label}: {name} differs in {len(bad)} bytes, "
              f"first at byte {bad[0]} (ref {r[bad[0]]:#04x} got {g[bad[0]]:#04x})")
        if name == "res":
            rv = np.frombuffer(r, dtype=np.float32, count=n, offset=res_off)
            gv = np.frombuffer(g, dtype=np.float32, count=n, offset=res_off)
            i = int(np.flatnonzero(rv.view("u4") != gv.view("u4"))[0])
            print(f"  res[{i}]: ref {rv[i]!r} got {gv[i]!r}")
        if name == "o":
            rv = np.frombuffer(r, dtype=np.float32, count=n, offset=o_off)
            gv = np.frombuffer(g, dtype=np.float32, count=n, offset=o_off)
            i = int(np.flatnonzero(rv.view("u4") != gv.view("u4"))[0])
            print(f"  o[{i}]: ref {rv[i]!r} got {gv[i]!r}")
        if name == "q":
            rq = np.frombuffer(r, dtype=np.int8, count=n, offset=q_off)
            gq = np.frombuffer(g, dtype=np.int8, count=n, offset=q_off)
            if not np.array_equal(rq, gq):
                i = int(np.flatnonzero(rq != gq)[0])
                print(f"  q[{i}]: ref {rq[i]} got {gq[i]}")
            rs = np.frombuffer(r, dtype=np.float32, count=n // 32, offset=q_off + n)
            gs = np.frombuffer(g, dtype=np.float32, count=n // 32, offset=q_off + n)
            if not np.array_equal(rs.view("u4"), gs.view("u4")):
                i = int(np.flatnonzero(rs.view("u4") != gs.view("u4"))[0])
                print(f"  scale[{i}]: ref {rs[i]!r} got {gs[i]!r}")
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# 1b. silu_mul_quantize bit-exactness
# ---------------------------------------------------------------------------
def check_silu(m_ref, m_proto, rng, K, g_off=0, q_off=0, stride_extra=0,
               zero_blocks=False):
    gate = (rng.standard_normal(K) * 2.0).astype(np.float32)
    up = rng.standard_normal(K).astype(np.float32)
    if zero_blocks:
        gate[K // 2:K // 2 + 32] = 0.0
        up[K // 2:K // 2 + 32] = 0.0
        gate[32:64] = np.float32(1e-38)
        up[32:64] = np.float32(1.0)
    stride = K + stride_extra  # floats between gate[0] and up[0]

    pre = g_off // 4
    buf = np.zeros(pre + stride + K + 8, np.float32)
    buf[pre:pre + K] = gate
    buf[pre + stride:pre + stride + K] = up
    g_all = buf.tobytes()
    qlen = K + (K // 32) * 4
    q_all = bytes([SENT]) * q_off + bytes(qlen) + bytes([SENT]) * 32

    # reference: silu_mul (same buffer as gate+up, u_off = g_off + stride*4)
    # then quantize_q8_0 on the updated gate segment.
    gb = m_ref.buffer(g_all)
    qb = m_ref.buffer(q_all)
    run_silu_mul(m_ref, gb, gb, g_off, g_off + stride * 4, K)
    run_quantize(m_ref, gb, qb, g_off, q_off, K)
    ref_g = m_ref.read(gb, len(g_all))
    ref_q = m_ref.read(qb, len(q_all))

    gb2 = m_proto.buffer(g_all)
    qb2 = m_proto.buffer(q_all)
    run_silu_fused(m_proto, gb2, qb2, g_off, q_off, stride, K)
    got_g = m_proto.read(gb2, len(g_all))
    got_q = m_proto.read(qb2, len(q_all))

    label = (f"silu_mul_quantize K={K} g_off={g_off} q_off={q_off} "
             f"stride={stride}{' zero/tiny-blocks' if zero_blocks else ''}")
    if got_g != ref_g:
        rg = np.frombuffer(ref_g, dtype=np.float32)
        gg = np.frombuffer(got_g, dtype=np.float32)
        i = int(np.flatnonzero(rg.view("u4") != gg.view("u4"))[0])
        print(f"FAIL {label}: gate buffer differs ({int((rg.view('u4') != gg.view('u4')).sum())} "
              f"floats), first float {i}: ref {rg[i]!r} got {gg[i]!r}")
        raise SystemExit(1)
    if got_q != ref_q:
        rq = np.frombuffer(ref_q, dtype=np.int8, count=K, offset=q_off)
        gq = np.frombuffer(got_q, dtype=np.int8, count=K, offset=q_off)
        rs = np.frombuffer(ref_q, dtype=np.float32, count=K // 32, offset=q_off + K)
        gs = np.frombuffer(got_q, dtype=np.float32, count=K // 32, offset=q_off + K)
        print(f"FAIL {label}: q bytes equal={np.array_equal(rq, gq)}, "
              f"scales equal={np.array_equal(rs.view('u4'), gs.view('u4'))}")
        if not np.array_equal(rq, gq):
            i = int(np.flatnonzero(rq != gq)[0])
            print(f"  q[{i}]: ref {rq[i]} got {gq[i]}")
        if not np.array_equal(rs.view("u4"), gs.view("u4")):
            i = int(np.flatnonzero(rs.view("u4") != gs.view("u4"))[0])
            print(f"  scale[{i}]: ref {rs[i]!r} got {gs[i]!r}")
        raise SystemExit(1)
    print(f"PASS {label} (gate/q/padding all bit-exact)")


# ---------------------------------------------------------------------------
# 2. GPU timing: 50 dispatches inside one command buffer, median of pairs
# ---------------------------------------------------------------------------
def _enc_dispatch(m, cb, name, buffers, params, grid, threads):
    pso = m._pipeline(name)
    enc = tk._send(cb, "computeCommandEncoder", tk.c_void_p, [])
    tk._send(enc, "setComputePipelineState:", None, [tk.c_void_p], pso)
    for index, buf in enumerate(buffers):
        tk._send(enc, "setBuffer:offset:atIndex:", None,
                 [tk.c_void_p, tk.c_uint64, tk.c_uint64], buf, 0, index)
    base = len(buffers)
    for j, value in enumerate(params):
        tk._send(enc, "setBytes:length:atIndex:", None,
                 [tk.c_void_p, tk.c_uint64, tk.c_uint64],
                 tk.cast(tk.byref(value), tk.c_void_p), tk.sizeof(value), base + j)
    tk._send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None,
             [tk.MTLSize, tk.MTLSize], tk.MTLSize(*grid), tk.MTLSize(*threads))
    tk._send(enc, "memoryBarrierWithScope:", None, [tk.c_uint], 1)
    tk._send(enc, "endEncoding", None, [])


def _time_cb(m, encode_rep, reps):
    """Encode `reps` repetitions into ONE command buffer; return GPU seconds."""
    cb = tk._send(m.queue, "commandBuffer", tk.c_void_p, [])
    for _ in range(reps):
        encode_rep(cb)
    tk._send(cb, "commit", None, [])
    tk._send(cb, "waitUntilCompleted", None, [])
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return t1 - t0


def _interleaved(m_ref, m_proto, make_ref, make_fused, reps, pairs):
    """Warm up both variants, then take `pairs` samples of each with the
    sample order alternating every pair (A/B, B/A, ...). Fresh buffers per
    sample so each repetition starts from the same inputs."""
    for m, make in ((m_ref, make_ref), (m_proto, make_fused)):
        enc, keep = make()
        _time_cb(m, enc, min(reps, 5))
    ref_s, fus_s = [], []
    for i in range(pairs):
        if i % 2 == 0:
            enc, keep = make_ref()
            ref_s.append(_time_cb(m_ref, enc, reps) / reps)
            enc, keep = make_fused()
            fus_s.append(_time_cb(m_proto, enc, reps) / reps)
        else:
            enc, keep = make_fused()
            fus_s.append(_time_cb(m_proto, enc, reps) / reps)
            enc, keep = make_ref()
            ref_s.append(_time_cb(m_ref, enc, reps) / reps)
    return ref_s, fus_s


def _fmt(samples):
    a = np.asarray(samples) * 1e6
    return (f"median {np.median(a):6.2f} us  "
            f"[p25 {np.percentile(a, 25):5.2f}  min {a.min():5.2f}]")


def _ratio(ref_s, fus_s):
    """Median of per-pair ratios (>1 means the fused kernel is faster)."""
    r = np.median(np.asarray(ref_s) / np.asarray(fus_s))
    return f"paired median speedup {r:.2f}x  (saved {(np.median(ref_s) - np.median(fus_s)) * 1e6:.2f} us)"


def bench_residual(m_ref, m_proto, rng, n=1024, reps=50, pairs=31):
    eps = np.float32(1e-6)
    res = (rng.standard_normal(n) * 0.8).astype(np.float32)
    add = (rng.standard_normal(n) * 0.8).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    qlen = n + (n // 32) * 4
    P = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0), c_uint(n), c_float(float(eps))]

    def make_ref():
        rb = m_ref.buffer(res)
        ab = m_ref.buffer(add)
        wb = m_ref.buffer(w)
        ob = m_ref.buffer(bytes(n * 4))
        qb = m_ref.buffer(bytes(qlen))
        keep = [rb, ab, wb, ob, qb]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "vec_add", [rb, ab],
                          [c_uint64(0), c_uint64(0), c_uint(n)],
                          ((n + 63) // 64, 1, 1), (64, 1, 1))
            _enc_dispatch(m_ref, cb, "rmsnorm_quantize", [rb, wb, ob, qb], P,
                          (1, 1, 1), (32, 1, 1))
        return enc, keep

    def make_fused():
        rb = m_proto.buffer(res)
        ab = m_proto.buffer(add)
        wb = m_proto.buffer(w)
        ob = m_proto.buffer(bytes(n * 4))
        qb = m_proto.buffer(bytes(qlen))
        keep = [rb, ab, wb, ob, qb]
        params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0),
                  c_uint64(0), c_uint(n), c_float(float(eps))]

        def enc(cb):
            _enc_dispatch(m_proto, cb, "residual_rmsnorm_quantize",
                          [rb, ab, wb, ob, qb], params, (1, 1, 1), (32, 1, 1))
        return enc, keep

    def make_fused128():
        rb = m_proto.buffer(res)
        ab = m_proto.buffer(add)
        wb = m_proto.buffer(w)
        ob = m_proto.buffer(bytes(n * 4))
        qb = m_proto.buffer(bytes(qlen))
        keep = [rb, ab, wb, ob, qb]
        params = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0),
                  c_uint64(0), c_uint(n), c_float(float(eps))]

        def enc(cb):
            _enc_dispatch(m_proto, cb, "residual_rmsnorm_quantize_128",
                          [rb, ab, wb, ob, qb], params, (1, 1, 1), (128, 1, 1))
        return enc, keep

    # breakdown: each dispatch on its own
    def make_add_only():
        rb, ab = m_ref.buffer(res), m_ref.buffer(add)
        keep = [rb, ab]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "vec_add", [rb, ab],
                          [c_uint64(0), c_uint64(0), c_uint(n)],
                          ((n + 63) // 64, 1, 1), (64, 1, 1))
        return enc, keep

    def make_rq_only():
        rb, wb = m_ref.buffer(res), m_ref.buffer(w)
        ob, qb = m_ref.buffer(bytes(n * 4)), m_ref.buffer(bytes(qlen))
        keep = [rb, wb, ob, qb]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "rmsnorm_quantize", [rb, wb, ob, qb], P,
                          (1, 1, 1), (32, 1, 1))
        return enc, keep

    # interleave: ref and each fused variant alternate order per pair
    ref_s, fus_s = _interleaved(m_ref, m_proto, make_ref, make_fused, reps, pairs)
    ref_s2, f128_s = _interleaved(m_ref, m_proto, make_ref, make_fused128, reps, pairs)
    add_s, _ = _interleaved(m_ref, m_proto, make_add_only, make_add_only, reps, pairs)
    rq_s, _ = _interleaved(m_ref, m_proto, make_rq_only, make_rq_only, reps, pairs)

    print(f"\nresidual path n={n} (reps={reps}/cb, {len(ref_s)} samples each, "
          f"GPU time median [p25..min]):")
    print(f"  vec_add alone                            : {_fmt(add_s)}")
    print(f"  rmsnorm_quantize alone                   : {_fmt(rq_s)}")
    print(f"  vec_add + rmsnorm_quantize (2 dispatches): {_fmt(ref_s)}")
    print(f"  residual_rmsnorm_quantize  (32 thr, 1 d) : {_fmt(fus_s)}  "
          f"{_ratio(ref_s, fus_s)}")
    print(f"  residual_rmsnorm_quantize_128 (128 thr)  : {_fmt(f128_s)}  "
          f"{_ratio(ref_s2, f128_s)}")
    return ref_s, fus_s, f128_s


def bench_silu(m_ref, m_proto, rng, K=3072, reps=50, pairs=31):
    # gate positive & fairly large, up ~ 1 so repeated in-place silu*mul stays
    # in a normal numeric range across the 50 reps of one command buffer.
    gate = rng.uniform(6.0, 12.0, size=K).astype(np.float32)
    up = (1.0 + rng.uniform(-0.002, 0.002, size=K)).astype(np.float32)
    buf = np.concatenate([gate, up])
    g_all = buf.tobytes()
    qlen = K + (K // 32) * 4

    def make_ref():
        gb = m_ref.buffer(g_all)
        qb = m_ref.buffer(bytes(qlen))
        keep = [gb, qb]
        p_silu = [c_uint64(0), c_uint64(K * 4), c_uint(K)]
        p_quant = [c_uint64(0), c_uint64(0), c_uint(K)]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "silu_mul", [gb, gb], p_silu,
                          ((K + 63) // 64, 1, 1), (64, 1, 1))
            _enc_dispatch(m_ref, cb, "quantize_q8_0", [gb, qb], p_quant,
                          (K // 32, 1, 1), (32, 1, 1))
        return enc, keep

    def make_fused():
        gb = m_proto.buffer(g_all)
        qb = m_proto.buffer(bytes(qlen))
        keep = [gb, qb]
        params = [c_uint64(0), c_uint64(0), c_uint(K), c_uint(K)]

        def enc(cb):
            _enc_dispatch(m_proto, cb, "silu_mul_quantize", [gb, qb], params,
                          (K // 32, 1, 1), (32, 1, 1))
        return enc, keep

    def make_silu_only():
        gb = m_ref.buffer(g_all)
        keep = [gb]
        p_silu = [c_uint64(0), c_uint64(K * 4), c_uint(K)]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "silu_mul", [gb, gb], p_silu,
                          ((K + 63) // 64, 1, 1), (64, 1, 1))
        return enc, keep

    def make_quant_only():
        gb = m_ref.buffer(g_all)
        qb = m_ref.buffer(bytes(qlen))
        keep = [gb, qb]
        p_quant = [c_uint64(0), c_uint64(0), c_uint(K)]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "quantize_q8_0", [gb, qb], p_quant,
                          (K // 32, 1, 1), (32, 1, 1))
        return enc, keep

    ref_s, fus_s = _interleaved(m_ref, m_proto, make_ref, make_fused, reps, pairs)
    silu_s, _ = _interleaved(m_ref, m_proto, make_silu_only, make_silu_only, reps, pairs)
    quant_s, _ = _interleaved(m_ref, m_proto, make_quant_only, make_quant_only, reps, pairs)

    print(f"\nswiglu path K={K} (reps={reps}/cb, {len(ref_s)} samples each, "
          f"GPU time median [p25..min]):")
    print(f"  silu_mul alone                           : {_fmt(silu_s)}")
    print(f"  quantize_q8_0 alone                      : {_fmt(quant_s)}")
    print(f"  silu_mul + quantize_q8_0 (2 dispatches)  : {_fmt(ref_s)}")
    print(f"  silu_mul_quantize        (1 dispatch)    : {_fmt(fus_s)}  "
          f"{_ratio(ref_s, fus_s)}")
    return ref_s, fus_s


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_proto = tk.Metal((HERE / "kernels_fuse_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: residual_rmsnorm_quantize vs vec_add -> rmsnorm_quantize ==")
    for n in (64, 1024, 3072):
        check_residual(m_ref, m_proto, rng, n)
    check_residual(m_ref, m_proto, rng, 1024, offs=(8, 12, 4, 16, 64))
    check_residual(m_ref, m_proto, rng, 3072, eps=np.float32(1e-5),
                   offs=(4, 8, 12, 20, 128))
    check_residual(m_ref, m_proto, rng, 1024, add_zero_blocks=True)

    print("\n== bit-exact: silu_mul_quantize vs silu_mul -> quantize_q8_0 ==")
    for K in (1024, 3072):
        check_silu(m_ref, m_proto, rng, K)
    check_silu(m_ref, m_proto, rng, 1024, g_off=16, q_off=64)
    check_silu(m_ref, m_proto, rng, 3072, g_off=8, q_off=32, stride_extra=64)
    check_silu(m_ref, m_proto, rng, 1024, zero_blocks=True)

    print("\n== GPU time (GPUStartTime/GPUEndTime, 50 dispatches/cb, alternating pairs) ==")
    bench_residual(m_ref, m_proto, rng, n=1024)
    bench_silu(m_ref, m_proto, rng, K=3072)
    return 0


if __name__ == "__main__":
    sys.exit(main())
