#!/usr/bin/env python3
"""Transposed KV-cache attention prototype: bit-exactness + GPU timing.

Compiles kernels.msl (reference) and kernels_kvt_proto.msl (prototype) through
the ctypes Metal harness in test_kernels.py.

Layouts:
  original   : kc/vc[kv_h][pos][head_dim]
  transposed : kc/vc[kv_h][head_dim][pos]   (fixed d -> contiguous t)

Kernels under test (all take the exact same buffers/params as their
kernels.msl counterparts):
  attn_decode_quantize_t   k row-major, v transposed   (recommended)
  attn_decode_quantize_tkv k and v both transposed     (comparison only)
  qk_norm_rope_t           writes v transposed, k unchanged
  qk_norm_rope_batch_t     batch version of the above

Usage: python3 test_kvt_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness)


# ---------------------------------------------------------------------------
# layout helpers
# ---------------------------------------------------------------------------
def t_v(vc):
    """[kv][pos][hd] -> [kv][hd][pos] contiguous copy."""
    return np.ascontiguousarray(vc.transpose(0, 2, 1))


def t_kv(kc, vc):
    return t_v(kc), t_v(vc)


def rand_kv(rng, kv_heads, max_seq, hd):
    kc = rng.standard_normal((kv_heads, max_seq, hd)).astype(np.float32)
    vc = rng.standard_normal((kv_heads, max_seq, hd)).astype(np.float32)
    return kc, vc


# ---------------------------------------------------------------------------
# run a single qk_norm_rope-family kernel (reference or prototype)
# ---------------------------------------------------------------------------
def run_qk(m, name, q, k, v, qn, kn, cs, sn, heads, kv_heads, hd, max_seq,
           pos, off=0, eps=1e-6):
    nbytes = kv_heads * max_seq * hd * 4
    prefix = bytes(off)
    qb = m.buffer(prefix + q.tobytes())
    kb = m.buffer(prefix + k.tobytes())
    vb = m.buffer(prefix + v.tobytes())
    qnb = m.buffer(prefix + qn.tobytes())
    knb = m.buffer(prefix + kn.tobytes())
    cb = m.buffer(prefix + cs.tobytes())
    sb = m.buffer(prefix + sn.tobytes())
    kcb = m.buffer(prefix + bytes(nbytes))
    vcb = m.buffer(prefix + bytes(nbytes))
    params = [c_uint64(off)] * 9 + [
        c_uint(hd), c_uint(heads), c_uint(kv_heads), c_uint(max_seq),
        c_uint(pos), c_float(float(eps))]
    m.run(name, [qb, kb, vb, qnb, knb, cb, sb, kcb, vcb], params,
          (heads + kv_heads, 1, 1), (32, 1, 1))
    gq = np.frombuffer(m.read(qb, off + q.size * 4)[off:], dtype=np.float32).reshape(heads, hd)
    gk = np.frombuffer(m.read(kb, off + k.size * 4)[off:], dtype=np.float32).reshape(kv_heads, hd)
    gkc = np.frombuffer(m.read(kcb, off + nbytes)[off:], dtype=np.float32).reshape(kv_heads, max_seq, hd)
    # v layout depends on the kernel: flat here, reshape at the call site
    gvc = np.frombuffer(m.read(vcb, off + nbytes)[off:], dtype=np.float32).copy()
    return gq.copy(), gk.copy(), gkc.copy(), gvc


def run_qk_batch(m, name, q, k, v, qn, kn, cs, sn, heads, kv_heads, hd,
                 max_seq, base_pos, off=0, eps=1e-6):
    B = q.shape[0]
    nbytes = kv_heads * max_seq * hd * 4
    prefix = bytes(off)
    qb = m.buffer(prefix + q.tobytes())
    kb = m.buffer(prefix + k.tobytes())
    vb = m.buffer(prefix + v.tobytes())
    qnb = m.buffer(prefix + qn.tobytes())
    knb = m.buffer(prefix + kn.tobytes())
    cb = m.buffer(prefix + cs.tobytes())
    sb = m.buffer(prefix + sn.tobytes())
    kcb = m.buffer(prefix + bytes(nbytes))
    vcb = m.buffer(prefix + bytes(nbytes))
    params = [c_uint64(off)] * 9 + [
        c_uint(hd), c_uint(heads), c_uint(kv_heads), c_uint(max_seq),
        c_uint(base_pos), c_uint(heads * hd), c_uint(kv_heads * hd),
        c_uint(hd // 2), c_float(float(eps))]
    m.run(name, [qb, kb, vb, qnb, knb, cb, sb, kcb, vcb], params,
          (B * (heads + kv_heads), 1, 1), (32, 1, 1))
    gq = np.frombuffer(m.read(qb, off + q.size * 4)[off:], dtype=np.float32).reshape(B, heads, hd)
    gk = np.frombuffer(m.read(kb, off + k.size * 4)[off:], dtype=np.float32).reshape(B, kv_heads, hd)
    gkc = np.frombuffer(m.read(kcb, off + nbytes)[off:], dtype=np.float32).reshape(kv_heads, max_seq, hd)
    gvc = np.frombuffer(m.read(vcb, off + nbytes)[off:], dtype=np.float32).copy()
    return gq.copy(), gk.copy(), gkc.copy(), gvc


# ---------------------------------------------------------------------------
# build an original-layout KV cache with kernels.msl qk_norm_rope (tokens
# 0..n_tokens-1 written one by one), exactly the way decode writes it.
# ---------------------------------------------------------------------------
def fill_kv_via_qk(m_ref, rng, heads, kv_heads, hd, max_seq, n_tokens):
    nbytes = kv_heads * max_seq * hd * 4
    kcb = m_ref.buffer(bytes(nbytes))
    vcb = m_ref.buffer(bytes(nbytes))
    qn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
    kn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
    qnb = m_ref.buffer(qn)
    knb = m_ref.buffer(kn)
    for t in range(n_tokens):
        q = rng.standard_normal((heads, hd)).astype(np.float32)
        k = rng.standard_normal((kv_heads, hd)).astype(np.float32)
        v = rng.standard_normal((kv_heads, hd)).astype(np.float32)
        ang = rng.random(hd // 2).astype(np.float32) * 6.283
        cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        qb = m_ref.buffer(q)
        kb = m_ref.buffer(k)
        vb = m_ref.buffer(v)
        cb = m_ref.buffer(cs)
        sb = m_ref.buffer(sn)
        params = [c_uint64(0)] * 9 + [
            c_uint(hd), c_uint(heads), c_uint(kv_heads), c_uint(max_seq),
            c_uint(t), c_float(1e-6)]
        m_ref.run("qk_norm_rope", [qb, kb, vb, qnb, knb, cb, sb, kcb, vcb],
                  params, (heads + kv_heads, 1, 1), (32, 1, 1))
    kc = np.frombuffer(m_ref.read(kcb, nbytes), dtype=np.float32).reshape(kv_heads, max_seq, hd).copy()
    vc = np.frombuffer(m_ref.read(vcb, nbytes), dtype=np.float32).reshape(kv_heads, max_seq, hd).copy()
    return kc, vc


# ---------------------------------------------------------------------------
# attn_decode_quantize-family runner
# ---------------------------------------------------------------------------
def attn_buffers(m, q, kc, vc, heads, hd, max_seq, off=0):
    q_dim = heads * hd
    xq_len = q_dim + (q_dim // 32) * 4
    prefix = bytes(off)
    qb = m.buffer(prefix + q.tobytes())
    kb = m.buffer(prefix + np.ascontiguousarray(kc).tobytes())
    vb = m.buffer(prefix + np.ascontiguousarray(vc).tobytes())
    ob = m.buffer(prefix + bytes(heads * hd * 4))
    sb = m.buffer(prefix + bytes(heads * max_seq * 4))
    ab = m.buffer(bytes(heads * 4))
    xqb = m.buffer(prefix + bytes(xq_len))
    return [qb, kb, vb, ob, sb, ab, xqb]


def attn_params(heads, kv_heads, hd, max_seq, pos, off=0):
    ratio = heads // kv_heads
    scale = np.float32(1.0 / np.sqrt(hd))
    q_dim = heads * hd
    return [c_uint64(off)] * 5 + [
        c_uint(hd), c_uint(max_seq), c_uint(pos), c_uint(ratio),
        c_float(float(scale)), c_uint64(off), c_uint(q_dim)]


def run_attn(m, name, bufs, params, heads):
    m.run(name, bufs, params, (heads, 1, 1), (128, 1, 1))


def read_attn(m, bufs, heads, hd, max_seq, pos, off=0):
    n = pos + 1
    out = np.frombuffer(m.read(bufs[3], off + heads * hd * 4)[off:], dtype=np.float32).reshape(heads, hd).copy()
    s = np.frombuffer(m.read(bufs[4], off + heads * max_seq * 4)[off:], dtype=np.float32).reshape(heads, max_seq)[:, :n].copy()
    aux = np.frombuffer(m.read(bufs[5], heads * 4), dtype=np.float32).reshape(heads).copy()
    q_dim = heads * hd
    xq_len = q_dim + (q_dim // 32) * 4
    xq = m.read(bufs[6], off + xq_len)[off:]
    return out, s, aux, xq


def _eq(a, b):
    return np.array_equal(a.view("u4"), b.view("u4"))


def compare_attn(label, ref, got):
    r_out, r_s, r_aux, r_xq = ref
    g_out, g_s, g_aux, g_xq = got
    if not _eq(g_out, r_out):
        bad = np.argwhere(g_out.view("u4") != r_out.view("u4"))
        print(f"FAIL out {label}: {len(bad)} mismatches, first {tuple(bad[0])} "
              f"got {g_out[tuple(bad[0])]!r} want {r_out[tuple(bad[0])]!r}")
        raise SystemExit(1)
    if not _eq(g_aux, r_aux):
        print(f"FAIL aux {label}")
        raise SystemExit(1)
    if not _eq(g_s, r_s):
        print(f"FAIL scores {label}")
        raise SystemExit(1)
    if g_xq != r_xq:
        q_dim = r_out.size
        gq = np.frombuffer(g_xq[:q_dim], dtype=np.int8)
        wq = np.frombuffer(r_xq[:q_dim], dtype=np.int8)
        gs = np.frombuffer(g_xq[q_dim:], dtype=np.float32)
        ws = np.frombuffer(r_xq[q_dim:], dtype=np.float32)
        print(f"FAIL xq {label}: quant mismatches {int((gq != wq).sum())}, "
              f"scale mismatches {int((gs.view('u4') != ws.view('u4')).sum())}")
        raise SystemExit(1)
    print(f"PASS bit-exact out+s+aux+xq  {label}")


# ---------------------------------------------------------------------------
# bit-exact: attn_decode_quantize_t / _tkv vs attn_decode_quantize
# (KV written by kernels.msl qk_norm_rope, transposed in Python)
# ---------------------------------------------------------------------------
def test_attn_bit_exact(m_ref, m_new, rng):
    cases = [
        dict(heads=16, kv_heads=8, hd=128, max_seq=512, pos=64),
        dict(heads=16, kv_heads=8, hd=128, max_seq=512, pos=256),
        dict(heads=16, kv_heads=8, hd=128, max_seq=512, pos=511),
        dict(heads=4, kv_heads=2, hd=32, max_seq=32, pos=8),
        dict(heads=8, kv_heads=2, hd=64, max_seq=128, pos=0),
        dict(heads=8, kv_heads=2, hd=64, max_seq=128, pos=3),
        # extra coverage: non-zero arena offsets, scalar (unaligned) v path,
        # n=4/8/9 boundaries, head_dim=64 at n=512
        dict(heads=16, kv_heads=8, hd=128, max_seq=512, pos=64, off=16),
        dict(heads=8, kv_heads=2, hd=64, max_seq=130, pos=33),   # max_seq%4 != 0
        dict(heads=8, kv_heads=2, hd=64, max_seq=128, pos=7),    # n=8
        dict(heads=8, kv_heads=2, hd=64, max_seq=128, pos=8),    # n=9
        dict(heads=16, kv_heads=8, hd=128, max_seq=512, pos=63),  # n=64
    ]
    kv_cache = {}
    for c in cases:
        heads, kv_heads, hd, max_seq, pos = (c["heads"], c["kv_heads"], c["hd"],
                                             c["max_seq"], c["pos"])
        off = c.get("off", 0)
        key = (heads, kv_heads, hd, max_seq, pos + 1)
        if key not in kv_cache:
            kc, vc = fill_kv_via_qk(m_ref, rng, heads, kv_heads, hd, max_seq, pos + 1)
            kv_cache[key] = (kc, vc)
        kc, vc = kv_cache[key]
        q = rng.standard_normal((heads, hd)).astype(np.float32)
        params = attn_params(heads, kv_heads, hd, max_seq, pos, off)
        label = (f"heads={heads} kv={kv_heads} hd={hd} max_seq={max_seq} "
                 f"pos={pos} n={pos + 1} off={off}")

        # reference: original layout, original kernel
        b_ref = attn_buffers(m_ref, q, kc, vc, heads, hd, max_seq, off)
        run_attn(m_ref, "attn_decode_quantize", b_ref, params, heads)
        ref = read_attn(m_ref, b_ref, heads, hd, max_seq, pos, off)

        # prototype: k original, v transposed
        b_t = attn_buffers(m_new, q, kc, t_v(vc), heads, hd, max_seq, off)
        run_attn(m_new, "attn_decode_quantize_t", b_t, params, heads)
        got = read_attn(m_new, b_t, heads, hd, max_seq, pos, off)
        compare_attn(f"[t]   {label}", ref, got)

        # prototype: k and v both transposed
        kc_t, vc_t = t_kv(kc, vc)
        b_tk = attn_buffers(m_new, q, kc_t, vc_t, heads, hd, max_seq, off)
        run_attn(m_new, "attn_decode_quantize_tkv", b_tk, params, heads)
        got_tk = read_attn(m_new, b_tk, heads, hd, max_seq, pos, off)
        compare_attn(f"[tkv] {label}", ref, got_tk)


# ---------------------------------------------------------------------------
# bit-exact: qk_norm_rope_t vs qk_norm_rope (original layout + Python transpose)
# ---------------------------------------------------------------------------
def test_qk_t(m_ref, m_new, rng):
    for heads, kv_heads, hd, max_seq, pos, off in (
            (3, 2, 32, 8, 5, 0),
            (4, 2, 128, 16, 9, 0),
            (8, 2, 64, 32, 17, 0),
            (4, 2, 128, 16, 9, 16),      # non-zero arena offsets
            (16, 8, 128, 64, 63, 0),     # last slot of the cache
    ):
        eps = np.float32(1e-6)
        q = rng.standard_normal((heads, hd)).astype(np.float32)
        k = rng.standard_normal((kv_heads, hd)).astype(np.float32)
        v = rng.standard_normal((kv_heads, hd)).astype(np.float32)
        qn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
        kn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
        ang = rng.random(hd // 2).astype(np.float32) * 6.283
        cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        # reference: kernels.msl writer -> original layout
        rq, rk, rkc, rvc = run_qk(m_ref, "qk_norm_rope", q, k, v, qn, kn, cs, sn,
                                  heads, kv_heads, hd, max_seq, pos, off, eps)
        # prototype: transposed v layout
        gq, gk, gkc, gvc = run_qk(m_new, "qk_norm_rope_t", q, k, v, qn, kn, cs, sn,
                                  heads, kv_heads, hd, max_seq, pos, off, eps)
        label = f"heads={heads} kv={kv_heads} hd={hd} max_seq={max_seq} pos={pos} off={off}"
        if not _eq(gq, rq) or not _eq(gk, rk):
            print(f"FAIL qk_norm_rope_t q/k {label}")
            raise SystemExit(1)
        if not _eq(gkc, rkc):
            print(f"FAIL qk_norm_rope_t kc {label}")
            raise SystemExit(1)
        rvc = rvc.reshape(kv_heads, max_seq, hd)
        gvc = gvc.reshape(kv_heads, hd, max_seq)
        want_vc = t_v(rvc)   # original layout -> [kv][hd][pos]
        if not _eq(gvc, want_vc):
            bad = np.argwhere(gvc.view("u4") != want_vc.view("u4"))
            print(f"FAIL qk_norm_rope_t vc {label}: {len(bad)} mismatches, "
                  f"first {tuple(bad[0])}")
            raise SystemExit(1)
        print(f"PASS qk_norm_rope_t bit-exact q+k+kc+vc(transposed)  {label}")


def test_qk_batch_t(m_ref, m_new, rng):
    for heads, kv_heads, hd, max_seq, base_pos, B, off in (
            (3, 2, 32, 16, 5, 4, 0),
            (4, 2, 128, 32, 9, 4, 0),
            (8, 2, 64, 32, 0, 4, 0),
            (4, 2, 128, 32, 9, 4, 16),   # non-zero arena offsets
    ):
        eps = np.float32(1e-6)
        q = rng.standard_normal((B, heads, hd)).astype(np.float32)
        k = rng.standard_normal((B, kv_heads, hd)).astype(np.float32)
        v = rng.standard_normal((B, kv_heads, hd)).astype(np.float32)
        qn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
        kn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
        cs = (rng.random((B, hd // 2)).astype(np.float32) * 6.283)
        sn = (rng.random((B, hd // 2)).astype(np.float32) * 6.283)
        rq, rk, rkc, rvc = run_qk_batch(m_ref, "qk_norm_rope_batch", q, k, v, qn,
                                        kn, cs, sn, heads, kv_heads, hd, max_seq,
                                        base_pos, off, eps)
        gq, gk, gkc, gvc = run_qk_batch(m_new, "qk_norm_rope_batch_t", q, k, v, qn,
                                        kn, cs, sn, heads, kv_heads, hd, max_seq,
                                        base_pos, off, eps)
        label = (f"heads={heads} kv={kv_heads} hd={hd} max_seq={max_seq} "
                 f"base_pos={base_pos} B={B} off={off}")
        if not _eq(gq, rq) or not _eq(gk, rk):
            print(f"FAIL qk_norm_rope_batch_t q/k {label}")
            raise SystemExit(1)
        if not _eq(gkc, rkc):
            print(f"FAIL qk_norm_rope_batch_t kc {label}")
            raise SystemExit(1)
        rvc = rvc.reshape(kv_heads, max_seq, hd)
        gvc = gvc.reshape(kv_heads, hd, max_seq)
        want_vc = t_v(rvc)
        if not _eq(gvc, want_vc):
            bad = np.argwhere(gvc.view("u4") != want_vc.view("u4"))
            print(f"FAIL qk_norm_rope_batch_t vc {label}: {len(bad)} mismatches, "
                  f"first {tuple(bad[0])}")
            raise SystemExit(1)
        # also equal to B single-token qk_norm_rope_t runs
        for t in range(B):
            sq, sk, skc, svc = run_qk(m_new, "qk_norm_rope_t", q[t].copy(), k[t].copy(),
                                      v[t].copy(), qn, kn, cs[t].copy(), sn[t].copy(),
                                      heads, kv_heads, hd, max_seq, base_pos + t,
                                      off, eps)
            svc = svc.reshape(kv_heads, hd, max_seq)
            slot = base_pos + t
            if not (_eq(sq, gq[t]) and _eq(sk, gk[t])
                    and _eq(skc[:, slot], gkc[:, slot])
                    and _eq(svc[:, :, slot], gvc[:, :, slot])):
                print(f"FAIL qk_norm_rope_batch_t vs per-token tok={t} {label}")
                raise SystemExit(1)
        print(f"PASS qk_norm_rope_batch_t bit-exact q+k+kc+vc(transposed)  {label}")


# ---------------------------------------------------------------------------
# GPU timing (GPUStartTime/GPUEndTime, reps per cb, interleaved pairs)
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, params, grid, threads, reps, commit=True):
    cb = tk._send(m.queue, "commandBuffer", tk.c_void_p, [])
    pso = m._pipeline(name)
    for _ in range(reps):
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
    if commit:
        tk._send(cb, "commit", None, [])
        tk._send(cb, "waitUntilCompleted", None, [])
    return cb


def _gpu_one(m, name, buffers, params, grid, threads, reps):
    cb = _encode_cb(m, name, buffers, params, grid, threads, reps)
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def _gpu_pair_time(m_a, name_a, b_a, p_a, m_b, name_b, b_b, p_b, grid, threads,
                   reps=30, pairs=21):
    m_a.run(name_a, b_a, p_a, grid, threads)   # build pipelines
    m_b.run(name_b, b_b, p_b, grid, threads)
    _encode_cb(m_a, name_a, b_a, p_a, grid, threads, reps)   # warm
    _encode_cb(m_b, name_b, b_b, p_b, grid, threads, reps)
    ta, tb = [], []
    for i in range(pairs):
        if i % 2 == 0:
            ta.append(_gpu_one(m_a, name_a, b_a, p_a, grid, threads, reps))
            tb.append(_gpu_one(m_b, name_b, b_b, p_b, grid, threads, reps))
        else:
            tb.append(_gpu_one(m_b, name_b, b_b, p_b, grid, threads, reps))
            ta.append(_gpu_one(m_a, name_a, b_a, p_a, grid, threads, reps))
    return ta, tb


def _stat(x):
    x = np.asarray(x) * 1e6
    return float(np.median(x)), float(np.percentile(x, 10)), float(np.min(x))


def bench(m_ref, m_new, rng, heads=16, kv_heads=8, hd=128, max_seq=1024,
          positions=(64, 256, 512), reps=40, pairs=31):
    grid, threads = (heads, 1, 1), (128, 1, 1)
    summary = []
    for pos in positions:
        kc, vc = rand_kv(rng, kv_heads, max_seq, hd)
        vc_t = t_v(vc)
        kc_t = t_v(kc)
        q = rng.standard_normal((heads, hd)).astype(np.float32)
        params = attn_params(heads, kv_heads, hd, max_seq, pos)
        b_ref = attn_buffers(m_ref, q, kc, vc, heads, hd, max_seq)
        b_t = attn_buffers(m_new, q, kc, vc_t, heads, hd, max_seq)
        b_tk = attn_buffers(m_new, q, kc_t, vc_t, heads, hd, max_seq)

        # bench-shape sanity: bit-exact on the exact timed inputs
        run_attn(m_ref, "attn_decode_quantize", b_ref, params, heads)
        run_attn(m_new, "attn_decode_quantize_t", b_t, params, heads)
        run_attn(m_new, "attn_decode_quantize_tkv", b_tk, params, heads)
        ref = read_attn(m_ref, b_ref, heads, hd, max_seq, pos)
        compare_attn(f"bench-shape pos={pos} [t]", ref,
                     read_attn(m_new, b_t, heads, hd, max_seq, pos))
        compare_attn(f"bench-shape pos={pos} [tkv]", ref,
                     read_attn(m_new, b_tk, heads, hd, max_seq, pos))

        ta, tb = _gpu_pair_time(m_ref, "attn_decode_quantize", b_ref, params,
                                m_new, "attn_decode_quantize_t", b_t, params,
                                grid, threads, reps=reps, pairs=pairs)
        ta2, tc = _gpu_pair_time(m_ref, "attn_decode_quantize", b_ref, params,
                                 m_new, "attn_decode_quantize_tkv", b_tk, params,
                                 grid, threads, reps=reps, pairs=pairs)
        # This machine shares the GPU with other work, so the per-cb GPU time
        # is bimodal (clean vs contended). p10/min is the clean-mode estimate;
        # the median is reported alongside.
        mr, pr, nr = _stat(ta)
        mt, pt, nt = _stat(tb)
        mk, pk, nk = _stat(tc)
        print(f"  pos={pos:<4} n={pos + 1:<4}")
        print(f"    attn_decode_quantize        median {mr:7.2f}  p10 {pr:7.2f}  min {nr:7.2f} us")
        print(f"    attn_decode_quantize_t      median {mt:7.2f}  p10 {pt:7.2f}  min {nt:7.2f} us  "
              f"(p10 {pr / pt:.3f}x)")
        print(f"    attn_decode_quantize_tkv    median {mk:7.2f}  p10 {pk:7.2f}  min {nk:7.2f} us  "
              f"(p10 {pr / pk:.3f}x)")
        summary.append((pos, pr, pt, pk))
    return summary


# ---------------------------------------------------------------------------
# Diagnostic: split the kernel into score+softmax / output+softmax by making
# the other loop iterate zero times (in-memory source surgery, not a
# deliverable kernel, not bit-exact). Tells which phase is the bottleneck.
# ---------------------------------------------------------------------------
def phase_split(m_ref, m_new, rng, heads=16, kv_heads=8, hd=128, max_seq=1024,
                positions=(64, 256, 512), reps=40, pairs=25):
    base_src = (HERE / "kernels.msl").read_text()
    t_src = (HERE / "kernels_kvt_proto.msl").read_text()

    def no_out(src):
        return src.replace("for (uint d = tid; d < head_dim; d += 128) {",
                           "for (uint d = tid; d < 0u; d += 128) {")

    def no_score(src):
        return src.replace("for (uint t = sgrp; t < n; t += 16) {",
                           "for (uint t = sgrp; t < 0u; t += 16) {")

    m_b_noout = tk.Metal(no_out(base_src))
    m_t_noout = tk.Metal(no_out(t_src))
    m_b_nosc = tk.Metal(no_score(base_src))
    m_t_nosc = tk.Metal(no_score(t_src))
    grid, threads = (heads, 1, 1), (128, 1, 1)

    def t10(m, name, bufs, params):
        v = [_gpu_one(m, name, bufs, params, grid, threads, reps) for _ in range(pairs)]
        return float(np.percentile(np.asarray(v) * 1e6, 10))

    for pos in positions:
        kc, vc = rand_kv(rng, kv_heads, max_seq, hd)
        q = rng.standard_normal((heads, hd)).astype(np.float32)
        params = attn_params(heads, kv_heads, hd, max_seq, pos)
        bb = attn_buffers(m_ref, q, kc, vc, heads, hd, max_seq)
        bt = attn_buffers(m_new, q, kc, t_v(vc), heads, hd, max_seq)
        full_b = t10(m_ref, "attn_decode_quantize", bb, params)
        full_t = t10(m_new, "attn_decode_quantize_t", bt, params)
        noout_b = t10(m_b_noout, "attn_decode_quantize", bb, params)
        noout_t = t10(m_t_noout, "attn_decode_quantize_t", bt, params)
        nosc_b = t10(m_b_nosc, "attn_decode_quantize", bb, params)
        nosc_t = t10(m_t_nosc, "attn_decode_quantize_t", bt, params)
        print(f"  pos={pos:<4} (p10 us)")
        print(f"    base: full {full_b:6.1f} | score+softmax {noout_b:6.1f} | "
              f"output+softmax {nosc_b:6.1f}")
        print(f"    t   : full {full_t:6.1f} | score+softmax {noout_t:6.1f} | "
              f"output+softmax {nosc_t:6.1f}")


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_new = tk.Metal((HERE / "kernels_kvt_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: attn_decode_quantize_t / _tkv vs attn_decode_quantize ==")
    print("   (KV written by kernels.msl qk_norm_rope, transposed in Python)")
    test_attn_bit_exact(m_ref, m_new, rng)
    print("PASS all attn_decode_quantize_t / _tkv bit-exact cases")

    print()
    print("== bit-exact: qk_norm_rope_t / qk_norm_rope_batch_t writers ==")
    test_qk_t(m_ref, m_new, rng)
    test_qk_batch_t(m_ref, m_new, rng)

    print()
    print("== GPU time: heads=16 kv=8 hd=128 max_seq=1024 ==")
    print("  metric: MTLCommandBuffer GPUStartTime/GPUEndTime, 40 dispatches per cb, "
          "31 interleaved pairs; p10 = clean-mode estimate (GPU shared with other work)")
    res = bench(m_ref, m_new, rng)
    print()
    tot_ref = sum(r[1] for r in res)
    tot_t = sum(r[2] for r in res)
    tot_tk = sum(r[3] for r in res)
    print(f"  sum over pos (p10): base {tot_ref:.2f} us, t {tot_t:.2f} us "
          f"({tot_ref / tot_t:.3f}x), tkv {tot_tk:.2f} us ({tot_ref / tot_tk:.3f}x)")
    print(f"  per-token (28 layers x 3 pos): base {tot_ref * 28:.1f} us, "
          f"t {tot_t * 28:.1f} us, tkv {tot_tk * 28:.1f} us")

    print()
    print("== phase split (diagnostic: one loop forced to 0 iterations) ==")
    phase_split(m_ref, m_new, rng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
