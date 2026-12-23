#!/usr/bin/env python3
"""4-token prefill batch-path fused-kernel prototypes
(kernels_batch_fuse_proto.msl) vs the existing kernels.msl kernels.

1. Bit-exactness (whole-buffer bytes, including prefix/tail sentinel bytes):
   - silu_mul_quantize_batch == silu_mul_batch -> quantize_q8_0_batch
     at hidden = 1024 / 3072, 4 rows, production stride (2*hidden) and custom
     offsets / stride / xq_stride, random values, all-zero blocks and
     tiny-amax blocks (amax < 2^-121 path). Compares the gate/up buffer and
     the xq buffer (bytes + scales + row padding).
   - residual_rmsnorm_quantize_rows == vec_add -> rmsnorm_quantize_rows
     at n = 1024 / 3072, 4 rows, production xq_stride and custom offsets /
     xq_stride, random values, zero/tiny updated blocks. Compares res, add,
     w, o and the xq buffer.
2. GPU time: MTLCommandBuffer GPUStartTime/GPUEndTime over 50 back-to-back
   repetitions in ONE command buffer, alternating order per pair, median:
   - silu_mul_batch + quantize_q8_0_batch (2 dispatches) vs 1 fused dispatch
     at hidden = 3072, 4 rows
   - vec_add + rmsnorm_quantize_rows (2 dispatches) vs 1 fused dispatch
     at n = 1024 and 3072, 4 rows

Usage: python3 test_batch_fuse_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse the Metal ctypes harness)

SENT = 0xA5
ROWS = 4
TAIL = 32


def _align64(x):
    return (x + 63) & ~63


def _q_row_len(K):
    """q8_0 row length in bytes: K int8 + K/32 fp32 scales."""
    return K + (K // 32) * 4


def _wrap(prefix, body, tail=TAIL):
    return bytes([SENT]) * prefix + body + bytes([SENT]) * tail


def _rand_bytes(rng, n):
    return rng.integers(0, 256, n, dtype=np.uint8).tobytes()


# ---------------------------------------------------------------------------
# dispatch helpers
# ---------------------------------------------------------------------------
def run_silu_batch_ref(m, g_buf, q_buf, g_off, q_off, hidden, stride,
                       xq_stride, rows=ROWS):
    """Reference pair: silu_mul_batch then quantize_q8_0_batch."""
    n = rows * hidden
    m.run("silu_mul_batch", [g_buf],
          [c_uint64(g_off), c_uint(n), c_uint(hidden), c_uint(stride)],
          ((n + 63) // 64, 1, 1), (64, 1, 1))
    m.run("quantize_q8_0_batch", [g_buf, q_buf],
          [c_uint64(g_off), c_uint64(q_off), c_uint(hidden),
           c_uint(stride * 4), c_uint(xq_stride)],
          (rows * (hidden // 32), 1, 1), (32, 1, 1))


def run_silu_fused(m, g_buf, q_buf, g_off, q_off, hidden, stride,
                   xq_stride, rows=ROWS):
    m.run("silu_mul_quantize_batch", [g_buf, q_buf],
          [c_uint64(g_off), c_uint64(q_off), c_uint(hidden), c_uint(stride),
           c_uint(hidden), c_uint(xq_stride)],
          (rows * (hidden // 32), 1, 1), (32, 1, 1))


def run_vec_add_ref(m, res_buf, add_buf, res_off, add_off, n, rows=ROWS):
    n_total = rows * n
    m.run("vec_add", [res_buf, add_buf],
          [c_uint64(res_off), c_uint64(add_off), c_uint(n_total)],
          ((n_total + 63) // 64, 1, 1), (64, 1, 1))


def run_rmsnorm_quantize_rows_ref(m, x_buf, w_buf, o_buf, q_buf,
                                  x_off, w_off, o_off, q_off, n, eps,
                                  xq_stride, rows=ROWS):
    m.run("rmsnorm_quantize_rows", [x_buf, w_buf, o_buf, q_buf],
          [c_uint64(x_off), c_uint64(w_off), c_uint64(o_off), c_uint64(q_off),
           c_uint(n), c_float(float(eps)), c_uint(xq_stride)],
          (rows, 1, 1), (32, 1, 1))


def run_residual_fused(m, res_buf, add_buf, w_buf, o_buf, q_buf,
                       res_off, add_off, w_off, o_off, q_off, n, eps,
                       xq_stride, rows=ROWS, threads=128):
    m.run("residual_rmsnorm_quantize_rows",
          [res_buf, add_buf, w_buf, o_buf, q_buf],
          [c_uint64(res_off), c_uint64(add_off), c_uint64(w_off),
           c_uint64(o_off), c_uint64(q_off), c_uint(n), c_float(float(eps)),
           c_uint(xq_stride)],
          (rows, 1, 1), (threads, 1, 1))


# ---------------------------------------------------------------------------
# failure reporting
# ---------------------------------------------------------------------------
def _report_diff(label, name, ref, got, kind=None, off=0, n=0, q_off=0):
    bad = [k for k in range(min(len(ref), len(got))) if ref[k] != got[k]]
    print(f"FAIL {label}: buffer '{name}' differs in {len(bad)} bytes "
          f"(len ref {len(ref)} got {len(got)}), "
          f"first at byte {bad[0] if bad else -1}")
    if not bad:
        return
    if kind == "f32":
        r = np.frombuffer(ref, dtype=np.float32, count=n, offset=off)
        g = np.frombuffer(got, dtype=np.float32, count=n, offset=off)
        m = np.flatnonzero(r.view("u4") != g.view("u4"))
        if len(m):
            i = int(m[0])
            print(f"  f32[{i}] at byte {off + 4 * i}: ref {r[i]!r} got {g[i]!r}")
    elif kind == "q":
        rq = np.frombuffer(ref, dtype=np.int8, count=n, offset=q_off)
        gq = np.frombuffer(got, dtype=np.int8, count=n, offset=q_off)
        m = np.flatnonzero(rq != gq)
        if len(m):
            i = int(m[0])
            print(f"  q[{i}]: ref {rq[i]} got {gq[i]}")
        rs = np.frombuffer(ref, dtype=np.float32, count=n // 32, offset=q_off + n)
        gs = np.frombuffer(got, dtype=np.float32, count=n // 32, offset=q_off + n)
        m = np.flatnonzero(rs.view("u4") != gs.view("u4"))
        if len(m):
            i = int(m[0])
            print(f"  scale[{i}]: ref {rs[i]!r} got {gs[i]!r}")
    else:
        k = bad[0]
        print(f"  byte {k}: ref {ref[k]:#04x} got {got[k]:#04x}")
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# 1a. silu_mul_quantize_batch bit-exactness
# ---------------------------------------------------------------------------
def check_silu(m_ref, m_proto, rng, hidden, g_off=0, q_off=0, stride_extra=0,
               xq_extra=0, zero_blocks=False, rows=ROWS):
    stride = 2 * hidden + stride_extra
    xq_stride = _align64(_q_row_len(hidden)) + xq_extra

    # gate at row*stride .. +hidden, up at +hidden .. +2*hidden (production
    # layout of bo_gu); any stride padding is random and must stay untouched.
    buf = (rng.standard_normal(rows * stride) * 2.0).astype(np.float32)
    up = rng.standard_normal((rows, hidden)).astype(np.float32)
    for r in range(rows):
        buf[r * stride + hidden:r * stride + 2 * hidden] = up[r]
    if zero_blocks:
        # token 0: all-zero block (amax == 0 path, gate and up zero)
        buf[0 * stride + 32:0 * stride + 64] = 0.0
        buf[0 * stride + hidden + 32:0 * stride + hidden + 64] = 0.0
        # token 1: tiny-amax block (amax < 2^-121 path)
        buf[1 * stride:1 * stride + 32] = np.float32(1e-38)
        buf[1 * stride + hidden:1 * stride + hidden + 32] = np.float32(1.0)
        # token 2: huge negative gate (fast_expf clamp) and -0.0 gate
        buf[2 * stride + 64:2 * stride + 96] = np.float32(-1000.0)
        buf[2 * stride + 96:2 * stride + 128] = np.float32(-0.0)
        # token 3: large-amax block (normal amax path, v*invs)
        buf[3 * stride + 128:3 * stride + 160] = np.float32(50.0)

    g_all = _wrap(g_off, buf.tobytes())
    q_all = _wrap(q_off, _rand_bytes(rng, rows * xq_stride))

    gb = m_ref.buffer(g_all)
    qb = m_ref.buffer(q_all)
    run_silu_batch_ref(m_ref, gb, qb, g_off, q_off, hidden, stride,
                       xq_stride, rows)
    ref_g = m_ref.read(gb, len(g_all))
    ref_q = m_ref.read(qb, len(q_all))

    gb2 = m_proto.buffer(g_all)
    qb2 = m_proto.buffer(q_all)
    run_silu_fused(m_proto, gb2, qb2, g_off, q_off, hidden, stride,
                   xq_stride, rows)
    got_g = m_proto.read(gb2, len(g_all))
    got_q = m_proto.read(qb2, len(q_all))

    label = (f"silu_mul_quantize_batch hidden={hidden} rows={rows} "
             f"stride={stride} xq_stride={xq_stride} g_off={g_off} "
             f"q_off={q_off}{' zero/tiny-blocks' if zero_blocks else ''}")
    if got_g != ref_g:
        _report_diff(label, "gate/up", ref_g, got_g)
    if got_q != ref_q:
        _report_diff(label, "xq", ref_q, got_q, kind="q",
                     off=q_off, n=hidden, q_off=q_off)
    print(f"PASS {label} (gate/up + xq + padding + sentinels bit-exact)")


# ---------------------------------------------------------------------------
# 1b. residual_rmsnorm_quantize_rows bit-exactness
# ---------------------------------------------------------------------------
def check_residual(m_ref, m_proto, rng, n, eps=None,
                   offs=(0, 0, 0, 0, 0), xq_extra=0, zero_blocks=False,
                   rows=ROWS):
    res_off, add_off, w_off, o_off, q_off = offs
    xq_stride = _align64(_q_row_len(n)) + xq_extra
    res = (rng.standard_normal((rows, n)) * 0.8).astype(np.float32)
    add = (rng.standard_normal((rows, n)) * 0.8).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    if zero_blocks:
        # row 1: updated block all zero (amax == 0 path)
        res[1, n // 2:n // 2 + 32] = 0.0
        add[1, n // 2:n // 2 + 32] = 0.0
        # row 2: updated block tiny (amax < 2^-121 path after norm)
        res[2, 32:64] = np.float32(1e-39)
        add[2, 32:64] = np.float32(0.0)
        # row 3: residual cancels add to exactly zero
        res[3, 0:32] = np.float32(1.5)
        add[3, 0:32] = np.float32(-1.5)
    if eps is None:
        eps = np.float32(10.0 ** rng.uniform(-7.0, -5.0))

    res_all = _wrap(res_off, res.tobytes())
    add_all = _wrap(add_off, add.tobytes())
    w_all = _wrap(w_off, w.tobytes())
    o_all = _wrap(o_off, _rand_bytes(rng, rows * n * 4))
    q_all = _wrap(q_off, _rand_bytes(rng, rows * xq_stride))

    rb, ab, wb, ob, qb = (m_ref.buffer(x) for x in
                          (res_all, add_all, w_all, o_all, q_all))
    run_vec_add_ref(m_ref, rb, ab, res_off, add_off, n, rows)
    run_rmsnorm_quantize_rows_ref(m_ref, rb, wb, ob, qb,
                                  res_off, w_off, o_off, q_off, n, eps,
                                  xq_stride, rows)
    ref = [m_ref.read(b, len(x)) for b, x in
           ((rb, res_all), (ab, add_all), (wb, w_all), (ob, o_all),
            (qb, q_all))]

    rb2, ab2, wb2, ob2, qb2 = (m_proto.buffer(x) for x in
                               (res_all, add_all, w_all, o_all, q_all))
    run_residual_fused(m_proto, rb2, ab2, wb2, ob2, qb2,
                       res_off, add_off, w_off, o_off, q_off, n, eps,
                       xq_stride, rows)
    got = [m_proto.read(b, len(x)) for b, x in
           ((rb2, res_all), (ab2, add_all), (wb2, w_all), (ob2, o_all),
            (qb2, q_all))]

    label = (f"residual_rmsnorm_quantize_rows n={n} rows={rows} "
             f"xq_stride={xq_stride} eps={float(eps):.3e} offs={offs}"
             f"{' zero/tiny-blocks' if zero_blocks else ''}")
    kinds = (("res", "f32", rows * n, res_off),
             ("add", "f32", rows * n, add_off),
             ("w", "f32", n, w_off),
             ("o", "f32", rows * n, o_off),
             ("xq", "q", n, q_off))
    for (name, kind, count, off), r, g in zip(kinds, ref, got):
        if r != g:
            if name == "xq":
                # locate the first differing row for the q report
                for row in range(rows):
                    ro = q_off + row * xq_stride
                    seg_r = r[ro:ro + xq_stride]
                    seg_g = g[ro:ro + xq_stride]
                    if seg_r != seg_g:
                        full_r = bytes(ro) + seg_r
                        full_g = bytes(ro) + seg_g
                        _report_diff(label, f"xq[row {row}]", full_r, full_g,
                                     kind="q", off=row * n, n=n, q_off=ro)
            else:
                _report_diff(label, name, r, g, kind=kind, off=off,
                             n=count)
    print(f"PASS {label} (res/add/w/o/xq + padding + sentinels bit-exact)")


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
    r = np.median(np.asarray(ref_s) / np.asarray(fus_s))
    return (f"paired median speedup {r:.2f}x  "
            f"(saved {(np.median(ref_s) - np.median(fus_s)) * 1e6:.2f} us)")


def bench_silu_batch(m_ref, m_proto, rng, hidden=3072, rows=ROWS,
                     reps=50, pairs=31):
    stride = 2 * hidden
    xq_stride = _align64(_q_row_len(hidden))
    nb = hidden // 32
    # gate in [6, 12], up ~ 1: repeated in-place silu*mul over 50 reps stays
    # in a normal numeric range (no overflow / denormals).
    buf = np.zeros(rows * stride, np.float32)
    for r in range(rows):
        buf[r * stride:r * stride + hidden] = rng.uniform(6.0, 12.0, hidden)
        buf[r * stride + hidden:r * stride + 2 * hidden] = (
            1.0 + rng.uniform(-0.002, 0.002, hidden))
    g_all = buf.tobytes()
    q_len = rows * xq_stride

    p_silu = [c_uint64(0), c_uint(rows * hidden), c_uint(hidden), c_uint(stride)]
    p_quant = [c_uint64(0), c_uint64(0), c_uint(hidden), c_uint(stride * 4),
               c_uint(xq_stride)]
    p_fused = [c_uint64(0), c_uint64(0), c_uint(hidden), c_uint(stride),
               c_uint(hidden), c_uint(xq_stride)]
    silu_grid = ((rows * hidden + 63) // 64, 1, 1)
    q_grid = (rows * nb, 1, 1)

    def make_ref():
        gb = m_ref.buffer(g_all)
        qb = m_ref.buffer(bytes(q_len))
        keep = [gb, qb]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "silu_mul_batch", [gb], p_silu,
                          silu_grid, (64, 1, 1))
            _enc_dispatch(m_ref, cb, "quantize_q8_0_batch", [gb, qb], p_quant,
                          q_grid, (32, 1, 1))
        return enc, keep

    def make_fused():
        gb = m_proto.buffer(g_all)
        qb = m_proto.buffer(bytes(q_len))
        keep = [gb, qb]

        def enc(cb):
            _enc_dispatch(m_proto, cb, "silu_mul_quantize_batch", [gb, qb],
                          p_fused, q_grid, (32, 1, 1))
        return enc, keep

    def make_silu_only():
        gb = m_ref.buffer(g_all)
        keep = [gb]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "silu_mul_batch", [gb], p_silu,
                          silu_grid, (64, 1, 1))
        return enc, keep

    def make_quant_only():
        gb = m_ref.buffer(g_all)
        qb = m_ref.buffer(bytes(q_len))
        keep = [gb, qb]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "quantize_q8_0_batch", [gb, qb], p_quant,
                          q_grid, (32, 1, 1))
        return enc, keep

    ref_s, fus_s = _interleaved(m_ref, m_proto, make_ref, make_fused, reps, pairs)
    silu_s, _ = _interleaved(m_ref, m_proto, make_silu_only, make_silu_only,
                             reps, pairs)
    quant_s, _ = _interleaved(m_ref, m_proto, make_quant_only, make_quant_only,
                              reps, pairs)

    print(f"\nsilu path hidden={hidden} rows={rows} "
          f"(reps={reps}/cb, {len(ref_s)} samples each, GPU time median "
          f"[p25..min]):")
    print(f"  silu_mul_batch alone                          : {_fmt(silu_s)}")
    print(f"  quantize_q8_0_batch alone                     : {_fmt(quant_s)}")
    print(f"  silu_mul_batch + quantize_q8_0_batch (2 disp) : {_fmt(ref_s)}")
    print(f"  silu_mul_quantize_batch (1 dispatch)          : {_fmt(fus_s)}  "
          f"{_ratio(ref_s, fus_s)}")
    return ref_s, fus_s


def bench_residual_batch(m_ref, m_proto, rng, n=3072, rows=ROWS,
                         reps=50, pairs=31):
    eps = np.float32(1e-6)
    xq_stride = _align64(_q_row_len(n))
    res = (rng.standard_normal((rows, n)) * 0.8).astype(np.float32)
    add = (rng.standard_normal((rows, n)) * 0.8).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    n_total = rows * n

    p_vec = [c_uint64(0), c_uint64(0), c_uint(n_total)]
    p_rq = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0), c_uint(n),
            c_float(float(eps)), c_uint(xq_stride)]
    p_fused = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0),
               c_uint64(0), c_uint(n), c_float(float(eps)), c_uint(xq_stride)]
    vec_grid = ((n_total + 63) // 64, 1, 1)
    rq_grid = (rows, 1, 1)

    def make_ref():
        rb, ab = m_ref.buffer(res), m_ref.buffer(add)
        wb = m_ref.buffer(w)
        ob = m_ref.buffer(bytes(n_total * 4))
        qb = m_ref.buffer(bytes(rows * xq_stride))
        keep = [rb, ab, wb, ob, qb]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "vec_add", [rb, ab], p_vec,
                          vec_grid, (64, 1, 1))
            _enc_dispatch(m_ref, cb, "rmsnorm_quantize_rows",
                          [rb, wb, ob, qb], p_rq, rq_grid, (32, 1, 1))
        return enc, keep

    def make_fused():
        rb, ab = m_proto.buffer(res), m_proto.buffer(add)
        wb = m_proto.buffer(w)
        ob = m_proto.buffer(bytes(n_total * 4))
        qb = m_proto.buffer(bytes(rows * xq_stride))
        keep = [rb, ab, wb, ob, qb]

        def enc(cb):
            _enc_dispatch(m_proto, cb, "residual_rmsnorm_quantize_rows",
                          [rb, ab, wb, ob, qb], p_fused, rq_grid, (128, 1, 1))
        return enc, keep

    def make_vec_only():
        rb, ab = m_ref.buffer(res), m_ref.buffer(add)
        keep = [rb, ab]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "vec_add", [rb, ab], p_vec,
                          vec_grid, (64, 1, 1))
        return enc, keep

    def make_rq_only():
        rb, wb = m_ref.buffer(res), m_ref.buffer(w)
        ob = m_ref.buffer(bytes(n_total * 4))
        qb = m_ref.buffer(bytes(rows * xq_stride))
        keep = [rb, wb, ob, qb]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "rmsnorm_quantize_rows",
                          [rb, wb, ob, qb], p_rq, rq_grid, (32, 1, 1))
        return enc, keep

    ref_s, fus_s = _interleaved(m_ref, m_proto, make_ref, make_fused, reps, pairs)
    vec_s, _ = _interleaved(m_ref, m_proto, make_vec_only, make_vec_only,
                            reps, pairs)
    rq_s, _ = _interleaved(m_ref, m_proto, make_rq_only, make_rq_only,
                           reps, pairs)

    print(f"\nresidual path n={n} rows={rows} "
          f"(reps={reps}/cb, {len(ref_s)} samples each, GPU time median "
          f"[p25..min]):")
    print(f"  vec_add alone (4*n floats)                    : {_fmt(vec_s)}")
    print(f"  rmsnorm_quantize_rows alone                   : {_fmt(rq_s)}")
    print(f"  vec_add + rmsnorm_quantize_rows (2 disp)      : {_fmt(ref_s)}")
    print(f"  residual_rmsnorm_quantize_rows (1 disp)       : {_fmt(fus_s)}  "
          f"{_ratio(ref_s, fus_s)}")
    return ref_s, fus_s


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_proto = tk.Metal((HERE / "kernels_batch_fuse_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: silu_mul_quantize_batch vs "
          "silu_mul_batch -> quantize_q8_0_batch ==")
    for hidden in (1024, 3072):
        check_silu(m_ref, m_proto, rng, hidden)
    check_silu(m_ref, m_proto, rng, 1024, g_off=16, q_off=64)
    check_silu(m_ref, m_proto, rng, 3072, g_off=8, q_off=32, stride_extra=64,
               xq_extra=128)
    check_silu(m_ref, m_proto, rng, 1024, zero_blocks=True)
    check_silu(m_ref, m_proto, rng, 3072, g_off=12, q_off=96, zero_blocks=True)

    print("\n== bit-exact: residual_rmsnorm_quantize_rows vs "
          "vec_add -> rmsnorm_quantize_rows ==")
    for n in (1024, 3072):
        check_residual(m_ref, m_proto, rng, n)
    check_residual(m_ref, m_proto, rng, 1024, offs=(8, 12, 4, 16, 64))
    check_residual(m_ref, m_proto, rng, 3072, eps=np.float32(1e-5),
                   offs=(4, 8, 12, 20, 128), xq_extra=64)
    check_residual(m_ref, m_proto, rng, 1024, zero_blocks=True)
    check_residual(m_ref, m_proto, rng, 3072, offs=(0, 0, 0, 0, 32),
                   zero_blocks=True)

    print("\n== GPU time (GPUStartTime/GPUEndTime, 50 reps/cb, "
          "alternating pairs) ==")
    bench_silu_batch(m_ref, m_proto, rng, hidden=3072)
    bench_residual_batch(m_ref, m_proto, rng, n=1024)
    bench_residual_batch(m_ref, m_proto, rng, n=3072)
    return 0


if __name__ == "__main__":
    sys.exit(main())
