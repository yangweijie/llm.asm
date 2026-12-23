#!/usr/bin/env python3
"""Prefill residual+rmsnorm fusion prototype (kernels_rqb_fuse_proto.msl)
vs the production pair in kernels.msl:

    vec_add (4*n floats, 64 thr/tg)  ->  rmsnorm_quantize_rows (4 rows,
    256 thr/row, 8 simdgroups, as dispatched by k_rqb in host.S)
        vs
    residual_rmsnorm_quantize_rows (1 dispatch, grid (4,1,1) x (256,1,1))

1. Bit-exactness: whole-buffer byte comparison of res, add, w, o, xq
   (including prefix/tail sentinels, xq_stride padding and scales) for
   n = 64 / 1024 / 3072, 4 rows, custom offsets + xq_stride, zero blocks,
   tiny-amax blocks and a residual that cancels the add to exact zero.
2. GPU time: MTLCommandBuffer GPUStartTime/GPUEndTime, 50 back-to-back
   repetitions inside one command buffer, alternating pairs, median (plus
   p25/min), 2 dispatches vs 1 fused dispatch at n = 1024 and n = 3072.

Usage: python3 test_rqb_fuse_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse the Metal ctypes harness)

MSL_REF = HERE / "kernels.msl"
MSL_PROTO = HERE / "kernels_rqb_fuse_proto.msl"

SENT = 0xA5
ROWS = 4
TAIL = 32
FUSED_NAME = "residual_rmsnorm_quantize_rows"
REF_RQ_NAME = "rmsnorm_quantize_rows"
REF_VEC_NAME = "vec_add"
REF_RQ_THREADS = 256        # k_rqb in host.S dispatches rmsnorm_quantize_rows with t256


def _align64(x):
    return (x + 63) & ~63


def _q_row_len(n):
    """q8_0 row length in bytes: n int8 + n/32 fp32 scales."""
    return n + (n // 32) * 4


def _wrap(prefix, body, tail=TAIL):
    return bytes([SENT]) * prefix + body + bytes([SENT]) * tail


def _rand_bytes(rng, n):
    return rng.integers(0, 256, n, dtype=np.uint8).tobytes()


# ---------------------------------------------------------------------------
# dispatch helpers (params mirror host.S k_vec_add_b / k_rqb)
# ---------------------------------------------------------------------------
def run_vec_add_ref(m, res_buf, add_buf, res_off, add_off, n, rows=ROWS):
    n_total = rows * n
    m.run(REF_VEC_NAME, [res_buf, add_buf],
          [c_uint64(res_off), c_uint64(add_off), c_uint(n_total)],
          ((n_total + 63) // 64, 1, 1), (64, 1, 1))


def run_rmsnorm_quantize_rows_ref(m, x_buf, w_buf, o_buf, q_buf,
                                  x_off, w_off, o_off, q_off, n, eps,
                                  xq_stride, rows=ROWS,
                                  threads=REF_RQ_THREADS):
    m.run(REF_RQ_NAME, [x_buf, w_buf, o_buf, q_buf],
          [c_uint64(x_off), c_uint64(w_off), c_uint64(o_off), c_uint64(q_off),
           c_uint(n), c_float(float(eps)), c_uint(xq_stride)],
          (rows, 1, 1), (threads, 1, 1))


def run_residual_fused(m, res_buf, add_buf, w_buf, o_buf, q_buf,
                       res_off, add_off, w_off, o_off, q_off, n, eps,
                       xq_stride, rows=ROWS, threads=256):
    m.run(FUSED_NAME, [res_buf, add_buf, w_buf, o_buf, q_buf],
          [c_uint64(res_off), c_uint64(add_off), c_uint64(w_off),
           c_uint64(o_off), c_uint64(q_off), c_uint(n), c_float(float(eps)),
           c_uint(xq_stride)],
          (rows, 1, 1), (threads, 1, 1))


# ---------------------------------------------------------------------------
# failure reporting
# ---------------------------------------------------------------------------
def _report_diff(label, name, ref, got, kind=None, off=0, count=0, q_off=0):
    bad = [k for k in range(min(len(ref), len(got))) if ref[k] != got[k]]
    print(f"FAIL {label}: buffer '{name}' differs in {len(bad)} bytes "
          f"(len ref {len(ref)} got {len(got)}), "
          f"first at byte {bad[0] if bad else -1}")
    if not bad:
        return
    if kind == "f32":
        r = np.frombuffer(ref, dtype=np.float32, count=count, offset=off)
        g = np.frombuffer(got, dtype=np.float32, count=count, offset=off)
        m = np.flatnonzero(r.view("u4") != g.view("u4"))
        if len(m):
            i = int(m[0])
            print(f"  f32[{i}] at byte {off + 4 * i}: ref {r[i]!r} got {g[i]!r}")
    elif kind == "q":
        rq = np.frombuffer(ref, dtype=np.int8, count=count, offset=q_off)
        gq = np.frombuffer(got, dtype=np.int8, count=count, offset=q_off)
        m = np.flatnonzero(rq != gq)
        if len(m):
            i = int(m[0])
            print(f"  q[{i}]: ref {rq[i]} got {gq[i]}")


# ---------------------------------------------------------------------------
# 1. bit-exactness
# ---------------------------------------------------------------------------
def _make_residual_inputs(rng, n, zero_blocks, rows=ROWS):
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
        # row 3: residual cancels add to exact zero on the first block
        res[3, 0:32] = np.float32(1.5)
        add[3, 0:32] = np.float32(-1.5)
    return res, add, w


def check_residual(m_ref, m_proto, rng, n, eps=None,
                   offs=(0, 0, 0, 0, 0), xq_extra=0, zero_blocks=False,
                   rows=ROWS, fused_threads=256):
    res_off, add_off, w_off, o_off, q_off = offs
    xq_stride = _align64(_q_row_len(n)) + xq_extra
    res, add, w = _make_residual_inputs(rng, n, zero_blocks, rows)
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
                       xq_stride, rows, fused_threads)
    got = [m_proto.read(b, len(x)) for b, x in
           ((rb2, res_all), (ab2, add_all), (wb2, w_all), (ob2, o_all),
            (qb2, q_all))]

    label = (f"{FUSED_NAME} n={n} rows={rows} xq_stride={xq_stride} "
             f"eps={float(eps):.3e} offs={offs} thr={fused_threads}"
             f"{' zero/tiny-blocks' if zero_blocks else ''}")
    kinds = (("res", "f32", rows * n, res_off),
             ("add", "f32", rows * n, add_off),
             ("w", "f32", n, w_off),
             ("o", "f32", rows * n, o_off),
             ("xq", "q", n, q_off))
    ok = True
    for (name, kind, count, off), r, g in zip(kinds, ref, got):
        if r != g:
            ok = False
            if name == "xq":
                for row in range(rows):
                    ro = q_off + row * xq_stride
                    seg_r = r[ro:ro + xq_stride]
                    seg_g = g[ro:ro + xq_stride]
                    if seg_r != seg_g:
                        full_r = bytes(ro) + seg_r
                        full_g = bytes(ro) + seg_g
                        _report_diff(label, f"xq[row {row}]", full_r, full_g,
                                     kind="q", off=row * n, count=n, q_off=ro)
            else:
                _report_diff(label, name, r, g, kind=kind, off=off,
                             count=count)
    if not ok:
        raise SystemExit(1)
    print(f"PASS {label} (res/add/w/o/xq + padding + sentinels bit-exact)")


def check_sweep(m_ref, m_proto, rng, n, eps, offs, xq_extra=64, rows=ROWS):
    """Extra: fused kernel must stay bit-exact for other threadgroup sizes
    (tgsize is read from threads_per_threadgroup, nsg = tgsize >> 5)."""
    res_off, add_off, w_off, o_off, q_off = offs
    xq_stride = _align64(_q_row_len(n)) + xq_extra
    res, add, w = _make_residual_inputs(rng, n, True, rows)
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
    for threads in (32, 64, 128, 256, 512):
        rb2, ab2, wb2, ob2, qb2 = (m_proto.buffer(x) for x in
                                   (res_all, add_all, w_all, o_all, q_all))
        run_residual_fused(m_proto, rb2, ab2, wb2, ob2, qb2,
                           res_off, add_off, w_off, o_off, q_off, n, eps,
                           xq_stride, rows, threads)
        got = [m_proto.read(b, len(x)) for b, x in
               ((rb2, res_all), (ab2, add_all), (wb2, w_all), (ob2, o_all),
                (qb2, q_all))]
        for (name, r, g) in zip(("res", "add", "w", "o", "xq"), ref, got):
            if r != g:
                print(f"FAIL sweep n={n} threads={threads}: buffer '{name}' differs")
                raise SystemExit(1)
        print(f"PASS sweep n={n} threads={threads} (nsg={threads // 32}) "
              f"zero/tiny-blocks bit-exact")


# ---------------------------------------------------------------------------
# 2. GPU timing: 50 dispatches inside one command buffer, alternating pairs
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


def bench_residual(m_ref, m_proto, rng, n, rows=ROWS, reps=50, pairs=31):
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
            _enc_dispatch(m_ref, cb, REF_VEC_NAME, [rb, ab], p_vec,
                          vec_grid, (64, 1, 1))
            _enc_dispatch(m_ref, cb, REF_RQ_NAME,
                          [rb, wb, ob, qb], p_rq, rq_grid,
                          (REF_RQ_THREADS, 1, 1))
        return enc, keep

    def make_fused():
        rb, ab = m_proto.buffer(res), m_proto.buffer(add)
        wb = m_proto.buffer(w)
        ob = m_proto.buffer(bytes(n_total * 4))
        qb = m_proto.buffer(bytes(rows * xq_stride))
        keep = [rb, ab, wb, ob, qb]

        def enc(cb):
            _enc_dispatch(m_proto, cb, FUSED_NAME,
                          [rb, ab, wb, ob, qb], p_fused, rq_grid, (256, 1, 1))
        return enc, keep

    def make_vec_only():
        rb, ab = m_ref.buffer(res), m_ref.buffer(add)
        keep = [rb, ab]

        def enc(cb):
            _enc_dispatch(m_ref, cb, REF_VEC_NAME, [rb, ab], p_vec,
                          vec_grid, (64, 1, 1))
        return enc, keep

    def make_rq_only():
        rb, wb = m_ref.buffer(res), m_ref.buffer(w)
        ob = m_ref.buffer(bytes(n_total * 4))
        qb = m_ref.buffer(bytes(rows * xq_stride))
        keep = [rb, wb, ob, qb]

        def enc(cb):
            _enc_dispatch(m_ref, cb, REF_RQ_NAME,
                          [rb, wb, ob, qb], p_rq, rq_grid,
                          (REF_RQ_THREADS, 1, 1))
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
    print(f"  rmsnorm_quantize_rows alone (256 thr/row)     : {_fmt(rq_s)}")
    print(f"  vec_add + rmsnorm_quantize_rows (2 disp)      : {_fmt(ref_s)}")
    print(f"  residual_rmsnorm_quantize_rows (1 disp)       : {_fmt(fus_s)}  "
          f"{_ratio(ref_s, fus_s)}")
    return ref_s, fus_s


def main() -> int:
    m_ref = tk.Metal(MSL_REF.read_text())
    m_proto = tk.Metal(MSL_PROTO.read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: residual_rmsnorm_quantize_rows vs "
          "vec_add -> rmsnorm_quantize_rows (256 thr/row) ==")
    for n in (64, 1024, 3072):
        check_residual(m_ref, m_proto, rng, n)
    check_residual(m_ref, m_proto, rng, 1024, offs=(8, 12, 4, 16, 64))
    check_residual(m_ref, m_proto, rng, 3072, eps=np.float32(1e-5),
                   offs=(4, 8, 12, 20, 128), xq_extra=64)
    check_residual(m_ref, m_proto, rng, 64, offs=(64, 32, 16, 48, 96),
                   xq_extra=128, zero_blocks=True)
    check_residual(m_ref, m_proto, rng, 1024, zero_blocks=True)
    check_residual(m_ref, m_proto, rng, 3072, offs=(0, 0, 0, 0, 32),
                   zero_blocks=True)
    check_residual(m_ref, m_proto, rng, 1024, eps=np.float32(1e-6),
                   offs=(12, 4, 8, 24, 192), xq_extra=192, zero_blocks=True)
    check_sweep(m_ref, m_proto, rng, 1024, np.float32(1e-6),
                offs=(8, 16, 4, 32, 64))

    print("\n== GPU time (GPUStartTime/GPUEndTime, 50 reps/cb, "
          "alternating pairs) ==")
    bench_residual(m_ref, m_proto, rng, n=1024)
    bench_residual(m_ref, m_proto, rng, n=3072)
    return 0


if __name__ == "__main__":
    sys.exit(main())
