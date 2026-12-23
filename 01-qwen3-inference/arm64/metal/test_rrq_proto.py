#!/usr/bin/env python3
"""Multi-simdgroup residual_rmsnorm_quantize prototypes (kernels_rrq_proto.msl).

1. Bit-exactness: residual_rmsnorm_quantize_v2 (256 thr, nsg=8) and
   residual_rmsnorm_quantize_v3 (512 thr, nsg=16) vs the 128-thread
   residual_rmsnorm_quantize_128 (kernels.msl), byte-for-byte on all five
   buffers (res, add, w, o, q + scales) including prefix/tail sentinels.
   Covers n = 64 / 1024 / 3072, custom offsets, zero/tiny-amax blocks and
   residual cancellation (res + add == 0 exactly, all or half the blocks).
2. GPU time (MTLCommandBuffer GPUStartTime/GPUEndTime over 50 back-to-back
   dispatches in ONE command buffer, alternating pair order, median):
   128-thread original vs 256/512-thread variants at n = 1024 and n = 3072.

Usage: python3 test_rrq_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse the Metal ctypes harness)

SENT = 0xA5
TAIL = 32
VARIANTS = (
    ("residual_rmsnorm_quantize_v2", 256),
    ("residual_rmsnorm_quantize_v3", 512),
)


# ---------------------------------------------------------------------------
# dispatch helpers
# ---------------------------------------------------------------------------
def _residual_params(offs, n, eps):
    res_off, add_off, w_off, o_off, q_off = offs
    return [c_uint64(res_off), c_uint64(add_off), c_uint64(w_off),
            c_uint64(o_off), c_uint64(q_off), c_uint(n), c_float(float(eps))]


def run_residual(m, name, threads, bufs, offs, n, eps):
    m.run(name, bufs, _residual_params(offs, n, eps), (1, 1, 1), (threads, 1, 1))


def run_rmsnorm_quantize(m, bufs, offs, n, eps, threads):
    m.run("rmsnorm_quantize", bufs,
          [c_uint64(offs[0]), c_uint64(offs[1]), c_uint64(offs[2]),
           c_uint64(offs[3]), c_uint(n), c_float(float(eps))],
          (1, 1, 1), (threads, 1, 1))


# ---------------------------------------------------------------------------
# 1. bit-exactness vs residual_rmsnorm_quantize_128 (kernels.msl)
# ---------------------------------------------------------------------------
def _make_case(rng, n, mode):
    res = (rng.standard_normal(n) * 0.8).astype(np.float32)
    add = (rng.standard_normal(n) * 0.8).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    if mode == "zero_tiny":
        # one updated block is exactly zero (amax == 0 branch), one is tiny
        # (subnormal amax -> precise::divide(v, amax) branch).
        res[n // 2:n // 2 + 32] = 0.0
        add[n // 2:n // 2 + 32] = 0.0
        res[n - 32:] = np.float32(1e-39)
        add[n - 32:] = np.float32(0.0)
    elif mode == "cancel":
        add = (-res).astype(np.float32)          # res + add == +0.0 everywhere
    elif mode == "cancel_mixed":
        rb = res.reshape(-1, 32)
        ab = add.reshape(-1, 32)
        ab[0::2] = -rb[0::2]                     # half the blocks cancel to 0
    else:
        assert mode == "normal"
    return res, add, w


def _layouts(res, add, w, n, offs):
    res_off, add_off, w_off, o_off, q_off = offs
    qlen = n + (n // 32) * 4
    tail = bytes([SENT]) * TAIL
    return {
        "res": bytes([SENT]) * res_off + res.tobytes() + tail,
        "add": bytes([SENT]) * add_off + add.tobytes() + tail,
        "w": bytes([SENT]) * w_off + w.tobytes() + tail,
        "o": bytes([SENT]) * o_off + bytes(n * 4) + tail,
        "q": bytes([SENT]) * q_off + bytes(qlen) + tail,
    }


def _compare(label, ref, got, n, offs):
    res_off, _, _, o_off, q_off = offs
    for name in ("res", "add", "w", "o", "q"):
        r, g = ref[name], got[name]
        if r == g:
            continue
        bad = [k for k in range(len(r)) if r[k] != g[k]]
        print(f"FAIL {label}: {name} differs in {len(bad)} bytes, "
              f"first at byte {bad[0]} (ref {r[bad[0]]:#04x} got {g[bad[0]]:#04x})")
        if name == "res":
            rv = np.frombuffer(r, np.float32, n, res_off)
            gv = np.frombuffer(g, np.float32, n, res_off)
            i = int(np.flatnonzero(rv.view("u4") != gv.view("u4"))[0])
            print(f"  res[{i}]: ref {rv[i]!r} got {gv[i]!r}")
        elif name == "o":
            rv = np.frombuffer(r, np.float32, n, o_off)
            gv = np.frombuffer(g, np.float32, n, o_off)
            i = int(np.flatnonzero(rv.view("u4") != gv.view("u4"))[0])
            print(f"  o[{i}]: ref {rv[i]!r} got {gv[i]!r}")
        elif name == "q":
            rq = np.frombuffer(r, np.int8, n, q_off)
            gq = np.frombuffer(g, np.int8, n, q_off)
            if not np.array_equal(rq, gq):
                i = int(np.flatnonzero(rq != gq)[0])
                print(f"  q[{i}]: ref {rq[i]} got {gq[i]}")
            rs = np.frombuffer(r, np.float32, n // 32, q_off + n)
            gs = np.frombuffer(g, np.float32, n // 32, q_off + n)
            if not np.array_equal(rs.view("u4"), gs.view("u4")):
                i = int(np.flatnonzero(rs.view("u4") != gs.view("u4"))[0])
                print(f"  scale[{i}]: ref {rs[i]!r} got {gs[i]!r}")
        raise SystemExit(1)


def check_case(m_ref, m_proto, rng, n, offs=(0, 0, 0, 0, 0), mode="normal", eps=None):
    if eps is None:
        eps = np.float32(10.0 ** rng.uniform(-7.0, -5.0))
    res, add, w = _make_case(rng, n, mode)
    init = _layouts(res, add, w, n, offs)

    # reference: residual_rmsnorm_quantize_128 (kernels.msl, 128 threads)
    ref_bufs = {k: m_ref.buffer(v) for k, v in init.items()}
    run_residual(m_ref, "residual_rmsnorm_quantize_128", 128,
                 [ref_bufs[k] for k in ("res", "add", "w", "o", "q")],
                 offs, n, eps)
    ref = {k: m_ref.read(b, len(init[k])) for k, b in ref_bufs.items()}

    for kname, threads in VARIANTS:
        bufs = {k: m_proto.buffer(v) for k, v in init.items()}
        run_residual(m_proto, kname, threads,
                     [bufs[k] for k in ("res", "add", "w", "o", "q")],
                     offs, n, eps)
        got = {k: m_proto.read(b, len(init[k])) for k, b in bufs.items()}
        label = (f"{kname} ({threads} thr) n={n} eps={float(eps):.3e} "
                 f"offs={offs} mode={mode}")
        _compare(label, ref, got, n, offs)
        print(f"PASS {label} (res/o/q+scales/padding bit-exact vs 128-thread)")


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


def _interleaved(make_ref, make_var, reps, pairs):
    """Warm up both, then take `pairs` samples each, alternating A/B, B/A..."""
    for make in (make_ref, make_var):
        enc, keep = make()
        _time_cb(enc._m, enc, min(reps, 5))
    ref_s, var_s = [], []
    for i in range(pairs):
        if i % 2 == 0:
            enc, keep = make_ref()
            ref_s.append(_time_cb(enc._m, enc, reps) / reps)
            enc, keep = make_var()
            var_s.append(_time_cb(enc._m, enc, reps) / reps)
        else:
            enc, keep = make_var()
            var_s.append(_time_cb(enc._m, enc, reps) / reps)
            enc, keep = make_ref()
            ref_s.append(_time_cb(enc._m, enc, reps) / reps)
    return ref_s, var_s


def _solo(make, reps, pairs):
    enc, keep = make()
    _time_cb(enc._m, enc, min(reps, 5))
    out = []
    for _ in range(pairs):
        enc, keep = make()
        out.append(_time_cb(enc._m, enc, reps) / reps)
    return out


def _fmt(samples):
    a = np.asarray(samples) * 1e6
    return (f"median {np.median(a):6.2f} us  "
            f"[p25 {np.percentile(a, 25):5.2f}  min {a.min():5.2f}]")


def _ratio(ref_s, var_s):
    r = np.median(np.asarray(ref_s) / np.asarray(var_s))
    return (f"paired median speedup {r:.2f}x  "
            f"(saved {(np.median(ref_s) - np.median(var_s)) * 1e6:.2f} us)")


def bench(m_ref, m_proto, rng, n, reps=50, pairs=31):
    eps = np.float32(1e-6)
    res = (rng.standard_normal(n) * 0.8).astype(np.float32)
    add = (rng.standard_normal(n) * 0.8).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    qlen = n + (n // 32) * 4
    offs = (0, 0, 0, 0, 0)
    P = _residual_params(offs, n, eps)

    def _make(m, name, threads):
        def make():
            rb, ab, wb = m.buffer(res), m.buffer(add), m.buffer(w)
            ob, qb = m.buffer(bytes(n * 4)), m.buffer(bytes(qlen))
            keep = [rb, ab, wb, ob, qb]
            bufs = [rb, ab, wb, ob, qb]

            def enc(cb):
                _enc_dispatch(m, cb, name, bufs, P, (1, 1, 1), (threads, 1, 1))
            enc._m = m
            return enc, keep
        return make

    make_ref = _make(m_ref, "residual_rmsnorm_quantize_128", 128)

    def make_rq256():  # context: norm+quant only (no residual add)
        rb, wb = m_ref.buffer(res), m_ref.buffer(w)
        ob, qb = m_ref.buffer(bytes(n * 4)), m_ref.buffer(bytes(qlen))
        keep = [rb, wb, ob, qb]
        Prq = [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0),
               c_uint(n), c_float(float(eps))]

        def enc(cb):
            _enc_dispatch(m_ref, cb, "rmsnorm_quantize", keep, Prq,
                          (1, 1, 1), (256, 1, 1))
        enc._m = m_ref
        return enc, keep

    rq_s = _solo(make_rq256, reps, pairs)
    ref_s, _ = _interleaved(make_ref, make_ref, reps, pairs)
    print(f"\nn={n} (reps={reps}/cb, {pairs} samples each, GPU time median [p25..min]):")
    print(f"  rmsnorm_quantize (256 thr, kernels.msl, alone) : {_fmt(rq_s)}")
    print(f"  residual_rmsnorm_quantize_128 (128 thr, ref)   : {_fmt(ref_s)}")
    for kname, threads in VARIANTS:
        make_var = _make(m_proto, kname, threads)
        _, var_s = _interleaved(make_ref, make_var, reps, pairs)
        print(f"  {kname} ({threads} thr) : {_fmt(var_s)}  {_ratio(ref_s, var_s)}")


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_proto = tk.Metal((HERE / "kernels_rrq_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: v2(256)/v3(512) vs residual_rmsnorm_quantize_128 ==")
    for n in (64, 1024, 3072):
        check_case(m_ref, m_proto, rng, n)
    check_case(m_ref, m_proto, rng, 1024, offs=(8, 12, 4, 16, 64))
    check_case(m_ref, m_proto, rng, 3072, eps=np.float32(1e-5),
               offs=(4, 8, 12, 20, 128))
    check_case(m_ref, m_proto, rng, 1024, mode="zero_tiny")
    check_case(m_ref, m_proto, rng, 3072, mode="zero_tiny", offs=(4, 8, 12, 20, 128))
    check_case(m_ref, m_proto, rng, 1024, mode="cancel")
    check_case(m_ref, m_proto, rng, 3072, mode="cancel_mixed")
    check_case(m_ref, m_proto, rng, 64, mode="cancel")

    print("\n== GPU time (GPUStartTime/GPUEndTime, 50 dispatches/cb, alternating pairs) ==")
    bench(m_ref, m_proto, rng, n=1024)
    bench(m_ref, m_proto, rng, n=3072)
    return 0


if __name__ == "__main__":
    sys.exit(main())
