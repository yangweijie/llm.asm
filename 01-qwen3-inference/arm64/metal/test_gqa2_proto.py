#!/usr/bin/env python3
"""GQA2 decode attention prototype: bit-exactness vs attn_decode_quantize and
GPU timing.

Compiles kernels.msl (reference attn_decode_quantize) and
kernels_gqa2_proto.msl (attn_decode_quantize_gqa2) through the ctypes Metal
harness in test_kernels.py.

attn_decode_quantize_gqa2 dispatches grid = n_kv_heads = q_dim/head_dim/gqa_ratio
threadgroups of 128 threads; each threadgroup serves both query heads of one
kv head, reading every K/V element once for the pair (gqa_ratio == 2).
gqa_ratio != 2 falls back to a per-head pass inside the same threadgroup.

Usage: python3 test_gqa2_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_inputs(rng, heads, kv_heads, head_dim, max_seq):
    ratio = heads // kv_heads
    scale = np.float32(1.0 / np.sqrt(head_dim))
    q = rng.standard_normal((heads, head_dim)).astype(np.float32)
    kc = rng.standard_normal((kv_heads, max_seq, head_dim)).astype(np.float32)
    vc = rng.standard_normal((kv_heads, max_seq, head_dim)).astype(np.float32)
    return q, kc, vc, ratio, float(scale)


def make_buffers(m, q, kc, vc, max_seq, xq_len, off=0):
    heads, head_dim = q.shape
    prefix = bytes(off)
    qb = m.buffer(prefix + q.tobytes())
    kb = m.buffer(prefix + kc.tobytes())
    vb = m.buffer(prefix + vc.tobytes())
    ob = m.buffer(prefix + bytes(heads * head_dim * 4))
    sb = m.buffer(prefix + bytes(heads * max_seq * 4))
    ab = m.buffer(bytes(heads * 4))
    xqb = m.buffer(prefix + bytes(xq_len))
    return [qb, kb, vb, ob, sb, ab, xqb]


def read_out(m, ob, heads, head_dim, off=0):
    raw = m.read(ob, off + heads * head_dim * 4)[off:]
    return np.frombuffer(raw, dtype=np.float32).reshape(heads, head_dim)


def read_vec(m, buf, count, off=0):
    raw = m.read(buf, off + count * 4)[off:]
    return np.frombuffer(raw, dtype=np.float32).reshape(count)


def _encode_dispatch(cb, m, name, buffers, params, grid, threads):
    enc = tk._send(cb, "computeCommandEncoder", tk.c_void_p, [])
    pso = m._pipeline(name)
    tk._send(enc, "setComputePipelineState:", None, [tk.c_void_p], pso)
    for index, buf in buffers:
        tk._send(enc, "setBuffer:offset:atIndex:", None,
                 [tk.c_void_p, tk.c_uint64, tk.c_uint64], buf, 0, index)
    for index, value in params:
        tk._send(enc, "setBytes:length:atIndex:", None,
                 [tk.c_void_p, tk.c_uint64, tk.c_uint64],
                 tk.cast(tk.byref(value), tk.c_void_p), tk.sizeof(value), index)
    tk._send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None,
             [tk.MTLSize, tk.MTLSize], tk.MTLSize(*grid), tk.MTLSize(*threads))
    tk._send(enc, "memoryBarrierWithScope:", None, [tk.c_uint], 1)
    tk._send(enc, "endEncoding", None, [])


def _run_ops(m, ops):
    cb = tk._send(m.queue, "commandBuffer", tk.c_void_p, [])
    for name, buffers, params, grid, threads in ops:
        _encode_dispatch(cb, m, name, buffers, params, grid, threads)
    tk._send(cb, "commit", None, [])
    tk._send(cb, "waitUntilCompleted", None, [])


def make_ops(heads, kv_heads, head_dim, max_seq, pos, ratio, scale, q_dim, off=0):
    params = [(7, c_uint64(off)), (8, c_uint64(off)), (9, c_uint64(off)),
              (10, c_uint64(off)), (11, c_uint64(off)),
              (12, c_uint(head_dim)), (13, c_uint(max_seq)), (14, c_uint(pos)),
              (15, c_uint(ratio)), (16, c_float(scale)),
              (17, c_uint64(off)), (18, c_uint(q_dim))]

    def ref(b, grid=None):
        bufs = list(enumerate(b[:6])) + [(6, b[6])]
        return ("attn_decode_quantize", bufs, params,
                (heads if grid is None else grid, 1, 1), (128, 1, 1))

    def gqa2(b):
        bufs = list(enumerate(b[:6])) + [(6, b[6])]
        return ("attn_decode_quantize_gqa2", bufs, params, (kv_heads, 1, 1),
                (128, 1, 1))

    def gqa2_t256(b):
        bufs = list(enumerate(b[:6])) + [(6, b[6])]
        return ("attn_decode_quantize_gqa2_t256", bufs, params, (kv_heads, 1, 1),
                (256, 1, 1))

    return ref, gqa2, gqa2_t256


def _fail(msg):
    print("FAIL " + msg)
    raise SystemExit(1)


def run_case(m_ref, mg, rng, heads, kv_heads, head_dim, max_seq, pos,
             off=0, zero_kv_head=None):
    q, kc, vc, ratio, scale = make_inputs(rng, heads, kv_heads, head_dim, max_seq)
    if zero_kv_head is not None:
        vc[zero_kv_head] = 0.0  # exercises the amax == 0 quantize path
    q_dim = heads * head_dim
    xq_len = q_dim + (q_dim // 32) * 4
    ref, gqa2, gqa2_t256 = make_ops(heads, kv_heads, head_dim, max_seq, pos, ratio,
                                    scale, q_dim, off)
    label = (f"heads={heads} kv={kv_heads} hd={head_dim} max_seq={max_seq} "
             f"pos={pos} n={pos + 1} q_dim={q_dim} ratio={ratio} off={off}")

    # --- reference: attn_decode_quantize (one threadgroup per head) ---
    b_ref = make_buffers(m_ref, q, kc, vc, max_seq, xq_len, off)
    _run_ops(m_ref, [ref(b_ref)])
    ref_out = read_out(m_ref, b_ref[3], heads, head_dim, off)
    ref_s = read_vec(m_ref, b_ref[4], heads * max_seq, off)
    ref_aux = read_vec(m_ref, b_ref[5], heads)
    ref_xq = m_ref.read(b_ref[6], off + xq_len)[off:]

    for name, build in (("gqa2", gqa2), ("gqa2_t256", gqa2_t256)):
        b_g = make_buffers(mg, q, kc, vc, max_seq, xq_len, off)
        _run_ops(mg, [build(b_g)])
        got_out = read_out(mg, b_g[3], heads, head_dim, off)
        got_s = read_vec(mg, b_g[4], heads * max_seq, off)
        got_aux = read_vec(mg, b_g[5], heads)
        got_xq = mg.read(b_g[6], off + xq_len)[off:]

        if not np.array_equal(got_out.view("u4"), ref_out.view("u4")):
            bad = np.argwhere(got_out.view("u4") != ref_out.view("u4"))
            _fail(f"{name} out {label}: {len(bad)} mismatches, first "
                  f"{tuple(bad[0])} got {got_out[tuple(bad[0])]!r} "
                  f"want {ref_out[tuple(bad[0])]!r}")
        if not np.array_equal(got_aux.view("u4"), ref_aux.view("u4")):
            bad = np.argwhere(got_aux.view("u4") != ref_aux.view("u4"))
            _fail(f"{name} aux {label}: {len(bad)} mismatches at heads "
                  f"{bad[:, 0].tolist()[:8]}")
        s_ref = ref_s.reshape(heads, max_seq)[:, :pos + 1]
        s_got = got_s.reshape(heads, max_seq)[:, :pos + 1]
        if not np.array_equal(s_got.view("u4"), s_ref.view("u4")):
            bad = np.argwhere(s_got.view("u4") != s_ref.view("u4"))
            _fail(f"{name} scores {label}: {len(bad)} mismatches, first "
                  f"{tuple(bad[0])}")
        if got_xq != ref_xq:
            gq = np.frombuffer(got_xq[:q_dim], dtype=np.int8)
            wq = np.frombuffer(ref_xq[:q_dim], dtype=np.int8)
            gs = np.frombuffer(got_xq[q_dim:], dtype=np.float32)
            ws = np.frombuffer(ref_xq[q_dim:], dtype=np.float32)
            _fail(f"{name} xq {label}: quant mismatches {int((gq != wq).sum())}, "
                  f"scale mismatches "
                  f"{int((gs.view('u4') != ws.view('u4')).sum())}")
        print(f"PASS bit-exact out+s+aux+xq  {name:<10} {label}")


def test_bit_exact(m_ref, mg, rng):
    cases = [
        # required coverage
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=64),
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=256),
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=511),
        dict(heads=8, kv_heads=4, head_dim=64, max_seq=128, pos=0),   # n = 1
        dict(heads=8, kv_heads=4, head_dim=64, max_seq=128, pos=3),
        # n = 1 at the big shape too
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=0),
        # non-zero offsets
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=64, off=16),
        dict(heads=8, kv_heads=4, head_dim=64, max_seq=128, pos=3, off=64),
        # amax == 0 quantize path (zeroed kv head -> zero output for both heads)
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=64,
             zero_kv_head=3),
        # gqa_ratio != 2 fallback path inside the same kernel
        dict(heads=8, kv_heads=2, head_dim=64, max_seq=128, pos=3),   # ratio 4
        dict(heads=4, kv_heads=4, head_dim=64, max_seq=64, pos=5),    # ratio 1
        # head_dim > 128 path (nc > 4 score loop, out read-back quantize)
        dict(heads=4, kv_heads=2, head_dim=256, max_seq=64, pos=5),
    ]
    for c in cases:
        run_case(m_ref, mg, rng, **c)


# ---------------------------------------------------------------------------
# GPU timing (GPUStartTime/GPUEndTime, reps per command buffer, interleaved)
# ---------------------------------------------------------------------------
def _gpu_one(m, ops, reps):
    cb = tk._send(m.queue, "commandBuffer", tk.c_void_p, [])
    for _ in range(reps):
        for name, buffers, params, grid, threads in ops:
            _encode_dispatch(cb, m, name, buffers, params, grid, threads)
    tk._send(cb, "commit", None, [])
    tk._send(cb, "waitUntilCompleted", None, [])
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def _gpu_pair_time(m_ref, ops_ref, m_g, ops_g, reps=40, pairs=25):
    _gpu_one(m_ref, ops_ref, reps)   # warm: build pipelines, touch the GPU
    _gpu_one(m_g, ops_g, reps)
    tr, tg = [], []
    for i in range(pairs):
        if i % 2 == 0:
            tr.append(_gpu_one(m_ref, ops_ref, reps))
            tg.append(_gpu_one(m_g, ops_g, reps))
        else:
            tg.append(_gpu_one(m_g, ops_g, reps))
            tr.append(_gpu_one(m_ref, ops_ref, reps))
    return tr, tg


def _time_op(m, ops, reps, pairs=0):
    return _gpu_one(m, ops, reps)


def bench_pos(m_ref, mg, rng, heads=16, kv_heads=8, head_dim=128, max_seq=1024,
              positions=(64, 256, 512), reps=40, pairs=25):
    q_dim = heads * head_dim
    xq_len = q_dim + (q_dim // 32) * 4
    results = []
    for pos in positions:
        q, kc, vc, ratio, scale = make_inputs(rng, heads, kv_heads, head_dim,
                                              max_seq)
        ref, gqa2, gqa2_t256 = make_ops(heads, kv_heads, head_dim, max_seq, pos,
                                        ratio, scale, q_dim)
        b_ref = make_buffers(m_ref, q, kc, vc, max_seq, xq_len)
        b_g = make_buffers(mg, q, kc, vc, max_seq, xq_len)
        b_t = make_buffers(mg, q, kc, vc, max_seq, xq_len)

        # bench-shape inputs must be bit-exact too
        _run_ops(m_ref, [ref(b_ref)])
        _run_ops(mg, [gqa2(b_g)])
        _run_ops(mg, [gqa2_t256(b_t)])
        ro = read_out(m_ref, b_ref[3], heads, head_dim)
        rx = m_ref.read(b_ref[6], xq_len)
        for nm, bb in (("gqa2", b_g), ("gqa2_t256", b_t)):
            go = read_out(mg, bb[3], heads, head_dim)
            gx = mg.read(bb[6], xq_len)
            if not np.array_equal(ro.view("u4"), go.view("u4")) or rx != gx:
                _fail(f"bench-shape bit-exact {nm} pos={pos}")

        # interleaved: ref, gqa2, gqa2_t256 in rotating order
        variants = [("baseline", m_ref, [ref(b_ref)]),
                    ("gqa2", mg, [gqa2(b_g)]),
                    ("gqa2_t256", mg, [gqa2_t256(b_t)])]
        for _, m, ops in variants:
            _time_op(m, ops, reps)          # warm
        samples = {name: [] for name, _, _ in variants}
        for i in range(pairs):
            order = variants[i % 3:] + variants[:i % 3]
            for name, m, ops in order:
                samples[name].append(_gpu_one(m, ops, reps))
        med = {k: float(np.median(v)) * 1e6 for k, v in samples.items()}
        sp2 = float(np.median([a / b for a, b in
                               zip(samples["baseline"], samples["gqa2"])]))
        sp256 = float(np.median([a / b for a, b in
                                 zip(samples["baseline"], samples["gqa2_t256"])]))
        results.append((pos, med["baseline"], med["gqa2"], sp2,
                        med["gqa2_t256"], sp256))
        print(f"  pos={pos:<4} n={pos + 1:<4} baseline {med['baseline']:7.2f} us | "
              f"gqa2-128 {med['gqa2']:7.2f} us ({sp2:.3f}x) | "
              f"gqa2-256 {med['gqa2_t256']:7.2f} us ({sp256:.3f}x)")
        for k, v in samples.items():
            print(f"         {k:<10} spread {min(v) * 1e6:.1f}-{max(v) * 1e6:.1f} us")
    return results


def bench_diag(m_ref, rng, heads=16, kv_heads=8, head_dim=128, max_seq=1024,
               pos=512, reps=40, pairs=15):
    """Compute- vs bandwidth-bound probe: the baseline kernel only touches the
    first `grid` heads, so grid 8/10/16 on a 10-core GPU shows whether extra
    threadgroups are free (bandwidth-bound) or scale linearly (core-bound)."""
    q_dim = heads * head_dim
    xq_len = q_dim + (q_dim // 32) * 4
    q, kc, vc, ratio, scale = make_inputs(rng, heads, kv_heads, head_dim, max_seq)
    ref, _, _ = make_ops(heads, kv_heads, head_dim, max_seq, pos, ratio, scale,
                         q_dim)
    b = make_buffers(m_ref, q, kc, vc, max_seq, xq_len)
    grids = (8, 10, 16)
    samples = {g: [] for g in grids}
    for g in grids:
        _gpu_one(m_ref, [ref(b, grid=g)], reps)
    for i in range(pairs):
        for g in grids[i % 3:] + grids[:i % 3]:
            samples[g].append(_gpu_one(m_ref, [ref(b, grid=g)], reps))
    print("  baseline attn_decode_quantize vs grid (pos=512, 10-core M4):")
    for g in grids:
        print(f"    grid={g:<2} {float(np.median(samples[g])) * 1e6:7.2f} us "
              f"(spread {min(samples[g]) * 1e6:.1f}-{max(samples[g]) * 1e6:.1f})")
    return samples


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    mg = tk.Metal((HERE / "kernels_gqa2_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: attn_decode_quantize_gqa2 vs attn_decode_quantize ==")
    test_bit_exact(m_ref, mg, rng)
    print("PASS all attn_decode_quantize_gqa2 bit-exact cases")

    print()
    print("== GPU time: heads=16 kv=8 hd=128 q_dim=2048 max_seq=1024 ==")
    print("  metric: MTLCommandBuffer GPUStartTime/GPUEndTime, 40 dispatches/cb, "
          "25 interleaved pairs, median; excludes encode/commit/wait")
    res = bench_pos(m_ref, mg, rng)
    print()
    tot_r = sum(r[1] for r in res)
    tot_g = sum(r[2] for r in res)
    tot_t = sum(r[4] for r in res)
    print(f"  sum over pos: baseline {tot_r:.2f} us, gqa2-128 {tot_g:.2f} us "
          f"({tot_r / tot_g:.3f}x), gqa2-256 {tot_t:.2f} us ({tot_r / tot_t:.3f}x)")
    print(f"  per-token (28 layers): baseline {tot_r * 28:.1f} us, "
          f"gqa2-128 {tot_g * 28:.1f} us, gqa2-256 {tot_t * 28:.1f} us")

    print()
    print("== diagnostic: baseline scaling vs threadgroup count ==")
    bench_diag(m_ref, rng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
