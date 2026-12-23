#!/usr/bin/env python3
"""attn_decode_quantize prototype: bit-exactness vs attn_decode + quantize_q8_0
and GPU timing.

Compiles kernels.msl (reference attn_decode + quantize_q8_0) and
kernels_attnq_proto.msl (fused attn_decode_quantize) through the ctypes Metal
harness in test_kernels.py.

Usage: python3 test_attnq_proto.py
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


def make_ops(heads, head_dim, max_seq, pos, ratio, scale, q_dim, off=0):
    def attn(b):
        params = [(6, c_uint64(off)), (7, c_uint64(off)), (8, c_uint64(off)),
                  (9, c_uint64(off)), (10, c_uint64(off)),
                  (11, c_uint(head_dim)), (12, c_uint(max_seq)), (13, c_uint(pos)),
                  (14, c_uint(ratio)), (15, c_float(scale))]
        return ("attn_decode", list(enumerate(b[:6])), params, (heads, 1, 1), (128, 1, 1))

    def quant(b):
        params = [(2, c_uint64(off)), (3, c_uint64(off)), (4, c_uint(q_dim))]
        return ("quantize_q8_0", [(0, b[3]), (1, b[6])], params,
                (q_dim // 32, 1, 1), (32, 1, 1))

    def fused(b):
        params = [(6, c_uint64(off)), (7, c_uint64(off)), (8, c_uint64(off)),
                  (9, c_uint64(off)), (10, c_uint64(off)),
                  (11, c_uint(head_dim)), (12, c_uint(max_seq)), (13, c_uint(pos)),
                  (14, c_uint(ratio)), (15, c_float(scale)),
                  (17, c_uint64(off)), (18, c_uint(q_dim))]
        bufs = list(enumerate(b[:6])) + [(16, b[6])]
        return ("attn_decode_quantize", bufs, params, (heads, 1, 1), (128, 1, 1))

    return attn, quant, fused


def run_case(m_ref, mf, rng, heads, kv_heads, head_dim, max_seq, pos,
             off=0, zero_kv_head=None):
    q, kc, vc, ratio, scale = make_inputs(rng, heads, kv_heads, head_dim, max_seq)
    if zero_kv_head is not None:
        vc[zero_kv_head] = 0.0  # exercises the amax == 0 quantize path
    q_dim = heads * head_dim
    xq_len = q_dim + (q_dim // 32) * 4
    attn, quant, fused = make_ops(heads, head_dim, max_seq, pos, ratio, scale,
                                  q_dim, off)
    label = (f"heads={heads} kv={kv_heads} hd={head_dim} max_seq={max_seq} "
             f"pos={pos} n={pos + 1} q_dim={q_dim} off={off}")

    # --- reference: attn_decode then quantize_q8_0 ---
    b_ref = make_buffers(m_ref, q, kc, vc, max_seq, xq_len, off)
    _run_ops(m_ref, [attn(b_ref), quant(b_ref)])
    ref_out = read_out(m_ref, b_ref[3], heads, head_dim, off)
    ref_s = read_vec(m_ref, b_ref[4], heads * max_seq, off)
    ref_aux = read_vec(m_ref, b_ref[5], heads)
    ref_xq = m_ref.read(b_ref[6], off + xq_len)[off:]

    # --- fused: attn_decode_quantize ---
    b_f = make_buffers(mf, q, kc, vc, max_seq, xq_len, off)
    _run_ops(mf, [fused(b_f)])
    got_out = read_out(mf, b_f[3], heads, head_dim, off)
    got_s = read_vec(mf, b_f[4], heads * max_seq, off)
    got_aux = read_vec(mf, b_f[5], heads)
    got_xq = mf.read(b_f[6], off + xq_len)[off:]

    if not np.array_equal(got_out.view("u4"), ref_out.view("u4")):
        bad = np.argwhere(got_out.view("u4") != ref_out.view("u4"))
        print(f"FAIL out {label}: {len(bad)} mismatches, first {tuple(bad[0])} "
              f"got {got_out[tuple(bad[0])]!r} want {ref_out[tuple(bad[0])]!r}")
        raise SystemExit(1)
    if not np.array_equal(got_aux.view("u4"), ref_aux.view("u4")):
        print(f"FAIL aux {label}")
        raise SystemExit(1)
    s_ref = ref_s.reshape(heads, max_seq)[:, :pos + 1]
    s_got = got_s.reshape(heads, max_seq)[:, :pos + 1]
    if not np.array_equal(s_got.view("u4"), s_ref.view("u4")):
        print(f"FAIL scores {label}")
        raise SystemExit(1)
    if got_xq != ref_xq:
        gq = np.frombuffer(got_xq[:q_dim], dtype=np.int8)
        wq = np.frombuffer(ref_xq[:q_dim], dtype=np.int8)
        gs = np.frombuffer(got_xq[q_dim:], dtype=np.float32)
        ws = np.frombuffer(ref_xq[q_dim:], dtype=np.float32)
        print(f"FAIL xq {label}: quant mismatches {int((gq != wq).sum())}, "
              f"scale mismatches {int((gs.view('u4') != ws.view('u4')).sum())}")
        raise SystemExit(1)
    print(f"PASS bit-exact out+s+aux+xq  {label}")


def test_bit_exact(m_ref, mf, rng):
    cases = [
        # required coverage
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=64),
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=256),
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=384),
        dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, pos=8),
        dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, pos=31),
        dict(heads=8, kv_heads=2, head_dim=64, max_seq=128, pos=0),
        dict(heads=8, kv_heads=2, head_dim=64, max_seq=128, pos=3),
        # extra coverage: non-zero offsets, n=max_seq, amax==0 blocks
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=64, off=16),
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=511),
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=64, zero_kv_head=3),
        dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, pos=8, zero_kv_head=1),
    ]
    for c in cases:
        run_case(m_ref, mf, rng, **c)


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


def _gpu_pair_time(m_ref, ops_ref, m_f, ops_f, reps=50, pairs=31):
    # warm: build pipelines and touch the GPU once
    _gpu_one(m_ref, ops_ref, reps)
    _gpu_one(m_f, ops_f, reps)
    tr, tf = [], []
    for i in range(pairs):
        if i % 2 == 0:
            tr.append(_gpu_one(m_ref, ops_ref, reps))
            tf.append(_gpu_one(m_f, ops_f, reps))
        else:
            tf.append(_gpu_one(m_f, ops_f, reps))
            tr.append(_gpu_one(m_ref, ops_ref, reps))
    return tr, tf


def bench_pos(m_ref, mf, rng, heads=16, kv_heads=8, head_dim=128, max_seq=512,
              positions=(64, 256), reps=50, pairs=31):
    q_dim = heads * head_dim
    xq_len = q_dim + (q_dim // 32) * 4
    results = []
    for pos in positions:
        q, kc, vc, ratio, scale = make_inputs(rng, heads, kv_heads, head_dim, max_seq)
        attn, quant, fused = make_ops(heads, head_dim, max_seq, pos, ratio, scale, q_dim)
        b_ref = make_buffers(m_ref, q, kc, vc, max_seq, xq_len)
        b_f = make_buffers(mf, q, kc, vc, max_seq, xq_len)

        # sanity: bench-shape inputs must be bit-exact too
        _run_ops(m_ref, [attn(b_ref), quant(b_ref)])
        _run_ops(mf, [fused(b_f)])
        ro = read_out(m_ref, b_ref[3], heads, head_dim)
        go = read_out(mf, b_f[3], heads, head_dim)
        rx = m_ref.read(b_ref[6], xq_len)
        gx = mf.read(b_f[6], xq_len)
        if not np.array_equal(ro.view("u4"), go.view("u4")) or rx != gx:
            print(f"FAIL bench-shape bit-exact pos={pos}")
            raise SystemExit(1)

        ops_ref = [attn(b_ref), quant(b_ref)]
        ops_f = [fused(b_f)]
        tr, tf = _gpu_pair_time(m_ref, ops_ref, mf, ops_f, reps=reps, pairs=pairs)
        med_r = float(np.median(tr)) * 1e6
        med_f = float(np.median(tf)) * 1e6
        med_ratio = float(np.median([a / b for a, b in zip(tr, tf)]))
        results.append((pos, med_r, med_f, med_ratio))
        print(f"  pos={pos:<4} n={pos + 1:<4} attn_decode+quantize {med_r:7.2f} us  "
              f"fused {med_f:7.2f} us  "
              f"speedup median-of-ratios {med_ratio:.3f}x "
              f"(ratio-of-medians {med_r / med_f:.3f}x)")
        print(f"         spread: 2-dispatch {min(tr) * 1e6:.1f}-{max(tr) * 1e6:.1f} us, "
              f"fused {min(tf) * 1e6:.1f}-{max(tf) * 1e6:.1f} us "
              f"({reps} dispatches/cb, {pairs} interleaved pairs)")
    return results


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    mf = tk.Metal((HERE / "kernels_attnq_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: attn_decode_quantize vs attn_decode + quantize_q8_0 ==")
    test_bit_exact(m_ref, mf, rng)
    print("PASS all attn_decode_quantize bit-exact cases")

    print()
    print("== GPU time: heads=16 kv=8 hd=128 q_dim=2048 max_seq=512 ==")
    print("  metric: MTLCommandBuffer GPUStartTime/GPUEndTime, 50 dispatches/cb "
          "(ref = 2 dispatches per token), 31 interleaved pairs, median; "
          "excludes encode/commit/wait")
    res = bench_pos(m_ref, mf, rng)
    print()
    tot_r = sum(r[1] for r in res)
    tot_f = sum(r[2] for r in res)
    print(f"  sum over pos: attn_decode+quantize {tot_r:.2f} us, fused {tot_f:.2f} us, "
          f"{tot_r / tot_f:.3f}x")
    print(f"  per-token (28 layers x {len(res)} pos): 2-dispatch {tot_r * 28:.1f} us, "
          f"fused {tot_f * 28:.1f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
