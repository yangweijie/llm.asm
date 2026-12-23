#!/usr/bin/env python3
"""attn_decode_v2 prototype: bit-exactness vs attn_decode + GPU timing.

Compiles kernels.msl (reference attn_decode) and kernels_attn_proto.msl
(attn_decode_v2) through the ctypes Metal harness in test_kernels.py.

Usage: python3 test_attn_proto.py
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
def make_inputs(rng, heads, kv_heads, head_dim, max_seq, pos):
    ratio = heads // kv_heads
    scale = np.float32(1.0 / np.sqrt(head_dim))
    q = rng.standard_normal((heads, head_dim)).astype(np.float32)
    kc = rng.standard_normal((kv_heads, max_seq, head_dim)).astype(np.float32)
    vc = rng.standard_normal((kv_heads, max_seq, head_dim)).astype(np.float32)
    return q, kc, vc, ratio, float(scale)


def make_params(head_dim, max_seq, pos, ratio, scale, off=0):
    return [c_uint64(off)] * 5 + [c_uint(head_dim), c_uint(max_seq), c_uint(pos),
                                  c_uint(ratio), c_float(scale)]


def make_buffers(m, q, kc, vc, max_seq, off=0):
    heads, head_dim = q.shape
    prefix = bytes(off)
    qb = m.buffer(prefix + q.tobytes())
    kb = m.buffer(prefix + kc.tobytes())
    vb = m.buffer(prefix + vc.tobytes())
    ob = m.buffer(prefix + bytes(heads * head_dim * 4))
    sb = m.buffer(prefix + bytes(heads * max_seq * 4))
    ab = m.buffer(bytes(heads * 4))
    return [qb, kb, vb, ob, sb, ab]


def read_out(m, ob, heads, head_dim, off=0):
    raw = m.read(ob, off + heads * head_dim * 4)[off:]
    return np.frombuffer(raw, dtype=np.float32).reshape(heads, head_dim)


def read_vec(m, buf, count, off=0):
    raw = m.read(buf, off + count * 4)[off:]
    return np.frombuffer(raw, dtype=np.float32).reshape(count)


def run_case(m_ref, m2, rng, heads, kv_heads, head_dim, max_seq, pos, off=0):
    q, kc, vc, ratio, scale = make_inputs(rng, heads, kv_heads, head_dim, max_seq, pos)
    params = make_params(head_dim, max_seq, pos, ratio, scale, off)
    grid, threads = (heads, 1, 1), (128, 1, 1)
    label = (f"heads={heads} kv={kv_heads} hd={head_dim} max_seq={max_seq} "
             f"pos={pos} n={pos + 1} off={off}")

    b_ref = make_buffers(m_ref, q, kc, vc, max_seq, off)
    m_ref.run("attn_decode", b_ref, params, grid, threads)
    ref_out = read_out(m_ref, b_ref[3], heads, head_dim, off)
    ref_s = read_vec(m_ref, b_ref[4], heads * max_seq, off)
    ref_aux = read_vec(m_ref, b_ref[5], heads)

    b_v2 = make_buffers(m2, q, kc, vc, max_seq, off)
    m2.run("attn_decode_v2", b_v2, params, grid, threads)
    got_out = read_out(m2, b_v2[3], heads, head_dim, off)
    got_s = read_vec(m2, b_v2[4], heads * max_seq, off)
    got_aux = read_vec(m2, b_v2[5], heads)

    # u4 comparison: bit-exact
    if not np.array_equal(got_out.view("u4"), ref_out.view("u4")):
        bad = np.argwhere(got_out.view("u4") != ref_out.view("u4"))
        print(f"FAIL out {label}: {len(bad)} mismatches, first {tuple(bad[0])} "
              f"got {got_out[tuple(bad[0])]!r} want {ref_out[tuple(bad[0])]!r}")
        raise SystemExit(1)
    if not np.array_equal(got_aux.view("u4"), ref_aux.view("u4")):
        print(f"FAIL aux {label}")
        raise SystemExit(1)
    # s[t] for t < n must match too (the tail s[t] beyond n is untouched)
    ns = heads * max_seq
    s_ref = ref_s.reshape(heads, max_seq)[:, :pos + 1]
    s_got = got_s.reshape(heads, max_seq)[:, :pos + 1]
    if not np.array_equal(s_got.view("u4"), s_ref.view("u4")):
        print(f"FAIL scores {label}")
        raise SystemExit(1)
    print(f"PASS bit-exact out+s+aux  {label}")


def test_bit_exact(m_ref, m2, rng):
    cases = [
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=64),
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=256),
        dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, pos=8),
        dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, pos=31),  # n=32 boundary
        # extra coverage
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=384),
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=511),  # n=max_seq
        dict(heads=8, kv_heads=2, head_dim=64, max_seq=128, pos=3),     # n=4 (exact 4-group)
        dict(heads=8, kv_heads=2, head_dim=64, max_seq=128, pos=4),     # n=5 (4+1 tail)
        dict(heads=8, kv_heads=2, head_dim=64, max_seq=128, pos=0),     # n=1
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=64, off=16),  # non-zero offsets
        dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, pos=63, off=0),   # n=64 (boundary)
    ]
    for c in cases:
        run_case(m_ref, m2, rng, **c)


# ---------------------------------------------------------------------------
# GPU timing (GPUStartTime/GPUEndTime, reps per command buffer, interleaved)
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, params, grid, threads, reps, commit):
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
    cb = _encode_cb(m, name, buffers, params, grid, threads, reps, commit=True)
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def _gpu_pair_time(m_a, name_a, b_a, p_a, m_b, name_b, b_b, p_b, grid, threads,
                   reps=30, pairs=21):
    m_a.run(name_a, b_a, p_a, grid, threads)  # build pipelines
    m_b.run(name_b, b_b, p_b, grid, threads)
    _encode_cb(m_a, name_a, b_a, p_a, grid, threads, reps, commit=True)  # warm
    _encode_cb(m_b, name_b, b_b, p_b, grid, threads, reps, commit=True)
    ta, tb = [], []
    for i in range(pairs):
        if i % 2 == 0:
            ta.append(_gpu_one(m_a, name_a, b_a, p_a, grid, threads, reps))
            tb.append(_gpu_one(m_b, name_b, b_b, p_b, grid, threads, reps))
        else:
            tb.append(_gpu_one(m_b, name_b, b_b, p_b, grid, threads, reps))
            ta.append(_gpu_one(m_a, name_a, b_a, p_a, grid, threads, reps))
    return ta, tb


def bench_pos(m_ref, m2, rng, heads=16, kv_heads=8, head_dim=128, max_seq=512,
              positions=(64, 256, 384), reps=50, pairs=31):
    results = []
    for pos in positions:
        q, kc, vc, ratio, scale = make_inputs(rng, heads, kv_heads, head_dim, max_seq, pos)
        params = make_params(head_dim, max_seq, pos, ratio, scale)
        grid, threads = (heads, 1, 1), (128, 1, 1)
        b_ref = make_buffers(m_ref, q, kc, vc, max_seq)
        b_v2 = make_buffers(m2, q, kc, vc, max_seq)

        # sanity: the exact bench-shape inputs must also be bit-exact
        m_ref.run("attn_decode", b_ref, params, grid, threads)
        m2.run("attn_decode_v2", b_v2, params, grid, threads)
        ro = read_out(m_ref, b_ref[3], heads, head_dim)
        go = read_out(m2, b_v2[3], heads, head_dim)
        if not np.array_equal(ro.view("u4"), go.view("u4")):
            print(f"FAIL bench-shape bit-exact pos={pos}")
            raise SystemExit(1)

        t_ref, t_v2 = _gpu_pair_time(m_ref, "attn_decode", b_ref, params,
                                     m2, "attn_decode_v2", b_v2, params,
                                     grid, threads, reps=reps, pairs=pairs)
        med_ref = float(np.median(t_ref)) * 1e6
        med_v2 = float(np.median(t_v2)) * 1e6
        ratios = [a / b for a, b in zip(t_ref, t_v2)]
        med_ratio = float(np.median(ratios))
        results.append((pos, med_ref, med_v2, med_ratio))
        print(f"  pos={pos:<4} n={pos + 1:<4} attn_decode {med_ref:7.2f} us  "
              f"attn_decode_v2 {med_v2:7.2f} us  "
              f"speedup median-of-ratios {med_ratio:.3f}x "
              f"(ratio-of-medians {med_ref / med_v2:.3f}x)")
        print(f"         spread: ref {min(t_ref) * 1e6:.1f}-{max(t_ref) * 1e6:.1f} us, "
              f"v2 {min(t_v2) * 1e6:.1f}-{max(t_v2) * 1e6:.1f} us "
              f"({reps} dispatches/cb, {pairs} interleaved pairs)")
    return results


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m2 = tk.Metal((HERE / "kernels_attn_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: attn_decode_v2 vs attn_decode (u4 compare) ==")
    test_bit_exact(m_ref, m2, rng)
    print("PASS all attn_decode_v2 bit-exact cases")

    print()
    print("== GPU time: heads=16 kv=8 hd=128 max_seq=512 ==")
    print("  metric: MTLCommandBuffer GPUStartTime/GPUEndTime, 50 dispatches per cb, "
          "31 interleaved pairs, median; excludes encode/commit/wait")
    res = bench_pos(m_ref, m2, rng)
    print()
    tot_ref = sum(r[1] for r in res)
    tot_v2 = sum(r[2] for r in res)
    print(f"  sum over pos: attn_decode {tot_ref:.2f} us, attn_decode_v2 {tot_v2:.2f} us, "
          f"{tot_ref / tot_v2:.3f}x")
    print(f"  per-token (28 layers x 3 pos): attn_decode {tot_ref * 28:.1f} us, "
          f"attn_decode_v2 {tot_v2 * 28:.1f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
