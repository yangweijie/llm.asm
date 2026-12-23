#!/usr/bin/env python3
"""Small-kernel latency prototypes: rmsnorm_quantize and qk_norm_rope.

Compiles kernels_small_proto.msl through the ctypes Metal harness in
test_kernels.py and compares every variant against the production kernels in
kernels.msl (same harness, same inputs):

1. Bit-exactness: outputs (u4 / raw bytes, including the full KV cache
   buffers so untouched padding rows are checked too) must match
   kernels.msl bit-for-bit for n=64/128/1024, zero/tiny-amax blocks, nonzero
   byte offsets, hd=32 and hd=128 (generic and unrolled paths), and the real
   0.6B shapes.
2. Latency: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   REPS=50 back-to-back dispatches in one command buffer (encode/commit/wait
   excluded), baseline and variant interleaved in alternating pairs, median of
   per-pair ratios. Real 0.6B shapes: rmsnorm_quantize n=1024;
   qk_norm_rope heads=16 kv_heads=8 head_dim=128 max_seq=1024 pos=64 and 256.

Usage: python3 test_small_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness)

MSL_REF = HERE / "kernels.msl"
MSL_PROTO = HERE / "kernels_small_proto.msl"

REPS = 50
PAIRS = 31
EPS = np.float32(1e-6)

RQ_VARIANTS = ("rmsnorm_quantize_v1", "rmsnorm_quantize_v2")
QK_VARIANTS = ("qk_norm_rope_v1", "qk_norm_rope_v2")


def _max_tg_threads(m):
    try:
        sz = tk._send(m.device, "maxThreadsPerThreadgroup", tk.MTLSize, [])
        return int(sz.width)
    except Exception:
        return 1024


# ---------------------------------------------------------------------------
# rmsnorm_quantize: buffers / runners
# ---------------------------------------------------------------------------
def _rq_buffers(m, x, w, eps, offs=(0, 0, 0, 0)):
    x_off, w_off, o_off, q_off = offs
    n = x.size
    nb = n // 32
    x_blob = bytes(x_off) + x.astype(np.float32).tobytes()
    w_blob = bytes(w_off) + w.astype(np.float32).tobytes()
    o_len = o_off + n * 4
    q_len = q_off + n + nb * 4
    bufs = [m.buffer(x_blob), m.buffer(w_blob), m.buffer(bytes(o_len)),
            m.buffer(bytes(q_len))]
    params = [c_uint64(x_off), c_uint64(w_off), c_uint64(o_off), c_uint64(q_off),
              c_uint(n), c_float(float(eps))]
    sizes = [len(x_blob), len(w_blob), o_len, q_len]
    return bufs, params, sizes


def _run_rq(m, name, bufs, params, nsg):
    m.run(name, bufs, params, (1, 1, 1), (32 * nsg, 1, 1))


def _make_rq_inputs(rng, n, kind="normal"):
    x = (rng.standard_normal(n) * 0.9).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    if kind == "mixed":
        x[32:64] = 0.0                                        # amax == 0 path
        x[96:128] = (rng.standard_normal(32) * 1e-40).astype(np.float32)  # tiny-amax path
    return x, w


def test_rq_bit_exact(m_ref, m_proto, rng, max_tg):
    cases = [
        dict(n=64, kind="normal", offs=(0, 0, 0, 0)),
        dict(n=128, kind="normal", offs=(0, 0, 0, 0)),
        dict(n=1024, kind="normal", offs=(0, 0, 0, 0)),
        dict(n=1024, kind="mixed", offs=(0, 0, 0, 0)),
        dict(n=256, kind="mixed", offs=(64, 128, 256, 64)),
    ]
    nsgs = [g for g in (1, 2, 4, 8, 16, 32) if 32 * g <= max_tg]
    for c in cases:
        x, w = _make_rq_inputs(rng, c["n"], c["kind"])
        bufs_r, params_r, sizes = _rq_buffers(m_ref, x, w, EPS, c["offs"])
        _run_rq(m_ref, "rmsnorm_quantize", bufs_r, params_r, 1)
        ref_o = m_ref.read(bufs_r[2], sizes[2])
        ref_q = m_ref.read(bufs_r[3], sizes[3])
        for vname in RQ_VARIANTS:
            for nsg in nsgs:
                bufs_v, params_v, _ = _rq_buffers(m_proto, x, w, EPS, c["offs"])
                _run_rq(m_proto, vname, bufs_v, params_v, nsg)
                got_o = m_proto.read(bufs_v[2], sizes[2])
                got_q = m_proto.read(bufs_v[3], sizes[3])
                if got_o != ref_o or got_q != ref_q:
                    go = np.frombuffer(got_o[c["offs"][2]:c["offs"][2] + c["n"] * 4], dtype=np.float32)
                    ro = np.frombuffer(ref_o[c["offs"][2]:c["offs"][2] + c["n"] * 4], dtype=np.float32)
                    o_bad = np.flatnonzero(go.view("u4") != ro.view("u4"))
                    print(f"FAIL {vname} n={c['n']} kind={c['kind']} offs={c['offs']} nsg={nsg}: "
                          f"o_mismatch={o_bad.size} q_equal={got_q == ref_q}")
                    raise SystemExit(1)
        print(f"PASS rmsnorm_quantize bit-exact n={c['n']} kind={c['kind']} offs={c['offs']} "
              f"(v1/v2 x nsg={nsgs})")


# ---------------------------------------------------------------------------
# qk_norm_rope: buffers / runners
# ---------------------------------------------------------------------------
def _make_qk_inputs(rng, heads, kv_heads, hd):
    q = rng.standard_normal((heads, hd)).astype(np.float32)
    k = rng.standard_normal((kv_heads, hd)).astype(np.float32)
    v = rng.standard_normal((kv_heads, hd)).astype(np.float32)
    qn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
    kn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
    ang = rng.random(hd // 2).astype(np.float32) * 6.283
    cs = np.cos(ang).astype(np.float32)
    sn = np.sin(ang).astype(np.float32)
    return q, k, v, qn, kn, cs, sn


def _qk_buffers(m, data, heads, kv_heads, hd, max_seq, pos, offs=(0,) * 9):
    q, k, v, qn, kn, cs, sn = data
    kv_bytes = kv_heads * max_seq * hd * 4
    payloads = [q.tobytes(), k.tobytes(), v.tobytes(), qn.tobytes(), kn.tobytes(),
                cs.tobytes(), sn.tobytes(), bytes(kv_bytes), bytes(kv_bytes)]
    bufs, sizes = [], []
    for off, payload in zip(offs, payloads):
        blob = bytes(off) + payload
        sizes.append(len(blob))
        bufs.append(m.buffer(blob))
    params = [c_uint64(o) for o in offs] + [
        c_uint(hd), c_uint(heads), c_uint(kv_heads), c_uint(max_seq),
        c_uint(pos), c_float(float(EPS)),
    ]
    return bufs, params, sizes


def _run_qk(m, name, bufs, params, grid, threads):
    m.run(name, bufs, params, grid, threads)


def _qk_configs(heads, kv_heads, vname, nsgs):
    H = heads + kv_heads
    out = []
    if vname == "qk_norm_rope_v1":
        out.append((1, (H, 1, 1), (32, 1, 1)))
    else:
        for nsg in nsgs:
            out.append((nsg, ((H + nsg - 1) // nsg, 1, 1), (32 * nsg, 1, 1)))
    return out


def test_qk_bit_exact(m_ref, m_proto, rng, max_tg):
    cases = [
        dict(heads=3, kv_heads=2, hd=32, max_seq=8, pos=5, offs=(0,) * 9),
        dict(heads=4, kv_heads=2, hd=128, max_seq=16, pos=9, offs=(0,) * 9),
        dict(heads=16, kv_heads=8, hd=128, max_seq=1024, pos=64, offs=(0,) * 9),
        dict(heads=16, kv_heads=8, hd=128, max_seq=1024, pos=256, offs=(0,) * 9),
        dict(heads=4, kv_heads=2, hd=128, max_seq=16, pos=9,
             offs=(64, 32, 96, 16, 48, 8, 24, 128, 256)),
    ]
    all_nsgs = [g for g in (1, 2, 3, 4, 6, 8, 12, 24) if 32 * g <= max_tg]
    for c in cases:
        data = _make_qk_inputs(rng, c["heads"], c["kv_heads"], c["hd"])
        bufs_r, params_r, sizes = _qk_buffers(
            m_ref, data, c["heads"], c["kv_heads"], c["hd"], c["max_seq"], c["pos"], c["offs"])
        _run_qk(m_ref, "qk_norm_rope", bufs_r, params_r,
                (c["heads"] + c["kv_heads"], 1, 1), (32, 1, 1))
        ref = [m_ref.read(b, s) for b, s in zip(bufs_r, sizes)]
        for vname in QK_VARIANTS:
            for nsg, grid, threads in _qk_configs(c["heads"], c["kv_heads"], vname, all_nsgs):
                bufs_v, params_v, _ = _qk_buffers(
                    m_proto, data, c["heads"], c["kv_heads"], c["hd"], c["max_seq"], c["pos"], c["offs"])
                _run_qk(m_proto, vname, bufs_v, params_v, grid, threads)
                got = [m_proto.read(b, s) for b, s in zip(bufs_v, sizes)]
                if got != ref:
                    names = ("q", "k", "v", "qn", "kn", "cos", "sin", "kc", "vc")
                    bad = [nm for nm, a, b in zip(names, got, ref) if a != b]
                    print(f"FAIL {vname} heads={c['heads']} kv={c['kv_heads']} hd={c['hd']} "
                          f"pos={c['pos']} nsg={nsg}: buffers differ {bad}")
                    raise SystemExit(1)
        print(f"PASS qk_norm_rope bit-exact heads={c['heads']} kv_heads={c['kv_heads']} "
              f"hd={c['hd']} max_seq={c['max_seq']} pos={c['pos']} offs={c['offs']} "
              f"(v1/v2 x nsg={all_nsgs}, full buffers incl. KV cache)")


# ---------------------------------------------------------------------------
# Timing: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, params, grid, threads, reps):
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
    tk._send(cb, "commit", None, [])
    tk._send(cb, "waitUntilCompleted", None, [])
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def _cb(cfg, reps):
    m, name, buffers, params, grid, threads = cfg
    return _encode_cb(m, name, buffers, params, grid, threads, reps)


def _bench_pair(base_cfg, var_cfg, reps=REPS, pairs=PAIRS):
    _cb(base_cfg, 2)
    _cb(var_cfg, 2)
    s_b, s_v = [], []
    for i in range(pairs):
        if i % 2 == 0:
            s_b.append(_cb(base_cfg, reps))
            s_v.append(_cb(var_cfg, reps))
        else:
            s_v.append(_cb(var_cfg, reps))
            s_b.append(_cb(base_cfg, reps))
    med_b = float(np.median(s_b))
    med_v = float(np.median(s_v))
    ratio = float(np.median([b / v for b, v in zip(s_b, s_v)]))
    return med_b * 1e6, med_v * 1e6, ratio


def _sanity_rq(m_ref, m_proto, base_bufs, base_params, sizes, x, w, offs, vname, nsg):
    bufs_v, params_v, _ = _rq_buffers(m_proto, x, w, EPS, offs)
    _run_rq(m_proto, vname, bufs_v, params_v, nsg)
    ref_o = m_ref.read(base_bufs[2], sizes[2])
    ref_q = m_ref.read(base_bufs[3], sizes[3])
    got_o = m_proto.read(bufs_v[2], sizes[2])
    got_q = m_proto.read(bufs_v[3], sizes[3])
    if got_o != ref_o or got_q != ref_q:
        print(f"FAIL bench-shape bit-exact {vname} nsg={nsg}")
        raise SystemExit(1)


def bench_rq(m_ref, m_proto, rng, max_tg):
    n = 1024
    x, w = _make_rq_inputs(rng, n)
    bufs_r, params_r, sizes = _rq_buffers(m_ref, x, w, EPS)
    _run_rq(m_ref, "rmsnorm_quantize", bufs_r, params_r, 1)
    base = (m_ref, "rmsnorm_quantize", bufs_r, params_r, (1, 1, 1), (32, 1, 1))
    nsgs = [g for g in (1, 2, 4, 8, 16, 32) if 32 * g <= max_tg]
    print(f"\nrmsnorm_quantize n={n} (GPU kernel time, {REPS} dispatches/cb, "
          f"{PAIRS} interleaved pairs, median):")
    print(f"  {'variant':<24} {'nsg':>3} {'thr':>5} {'base us':>9} {'var us':>9} {'speedup':>8}")
    rows = []
    for vname in RQ_VARIANTS:
        for nsg in nsgs:
            _sanity_rq(m_ref, m_proto, bufs_r, params_r, sizes, x, w, (0, 0, 0, 0), vname, nsg)
            bufs_v, params_v, _ = _rq_buffers(m_proto, x, w, EPS)
            var = (m_proto, vname, bufs_v, params_v, (1, 1, 1), (32 * nsg, 1, 1))
            b, v, r = _bench_pair(base, var)
            rows.append((vname, nsg, b, v, r))
            print(f"  {vname:<24} {nsg:>3} {32 * nsg:>5} {b:>9.2f} {v:>9.2f} {r:>7.2f}x")
    return rows


def bench_qk(m_ref, m_proto, rng, heads, kv_heads, hd, max_seq, pos, max_tg):
    data = _make_qk_inputs(rng, heads, kv_heads, hd)
    H = heads + kv_heads
    bufs_r, params_r, sizes = _qk_buffers(m_ref, data, heads, kv_heads, hd, max_seq, pos)
    _run_qk(m_ref, "qk_norm_rope", bufs_r, params_r, (H, 1, 1), (32, 1, 1))
    base = (m_ref, "qk_norm_rope", bufs_r, params_r, (H, 1, 1), (32, 1, 1))
    ref = [m_ref.read(b, s) for b, s in zip(bufs_r, sizes)]
    all_nsgs = [g for g in (1, 2, 3, 4, 6, 8, 12, 24) if 32 * g <= max_tg and g <= H]
    print(f"\nqk_norm_rope heads={heads} kv_heads={kv_heads} head_dim={hd} "
          f"max_seq={max_seq} pos={pos} (GPU kernel time, {REPS} dispatches/cb, "
          f"{PAIRS} interleaved pairs, median):")
    print(f"  {'variant':<20} {'nsg':>3} {'grid':>5} {'thr':>5} {'base us':>9} {'var us':>9} {'speedup':>8}")
    rows = []
    for vname in QK_VARIANTS:
        for nsg, grid, threads in _qk_configs(heads, kv_heads, vname, all_nsgs):
            bufs_v, params_v, _ = _qk_buffers(m_proto, data, heads, kv_heads, hd, max_seq, pos)
            _run_qk(m_proto, vname, bufs_v, params_v, grid, threads)
            got = [m_proto.read(b, s) for b, s in zip(bufs_v, sizes)]
            if got != ref:
                print(f"FAIL bench-shape bit-exact {vname} nsg={nsg}")
                raise SystemExit(1)
            var = (m_proto, vname, bufs_v, params_v, grid, threads)
            b, v, r = _bench_pair(base, var)
            rows.append((vname, nsg, grid[0], 32 * (1 if vname.endswith("_v1") else nsg), b, v, r))
            print(f"  {vname:<20} {nsg:>3} {grid[0]:>5} {rows[-1][3]:>5} {b:>9.2f} {v:>9.2f} {r:>7.2f}x")
    return rows


def main() -> int:
    m_ref = tk.Metal(MSL_REF.read_text())
    m_proto = tk.Metal(MSL_PROTO.read_text())
    rng = np.random.default_rng(20261223)
    max_tg = min(_max_tg_threads(m_ref), _max_tg_threads(m_proto))
    print(f"device maxThreadsPerThreadgroup={max_tg}")

    print("\n== bit-exact vs kernels.msl ==")
    test_rq_bit_exact(m_ref, m_proto, rng, max_tg)
    test_qk_bit_exact(m_ref, m_proto, rng, max_tg)
    print("PASS all bit-exact checks (rmsnorm_quantize + qk_norm_rope)")

    print("\n== latency (real 0.6B shapes) ==")
    rq_rows = bench_rq(m_ref, m_proto, rng, max_tg)
    qk_rows = []
    for pos in (64, 256):
        qk_rows += bench_qk(m_ref, m_proto, rng, 16, 8, 128, 1024, pos, max_tg)

    print("\n== summary ==")
    rq_base = float(np.median([r[2] for r in rq_rows]))
    rq_best = min(rq_rows, key=lambda r: r[3])
    print(f"rmsnorm_quantize n=1024: base {rq_base:.2f} us; best {rq_best[0]} nsg={rq_best[1]} "
          f"{rq_best[3]:.2f} us ({rq_best[2] / rq_best[3]:.2f}x)")
    qk_base = float(np.median([r[4] for r in qk_rows]))
    qk_best = min(qk_rows, key=lambda r: r[5])
    print(f"qk_norm_rope (16/8/128, pos=64/256): base {qk_base:.2f} us; best {qk_best[0]} "
          f"nsg={qk_best[1]} {qk_best[5]:.2f} us ({qk_best[4] / qk_best[5]:.2f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
