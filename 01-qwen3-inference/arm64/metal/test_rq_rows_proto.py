#!/usr/bin/env python3
"""rmsnorm_quantize_rows latency prototype: multi-simdgroup per row.

Compiles kernels_rq_rows_proto.msl through the ctypes Metal harness in
test_kernels.py and compares it against the production rmsnorm_quantize_rows
in kernels.msl (same harness, same inputs):

1. Bit-exactness: o[] and q[] buffers (raw bytes, including sentinel-filled
   offsets / xq_stride padding / tail bytes that must stay untouched) must match
   kernels.msl bit-for-bit for n=64/1024/3072, custom byte offsets and
   xq_stride, zero blocks, tiny-amax blocks and an all-zero row.
2. Latency: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   REPS=50 back-to-back dispatches in one command buffer (encode/commit/wait
   excluded), baseline and variant interleaved in alternating pairs, median of
   per-pair ratios. Shapes: 4 rows x n=1024 and 4 rows x n=3072.

Usage: python3 test_rq_rows_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness)

MSL_REF = HERE / "kernels.msl"
MSL_PROTO = HERE / "kernels_rq_rows_proto.msl"

REPS = 50
PAIRS = 31
EPS = np.float32(1e-6)
REF_NAME = "rmsnorm_quantize_rows"
V2_NAME = "rmsnorm_quantize_rows_v2"
BENCH_NSGS = (4, 8, 16)          # 128 / 256 / 512 threads
ALL_NSGS = (1, 2, 4, 8, 16, 32)


def _max_tg_threads(m):
    try:
        sz = tk._send(m.device, "maxThreadsPerThreadgroup", tk.MTLSize, [])
        return int(sz.width)
    except Exception:
        return 1024


def _align64(v):
    return (v + 63) & ~63


def _sentinel(length, seed=0x5A):
    """Deterministic non-zero byte pattern so any stray write is detected."""
    if length <= 0:
        return b""
    return bytes(((i * 37 + 11 + seed) & 0xFF) for i in range(length))


def _row_stride(n, extra=0):
    return _align64(n + (n // 32) * 4 + extra)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def _make_inputs(rng, rows, n, kind="normal"):
    x = (rng.standard_normal((rows, n)) * 0.9).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    if kind == "mixed":
        nb = n // 32
        # row 0: normal
        # row 1: tiny-amax block (< 2^-121 path) + zero block (amax == 0 path)
        if rows > 1:
            x[1, 0:32] = (rng.standard_normal(32) * 1e-42).astype(np.float32)
            x[1, (nb - 1) * 32:nb * 32] = 0.0
            if nb >= 4:
                x[1, 64:96] = 0.0
        # row 2: all zeros (sum == 0, every amax == 0)
        if rows > 2:
            x[2, :] = 0.0
        # row 3: entirely tiny (whole row takes the tiny-amax branch)
        if rows > 3:
            x[3, :] = (rng.standard_normal(n) * 1e-42).astype(np.float32)
    return x, w


# ---------------------------------------------------------------------------
# buffers / runners (params identical to rmsnorm_quantize_rows)
# ---------------------------------------------------------------------------
def _rq_rows_buffers(m, x, w, eps, offs=(0, 0, 0, 0), stride=None):
    rows, n = x.shape
    nb = n // 32
    if stride is None:
        stride = _row_stride(n)
    x_off, w_off, o_off, q_off = offs
    x_blob = bytes(x_off) + x.tobytes()
    w_blob = bytes(w_off) + w.tobytes()
    o_len = o_off + rows * n * 4
    q_len = q_off + rows * stride
    o_blob = _sentinel(o_off) + _sentinel(rows * n * 4, seed=0x33)
    q_blob = _sentinel(q_off, seed=0x11) + _sentinel(rows * stride, seed=0x77)
    bufs = [m.buffer(x_blob), m.buffer(w_blob), m.buffer(o_blob), m.buffer(q_blob)]
    params = [c_uint64(x_off), c_uint64(w_off), c_uint64(o_off), c_uint64(q_off),
              c_uint(n), c_float(float(eps)), c_uint(stride)]
    sizes = [len(x_blob), len(w_blob), o_len, q_len]
    meta = dict(rows=rows, n=n, nb=nb, stride=stride, offs=offs,
                o_init=o_blob, q_init=q_blob)
    return bufs, params, sizes, meta


def _run(m, name, bufs, params, rows, nsg):
    m.run(name, bufs, params, (rows, 1, 1), (32 * nsg, 1, 1))


def _check_untouched(got_o, got_q, meta):
    """Sentinel regions (offsets, xq_stride padding, tails) must be unchanged."""
    rows, n, nb, stride = meta["rows"], meta["n"], meta["nb"], meta["stride"]
    _, _, o_off, q_off = meta["offs"]
    o_init, q_init = meta["o_init"], meta["q_init"]
    if got_o[:o_off] != o_init[:o_off]:
        raise SystemExit("FAIL o bytes before offset were modified")
    if got_q[:q_off] != q_init[:q_off]:
        raise SystemExit("FAIL q bytes before offset were modified")
    for r in range(rows):
        # q row r: written part is [q_off + r*stride, q_off + r*stride + n + nb*4)
        s = q_off + r * stride + n + nb * 4
        e = q_off + (r + 1) * stride
        if got_q[s:e] != q_init[s:e]:
            raise SystemExit(f"FAIL q row {r} xq_stride padding bytes were modified")
    if got_q[q_off + rows * stride:] != q_init[q_off + rows * stride:]:
        raise SystemExit("FAIL q tail bytes were modified")
    if got_o[o_off + rows * n * 4:] != o_init[o_off + rows * n * 4:]:
        raise SystemExit("FAIL o tail bytes were modified")


def test_bit_exact(m_ref, m_proto, rng, max_tg):
    cases = [
        dict(rows=4, n=64, kind="normal", offs=(0, 0, 0, 0), extra=0),
        dict(rows=4, n=1024, kind="normal", offs=(0, 0, 0, 0), extra=0),
        dict(rows=4, n=3072, kind="normal", offs=(0, 0, 0, 0), extra=0),
        dict(rows=4, n=1024, kind="mixed", offs=(0, 0, 0, 0), extra=0),
        dict(rows=4, n=64, kind="mixed", offs=(0, 0, 0, 0), extra=0),
        dict(rows=4, n=1024, kind="mixed", offs=(64, 128, 256, 64), extra=0),
        dict(rows=4, n=256, kind="mixed", offs=(64, 128, 256, 64), extra=128),
        dict(rows=3, n=3072, kind="mixed", offs=(128, 64, 192, 256), extra=64),
    ]
    nsgs = [g for g in ALL_NSGS if 32 * g <= max_tg]
    for c in cases:
        x, w = _make_inputs(rng, c["rows"], c["n"], c["kind"])
        stride = _row_stride(c["n"], c["extra"])
        bufs_r, params_r, sizes, meta = _rq_rows_buffers(m_ref, x, w, EPS, c["offs"], stride)
        _run(m_ref, REF_NAME, bufs_r, params_r, c["rows"], 1)
        ref_o = m_ref.read(bufs_r[2], sizes[2])
        ref_q = m_ref.read(bufs_r[3], sizes[3])
        _check_untouched(ref_o, ref_q, meta)
        for nsg in nsgs:
            bufs_v, params_v, _, _ = _rq_rows_buffers(m_proto, x, w, EPS, c["offs"], stride)
            _run(m_proto, V2_NAME, bufs_v, params_v, c["rows"], nsg)
            got_o = m_proto.read(bufs_v[2], sizes[2])
            got_q = m_proto.read(bufs_v[3], sizes[3])
            if got_o != ref_o or got_q != ref_q:
                o_bad = np.flatnonzero(
                    np.frombuffer(got_o, dtype="u4") != np.frombuffer(ref_o, dtype="u4"))
                q_bad = [k for k in range(min(len(got_q), len(ref_q)))
                         if got_q[k] != ref_q[k]]
                print(f"FAIL {V2_NAME} rows={c['rows']} n={c['n']} kind={c['kind']} "
                      f"offs={c['offs']} stride={stride} nsg={nsg}: "
                      f"o_u4_mismatch={o_bad.size} q_byte_mismatch={len(q_bad)} "
                      f"first_q={q_bad[:8]}")
                raise SystemExit(1)
            _check_untouched(got_o, got_q, meta)
        print(f"PASS {V2_NAME} bit-exact rows={c['rows']} n={c['n']} kind={c['kind']} "
              f"offs={c['offs']} stride={stride} (nsg={nsgs}; o u4 + q bytes + sentinels)")
    return True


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
    """Interleaved alternating pairs. The GPU is shared with other clients, so
    a sample can be inflated by preemption; the minimum over interleaved
    samples is the least-contended estimate, the median is reported too."""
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
    b_min, v_min = min(s_b) * 1e6, min(s_v) * 1e6
    b_med, v_med = float(np.median(s_b)) * 1e6, float(np.median(s_v)) * 1e6
    r_med = float(np.median([b / v for b, v in zip(s_b, s_v)]))
    return dict(b_min=b_min, v_min=v_min, r_min=b_min / v_min,
                b_med=b_med, v_med=v_med, r_med=r_med)


def bench_shape(m_ref, m_proto, rng, rows, n, nsgs):
    x, w = _make_inputs(rng, rows, n, "normal")
    stride = _row_stride(n)
    bufs_r, params_r, sizes, _ = _rq_rows_buffers(m_ref, x, w, EPS, (0, 0, 0, 0), stride)
    _run(m_ref, REF_NAME, bufs_r, params_r, rows, 1)
    ref_o = m_ref.read(bufs_r[2], sizes[2])
    ref_q = m_ref.read(bufs_r[3], sizes[3])
    base = (m_ref, REF_NAME, bufs_r, params_r, (rows, 1, 1), (32, 1, 1))
    print(f"\n{REF_NAME} rows={rows} n={n} (GPU kernel time, {REPS} dispatches/cb, "
          f"{PAIRS} interleaved pairs):")
    print(f"  {'variant':<26} {'nsg':>3} {'thr':>5} "
          f"{'base min':>9} {'var min':>9} {'x min':>6} "
          f"{'base med':>9} {'var med':>9} {'x med':>6}")
    rows_out = []
    for nsg in nsgs:
        bufs_v, params_v, _, _ = _rq_rows_buffers(m_proto, x, w, EPS, (0, 0, 0, 0), stride)
        _run(m_proto, V2_NAME, bufs_v, params_v, rows, nsg)
        if (m_proto.read(bufs_v[2], sizes[2]) != ref_o
                or m_proto.read(bufs_v[3], sizes[3]) != ref_q):
            print(f"FAIL bench-shape bit-exact {V2_NAME} nsg={nsg}")
            raise SystemExit(1)
        var = (m_proto, V2_NAME, bufs_v, params_v, (rows, 1, 1), (32 * nsg, 1, 1))
        s = _bench_pair(base, var)
        rows_out.append((nsg, 32 * nsg, s))
        print(f"  {V2_NAME:<26} {nsg:>3} {32 * nsg:>5} "
              f"{s['b_min']:>9.2f} {s['v_min']:>9.2f} {s['r_min']:>5.2f}x "
              f"{s['b_med']:>9.2f} {s['v_med']:>9.2f} {s['r_med']:>5.2f}x")
    return rows_out


def main() -> int:
    m_ref = tk.Metal(MSL_REF.read_text())
    m_proto = tk.Metal(MSL_PROTO.read_text())
    rng = np.random.default_rng(20261223)
    max_tg = min(_max_tg_threads(m_ref), _max_tg_threads(m_proto))
    print(f"device maxThreadsPerThreadgroup={max_tg}")

    print("\n== bit-exact vs kernels.msl rmsnorm_quantize_rows ==")
    test_bit_exact(m_ref, m_proto, rng, max_tg)
    print("PASS all bit-exact checks")

    print("\n== latency (4 rows, prefill batch shapes) ==")
    nsgs = [g for g in ALL_NSGS if 32 * g <= max_tg]
    r1024 = bench_shape(m_ref, m_proto, rng, 4, 1024, nsgs)
    r3072 = bench_shape(m_ref, m_proto, rng, 4, 3072, nsgs)

    print("\n== summary (min-based, interleaved) ==")
    for label, res in (("n=1024 x4", r1024), ("n=3072 x4", r3072)):
        best = min(res, key=lambda r: r[2]["v_min"])
        base_med = float(np.median([r[2]["b_min"] for r in res]))
        print(f"{label}: base {base_med:.2f} us; best nsg={best[0]} ({best[1]} thr) "
              f"{best[2]['v_min']:.2f} us ({best[2]['r_min']:.2f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
