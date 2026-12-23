#!/usr/bin/env python3
"""Latency prototypes for qk_norm_rope_batch (prefill 4-token chunk).

Compiles kernels_qkb_proto.msl through the ctypes Metal harness in
test_kernels.py and compares every variant against the production
qk_norm_rope_batch in kernels.msl (same harness, same inputs):

1. Bit-exactness: the full raw bytes of all nine buffers (q, k, v, qn, kn,
   cos, sin, kcache, vcache) must match kernels.msl byte-for-byte, including
   sentinel padding around every region, the untouched KV cache rows and the
   byte offsets case (nonzero buffer offsets). Covered shapes include hd=32/64/
   96 (generic path) and hd=128 (unrolled path), the real 0.6B shape at
   base_pos=60/252, and tokens=2.
2. Latency: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   REPS=50 back-to-back dispatches in one command buffer (encode/commit/wait
   excluded), baseline and variant interleaved in alternating pairs, median of
   per-pair ratios. Real 0.6B shapes: heads=16 kv_heads=8 head_dim=128
   max_seq=1024 tokens=4, base_pos=60 and 252.

Variants (same parameter table as qk_norm_rope_batch):
  v2  baseline mapping (grid = tokens*H, threads = 32), optimized body
  v3  token-grouped: NSG simdgroups/tg = NSG tokens of the same head,
      grid = (tokens/NSG)*H, threads = 32*NSG (requires tokens % NSG == 0)
  v4  head-grouped: NSG simdgroups/tg = NSG strided heads of the same token,
      grid = tokens*(H/NSG), threads = 32*NSG (requires H % NSG == 0)
  v5  v4 + sum * 2^-7 instead of precise::divide(sum, 128.0f) (hd=128 only)
  v6  v3 + sum * 2^-7 instead of precise::divide(sum, 128.0f) (hd=128 only)

Usage: python3 test_qkb_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness)

MSL_REF = HERE / "kernels.msl"
MSL_PROTO = HERE / "kernels_qkb_proto.msl"

REPS = 50
PAIRS = 31
EPS = np.float32(1e-6)
NAMES = ("q", "k", "v", "qn", "kn", "cos", "sin", "kc", "vc")
VARIANTS = ("qk_norm_rope_batch_v2", "qk_norm_rope_batch_v3",
            "qk_norm_rope_batch_v4", "qk_norm_rope_batch_v5",
            "qk_norm_rope_batch_v6")
NSG_LIST = (1, 2, 3, 4, 6, 8)
PAD = 0xA5          # sentinel for q/k/v/qn/kn/cos/sin padding
CACHE_PAD = 0x5A    # sentinel for untouched KV cache rows / padding


# ---------------------------------------------------------------------------
# inputs / buffers
# ---------------------------------------------------------------------------
def _make_inputs(rng, cfg):
    tokens, heads, kv_heads, hd = cfg["tokens"], cfg["heads"], cfg["kv_heads"], cfg["hd"]
    q = rng.standard_normal((tokens, heads, hd)).astype(np.float32)
    k = rng.standard_normal((tokens, kv_heads, hd)).astype(np.float32)
    v = rng.standard_normal((tokens, kv_heads, hd)).astype(np.float32)
    qn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
    kn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
    ang = rng.random((tokens, hd // 2)).astype(np.float32) * 6.283
    cs = np.cos(ang).astype(np.float32)
    sn = np.sin(ang).astype(np.float32)
    return q, k, v, qn, kn, cs, sn


def _regions(cfg, offs):
    tokens, heads, kv_heads, hd, max_seq = (cfg["tokens"], cfg["heads"], cfg["kv_heads"],
                                            cfg["hd"], cfg["max_seq"])
    cs = hd // 2
    lens = [
        tokens * heads * hd * 4 + 64,
        tokens * kv_heads * hd * 4 + 64,
        tokens * kv_heads * hd * 4 + 64,
        hd * 4 + 32,
        hd * 4 + 32,
        tokens * cs * 4 + 32,
        tokens * cs * 4 + 32,
        kv_heads * max_seq * hd * 4 + 64,
        kv_heads * max_seq * hd * 4 + 64,
    ]
    return [o + n for o, n in zip(offs, lens)]


def _qkb_buffers(m, data, cfg, offs=(0,) * 9):
    """Fresh buffers filled with sentinels; payloads placed at byte `offs`."""
    q, k, v, qn, kn, cs, sn = data
    totals = _regions(cfg, offs)
    payloads = [q.tobytes(), k.tobytes(), v.tobytes(), qn.tobytes(), kn.tobytes(),
                cs.tobytes(), sn.tobytes(), None, None]
    fills = [PAD] * 7 + [CACHE_PAD] * 2
    bufs = []
    for total, payload, off, fill in zip(totals, payloads, offs, fills):
        blob = bytearray([fill]) * total
        if payload is not None:
            blob[off:off + len(payload)] = payload
        bufs.append(m.buffer(bytes(blob)))
    heads, kv_heads, hd = cfg["heads"], cfg["kv_heads"], cfg["hd"]
    params = [c_uint64(o) for o in offs] + [
        c_uint(hd), c_uint(heads), c_uint(kv_heads), c_uint(cfg["max_seq"]),
        c_uint(cfg["base_pos"]), c_uint(heads * hd), c_uint(kv_heads * hd),
        c_uint(hd // 2), c_float(float(EPS)),
    ]
    return bufs, params, totals


def _base_dispatch(cfg):
    H = cfg["heads"] + cfg["kv_heads"]
    return (cfg["tokens"] * H, 1, 1), (32, 1, 1)


def _variant_configs(cfg, vname):
    tokens, heads, kv_heads = cfg["tokens"], cfg["heads"], cfg["kv_heads"]
    H = heads + kv_heads
    out = []
    if vname == "qk_norm_rope_batch_v2":
        out.append(((tokens * H, 1, 1), (32, 1, 1)))
    elif vname in ("qk_norm_rope_batch_v3", "qk_norm_rope_batch_v6"):
        for nsg in NSG_LIST:
            if tokens % nsg == 0:
                out.append((((tokens // nsg) * H, 1, 1), (32 * nsg, 1, 1)))
    else:  # v4 / v5
        for nsg in NSG_LIST:
            if H % nsg == 0:
                out.append(((tokens * (H // nsg), 1, 1), (32 * nsg, 1, 1)))
    return out


# ---------------------------------------------------------------------------
# 1. bit-exactness vs kernels.msl qk_norm_rope_batch
# ---------------------------------------------------------------------------
def test_bit_exact(m_ref, m_proto, rng):
    cases = [
        dict(tokens=4, heads=3, kv_heads=2, hd=32, max_seq=8, base_pos=5),
        dict(tokens=4, heads=2, kv_heads=1, hd=96, max_seq=8, base_pos=2),
        dict(tokens=4, heads=8, kv_heads=4, hd=64, max_seq=32, base_pos=28),
        dict(tokens=4, heads=4, kv_heads=2, hd=128, max_seq=16, base_pos=9),
        dict(tokens=4, heads=16, kv_heads=8, hd=128, max_seq=1024, base_pos=60),
        dict(tokens=4, heads=16, kv_heads=8, hd=128, max_seq=1024, base_pos=252),
        dict(tokens=2, heads=4, kv_heads=2, hd=128, max_seq=16, base_pos=3),
        dict(tokens=4, heads=4, kv_heads=2, hd=128, max_seq=16, base_pos=9,
             offs=(64, 32, 96, 16, 48, 8, 24, 128, 256)),
    ]
    n_checks = 0
    for c in cases:
        cfg = dict(c)
        offs = cfg.pop("offs", (0,) * 9)
        data = _make_inputs(rng, cfg)
        bufs_r, params_r, totals = _qkb_buffers(m_ref, data, cfg, offs)
        grid, threads = _base_dispatch(cfg)
        m_ref.run("qk_norm_rope_batch", bufs_r, params_r, grid, threads)
        ref = [m_ref.read(b, t) for b, t in zip(bufs_r, totals)]
        for vname in VARIANTS:
            for grid, threads in _variant_configs(cfg, vname):
                bufs_v, params_v, _ = _qkb_buffers(m_proto, data, cfg, offs)
                m_proto.run(vname, bufs_v, params_v, grid, threads)
                got = [m_proto.read(b, t) for b, t in zip(bufs_v, totals)]
                n_checks += 1
                if got != ref:
                    bad = [nm for nm, a, b in zip(NAMES, got, ref) if a != b]
                    print(f"FAIL {vname} tokens={cfg['tokens']} heads={cfg['heads']} "
                          f"kv={cfg['kv_heads']} hd={cfg['hd']} max_seq={cfg['max_seq']} "
                          f"base_pos={cfg['base_pos']} offs={offs} grid={grid} threads={threads}: "
                          f"buffers differ {bad}")
                    raise SystemExit(1)
        print(f"PASS bit-exact tokens={cfg['tokens']} heads={cfg['heads']} kv_heads={cfg['kv_heads']} "
              f"hd={cfg['hd']} max_seq={cfg['max_seq']} base_pos={cfg['base_pos']} offs={offs} "
              f"(all variants x nsg, full buffers incl. sentinels + KV cache)")
    print(f"PASS all {n_checks} bit-exact checks vs kernels.msl qk_norm_rope_batch")


# ---------------------------------------------------------------------------
# 2. timing: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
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


def bench(m_ref, m_proto, rng, base_pos):
    cfg = dict(tokens=4, heads=16, kv_heads=8, hd=128, max_seq=1024, base_pos=base_pos)
    data = _make_inputs(rng, cfg)
    bufs_r, params_r, totals = _qkb_buffers(m_ref, data, cfg)
    grid_r, threads_r = _base_dispatch(cfg)
    m_ref.run("qk_norm_rope_batch", bufs_r, params_r, grid_r, threads_r)
    ref = [m_ref.read(b, t) for b, t in zip(bufs_r, totals)]
    base = (m_ref, "qk_norm_rope_batch", bufs_r, params_r, grid_r, threads_r)

    print(f"\nqk_norm_rope_batch tokens=4 heads=16 kv_heads=8 head_dim=128 max_seq=1024 "
          f"base_pos={base_pos} (GPU kernel time, {REPS} dispatches/cb, "
          f"{PAIRS} interleaved pairs, median):")
    print(f"  {'variant':<24} {'nsg':>3} {'grid':>5} {'thr':>4} {'base us':>9} {'var us':>9} {'speedup':>8}")
    rows = []
    for vname in VARIANTS:
        for grid, threads in _variant_configs(cfg, vname):
            bufs_v, params_v, _ = _qkb_buffers(m_proto, data, cfg)
            m_proto.run(vname, bufs_v, params_v, grid, threads)
            got = [m_proto.read(b, t) for b, t in zip(bufs_v, totals)]
            if got != ref:
                print(f"FAIL bench-shape bit-exact {vname} grid={grid} threads={threads}")
                raise SystemExit(1)
            var = (m_proto, vname, bufs_v, params_v, grid, threads)
            b, v, r = _bench_pair(base, var)
            nsg = threads[0] // 32
            rows.append(dict(variant=vname, nsg=nsg, grid=grid[0], threads=threads[0],
                             base=b, var=v, ratio=r, base_pos=base_pos))
            print(f"  {vname:<24} {nsg:>3} {grid[0]:>5} {threads[0]:>4} "
                  f"{b:>9.2f} {v:>9.2f} {r:>7.2f}x")
    return rows


def main() -> int:
    m_ref = tk.Metal(MSL_REF.read_text())
    m_proto = tk.Metal(MSL_PROTO.read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact vs kernels.msl qk_norm_rope_batch ==")
    test_bit_exact(m_ref, m_proto, rng)

    print("\n== latency (real 0.6B shapes) ==")
    rows = []
    for base_pos in (60, 252):
        rows += bench(m_ref, m_proto, rng, base_pos)

    print("\n== summary ==")
    for base_pos in (60, 252):
        sub = [r for r in rows if r["base_pos"] == base_pos]
        base_us = float(np.median([r["base"] for r in sub]))
        best = min(sub, key=lambda r: r["var"])
        best_ratio = max(sub, key=lambda r: r["ratio"])
        print(f"base_pos={base_pos}: baseline {base_us:.2f} us; fastest {best['variant']} "
              f"nsg={best['nsg']} grid={best['grid']} thr={best['threads']} {best['var']:.2f} us "
              f"({best_ratio['ratio']:.2f}x pair ratio / {best['base'] / best['var']:.2f}x median); "
              f"best pair ratio {best_ratio['ratio']:.2f}x at {best_ratio['variant']} nsg={best_ratio['nsg']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
