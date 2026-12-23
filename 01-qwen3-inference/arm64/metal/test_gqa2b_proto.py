#!/usr/bin/env python3
"""attn_decode_quantize_batch_gqa2 prototype test (GQA2 prefill attention).

Reference: kernels.msl's attn_decode_quantize_batch (grid = 4*n_heads, one
threadgroup per (tok, head)). Compared byte-for-byte (full buffer bytes, so
padding sentinels are covered too) with ONE attn_decode_quantize_batch_gqa2
dispatch from kernels_gqa2b_proto.msl (grid = 4*n_kv_heads, one threadgroup
per (tok, kv_head) handling gqa_ratio == 2 q heads with a single k/v read):

  o   : fp32 att_out batch (4 rows x q_dim)
  aux : 4*n_heads inv-sums (same tg slots as the baseline)
  scr : 4*n_heads*max_seq scores (same tg slots as the baseline)
  xq  : q8_0 batch rows (q_dim int8 + q_dim/32 fp32 scales, per-token stride)

GPU timing: GPUStartTime/GPUEndTime of a command buffer holding `reps`
dispatches (reps=40), 31 interleaved pairs, median; heads=16 kv=8 hd=128
max_seq=1024 at base_pos=60 and 252.

Usage: python3 test_gqa2b_proto.py
"""
import sys
from ctypes import c_double, c_float, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness)

BATCH = 4
SENTINEL = 0x5A
REF_KERNEL = "attn_decode_quantize_batch"
NEW_KERNEL = "attn_decode_quantize_batch_gqa2"


# ---------------------------------------------------------------------------
# dispatch helpers (same style as test_attnb_proto.py)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# case layout: batch buffers exactly as metal_prefill lays them out
#   q   : 4 rows, stride = (q_dim + 2*kv_dim) * 4 bytes (qkv batch row)
#   o   : 4 rows, stride = q_dim * 4 bytes (+ o_pad)
#   xq  : 4 rows, stride = q_dim * 4 bytes (+ xq_pad); host uses bs_xq
#   scr : 4*n_heads*max_seq floats (tg = tok*n_heads + h slots)
#   aux : 4*n_heads floats (tg slots)
# ---------------------------------------------------------------------------
def make_case(rng, heads, kv_heads, head_dim, max_seq, base_pos,
              off=0, o_pad=0, xq_pad=0, q_pad=0, zero_kv_head=None):
    ratio = heads // kv_heads
    scale = float(np.float32(1.0 / np.sqrt(head_dim)))
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    q_stride = (q_dim + 2 * kv_dim) * 4 + q_pad
    o_stride = q_dim * 4 + o_pad
    xq_stride = q_dim * 4 + xq_pad

    q = rng.standard_normal((BATCH, heads, head_dim)).astype(np.float32)
    kc = rng.standard_normal((kv_heads, max_seq, head_dim)).astype(np.float32)
    vc = rng.standard_normal((kv_heads, max_seq, head_dim)).astype(np.float32)
    if zero_kv_head is not None:
        vc[zero_kv_head] = 0.0  # exercises the amax == 0 quantize path

    def sent(n):
        return bytearray([SENTINEL]) * n

    q_bytes = sent(off + BATCH * q_stride + 64)
    for tok in range(BATCH):
        for h in range(heads):
            b = off + tok * q_stride + h * head_dim * 4
            q_bytes[b:b + head_dim * 4] = q[tok, h].tobytes()
    kc_bytes = bytes(sent(off)) + kc.tobytes() + bytes(sent(64))
    vc_bytes = bytes(sent(off)) + vc.tobytes() + bytes(sent(64))
    o_bytes = bytes(sent(off + BATCH * o_stride + 64))
    scr_bytes = bytes(sent(off + BATCH * heads * max_seq * 4 + 64))
    aux_bytes = bytes(sent(BATCH * heads * 4 + 64))
    xq_bytes = bytes(sent(off + BATCH * xq_stride + 64))
    return dict(heads=heads, kv_heads=kv_heads, head_dim=head_dim,
                max_seq=max_seq, base_pos=base_pos, ratio=ratio, scale=scale,
                q_dim=q_dim, q_stride=q_stride, o_stride=o_stride,
                xq_stride=xq_stride, off=off,
                q_off=off, kc_off=off, vc_off=off, o_off=off, scr_off=off,
                xq_off=off, q_bytes=bytes(q_bytes), kc_bytes=kc_bytes,
                vc_bytes=vc_bytes, o_bytes=o_bytes, scr_bytes=scr_bytes,
                aux_bytes=aux_bytes, xq_bytes=xq_bytes)


def _make_buffers(m, c):
    return [m.buffer(c["q_bytes"]), m.buffer(c["kc_bytes"]),
            m.buffer(c["vc_bytes"]), m.buffer(c["o_bytes"]),
            m.buffer(c["scr_bytes"]), m.buffer(c["aux_bytes"]),
            m.buffer(c["xq_bytes"])]


def _params(c):
    return [
        (7, c_uint64(c["q_off"])), (8, c_uint64(c["kc_off"])),
        (9, c_uint64(c["vc_off"])), (10, c_uint64(c["o_off"])),
        (11, c_uint64(c["scr_off"])), (12, c_uint(c["head_dim"])),
        (13, c_uint(c["max_seq"])), (14, c_uint(c["base_pos"])),
        (15, c_uint(c["ratio"])), (16, c_float(c["scale"])),
        (17, c_uint64(c["xq_off"])), (18, c_uint(c["q_dim"])),
        (19, c_uint64(c["q_stride"])), (20, c_uint64(c["o_stride"])),
        (21, c_uint64(c["xq_stride"])),
    ]


def _buffers7(bufs):
    qb, kb, vb, ob, sb, ab, xb = bufs
    return [(0, qb), (1, kb), (2, vb), (3, ob), (4, sb), (5, ab), (6, xb)]


def _ref_ops(c, bufs):
    """Baseline attn_decode_quantize_batch: grid = 4*n_heads."""
    return [(REF_KERNEL, _buffers7(bufs), _params(c),
             (BATCH * c["heads"], 1, 1), (128, 1, 1))]


def _gqa2_ops(c, bufs):
    """GQA2 fused kernel: grid = 4*n_kv_heads."""
    return [(NEW_KERNEL, _buffers7(bufs), _params(c),
             (BATCH * c["kv_heads"], 1, 1), (128, 1, 1))]


# ---------------------------------------------------------------------------
# bit-exact comparison
# ---------------------------------------------------------------------------
def _written_windows(c):
    """Byte ranges the kernels are allowed to modify, per buffer."""
    o_win, xq_win, scr_win = [], [], []
    q_dim = c["q_dim"]
    xq_len = q_dim + (q_dim // 32) * 4
    for tok in range(BATCH):
        o_win.append((c["o_off"] + tok * c["o_stride"], q_dim * 4))
        xq_win.append((c["xq_off"] + tok * c["xq_stride"], xq_len))
        n = c["base_pos"] + tok + 1
        for h in range(c["heads"]):
            tg = tok * c["heads"] + h
            scr_win.append((c["scr_off"] + tg * c["max_seq"] * 4, n * 4))
    aux_win = [(0, BATCH * c["heads"] * 4)]
    return o_win, xq_win, scr_win, aux_win


def _sentinel_check(name, got, windows, sentinel=SENTINEL):
    exp = bytearray([sentinel]) * len(got)
    for start, length in windows:
        exp[start:start + length] = got[start:start + length]
    if bytes(exp) != got:
        i = next(i for i in range(len(got)) if got[i] != exp[i])
        print(f"FAIL sentinel {name}: byte {i} = 0x{got[i]:02x} outside written "
              f"windows (expected 0x{sentinel:02x})")
        return False
    return True


def _cmp(name, got, ref, label):
    if got == ref:
        return True
    n = min(len(got), len(ref))
    i = next((i for i in range(n) if got[i] != ref[i]), None)
    if i is not None:
        print(f"FAIL {name} {label}: first diff byte {i} "
              f"(got 0x{got[i]:02x} want 0x{ref[i]:02x})")
    else:
        print(f"FAIL {name} {label}: length {len(got)} vs {len(ref)}")
    return False


def run_case(m_ref, m_g, rng, **kw):
    c = make_case(rng, **kw)
    label = (f"heads={c['heads']} kv={c['kv_heads']} hd={c['head_dim']} "
             f"max_seq={c['max_seq']} base_pos={c['base_pos']} "
             f"(pos {c['base_pos']}..{c['base_pos'] + 3}) q_dim={c['q_dim']} "
             f"off={c['off']} q_stride={c['q_stride']} o_stride={c['o_stride']} "
             f"xq_stride={c['xq_stride']}")

    # --- baseline: 1x attn_decode_quantize_batch ---------------------------
    b_ref = _make_buffers(m_ref, c)
    _run_ops(m_ref, _ref_ops(c, b_ref))
    ref_o = m_ref.read(b_ref[3], len(c["o_bytes"]))
    ref_aux = m_ref.read(b_ref[5], len(c["aux_bytes"]))
    ref_scr = m_ref.read(b_ref[4], len(c["scr_bytes"]))
    ref_xq = m_ref.read(b_ref[6], len(c["xq_bytes"]))

    # --- gqa2: 1x attn_decode_quantize_batch_gqa2 --------------------------
    b_g = _make_buffers(m_g, c)
    _run_ops(m_g, _gqa2_ops(c, b_g))
    got_o = m_g.read(b_g[3], len(c["o_bytes"]))
    got_aux = m_g.read(b_g[5], len(c["aux_bytes"]))
    got_scr = m_g.read(b_g[4], len(c["scr_bytes"]))
    got_xq = m_g.read(b_g[6], len(c["xq_bytes"]))

    ok = True
    ok &= _cmp("o", got_o, ref_o, label)
    ok &= _cmp("aux", got_aux, ref_aux, label)
    ok &= _cmp("scr", got_scr, ref_scr, label)
    ok &= _cmp("xq", got_xq, ref_xq, label)
    o_win, xq_win, scr_win, aux_win = _written_windows(c)
    ok &= _sentinel_check("o(padding)", got_o, o_win)
    ok &= _sentinel_check("xq(padding)", got_xq, xq_win)
    ok &= _sentinel_check("scr(padding)", got_scr, scr_win)
    ok &= _sentinel_check("aux(padding)", got_aux, aux_win)
    if not ok:
        raise SystemExit(1)
    print(f"PASS bit-exact o+aux+scr+xq (+o/xq/scr/aux padding sentinels)  {label}")


CASES = [
    # required coverage (gqa_ratio == 2)
    dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, base_pos=0),
    dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, base_pos=60),
    dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, base_pos=252),
    dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, base_pos=508),
    dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, base_pos=4),
    dict(heads=8, kv_heads=4, head_dim=64, max_seq=128, base_pos=0),
    # non-zero buffer offsets
    dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, base_pos=60, off=16),
    dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, base_pos=4, off=8),
    dict(heads=8, kv_heads=4, head_dim=64, max_seq=128, base_pos=0, off=32),
    # non-tight strides: o/xq padding sentinels + q k/v gap untouched
    dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, base_pos=252, off=16,
         o_pad=64, xq_pad=128, q_pad=32),
    dict(heads=8, kv_heads=4, head_dim=64, max_seq=128, base_pos=0,
         o_pad=48, xq_pad=64),
    dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, base_pos=4, off=8,
         o_pad=32, xq_pad=96, q_pad=16),
    # head_dim > 128 (nc > 4) fused path; amax == 0 quantize path
    dict(heads=4, kv_heads=2, head_dim=160, max_seq=64, base_pos=5, off=16),
    dict(heads=16, kv_heads=8, head_dim=128, max_seq=512, base_pos=60,
         zero_kv_head=3),
    dict(heads=4, kv_heads=2, head_dim=32, max_seq=32, base_pos=4,
         zero_kv_head=1),
    # gqa_ratio != 2 fallback (per-head degrade): ratio 1 and ratio 4
    dict(heads=8, kv_heads=8, head_dim=64, max_seq=128, base_pos=3),
    dict(heads=8, kv_heads=2, head_dim=64, max_seq=128, base_pos=7, off=16,
         o_pad=48, xq_pad=64),
]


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


def _gpu_multi_time(series, reps=40, pairs=31):
    """series = [(m, ops), ...]; returns per-series list of per-rep GPU seconds."""
    for m, ops in series:
        _gpu_one(m, ops, reps)  # warm
    times = [[] for _ in series]
    for i in range(pairs):
        order = list(range(len(series)))
        k = i % len(series)
        order = order[k:] + order[:k]  # rotate to cancel drift
        for j in order:
            m, ops = series[j]
            times[j].append(_gpu_one(m, ops, reps))
    return times


def bench_pos(m_ref, m_g, rng, base_pos, reps=40, pairs=31):
    c = make_case(rng, heads=16, kv_heads=8, head_dim=128, max_seq=1024,
                  base_pos=base_pos)
    b_ref = _make_buffers(m_ref, c)
    ops_ref = _ref_ops(c, b_ref)
    b_g = _make_buffers(m_g, c)
    ops_g = _gqa2_ops(c, b_g)

    # sanity: bench-shape inputs must be bit-exact too
    _run_ops(m_ref, ops_ref)
    ref_o = m_ref.read(b_ref[3], len(c["o_bytes"]))
    ref_xq = m_ref.read(b_ref[6], len(c["xq_bytes"]))
    _run_ops(m_g, ops_g)
    got_o = m_g.read(b_g[3], len(c["o_bytes"]))
    got_xq = m_g.read(b_g[6], len(c["xq_bytes"]))
    if got_o != ref_o or got_xq != ref_xq:
        print(f"FAIL bench-shape bit-exact base_pos={base_pos}")
        raise SystemExit(1)

    times = _gpu_multi_time([(m_ref, ops_ref), (m_g, ops_g)],
                            reps=reps, pairs=pairs)
    tr, tg = times
    med_r = float(np.median(tr)) * 1e6
    med_g = float(np.median(tg)) * 1e6
    ratio = float(np.median([a / b for a, b in zip(tr, tg)]))
    print(f"  base_pos={base_pos:<3} pos {base_pos}..{base_pos + 3}:")
    print(f"    attn_decode_quantize_batch       {med_r:7.2f} us  "
          f"(spread {min(tr) * 1e6:.1f}-{max(tr) * 1e6:.1f})")
    print(f"    attn_decode_quantize_batch_gqa2  {med_g:7.2f} us  "
          f"(spread {min(tg) * 1e6:.1f}-{max(tg) * 1e6:.1f})  "
          f"speedup: {ratio:.3f}x  (ratio-of-medians {med_r / med_g:.3f}x)")
    return base_pos, med_r, med_g, ratio


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_g = tk.Metal((HERE / "kernels_gqa2b_proto.msl").read_text())
    rng = np.random.default_rng(20261223)

    print("== bit-exact: attn_decode_quantize_batch vs attn_decode_quantize_batch_gqa2 ==")
    for case in CASES:
        run_case(m_ref, m_g, rng, **case)
    print(f"PASS all {len(CASES)} gqa2 bit-exact cases")

    print()
    print("== GPU time: heads=16 kv=8 hd=128 max_seq=1024 ==")
    print(f"  metric: MTLCommandBuffer GPUStartTime/GPUEndTime, 40 dispatches/cb, "
          f"31 interleaved pairs, median; excludes encode/commit/wait")
    res = [bench_pos(m_ref, m_g, rng, bp) for bp in (60, 252)]
    print()
    for bp, r, g, ratio in res:
        print(f"  base_pos={bp}: gqa2 saves {r - g:.2f} us/layer "
              f"({ratio:.3f}x); 28 layers: {28 * (r - g):.1f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
