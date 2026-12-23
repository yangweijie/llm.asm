#!/usr/bin/env python3
"""Q4_0 decode per-kernel GPU profile for the Metal Qwen3 backend (0.6B).

Measures the *decode* path of a Q4_0 model (mask=0x7F, Q8_0 tied embed /
lm_head) on Qwen3-0.6B shapes, following the method of prof2.py:

  * isolated  - one dispatch repeated `reps` times inside one command buffer
                (weights stay in the SLC; optimistic, for kernel comparison).
  * in-chain  - 28 layers x 4 shuffled passes = 112 dispatches / cb, each pass
                reading 28 distinct layer offsets of the *real* asmbin layout
                (HDR_LAYER_STRIDE and per-projection offsets from the header),
                divided by 112: the per-dispatch cost a token actually pays.

Timing: MTLCommandBuffer GPUStartTime/GPUEndTime (GPU-side span).  The box is
shared with other benchmark runs, so the headline number is the **min**;
medians are printed for reference only.

Both Q4_0 GEMV variants are measured on every projection shape:
  gemv_q4_0      8-byte loads, 4 lanes / row, 4 rows / warp (16 rows / tg)
  gemv_q4_0_16b 16-byte loads, 2 lanes / row, 8 rows / warp (32 rows / tg)
host.S k_gemv_q4 picks 16b for rows >= 4096, else 8b (grid ceil(rows/4) resp.
ceil(rows/32), capped at 512 threadgroups).  Section D sweeps the crossover.

Reads kernels.msl, test_kernels.py and the Q4 asmbin header; writes nothing.

Usage: python3 prof_q4.py [--quick]
"""
import ctypes
import hashlib
import struct
import sys
import time
from ctypes import (byref, c_double, c_float, c_uint, c_uint64, c_void_p,
                    cast, sizeof)
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (ctypes Metal harness)

MSL = HERE / "kernels.msl"
ASMBIN = HERE.parent.parent.parent.parent / "models" / "qwen3-0.6b" / "model-q4e.asmbin"

# ---- Qwen3-0.6B defaults (used if the asmbin is missing) -------------------
DEF = dict(dim=1024, hidden=3072, layers=28, heads=16, kv_heads=8, hd=128,
           vocab=151936, max_seq=1024, q4_mask=0x7F, layer_stride=8856576)

SCALE = float(1.0 / np.sqrt(128))
EPS = 1e-6
FP16_SCALES = 1
GRID_CAP = 512
T32, T128, T256, T1024 = (32, 1, 1), (128, 1, 1), (256, 1, 1), (1024, 1, 1)


# ---------------------------------------------------------------------------
# asmbin header (v4: 128-byte header, per-projection Q4 mask at offset 120)
# ---------------------------------------------------------------------------
def read_header(path):
    with open(path, "rb") as f:
        h = f.read(128)
    if h[:4] != b"ASML":
        raise RuntimeError(f"{path}: bad magic {h[:4]!r}")
    u32 = lambda o: struct.unpack_from("<I", h, o)[0]
    f32 = lambda o: struct.unpack_from("<f", h, o)[0]
    u64 = lambda o: struct.unpack_from("<Q", h, o)[0]
    return dict(version=u32(4), dim=u32(8), hidden=u32(12), layers=u32(16),
                heads=u32(20), kv_heads=u32(24), hd=u32(28), vocab=u32(32),
                max_seq=u32(36), eps=f32(40), theta=f32(44), flags=u32(60),
                off_embed=u64(72), off_layers=u64(80), layer_stride=u64(88),
                off_final=u64(96), file_size=u64(104), off_lm_head=u64(112),
                q4_mask=u32(120))


def align64(x):
    return (x + 63) & ~63


def rs_q4(k):
    """Q4_0 row stride: K/2 packed + K/32 fp16 scales = K/2 + K/16."""
    return k // 2 + (k // 32) * 2


def rs_q8(k):
    return k + (k // 32) * 2


# ---------------------------------------------------------------------------
# harness: one compute encoder per command buffer, barrier between dispatches
# ---------------------------------------------------------------------------
def encode_op(m, enc, op, barrier=True):
    name, buffers, params, grid, threads = op
    tk._send(enc, "setComputePipelineState:", None, [c_void_p], m._pipeline(name))
    for idx, buf in buffers:
        tk._send(enc, "setBuffer:offset:atIndex:", None,
                 [c_void_p, c_uint64, c_uint64], buf, 0, idx)
    for idx, val in params:
        tk._send(enc, "setBytes:length:atIndex:", None,
                 [c_void_p, c_uint64, c_uint64],
                 cast(byref(val), c_void_p), sizeof(val), idx)
    tk._send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None,
             [tk.MTLSize, tk.MTLSize], tk.MTLSize(*grid), tk.MTLSize(*threads))
    if barrier:
        tk._send(enc, "memoryBarrierWithScope:", None, [c_uint], 1)


def gpu_once(m, ops, reps, barrier=True):
    """GPU seconds per copy of `ops` (one command buffer, `reps` copies)."""
    cb = tk._send(m.queue, "commandBuffer", c_void_p, [])
    enc = tk._send(cb, "computeCommandEncoder", c_void_p, [])
    for _ in range(reps):
        for op in ops:
            encode_op(m, enc, op, barrier)
    tk._send(enc, "endEncoding", None, [])
    tk._send(cb, "commit", None, [])
    tk._send(cb, "waitUntilCompleted", None, [])
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def bench(m, ops, reps=16, samples=9, barrier=True):
    gpu_once(m, ops, max(1, min(reps, 3)), barrier)          # warm pipelines
    return np.array([gpu_once(m, ops, reps, barrier) for _ in range(samples)])


def bench_per_op(m, ops_list, samples=9):
    """`len(ops_list)` distinct ops encoded once each in one cb; returns the
    per-op GPU time samples (used for kernels that mutate their input)."""
    gpu_once(m, ops_list, 1)
    return np.array([gpu_once(m, ops_list, 1) / len(ops_list)
                     for _ in range(samples)])


SHUFFLE_STEPS = (1, 7, 11, 13, 17, 19, 23)


def shuffled_order(n=28, passes=4):
    """`passes` passes over the n layer slabs, each pass in a different
    far-apart order so a slab is never re-read while still in the SLC."""
    out = []
    for p in range(passes):
        st = SHUFFLE_STEPS[p % len(SHUFFLE_STEPS)]
        out += [(i * st) % n for i in range(n)]
    return out


def bench_sustained(m, make_op, passes=4, samples=9):
    """Per-dispatch GPU time in a long chain (passes x 28 dispatches): the
    sustained-clock number that matches a real token."""
    ops = [make_op(L) for L in shuffled_order(28, passes)]
    gpu_once(m, ops, 1)
    return np.array([gpu_once(m, ops, 1) / len(ops) for _ in range(samples)])


def bench_rotate(m, op_lists, reps=1, samples=9):
    """Time several op lists round-robin (one sample each per round, rotating
    which list goes first) so machine drift / contention hits them alike.
    Returns one per-sample array per op list (seconds per copy)."""
    n = len(op_lists)
    for ops in op_lists:
        gpu_once(m, ops, max(1, min(reps, 3)))
    out = [[] for _ in range(n)]
    for i in range(samples):
        for k in range(n):
            j = (i + k) % n
            out[j].append(gpu_once(m, op_lists[j], reps))
    return [np.array(o) for o in out]


def bench_sustained_pair(m, make_a, make_b, passes=4, samples=9):
    """Paired 28-layer cold-read chains for two op builders (per dispatch)."""
    ops_a = [make_a(L) for L in shuffled_order(28, passes)]
    ops_b = [make_b(L) for L in shuffled_order(28, passes)]
    a, b = bench_rotate(m, [ops_a, ops_b], reps=1, samples=samples)
    n = len(ops_a)
    return a / n, b / n


def pratio(a, b):
    """Median of the per-round paired ratio b/a (rounds share drift)."""
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.median(b / a))


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.memcpy.argtypes = [c_void_p, c_void_p, ctypes.c_size_t]
_libc.memcpy.restype = c_void_p


def new_buffer(m, nbytes):
    buf = tk._send(m.device, "newBufferWithLength:options:", c_void_p,
                   [c_uint64, c_uint64], nbytes, 0)
    if not buf:
        raise RuntimeError(f"newBufferWithLength({nbytes}) failed")
    return buf


def buf_write(buf, offset, arr):
    ptr = tk._send(buf, "contents", c_void_p, [])
    _libc.memcpy(c_void_p(ptr + offset), c_void_p(arr.ctypes.data), arr.nbytes)


def rand_f32(rng, n):
    return (rng.standard_normal(n) * 0.5).astype(np.float32).tobytes()


def q8_act(rng, K):
    """quantize_x_q8_0 layout: K int8 bytes + K/32 fp32 scales."""
    x = (rng.standard_normal(K) * 0.5).astype(np.float32)
    _, _, raw = tk.quantize_q8_0(x)
    return raw


def q8_act_rows(rng, rows, K, stride):
    out = bytearray(rows * stride)
    for r in range(rows):
        raw = q8_act(rng, K)
        out[r * stride:r * stride + len(raw)] = raw
    return bytes(out)


# ---------------------------------------------------------------------------
# op builders (params exactly as host.S k_* wrappers pass them)
# ---------------------------------------------------------------------------
def grid_q4(rows, variant, cap=GRID_CAP):
    per_tg = 32 if variant == "16b" else 4
    g = (rows + per_tg - 1) // per_tg
    return min(g, cap) if cap else g


def op_gemv_q4(w, xq, y, K, rows, w_off=0, variant="8b", grid=None,
               cap=GRID_CAP):
    name = "gemv_q4_0_16b" if variant == "16b" else "gemv_q4_0"
    g = grid_q4(rows, variant, cap) if grid is None else grid
    params = [(3, c_uint64(w_off)), (4, c_uint64(0)), (5, c_uint64(0)),
              (6, c_uint(K)), (7, c_uint(rows))]
    return (name, [(0, w), (1, xq), (2, y)], params, (g, 1, 1), T128)


def op_gemv_q8(w, xq, y, K, rows, w_off=0, cap=GRID_CAP, fp16=FP16_SCALES):
    grid = min((rows + 7) // 8, cap) if cap else (rows + 7) // 8
    params = [(3, c_uint64(w_off)), (4, c_uint64(0)), (5, c_uint64(0)),
              (6, c_uint(K)), (7, c_uint(rows)), (8, c_uint(fp16))]
    return ("gemv_q8_0", [(0, w), (1, xq), (2, y)], params, (grid, 1, 1), T128)


def op_qk_rope(qkv, qn, kn, cos, sin, kc, vc, pos, kc_off=0, vc_off=0,
               hd=128, nh=16, nkv=8, max_seq=1024, q_dim=2048, kv_dim=1024):
    params = [(9, c_uint64(0)), (10, c_uint64(q_dim * 4)),
              (11, c_uint64((q_dim + kv_dim) * 4)),
              (12, c_uint64(0)), (13, c_uint64(0)), (14, c_uint64(0)),
              (15, c_uint64(0)), (16, c_uint64(kc_off)), (17, c_uint64(vc_off)),
              (18, c_uint(hd)), (19, c_uint(nh)), (20, c_uint(nkv)),
              (21, c_uint(max_seq)), (22, c_uint(pos)), (23, c_float(EPS))]
    bufs = [(0, qkv), (1, qkv), (2, qkv), (3, qn), (4, kn), (5, cos), (6, sin),
            (7, kc), (8, vc)]
    return ("qk_norm_rope", bufs, params, (nh + nkv, 1, 1), T32)


def op_attnq(qkv, kc, vc, o, scr, aux, xq, pos, kc_off=0, vc_off=0,
             hd=128, nh=16, max_seq=1024, gqa=2, q_dim=2048, scale=SCALE):
    params = [(7, c_uint64(0)), (8, c_uint64(kc_off)), (9, c_uint64(vc_off)),
              (10, c_uint64(0)), (11, c_uint64(0)),
              (12, c_uint(hd)), (13, c_uint(max_seq)), (14, c_uint(pos)),
              (15, c_uint(gqa)), (16, c_float(scale)),
              (17, c_uint64(0)), (18, c_uint(q_dim))]
    bufs = [(0, qkv), (1, kc), (2, vc), (3, o), (4, scr), (5, aux), (6, xq)]
    return ("attn_decode_quantize", bufs, params, (nh, 1, 1), T128)


def op_rq(x, w, o, q, n=1024, eps=EPS, threads=256, off=0):
    params = [(4, c_uint64(off)), (5, c_uint64(0)), (6, c_uint64(off)),
              (7, c_uint64(off)), (8, c_uint(n)), (9, c_float(eps))]
    return ("rmsnorm_quantize", [(0, x), (1, w), (2, o), (3, q)], params,
            (1, 1, 1), (threads, 1, 1))


def op_rrq_128(res, add, w, o, q, n=1024, eps=EPS, res_off=0, add_off=0,
               o_off=0, q_off=0):
    params = [(5, c_uint64(res_off)), (6, c_uint64(add_off)), (7, c_uint64(0)),
              (8, c_uint64(o_off)), (9, c_uint64(q_off)),
              (10, c_uint(n)), (11, c_float(eps))]
    return ("residual_rmsnorm_quantize_128",
            [(0, res), (1, add), (2, w), (3, o), (4, q)], params,
            (1, 1, 1), T128)


def op_smq(g, q, stride=3072, K=3072, g_off=0, q_off=0):
    params = [(2, c_uint64(g_off)), (3, c_uint64(q_off)), (4, c_uint(stride)),
              (5, c_uint(K))]
    return ("silu_mul_quantize", [(0, g), (1, q)], params,
            (K // 32, 1, 1), T32)


def op_argmax(logits, aux, n=151936, x_off=0):
    params = [(2, c_uint64(x_off)), (3, c_uint(n))]
    return ("argmax_f32", [(0, logits), (1, aux)], params, (1, 1, 1), T1024)


# ---------------------------------------------------------------------------
# report helper
# ---------------------------------------------------------------------------
def us(s):
    return np.asarray(s) * 1e6


class Table:
    def __init__(self, title):
        self.title = title
        self.rows = []

    def add(self, name, shape, grid, s, note=""):
        a = us(s)
        self.rows.append((name, shape, grid, np.median(a), a.min(),
                          np.percentile(a, 25), note))

    def show(self):
        print(f"\n### {self.title}")
        print("| kernel | shape / params | grid x threads | median µs | min µs | p25 µs | note |")
        print("|---|---|---|---:|---:|---:|---|")
        for r in self.rows:
            print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]} |")


# ---------------------------------------------------------------------------
# model geometry + layer layout from the asmbin header
# ---------------------------------------------------------------------------
if ASMBIN.exists():
    HDR = read_header(ASMBIN)
else:
    HDR = dict(DEF, version=4, flags=15)

DIM = HDR["dim"]
HIDDEN = HDR["hidden"]
LAYERS = HDR["layers"]
NH = HDR["heads"]
NKV = HDR["kv_heads"]
HD = HDR["hd"]
VOCAB = HDR["vocab"]
MAX_SEQ_HDR = HDR["max_seq"]
# prof2.py convention / task shape: 1024.  The header says 4096, and host.S
# (transformer.S model_init) actually sets CTX_MAX_SEQ = min(header,
# prompt+gen), so a n=128 run uses an even smaller value; 1024 is the
# conservative choice that keeps the attn numbers comparable with PROFILE2.md.
MAX_SEQ = 1024
Q_DIM = NH * HD
KV_DIM = NKV * HD
QKV_ROWS = Q_DIM + 2 * KV_DIM
GU_ROWS = 2 * HIDDEN
GQA = NH // NKV
Q4_MASK = HDR["q4_mask"]
FLAGS = HDR["flags"]
# mask bit 7 = embedding / tied lm_head (host.S tbnz w13, #7)
LM_Q4 = bool(Q4_MASK >> 7 & 1)

# (name, rows, K, mask bit) - same order as host.S walks the layer
PROJS = [("qkv", QKV_ROWS, DIM, 0), ("o", DIM, Q_DIM, 3),
         ("gate_up", GU_ROWS, DIM, 4), ("down", DIM, HIDDEN, 6)]


def compute_layout():
    norms = 4 * (2 * DIM + 2 * HD)          # in_norm, q_norm, k_norm, post_norm
    cur = norms
    offs, info = {}, {}
    for name, rows, k, bit in PROJS:
        cur = align64(cur)
        offs[name] = cur
        q4 = bool(Q4_MASK >> bit & 1)
        rs = rs_q4(k) if q4 else rs_q8(k)
        info[name] = dict(rows=rows, K=k, q4=q4, row_stride=rs,
                          bytes=rows * rs)
        cur += rows * rs
    return norms, offs, info, align64(cur)


NORMS_BYTES, OFF, INFO, LAYER_STRIDE_CALC = compute_layout()
LAYER_STRIDE = HDR["layer_stride"] or LAYER_STRIDE_CALC
KV_LAYER_BYTES = MAX_SEQ * KV_DIM * 4

# host.S k_gemv_q4 choice: rows >= 4096 -> 16b, else 8b
HOST_VARIANT = {name: ("16b" if INFO[name]["rows"] >= 4096 else "8b")
                for name, _, _, _ in PROJS}


def kv_off(layer):
    return layer * KV_LAYER_BYTES


# ---------------------------------------------------------------------------
# buffers
# ---------------------------------------------------------------------------
class Ctx:
    pass


def build_ctx(m, rng):
    c = Ctx()
    # weights: real layer layout (28 x LAYER_STRIDE); lm_head in its own buffer
    c.model = new_buffer(m, LAYERS * LAYER_STRIDE)
    c.lm = new_buffer(m, VOCAB * rs_q8(DIM))
    # Q8_0 shadow buffer for the same-run Q4 vs Q8 comparison (one matrix x 28)
    c.q8w = new_buffer(m, LAYERS * max(INFO[k]["rows"] * rs_q8(INFO[k]["K"])
                                       for k in ("qkv", "o", "gate_up", "down")))
    # content does not affect timing; a random prefix keeps buffers non-zero
    buf_write(c.model, 0, rng.integers(0, 256, 1 << 20, dtype=np.uint8))
    buf_write(c.lm, 0, rng.integers(0, 256, 1 << 20, dtype=np.uint8))
    buf_write(c.q8w, 0, rng.integers(0, 256, 1 << 20, dtype=np.uint8))

    # decode activations (arena), sized for the K each kernel reads
    c.x = m.buffer(rand_f32(rng, DIM))
    c.xb = m.buffer(rand_f32(rng, DIM))
    c.xq1024 = m.buffer(q8_act(rng, DIM))          # 1152 B
    c.xq2048 = m.buffer(q8_act(rng, Q_DIM))        # 2304 B
    c.xq3072 = m.buffer(q8_act(rng, HIDDEN))       # 3456 B
    c.qkv = m.buffer(rand_f32(rng, QKV_ROWS))
    c.att = m.buffer(rand_f32(rng, Q_DIM))
    c.gate = m.buffer(rand_f32(rng, 2 * HIDDEN))
    c.logits = m.buffer(rand_f32(rng, VOCAB))
    c.scr = m.buffer(rand_f32(rng, NH * MAX_SEQ))
    c.aux = m.buffer(bytes(2048 * 4))
    c.wn = m.buffer(rand_f32(rng, DIM))
    c.qn = m.buffer(rand_f32(rng, HD))
    c.kn = m.buffer(rand_f32(rng, HD))
    c.cos = m.buffer(rand_f32(rng, HD // 2))
    c.sin = m.buffer(rand_f32(rng, HD // 2))
    kv_layer = (rng.standard_normal((NKV, MAX_SEQ, HD)) * 0.5).astype(np.float32)
    kv_all = np.tile(kv_layer, (LAYERS, 1, 1))
    c.kc = m.buffer(kv_all.tobytes())
    c.vc = m.buffer(kv_all.tobytes())
    del kv_all, kv_layer
    return c


# ---------------------------------------------------------------------------
# full decode chain (mirrors transformer_forward, Q4 model)
# ---------------------------------------------------------------------------
def decode_chain_q4(c, pos, variants, layers=LAYERS, skip=()):
    ops = []
    if "rrq" not in skip:
        ops.append(op_rq(c.x, c.wn, c.xb, c.xq1024))
    for L in range(layers):
        ko = kv_off(L)
        base = L * LAYER_STRIDE
        if "qkv" not in skip:
            ops.append(op_gemv_q4(c.model, c.xq1024, c.qkv, DIM, QKV_ROWS,
                                  base + OFF["qkv"], variant=variants["qkv"]))
        if "qk" not in skip:
            ops.append(op_qk_rope(c.qkv, c.qn, c.kn, c.cos, c.sin, c.kc, c.vc,
                                  pos, ko, ko))
        if "attn" not in skip:
            ops.append(op_attnq(c.qkv, c.kc, c.vc, c.att, c.scr, c.aux,
                                c.xq2048, pos, ko, ko))
        if "o" not in skip:
            ops.append(op_gemv_q4(c.model, c.xq2048, c.xb, Q_DIM, DIM,
                                  base + OFF["o"], variant=variants["o"]))
        if "rrq" not in skip:
            ops.append(op_rrq_128(c.x, c.xb, c.wn, c.xb, c.xq1024))
        if "gu" not in skip:
            ops.append(op_gemv_q4(c.model, c.xq1024, c.gate, DIM, GU_ROWS,
                                  base + OFF["gate_up"], variant=variants["gate_up"]))
        if "smq" not in skip:
            ops.append(op_smq(c.gate, c.xq3072))
        if "dn" not in skip:
            ops.append(op_gemv_q4(c.model, c.xq3072, c.xb, HIDDEN, DIM,
                                  base + OFF["down"], variant=variants["down"]))
        if L + 1 < layers:
            if "rrq" not in skip:
                ops.append(op_rrq_128(c.x, c.xb, c.wn, c.xb, c.xq1024))
    if "rrq" not in skip:
        ops.append(op_rrq_128(c.x, c.xb, c.wn, c.x, c.xq1024))
    if "lm" not in skip:
        ops.append(op_gemv_q8(c.lm, c.xq1024, c.logits, DIM, VOCAB, 0))
    if "argmax" not in skip:
        ops.append(op_argmax(c.logits, c.aux))
    return ops


# ---------------------------------------------------------------------------
def main():
    quick = "--quick" in sys.argv
    samples = 5 if quick else 15
    reps = 8 if quick else 20
    ps = 10 if quick else 40                 # paired (interleaved) samples

    src = MSL.read_text()
    m = tk.Metal(src)
    print(f"# prof_q4.py  kernels.msl sha256={hashlib.sha256(src.encode()).hexdigest()[:16]} "
          f"size={len(src)} "
          f"mtime={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(MSL.stat().st_mtime))}")
    size = ASMBIN.stat().st_size if ASMBIN.exists() else 0
    print(f"# model: {ASMBIN} {size:,} B v{HDR['version']} q4_mask=0x{Q4_MASK:02x} "
          f"flags={FLAGS} q4_embed={LM_Q4}")
    print(f"# layer: stride={LAYER_STRIDE:,} (calc {LAYER_STRIDE_CALC:,}) "
          f"offs qkv={OFF['qkv']:,} o={OFF['o']:,} gate_up={OFF['gate_up']:,} "
          f"down={OFF['down']:,}")
    print(f"# shape: dim={DIM} hidden={HIDDEN} q_dim={Q_DIM} kv_dim={KV_DIM} hd={HD} "
          f"heads={NH}/{NKV} max_seq={MAX_SEQ} (header {MAX_SEQ_HDR}) vocab={VOCAB} "
          f"layers={LAYERS}")
    print(f"# host variant: {HOST_VARIANT}  samples={samples} reps={reps} (µs, "
          f"GPUStartTime..GPUEndTime; min is the headline)")

    rng = np.random.default_rng(20261223)
    c = build_ctx(m, rng)
    SUS = 4

    def sus(make, k=SUS):
        return bench_sustained(m, make, passes=k, samples=max(5, samples - 2))

    def sus_flat(op, n, k=SUS):
        return bench(m, [op] * (n * k), reps=1, samples=max(5, samples - 2)) / (n * k)

    def gbps(nbytes, s):
        return nbytes / (np.min(s) * 1e9)

    # shapes: (label, y, xq, K, rows, off_key)
    shapes = [
        ("qkv", c.qkv, c.xq1024, DIM, QKV_ROWS, "qkv"),
        ("o", c.xb, c.xq2048, Q_DIM, DIM, "o"),
        ("gate_up", c.gate, c.xq1024, DIM, GU_ROWS, "gate_up"),
        ("down", c.xb, c.xq3072, HIDDEN, DIM, "down"),
    ]

    # =====================================================================
    # A. isolated
    # =====================================================================
    ta = Table("A. gemv_q4_0 内核 · isolated（同 cb 连发 reps 次，权重驻留 SLC；µs）")
    for label, y, xq, K, rows, key in shapes:
        off = OFF[key]
        for var in ("8b", "16b"):
            op = op_gemv_q4(c.model, xq, y, K, rows, off, variant=var)
            s = bench(m, [op], reps=reps, samples=samples)
            nb = INFO[key]["bytes"]
            kname = "gemv_q4_0_16b" if var == "16b" else "gemv_q4_0"
            ta.add(kname, f"{label} {rows}x{K}", f"{grid_q4(rows, var)} x 128", s,
                   f"{nb/1e6:.2f} MB, min {gbps(nb, s):.1f} GB/s")
    # lm_head: actual model is tied Q8_0 embed; Q4_0 lm_head is hypothetical
    nb = VOCAB * rs_q4(DIM)
    for var in ("8b", "16b"):
        op = op_gemv_q4(c.lm, c.xq1024, c.logits, DIM, VOCAB, 0, variant=var)
        s = bench(m, [op], reps=max(4, reps // 4), samples=samples)
        kname = "gemv_q4_0_16b" if var == "16b" else "gemv_q4_0"
        ta.add(kname, f"lm_head(Q4 hyp) {VOCAB}x{DIM}",
               f"{grid_q4(VOCAB, var)} x 128", s,
               f"{nb/1e6:.2f} MB, min {gbps(nb, s):.1f} GB/s")
    nb = VOCAB * rs_q8(DIM)
    op = op_gemv_q8(c.lm, c.xq1024, c.logits, DIM, VOCAB, 0)
    s = bench(m, [op], reps=max(4, reps // 4), samples=samples)
    ta.add("gemv_q8_0", f"lm_head (actual, tied embed) {VOCAB}x{DIM}",
           f"{min((VOCAB+7)//8, GRID_CAP)} x 128", s,
           f"{nb/1e6:.2f} MB, min {gbps(nb, s):.1f} GB/s")
    ta.show()

    # =====================================================================
    # B. sustained 28-layer cold-read chain
    # =====================================================================
    tb = Table("B. gemv_q4_0 链内 · 每 dispatch（28 层 x 4 趟乱序 = 112 dispatch / cb；µs）")
    sus_res = {}
    for label, y, xq, K, rows, key in shapes:
        off = OFF[key]
        mk = lambda var, xq=xq, y=y, K=K, rows=rows, off=off: (
            lambda L: op_gemv_q4(c.model, xq, y, K, rows, L * LAYER_STRIDE + off,
                                 variant=var))
        a, b = bench_sustained_pair(m, mk("8b"), mk("16b"), samples=ps)
        r = pratio(a, b)
        for var, s in (("8b", a), ("16b", b)):
            sus_res[(key, var)] = s
            nb = INFO[key]["bytes"]
            kname = "gemv_q4_0_16b" if var == "16b" else "gemv_q4_0"
            star = " ← host" if var == HOST_VARIANT[key] else ""
            tb.add(kname, f"{label} {rows}x{K}", f"{grid_q4(rows, var)} x 128", s,
                   f"{nb/1e6:.2f} MB, min {gbps(nb, s):.1f} GB/s, "
                   f"16b/8b={r:.2f}{star}")
    lm_lists = [[op_gemv_q4(c.lm, c.xq1024, c.logits, DIM, VOCAB, 0, variant=v)] * 4
                for v in ("8b", "16b")]
    lm_r = bench_rotate(m, lm_lists, reps=1, samples=max(5, samples - 2))
    r_lm = pratio(lm_r[0], lm_r[1])
    for var, r in zip(("8b", "16b"), lm_r):
        s = r / 4
        sus_res[("lm", var)] = s
        nb = VOCAB * rs_q4(DIM)
        kname = "gemv_q4_0_16b" if var == "16b" else "gemv_q4_0"
        tb.add(kname, f"lm_head(Q4 hyp) {VOCAB}x{DIM}",
               f"{grid_q4(VOCAB, var)} x 128", s,
               f"{nb/1e6:.2f} MB, min {gbps(nb, s):.1f} GB/s, 16b/8b={r_lm:.2f}")
    op = op_gemv_q8(c.lm, c.xq1024, c.logits, DIM, VOCAB, 0)
    s = sus_flat(op, 1)
    sus_res[("lm", "q8")] = s
    nb = VOCAB * rs_q8(DIM)
    tb.add("gemv_q8_0", f"lm_head (actual, tied embed) {VOCAB}x{DIM}",
           f"{min((VOCAB+7)//8, GRID_CAP)} x 128", s,
           f"{nb/1e6:.2f} MB, min {gbps(nb, s):.1f} GB/s")
    tb.show()

    # same-run Q8_0 baseline on the four layer projections (separate shadow
    # buffer: 28 distinct offsets, one matrix per layer)
    tb2 = Table("B2. Q4 (host 选择) vs Q8_0 同链对照（28 层冷读链，µs/dispatch，min）")
    for label, y, xq, K, rows, key in shapes:
        mb = rows * rs_q8(K)
        s = sus(lambda L, y=y, xq=xq, K=K, rows=rows, mb=mb:
                op_gemv_q8(c.q8w, xq, y, K, rows, L * mb))
        sus_res[(key, "q8")] = s
        q4 = np.min(us(sus_res[(key, HOST_VARIANT[key])]))
        q8 = np.min(us(s))
        tb2.add("gemv_q8_0", f"{label} {rows}x{K}",
                f"{min((rows+7)//8, GRID_CAP)} x 128", s,
                f"{mb/1e6:.2f} MB, min {gbps(mb, s):.1f} GB/s; "
                f"Q4 {q4:.2f} us -> Q8/Q4 = {q8/q4:.2f}x")
    tb2.show()

    # =====================================================================
    # C. non-gemv kernels (same dispatch config as host.S)
    # =====================================================================
    tc = Table("C. 非 gemv 内核 · isolated / 链内（µs）")
    ng = {}

    s = bench(m, [op_qk_rope(c.qkv, c.qn, c.kn, c.cos, c.sin, c.kc, c.vc, 64)],
              reps=reps, samples=samples)
    tc.add("qk_norm_rope", "isolated pos=64", f"{NH+NKV} x 32", s)
    s = sus(lambda L: op_qk_rope(c.qkv, c.qn, c.kn, c.cos, c.sin, c.kc, c.vc,
                                 64, kv_off(L), kv_off(L)))
    ng["qk"] = float(np.min(us(s)))
    tc.add("qk_norm_rope", "in-chain pos=64", f"{NH+NKV} x 32", s)

    for pos in (64, 256, 512):
        s = bench(m, [op_attnq(c.qkv, c.kc, c.vc, c.att, c.scr, c.aux, c.xq2048, pos)],
                  reps=reps, samples=samples)
        tc.add("attn_decode_quantize", f"isolated pos={pos} (n={pos+1})",
               f"{NH} x 128", s)
    for pos in (64, 512):
        s = sus(lambda L, pos=pos: op_attnq(c.qkv, c.kc, c.vc, c.att, c.scr,
                                            c.aux, c.xq2048, pos, kv_off(L), kv_off(L)))
        ng[f"attn{pos}"] = float(np.min(us(s)))
        tc.add("attn_decode_quantize", f"in-chain pos={pos} (n={pos+1})",
               f"{NH} x 128", s)

    s = bench(m, [op_rq(c.x, c.wn, c.xb, c.xq1024)], reps=reps, samples=samples)
    tc.add("rmsnorm_quantize", "isolated n=1024", "1 x 256", s)
    s = sus_flat(op_rq(c.x, c.wn, c.xb, c.xq1024), 1, 8)
    ng["rq"] = float(np.min(us(s)))
    tc.add("rmsnorm_quantize", "in-chain n=1024", "1 x 256", s)

    gbuf = m.buffer(rand_f32(rng, reps * 2 * HIDDEN))
    qbuf = m.buffer(q8_act_rows(rng, reps, HIDDEN, 3456))
    ops = [op_smq(gbuf, qbuf, HIDDEN, HIDDEN, g_off=i * 2 * HIDDEN * 4,
                  q_off=i * 3456) for i in range(reps)]
    s = bench_per_op(m, ops, samples)
    tc.add("silu_mul_quantize", "isolated K=3072", f"{HIDDEN//32} x 32", s)
    s = sus_flat(op_smq(c.gate, c.xq3072), LAYERS)
    ng["smq"] = float(np.min(us(s)))
    tc.add("silu_mul_quantize", "in-chain K=3072", f"{HIDDEN//32} x 32", s)

    rbuf = m.buffer(rand_f32(rng, reps * DIM))
    abuf = m.buffer(rand_f32(rng, reps * DIM))
    obuf = m.buffer(rand_f32(rng, reps * DIM))
    qb1 = m.buffer(q8_act_rows(rng, reps, DIM, 1152))
    ops = [op_rrq_128(rbuf, abuf, c.wn, obuf, qb1, res_off=i * DIM * 4,
                      add_off=i * DIM * 4, o_off=i * DIM * 4, q_off=i * 1152)
           for i in range(reps)]
    s = bench_per_op(m, ops, samples)
    tc.add("residual_rmsnorm_quantize_128", "isolated n=1024", "1 x 128", s)
    s = sus_flat(op_rrq_128(c.x, c.xb, c.wn, c.xb, c.xq1024), 56)
    ng["rrq"] = float(np.min(us(s)))
    tc.add("residual_rmsnorm_quantize_128", "in-chain n=1024", "1 x 128", s)

    s = bench(m, [op_argmax(c.logits, c.aux)], reps=reps, samples=samples)
    tc.add("argmax_f32", "isolated n=151936", "1 x 1024", s)
    s = sus_flat(op_argmax(c.logits, c.aux), 1, 8)
    ng["argmax"] = float(np.min(us(s)))
    tc.add("argmax_f32", "in-chain n=151936", "1 x 1024", s)
    tc.show()

    # =====================================================================
    # D. 8b vs 16b crossover sweep (K=1024, sustained)
    # =====================================================================
    td = Table("D. 8b vs 16b 形状阈值扫描（K=1024，28 层冷读链，µs/dispatch）")
    for rows in (256, 512, 1024, 2048, 4096, 6144):
        key = "gate_up" if rows > QKV_ROWS else "qkv"
        off = OFF[key]
        mk = lambda var, rows=rows, off=off: (
            lambda L: op_gemv_q4(c.model, c.xq1024, c.gate, DIM, rows,
                                 L * LAYER_STRIDE + off, variant=var))
        a, b = bench_sustained_pair(m, mk("8b"), mk("16b"), samples=ps)
        nb = rows * rs_q4(DIM)
        r = pratio(a, b)
        for var, s in (("8b", a), ("16b", b)):
            kname = "gemv_q4_0_16b" if var == "16b" else "gemv_q4_0"
            td.add(kname, f"{rows}x1024", f"{grid_q4(rows, var)} x 128", s,
                   f"{nb/1e6:.2f} MB, min {gbps(nb, s):.1f} GB/s, 16b/8b={r:.2f}")
    td.show()

    # grid experiments: host.S launches ceil(rows/4) tgs for 8b but a tg covers
    # 16 rows (4 warps x 4 rows) -> 4x over-launch of idle threadgroups
    tg = Table("D2. 8b grid 形状实验（28 层冷读链，µs/dispatch）")
    for label, y, xq, K, rows, key in shapes:
        off = OFF[key]
        exact = (rows + 15) // 16
        mk = lambda grid, y=y, xq=xq, K=K, rows=rows, off=off: (
            lambda L: op_gemv_q4(c.model, xq, y, K, rows, L * LAYER_STRIDE + off,
                                 variant="8b", grid=grid))
        a, b = bench_sustained_pair(m, mk(None), mk(exact), samples=ps)
        tg.add("gemv_q4_0", f"{label} {rows}x{K} · host grid",
               f"{grid_q4(rows, '8b')} x 128", a)
        tg.add("gemv_q4_0", f"{label} {rows}x{K} · exact ceil(rows/16)",
               f"{exact} x 128", b)
    tg.show()

    # large-rows sweep (lm_head scale) on the Q4 lm_head buffer, 4 reps/cb
    tl = Table("D3. 大 rows 阈值扫描（K=1024，Q4 lm_head 缓冲，同 cb 连发 4 次；µs/dispatch）")
    for rows in (8192, 16384, 32768, 65536, 151936):
        lists = [[op_gemv_q4(c.lm, c.xq1024, c.logits, DIM, rows, 0, variant=v)] * 4
                 for v in ("8b", "16b")]
        r = bench_rotate(m, lists, reps=1, samples=max(5, samples - 2))
        a, b = r[0] / 4, r[1] / 4
        pr = pratio(a, b)
        nb = rows * rs_q4(DIM)
        for var, s in (("8b", a), ("16b", b)):
            kname = "gemv_q4_0_16b" if var == "16b" else "gemv_q4_0"
            tl.add(kname, f"{rows}x1024", f"{grid_q4(rows, var)} x 128", s,
                   f"{nb/1e6:.2f} MB, min {gbps(nb, s):.1f} GB/s, 16b/8b={pr:.2f}")
    tl.show()
    te = Table("E. Q4 decode 完整链（单 cb 单 encoder，barrier 串联；µs）")
    chains = [
        ("Q4 decode 全链 pos=64 (host 选择)", decode_chain_q4(c, 64, HOST_VARIANT)),
        ("Q4 decode 全链 pos=512 (host 选择)", decode_chain_q4(c, 512, HOST_VARIANT)),
        ("Q4 decode gemv-only pos=64 (112+lm)",
         decode_chain_q4(c, 64, HOST_VARIANT, skip={"qk", "attn", "rrq", "smq", "argmax"})),
        ("Q4 decode 非 gemv pos=64",
         decode_chain_q4(c, 64, HOST_VARIANT, skip={"qkv", "o", "gu", "dn", "lm"})),
    ]
    all8 = {k: "8b" for k in ("qkv", "o", "gate_up", "down")}
    all16 = {k: "16b" for k in ("qkv", "o", "gate_up", "down")}
    chains.append(("Q4 decode 全链 pos=64 · 全 8b", decode_chain_q4(c, 64, all8)))
    chains.append(("Q4 decode 全链 pos=64 · 全 16b", decode_chain_q4(c, 64, all16)))
    chain_res = {}
    chain_arr = {}
    res = bench_rotate(m, [ops for _, ops in chains], reps=1, samples=ps)
    for (name, ops), s in zip(chains, res):
        chain_res[name] = float(np.min(us(s)))
        chain_arr[name] = s
        te.add(name, f"{len(ops)} dispatches", "-", s)
    # 4 tokens in one cb = sustained clock (bench already divides by reps)
    s = bench(m, chains[0][1], reps=4, samples=samples)
    chain_res["sustained"] = float(np.min(us(s)))
    te.add("Q4 decode 全链 pos=64 · 持续(4 tok/cb)",
           f"{len(chains[0][1])} dispatches x4", "-", s)
    te.show()

    # =====================================================================
    # F. per-token decomposition (sustained chain, min)
    # =====================================================================
    hv = HOST_VARIANT
    gemv = {}
    for key in ("qkv", "o", "gate_up", "down"):
        gemv[key] = float(np.min(us(sus_res[(key, hv[key])])))
    lm = float(np.min(us(sus_res[("lm", "q8")])))

    print("\n### F. Q4 decode 每 token 分解（链内实测 min，host 当前 8b/16b 选择；µs）")
    print("| 部分 | 每 dispatch µs | 次数 | 每 token µs | 占比 | 等效 GB/s |")
    print("|---|---:|---:|---:|---:|---:|")
    gemv_dec = (LAYERS * (gemv["qkv"] + gemv["o"] + gemv["gate_up"] + gemv["down"])
                + lm)
    nongemv_dec = (LAYERS * (ng["qk"] + ng["attn64"] + ng["smq"])
                   + 56 * ng["rrq"] + ng["rq"] + ng["argmax"])
    tot = gemv_dec + nongemv_dec
    rows_tbl = [
        ("gemv_q4_0/16b qkv 4096x1024", gemv["qkv"], 28, INFO["qkv"]["bytes"]),
        ("gemv_q4_0 o 1024x2048", gemv["o"], 28, INFO["o"]["bytes"]),
        ("gemv_q4_0_16b gate_up 6144x1024", gemv["gate_up"], 28, INFO["gate_up"]["bytes"]),
        ("gemv_q4_0 down 1024x3072", gemv["down"], 28, INFO["down"]["bytes"]),
        ("gemv_q8_0 lm_head 151936x1024 (Q8 tied)", lm, 1, VOCAB * rs_q8(DIM)),
        ("qk_norm_rope", ng["qk"], 28, 0),
        ("attn_decode_quantize pos=64", ng["attn64"], 28, 0),
        ("silu_mul_quantize", ng["smq"], 28, 0),
        ("residual_rmsnorm_quantize_128", ng["rrq"], 56, 0),
        ("rmsnorm_quantize (layer 0)", ng["rq"], 1, 0),
        ("argmax_f32", ng["argmax"], 1, 0),
    ]
    for name, per, cnt, nb in rows_tbl:
        bw = f"{nb / (per * 1e-6) / 1e9:.1f}" if nb else ""
        print(f"| {name} | {per:.2f} | {cnt} | {per*cnt:.0f} | {100*per*cnt/tot:.1f}% | {bw} |")
    print(f"| **合计（逐项）** | | 255 | **{tot:.0f}** | 100% | |")

    wbytes = (LAYERS * sum(INFO[k]["bytes"] for k in ("qkv", "o", "gate_up", "down"))
              + VOCAB * rs_q8(DIM))
    print(f"\nQ4 decode 权重流量 = 28 x {sum(INFO[k]['bytes'] for k in ('qkv','o','gate_up','down'))/1e6:.2f} MB"
          f" + lm_head {VOCAB*rs_q8(DIM)/1e6:.2f} MB = {wbytes/1e6:.2f} MB/token")
    print(f"  实测链内 gemv 合计 = {gemv_dec:.0f} us -> {wbytes/(gemv_dec*1e-6)/1e9:.1f} GB/s 等效")
    for bw in (64.0, 76.7, 120.0):
        print(f"  DRAM 下限 @ {bw:.1f} GB/s = {wbytes/(bw*1e9)*1e6:.0f} us；"
              f"gemv 剩余空间 = {gemv_dec - wbytes/(bw*1e9)*1e6:+.0f} us")
    print(f"  非 gemv 合计 = {nongemv_dec:.0f} us；逐项之和 = {tot:.0f} us")
    print(f"  实测全链 pos=64 = {chain_res.get('Q4 decode 全链 pos=64 (host 选择)'):.0f} us，"
          f"pos=512 = {chain_res.get('Q4 decode 全链 pos=512 (host 选择)'):.0f} us，"
          f"持续(4 tok/cb) = {chain_res.get('sustained'):.0f} us/token")
    print(f"  gemv-only 链 = {chain_res.get('Q4 decode gemv-only pos=64 (112+lm)'):.0f} us，"
          f"非 gemv 链 = {chain_res.get('Q4 decode 非 gemv pos=64'):.0f} us")
    print(f"  全 8b 链 = {chain_res.get('Q4 decode 全链 pos=64 · 全 8b'):.0f} us，"
          f"全 16b 链 = {chain_res.get('Q4 decode 全链 pos=64 · 全 16b'):.0f} us，"
          f"host 选择 = {chain_res.get('Q4 decode 全链 pos=64 (host 选择)'):.0f} us")
    host_name = "Q4 decode 全链 pos=64 (host 选择)"
    print(f"  paired median ratio: 全8b/host = "
          f"{pratio(chain_arr[host_name], chain_arr['Q4 decode 全链 pos=64 · 全 8b']):.3f}，"
          f"全16b/host = "
          f"{pratio(chain_arr[host_name], chain_arr['Q4 decode 全链 pos=64 · 全 16b']):.3f}")
    print("\n### G. 8b vs 16b 每投影对照（链内；min / median µs，paired median ratio）")
    print("| 投影 | rows x K | 8b min | 8b med | 16b min | 16b med | 16b/8b (paired med) | host 选择 | 更优 |")
    print("|---|---|---:|---:|---:|---:|---:|---|---|")
    for key in ("qkv", "o", "gate_up", "down"):
        sa, sb = sus_res[(key, "8b")], sus_res[(key, "16b")]
        a, b = float(np.min(us(sa))), float(np.min(us(sb)))
        ma, mb = float(np.median(us(sa))), float(np.median(us(sb)))
        r = pratio(sa, sb)
        best = "16b" if r < 0.97 else ("8b" if r > 1.03 else "tie")
        print(f"| {key} | {INFO[key]['rows']}x{INFO[key]['K']} | {a:.2f} | {ma:.2f} | "
              f"{b:.2f} | {mb:.2f} | {r:.2f} | {hv[key]} | {best} |")
    sa, sb = sus_res[("lm", "8b")], sus_res[("lm", "16b")]
    a, b = float(np.min(us(sa))), float(np.min(us(sb)))
    r = pratio(sa, sb)
    print(f"| lm_head(Q4 hyp) | {VOCAB}x{DIM} | {a:.2f} | {np.median(us(sa)):.2f} | "
          f"{b:.2f} | {np.median(us(sb)):.2f} | {r:.2f} | - | "
          f"{'16b' if r < 0.97 else ('8b' if r > 1.03 else 'tie')} |")


if __name__ == "__main__":
    main()
