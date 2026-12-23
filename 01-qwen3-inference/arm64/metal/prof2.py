#!/usr/bin/env python3
"""Current-state per-kernel GPU profile for the Metal Qwen3 backend.

Measures every kernel the *current* decode path (`transformer_forward`) and
the 4-token prefill path (`metal_prefill`) dispatch, on Qwen3-0.6B Q8_0
shapes, then rebuilds both dispatch chains (one compute encoder per command
buffer, `memoryBarrierWithScope` between dispatches - exactly like host.S)
and closes the sum-of-parts against the measured chain.

Two per-kernel numbers are reported, because they differ a lot for the small
projections:

  * isolated  - one dispatch repeated `reps` times inside one command buffer
                (what the kernels look like when their weights stay in the
                SLC; ~1.5x optimistic for qkv/o/gate_up/down).
  * in-chain  - `28` dispatches with 28 distinct weight offsets (one per
                layer, i.e. the model's real 633 MB footprint) in one command
                buffer, divided by 28: the per-dispatch cost the token
                actually pays. This is the number used for the decomposition.

Timing: MTLCommandBuffer GPUStartTime/GPUEndTime (GPU-side span, so CPU
encode/commit/wait is excluded by construction). Values are the median (and
min) over `samples` command buffers.

Reads kernels.msl + test_kernels.py; writes nothing.

Usage: python3 prof2.py [--quick]
"""
import ctypes
import hashlib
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

# ---- Qwen3-0.6B shape (Q8_0 asmbin layout) --------------------------------
DIM, HIDDEN, Q_DIM, KV_DIM = 1024, 3072, 2048, 1024
HD, NH, NKV, MAX_SEQ, VOCAB, LAYERS = 128, 16, 8, 1024, 151936, 28
GQA = NH // NKV
SCALE = float(1.0 / np.sqrt(HD))
EPS = 1e-6
FP16_SCALES = 1
XQ_STRIDE = 3456          # host.S bs_xq = align64(3072 + 3072/32*4)
QKV_ROWS = Q_DIM + 2 * KV_DIM            # 4096
GU_ROWS = 2 * HIDDEN                     # 6144
GRID_CAP = 512                           # host.S cap for gemv grids
KV_LAYER_BYTES = MAX_SEQ * KV_DIM * 4    # per-layer fp32 KV cache

T32, T64, T128, T256, T1024 = (32, 1, 1), (64, 1, 1), (128, 1, 1), (256, 1, 1), (1024, 1, 1)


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


def bench(m, ops, reps=20, samples=15, barrier=True):
    gpu_once(m, ops, max(1, min(reps, 3)), barrier)          # warm pipelines
    return np.array([gpu_once(m, ops, reps, barrier) for _ in range(samples)])


def bench_per_op(m, ops_list, samples=15):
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


def bench_sustained(m, make_op, passes=4, samples=11):
    """Per-dispatch GPU time in a long chain (passes x 28 dispatches ~ 8-30 ms
    of GPU work). Short chains run at the GPU boost clock; a real 12 ms token
    runs at the sustained clock, which is ~1.4x slower per dispatch - this is
    the number that matches a token."""
    ops = [make_op(L) for L in shuffled_order(28, passes)]
    gpu_once(m, ops, 1)
    return np.array([gpu_once(m, ops, 1) / len(ops) for _ in range(samples)])


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def q8_layer(rng, rows, K):
    nb = K // 32
    q = rng.integers(-127, 128, size=(rows, K), dtype=np.int8)
    sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
    raw = np.zeros((rows, K + nb * 2), dtype=np.uint8)
    raw[:, :K] = q.view(np.uint8)
    raw[:, K:] = sc.view(np.uint8).reshape(rows, nb * 2)
    return raw


def q4_layer(rng, rows, K):
    nb = K // 32
    half = K // 2
    q = rng.integers(0, 256, size=(rows, half), dtype=np.uint8)
    sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
    raw = np.zeros((rows, half + nb * 2), dtype=np.uint8)
    raw[:, :half] = q
    raw[:, half:] = sc.view(np.uint8).reshape(rows, nb * 2)
    return raw


def layers(rng, fn, rows, K, n=LAYERS):
    """n stacked copies of one layer's weight matrix -> (bytes, layer_bytes)."""
    one = fn(rng, rows, K)
    return np.tile(one, (n, 1)).tobytes(), one.nbytes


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
def op_gemv(w, xq, y, K, rows, w_off=0, cap=GRID_CAP, fp16=FP16_SCALES):
    grid = min((rows + 7) // 8, cap) if cap else (rows + 7) // 8
    params = [(3, c_uint64(w_off)), (4, c_uint64(0)), (5, c_uint64(0)),
              (6, c_uint(K)), (7, c_uint(rows)), (8, c_uint(fp16))]
    return ("gemv_q8_0", [(0, w), (1, xq), (2, y)], params, (grid, 1, 1), T128)


def op_gemv_x4(w, xq, y, K, rows, y_stride, w_off=0, cap=GRID_CAP,
               xq_stride=XQ_STRIDE, fp16=FP16_SCALES):
    grid = min((rows + 7) // 8, cap) if cap else (rows + 7) // 8
    params = [(3, c_uint64(w_off)), (4, c_uint64(0)), (5, c_uint64(0)),
              (6, c_uint(K)), (7, c_uint(rows)), (8, c_uint(fp16)),
              (9, c_uint(xq_stride)), (10, c_uint(y_stride))]
    return ("gemv_q8_0_x4", [(0, w), (1, xq), (2, y)], params, (grid, 1, 1), T128)


def op_gemv_q4_x4(w, xq, y, K, rows, y_stride, w_off=0, cap=GRID_CAP,
                  xq_stride=XQ_STRIDE):
    grid = min((rows + 31) // 32, cap) if cap else (rows + 31) // 32
    params = [(3, c_uint64(w_off)), (4, c_uint64(0)), (5, c_uint64(0)),
              (6, c_uint(K)), (7, c_uint(rows)),
              (8, c_uint(xq_stride)), (9, c_uint(y_stride))]
    return ("gemv_q4_0_x4", [(0, w), (1, xq), (2, y)], params, (grid, 1, 1), T128)


def op_qk_rope(qkv, qn, kn, cos, sin, kc, vc, pos, kc_off=0, vc_off=0):
    params = [(9, c_uint64(0)), (10, c_uint64(Q_DIM * 4)),
              (11, c_uint64((Q_DIM + KV_DIM) * 4)),
              (12, c_uint64(0)), (13, c_uint64(0)), (14, c_uint64(0)),
              (15, c_uint64(0)), (16, c_uint64(kc_off)), (17, c_uint64(vc_off)),
              (18, c_uint(HD)), (19, c_uint(NH)), (20, c_uint(NKV)),
              (21, c_uint(MAX_SEQ)), (22, c_uint(pos)), (23, c_float(EPS))]
    bufs = [(0, qkv), (1, qkv), (2, qkv), (3, qn), (4, kn), (5, cos), (6, sin),
            (7, kc), (8, vc)]
    return ("qk_norm_rope", bufs, params, (NH + NKV, 1, 1), T32)


def op_attnq(qkv, kc, vc, o, scr, aux, xq, pos, kc_off=0, vc_off=0):
    params = [(7, c_uint64(0)), (8, c_uint64(kc_off)), (9, c_uint64(vc_off)),
              (10, c_uint64(0)), (11, c_uint64(0)),
              (12, c_uint(HD)), (13, c_uint(MAX_SEQ)), (14, c_uint(pos)),
              (15, c_uint(GQA)), (16, c_float(SCALE)),
              (17, c_uint64(0)), (18, c_uint(Q_DIM))]
    bufs = [(0, qkv), (1, kc), (2, vc), (3, o), (4, scr), (5, aux), (6, xq)]
    return ("attn_decode_quantize", bufs, params, (NH, 1, 1), T128)


def op_rq(x, w, o, q, n=DIM, eps=EPS, threads=256, off=0):
    params = [(4, c_uint64(off)), (5, c_uint64(0)), (6, c_uint64(off)),
              (7, c_uint64(off)), (8, c_uint(n)), (9, c_float(eps))]
    return ("rmsnorm_quantize", [(0, x), (1, w), (2, o), (3, q)], params,
            (1, 1, 1), (threads, 1, 1))


def op_rrq_128(res, add, w, o, q, n=DIM, eps=EPS, res_off=0, add_off=0,
               o_off=0, q_off=0):
    params = [(5, c_uint64(res_off)), (6, c_uint64(add_off)), (7, c_uint64(0)),
              (8, c_uint64(o_off)), (9, c_uint64(q_off)),
              (10, c_uint(n)), (11, c_float(eps))]
    return ("residual_rmsnorm_quantize_128",
            [(0, res), (1, add), (2, w), (3, o), (4, q)], params,
            (1, 1, 1), T128)


def op_smq(g, q, stride=HIDDEN, K=HIDDEN, g_off=0, q_off=0):
    params = [(2, c_uint64(g_off)), (3, c_uint64(q_off)), (4, c_uint(stride)),
              (5, c_uint(K))]
    return ("silu_mul_quantize", [(0, g), (1, q)], params,
            (K // 32, 1, 1), T32)


def op_argmax(logits, aux, n=VOCAB, x_off=0):
    params = [(2, c_uint64(x_off)), (3, c_uint(n))]
    return ("argmax_f32", [(0, logits), (1, aux)], params, (1, 1, 1), T1024)


def op_rqb(x, w, o, q, n=DIM, eps=EPS, rows=4, xq_stride=XQ_STRIDE, threads=256):
    params = [(4, c_uint64(0)), (5, c_uint64(0)), (6, c_uint64(0)),
              (7, c_uint64(0)), (8, c_uint(n)), (9, c_float(eps)),
              (10, c_uint(xq_stride))]
    return ("rmsnorm_quantize_rows", [(0, x), (1, w), (2, o), (3, q)], params,
            (rows, 1, 1), (threads, 1, 1))


def op_rrq_rows(res, add, w, o, q, n=DIM, eps=EPS, rows=4,
                xq_stride=XQ_STRIDE, threads=256, res_off=0, add_off=0,
                o_off=0, q_off=0):
    params = [(5, c_uint64(res_off)), (6, c_uint64(add_off)), (7, c_uint64(0)),
              (8, c_uint64(o_off)), (9, c_uint64(q_off)), (10, c_uint(n)),
              (11, c_float(eps)), (12, c_uint(xq_stride))]
    return ("residual_rmsnorm_quantize_rows",
            [(0, res), (1, add), (2, w), (3, o), (4, q)], params,
            (rows, 1, 1), (threads, 1, 1))


def op_smq_b(g, q, hidden=HIDDEN, stride=2 * HIDDEN, K=HIDDEN,
             xq_stride=XQ_STRIDE, rows=4, g_off=0, q_off=0):
    params = [(2, c_uint64(g_off)), (3, c_uint64(q_off)), (4, c_uint(hidden)),
              (5, c_uint(stride)), (6, c_uint(K)), (7, c_uint(xq_stride))]
    return ("silu_mul_quantize_batch", [(0, g), (1, q)], params,
            (rows * (K // 32), 1, 1), T32)


def op_attnb(qkv, kc, vc, o, scr, aux, xq, base_pos, kc_off=0, vc_off=0):
    q_stride = QKV_ROWS * 4
    o_stride = Q_DIM * 4
    params = [(7, c_uint64(0)), (8, c_uint64(kc_off)), (9, c_uint64(vc_off)),
              (10, c_uint64(0)), (11, c_uint64(0)),
              (12, c_uint(HD)), (13, c_uint(MAX_SEQ)), (14, c_uint(base_pos)),
              (15, c_uint(GQA)), (16, c_float(SCALE)),
              (17, c_uint64(0)), (18, c_uint(Q_DIM)),
              (19, c_uint64(q_stride)), (20, c_uint64(o_stride)),
              (21, c_uint64(XQ_STRIDE))]
    bufs = [(0, qkv), (1, kc), (2, vc), (3, o), (4, scr), (5, aux), (6, xq)]
    return ("attn_decode_quantize_batch", bufs, params, (4 * NH, 1, 1), T128)


def op_qk_rope_b(qkv, qn, kn, cos, sin, kc, vc, base_pos, kc_off=0, vc_off=0):
    params = [(9, c_uint64(0)), (10, c_uint64(Q_DIM * 4)),
              (11, c_uint64((Q_DIM + KV_DIM) * 4)),
              (12, c_uint64(0)), (13, c_uint64(0)), (14, c_uint64(0)),
              (15, c_uint64(0)), (16, c_uint64(kc_off)), (17, c_uint64(vc_off)),
              (18, c_uint(HD)), (19, c_uint(NH)), (20, c_uint(NKV)),
              (21, c_uint(MAX_SEQ)), (22, c_uint(base_pos)),
              (23, c_uint(QKV_ROWS)), (24, c_uint(QKV_ROWS)), (25, c_uint(HD // 2)),
              (26, c_float(EPS))]
    bufs = [(0, qkv), (1, qkv), (2, qkv), (3, qn), (4, kn), (5, cos), (6, sin),
            (7, kc), (8, vc)]
    return ("qk_norm_rope_batch", bufs, params, (4 * (NH + NKV), 1, 1), T32)


def op_vec_add(dst, src, n, off_d=0, off_s=0):
    params = [(2, c_uint64(off_d)), (3, c_uint64(off_s)), (4, c_uint(n))]
    return ("vec_add", [(0, dst), (1, src)], params,
            ((n + 63) // 64, 1, 1), T64)


def op_hello(out, n=32):
    return ("hello", [(0, out)], [], ((n + 31) // 32, 1, 1), T32)


# ---------------------------------------------------------------------------
# buffers: per-layer weight matrices (28 distinct offsets = the model's real
# 633 MB footprint, so a 28-dispatch chain reads cold weights like a real
# token does), plus the activations host.S keeps in the arena.
# ---------------------------------------------------------------------------
class Ctx:
    pass


# layer-major model layout, byte-for-byte the same shape as the asmbin:
#   28 x [qkv | o | gate_up | down]  (layer stride 16,711,680)  +  lm_head
QKV_BYTES = QKV_ROWS * (DIM + (DIM // 32) * 2)
O_BYTES = DIM * (Q_DIM + (Q_DIM // 32) * 2)
GU_BYTES = GU_ROWS * (DIM + (DIM // 32) * 2)
DN_BYTES = DIM * (HIDDEN + (HIDDEN // 32) * 2)
LAYER_STRIDE = QKV_BYTES + O_BYTES + GU_BYTES + DN_BYTES
LM_BYTES = VOCAB * (DIM + (DIM // 32) * 2)
QKV4_BYTES = QKV_ROWS * (DIM // 2 + (DIM // 32) * 2)
O4_BYTES = DIM * (Q_DIM // 2 + (Q_DIM // 32) * 2)
GU4_BYTES = GU_ROWS * (DIM // 2 + (DIM // 32) * 2)
DN4_BYTES = DIM * (HIDDEN // 2 + (HIDDEN // 32) * 2)
LAYER4_STRIDE = QKV4_BYTES + O4_BYTES + GU4_BYTES + DN4_BYTES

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


def build_model(m, rng, q4=False):
    """One buffer laid out like the real asmbin (layer-major, 28 layers),
    filled by writing one layer's template 28 times + the lm_head."""
    if q4:
        tpl = np.concatenate([q4_layer(rng, QKV_ROWS, DIM).ravel(),
                              q4_layer(rng, DIM, Q_DIM).ravel(),
                              q4_layer(rng, GU_ROWS, DIM).ravel(),
                              q4_layer(rng, DIM, HIDDEN).ravel()])
        stride, lm = LAYER4_STRIDE, None
        total = LAYERS * stride
    else:
        tpl = np.concatenate([q8_layer(rng, QKV_ROWS, DIM).ravel(),
                              q8_layer(rng, DIM, Q_DIM).ravel(),
                              q8_layer(rng, GU_ROWS, DIM).ravel(),
                              q8_layer(rng, DIM, HIDDEN).ravel()])
        stride, lm = LAYER_STRIDE, LM_BYTES
        total = LAYERS * stride + lm
    assert tpl.nbytes == stride, (tpl.nbytes, stride)
    buf = new_buffer(m, total)
    for L in range(LAYERS):
        buf_write(buf, L * stride, tpl)
    if lm:
        chunk = 8 << 20
        done = 0
        while done < lm:
            n = min(chunk, lm - done)
            a = np.empty(n, np.uint8)
            a[:] = rng.integers(0, 256, n, dtype=np.uint8)
            buf_write(buf, LAYERS * stride + done, a)
            done += n
    return buf


def build_ctx(m, rng):
    c = Ctx()
    # ---- weights: exact asmbin layout (layer-major) ----
    c.model = build_model(m, rng)
    c.q4model = build_model(m, rng, q4=True)
    c.lb_qkv = c.lb_o = c.lb_gu = c.lb_dn = LAYER_STRIDE
    c.off_qkv, c.off_o, c.off_gu, c.off_dn = 0, QKV_BYTES, QKV_BYTES + O_BYTES, \
        QKV_BYTES + O_BYTES + GU_BYTES
    c.off_lm = LAYERS * LAYER_STRIDE
    c.q4lb_qkv = c.q4lb_o = c.q4lb_gu = c.q4lb_dn = LAYER4_STRIDE
    c.q4off_qkv, c.q4off_o, c.q4off_gu, c.q4off_dn = 0, QKV4_BYTES, \
        QKV4_BYTES + O4_BYTES, QKV4_BYTES + O4_BYTES + GU4_BYTES
    c.w_qkv = c.w_o = c.w_gu = c.w_dn = c.w_lm = c.model
    c.q4_qkv = c.q4_o = c.q4_gu = c.q4_dn = c.q4model

    # decode activations (arena)
    c.x = m.buffer(rand_f32(rng, DIM))
    c.xb = m.buffer(rand_f32(rng, DIM))
    c.xq = m.buffer(q8_act(rng, DIM))                    # 1152 B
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
    kv_all = np.tile(kv_layer, (LAYERS, 1, 1))           # 28 x 8 x 1024 x 128
    c.kc = m.buffer(kv_all.tobytes())
    c.vc = m.buffer(kv_all.tobytes())
    del kv_all, kv_layer

    # prefill (4-token) activations
    c.bx = m.buffer(rand_f32(rng, 4 * DIM))
    c.bxb = m.buffer(rand_f32(rng, 4 * DIM))
    c.bxq = m.buffer(q8_act_rows(rng, 4, HIDDEN, XQ_STRIDE))
    c.bqkv = m.buffer(rand_f32(rng, 4 * QKV_ROWS))
    c.batt = m.buffer(rand_f32(rng, 4 * Q_DIM))
    c.bgu = m.buffer(rand_f32(rng, 4 * 2 * HIDDEN))
    c.bscr = m.buffer(rand_f32(rng, 4 * NH * MAX_SEQ))
    c.bcos = m.buffer(rand_f32(rng, 4 * (HD // 2)))
    c.bsin = m.buffer(rand_f32(rng, 4 * (HD // 2)))
    c.hello_out = m.buffer(bytes(256 * 4))
    return c


def kv_off(layer):
    return layer * KV_LAYER_BYTES


# ---------------------------------------------------------------------------
# chains, mirroring transformer_forward / metal_prefill dispatch order
# ---------------------------------------------------------------------------
def decode_chain(c, pos, layers=LAYERS, skip=()):
    ops = []
    if "rrq" not in skip:
        ops.append(op_rq(c.x, c.wn, c.xb, c.xq))
    for L in range(layers):
        ko = kv_off(L)
        if "qkv" not in skip:
            ops.append(op_gemv(c.w_qkv, c.xq, c.qkv, DIM, QKV_ROWS, L * c.lb_qkv + c.off_qkv))
        if "qk" not in skip:
            ops.append(op_qk_rope(c.qkv, c.qn, c.kn, c.cos, c.sin, c.kc, c.vc,
                                  pos, ko, ko))
        if "attn" not in skip:
            ops.append(op_attnq(c.qkv, c.kc, c.vc, c.att, c.scr, c.aux, c.xq,
                                pos, ko, ko))
        if "o" not in skip:
            ops.append(op_gemv(c.w_o, c.xq, c.xb, Q_DIM, DIM, L * c.lb_o + c.off_o))
        if "rrq" not in skip:
            ops.append(op_rrq_128(c.x, c.xb, c.wn, c.xb, c.xq))
        if "gu" not in skip:
            ops.append(op_gemv(c.w_gu, c.xq, c.gate, DIM, GU_ROWS, L * c.lb_gu + c.off_gu))
        if "smq" not in skip:
            ops.append(op_smq(c.gate, c.xq))
        if "dn" not in skip:
            ops.append(op_gemv(c.w_dn, c.xq, c.xb, HIDDEN, DIM, L * c.lb_dn + c.off_dn))
        if L + 1 < layers:
            if "rrq" not in skip:
                ops.append(op_rrq_128(c.x, c.xb, c.wn, c.xb, c.xq))
    if "rrq" not in skip:
        ops.append(op_rrq_128(c.x, c.xb, c.wn, c.x, c.xq))
    if "lm" not in skip:
        ops.append(op_gemv(c.w_lm, c.xq, c.logits, DIM, VOCAB, c.off_lm))
    if "argmax" not in skip:
        ops.append(op_argmax(c.logits, c.aux))
    return ops


def prefill_chain(c, base_pos, layers=LAYERS, skip=()):
    ops = []
    if "rqb" not in skip:
        ops.append(op_rqb(c.bx, c.wn, c.bxb, c.bxq))
    for L in range(layers):
        ko = kv_off(L)
        if "qkv" not in skip:
            ops.append(op_gemv_x4(c.w_qkv, c.bxq, c.bqkv, DIM, QKV_ROWS,
                                  QKV_ROWS, L * c.lb_qkv + c.off_qkv))
        if "qk" not in skip:
            ops.append(op_qk_rope_b(c.bqkv, c.qn, c.kn, c.bcos, c.bsin, c.kc,
                                    c.vc, base_pos, ko, ko))
        if "attn" not in skip:
            ops.append(op_attnb(c.bqkv, c.kc, c.vc, c.batt, c.bscr, c.aux,
                                c.bxq, base_pos, ko, ko))
        if "o" not in skip:
            ops.append(op_gemv_x4(c.w_o, c.bxq, c.bxb, Q_DIM, DIM, DIM,
                                  L * c.lb_o + c.off_o))
        if "rqb" not in skip:
            ops.append(op_rrq_rows(c.bx, c.bxb, c.wn, c.bxb, c.bxq))
        if "gu" not in skip:
            ops.append(op_gemv_x4(c.w_gu, c.bxq, c.bgu, DIM, GU_ROWS,
                                  GU_ROWS, L * c.lb_gu + c.off_gu))
        if "smq" not in skip:
            ops.append(op_smq_b(c.bgu, c.bxq))
        if "dn" not in skip:
            ops.append(op_gemv_x4(c.w_dn, c.bxq, c.bxb, HIDDEN, DIM, DIM,
                                  L * c.lb_dn + c.off_dn))
        if L + 1 < layers:
            if "rqb" not in skip:
                ops.append(op_rrq_rows(c.bx, c.bxb, c.wn, c.bxb, c.bxq))
        else:
            ops.append(op_vec_add(c.bx, c.bxb, 4 * DIM))
    return ops


# ---------------------------------------------------------------------------
# report helpers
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
def main():
    quick = "--quick" in sys.argv
    samples = 7 if quick else 15
    reps = 8 if quick else 20

    src = MSL.read_text()
    m = tk.Metal(src)
    print(f"# prof2.py  kernels.msl sha256={hashlib.sha256(src.encode()).hexdigest()[:16]} "
          f"size={len(src)} "
          f"mtime={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(MSL.stat().st_mtime))}")
    print(f"# shape: dim={DIM} hidden={HIDDEN} q_dim={Q_DIM} kv_dim={KV_DIM} hd={HD} "
          f"heads={NH}/{NKV} max_seq={MAX_SEQ} vocab={VOCAB} layers={LAYERS} "
          f"fp16_scales={FP16_SCALES}")
    print(f"# samples={samples} reps={reps}  (µs, GPUStartTime..GPUEndTime)")

    rng = np.random.default_rng(20261223)
    c = build_ctx(m, rng)
    T = {}
    M = {}

    def stats(s):
        """(min, median) in µs - min is the headline number (the box is
        shared with other benchmark runs, so medians are contention-polluted)."""
        a = us(s)
        return float(a.min()), float(np.median(a))

    # =====================================================================
    # A. decode kernels, isolated (reps in one cb -> weights stay in SLC)
    # =====================================================================
    ta = Table("A. decode 内核 · isolated（同 cb 连发 reps 次，权重驻留 SLC；µs）")
    for label, w, K, rows, y, off in (
            ("gemv_q8_0 qkv", c.w_qkv, DIM, QKV_ROWS, c.qkv, c.off_qkv),
            ("gemv_q8_0 o", c.w_o, Q_DIM, DIM, c.qkv, c.off_o),
            ("gemv_q8_0 gate_up", c.w_gu, DIM, GU_ROWS, c.gate, c.off_gu),
            ("gemv_q8_0 down", c.w_dn, HIDDEN, DIM, c.qkv, c.off_dn),
            ("gemv_q8_0 lm_head", c.w_lm, DIM, VOCAB, c.logits, c.off_lm)):
        op = op_gemv(w, c.xq, y, K, rows, w_off=off)
        s = bench(m, [op], reps=reps if rows != VOCAB else max(4, reps // 2),
                  samples=samples)
        nbytes = rows * (K + (K // 32) * 2)
        ta.add(label, f"{rows}x{K}", f"{min((rows+7)//8, GRID_CAP)} x 128", s,
               f"{nbytes/1e6:.2f} MB, {nbytes/(np.median(s)*1e9):.1f} GB/s")

    s = bench(m, [op_qk_rope(c.qkv, c.qn, c.kn, c.cos, c.sin, c.kc, c.vc, 64)],
              reps=reps, samples=samples)
    ta.add("qk_norm_rope", "pos=64, hd=128, 16+8 heads", f"{NH+NKV} x 32", s)
    for pos in (64, 256, 512):
        s = bench(m, [op_attnq(c.qkv, c.kc, c.vc, c.att, c.scr, c.aux, c.xq, pos)],
                  reps=reps, samples=samples)
        ta.add("attn_decode_quantize", f"pos={pos} (n={pos+1})", f"{NH} x 128", s)
    s = bench(m, [op_rq(c.x, c.wn, c.xb, c.xq)], reps=reps, samples=samples)
    ta.add("rmsnorm_quantize", "n=1024", "1 x 256", s)

    gbuf = m.buffer(rand_f32(rng, reps * 2 * HIDDEN))
    qbuf = m.buffer(q8_act_rows(rng, reps, HIDDEN, XQ_STRIDE))
    ops = [op_smq(gbuf, qbuf, HIDDEN, HIDDEN, g_off=i * 2 * HIDDEN * 4,
                  q_off=i * XQ_STRIDE) for i in range(reps)]
    s = bench_per_op(m, ops, samples)
    ta.add("silu_mul_quantize", "K=3072, stride=3072", f"{HIDDEN//32} x 32", s)

    rbuf = m.buffer(rand_f32(rng, reps * DIM))
    abuf = m.buffer(rand_f32(rng, reps * DIM))
    obuf = m.buffer(rand_f32(rng, reps * DIM))
    qb1 = m.buffer(q8_act_rows(rng, reps, DIM, 1152))
    ops = [op_rrq_128(rbuf, abuf, c.wn, obuf, qb1, res_off=i * DIM * 4,
                      add_off=i * DIM * 4, o_off=i * DIM * 4, q_off=i * 1152)
           for i in range(reps)]
    s = bench_per_op(m, ops, samples)
    ta.add("residual_rmsnorm_quantize_128", "n=1024", "1 x 128", s)
    s = bench(m, [op_argmax(c.logits, c.aux)], reps=reps, samples=samples)
    ta.add("argmax_f32", "n=151936", "1 x 1024", s)
    ta.show()

    # =====================================================================
    # B. prefill kernels, isolated
    # =====================================================================
    tb = Table("B. prefill 4-token 批量内核 · isolated（µs）")
    shapes = (("qkv", c.w_qkv, c.q4_qkv, c.off_qkv, c.q4off_qkv, DIM, QKV_ROWS, QKV_ROWS, c.bqkv),
              ("o", c.w_o, c.q4_o, c.off_o, c.q4off_o, Q_DIM, DIM, DIM, c.batt),
              ("gate_up", c.w_gu, c.q4_gu, c.off_gu, c.q4off_gu, DIM, GU_ROWS, GU_ROWS, c.bgu),
              ("down", c.w_dn, c.q4_dn, c.off_dn, c.q4off_dn, HIDDEN, DIM, DIM, c.bqkv))
    for label, w, w4, off, off4, K, rows, ystride, y in shapes:
        s = bench(m, [op_gemv_x4(w, c.bxq, y, K, rows, ystride, w_off=off)],
                  reps=reps, samples=samples)
        nbytes = rows * (K + (K // 32) * 2)
        tb.add("gemv_q8_0_x4", f"{rows}x{K} (4 tok)", f"{min((rows+7)//8, GRID_CAP)} x 128", s,
               f"{nbytes/1e6:.2f} MB/4tok, {nbytes/(np.median(s)*1e9):.1f} GB/s")
    for label, w, w4, off, off4, K, rows, ystride, y in shapes:
        s = bench(m, [op_gemv_q4_x4(w4, c.bxq, y, K, rows, ystride, w_off=off4)],
                  reps=reps, samples=samples)
        nbytes = rows * (K // 2 + (K // 32) * 2)
        tb.add("gemv_q4_0_x4", f"{rows}x{K} (4 tok)", f"{min((rows+31)//32, GRID_CAP)} x 128", s,
               f"{nbytes/1e6:.2f} MB/4tok, {nbytes/(np.median(s)*1e9):.1f} GB/s")

    s = bench(m, [op_rqb(c.bx, c.wn, c.bxb, c.bxq)], reps=reps, samples=samples)
    tb.add("rmsnorm_quantize_rows", "4 rows, n=1024", "4 x 256", s)
    rbuf = m.buffer(rand_f32(rng, reps * 4 * DIM))
    abuf = m.buffer(rand_f32(rng, reps * 4 * DIM))
    obuf = m.buffer(rand_f32(rng, reps * 4 * DIM))
    qb4 = m.buffer(q8_act_rows(rng, reps * 4, DIM, XQ_STRIDE))
    ops = [op_rrq_rows(rbuf, abuf, c.wn, obuf, qb4, res_off=i * 4 * DIM * 4,
                       add_off=i * 4 * DIM * 4, o_off=i * 4 * DIM * 4,
                       q_off=i * 4 * XQ_STRIDE) for i in range(reps)]
    s = bench_per_op(m, ops, samples)
    tb.add("residual_rmsnorm_quantize_rows", "4 rows, n=1024", "4 x 256", s)
    gbuf = m.buffer(rand_f32(rng, reps * 4 * 2 * HIDDEN))
    qbuf = m.buffer(q8_act_rows(rng, reps * 4, HIDDEN, XQ_STRIDE))
    ops = [op_smq_b(gbuf, qbuf, g_off=i * 4 * 2 * HIDDEN * 4,
                    q_off=i * 4 * XQ_STRIDE) for i in range(reps)]
    s = bench_per_op(m, ops, samples)
    tb.add("silu_mul_quantize_batch", "4 rows, hidden=3072", f"{4*HIDDEN//32} x 32", s)
    for bp in (60, 252):
        s = bench(m, [op_attnb(c.bqkv, c.kc, c.vc, c.batt, c.bscr, c.aux, c.bxq, bp)],
                  reps=reps, samples=samples)
        tb.add("attn_decode_quantize_batch", f"base_pos={bp}", f"{4*NH} x 128", s)
    for bp in (60, 252):
        s = bench(m, [op_qk_rope_b(c.bqkv, c.qn, c.kn, c.bcos, c.bsin, c.kc, c.vc, bp)],
                  reps=reps, samples=samples)
        tb.add("qk_norm_rope_batch", f"base_pos={bp}", f"{4*(NH+NKV)} x 32", s)
    tb.show()

    # =====================================================================
    # C. in-chain per-dispatch (28 layers, 28 distinct offsets -> cold reads)
    # =====================================================================
    tc = Table("C. 链内实测 · 每 dispatch（持续时钟：28 层 x 4 趟乱序 = 112 dispatch / cb；µs）")
    SUST = 4                      # passes per sustained chain

    def chain28(make, n=LAYERS):
        return [make(L) for L in range(n)]

    def sus(make, k=SUST):
        return bench_sustained(m, make, passes=k, samples=max(7, samples - 4))

    def sus_flat(op, n, k=SUST):
        s = bench(m, [op] * (n * k), reps=1, samples=max(7, samples - 4))
        return s / (n * k)

    # decode gemv projections
    proj = {}
    for label, w, K, rows, y, off in (
            ("qkv", c.w_qkv, DIM, QKV_ROWS, c.qkv, c.off_qkv),
            ("o", c.w_o, Q_DIM, DIM, c.qkv, c.off_o),
            ("gate_up", c.w_gu, DIM, GU_ROWS, c.gate, c.off_gu),
            ("down", c.w_dn, HIDDEN, DIM, c.qkv, c.off_dn)):
        s = sus(lambda L, w=w, K=K, rows=rows, y=y, off=off:
                op_gemv(w, c.xq, y, K, rows, w_off=L * LAYER_STRIDE + off))
        nbytes = rows * (K + (K // 32) * 2)
        proj[label], _ = stats(s)
        tc.add(f"gemv_q8_0 {label}", f"{rows}x{K}", f"{min((rows+7)//8, GRID_CAP)} x 128", s,
               f"{nbytes/1e6:.2f} MB, {nbytes/(np.min(s)*1e9):.1f} GB/s")

    s = sus_flat(op_gemv(c.w_lm, c.xq, c.logits, DIM, VOCAB, c.off_lm), 1, 4)
    proj["lm_head"], _ = stats(s)
    nbytes = VOCAB * (DIM + (DIM // 32) * 2)
    tc.add("gemv_q8_0 lm_head", f"{VOCAB}x{DIM}", f"{GRID_CAP} x 128", s,
           f"{nbytes/1e6:.2f} MB, {nbytes/(np.min(s)*1e9):.1f} GB/s")

    s = sus(lambda L: op_qk_rope(c.qkv, c.qn, c.kn, c.cos, c.sin, c.kc, c.vc,
                                 64, kv_off(L), kv_off(L)))
    T["qk"], M["qk"] = stats(s)
    tc.add("qk_norm_rope", "pos=64", f"{NH+NKV} x 32", s)
    for pos in (64, 512):
        s = sus(lambda L, pos=pos: op_attnq(c.qkv, c.kc, c.vc, c.att, c.scr,
                                            c.aux, c.xq, pos, kv_off(L), kv_off(L)))
        T[f"attn(pos={pos})"], M[f"attn(pos={pos})"] = stats(s)
        tc.add("attn_decode_quantize", f"pos={pos} (n={pos+1})", f"{NH} x 128", s)
    s = sus_flat(op_smq(c.gate, c.xq), LAYERS)
    T["smq"], M["smq"] = stats(s)
    tc.add("silu_mul_quantize", "K=3072", f"{HIDDEN//32} x 32", s)
    s = sus_flat(op_rrq_128(c.x, c.xb, c.wn, c.xb, c.xq), 56)
    T["rrq"], M["rrq"] = stats(s)
    tc.add("residual_rmsnorm_quantize_128", "n=1024", "1 x 128", s)
    s = sus_flat(op_rq(c.x, c.wn, c.xb, c.xq), 1, 8)
    T["rq"], M["rq"] = stats(s)
    tc.add("rmsnorm_quantize", "n=1024", "1 x 256", s)
    s = sus_flat(op_argmax(c.logits, c.aux), 1, 8)
    T["argmax"], M["argmax"] = stats(s)
    tc.add("argmax_f32", "n=151936", "1 x 1024", s)

    # prefill batch kernels, in-chain
    bproj = {}
    bshapes = (("qkv", c.w_qkv, c.q4_qkv, c.off_qkv, c.q4off_qkv, DIM, QKV_ROWS, QKV_ROWS, c.bqkv),
               ("o", c.w_o, c.q4_o, c.off_o, c.q4off_o, Q_DIM, DIM, DIM, c.batt),
               ("gate_up", c.w_gu, c.q4_gu, c.off_gu, c.q4off_gu, DIM, GU_ROWS, GU_ROWS, c.bgu),
               ("down", c.w_dn, c.q4_dn, c.off_dn, c.q4off_dn, HIDDEN, DIM, DIM, c.bqkv))
    for label, w, w4, off, off4, K, rows, ystride, y in bshapes:
        s = sus(lambda L, w=w, K=K, rows=rows, y=y, off=off, ystride=ystride:
                op_gemv_x4(w, c.bxq, y, K, rows, ystride, w_off=L * LAYER_STRIDE + off))
        nbytes = rows * (K + (K // 32) * 2)
        bproj[label], _ = stats(s)
        tc.add(f"gemv_q8_0_x4 {label}", f"{rows}x{K} (4 tok)",
               f"{min((rows+7)//8, GRID_CAP)} x 128", s,
               f"{nbytes/1e6:.2f} MB/4tok, {nbytes/(np.min(s)*1e9):.1f} GB/s")
    for label, w, w4, off, off4, K, rows, ystride, y in bshapes:
        s = sus(lambda L, w=w4, K=K, rows=rows, y=y, off=off4, ystride=ystride:
                op_gemv_q4_x4(w, c.bxq, y, K, rows, ystride, w_off=L * LAYER4_STRIDE + off))
        nbytes = rows * (K // 2 + (K // 32) * 2)
        bproj["q4_" + label], _ = stats(s)
        tc.add(f"gemv_q4_0_x4 {label}", f"{rows}x{K} (4 tok)",
               f"{min((rows+31)//32, GRID_CAP)} x 128", s,
               f"{nbytes/1e6:.2f} MB/4tok, {nbytes/(np.min(s)*1e9):.1f} GB/s")
    s = sus(lambda L: op_qk_rope_b(c.bqkv, c.qn, c.kn, c.bcos, c.bsin, c.kc, c.vc,
                                   60, kv_off(L), kv_off(L)))
    T["qk_b"], M["qk_b"] = stats(s)
    tc.add("qk_norm_rope_batch", "base_pos=60", f"{4*(NH+NKV)} x 32", s)
    for bp in (60, 252):
        s = sus(lambda L, bp=bp: op_attnb(c.bqkv, c.kc, c.vc, c.batt, c.bscr,
                                          c.aux, c.bxq, bp, kv_off(L), kv_off(L)))
        T[f"attnb(pos={bp})"], M[f"attnb(pos={bp})"] = stats(s)
        tc.add("attn_decode_quantize_batch", f"base_pos={bp}", f"{4*NH} x 128", s)
    s = sus_flat(op_smq_b(c.bgu, c.bxq), LAYERS)
    T["smq_b"], M["smq_b"] = stats(s)
    tc.add("silu_mul_quantize_batch", "4 rows, hidden=3072", f"{4*HIDDEN//32} x 32", s)
    s = sus_flat(op_rrq_rows(c.bx, c.bxb, c.wn, c.bxb, c.bxq), 55)
    T["rrq_rows"], M["rrq_rows"] = stats(s)
    tc.add("residual_rmsnorm_quantize_rows", "4 rows, n=1024", "4 x 256", s)
    s = sus_flat(op_rqb(c.bx, c.wn, c.bxb, c.bxq), 1, 8)
    T["rqb"], M["rqb"] = stats(s)
    tc.add("rmsnorm_quantize_rows", "4 rows, n=1024", "4 x 256", s)
    s = sus_flat(op_vec_add(c.bx, c.bxb, 4 * DIM), 1, 8)
    T["vec_add_b"], M["vec_add_b"] = stats(s)
    tc.add("vec_add (4*dim)", "n=4096", "64 x 64", s)
    tc.show()

    # =====================================================================
    # D. dispatch / barrier overhead
    # =====================================================================
    td = Table("D. dispatch / barrier 开销（极小 grid）")
    s = bench(m, [op_hello(c.hello_out)], reps=200, samples=samples)
    T["disp"] = np.median(s) * 1e6
    td.add("hello (1 tg x 32) + barrier", "-", "1", s, "每 dispatch 边际成本")
    s = bench(m, [op_hello(c.hello_out)], reps=200, samples=samples, barrier=False)
    T["disp_nb"] = np.median(s) * 1e6
    td.add("hello (1 tg x 32) 无 barrier", "-", "1", s, "无串行化")
    s = bench(m, [op_vec_add(c.xb, c.x, 64)], reps=200, samples=samples)
    td.add("vec_add n=64 (1 tg x 64) + barrier", "-", "1", s)
    td.show()

    # =====================================================================
    # E. full chains
    # =====================================================================
    te = Table("E. 完整 dispatch 链（单 cb 单 encoder，barrier 串联；µs/次）")
    # interleaving diagnostic: 2-kernel chains over the same 28 slabs
    pair_512, pair_128 = [], []
    for L in range(LAYERS):
        base = L * LAYER_STRIDE
        pair_512.append(op_gemv(c.w_qkv, c.xq, c.qkv, DIM, QKV_ROWS, base + c.off_qkv))
        pair_512.append(op_gemv(c.w_gu, c.xq, c.gate, DIM, GU_ROWS, base + c.off_gu))
        pair_128.append(op_gemv(c.w_o, c.xq, c.xb, Q_DIM, DIM, base + c.off_o))
        pair_128.append(op_gemv(c.w_dn, c.xq, c.xb, HIDDEN, DIM, base + c.off_dn))
    chains = [
        ("decode 全链 pos=64", decode_chain(c, 64)),
        ("decode 全链 pos=512", decode_chain(c, 512)),
        ("decode gemv-only pos=64 (112+lm)", decode_chain(c, 64, skip={"qk", "attn", "rrq", "smq", "argmax"})),
        ("decode gemv 112 交错 (28x4)", decode_chain(c, 64, skip={"qk", "attn", "rrq", "smq", "argmax", "lm"})),
        ("decode [qkv,gu] x28 (56 交错)", pair_512),
        ("decode [o,dn] x28 (56 交错)", pair_128),
        ("decode 非 gemv pos=64", decode_chain(c, 64, skip={"qkv", "o", "gu", "dn", "lm"})),
        ("decode 无 lm_head pos=64", decode_chain(c, 64, skip={"lm", "argmax"})),
        ("prefill 全链 base=60", prefill_chain(c, 60)),
        ("prefill 全链 base=252", prefill_chain(c, 252)),
        ("prefill gemv_x4 112 交错 (28x4)",
         prefill_chain(c, 60, skip={"qk", "attn", "rqb", "smq"})),
        ("prefill 非 gemv base=60", prefill_chain(c, 60, skip={"qkv", "o", "gu", "dn"})),
        ("decode 全链 pos=64 · 持续(4 tok/cb)", decode_chain(c, 64), 4),
        ("decode 全链 pos=512 · 持续(4 tok/cb)", decode_chain(c, 512), 4),
        ("prefill 全链 base=60 · 持续(4 chunk/cb)", prefill_chain(c, 60), 4),
    ]
    for row in chains:
        name, ops = row[0], row[1]
        r = row[2] if len(row) > 2 else 1
        s = bench(m, ops, reps=r, samples=samples)
        T[name], M[name] = stats(s)
        te.add(name, f"{len(ops)} dispatches x{r}", "-", s)
    te.show()

    # =====================================================================
    # F. experiments
    # =====================================================================
    tf = Table("F. 对照实验")
    for label, w, K, rows, y, off in (
            ("lm_head 151936x1024", c.w_lm, DIM, VOCAB, c.logits, c.off_lm),
            ("gate_up 6144x1024", c.w_gu, DIM, GU_ROWS, c.gate, c.off_gu)):
        s = bench(m, [op_gemv(w, c.xq, y, K, rows, off, cap=GRID_CAP)],
                  reps=max(4, reps // 2), samples=samples)
        tf.add("gemv_q8_0 capped 512", label, "512", s)
        s = bench(m, [op_gemv(w, c.xq, y, K, rows, off, cap=None)],
                  reps=max(4, reps // 2), samples=samples)
        tf.add("gemv_q8_0 uncapped", label, f"{(rows+7)//8}", s)
    s = bench(m, [op_gemv_x4(c.w_gu, c.bxq, c.bgu, DIM, GU_ROWS, GU_ROWS, c.off_gu, cap=GRID_CAP)],
              reps=reps, samples=samples)
    tf.add("gemv_q8_0_x4 capped 512", "gate_up 6144x1024", "512", s)
    s = bench(m, [op_gemv_x4(c.w_gu, c.bxq, c.bgu, DIM, GU_ROWS, GU_ROWS, c.off_gu, cap=None)],
              reps=reps, samples=samples)
    tf.add("gemv_q8_0_x4 uncapped", "gate_up 6144x1024", f"{(GU_ROWS+7)//8}", s)
    tf.show()

    # =====================================================================
    # G. decomposition and closure
    # =====================================================================
    print("\n### G. 每 token decode 分解（链内实测，µs）")
    gemv_dec = LAYERS * (proj["qkv"] + proj["o"] + proj["gate_up"] + proj["down"]) + proj["lm_head"]
    nongemv_dec = (LAYERS * (T["qk"] + T["attn(pos=64)"] + T["smq"])
                   + 56 * T["rrq"] + T["rq"] + T["argmax"])
    print("| 部分 | 每 dispatch µs | 次数 | 每 token µs | 占比 |")
    print("|---|---:|---:|---:|---:|")
    tot = gemv_dec + nongemv_dec
    for name, per, cnt in (
            ("gemv qkv 4096x1024", proj["qkv"], 28),
            ("gemv o 1024x2048", proj["o"], 28),
            ("gemv gate_up 6144x1024", proj["gate_up"], 28),
            ("gemv down 1024x3072", proj["down"], 28),
            ("gemv lm_head 151936x1024", proj["lm_head"], 1),
            ("qk_norm_rope", T["qk"], 28),
            ("attn_decode_quantize pos=64", T["attn(pos=64)"], 28),
            ("silu_mul_quantize", T["smq"], 28),
            ("residual_rmsnorm_quantize_128", T["rrq"], 56),
            ("rmsnorm_quantize (layer0)", T["rq"], 1),
            ("argmax_f32", T["argmax"], 1)):
        print(f"| {name} | {per:.2f} | {cnt} | {per*cnt:.0f} | {100*per*cnt/tot:.1f}% |")
    print(f"| **合计（逐项）** | | 255 | **{tot:.0f}** | 100% |")
    med_tot = (LAYERS * (M["qk"] + M["attn(pos=64)"] + M["smq"]) + 56 * M["rrq"]
               + M["rq"] + M["argmax"] + 0)
    print(f"\ndecode(min): gemv 链 = {gemv_dec:.0f} us (lm_head 占 gemv {100*proj['lm_head']/gemv_dec:.0f}%)；"
          f"非 gemv = {nongemv_dec:.0f} us")
    print(f"decode(min): 逐项之和 = {tot:.0f} us；实测全链 pos=64 = {T['decode 全链 pos=64']:.0f} us，"
          f"pos=512 = {T['decode 全链 pos=512']:.0f} us；"
          f"gemv-only 链 = {T['decode gemv-only pos=64 (112+lm)']:.0f} us，"
          f"非 gemv 链 = {T['decode 非 gemv pos=64']:.0f} us")
    print(f"decode 交错诊断: gemv 112 交错 = {T['decode gemv 112 交错 (28x4)']:.0f} us "
          f"({T['decode gemv 112 交错 (28x4)']/112:.1f} us/dispatch) vs 逐投影冷链和 "
          f"{28*(proj['qkv']+proj['o']+proj['gate_up']+proj['down']):.0f} us")
    print(f"  [qkv,gu] x28 交错 = {T['decode [qkv,gu] x28 (56 交错)']:.0f} us vs 逐投影和 "
          f"{28*(proj['qkv']+proj['gate_up']):.0f} us; "
          f"[o,dn] x28 交错 = {T['decode [o,dn] x28 (56 交错)']:.0f} us vs 逐投影和 "
          f"{28*(proj['o']+proj['down']):.0f} us")
    print(f"decode(min): 闭合差 = {T['decode 全链 pos=64']-tot:+.0f} us "
          f"({100*(T['decode 全链 pos=64']-tot)/tot:+.1f}%)；"
          f"纯 dispatch+barrier 估算 = 254 x {T['disp']:.2f} = {254*T['disp']:.0f} us")
    print(f"decode(min): 持续时钟全链 (4 tok/cb) = {T['decode 全链 pos=64 · 持续(4 tok/cb)']:.0f} us/token "
          f"vs 逐项(持续) {tot:.0f} us -> 闭合差 "
          f"{T['decode 全链 pos=64 · 持续(4 tok/cb)']-tot:+.0f} us "
          f"({100*(T['decode 全链 pos=64 · 持续(4 tok/cb)']-tot)/tot:+.1f}%)")
    print(f"decode(median): 全链 = {M['decode 全链 pos=64']:.0f} us, gemv-only = "
          f"{M['decode gemv-only pos=64 (112+lm)']:.0f} us, 非 gemv 链 = {M['decode 非 gemv pos=64']:.0f} us "
          f"(机器共享时中位数被抢占拉高，以 min 为准)")

    print("\n### H. 每 4-token prefill chunk 分解（链内实测，µs）")
    x4_dec = LAYERS * (bproj["qkv"] + bproj["o"] + bproj["gate_up"] + bproj["down"])
    q4_dec = LAYERS * (bproj["q4_qkv"] + bproj["q4_o"] + bproj["q4_gate_up"] + bproj["q4_down"])
    other_pre = (LAYERS * (T["qk_b"] + T["attnb(pos=60)"] + T["smq_b"])
                 + 55 * T["rrq_rows"] + T["rqb"] + T["vec_add_b"])
    print("| 部分 | 每 dispatch µs | 次数 | 每 chunk µs | 占比 |")
    print("|---|---:|---:|---:|---:|")
    tot_p = x4_dec + other_pre
    for name, per, cnt in (
            ("gemv_x4 qkv 4096x1024", bproj["qkv"], 28),
            ("gemv_x4 o 1024x2048", bproj["o"], 28),
            ("gemv_x4 gate_up 6144x1024", bproj["gate_up"], 28),
            ("gemv_x4 down 1024x3072", bproj["down"], 28),
            ("qk_norm_rope_batch", T["qk_b"], 28),
            ("attn_decode_quantize_batch base=60", T["attnb(pos=60)"], 28),
            ("silu_mul_quantize_batch", T["smq_b"], 28),
            ("residual_rmsnorm_quantize_rows", T["rrq_rows"], 55),
            ("rmsnorm_quantize_rows (layer0)", T["rqb"], 1),
            ("vec_add (4*dim, last layer)", T["vec_add_b"], 1)):
        print(f"| {name} | {per:.2f} | {cnt} | {per*cnt:.0f} | {100*per*cnt/tot_p:.1f}% |")
    print(f"| **合计（逐项）** | | 253 | **{tot_p:.0f}** | 100% |")
    print(f"\nprefill(min): gemv_x4 链 = {x4_dec:.0f} us ({x4_dec/4:.0f} us/tok)；"
          f"其余 = {other_pre:.0f} us")
    print(f"prefill(min): 逐项之和 = {tot_p:.0f} us；实测全链 base=60 = {T['prefill 全链 base=60']:.0f} us，"
          f"base=252 = {T['prefill 全链 base=252']:.0f} us；"
          f"gemv_x4 链(112 交错) = {T['prefill gemv_x4 112 交错 (28x4)']:.0f} us，"
          f"非 gemv 链 = {T['prefill 非 gemv base=60']:.0f} us")
    print(f"prefill(min): 闭合差 = {T['prefill 全链 base=60']-tot_p:+.0f} us "
          f"({100*(T['prefill 全链 base=60']-tot_p)/tot_p:+.1f}%)；"
          f"纯 dispatch+barrier 估算 = 253 x {T['disp']:.2f} = {253*T['disp']:.0f} us")
    print(f"prefill(min): 持续时钟全链 (4 chunk/cb) = "
          f"{T['prefill 全链 base=60 · 持续(4 chunk/cb)']:.0f} us/chunk "
          f"({T['prefill 全链 base=60 · 持续(4 chunk/cb)']/4:.0f} us/tok) "
          f"vs 逐项(持续) {tot_p:.0f} us -> 闭合差 "
          f"{T['prefill 全链 base=60 · 持续(4 chunk/cb)']-tot_p:+.0f} us "
          f"({100*(T['prefill 全链 base=60 · 持续(4 chunk/cb)']-tot_p)/tot_p:+.1f}%)")
    print(f"prefill(min): per-token = chunk/4 = {T['prefill 全链 base=60']/4:.0f} us "
          f"(384-token prompt = 96 chunks = {96*T['prefill 全链 base=60']/1e6:.2f} s)")
    print(f"prefill(median): 全链 base=60 = {M['prefill 全链 base=60']:.0f} us, "
          f"base=252 = {M['prefill 全链 base=252']:.0f} us")
    print(f"\nQ4_0 x4 gemv 链 = {q4_dec:.0f} us/chunk vs Q8_0 x4 = {x4_dec:.0f} us/chunk "
          f"({100*(q4_dec/x4_dec-1):+.1f}%)")
    print(f"decode 非 gemv 实测链 = {T['decode 非 gemv pos=64']:.0f} us vs 逐项 {nongemv_dec:.0f} us")


if __name__ == "__main__":
    main()
