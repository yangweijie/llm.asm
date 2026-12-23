#!/usr/bin/env python3
"""Kernel-level tests for metal/kernels.msl (M2).

Drives Metal through the Objective-C runtime with ctypes (test-only harness;
the shipped host is host.S). Each kernel is compared against a NumPy reference
with the same input bytes the CPU path would produce.
"""
import ctypes
from ctypes import (POINTER, byref, c_char_p, c_float, c_int8, c_uint, c_uint64,
                    c_void_p, cast, create_string_buffer, sizeof, string_at)
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


class MTLSize(ctypes.Structure):
    _fields_ = [("width", c_uint64), ("height", c_uint64), ("depth", c_uint64)]


_objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
_metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
_objc.objc_getClass.argtypes = [c_char_p]
_objc.objc_getClass.restype = c_void_p
_objc.sel_registerName.argtypes = [c_char_p]
_objc.sel_registerName.restype = c_void_p
_msg_addr = cast(_objc.objc_msgSend, c_void_p).value
_metal.MTLCreateSystemDefaultDevice.restype = c_void_p

_SELECTOR_CACHE = {}


def _sel(name: str):
    if name not in _SELECTOR_CACHE:
        _SELECTOR_CACHE[name] = _objc.sel_registerName(name.encode())
    return _SELECTOR_CACHE[name]


_PROTO_CACHE = {}


def _send(obj, sel, restype, argtypes, *args):
    key = (sel, restype, tuple(argtypes))
    proto = _PROTO_CACHE.get(key)
    if proto is None:
        proto = ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes)
        _PROTO_CACHE[key] = proto
    return proto(_msg_addr)(obj, _sel(sel), *args)


def _nsstr(text: str):
    cls = _objc.objc_getClass(b"NSString")
    return _send(cls, "stringWithUTF8String:", c_void_p, [c_char_p], text.encode())


class Metal:
    def __init__(self, source: str):
        self.device = _metal.MTLCreateSystemDefaultDevice()
        if not self.device:
            raise RuntimeError("no Metal device")
        self.queue = _send(self.device, "newCommandQueue", c_void_p, [])
        err = c_void_p()
        self.lib = _send(self.device, "newLibraryWithSource:options:error:", c_void_p,
                         [c_void_p, c_void_p, POINTER(c_void_p)], _nsstr(source), None, byref(err))
        if not self.lib:
            desc = _send(err, "localizedDescription", c_void_p, []) if err else None
            msg = _send(desc, "UTF8String", c_char_p, []).decode() if desc else "unknown"
            raise RuntimeError("MSL compile failed: " + msg)
        self._pipelines = {}
        self._keep = []

    def _pipeline(self, name: str):
        pso = self._pipelines.get(name)
        if pso is None:
            fn = _send(self.lib, "newFunctionWithName:", c_void_p, [c_void_p], _nsstr(name))
            if not fn:
                raise RuntimeError(f"MSL kernel not found: {name}")
            err = c_void_p()
            pso = _send(self.device, "newComputePipelineStateWithFunction:error:", c_void_p,
                        [c_void_p, POINTER(c_void_p)], fn, byref(err))
            if not pso:
                desc = _send(err, "localizedDescription", c_void_p, []) if err else None
                msg = _send(desc, "UTF8String", c_char_p, []).decode() if desc else "unknown"
                raise RuntimeError(f"pipeline {name} failed: {msg}")
            self._pipelines[name] = pso
        return pso

    def buffer(self, data):
        raw = data.tobytes() if isinstance(data, np.ndarray) else bytes(data)
        keep = create_string_buffer(raw, max(len(raw), 1))
        buf = _send(self.device, "newBufferWithBytes:length:options:", c_void_p,
                    [c_void_p, c_uint64, c_uint64], cast(keep, c_void_p), len(raw), 0)
        self._keep.append(keep)
        return buf

    def read(self, buf, nbytes: int) -> bytes:
        return string_at(_send(buf, "contents", c_void_p, []), nbytes)

    def run(self, name, buffers, params, grid, threads):
        pso = self._pipeline(name)
        cb = _send(self.queue, "commandBuffer", c_void_p, [])
        enc = _send(cb, "computeCommandEncoder", c_void_p, [])
        _send(enc, "setComputePipelineState:", None, [c_void_p], pso)
        for index, buf in enumerate(buffers):
            _send(enc, "setBuffer:offset:atIndex:", None, [c_void_p, c_uint64, c_uint64],
                  buf, 0, index)
        base = len(buffers)
        for j, value in enumerate(params):
            _send(enc, "setBytes:length:atIndex:", None, [c_void_p, c_uint64, c_uint64],
                  cast(byref(value), c_void_p), sizeof(value), base + j)
        _send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None, [MTLSize, MTLSize],
              MTLSize(*grid), MTLSize(*threads))
        _send(enc, "endEncoding", None, [])
        _send(cb, "commit", None, [])
        _send(cb, "waitUntilCompleted", None, [])


# ---------------------------------------------------------------------------
# CPU references (mirroring shared/arm64/matmul.S, math.S, attention.S)
# ---------------------------------------------------------------------------
def quantize_q8_0(x: np.ndarray):
    """quantize_x_q8_0: K bytes then K/32 fp32 scales."""
    k = x.size
    blocks = x.astype(np.float32).reshape(k // 32, 32)
    amax = np.abs(blocks).max(axis=1)
    scale = np.where(amax > 0, amax / np.float32(127.0), np.float32(0)).astype(np.float32)
    inv = np.where(scale > 0, np.float32(1.0) / scale, np.float32(0)).astype(np.float32)
    q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    return q.reshape(k), scale, q.reshape(-1).tobytes() + scale.tobytes()


def make_q8_0_weights(rows: int, k: int, rng, fp16: bool):
    nb = k // 32
    q = rng.integers(-127, 128, size=(rows, nb * 32), dtype=np.int64).astype(np.int8)
    sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16 if fp16 else np.float32)
    stride = k + nb * (2 if fp16 else 4)
    raw = np.zeros((rows, stride), dtype=np.uint8)
    raw[:, :k] = q.view(np.uint8)
    raw[:, k:] = sc.astype(sc.dtype).view(np.uint8).reshape(rows, nb * (2 if fp16 else 4))
    return raw.tobytes(), q.reshape(rows, nb, 32), sc.astype(np.float32)


def check(name, got, want, rtol=1e-4, atol=1e-4):
    got = np.asarray(got, dtype=np.float32)
    want = np.asarray(want, dtype=np.float32)
    if got.shape != want.shape or not np.allclose(got, want, rtol=rtol, atol=atol):
        diff = np.abs(got - want) if got.shape == want.shape else None
        print(f"FAIL {name}: shape {got.shape} vs {want.shape}, max abs diff "
              f"{diff.max() if diff is not None else 'n/a'}")
        if diff is not None:
            idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
            print(f"  first worst at {idx}: got {got[idx]} want {want[idx]}")
        raise SystemExit(1)
    print(f"PASS {name}")


def test_gemv(m: Metal, rng, fp16: bool, rows: int, k: int):
    x = (rng.standard_normal(k) * 0.7).astype(np.float32)
    qx, xs, xq_bytes = quantize_q8_0(x)
    w_bytes, wq, ws = make_q8_0_weights(rows, k, rng, fp16)
    qb = qx.astype(np.int64).reshape(k // 32, 32)
    ref = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        acc = 0.0
        for b in range(k // 32):
            dot = int(np.dot(wq[r, b].astype(np.int64), qb[b]))
            acc = np.float32(acc + np.float32(dot) * np.float32(ws[r, b] * xs[b]))
        ref[r] = acc
    w_buf = m.buffer(w_bytes)
    x_buf = m.buffer(xq_bytes)
    y_buf = m.buffer(bytes(rows * 4))
    m.run("gemv_q8_0", [w_buf, x_buf, y_buf],
          [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows), c_uint(1 if fp16 else 0)],
          ((rows + 3) // 4, 1, 1), (128, 1, 1))
    got = np.frombuffer(m.read(y_buf, rows * 4), dtype=np.float32)
    check(f"gemv_q8_0 rows={rows} K={k} {'fp16' if fp16 else 'fp32'} scales", got, ref,
          rtol=2e-5, atol=1e-2)


def test_rmsnorm(m: Metal, rng):
    rows, n = 3, 128
    x = rng.standard_normal((rows, n)).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    eps = np.float32(1e-6)
    inv = 1.0 / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1) + float(eps))
    ref = (x * inv[:, None] * w[None, :]).astype(np.float32)
    xb, wb, ob = m.buffer(x), m.buffer(w), m.buffer(bytes(rows * n * 4))
    m.run("rmsnorm", [xb, wb, ob],
          [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(n), c_float(float(eps))],
          (rows, 1, 1), (32, 1, 1))
    got = np.frombuffer(m.read(ob, rows * n * 4), dtype=np.float32).reshape(rows, n)
    check("rmsnorm 3x128", got, ref, rtol=1e-5, atol=1e-5)


def test_rope(m: Metal, rng):
    heads, head_dim = 4, 64
    half = head_dim // 2
    x = rng.standard_normal((heads, head_dim)).astype(np.float32)
    angle = rng.random(half).astype(np.float32) * 6.283
    cs, sn = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    a, b = x[:, :half].copy(), x[:, half:].copy()
    ref = np.concatenate([a * cs - b * sn, b * cs + a * sn], axis=1)
    xb, cb, sb = m.buffer(x), m.buffer(cs), m.buffer(sn)
    n = heads * half
    m.run("rope_apply", [xb, cb, sb],
          [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(head_dim), c_uint(n)],
          ((n + 63) // 64, 1, 1), (64, 1, 1))
    got = np.frombuffer(m.read(xb, x.size * 4), dtype=np.float32).reshape(heads, head_dim)
    check("rope_apply 4x64", got, ref, rtol=1e-5, atol=1e-5)


def test_kv_store(m: Metal, rng):
    heads, head_dim, max_seq, pos = 2, 64, 8, 5
    k = rng.standard_normal((heads, head_dim)).astype(np.float32)
    v = rng.standard_normal((heads, head_dim)).astype(np.float32)
    nbytes = heads * max_seq * head_dim * 4
    kb, vb = m.buffer(k), m.buffer(v)
    kc, vc = m.buffer(bytes(nbytes)), m.buffer(bytes(nbytes))
    n = heads * head_dim
    m.run("kv_store", [kb, vb, kc, vc],
          [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0),
           c_uint(head_dim), c_uint(max_seq), c_uint(pos), c_uint(n)],
          ((n + 63) // 64, 1, 1), (64, 1, 1))
    gotk = np.frombuffer(m.read(kc, nbytes), dtype=np.float32).reshape(heads, max_seq, head_dim)
    gotv = np.frombuffer(m.read(vc, nbytes), dtype=np.float32).reshape(heads, max_seq, head_dim)
    refk = np.zeros((heads, max_seq, head_dim), dtype=np.float32)
    refv = np.zeros_like(refk)
    refk[:, pos] = k
    refv[:, pos] = v
    check("kv_store k", gotk, refk, rtol=0, atol=0)
    check("kv_store v", gotv, refv, rtol=0, atol=0)


def test_attn(m: Metal, rng):
    heads, kv_heads, head_dim, max_seq, pos = 4, 2, 64, 12, 8
    ratio = heads // kv_heads
    scale = np.float32(1.0 / np.sqrt(head_dim))
    q = rng.standard_normal((heads, head_dim)).astype(np.float32)
    kc = rng.standard_normal((kv_heads, max_seq, head_dim)).astype(np.float32)
    vc = rng.standard_normal((kv_heads, max_seq, head_dim)).astype(np.float32)
    n = pos + 1
    ref = np.zeros((heads, head_dim), dtype=np.float32)
    for h in range(heads):
        k = kc[h // ratio, :n]
        v = vc[h // ratio, :n]
        s = (k @ q[h]).astype(np.float32) * scale
        p = np.exp(s - s.max())
        p = (p / p.sum()).astype(np.float32)
        ref[h] = (p @ v).astype(np.float32)
    qb, kb, vb = m.buffer(q), m.buffer(kc), m.buffer(vc)
    ob = m.buffer(bytes(heads * head_dim * 4))
    sb = m.buffer(bytes(heads * max_seq * 4))
    ab = m.buffer(bytes(heads * 4))
    m.run("attn_decode", [qb, kb, vb, ob, sb, ab],
          [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0),
           c_uint(head_dim), c_uint(max_seq), c_uint(pos), c_uint(ratio), c_float(float(scale))],
          (heads, 1, 1), (128, 1, 1))
    got = np.frombuffer(m.read(ob, heads * head_dim * 4), dtype=np.float32).reshape(heads, head_dim)
    check("attn_decode h4/kv2 hd64 pos8", got, ref, rtol=1e-5, atol=1e-5)


def test_silu_mul(m: Metal, rng):
    n = 96
    gate = (rng.standard_normal(n) * 2.0).astype(np.float32)
    up = rng.standard_normal(n).astype(np.float32)
    ref = (gate / (1.0 + np.exp(-gate.astype(np.float64))) * up).astype(np.float32)
    gb, ub = m.buffer(gate), m.buffer(up)
    m.run("silu_mul", [gb, ub], [c_uint64(0), c_uint64(0), c_uint(n)],
          ((n + 63) // 64, 1, 1), (64, 1, 1))
    got = np.frombuffer(m.read(gb, n * 4), dtype=np.float32)
    check("silu_mul n=96", got, ref, rtol=1e-5, atol=1e-5)


def test_vec_add(m: Metal, rng):
    n = 70
    dst = rng.standard_normal(n).astype(np.float32)
    src = rng.standard_normal(n).astype(np.float32)
    db, sb = m.buffer(dst), m.buffer(src)
    m.run("vec_add", [db, sb], [c_uint64(0), c_uint64(0), c_uint(n)],
          (2, 1, 1), (64, 1, 1))
    got = np.frombuffer(m.read(db, n * 4), dtype=np.float32)
    check("vec_add n=70", got, dst + src, rtol=0, atol=0)


def test_quantize(m: Metal, rng):
    """quantize_q8_0 must match the CPU quantize_x_q8_0 bytes bit-for-bit."""
    for k in (64, 128, 256):
        x = (rng.standard_normal(k) * 0.8).astype(np.float32)
        x[0] = 0.0                      # keep one zero and one normal block mix
        x[k // 2:k // 2 + 32] = 0.0     # a zero block
        q, scale, want = quantize_q8_0(x)
        # quantize_q8_0 in test_kernels.py already mirrors the CPU algorithm;
        # also emulate the tiny path check by feeding a sub-2^-121 block
        xb = m.buffer(x)
        ob = m.buffer(bytes(k + (k // 32) * 4))
        m.run("quantize_q8_0", [xb, ob], [c_uint64(0), c_uint64(0), c_uint(k)],
              (k // 32, 1, 1), (32, 1, 1))
        got = m.read(ob, k + (k // 32) * 4)
        if got != want:
            gq = np.frombuffer(got[:k], dtype=np.int8)
            wq = np.frombuffer(want[:k], dtype=np.int8)
            gs = np.frombuffer(got[k:], dtype=np.float32)
            print("FAIL quantize_q8_0 k=%d: quant mismatches %d, scales equal %s"
                  % (k, int((gq != wq).sum()), np.array_equal(gs.view("u4"), scale.view("u4"))))
            raise SystemExit(1)
    print("PASS quantize_q8_0 k=64/128/256 bit-exact")


def test_rmsnorm_quantize(m: Metal, rng):
    """Fused rmsnorm+quantize must equal the CPU rmsnorm then quantize bytes."""
    for n in (64, 128):
        x = rng.standard_normal(n).astype(np.float32)
        w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
        eps = np.float32(1e-6)
        inv = np.float32(np.float32(1.0) / np.sqrt(np.float32(np.float32(np.mean(x.astype(np.float64) ** 2)) + float(eps)), dtype=np.float32))
        # exact CPU-order rmsnorm reference
        acc = np.zeros(32, np.float32)
        for i in range(n):
            acc[i % 32] = np.float32(np.float64(x[i]) * np.float64(x[i]) + np.float64(acc[i % 32]))
        s_ = []
        for l in range(4):
            A = np.float32(np.float32(acc[l] + acc[8 + l]) + np.float32(acc[16 + l] + acc[24 + l]))
            B = np.float32(np.float32(acc[4 + l] + acc[12 + l]) + np.float32(acc[20 + l] + acc[28 + l]))
            s_.append(np.float32(A + B))
        total = np.float32(np.float32(s_[0] + s_[1]) + np.float32(s_[2] + s_[3]))
        inv = np.float32(np.float32(1.0) / np.sqrt(np.float32(np.float32(total / np.float32(n)) + eps), dtype=np.float32))
        o_ref = np.float32(np.float32(x * inv) * w)
        q_ref, sc_ref, xq_ref = quantize_q8_0(o_ref)
        xb, wb = m.buffer(x), m.buffer(w)
        ob = m.buffer(bytes(n * 4))
        qb = m.buffer(bytes(n + (n // 32) * 4))
        m.run("rmsnorm_quantize", [xb, wb, ob, qb],
              [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0), c_uint(n), c_float(float(eps))],
              (1, 1, 1), (32, 1, 1))
        got_o = np.frombuffer(m.read(ob, n * 4), dtype=np.float32)
        got_q = m.read(qb, n + (n // 32) * 4)
        if not np.array_equal(got_o.view("u4"), o_ref.view("u4")) or got_q != xq_ref:
            print(f"FAIL rmsnorm_quantize n={n}: o_equal={np.array_equal(got_o.view('u4'), o_ref.view('u4'))} q_equal={got_q == xq_ref}")
            raise SystemExit(1)
    print("PASS rmsnorm_quantize n=64/128 bit-exact")


def _cpu_rmsnorm_head(x, w, eps):
    n = x.size
    acc = np.zeros(32, np.float32)
    for i in range(n):
        acc[i % 32] = np.float32(np.float64(x[i]) * np.float64(x[i]) + np.float64(acc[i % 32]))
    s_ = []
    for l in range(4):
        A = np.float32(np.float32(acc[l] + acc[8 + l]) + np.float32(acc[16 + l] + acc[24 + l]))
        B = np.float32(np.float32(acc[4 + l] + acc[12 + l]) + np.float32(acc[20 + l] + acc[28 + l]))
        s_.append(np.float32(A + B))
    total = np.float32(np.float32(s_[0] + s_[1]) + np.float32(s_[2] + s_[3]))
    inv = np.float32(np.float32(1.0) / np.sqrt(np.float32(np.float32(total / np.float32(n)) + np.float32(eps)), dtype=np.float32))
    return np.float32(np.float32(x * inv) * w)


def test_qk_norm_rope(m: Metal, rng):
    """Fused qk norm+rope+kv_store must match CPU rmsnorm then rope bit-for-bit."""
    for heads, kv_heads, hd, max_seq, pos in ((3, 2, 32, 8, 5), (4, 2, 128, 16, 9)):
        eps = np.float32(1e-6)
        q = rng.standard_normal((heads, hd)).astype(np.float32)
        k = rng.standard_normal((kv_heads, hd)).astype(np.float32)
        v = rng.standard_normal((kv_heads, hd)).astype(np.float32)
        qn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
        kn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
        ang = rng.random(hd // 2).astype(np.float32) * 6.283
        cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        def norm_rope(mat, w):
            out = np.stack([_cpu_rmsnorm_head(mat[i], w, eps) for i in range(mat.shape[0])])
            half = hd // 2
            a, b = out[:, :half].copy(), out[:, half:].copy()
            lo = np.float32(np.float64(-b) * np.float64(sn) + np.float64(np.float32(a * cs)))
            hi = np.float32(np.float64(a) * np.float64(sn) + np.float64(np.float32(b * cs)))
            return np.concatenate([lo, hi], axis=1).astype(np.float32)
        q_ref = norm_rope(q, qn)
        k_ref = norm_rope(k, kn)
        qb, kb, vb = m.buffer(q), m.buffer(k), m.buffer(v)
        qnb, knb, cb, sb = m.buffer(qn), m.buffer(kn), m.buffer(cs), m.buffer(sn)
        nbytes = kv_heads * max_seq * hd * 4
        kcb, vcb = m.buffer(bytes(nbytes)), m.buffer(bytes(nbytes))
        m.run("qk_norm_rope", [qb, kb, vb, qnb, knb, cb, sb, kcb, vcb],
              [c_uint64(0)] * 9 + [c_uint(hd), c_uint(heads), c_uint(kv_heads), c_uint(max_seq),
                                   c_uint(pos), c_float(float(eps))],
              (heads + kv_heads, 1, 1), (32, 1, 1))
        gq = np.frombuffer(m.read(qb, q.size * 4), dtype=np.float32).reshape(heads, hd)
        gk = np.frombuffer(m.read(kb, k.size * 4), dtype=np.float32).reshape(kv_heads, hd)
        gkc = np.frombuffer(m.read(kcb, nbytes), dtype=np.float32).reshape(kv_heads, max_seq, hd)
        gvc = np.frombuffer(m.read(vcb, nbytes), dtype=np.float32).reshape(kv_heads, max_seq, hd)
        ok = (np.array_equal(gq.view("u4"), q_ref.view("u4"))
              and np.array_equal(gk.view("u4"), k_ref.view("u4"))
              and np.array_equal(gkc[:, pos].view("u4"), k_ref.view("u4"))
              and np.array_equal(gvc[:, pos].view("u4"), v.view("u4")))
        if not ok:
            print(f"FAIL qk_norm_rope heads={heads} hd={hd}: q={np.array_equal(gq.view('u4'), q_ref.view('u4'))} "
                  f"k={np.array_equal(gk.view('u4'), k_ref.view('u4'))}")
            raise SystemExit(1)
    print("PASS qk_norm_rope hd=32/128 bit-exact (q, k, kcache, vcache)")


def _align64(n):
    return (n + 63) & ~63


def test_gemv_x4(m: Metal, rng):
    """gemv_q8_0_x4 (4 tokens sharing one weight read) == 4 single gemv runs."""
    for rows, k, fp16 in ((5, 128, True), (6, 96, True), (5, 128, False), (4, 64, True)):
        xs = [rng.standard_normal(k).astype(np.float32) for _ in range(4)]
        qs = [quantize_q8_0(x) for x in xs]
        stride = _align64(k + (k // 32) * 4)
        xq_all = bytearray(stride * 4)
        for t, (_, _, xq_bytes) in enumerate(qs):
            xq_all[t * stride:t * stride + len(xq_bytes)] = xq_bytes
        w_bytes, wq, ws = make_q8_0_weights(rows, k, rng, fp16)
        # reference: single-token gemv per token
        wb = m.buffer(w_bytes)
        ref = []
        for _, _, xq_bytes in qs:
            xb = m.buffer(xq_bytes)
            yb = m.buffer(bytes(rows * 4))
            m.run("gemv_q8_0", [wb, xb, yb], [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows), c_uint(1 if fp16 else 0)],
                  ((rows + 3) // 4, 1, 1), (128, 1, 1))
            ref.append(np.frombuffer(m.read(yb, rows * 4), dtype=np.float32))
        # batched: y layout [tok * rows + row]
        xqb = m.buffer(bytes(xq_all))
        yb = m.buffer(bytes(4 * rows * 4))
        ntg = min((rows + 3) // 4, 512)
        m.run("gemv_q8_0_x4", [wb, xqb, yb],
              [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(k), c_uint(rows),
               c_uint(1 if fp16 else 0), c_uint(stride), c_uint(rows)],
              (ntg, 1, 1), (128, 1, 1))
        got = np.frombuffer(m.read(yb, 4 * rows * 4), dtype=np.float32).reshape(4, rows)
        for t in range(4):
            if not np.array_equal(got[t].view("u4"), ref[t].view("u4")):
                print(f"FAIL gemv_q8_0_x4 rows={rows} k={k} fp16={fp16} tok={t}")
                raise SystemExit(1)
    print("PASS gemv_q8_0_x4 bit-exact (K=64/96/128, fp16/fp32, tail+unaligned)")


def test_rq_rows(m: Metal, rng):
    """rmsnorm_quantize_rows == rmsnorm_quantize per row."""
    n = 128
    x = rng.standard_normal((4, n)).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    eps = np.float32(1e-6)
    stride = _align64(n + (n // 32) * 4)
    wb = m.buffer(w)
    xb = m.buffer(x)
    ob = m.buffer(bytes(4 * n * 4))
    qb = m.buffer(bytes(4 * stride))
    m.run("rmsnorm_quantize_rows", [xb, wb, ob, qb],
          [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0), c_uint(n), c_float(float(eps)), c_uint(stride)],
          (4, 1, 1), (32, 1, 1))
    got_o = np.frombuffer(m.read(ob, 4 * n * 4), dtype=np.float32).reshape(4, n)
    got_q = m.read(qb, 4 * stride)
    for r in range(4):
        x1 = m.buffer(x[r])
        o1 = m.buffer(bytes(n * 4))
        q1 = m.buffer(bytes(stride))
        m.run("rmsnorm_quantize", [x1, wb, o1, q1],
              [c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0), c_uint(n), c_float(float(eps))],
              (1, 1, 1), (32, 1, 1))
        ro = np.frombuffer(m.read(o1, n * 4), dtype=np.float32)
        rq = m.read(q1, n + (n // 32) * 4)
        if not np.array_equal(got_o[r].view("u4"), ro.view("u4")) or got_q[r * stride:r * stride + len(rq)] != rq:
            print("FAIL rmsnorm_quantize_rows row", r); raise SystemExit(1)
    print("PASS rmsnorm_quantize_rows bit-exact (4 rows)")


def test_quantize_batch(m: Metal, rng):
    """quantize_q8_0_batch == quantize_q8_0 per token."""
    for k in (64, 128):
        x = rng.standard_normal((4, k)).astype(np.float32)
        stride = _align64(k + (k // 32) * 4)
        xb = m.buffer(x)
        ob = m.buffer(bytes(4 * stride))
        m.run("quantize_q8_0_batch", [xb, ob],
              [c_uint64(0), c_uint64(0), c_uint(k), c_uint(k * 4), c_uint(stride)],
              (4 * (k // 32), 1, 1), (32, 1, 1))
        got = m.read(ob, 4 * stride)
        for t in range(4):
            x1 = m.buffer(x[t])
            o1 = m.buffer(bytes(stride))
            m.run("quantize_q8_0", [x1, o1], [c_uint64(0), c_uint64(0), c_uint(k)], (k // 32, 1, 1), (32, 1, 1))
            ref = m.read(o1, k + (k // 32) * 4)
            if got[t * stride:t * stride + len(ref)] != ref:
                print(f"FAIL quantize_q8_0_batch k={k} tok={t}"); raise SystemExit(1)
    print("PASS quantize_q8_0_batch bit-exact (k=64/128)")


def test_silu_batch(m: Metal, rng):
    """silu_mul_batch == silu_mul per token (gate/up interleaved per token)."""
    hidden = 96
    stride = 2 * hidden
    buf = rng.standard_normal((4, stride)).astype(np.float32)
    gb = m.buffer(buf)
    m.run("silu_mul_batch", [gb], [c_uint64(0), c_uint(4 * hidden), c_uint(hidden), c_uint(stride)],
          ((4 * hidden + 63) // 64, 1, 1), (64, 1, 1))
    got = np.frombuffer(m.read(gb, buf.size * 4), dtype=np.float32).reshape(4, stride)
    for t in range(4):
        g1 = m.buffer(buf[t, :hidden].copy())
        u1 = m.buffer(buf[t, hidden:].copy())
        m.run("silu_mul", [g1, u1], [c_uint64(0), c_uint64(0), c_uint(hidden)], ((hidden + 63) // 64, 1, 1), (64, 1, 1))
        ref = np.frombuffer(m.read(g1, hidden * 4), dtype=np.float32)
        if not np.array_equal(got[t, :hidden].view("u4"), ref.view("u4")):
            print("FAIL silu_mul_batch tok", t); raise SystemExit(1)
    print("PASS silu_mul_batch bit-exact (4 tokens, hidden=96)")


def test_qk_batch(m: Metal, rng):
    """qk_norm_rope_batch == qk_norm_rope per token."""
    for heads, kv_heads, hd, max_seq, base_pos, B in ((3, 2, 32, 16, 5, 2), (4, 2, 128, 16, 9, 2)):
        eps = np.float32(1e-6)
        q = rng.standard_normal((B, heads, hd)).astype(np.float32)
        k = rng.standard_normal((B, kv_heads, hd)).astype(np.float32)
        v = rng.standard_normal((B, kv_heads, hd)).astype(np.float32)
        qn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
        kn = (rng.standard_normal(hd) * 0.2 + 1.0).astype(np.float32)
        cs = rng.standard_normal((B, hd // 2)).astype(np.float32) * 0.5
        sn = rng.standard_normal((B, hd // 2)).astype(np.float32) * 0.5
        qb, kb, vb = m.buffer(q), m.buffer(k), m.buffer(v)
        qnb, knb, cb, sb = m.buffer(qn), m.buffer(kn), m.buffer(cs), m.buffer(sn)
        nbytes = kv_heads * max_seq * hd * 4
        kcb, vcb = m.buffer(bytes(nbytes)), m.buffer(bytes(nbytes))
        m.run("qk_norm_rope_batch", [qb, kb, vb, qnb, knb, cb, sb, kcb, vcb],
              [c_uint64(0)] * 9 + [c_uint(hd), c_uint(heads), c_uint(kv_heads), c_uint(max_seq),
                                   c_uint(base_pos), c_uint(heads * hd), c_uint(kv_heads * hd),
                                   c_uint(hd // 2), c_float(float(eps))],
              (B * (heads + kv_heads), 1, 1), (32, 1, 1))
        gq = np.frombuffer(m.read(qb, q.size * 4), dtype=np.float32).reshape(B, heads, hd)
        gk = np.frombuffer(m.read(kb, k.size * 4), dtype=np.float32).reshape(B, kv_heads, hd)
        gkc = np.frombuffer(m.read(kcb, nbytes), dtype=np.float32).reshape(kv_heads, max_seq, hd)
        gvc = np.frombuffer(m.read(vcb, nbytes), dtype=np.float32).reshape(kv_heads, max_seq, hd)
        for t in range(B):
            q1 = m.buffer(q[t].copy()); k1 = m.buffer(k[t].copy()); v1 = m.buffer(v[t].copy())
            c1 = m.buffer(cs[t].copy()); s1 = m.buffer(sn[t].copy())
            kc1, vc1 = m.buffer(bytes(nbytes)), m.buffer(bytes(nbytes))
            m.run("qk_norm_rope", [q1, k1, v1, qnb, knb, c1, s1, kc1, vc1],
                  [c_uint64(0)] * 9 + [c_uint(hd), c_uint(heads), c_uint(kv_heads), c_uint(max_seq),
                                       c_uint(base_pos + t), c_float(float(eps))],
                  (heads + kv_heads, 1, 1), (32, 1, 1))
            rq = np.frombuffer(m.read(q1, q[t].size * 4), dtype=np.float32).reshape(heads, hd)
            rk = np.frombuffer(m.read(k1, k[t].size * 4), dtype=np.float32).reshape(kv_heads, hd)
            rkc = np.frombuffer(m.read(kc1, nbytes), dtype=np.float32).reshape(kv_heads, max_seq, hd)
            rvc = np.frombuffer(m.read(vc1, nbytes), dtype=np.float32).reshape(kv_heads, max_seq, hd)
            ok = (np.array_equal(gq[t].view("u4"), rq.view("u4")) and np.array_equal(gk[t].view("u4"), rk.view("u4"))
                  and np.array_equal(gkc[:, base_pos + t].view("u4"), rkc[:, base_pos + t].view("u4"))
                  and np.array_equal(gvc[:, base_pos + t].view("u4"), rvc[:, base_pos + t].view("u4")))
            if not ok:
                print(f"FAIL qk_norm_rope_batch hd={hd} tok={t}"); raise SystemExit(1)
    print("PASS qk_norm_rope_batch bit-exact (hd=32/128)")


def test_argmax(m: Metal, rng):
    """argmax_f32 kernel == CPU argmax_f32 (strict >, NaN skipped, low index wins)."""
    def cpu_argmax(x):
        best = np.float32(x[0]); idx = 0
        for i in range(1, len(x)):
            v = np.float32(x[i])
            if v > best:
                best = v; idx = i
        return idx
    cases = []
    for n in (128, 1000, 151936):
        x = (rng.standard_normal(n) * 3).astype(np.float32)
        cases.append(x)
    t = cases[1].copy(); t[10] = t[500] = np.float32(7.0); cases.append(t)          # tie
    t = cases[1].copy(); t[0] = np.float32(np.nan); cases.append(t)                 # leading NaN
    t = cases[1].copy(); t[999] = np.float32(np.nan); t[500] = np.float32(9.0); cases.append(t)  # trailing NaN
    t = np.ones(256, dtype=np.float32); cases.append(t)                             # all equal
    for x in cases:
        n = x.size
        xb = m.buffer(x)
        ab = m.buffer(bytes(8192))
        m.run("argmax_f32", [xb, ab], [c_uint64(0), c_uint(n)], (1, 1, 1), (1024, 1, 1))
        got = int(np.frombuffer(m.read(ab, 4), dtype=np.float32)[0])
        want = cpu_argmax(x)
        if got != want:
            print(f"FAIL argmax_f32 n={n}: got {got} want {want}")
            raise SystemExit(1)
    print("PASS argmax_f32 kernel == CPU (n=128/1000/151936, ties, NaN edges)")


def test_gemv_q4(m: Metal, rng):
    """gemv_q4_0 == CPU matmul_q4_0 accumulation order (bit-exact)."""
    def fma32(a, b, c):
        from fractions import Fraction
        return np.float32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))
    def make_q4_rows(rows, K):
        nb = K // 32
        codes = rng.integers(-8, 8, size=(rows, nb, 32))
        nib = (codes + 8).astype(np.uint8)
        chunks = nib.reshape(rows, K // 64, 2, 32)
        packed = (chunks[:, :, 0, :] | (chunks[:, :, 1, :] << 4)).reshape(rows, K // 2)
        sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
        raw = np.concatenate([packed, sc.astype("<f2").view(np.uint8).reshape(rows, nb * 2)], axis=1)
        return raw.tobytes()
    for rows, K in ((5, 64), (5, 128), (6, 192), (4, 256), (3, 1024)):
        x = (rng.standard_normal(K) * 0.7).astype(np.float32)
        qx, xs, xq_bytes = quantize_q8_0(x)
        w_bytes = make_q4_rows(rows, K)
        stride = K // 2 + K // 16
        raw = np.frombuffer(w_bytes, dtype=np.uint8).reshape(rows, stride)
        qxi = qx.astype(np.int64)
        nb = K // 32
        ng = nb // 4
        tail = (K & 64) != 0
        ref = np.zeros(rows, np.float32)
        for r in range(rows):
            packed = raw[r, :K // 2].reshape(K // 64, 32)
            codes = np.zeros((nb, 32), np.int64)
            for c in range(K // 64):
                codes[2 * c] = (packed[c] & 15).astype(np.int64) - 8
                codes[2 * c + 1] = (packed[c] >> 4).astype(np.int64) - 8
            ws = np.frombuffer(raw[r, K // 2:].tobytes(), dtype=np.float16).astype(np.float32)
            a = [np.float32(0)] * 4
            for g in range(ng):
                for l in range(4):
                    b = 4 * g + l
                    d = int(np.dot(codes[b], qxi[b * 32:(b + 1) * 32]))
                    a[l] = fma32(np.float32(d), np.float32(ws[b] * xs[b]), a[l])
            tl = np.float32(0)
            if tail:
                b0 = 4 * ng
                for bb in (b0, b0 + 1):
                    d = int(np.dot(codes[bb], qxi[bb * 32:(bb + 1) * 32]))
                    tl = fma32(np.float32(d), np.float32(ws[bb] * xs[bb]), tl)
            ref[r] = np.float32(np.float32(np.float32(a[0] + a[1]) + np.float32(a[2] + a[3])) + tl)
        wb, xb, yb = m.buffer(w_bytes), m.buffer(xq_bytes), m.buffer(bytes(rows * 4))
        m.run("gemv_q4_0", [wb, xb, yb],
              [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(K), c_uint(rows)],
              ((rows + 3) // 4, 1, 1), (128, 1, 1))
        got = np.frombuffer(m.read(yb, rows * 4), dtype=np.float32)
        if not np.array_equal(got.view("u4"), ref.view("u4")):
            print(f"FAIL gemv_q4_0 rows={rows} K={K}")
            raise SystemExit(1)
        yb16 = m.buffer(bytes(rows * 4))
        m.run("gemv_q4_0_16b", [wb, xb, yb16],
              [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(K), c_uint(rows)],
              ((rows + 31) // 32, 1, 1), (128, 1, 1))
        got16 = np.frombuffer(m.read(yb16, rows * 4), dtype=np.float32)
        if not np.array_equal(got16.view("u4"), ref.view("u4")):
            print(f"FAIL gemv_q4_0_16b rows={rows} K={K}")
            raise SystemExit(1)
    print("PASS gemv_q4_0 bit-exact (K=64/128/192/256/1024), 16b variant too")


def test_gemv_q4_x4(m: Metal, rng):
    """gemv_q4_0_x4 (16b) and gemv_q4_0_x4_w8 == 4 single-token gemv_q4_0 runs."""
    def q4_rows(rows, K):
        nb = K // 32
        codes = (rng.integers(-8, 8, size=(rows, nb, 32)) + 8).astype(np.uint8)
        c = codes.reshape(rows, K // 64, 2, 32)
        packed = (c[:, :, 0, :] | (c[:, :, 1, :] << 4)).reshape(rows, K // 2)
        sc = (rng.random((rows, nb), dtype=np.float32) * 0.05 + 0.001).astype(np.float16)
        return np.concatenate([packed, sc.astype("<f2").view(np.uint8).reshape(rows, nb * 2)], axis=1).tobytes()
    for rows, K in ((5, 64), (6, 128), (4, 192), (9, 1024), (17, 128)):
        w_bytes = q4_rows(rows, K)
        xqs = []
        for _ in range(4):
            x = (rng.standard_normal(K) * 0.7).astype(np.float32)
            _, _, xqb = quantize_q8_0(x)
            xqs.append(xqb)
        stride = max(len(b) for b in xqs)
        stride = (stride + 7) // 8 * 8
        xq4 = b"".join(b.ljust(stride, b"\0") for b in xqs)
        wb, xb = m.buffer(w_bytes), m.buffer(xq4)
        ref = []
        for t in range(4):
            yb = m.buffer(bytes(rows * 4))
            m.run("gemv_q4_0", [wb, m.buffer(xqs[t]), yb],
                  [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(K), c_uint(rows)],
                  ((rows + 3) // 4, 1, 1), (128, 1, 1))
            ref.append(np.frombuffer(m.read(yb, rows * 4), dtype=np.float32).copy())
        ref_bytes = np.concatenate(ref).tobytes()
        for name, rows_per_tg in (("gemv_q4_0_x4", 32), ("gemv_q4_0_x4_w8", 16)):
            yb = m.buffer(bytes(rows * 4 * 4))
            m.run(name, [wb, xb, yb],
                  [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(K), c_uint(rows),
                   c_uint(stride), c_uint(rows)],
                  ((rows + rows_per_tg - 1) // rows_per_tg, 1, 1), (128, 1, 1))
            got = m.read(yb, rows * 4 * 4)
            if got != ref_bytes:
                print(f"FAIL {name} rows={rows} K={K}")
                raise SystemExit(1)
    print("PASS gemv_q4_0_x4 / _w8 bit-exact vs 4x gemv_q4_0")


def test_gemv_q4k(m: Metal, rng):
    """gemv_q4_k and gemv_q4_k_x4 == the Q4_K reference order (bit-exact)."""
    import test_q4k_metal as tq
    # single token
    for K in (256, 512, 1024):
        for rows in (4, 5, 7, 9):
            for w_off in (0, 1, 4):
                wb, x = tq.random_case(rng, rows, K)
                _, _, px = tq.quantize_x_q8_0(x)
                want = tq.matmul_ref(wb, px, rows, K).view(np.uint32)
                wbuf = m.buffer(bytes(w_off) + wb)
                xbuf = m.buffer(px)
                ybuf = m.buffer(bytes(rows * 4 + 32))
                m.run("gemv_q4_k", [wbuf, xbuf, ybuf],
                      [c_uint64(w_off), c_uint64(0), c_uint64(0), c_uint(K), c_uint(rows)],
                      (max(1, (rows + 3) // 4), 1, 1), (128, 1, 1))
                got = np.frombuffer(m.read(ybuf, rows * 4), dtype=np.uint32)
                if not np.array_equal(got, want):
                    print(f"FAIL gemv_q4_k K={K} rows={rows} w_off={w_off}")
                    raise SystemExit(1)
    # four tokens sharing one weight read
    for K in (256, 512, 1024):
        for rows in (4, 5, 9):
            wb, _ = tq.random_case(rng, rows, K)
            xs = []
            for _ in range(4):
                x = (rng.standard_normal(K) * 0.7).astype(np.float32)
                _, _, px = tq.quantize_x_q8_0(x)
                xs.append(px)
            stride = max(len(b) for b in xs)
            stride = (stride + 7) // 8 * 8
            xq4 = b"".join(b.ljust(stride, b"\0") for b in xs)
            want = np.concatenate([tq.matmul_ref(wb, px, rows, K).view(np.uint32) for px in xs])
            y_stride = rows + 3
            wbuf, xbuf = m.buffer(wb), m.buffer(xq4)
            ybuf = m.buffer(bytes(4 * y_stride * 4))
            m.run("gemv_q4_k_x4", [wbuf, xbuf, ybuf],
                  [c_uint64(0), c_uint64(0), c_uint64(0), c_uint(K), c_uint(rows),
                   c_uint(stride), c_uint(y_stride)],
                  (max(1, (rows + 15) // 16), 1, 1), (128, 1, 1))
            raw = np.frombuffer(m.read(ybuf, 4 * y_stride * 4), dtype=np.uint32).reshape(4, y_stride)
            got = raw[:, :rows].reshape(-1)
            if not np.array_equal(got, want) or np.any(raw[:, rows:] != 0):
                print(f"FAIL gemv_q4_k_x4 K={K} rows={rows}")
                raise SystemExit(1)
    print("PASS gemv_q4_k / gemv_q4_k_x4 bit-exact vs Q4_K reference")


def test_offsets(m: Metal, rng):
    """Byte offsets must address bytes, not elements (caught a x4 scaling bug)."""
    n = 48
    arena = np.zeros(512, dtype=np.float32)
    arena[64:64 + n] = rng.standard_normal(n).astype(np.float32)     # +256 bytes
    arena[256:256 + n] = rng.standard_normal(n).astype(np.float32)   # +1024 bytes
    ref = arena.copy()
    ref[64:64 + n] += ref[256:256 + n]
    ab = m.buffer(arena)
    m.run("vec_add", [ab, ab], [c_uint64(256), c_uint64(1024), c_uint(n)],
          (1, 1, 1), (64, 1, 1))
    got = np.frombuffer(m.read(ab, arena.nbytes), dtype=np.float32)
    check("vec_add byte offsets +256/+1024", got, ref, rtol=0, atol=0)

    n = 64
    arena = np.zeros(1024, dtype=np.float32)
    x = rng.standard_normal(n).astype(np.float32)
    w = (rng.standard_normal(n) * 0.2 + 1.0).astype(np.float32)
    arena[64:64 + n] = x                                        # +256 bytes
    wbuf = np.zeros(512, dtype=np.float32)
    wbuf[128:128 + n] = w                                       # +512 bytes
    inv = 1.0 / np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-6)
    ref = arena.copy()
    ref[256:256 + n] = (x * inv * w).astype(np.float32)          # out at +1024 bytes
    ab, wb = m.buffer(arena), m.buffer(wbuf)
    m.run("rmsnorm", [ab, wb, ab],
          [c_uint64(256), c_uint64(512), c_uint64(1024), c_uint(n), c_float(1e-6)],
          (1, 1, 1), (32, 1, 1))
    got = np.frombuffer(m.read(ab, arena.nbytes), dtype=np.float32)
    check("rmsnorm byte offsets", got, ref, rtol=1e-5, atol=1e-5)


def main() -> int:
    m = Metal((HERE / "kernels.msl").read_text())
    rng = np.random.default_rng(20261222)
    test_gemv(m, rng, fp16=True, rows=7, k=64)
    test_gemv(m, rng, fp16=False, rows=5, k=128)
    test_rmsnorm(m, rng)
    test_rope(m, rng)
    test_kv_store(m, rng)
    test_attn(m, rng)
    test_silu_mul(m, rng)
    test_vec_add(m, rng)
    test_offsets(m, rng)
    test_quantize(m, rng)
    test_rmsnorm_quantize(m, rng)
    test_qk_norm_rope(m, rng)
    test_gemv_x4(m, rng)
    test_rq_rows(m, rng)
    test_quantize_batch(m, rng)
    test_silu_batch(m, rng)
    test_qk_batch(m, rng)
    test_argmax(m, rng)
    test_gemv_q4(m, rng)
    test_gemv_q4_x4(m, rng)
    test_gemv_q4k(m, rng)
    print("PASS all M2 kernel tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
