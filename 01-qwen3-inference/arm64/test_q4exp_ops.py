#!/usr/bin/env python3
"""Unit tests for the arm64 qwen4exp ops in q4exp.S (beyond the GGML quants).

  gdn_rec_head(S, q, k, v, out, beta, eg): Gated DeltaNet single-head
    recurrence on a 128x128 float32 state (row i = k index, column j = v
    index, row stride 512 B), updated in place:
      S[i][j]  = fl(S[i][j] * eg)
      mem[j]   = fma(k[i], S[i][j], mem[j])        i = 0..127 from +0.0f
      delta[j] = fl(fl(v[j] - mem[j]) * beta)
      S[i][j]  = fma(k[i], delta[j], S[i][j])
      out[j]   = fl(sum_i fma(q[i], S[i][j])) * fl(1/sqrt(128))

Checked bit-for-bit (uint32 view) against a numpy/libm-fmaf reference.
"""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "q4exp.S")

SHIM = """
typedef unsigned long u64;
extern void gdn_rec_head(float *S, const float *q, const float *k, const float *v,
                         float *out, float beta, float eg) __asm__("gdn_rec_head");
void t_gdn(float *S, const float *q, const float *k, const float *v, float *out,
           float beta, float eg) {
    gdn_rec_head(S, q, k, v, out, beta, eg);
}
extern void conv1d_silu(const float *seq, const float *w, float *out, u64 C) __asm__("conv1d_silu");
extern float q4exp_expf(float x) __asm__("q4exp_expf");
void t_conv(const float *seq, const float *w, float *out, u64 C) { conv1d_silu(seq, w, out, C); }
float t_expf(float x) { return q4exp_expf(x); }
extern void rmsnorm_f32(const float *x, const float *w, float *out, u64 n, float eps) __asm__("rmsnorm_f32");
void t_rms(const float *x, const float *w, float *out, u64 n, float eps) { rmsnorm_f32(x, w, out, n, eps); }
extern void moe_route(const float *logits, unsigned *sel, float *w, u64 E) __asm__("moe_route");
void t_route(const float *logits, unsigned *sel, float *w, u64 E) { moe_route(logits, sel, w, E); }
extern void matmul_q8_0_ggml(const void *W, const void *x, float *out, u64 rows, u64 K) __asm__("matmul_q8_0_ggml");
void t_mm_q8(const void *W, const void *x, float *out, u64 rows, u64 K) { matmul_q8_0_ggml(W, x, out, rows, K); }
extern void matmul_f32(const float *W, const float *x, float *out, u64 rows, u64 K) __asm__("matmul_f32");
extern void matmul_bf16(const void *W, const float *x, float *out, u64 rows, u64 K) __asm__("matmul_bf16");
extern void matmul_f16(const void *W, const float *x, float *out, u64 rows, u64 K) __asm__("matmul_f16");
void t_mm_f32(const float *W, const float *x, float *out, u64 rows, u64 K) { matmul_f32(W, x, out, rows, K); }
void t_mm_bf16(const void *W, const float *x, float *out, u64 rows, u64 K) { matmul_bf16(W, x, out, rows, K); }
void t_mm_f16(const void *W, const float *x, float *out, u64 rows, u64 K) { matmul_f16(W, x, out, rows, K); }
"""

MATH_S = os.path.join(HERE, "..", "..", "shared", "arm64", "math.S")

_libsys = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_fmaf = _libsys.fmaf
_fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_fmaf.restype = ctypes.c_float


def fma32(a, b, c):
    return np.float32(_fmaf(float(a), float(b), float(c)))


INV = np.uint32(0x3DB504F3).view(np.float32)     # fl(1/sqrt(128))


class Lib:
    def __init__(self, tmp):
        obj = tmp / "q4exp.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", SRC, "-o", str(obj)], check=True)
        mobj = tmp / "math.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", MATH_S, "-o", str(mobj)], check=True)
        aobj = tmp / "attention.o"
        subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                        "-x", "assembler", "-c", os.path.join(HERE, "attention.S"),
                        "-o", str(aobj)], check=True)
        shim = tmp / "shim.c"
        shim.write_text(SHIM)
        dylib = tmp / "libq4exp_ops.dylib"
        subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", "-o", str(dylib),
                        str(obj), str(mobj), str(aobj), str(shim), "-lSystem"], check=True)
        self.lib = ctypes.CDLL(str(dylib))
        self.lib.t_gdn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_float, ctypes.c_float]
        self.lib.t_conv.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64]
        self.lib.t_expf.argtypes = [ctypes.c_float]
        self.lib.t_expf.restype = ctypes.c_float
        self.lib.t_rms.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64, ctypes.c_float]
        self.lib.t_route.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        self.lib.t_mm_q8.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64, ctypes.c_uint64]
        for name in ("t_mm_f32", "t_mm_bf16", "t_mm_f16"):
            getattr(self.lib, name).argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64, ctypes.c_uint64]


def gdn_ref(S, q, k, v, beta, eg):
    S = S.astype(np.float32).copy()
    q = q.astype(np.float32)
    k = k.astype(np.float32)
    v = v.astype(np.float32)
    eg = np.float32(eg)
    beta = np.float32(beta)
    mem = np.zeros(128, np.float32)
    for i in range(128):
        row = (S[i] * eg).astype(np.float32)
        S[i] = row
        ki = float(k[i])
        for j in range(128):
            mem[j] = fma32(ki, float(row[j]), mem[j])
    delta = ((v - mem) * beta).astype(np.float32)
    for i in range(128):
        ki = float(k[i])
        for j in range(128):
            S[i, j] = fma32(ki, float(delta[j]), S[i, j])
    out = np.zeros(128, np.float32)
    for i in range(128):
        qi = float(q[i])
        for j in range(128):
            out[j] = fma32(qi, float(S[i, j]), out[j])
    out = (out * INV).astype(np.float32)
    return S, out


def check(lib, label, S, q, k, v, beta, eg):
    S0 = S.astype(np.float32).copy()
    out = np.zeros(128, np.float32)
    lib.lib.t_gdn(S0.ctypes.data, q.ctypes.data, k.ctypes.data, v.ctypes.data,
                  out.ctypes.data, float(beta), float(eg))
    ref_S, ref_out = gdn_ref(S, q, k, v, beta, eg)
    if not np.array_equal(S0.view(np.uint32), ref_S.view(np.uint32)):
        bad = np.argwhere(S0.view(np.uint32) != ref_S.view(np.uint32))[:4]
        raise AssertionError(f"{label}: state mismatch at {bad}: "
                             f"{S0[tuple(bad[0])]} vs {ref_S[tuple(bad[0])]}")
    if not np.array_equal(out.view(np.uint32), ref_out.view(np.uint32)):
        bad = np.flatnonzero(out.view(np.uint32) != ref_out.view(np.uint32))[:4]
        raise AssertionError(f"{label}: out mismatch at {bad}: {out[bad]} vs {ref_out[bad]}")
    print(f"PASS gdn_rec_head {label}: state + out bit-exact")


def conv_ref(seq, w, C, expf):
    out = np.zeros(C, np.float32)
    for c in range(C):
        acc = np.float32(0.0)
        for k in range(4):
            acc = fma32(seq[k * C + c], w[c * 4 + k], acc)
        e = np.float32(expf(float(-acc)))
        inv = np.float32(np.float32(1.0) / np.float32(np.float32(1.0) + e))
        out[c] = np.float32(acc * inv)
    return out


def check_conv(lib, rng, label, C):
    seq = rng.normal(0, 1.0, 4 * C).astype(np.float32)
    w = rng.normal(0, 0.3, C * 4).astype(np.float32)
    out = np.zeros(C, np.float32)
    lib.lib.t_conv(seq.ctypes.data, w.ctypes.data, out.ctypes.data, C)
    expf = lib.lib.t_expf
    want = conv_ref(seq, w, C, expf)
    if not np.array_equal(out.view(np.uint32), want.view(np.uint32)):
        bad = np.flatnonzero(out.view(np.uint32) != want.view(np.uint32))[:4]
        raise AssertionError(f"conv1d_silu {label} C={C}: {bad} {out[bad]} vs {want[bad]}")
    print(f"PASS conv1d_silu {label} C={C}: bit-exact")


def rms_ref(x, w, n, eps):
    s = np.float32(0.0)
    for i in range(n):
        s = fma32(x[i], x[i], s)
    mean = np.float32(s / np.float32(n))
    inv = np.float32(np.float32(1.0) / np.float32(np.sqrt(np.float32(mean + np.float32(eps)))))
    out = np.zeros(n, np.float32)
    for i in range(n):
        out[i] = np.float32(np.float32(x[i] * inv) * w[i])
    return out


def check_rms(lib, rng, label, n):
    x = rng.normal(0, 1.0, n).astype(np.float32)
    w = (rng.normal(1.0, 0.1, n)).astype(np.float32)
    out = np.zeros(n, np.float32)
    lib.lib.t_rms(x.ctypes.data, w.ctypes.data, out.ctypes.data, n, 1e-6)
    want = rms_ref(x, w, n, 1e-6)
    if not np.array_equal(out.view(np.uint32), want.view(np.uint32)):
        bad = np.flatnonzero(out.view(np.uint32) != want.view(np.uint32))[:4]
        raise AssertionError(f"rmsnorm_f32 {label} n={n}: {bad} {out[bad]} vs {want[bad]}")
    print(f"PASS rmsnorm_f32 {label} n={n}: bit-exact")


def route_ref(logits, E, expf):
    mx = np.max(logits)
    p = np.zeros(E, np.float32)
    s = np.float32(0.0)
    for i in range(E):
        p[i] = np.float32(expf(float(np.float32(logits[i] - np.float32(mx)))))
        s = np.float32(s + p[i])
    for i in range(E):
        p[i] = np.float32(p[i] / s)
    q = p.copy()
    sel, pw = [], []
    for _ in range(8):
        best = np.float32(-1.0)
        bi = 0
        for i in range(E):
            if q[i] > best:
                best = q[i]
                bi = i
        sel.append(bi)
        pw.append(best)
        q[bi] = np.float32(-1.0)
    wsum = np.float32(0.0)
    for k in range(8):
        wsum = np.float32(wsum + pw[k])
    w = np.array([np.float32(x / wsum) for x in pw], np.float32)
    return sel, w


def check_route(lib, label, logits):
    E = logits.size
    sel = np.zeros(8, np.uint32)
    w = np.zeros(8, np.float32)
    lib.lib.t_route(logits.ctypes.data, sel.ctypes.data, w.ctypes.data, E)
    want_sel, want_w = route_ref(logits, E, lib.lib.t_expf)
    if list(sel) != want_sel:
        raise AssertionError(f"moe_route {label}: sel {list(sel)} vs {want_sel}")
    if not np.array_equal(w.view(np.uint32), want_w.view(np.uint32)):
        raise AssertionError(f"moe_route {label}: w {w} vs {want_w}")
    print(f"PASS moe_route {label} E={E}: sel + w bit-exact")


def mm_q8_ref(raw, packed_x, rows, K):
    codes = np.frombuffer(packed_x, np.int8, K)
    xs = np.frombuffer(packed_x, np.float32, K // 32, K)
    stride = (K // 32) * 34
    out = np.zeros(rows, np.float32)
    for r in range(rows):
        row = raw[r * stride:(r + 1) * stride]
        F = np.float32(0.0)
        for b in range(K // 32):
            blk = row[b * 34:(b + 1) * 34]
            d = np.frombuffer(blk[:2], "<f2").astype(np.float32)[0]
            w = np.frombuffer(blk[2:], np.int8).astype(np.int64)
            T = int(np.sum(w * codes[b * 32:(b + 1) * 32].astype(np.int64)))
            S = np.float32(d * xs[b])
            F = fma32(np.float32(float(T)), S, F)
        out[r] = F
    return out


def check_mm_q8(lib, rng, label, rows, K):
    nb = K // 32
    raw = bytearray()
    for _ in range(rows * nb):
        d = rng.uniform(0.001, 0.05)
        raw += np.float16(d).astype("<f2").tobytes()
        raw += rng.integers(-128, 128, 32, dtype=np.int8).tobytes()
    raw = bytes(raw)
    codes = rng.integers(-127, 128, K, dtype=np.int8)
    xs = (rng.random(nb) * 0.02 + 0.001).astype(np.float32)
    px = codes.tobytes() + xs.tobytes()
    out = np.zeros(rows, np.float32)
    w = np.frombuffer(raw, np.uint8).copy()
    x = np.frombuffer(px, np.uint8).copy()
    lib.lib.t_mm_q8(w.ctypes.data, x.ctypes.data, out.ctypes.data, rows, K)
    want = mm_q8_ref(raw, px, rows, K)
    if not np.array_equal(out.view(np.uint32), want.view(np.uint32)):
        bad = np.flatnonzero(out.view(np.uint32) != want.view(np.uint32))[:4]
        raise AssertionError(f"matmul_q8_0_ggml {label} rows={rows} K={K}: {bad} {out[bad]} vs {want[bad]}")
    print(f"PASS matmul_q8_0_ggml {label} rows={rows} K={K}: bit-exact")


def mm_float_ref(W, x, rows, K):
    out = np.zeros(rows, np.float32)
    for r in range(rows):
        F = np.float32(0.0)
        for k in range(K):
            F = fma32(W[r, k], x[k], F)
        out[r] = F
    return out


def check_mm_float(lib, rng, label, rows, K, bf16=False, f16=False):
    W = rng.normal(0, 0.05, (rows, K)).astype(np.float32)
    x = rng.normal(0, 1.0, K).astype(np.float32)
    out = np.zeros(rows, np.float32)
    if bf16:
        u = (W.view(np.uint32) >> 16).astype(np.uint16)
        Wr = (u.astype(np.uint32) << 16).view(np.float32)     # bf16 round-trip
        wbuf = np.ascontiguousarray(u)
        lib.lib.t_mm_bf16(wbuf.ctypes.data, x.ctypes.data, out.ctypes.data, rows, K)
        want = mm_float_ref(Wr, x, rows, K)
    elif f16:
        Wr = W.astype(np.float16).astype(np.float32)          # f16 round-trip
        wbuf = np.ascontiguousarray(W.astype(np.float16))
        lib.lib.t_mm_f16(wbuf.ctypes.data, x.ctypes.data, out.ctypes.data, rows, K)
        want = mm_float_ref(Wr, x, rows, K)
    else:
        lib.lib.t_mm_f32(W.ctypes.data, x.ctypes.data, out.ctypes.data, rows, K)
        want = mm_float_ref(W, x, rows, K)
    if not np.array_equal(out.view(np.uint32), want.view(np.uint32)):
        bad = np.flatnonzero(out.view(np.uint32) != want.view(np.uint32))[:4]
        raise AssertionError(f"{label} rows={rows} K={K}: {bad} {out[bad]} vs {want[bad]}")
    print(f"PASS {label} rows={rows} K={K}: bit-exact")


def main():
    with tempfile.TemporaryDirectory(prefix="q4exp-ops-") as temp:
        import pathlib
        lib = Lib(pathlib.Path(temp))
        rng = np.random.default_rng(2024)
        # random state, unit-ish inputs (the real model's beta/eg ranges)
        S = rng.normal(0, 0.05, (128, 128)).astype(np.float32)
        q = rng.normal(0, 0.2, 128).astype(np.float32)
        k = rng.normal(0, 0.2, 128).astype(np.float32)
        v = rng.normal(0, 0.5, 128).astype(np.float32)
        check(lib, "random", S, q, k, v, 0.6, 0.87)
        # beta = 0: state only decays, delta = 0
        check(lib, "beta=0", S, q, k, v, 0.0, 0.9)
        # eg = 1: no decay
        check(lib, "eg=1", S, q, k, v, 0.25, 1.0)
        # zero state with v != 0: first write
        check(lib, "zero state", np.zeros((128, 128), np.float32), q, k, v, 0.5, 0.5)
        check_conv(lib, rng, "random", 8)
        check_conv(lib, rng, "random", 64)
        check_conv(lib, rng, "random", 512)
        check_rms(lib, rng, "random", 4)
        check_rms(lib, rng, "random", 128)
        check_rms(lib, rng, "random", 8192)
        check_route(lib, "random", rng.normal(0, 1.0, 256).astype(np.float32))
        check_route(lib, "random", rng.normal(0, 2.0, 256).astype(np.float32))
        ties = np.zeros(256, np.float32)
        ties[5] = 3.0; ties[10] = 3.0; ties[200] = 2.0
        check_route(lib, "ties", ties)
        check_route(lib, "small E", np.array([0.1, -1.0, 2.0, 2.0, 0.5, -0.5, 1.0, 1.0], np.float32))
        check_mm_q8(lib, rng, "random", 1, 256)
        check_mm_q8(lib, rng, "random", 3, 1024)
        check_mm_float(lib, rng, "matmul_f32", 1, 256)
        check_mm_float(lib, rng, "matmul_f32", 4, 1024)
        check_mm_float(lib, rng, "matmul_bf16", 1, 256, bf16=True)
        check_mm_float(lib, rng, "matmul_bf16", 4, 1024, bf16=True)
        check_mm_float(lib, rng, "matmul_f16", 1, 256, f16=True)
        check_mm_float(lib, rng, "matmul_f16", 4, 1024, f16=True)
        print("PASS all qwen4 arm64 ops bit-exact")


if __name__ == "__main__":
    main()
