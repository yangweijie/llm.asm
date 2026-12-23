#!/usr/bin/env python3
"""Bit-exact tests for qwen4exp activations, partial RoPE, and row L2 norm."""
import ctypes
import math
import os
import pathlib
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "q4exp.S")
MATH_S = os.path.join(HERE, "..", "..", "shared", "arm64", "math.S")
ATTN_S = os.path.join(HERE, "attention.S")
SHIM = """
extern float q4exp_expf(float x) __asm__("q4exp_expf");
float t_expf(float x) { return q4exp_expf(x); }
extern float q4exp_sigmoid(float x) __asm__("q4exp_sigmoid");
extern float q4exp_silu(float x) __asm__("q4exp_silu");
extern float q4exp_softplus(float x) __asm__("q4exp_softplus");
float t_sig(float x) { return q4exp_sigmoid(x); }
float t_silu(float x) { return q4exp_silu(x); }
float t_sp(float x) { return q4exp_softplus(x); }
extern void q4exp_vec_sigmoid(const float*, float*, unsigned long) __asm__("q4exp_vec_sigmoid");
extern void q4exp_vec_silu(const float*, float*, unsigned long) __asm__("q4exp_vec_silu");
extern void q4exp_vec_softplus(const float*, float*, unsigned long) __asm__("q4exp_vec_softplus");
void t_vsig(const float*a,float*b,unsigned long n){ q4exp_vec_sigmoid(a,b,n); }
void t_vsilu(const float*a,float*b,unsigned long n){ q4exp_vec_silu(a,b,n); }
void t_vsp(const float*a,float*b,unsigned long n){ q4exp_vec_softplus(a,b,n); }
extern void rope_partial(float*, const float*, const float*, unsigned long, unsigned long, unsigned long) __asm__("rope_partial");
void t_rope(float*x,const float*c,const float*s,unsigned long nh,unsigned long hd,unsigned long rd){ rope_partial(x,c,s,nh,hd,rd); }
extern void l2norm_rows(const float*, const float*, float*, unsigned long, unsigned long, float) __asm__("l2norm_rows");
void t_l2(const float*x,const float*w,float*y,unsigned long nr,unsigned long d,float e){ l2norm_rows(x,w,y,nr,d,e); }
extern void hc_norm4(const float*,const float*,float*,unsigned long,unsigned long,float) __asm__("hc_norm4");
extern void hc_scale4(float*,unsigned long,float) __asm__("hc_scale4");
extern void hc_mix_gate(const float*,const float*,float*,unsigned long,unsigned long) __asm__("hc_mix_gate");
extern void hc_combine(float*,const float*,const float*,unsigned long,unsigned long) __asm__("hc_combine");
extern void ple_gate(const float*,const float*,const float*,float*,unsigned long,unsigned long) __asm__("ple_gate");
void t_hcn(const float*r,const float*w,float*o,unsigned long D,unsigned long hc,float e){ hc_norm4(r,w,o,D,hc,e); }
void t_hcs(float*x,unsigned long n,float s){ hc_scale4(x,n,s); }
void t_hcg(const float*x,const float*g,float*o,unsigned long D,unsigned long hc){ hc_mix_gate(x,g,o,D,hc); }
void t_hcc(float*r,const float*o,const float*inj,unsigned long D,unsigned long hc){ hc_combine(r,o,inj,D,hc); }
void t_pleg(const float*k,const float*q,const float*v,float*o,unsigned long D,unsigned long hc){ ple_gate(k,q,v,o,D,hc); }
"""
_libsys = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_fmaf = _libsys.fmaf
_fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_fmaf.restype = ctypes.c_float
_expf = _libsys.expf
_expf.argtypes = [ctypes.c_float]
_expf.restype = ctypes.c_float


def f32(x):
    return np.float32(x)


def fma32(a, b, c):
    return np.float32(_fmaf(float(a), float(b), float(c)))


_EXPF = None


def sig_ref(x):
    return f32(1.0) / (f32(1.0) + f32(_EXPF(f32(-x))))


def silu_ref(x):
    return f32(x) * sig_ref(x)


def sp_ref(x):
    if x > 20.0:
        return f32(x)
    return f32(np.log1p(np.exp(min(float(x), 20.0))))


class Lib:
    def __init__(self, tmp):
        for src, obj in ((SRC, "q4exp.o"), (MATH_S, "math.o"), (ATTN_S, "attention.o")):
            subprocess.run(["clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1",
                            "-x", "assembler", "-c", src, "-o", str(tmp / obj)], check=True)
        shim = tmp / "shim.c"
        shim.write_text(SHIM)
        dylib = tmp / "libq4exp_ops2.dylib"
        subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", "-o", str(dylib),
                        str(tmp / "q4exp.o"), str(tmp / "math.o"),
                        str(tmp / "attention.o"), str(shim), "-lSystem"], check=True)
        self.lib = ctypes.CDLL(str(dylib))
        global _EXPF
        _EXPF = self.lib.t_expf
        self.lib.t_expf.argtypes = [ctypes.c_float]
        self.lib.t_expf.restype = ctypes.c_float
        for name in ("t_sig", "t_silu", "t_sp"):
            f = getattr(self.lib, name)
            f.argtypes = [ctypes.c_float]
            f.restype = ctypes.c_float
        for name in ("t_vsig", "t_vsilu", "t_vsp"):
            getattr(self.lib, name).argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_uint64]
        self.lib.t_rope.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64] * 3
        self.lib.t_l2.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float]
        self.lib.t_hcn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float]
        self.lib.t_hcs.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_float]
        self.lib.t_hcg.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.t_hcc.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.t_pleg.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint64, ctypes.c_uint64]


def eq32(a, b, label):
    a = a.ravel()
    b = b.ravel()
    if not np.array_equal(a.view(np.uint32), b.view(np.uint32)):
        bad = np.flatnonzero(a.view(np.uint32) != b.view(np.uint32))[:4]
        raise AssertionError(f"{label}: {bad} {a[bad]} vs {b[bad]}")


def check_ops(lib, rng):
    xs = np.concatenate([rng.normal(0, 2.0, 32).astype(np.float32),
                         np.array([-20, -10, -1, 0, 1, 10, 20, 25, 100], np.float32)])
    for name, fn, ref in (("sigmoid", lib.lib.t_sig, sig_ref),
                          ("silu", lib.lib.t_silu, silu_ref),
                          ("softplus", lib.lib.t_sp, sp_ref)):
        want = np.array([ref(float(x)) for x in xs], np.float32)
        got = np.array([fn(float(x)) for x in xs], np.float32)
        eq32(got, want, f"scalar {name}")
        out = np.zeros(len(xs), np.float32)
        vfn = {"sigmoid": lib.lib.t_vsig, "silu": lib.lib.t_vsilu,
               "softplus": lib.lib.t_vsp}[name]
        vfn(xs.ctypes.data, out.ctypes.data, len(xs))
        eq32(out, want, f"vector {name}")
        print(f"PASS {name} scalar+vector n={len(xs)}: bit-exact")


def check_rope(lib, rng, nh, hd, rdim):
    x = rng.normal(0, 1, (nh, hd)).astype(np.float32)
    half = rdim // 2
    inv = np.float64(1e7) ** (-np.arange(half, dtype=np.float64) * 2.0 / rdim)
    c = np.cos(np.float64(0) * inv).astype(np.float32)  # pos=0
    # use a nonzero position to exercise sin/cos
    pos = 7
    c = np.cos(pos * inv).astype(np.float32)
    s = np.sin(pos * inv).astype(np.float32)
    want = x.copy()
    a = x[:, :half].copy()
    b = x[:, half:rdim].copy()
    want[:, :half] = f32(a * c) - f32(b * s)
    want[:, half:rdim] = f32(a * s) + f32(b * c)
    got = x.copy()
    lib.lib.t_rope(got.ctypes.data, c.ctypes.data, s.ctypes.data, nh, hd, rdim)
    eq32(got, want, f"rope_partial nh={nh} hd={hd} rdim={rdim}")
    print(f"PASS rope_partial nh={nh} hd={hd} rdim={rdim}: bit-exact")


def check_l2(lib, rng, nr, d, weighted):
    x = rng.normal(0, 1, (nr, d)).astype(np.float32)
    w = rng.normal(0, 1, d).astype(np.float32) if weighted else None
    eps = np.float32(1e-6)
    want = np.zeros_like(x)
    for r in range(nr):
        ss = np.float32(0.0)
        for i in range(d):
            ss = fma32(x[r, i], x[r, i], ss)
        nrm = max(np.float32(np.sqrt(float(ss))), eps)
        inv = f32(1.0) / nrm
        for i in range(d):
            v = f32(f32(x[r, i]) * inv)
            if weighted:
                v = f32(v * w[i])
            want[r, i] = v
    got = np.zeros_like(x)
    lib.lib.t_l2(x.ctypes.data, w.ctypes.data if weighted else 0, got.ctypes.data, nr, d, eps)
    eq32(got, want, f"l2norm_rows nr={nr} d={d} weighted={weighted}")
    print(f"PASS l2norm_rows nr={nr} d={d} weighted={weighted}: bit-exact")


def check_hc(lib, rng, D=64, hc=4):
    eps = np.float32(1e-6)
    res = rng.normal(0, 1, (hc, D)).astype(np.float32)
    w = rng.normal(0, 1, (hc, D)).astype(np.float32)
    got = np.zeros_like(res)
    lib.lib.t_hcn(res.ctypes.data, w.ctypes.data, got.ctypes.data, D, hc, eps)
    want = np.zeros_like(res)
    for c in range(hc):
        ss = np.float32(0.0)
        for i in range(D):
            ss = fma32(res[c, i], res[c, i], ss)
        inv = f32(1.0) / f32(np.sqrt(float(f32(ss / f32(D)) + eps)))
        want[c] = f32(f32(res[c] * inv) * w[c])
    eq32(got, want, "hc_norm4")
    print(f"PASS hc_norm4 D={D} hc={hc}: bit-exact")

    x = rng.normal(0, 1, 260).astype(np.float32)
    want_x = f32(x * np.float32(0.25))
    lib.lib.t_hcs(x.ctypes.data, len(x), np.float32(0.25))
    eq32(x, want_x, "hc_scale4")
    print("PASS hc_scale4 n=260: bit-exact")

    xn = rng.normal(0, 1, (hc, D)).astype(np.float32)
    gate = rng.normal(0, 1, (hc, D)).astype(np.float32)
    out = np.zeros(D, np.float32)
    lib.lib.t_hcg(xn.ctypes.data, gate.ctypes.data, out.ctypes.data, D, hc)
    want_g = np.zeros(D, np.float32)
    for i in range(D):
        s = np.float32(0.0)
        for c in range(hc):
            v = f32(f32(xn[c, i]) * sig_ref(float(gate[c, i])))
            s = f32(s + v)
        want_g[i] = f32(s * f32(1.0 / hc))
    eq32(out, want_g, "hc_mix_gate")
    print("PASS hc_mix_gate: bit-exact")

    res = rng.normal(0, 1, (hc, D)).astype(np.float32)
    orig = res.copy()
    mo = rng.normal(0, 1, D).astype(np.float32)
    inj = rng.normal(0, 1, hc).astype(np.float32)
    lib.lib.t_hcc(res.ctypes.data, mo.ctypes.data, inj.ctypes.data, D, hc)
    want_c = orig.copy()
    for c in range(hc):
        alpha = f32(2.0) * sig_ref(float(f32(-inj[c] * f32(0.25))))
        for i in range(D):
            want_c[c, i] = fma32(alpha, mo[i], orig[c, i])
    eq32(res, want_c, "hc_combine")
    print("PASS hc_combine: bit-exact")


def check_ple_gate(lib, rng, D=64, hc=4):
    key = rng.normal(0, 1, (hc, D)).astype(np.float32)
    qry = rng.normal(0, 1, (hc, D)).astype(np.float32)
    val = rng.normal(0, 1, D).astype(np.float32)
    got = np.zeros((hc, D), np.float32)
    lib.lib.t_pleg(key.ctypes.data, qry.ctypes.data, val.ctypes.data, got.ctypes.data, D, hc)
    want = np.zeros((hc, D), np.float32)
    inv = np.float32(1.0) / np.float32(np.sqrt(float(D)))
    for c in range(hc):
        dot = np.float32(0.0)
        for i in range(D):
            dot = fma32(key[c, i], qry[c, i], dot)
        s = f32(dot * inv)
        sign = -1.0 if float(s) < 0 else 1.0
        g = sig_ref(sign * float(np.sqrt(max(abs(float(s)), 1e-6))))
        want[c] = f32(val * f32(g))
    eq32(got, want, "ple_gate")
    print(f"PASS ple_gate D={D} hc={hc}: bit-exact")


def main():
    rng = np.random.default_rng(31415)
    with tempfile.TemporaryDirectory(prefix="q4exp-ops2-") as temp:
        lib = Lib(pathlib.Path(temp))
        check_ops(lib, rng)
        check_rope(lib, rng, 4, 256, 64)
        check_rope(lib, rng, 16, 128, 64)
        check_l2(lib, rng, 3, 128, False)
        check_l2(lib, rng, 2, 64, True)
        check_hc(lib, rng, 64, 4)
        check_ple_gate(lib, rng, 64, 4)
        print("PASS all qwen4 activation/head/hc/ple ops bit-exact")


if __name__ == "__main__":
    main()
