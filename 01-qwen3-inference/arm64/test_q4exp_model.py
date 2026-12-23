#!/usr/bin/env python3
"""Harness for q4exp_model.S: q4idx loader, dequant dispatcher, projection."""
import ctypes
import mmap
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import qwen4_quants as qq  # noqa: E402

SHIM = """
extern int q4_init(const void*, const void*, const void*) __asm__("q4_init");
extern const void *q4_tensor(unsigned long role, unsigned long layer) __asm__("q4_tensor");
extern unsigned long q4_tensor_dtype(unsigned long role, unsigned long layer) __asm__("q4_tensor_dtype");
extern unsigned long q4_row_bytes(unsigned long dtype, unsigned long K) __asm__("q4_row_bytes");
extern void q4_dequant_row(unsigned long dtype, const void*, float*, unsigned long) __asm__("q4_dequant_row");
extern void q4_proj_q8(const void*, const void*, float*, unsigned long, unsigned long, unsigned long, float*) __asm__("q4_proj_q8");
extern void quantize_x_q8_0(const float*, unsigned long, void*) __asm__("quantize_x_q8_0");
extern int q4_forward(unsigned long tok, unsigned long pos, float *logits) __asm__("q4_forward");
int t_forward(unsigned long tok, unsigned long pos, float *logits){ return q4_forward(tok, pos, logits); }
int t_init(const void*a,const void*b,const void*c){return q4_init(a,b,c);}
const void*t_tensor(unsigned long r,unsigned long l){return q4_tensor(r,l);}
unsigned long t_dtype(unsigned long r,unsigned long l){return q4_tensor_dtype(r,l);}
unsigned long t_rowb(unsigned long d,unsigned long K){return q4_row_bytes(d,K);}
void t_deq(unsigned long d,const void*w,float*o,unsigned long K){q4_dequant_row(d,w,o,K);}
void t_proj(const void*W,const void*x,float*o,unsigned long rows,unsigned long K,unsigned long d,float*t){q4_proj_q8(W,x,o,rows,K,d,t);}
void t_quant(const float*x,void*o,unsigned long K){quantize_x_q8_0(x,K,o);}
extern int q4_stop_layer __asm__("q4_stop_layer");
extern int q4_stop_stage __asm__("q4_stop_stage");
extern int q4_stop_stagelayer __asm__("q4_stop_stagelayer");
extern float q4_res[] __asm__("q4_res");
extern float q4_eps __asm__("q4_eps");
extern float q4_emb[] __asm__("q4_emb");
extern float q4_embq[] __asm__("q4_embq");
extern float q4_xn[] __asm__("q4_xn");
extern float q4_li[] __asm__("q4_li");
extern float q4_lo[] __asm__("q4_lo");
extern float q4_gate[] __asm__("q4_gate");
extern float q4_logits[] __asm__("q4_logits");
extern unsigned q4_sel[] __asm__("q4_sel");
extern float q4_w[] __asm__("q4_w");
extern float q4_gt[] __asm__("q4_gt");
extern float q4_up[] __asm__("q4_up");
extern float q4_gu[] __asm__("q4_gu");
extern float q4_down[] __asm__("q4_down");
extern float q4_sh[] __asm__("q4_sh");
extern float q4_guq[] __asm__("q4_guq");
extern float q4_emb[] __asm__("q4_emb");
extern float q4_key[] __asm__("q4_key");
extern float q4_val[] __asm__("q4_val");
extern float q4_gated[] __asm__("q4_gated");
extern float q4_ple_out[] __asm__("q4_ple_out");
extern float q4_qry[] __asm__("q4_qry");
extern float q4_nrm[] __asm__("q4_nrm");
extern float q4_ple_conv[] __asm__("q4_ple_conv");
extern unsigned long q4_ple_rows[] __asm__("q4_ple_rows");
extern float q4_gdn_g[] __asm__("q4_gdn_g");
extern float q4_gdn_beta[] __asm__("q4_gdn_beta");
extern float q4_ba[] __asm__("q4_ba");
extern float q4_co[] __asm__("q4_co");
extern float q4_qkvz[] __asm__("q4_qkvz");
extern float q4_qn[] __asm__("q4_qn");
extern float q4_kn[] __asm__("q4_kn");
extern float q4_conv_seq[] __asm__("q4_conv_seq");
extern float q4_x[] __asm__("q4_x");
extern float q4_xq[] __asm__("q4_xq");
extern float q4_o[] __asm__("q4_o");
extern float q4_inj[] __asm__("q4_inj");
extern unsigned q4_sel[] __asm__("q4_sel");
extern float q4_w[] __asm__("q4_w");
void t_set_stop(int v){ q4_stop_layer = v; q4_stop_stage = 0; q4_stop_stagelayer = 0; }
void t_set_stage(int v){ q4_stop_stage = v; q4_stop_layer = 0; q4_stop_stagelayer = 0; }
void t_set_stagelayer(int v){ q4_stop_stagelayer = v; }
int t_stage(void){ return q4_stop_stage; }
const float* t_res(void){ return q4_res; }
float t_eps(void){ return q4_eps; }
const float* t_xn(void){ return q4_xn; }
const float* t_li(void){ return q4_li; }
const float* t_lo(void){ return q4_lo; }
const float* t_gate(void){ return q4_gate; }
const float* t_logits(void){ return q4_logits; }
const float* t_gt(void){ return q4_gt; }
const float* t_up(void){ return q4_up; }
const float* t_gu(void){ return q4_gu; }
const float* t_down(void){ return q4_down; }
const float* t_sh(void){ return q4_sh; }
const float* t_guq(void){ return q4_guq; }
const float* t_embq(void){ return q4_embq; }
const float* t_val(void){ return q4_val; }
extern float q4_ssm[] __asm__("q4_ssm");
extern unsigned long long q4_ple_h[] __asm__("q4_ple_h");
extern unsigned long long q4_toks[] __asm__("q4_toks");
extern unsigned q4_cells[] __asm__("q4_cells");
extern float q4_scores[] __asm__("q4_scores");
extern float q4_q16[] __asm__("q4_q16");
extern float q4_g16[] __asm__("q4_g16");
extern double q4_inv_freq[] __asm__("q4_inv_freq");
extern float q4_cos[] __asm__("q4_cos");
extern float q4_sin[] __asm__("q4_sin");
extern float q4_kcache[] __asm__("q4_kcache");
extern float q4_vcache[] __asm__("q4_vcache");
extern float q4_ikr_hist[] __asm__("q4_ikr_hist");
extern float q4_ip[] __asm__("q4_ip");
extern float q4_qg[] __asm__("q4_qg");
extern float q4_k[] __asm__("q4_k");
extern float q4_v[] __asm__("q4_v");
extern float q4_iq[] __asm__("q4_iq");
extern float q4_R[] __asm__("q4_R");
extern float q4_attn_o[] __asm__("q4_attn_o");
const float* t_qg(void){ return q4_qg; }
const float* t_k(void){ return q4_k; }
const float* t_v(void){ return q4_v; }
const float* t_iq(void){ return q4_iq; }
const float* t_R(void){ return q4_R; }
const float* t_attn_o(void){ return q4_attn_o; }
const float* t_ssm(void){ return q4_ssm; }
const unsigned long long* t_ple_h(void){ return q4_ple_h; }
const unsigned long long* t_toks(void){ return q4_toks; }
const unsigned* t_cells(void){ return q4_cells; }
const float* t_scores(void){ return q4_scores; }
const float* t_q16(void){ return q4_q16; }
const float* t_g16(void){ return q4_g16; }
const double* t_inv(void){ return q4_inv_freq; }
const float* t_cos(void){ return q4_cos; }
const float* t_sin(void){ return q4_sin; }
const float* t_kcache(void){ return q4_kcache; }
const float* t_vcache(void){ return q4_vcache; }
const float* t_ikr(void){ return q4_ikr_hist; }
const float* t_ip(void){ return q4_ip; }
const float* t_qry(void){ return q4_qry; }
const float* t_key(void){ return q4_key; }
const float* t_gated(void){ return q4_gated; }
const float* t_ple_out(void){ return q4_ple_out; }
const float* t_nrm(void){ return q4_nrm; }
const float* t_emb(void){ return q4_emb; }
const float* t_ple_conv(void){ return q4_ple_conv; }
const unsigned long* t_ple_rows(void){ return q4_ple_rows; }
const float* t_gg(void){ return q4_gdn_g; }
const float* t_gb(void){ return q4_gdn_beta; }
const float* t_ba(void){ return q4_ba; }
const float* t_co(void){ return q4_co; }
const float* t_qkvz(void){ return q4_qkvz; }
const float* t_qn(void){ return q4_qn; }
const float* t_kn(void){ return q4_kn; }
const float* t_conv(void){ return q4_conv_seq; }
const float* t_x(void){ return q4_x; }
const float* t_xq(void){ return q4_xq; }
const float* t_o(void){ return q4_o; }
const float* t_inj(void){ return q4_inj; }
const unsigned* t_sel(void){ return q4_sel; }
const float* t_w(void){ return q4_w; }
"""


class Lib:
    def __init__(self, tmp):
        # Q4_ASFLAGS lets a run rebuild with different .set values, e.g.
        # "-defsym,Q4_TOPK_CELLS=16" to exercise the sparse QSA path early.
        asflags = ["-Wa,-defsym,DARWIN=1"] + [
            "-Wa," + f for f in os.environ.get("Q4_ASFLAGS", "").split()]
        for src, obj in (("q4exp_model.S", "model.o"), ("q4exp.S", "q4exp.o"),
                         ("../../shared/arm64/math.S", "math.o"),
                         ("../../shared/arm64/matmul.S", "matmul.o"),
                         ("attention.S", "attention.o")):
            subprocess.run(["clang", "-arch", "arm64", *asflags,
                            "-x", "assembler", "-c", os.path.join(HERE, src),
                            "-o", str(tmp / obj)], check=True)
        shim = tmp / "shim.c"
        shim.write_text(SHIM)
        dylib = tmp / "libq4exp_model.dylib"
        subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", "-o", str(dylib),
                        *[str(tmp / o) for o in ("model.o", "q4exp.o", "math.o", "matmul.o", "attention.o")],
                        str(shim), "-lSystem"], check=True)
        self.lib = ctypes.CDLL(str(dylib))
        self.lib.t_init.argtypes = [ctypes.c_void_p] * 3
        self.lib.t_init.restype = ctypes.c_int
        self.lib.t_tensor.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.t_tensor.restype = ctypes.c_void_p
        self.lib.t_dtype.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.t_dtype.restype = ctypes.c_uint64
        self.lib.t_rowb.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        self.lib.t_rowb.restype = ctypes.c_uint64
        self.lib.t_deq.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        self.lib.t_proj.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_void_p] + [ctypes.c_uint64] * 3 + [ctypes.c_void_p]
        self.lib.t_quant.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_uint64]
        self.lib.t_forward.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
        self.lib.t_eps.restype = ctypes.c_float
        self.lib.t_set_stop.argtypes = [ctypes.c_int]
        self.lib.t_set_stage.argtypes = [ctypes.c_int]
        self.lib.t_set_stagelayer.argtypes = [ctypes.c_int]
        for name in ("t_res", "t_qry", "t_nrm", "t_ple_conv", "t_embq", "t_guq", "t_emb", "t_key", "t_val", "t_gated", "t_ple_out", "t_ple_rows", "t_logits", "t_gt", "t_up", "t_gu", "t_down", "t_sh", "t_xq", "t_gg", "t_gb", "t_ba", "t_co", "t_qkvz", "t_qn", "t_kn", "t_conv", "t_emb", "t_xn", "t_li", "t_lo", "t_gate", "t_x", "t_o", "t_inj", "t_sel", "t_w", "t_qg", "t_k", "t_v", "t_iq", "t_R", "t_attn_o", "t_ssm", "t_ple_h", "t_toks", "t_cells", "t_scores", "t_q16", "t_g16", "t_inv", "t_cos", "t_sin", "t_kcache", "t_vcache", "t_ikr", "t_ip"):
            getattr(self.lib, name).restype = ctypes.c_void_p


def mmap_file(path):
    f = open(path, "rb")
    return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), f


def main():
    base = os.path.join(ROOT, "models", "qwen4-35b-a3b", "UD-IQ1_S")
    idx_path = os.path.join(base, "qwen4.q4idx")
    main_path = os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf")
    ple_path = os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf")
    idx, fi = mmap_file(idx_path)
    f0, fm = mmap_file(main_path)
    f1, fp = mmap_file(ple_path)
    idx_addr = np.frombuffer(idx, dtype=np.uint8).ctypes.data
    f0_addr = np.frombuffer(f0, dtype=np.uint8).ctypes.data
    f1_addr = np.frombuffer(f1, dtype=np.uint8).ctypes.data
    with tempfile.TemporaryDirectory(prefix="q4exp-model-") as temp:
        lib = Lib(pathlib.Path(temp))
        assert lib.lib.t_init(idx_addr, f0_addr, f1_addr) == 0, "q4_init failed"
        print("PASS q4_init")
        nt = struct.unpack_from("<I", idx, 8)[0]
        # verify every entry's pointer and dtype
        checked = 0
        for i in range(nt):
            role, layer, dtype, ndims = struct.unpack_from("<IIII", idx, 512 + i * 64)
            dims = struct.unpack_from("<4Q", idx, 512 + i * 64 + 16)
            file_id, _, off = struct.unpack_from("<IIQ", idx, 512 + i * 64 + 48)
            want = (f1_addr + 192 if file_id else f0_addr + 11006560) + off
            L = -1 if layer == 0xFFFFFFFF else layer
            got = lib.lib.t_tensor(role, L)
            gd = lib.lib.t_dtype(role, L)
            assert got == want, (i, role, layer, hex(got), hex(want))
            assert gd == dtype, (i, role, layer, gd, dtype)
            K = dims[0]
            rb = lib.lib.t_rowb(dtype, K)
            bv, bb = qq.BLOCK_VALS[dtype], qq.BLOCK_BYTES[dtype]
            assert rb == (K // bv) * bb, (dtype, K, rb)
            checked += 1
        print(f"PASS q4_tensor / q4_tensor_dtype / q4_row_bytes for {checked} tensors")

        # dequant_row dispatch on one row of every quantized dtype
        seen = set()
        for i in range(nt):
            role, layer, dtype, ndims = struct.unpack_from("<IIII", idx, 512 + i * 64)
            dims = struct.unpack_from("<4Q", idx, 512 + i * 64 + 16)
            L = -1 if layer == 0xFFFFFFFF else layer
            if dtype in seen or dtype == 0 or layer != 0:
                continue
            seen.add(dtype)
            K = dims[0]
            if K > 2048:
                continue
            W = lib.lib.t_tensor(role, L)
            got = np.zeros(K, np.float32)
            lib.lib.t_deq(dtype, W, got.ctypes.data, K)
            raw = (f1 if struct.unpack_from("<I", idx, 512 + i * 64 + 48)[0] else f0)[
                (192 if struct.unpack_from("<I", idx, 512 + i * 64 + 48)[0] else 11006560)
                + struct.unpack_from("<Q", idx, 512 + i * 64 + 56)[0]:
                (192 if struct.unpack_from("<I", idx, 512 + i * 64 + 48)[0] else 11006560)
                + struct.unpack_from("<Q", idx, 512 + i * 64 + 56)[0] + (K // qq.BLOCK_VALS[dtype]) * qq.BLOCK_BYTES[dtype]]
            want = qq.dequant_row(raw, dtype, K).astype(np.float32)
            assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), (
                f"dequant dtype={dtype} role={role} layer={layer}: "
                f"{got[:4]} vs {want[:4]}")
            print(f"PASS q4_dequant_row dtype={dtype}: bit-exact ({K} vals)")

        # projection dispatcher on real weight rows (Q8_0 and IQ1_S)
        _fmaf = ctypes.CDLL("/usr/lib/libSystem.B.dylib").fmaf
        _fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
        _fmaf.restype = ctypes.c_float
        def fma32(a, b, c):
            return np.float32(_fmaf(float(a), float(b), float(c)))
        rng = np.random.default_rng(7)
        for role, rows, K, dtype in ((21, 8, 8192, 8), (12, 3, 2048, 19)):
            W = lib.lib.t_tensor(role, 0)
            rb = lib.lib.t_rowb(dtype, K)
            x = rng.normal(0, 0.5, K).astype(np.float32)
            xs = np.maximum(np.abs(x).reshape(-1, 32).max(axis=1) / 127.0, 1e-8).astype(np.float32)
            codes = np.clip(np.rint(x.reshape(-1, 32) / xs[:, None]), -127, 127).astype(np.int8)
            packed = np.concatenate([codes.ravel().view(np.uint8), xs.view(np.uint8)]).copy()
            out = np.zeros(rows, np.float32)
            tmp = np.zeros(K, np.float32)
            lib.lib.t_proj(W, packed.ctypes.data, out.ctypes.data, rows, K, dtype, tmp.ctypes.data)
            q8 = codes.ravel().astype(np.int32)
            want = np.zeros(rows, np.float32)
            start = W - f0_addr
            for r in range(rows):
                raw = f0[start + r * rb: start + (r + 1) * rb]
                if dtype == 8:
                    F = np.float32(0.0)
                    for b in range(K // 32):
                        d = np.frombuffer(raw[34 * b: 34 * b + 2], dtype="<f2")[0]
                        T = int(np.dot(np.frombuffer(raw[34 * b + 2: 34 * b + 34], dtype=np.int8).astype(np.int64),
                                       q8[32 * b: 32 * b + 32]))
                        F = fma32(np.float32(T), np.float32(np.float32(d) * xs[b]), F)
                    want[r] = F
                else:
                    Wf = qq.dequant_row(raw, dtype, K).astype(np.float32)
                    F = np.float32(0.0)
                    for b in range(K // 32):
                        T = np.float32(0.0)
                        for k in range(32):
                            T = fma32(Wf[32 * b + k], np.float32(q8[32 * b + k]), T)
                        F = fma32(T, xs[b], F)
                    want[r] = F
            assert np.array_equal(out.view(np.uint32), want.view(np.uint32)), (
                f"q4_proj_q8 role={role} dtype={dtype}: {out[:4]} vs {want[:4]}")
            print(f"PASS q4_proj_q8 role={role} dtype={dtype} rows={rows} K={K}: bit-exact")
        print("PASS q4exp_model loader + dispatcher + projection")

        # full 40-layer CPU forward parity vs scripts/qwen4_ref.py (token 9707)
        logits = np.zeros(248320, np.float32)
        lib.lib.t_forward(9707, 0, logits.ctypes.data)
        top = np.argsort(logits)[-2:]
        assert int(top[1]) == 10417, f"top1 mismatch: {top}"
        gap = float(logits[top[1]] - logits[top[0]])
        assert abs(gap - 1.7268) < 1e-3, f"top1-top2 gap mismatch: {gap}"
        print(f"PASS q4_forward 40-layer parity: top1=10417 gap={gap:.6f}")

        # multi-token greedy decode (exercises GDN conv/SSM, QSA caches, PLE history)
        # fresh instance: the parity check above already advanced recurrent state
        greedy_dir = pathlib.Path(temp) / "greedy"
        greedy_dir.mkdir()
        lib2 = Lib(greedy_dir)
        assert lib2.lib.t_init(idx_addr, f0_addr, f1_addr) == 0
        ref_ids = [int(x) for x in os.environ.get(
            "Q4_GREEDY_IDS", "10417 313 198 220 2940 25").split()]
        tok, ids = 9707, []
        for pos in range(len(ref_ids)):
            assert lib2.lib.t_forward(tok, pos, logits.ctypes.data) == 0, f"pos {pos} rejected"
            tok = int(np.argmax(logits))
            ids.append(tok)
        assert ids == ref_ids, f"greedy ids {ids} != qwen4_ref.py {ref_ids}"
        print(f"PASS q4_forward greedy decode ({len(ids)} tokens): {' '.join(map(str, ids))}")

        # workspace bound: pos >= Q4_CTX is refused instead of overrunning the caches
        assert lib2.lib.t_forward(9707, 4096, logits.ctypes.data) == -1, "pos bound not enforced"
        print("PASS q4_forward rejects pos >= Q4_CTX")


if __name__ == "__main__":
    main()
