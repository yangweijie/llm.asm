#!/usr/bin/env python3
"""Full 32-layer single-token decode reference for Ternary-Bonsai-2-4B-PTQ1_0.

Pure numpy float32; weights are dequantized on demand from a read-only GGUF mmap
(never materialized as a whole).  This module is the layer-by-layer numerical
reference for the Metal kernels, following
``01-qwen3-inference/arm64/metal/QWEN35_BONSAI_SPEC.md`` (F1-F9):

  * 24 GDN layers (il != 3,7,...,31) + 8 full-attention layers (il = 3,7,...,31)
  * RMS = RMS * w (no +1), eps = 1e-6; GDN q/k l2norm = u / max(||u||_2, 1e-6)
  * Hadamard activation order: FWD_2560 (2560-wide weights),
    FWD_4096 (ssm_out / attn_output, ssm_out after PERM_GDN), FWD_9216 (ffn_down);
    alpha/beta use raw hn; embedding lookup uses INV_2560; tied output head
  * full attention: per-head [q256|gate256], per-head q/k RMS, 64-dim NEOX RoPE
    pairs (i, i+32) with freq base 1e7, GQA 4:1 scale 0.0625,
    sigmoid(gate) before FWD_4096 + attn_output
  * GDN: conv4 + silu, q/k 16-head l2norm, hv % 16 k-head mapping,
    S *= exp(g) -> d = (v - S*k) * beta -> S += k (x) d -> o = (S*q)/sqrt(128),
    per-head RMS * ssm_norm then silu(z) gate, PERM_GDN + FWD_4096 + ssm_out

Usage:
    python3 -I 01-qwen3-inference/arm64/metal/qwen35_ref.py --verify
"""
from __future__ import annotations

import argparse
import mmap
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen35_gguf  # noqa: E402
import qwen35_hadamard  # noqa: E402

DEFAULT_GGUF = qwen35_gguf.DEFAULT_GGUF
DEFAULT_REF = Path("/tmp/q35_probe/recheck_gpu.bin")
EPS = np.float32(1e-6)
SQRT128_INV = np.float32(1.0 / np.sqrt(128.0))
KQ_SCALE = np.float32(0.0625)
ROPE_BASE = 1e7
PROMPT_IDS = [
    248045, 846, 198, 44240, 15131, 303, 220, 20, 4105, 13,
    248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271,
]
WANT_TOP5 = [9419, 12675, 44240, 18103, 8160]
WANT_STEP1 = 1017
_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)


def rms(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Standard RMS * w (no +1), float32 with eps=1e-6."""
    v = np.asarray(v, dtype=np.float32)
    r = np.float32(1.0) / np.sqrt(np.mean(v * v, dtype=np.float32) + EPS)
    return (v * r) * w


def rms_rows(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per-row RMS * w along the trailing axis."""
    r = np.float32(1.0) / np.sqrt(np.mean(v * v, axis=-1, keepdims=True, dtype=np.float32) + EPS)
    return (v * r) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


def softplus(x: np.ndarray) -> np.ndarray:
    """ggml/src/ggml-cpu/unary-ops.cpp:80-82 (branch at x > 20)."""
    return np.where(x > 20.0, x, np.log1p(np.exp(x))).astype(np.float32)


def l2norm_rows(u: np.ndarray) -> np.ndarray:
    """u / max(||u||_2, 1e-6); eps is OUTSIDE the sqrt."""
    n = np.sqrt(np.sum(u * u, axis=-1, keepdims=True, dtype=np.float32))
    return u / np.maximum(n, EPS)


class BonsaiWeights:
    """Read-only mmap over the GGUF data section with on-demand dequantization."""

    def __init__(self, path: str | os.PathLike = DEFAULT_GGUF):
        self.path = Path(path)
        self.reader = qwen35_gguf.GGUFReader(self.path)
        self.kv = self.reader.kv
        self.by_name = self.reader.by_name
        self.data_start = self.reader.data_start
        self._file = open(self.path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.addr = np.frombuffer(self._mm, dtype=np.uint8, count=self.reader.size)
        self.hadamard = qwen35_hadamard.BonsaiHadamard(sign_values=self.kv["prism.hadamard.sign_values"])
        self._f32_cache: dict[str, np.ndarray] = {}

    def close(self):
        del self.addr
        self._mm.close()
        self._file.close()
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def raw(self, name: str) -> np.ndarray:
        info = self.by_name[name]
        off = self.data_start + info.offset
        return self.addr[off:off + info.packed_bytes]

    def f32(self, name: str) -> np.ndarray:
        """F32 tensor in GGUF element order reshaped to (rows, K)."""
        if name not in self._f32_cache:
            info = self.by_name[name]
            if info.dtype != qwen35_gguf.GGML_F32:
                raise ValueError(f"{name} is not F32 (dtype={info.dtype})")
            self._f32_cache[name] = np.frombuffer(self.raw(name), dtype="<f4").reshape(
                tuple(reversed(info.dims))
            ).copy()
        return self._f32_cache[name]

    def ptq1_0_gemv(self, name: str, x: np.ndarray, row_chunk: int = 1024) -> np.ndarray:
        """W_f @ x for a PTQ1_0 (dtype 143) weight, dequantized on demand.

        GGUF dims are [K, rows] with dims[0]=K fastest, so the logical matrix is
        (rows, K).  For a 128-weight block, W_b[j] = d_b * (xi_j - 1) with
        xi_j in {0,1,2}; the block dot is d_b * (sum_j xi_j * x_j - sum_j x_j).
        This computes the dot directly from the packed trit digits, avoiding the
        18x expansion of materializing a full float32 weight matrix.
        """
        x = np.ascontiguousarray(x, dtype=np.float32)
        info = self.by_name[name]
        if info.dtype != qwen35_gguf.GGML_PTQ1_0:
            raise ValueError(f"{name} is not PTQ1_0 (dtype={info.dtype})")
        rows, k = info.shape
        if x.shape != (k,):
            raise ValueError(f"{name}: x shape {x.shape} != ({k},)")
        nbk = k // 128
        blk = self.raw(name).reshape(rows * nbk, 28)
        bits = blk[:, 26].astype(np.uint16) | (blk[:, 27].astype(np.uint16) << 8)
        with np.errstate(invalid="ignore"):
            d = bits.view(np.float16).astype(np.float32)
        qs = blk[:, 0:24].astype(np.uint16)
        qh = blk[:, 24:26].astype(np.uint16)
        xi = np.empty((rows * nbk, 128), dtype=np.uint8)
        for n in range(5):
            q = (qs * _POW3[n]) & 0xFF
            xi[:, 16 * n:16 * n + 16] = (q[:, 0:16] * 3) >> 8
            xi[:, 80 + 8 * n:88 + 8 * n] = (q[:, 16:24] * 3) >> 8
            if n < 4:
                qh_n = (qh * _POW3[n]) & 0xFF
                xi[:, 120 + 2 * n:122 + 2 * n] = (qh_n * 3) >> 8
        xi = xi.reshape(rows, nbk, 128)
        d = d.reshape(rows, nbk)
        xb = x.reshape(nbk, 128)
        xsum = xb.sum(axis=1)
        out = np.empty(rows, dtype=np.float32)
        for i in range(0, rows, row_chunk):
            j = min(i + row_chunk, rows)
            a = xi[i:j].astype(np.float32)
            acc = np.einsum("rnb,nb->rn", a, xb, optimize=True) - xsum[None, :]
            acc *= d[i:j]
            out[i:j] = acc.sum(axis=1)
        return out

    def dequant_row(self, name: str, row: int) -> np.ndarray:
        """One PTQ1_0 row (used for the embedding table lookup)."""
        info = self.by_name[name]
        k = info.dims[0]
        rb = (k // 128) * 28
        off = self.data_start + info.offset + row * rb
        return qwen35_hadamard.dequant_row_ptq1_0(self._mm[off:off + rb], k)


class BonsaiDecoder:
    """Full single-token autoregressive decoder (stateful)."""

    N_LAYER = 32
    N_EMBD = 2560
    N_FF = 9216
    N_Q_HEAD = 16
    N_KV_HEAD = 4
    HEAD_DIM = 256
    N_ROT = 64
    D_STATE = 128
    N_V_HEAD = 32
    N_K_HEAD = 16
    CTX = 512

    def __init__(self, weights: BonsaiWeights):
        self.w = weights
        h = weights.hadamard
        self.FWD = h.FWD
        self.INV = h.INV
        self.FWD_2560 = h.FWD_2560
        self.FWD_4096 = h.FWD_4096
        self.FWD_9216 = h.FWD_9216
        self.INV_2560 = h.INV_2560
        self.PERM_GDN = h.PERM_GDN
        self.output_norm = weights.f32("output_norm.weight")
        self.attn_norm = [weights.f32(f"blk.{il}.attn_norm.weight") for il in range(32)]
        self.post_attn_norm = [weights.f32(f"blk.{il}.post_attention_norm.weight") for il in range(32)]
        # All 24 GDN layers in compact slot order gdn = il - (il+1)//4.
        self.gdn_layers = [il for il in range(32) if (il + 1) % 4 != 0]
        self.full_layers = [il for il in range(32) if (il + 1) % 4 == 0]
        assert len(self.gdn_layers) == 24 and len(self.full_layers) == 8
        self.gdn_slot = {il: g for g, il in enumerate(self.gdn_layers)}
        self.full_slot = {il: q for q, il in enumerate(self.full_layers)}
        self.conv_state = np.zeros((24, 3, 8192), dtype=np.float32)
        # j-contiguous layout S[hv][i][j] -> hv*16384 + i*128 + j (spec §4.2).
        self.ssm_state = np.zeros((24, 32, 128, 128), dtype=np.float32)
        self.kcache = np.zeros((8, self.CTX, 4, 256), dtype=np.float32)
        self.vcache = np.zeros((8, self.CTX, 4, 256), dtype=np.float32)
        self.pos = 0
        self.dump_dir: str | None = None

    def _dump(self, name: str, a: np.ndarray):
        if self.dump_dir is not None and self.pos < 2:
            np.asarray(a, dtype=np.float32).tofile(os.path.join(self.dump_dir, f"p{self.pos}_{name}.bin"))

    def embed(self, tok: int) -> np.ndarray:
        z = self.w.dequant_row("token_embd.weight", tok)
        return self.INV_2560(z)

    @staticmethod
    def _rope_table(pos: int) -> tuple[np.ndarray, np.ndarray]:
        i = np.arange(32, dtype=np.float64)
        a = pos * np.power(ROPE_BASE, -i / 32.0)
        return np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)

    @staticmethod
    def _rotate_half64(v: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        """NEOX half rotation on the first 64 dims, pairs (i, i+32)."""
        out = v.copy()
        a = out[..., 0:32].copy()
        b = out[..., 32:64].copy()
        out[..., 0:32] = a * cos - b * sin
        out[..., 32:64] = a * sin + b * cos
        return out

    def _gdn_layer(self, il: int, hn: np.ndarray) -> np.ndarray:
        w = self.w
        p = f"blk.{il}."
        g = self.gdn_slot[il]
        if il == 0:
            self._dump("attn_norm-0", hn)
        hx = self.FWD_2560(hn)
        qkv = w.ptq1_0_gemv(p + "attn_qkv.weight", hx)
        z = w.ptq1_0_gemv(p + "attn_gate.weight", hx)
        if il == 0:
            self._dump("linear_attn_qkv_mixed-0", qkv)
            self._dump("z-0", z)
        b = w.f32(p + "ssm_beta.weight") @ hn
        a = w.f32(p + "ssm_alpha.weight") @ hn
        ssm_a = w.f32(p + "ssm_a")
        dt_bias = w.f32(p + "ssm_dt.bias")
        with np.errstate(over="ignore"):
            beta = sigmoid(b)
            gdecay = ssm_a * softplus(a + dt_bias)

        # 4-tap causal depthwise conv: win[c] = (st[0], st[1], st[2], qkv[c]).
        st = self.conv_state[g]
        win = np.concatenate((st, qkv[None, :]), axis=0).T  # (8192, 4)
        conv_raw = np.sum(win * w.f32(p + "ssm_conv1d.weight"), axis=1)
        conv_out = silu(conv_raw)
        if il == 0:
            self._dump("conv_output_raw-0", conv_raw)
            self._dump("conv_output_silu-0", conv_out)
        st[0], st[1], st[2] = st[1], st[2], qkv.copy()

        q = l2norm_rows(conv_out[0:2048].reshape(16, 128))
        k = l2norm_rows(conv_out[2048:4096].reshape(16, 128))
        if il == 0:
            self._dump("qk_conv_l2-0", np.concatenate((q, k), axis=0))
        v = conv_out[4096:8192].reshape(32, 128)
        o = np.empty((32, 128), dtype=np.float32)
        with np.errstate(under="ignore"):
            e = np.exp(gdecay)
        S = self.ssm_state[g]
        for hv in range(32):
            hk = hv % 16
            Sh = S[hv]
            Sh *= e[hv]
            sk = Sh.T @ k[hk]
            d = (v[hv] - sk) * beta[hv]
            Sh += np.outer(k[hk], d)
            o[hv] = (Sh.T @ q[hk]) * SQRT128_INV

        r = np.float32(1.0) / np.sqrt(np.mean(o * o, axis=-1, keepdims=True, dtype=np.float32) + EPS)
        u = (silu(z.reshape(32, 128)) * (o * r * w.f32(p + "ssm_norm.weight")[None, :])).reshape(4096)
        if il == 0:
            self._dump("final_output-0", u)
        ho = self.FWD_4096(self.PERM_GDN(u))
        delta = w.ptq1_0_gemv(p + "ssm_out.weight", ho)
        if il == 0:
            self._dump("linear_attn_out-0", delta)
        return delta

    def _full_layer(self, il: int, hn: np.ndarray, pos: int) -> np.ndarray:
        w = self.w
        p = f"blk.{il}."
        q = self.full_slot[il]
        hx = self.FWD_2560(hn)
        qg = w.ptq1_0_gemv(p + "attn_q.weight", hx).reshape(16, 512)
        kk = w.ptq1_0_gemv(p + "attn_k.weight", hx).reshape(4, 256)
        vv = w.ptq1_0_gemv(p + "attn_v.weight", hx).reshape(4, 256)
        qh = qg[:, 0:256]
        gate = qg[:, 256:512]
        qh = rms_rows(qh, w.f32(p + "attn_q_norm.weight"))
        kk = rms_rows(kk, w.f32(p + "attn_k_norm.weight"))
        if il == 3:
            self._dump("Qcur_normed-3", qh)
            self._dump("Kcur_normed-3", kk)
        cos, sin = self._rope_table(pos)
        qh = self._rotate_half64(qh, cos, sin)
        kk = self._rotate_half64(kk, cos, sin)
        # Reference KV cache is F16 (src/llama-context.cpp:4593-4594); K after RoPE.
        self.kcache[q, pos] = kk.astype(np.float16).astype(np.float32)
        self.vcache[q, pos] = vv.astype(np.float16).astype(np.float32)
        K = self.kcache[q, :pos + 1]
        V = self.vcache[q, :pos + 1]
        o = np.empty((16, 256), dtype=np.float32)
        for h in range(16):
            kv = h // 4
            s = (K[:, kv, :] @ qh[h]) * KQ_SCALE
            s -= s.max()
            p_w = np.exp(s)
            p_w /= p_w.sum()
            o[h] = p_w @ V[:, kv, :]
        if il == 3:
            self._dump("Qcur-3", qh)
            self._dump("Kcur-3", kk)
            self._dump("Vcur-3", vv)
            self._dump("attn_pregate-3", o.reshape(4096))
        o_flat = (o.reshape(4096) * sigmoid(gate.reshape(4096))).astype(np.float32)
        if il == 3:
            self._dump("attn_gated-3", o_flat)
        ho = self.FWD_4096(o_flat)
        delta = w.ptq1_0_gemv(p + "attn_output.weight", ho)
        if il == 3:
            self._dump("attn_output-3", delta)
        return delta

    def step(self, tok: int, pos: int | None = None) -> np.ndarray:
        """Run one token step and return the full 248320-dim logits."""
        if pos is None:
            pos = self.pos
        assert pos == self.pos and pos < self.CTX, (pos, self.pos)
        w = self.w
        x = self.embed(tok)
        self._dump("model.input_embed", x)
        for il in range(self.N_LAYER):
            hn = rms(x, self.attn_norm[il])
            if (il + 1) % 4 == 0:
                delta = self._full_layer(il, hn, pos)
            else:
                delta = self._gdn_layer(il, hn)
            x = x + delta
            x_res = x
            hn2 = rms(x, self.post_attn_norm[il])
            hx2 = self.FWD_2560(hn2)
            g9 = w.ptq1_0_gemv(f"blk.{il}.ffn_gate.weight", hx2)
            u9 = w.ptq1_0_gemv(f"blk.{il}.ffn_up.weight", hx2)
            gu = silu(g9) * u9
            hgu = self.FWD_9216(gu)
            x = x_res + w.ptq1_0_gemv(f"blk.{il}.ffn_down.weight", hgu)
        hn_final = rms(x, self.output_norm)
        self._dump("result_norm", hn_final)
        y = self.FWD_2560(hn_final)
        logits = w.ptq1_0_gemv("token_embd.weight", y)
        self.pos += 1
        return logits


def compare(name: str, got: np.ndarray, ref: np.ndarray, want_argmax: int,
            want_top5: list[int] | None = None) -> dict:
    d = np.abs(got - ref)
    arg = int(np.argmax(got))
    top5 = np.argsort(got)[-5:][::-1].tolist()
    stats = {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "argmax": arg,
        "top5": top5,
        "ref_argmax": int(np.argmax(ref)),
    }
    ok = (
        got.shape == ref.shape == (248320,)
        and stats["max_abs"] <= 0.10
        and stats["mean_abs"] <= 0.02
        and arg == want_argmax
        and (want_top5 is None or set(top5) == set(want_top5))
    )
    print(f"[{name}] max|d|={stats['max_abs']:.8f} mean|d|={stats['mean_abs']:.8f} "
          f"argmax={arg} (want {want_argmax}) top5={top5} ok={ok}")
    return stats | {"ok": ok}


def verify(gguf: str | os.PathLike = DEFAULT_GGUF, ref: str | os.PathLike = DEFAULT_REF,
           ids: list[int] | None = None, save: str | os.PathLike | None = None,
           dump_dir: str | os.PathLike | None = None) -> int:
    ref = Path(ref)
    ref_step1 = Path(str(ref) + ".step1")
    if not ref.is_file() or not ref_step1.is_file():
        print(f"missing reference logits: {ref} / {ref_step1}", file=sys.stderr)
        return 2
    ids = PROMPT_IDS if ids is None else list(ids)
    t0 = time.perf_counter()
    with BonsaiWeights(gguf) as w:
        a = w.reader.verify_offsets()
        print(f"GGUF: n_kv={a['n_kv']} n_tensors={a['n_tensors']} data_start={a['data_start']} "
              f"payload={a['payload_bytes']} offset_errors={a['offset_mismatches']}")
        assert a["offset_mismatches"] == 0 and a["n_tensors"] == 426
        dec = BonsaiDecoder(w)
        dec.dump_dir = str(dump_dir) if dump_dir is not None else None
        logits = None
        for pos, tok in enumerate(ids):
            logits = dec.step(tok, pos)
            if pos == len(ids) - 1:
                print(f"prompt step {pos} tok={tok} elapsed={time.perf_counter() - t0:.1f}s")
        ref0 = np.fromfile(ref, dtype=np.float32)
        c0 = compare("prompt", logits, ref0, 9419 if ids is None else int(np.argmax(ref0)),
                     WANT_TOP5 if ids is None else None)
        step1 = dec.step(int(np.argmax(logits)), len(ids))
        ref1 = np.fromfile(ref_step1, dtype=np.float32)
        c1 = compare("step1", step1, ref1, WANT_STEP1 if ids is None else int(np.argmax(ref1)))
        if save is not None:
            logits.tofile(str(save))
            step1.tofile(str(save) + ".step1")
        print(f"total elapsed={time.perf_counter() - t0:.1f}s")
        return 0 if (c0["ok"] and c1["ok"]) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="run the full 19-id + step1 logits gate")
    ap.add_argument("--gguf", default=str(DEFAULT_GGUF))
    ap.add_argument("--ref", default=str(DEFAULT_REF), help="reference last-position logits .bin")
    ap.add_argument("--ids", default=None, help="comma-separated prompt ids (default: the 19-id gate)")
    ap.add_argument("--save", default=None, help="optional path prefix to save computed logits")
    ap.add_argument("--dump-dir", default=None, help="optional dir for pos 0/1 intermediate dumps")
    args = ap.parse_args()
    if not args.verify:
        ap.print_help()
        return 2
    ids = [int(x) for x in args.ids.split(",")] if args.ids else None
    return verify(args.gguf, args.ref, ids, args.save, args.dump_dir)


if __name__ == "__main__":
    raise SystemExit(main())
