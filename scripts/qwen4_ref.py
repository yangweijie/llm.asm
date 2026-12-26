#!/usr/bin/env python3
"""qwen4_ref.py - NumPy reference forward pass for Qwen4-35B-A3B (qwen4exp) GGUF.

  python3 scripts/qwen4_ref.py MAIN.gguf PLE.gguf "id,id,..." N [--dump DIR]

Greedy-decodes N tokens after the prompt ids and prints the ids with the
top-1/top-2 logit gaps. Adapted from 00-engine/kernels/gfx1032/tools/qwen4_ref.py
(the math follows llama.cpp's qwen4exp.cpp: 4-stream hyper-connections, Gated
DeltaNet with a sigmoid output gate, QSA layers with a gated q and an indexer,
PLE n-gram embeddings at the PLE layers, softmax top-8 MoE plus a sigmoid-gated
shared expert). The IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / BF16 / IQ4_NL decoders
come from scripts/qwen4_quants.py.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_quants as qq                                          # noqa: E402
from export_gguf_qwen3 import GGUFReader                          # noqa: E402


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class GG:
    """mmap-backed GGUF tensor access."""

    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        with open(path, "rb") as f:
            r = GGUFReader(f)
            self.kv = dict(r.metadata)
            self.t = {name: (info.dims, info.ggml_type, r.data_start + info.offset)
                      for name, info in r.tensors.items()}
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def shape(self, name):
        dims = self.t[name][0]
        return int(np.prod(dims)) // dims[0], dims[0]

    def tensor(self, name, r0=0, r1=None):
        """Rows [r0, r1) of a tensor as float32 [rows, cols]."""
        dims, typ, base = self.t[name]
        rows, cols = self.shape(name)
        r1 = rows if r1 is None else r1
        if typ in (0, 1, 30):
            ib = {0: 4, 1: 2, 30: 2}[typ]
            raw = self.mm[base + r0 * cols * ib: base + r1 * cols * ib].tobytes()
            return qq.dequant_rows(raw, typ, r1 - r0, cols).reshape(r1 - r0, cols)
        bv, bb = qq.BLOCK_VALS[typ], qq.BLOCK_BYTES[typ]
        row_bytes = (cols // bv) * bb
        raw = self.mm[base + r0 * row_bytes: base + r1 * row_bytes].tobytes()
        return qq.dequant_rows(raw, typ, r1 - r0, cols).reshape(r1 - r0, cols)


class Qwen4:
    def __init__(self, main, ple):
        g = self.g = GG(main)
        self.p = GG(ple)
        a = "qwen4exp"
        kv = g.kv
        self.L = kv[f"{a}.block_count"] - kv.get(f"{a}.nextn_predict_layers", 0)
        self.D = kv[f"{a}.embedding_length"]
        self.nh = kv[f"{a}.attention.head_count"]
        self.nkv = kv[f"{a}.attention.head_count_kv"]
        self.hd = kv[f"{a}.attention.key_length"]
        self.rdim = kv[f"{a}.rope.dimension_count"]
        self.theta = kv[f"{a}.rope.freq_base"]
        self.eps = kv[f"{a}.attention.layer_norm_rms_epsilon"]
        self.recr = kv[f"{a}.attention.recurrent_layers"]
        self.E = kv[f"{a}.expert_count"]
        self.topk = kv[f"{a}.expert_used_count"]
        self.ff = kv[f"{a}.expert_feed_forward_length"]
        self.hc = kv[f"{a}.hyper_connection.count"]
        self.dk = kv[f"{a}.ssm.state_size"]                 # 128
        self.nkh = kv[f"{a}.ssm.group_count"]               # 16 q/k heads
        self.nvh = kv[f"{a}.ssm.time_step_rank"]            # 32 v heads
        self.kconv = kv[f"{a}.ssm.conv_kernel"]
        self.ple_layers = kv[f"{a}.ple.layers"]
        self.ple_n = kv[f"{a}.ple.ngram_size"]
        self.ple_per = kv[f"{a}.ple.heads_per_ngram"]
        self.ple_kern = kv[f"{a}.ple.conv_kernel"]
        self.ple_eos = kv[f"{a}.ple.eos_token_id"]
        self.ple_mult = kv[f"{a}.ple.layer_multipliers"]
        self.ple_off = kv[f"{a}.ple.head_offsets"]
        self.ple_voc = kv[f"{a}.ple.head_vocab_sizes"]
        self.ple_hd = kv[f"{a}.embedding_length_per_layer_input"]
        self.topk_cells = int(os.environ.get("QSA_TOPK", kv[f"{a}.attention.indexer.top_k"]))
        self.ikr, self.ikp = {}, {}
        self.cache = {}
        self.toks = []
        self.kv = {}
        self.conv = {}
        self.ssm = {}
        self.ple_hist = {}

    def W(self, name):
        if name not in self.cache:
            self.cache[name] = self.g.tensor(name)
        return self.cache[name]

    def mm(self, x, name):
        return (self.W(name) @ x.astype(np.float32)).astype(np.float64)

    def vec(self, name):
        return self.g.tensor(name).reshape(-1).astype(np.float64)

    def expert(self, name, e, x):
        dims = self.g.t[name][0]
        n = int(np.prod(dims[1:])) // dims[-1]
        w = self.g.tensor(name, e * n, (e + 1) * n)
        return (w @ x.astype(np.float32)).astype(np.float64)

    # ---- hyper-connections
    def hc_mix(self, res, pre):
        D, hc = self.D, self.hc
        xn = rms(res.reshape(hc, D), self.vec(pre + "norm.weight").reshape(hc, D), self.eps).reshape(-1)
        if pre + "down_inject.weight" in self.g.t:
            li = self.mm(xn, pre + "down_inject.weight") / hc
            lo, inj = li[:-hc], li[-hc:]
        else:
            lo, inj = self.mm(xn, pre + "down.weight") / hc, None
        gate = self.mm(silu(lo), pre + "up.weight")
        mixed = (xn * sigmoid(gate)).reshape(hc, D).mean(axis=0)
        return mixed, inj

    def hc_combine(self, res, out, inj):
        w = 2.0 * sigmoid(inj)
        return (res.reshape(self.hc, self.D) + w[:, None] * out[None, :]).reshape(-1)

    # ---- PLE
    def ple_rows(self):
        t = self.toks
        ctx = [t[-1]]
        cut = False
        for s in range(1, self.ple_n):
            tok = None if cut or len(t) - 1 - s < 0 else t[-1 - s]
            cut = cut or tok is None or tok == self.ple_eos
            ctx.append(self.ple_eos if cut else tok)
        rows = []
        M = (1 << 64) - 1
        for n in range(2, self.ple_n + 1):
            mixed = (ctx[0] * self.ple_mult[0]) & M
            for j in range(1, n):
                mixed ^= (ctx[j] * self.ple_mult[j]) & M
            for gi in range(self.ple_per):
                h = (n - 2) * self.ple_per + gi
                rows.append(mixed % self.ple_voc[h] + self.ple_off[h])
        return rows

    def ple(self, res, l):
        D, hc = self.D, self.hc
        pre = f"blk.{l}."
        emb = np.concatenate([self.p.tensor("per_layer_token_embd.weight", r, r + 1)[0]
                              for r in self.ple_rows()])
        key = self.mm(emb, pre + "ple_key.weight")
        val = self.mm(emb, pre + "ple_value.weight")
        key = rms(key.reshape(hc, D), self.vec(pre + "ple_norm_key.weight").reshape(hc, D), self.eps)
        qry = rms(res.reshape(hc, D), self.vec(pre + "ple_norm_query.weight").reshape(hc, D), self.eps)
        s = (key * qry).sum(axis=1) / np.sqrt(D)
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = val[None, :] * gate[:, None]                       # [hc, D]
        nrm = rms(gated, self.vec(pre + "ple_norm_conv.weight").reshape(hc, D), self.eps).reshape(-1)
        hist = self.ple_hist.setdefault(l, np.zeros(((self.ple_kern - 1) * self.ple_n, hc * D)))
        seq = np.concatenate([hist, nrm[None, :]])                 # oldest first, current last
        w = self.g.tensor(pre + "ple_conv1d.weight").reshape(hc * D, self.ple_kern)
        out = np.zeros(hc * D)
        K = self.ple_kern
        for k in range(K):
            out += w[:, k] * seq[len(seq) - 1 - (K - 1 - k) * self.ple_n]
        self.ple_hist[l] = seq[1:]
        return res + gated.reshape(-1) + silu(out)

    # ---- token mixers
    def gdn(self, x, l):
        pre = f"blk.{l}."
        dk, nkh, nvh = self.dk, self.nkh, self.nvh
        qkvz = self.mm(x, pre + "attn_qkv_gate.weight")
        nz = dk * nvh
        qkv, z = qkvz[:-nz], qkvz[-nz:]
        ba = self.mm(x, pre + "ssm_beta_alpha.weight")
        beta = sigmoid(ba[:nvh])
        g = softplus(ba[nvh:] + self.vec(pre + "ssm_dt.bias")) * self.vec(pre + "ssm_a")
        C = qkv.shape[0]
        st = self.conv.setdefault(l, np.zeros((self.kconv - 1, C)))
        seq = np.concatenate([st, qkv[None, :]])
        w = self.g.tensor(pre + "ssm_conv1d.weight").reshape(C, self.kconv)
        co = silu((seq.T * w).sum(axis=1))
        self.conv[l] = seq[1:]
        q = co[:dk * nkh].reshape(nkh, dk)
        k = co[dk * nkh:2 * dk * nkh].reshape(nkh, dk)
        v = co[2 * dk * nkh:].reshape(nvh, dk)
        q = q / np.maximum(np.sqrt((q * q).sum(axis=1, keepdims=True)), self.eps)
        k = k / np.maximum(np.sqrt((k * k).sum(axis=1, keepdims=True)), self.eps)
        S = self.ssm.setdefault(l, np.zeros((nvh, dk, dk)))
        o = np.empty((nvh, dk))
        for h in range(nvh):
            kh = h % nkh
            Sh = S[h] * np.exp(g[h])
            mem = k[kh] @ Sh
            delta = (v[h] - mem) * beta[h]
            Sh = Sh + np.outer(k[kh], delta)
            o[h] = (q[kh] @ Sh) / np.sqrt(dk)
            S[h] = Sh
        o = rms(o, self.vec(pre + "ssm_norm.weight"), self.eps) * sigmoid(z.reshape(nvh, dk))
        return self.mm(o.reshape(-1), pre + "ssm_out.weight")

    def rope(self, t, pos):
        half = self.rdim // 2
        inv = self.theta ** (-np.arange(half) * 2.0 / self.rdim)
        c, s = np.cos(pos * inv), np.sin(pos * inv)
        a, b = t[..., :half].copy(), t[..., half:self.rdim].copy()
        out = t.copy()
        out[..., :half] = a * c - b * s
        out[..., half:self.rdim] = a * s + b * c
        return out

    def attn(self, x, l, pos):
        pre = f"blk.{l}."
        hd, nh, nkv = self.hd, self.nh, self.nkv
        qg = self.mm(x, pre + "attn_q.weight").reshape(nh, 2 * hd)
        q, gate = qg[:, :hd], qg[:, hd:]
        k = self.mm(x, pre + "attn_k.weight").reshape(nkv, hd)
        v = self.mm(x, pre + "attn_v.weight").reshape(nkv, hd)
        q = self.rope(rms(q, self.vec(pre + "attn_q_norm.weight"), self.eps), pos)
        k = self.rope(rms(k, self.vec(pre + "attn_k_norm.weight"), self.eps), pos)
        K, V = self.kv.setdefault(l, ([], []))
        K.append(k)
        V.append(v)
        cells = self.qsa_cells(x, l, pos)
        Ka, Va = np.stack(K)[cells], np.stack(V)[cells]
        o = np.empty((nh, hd))
        grp = nh // nkv
        for h in range(nh):
            sc = Ka[:, h // grp, :] @ q[h] / np.sqrt(hd)
            p = np.exp(sc - sc.max())
            p /= p.sum()
            o[h] = p @ Va[:, h // grp, :]
        o = o * sigmoid(gate)
        return self.mm(o.reshape(-1), pre + "attn_output.weight")

    def qsa_cells(self, x, l, pos):
        pre = f"blk.{l}.indexer."
        iq = self.mm(x, pre + "q_proj.weight").reshape(-1, 128)
        iq = self.rope(rms(iq, self.vec(pre + "q_norm.weight"), self.eps), pos)
        R = self.ikr.setdefault(l, [])
        P = self.ikp.setdefault(l, [])
        R.append(self.mm(x, pre + "k_proj.weight"))
        if pos % 4 == 3:
            pk = (R[-4] + R[-3] + R[-2] + R[-1]) / 4
            P.append(self.rope(rms(pk, self.vec(pre + "k_norm.weight"), self.eps), pos - 3))
        nv, ntop = (pos + 1) // 4, self.topk_cells // 4
        if nv <= ntop:
            return np.arange(pos + 1)
        sc = np.maximum(np.stack(P) @ iq.T, 0).sum(axis=1)
        top = np.sort(np.argsort(-sc, kind="stable")[:ntop])
        return np.concatenate([(4 * top[:, None] + np.arange(4)).ravel(), np.arange(4 * nv, pos + 1)])

    def moe(self, x, l):
        pre = f"blk.{l}."
        logits = self.mm(x, pre + "ffn_gate_inp.weight")
        p = np.exp(logits - logits.max())
        p /= p.sum()
        sel = np.argsort(-p, kind="stable")[:self.topk]
        w = p[sel] / p[sel].sum()
        out = np.zeros(self.D)
        for e, we in zip(sel, w):
            gt = self.expert(pre + "ffn_gate_exps.weight", e, x)
            up = self.expert(pre + "ffn_up_exps.weight", e, x)
            out += we * self.expert(pre + "ffn_down_exps.weight", e, silu(gt) * up)
        gt = self.mm(x, pre + "ffn_gate_shexp.weight")
        up = self.mm(x, pre + "ffn_up_shexp.weight")
        sh = self.mm(silu(gt) * up, pre + "ffn_down_shexp.weight")
        sg = sigmoid(self.vec(pre + "ffn_gate_inp_shexp.weight") @ x)
        return out + sg * sh, sel, w

    def step(self, tok, dump=None):
        pos = len(self.toks)
        self.toks.append(tok)
        e = self.g.tensor("token_embd.weight", tok, tok + 1)[0].astype(np.float64)
        res = np.tile(e, self.hc)
        for l in range(self.L):
            if l in self.ple_layers:
                res = self.ple(res, l)
            x, inj = self.hc_mix(res, f"blk.{l}.hc_attn_")
            o = self.gdn(x, l) if self.recr[l] else self.attn(x, l, pos)
            if dump:
                np.save(os.path.join(dump, f"xa{l:02d}.npy"), x.astype(np.float32))
                np.save(os.path.join(dump, f"ia{l:02d}.npy"), np.asarray(inj, np.float32))
                np.save(os.path.join(dump, f"oa{l:02d}.npy"), o.astype(np.float32))
            res = self.hc_combine(res, o, inj)
            x, inj = self.hc_mix(res, f"blk.{l}.hc_ffn_")
            o, sel, w = self.moe(x, l)
            if dump:
                np.save(os.path.join(dump, f"xf{l:02d}.npy"), x.astype(np.float32))
                np.save(os.path.join(dump, f"of{l:02d}.npy"), o.astype(np.float32))
                np.save(os.path.join(dump, f"w{l:02d}.npy"), np.asarray(w, np.float32))
            res = self.hc_combine(res, o, inj)
            if dump:
                np.save(os.path.join(dump, f"res{l:02d}.npy"), res.astype(np.float32))
                np.save(os.path.join(dump, f"sel{l:02d}.npy"), np.array(sel))
        self.last_res = res
        x, _ = self.hc_mix(res, "output_hc_")
        return self.mm(x, "output.weight")

    def mtp_draft(self, res_in, tok, pos):
        """Qwen4 MTP (nextn) draft head.

        `res_in` is the trunk residual after blk.39 for the token at pos-1;
        `tok` is fed at KV position `pos`. Returns draft logits for pos+1.
        """
        pre = "blk.40."
        e = self.g.tensor("token_embd.weight", tok, tok + 1)[0].astype(np.float64)
        e2 = rms(e, self.vec(pre + "nextn.enorm.weight"), self.eps)
        h2 = rms(res_in.reshape(self.hc, self.D),
                 self.vec(pre + "nextn.hnorm.weight").reshape(self.hc, self.D), self.eps)
        eh = np.concatenate([np.tile(e2, (self.hc, 1)), h2], axis=1)  # [4, 4096]
        R = self.mm(eh.T, pre + "nextn.eh_proj.weight").T.reshape(-1)
        x, inj = self.hc_mix(R, pre + "hc_attn_")
        R = self.hc_combine(R, self.attn(x, 40, pos), inj)
        x, inj = self.hc_mix(R, pre + "hc_ffn_")
        R = self.hc_combine(R, self.moe(x, 40)[0], inj)
        x, _ = self.hc_mix(R, pre + "nextn.hc_head_")
        return self.mm(x, "output.weight")


def main():
    m = Qwen4(sys.argv[1], sys.argv[2])
    toks = [int(t) for t in sys.argv[3].split(",")]
    n = int(sys.argv[4])
    dump = sys.argv[sys.argv.index("--dump") + 1] if "--dump" in sys.argv else None
    if dump:
        os.makedirs(dump, exist_ok=True)
    for i, t in enumerate(toks):
        logits = m.step(t, dump if i == 0 else None)
    out, gaps = [], []
    for i in range(n):
        top = np.argsort(logits)[-2:]
        out.append(int(top[1]))
        gaps.append(float(logits[top[1]] - logits[top[0]]))
        print(f"tok {out[-1]} gap {gaps[-1]:.3f}", flush=True)
        if i + 1 < n:
            logits = m.step(out[-1])
    print("ref ids:", " ".join(map(str, out)))
    print("top1-top2 gaps:", " ".join(f"{g:.3f}" for g in gaps))


if __name__ == "__main__":
    main()
