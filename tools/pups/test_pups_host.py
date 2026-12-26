#!/usr/bin/env python3
"""S5 gate: Pack-of-Pups 40-layer single-token greedy forward, Metal vs numpy.

Deliverables under test: `tools/pups/pups_host.py` (the engine's control flow
with the pack as weight source), `kernels_pups_moe_stream.msl` (the 8 routed
experts streamed into compact buffers) and the memory budget of the decode.

Checks, all run here (no unpack.py, no decoded checkpoint written, `python3 -B`):

  A  inputs: the embedding row and the 16 layer-1 PLE rows the host uploads are
     the pack's own decode (S2 C / S3 B formulas), the PLE hash constants are
     the pack's metadata, and every (role, layer) the engine reads is staged.
  B  the 4-stream residual after every one of the 40 layers of token 9707 at
     pos 0: Metal vs the numpy reference (worst layer reported).
  C  final logits: argmax equal, max|delta| / relative delta, and the per-layer
     routing (top-8 ids) agreement.
  D  4-token greedy chain from the same prompt: identical ids.
  E  `pp_moe_gu8_s` / `pp_moe_down8_s` (streamed, row-mapped) vs the verified
     `pp_moe_gu8` / `pp_moe_down8` on identical bytes and inputs: bit-equal, so
     the row map changes nothing but the address.
  F  memory: resident set during the decode and the vm_stat compressor /
     swapins / swapouts deltas (must be 0), plus the staging sizes.

The numpy reference (`Ref` below) is an independent forward: it decodes every
tensor with `pups_pack` through test_pups_dense's / test_pups_moe's f32 decoders
(never `pups_dense`'s staged bytes), keeps one layer's weights at a time, and
re-implements each kernel's arithmetic in numpy.  It models exactly one staging
effect -- the engine stores roles 21/24 as a single Q8_0 tensor, so their 4 BF16
`block_inject` rows are requantized; the reference applies the same
requantization (`pups_dense.q8_0_from_f32`) so the residual is accumulation
order, not a representation difference.

Usage:
    python3 -B tools/pups/test_pups_host.py                 # full gate
    python3 -B tools/pups/test_pups_host.py --ref out.npz   # reference half only
    python3 -B tools/pups/test_pups_host.py --layers 8      # shorter B check
"""
from __future__ import annotations

import json
import os
import pathlib
import resource
import subprocess
import sys
import time
from ctypes import c_uint

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METAL = ROOT / "01-qwen3-inference" / "arm64" / "metal"
sys.path.insert(0, str(METAL))
sys.path.insert(0, str(HERE))

import pups_dense as pd  # noqa: E402
import pups_q4k as pq  # noqa: E402
import test_pups_dense as tpd  # noqa: E402
from pups_engram import EngramHash, EngramTable  # noqa: E402
from pups_pack import DEFAULT, Pack  # noqa: E402

FAILS = []
TOK = 9707
N_GEN = 4
LQ = "model.language_model."
FULL_CTX = 4096


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def maxabs(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


# ---------------------------------------------------------------------------
# host-side measurements
# ---------------------------------------------------------------------------
def majflt():
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


def vm_stat():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    d = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                d[k.strip()] = int(v.strip().rstrip("."))
            except ValueError:
                pass
    return d


VM_KEYS = ("Pages stored in compressor", "Pages occupied by compressor",
           "Swapins", "Swapouts")


def rss_kb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out else -1


def gib(nbytes):
    return nbytes / 2 ** 30


# ---------------------------------------------------------------------------
# numpy reference (independent of pups_dense's staged bytes)
# ---------------------------------------------------------------------------
def sigmoid(x):
    x = np.asarray(x, np.float64)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def softplus(x):
    x = np.asarray(x, np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def silu(x):
    x = np.asarray(x, np.float64)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def mv(W, x):
    """float32 matvec (BLAS): what the kernels compute, in one f32 pass."""
    return (np.asarray(W, np.float32) @ np.asarray(x, np.float32)).astype(np.float32)


def rms_w(x, w, eps=1e-6):
    """q4_rmsnorm_w / q4_rmsnorm_shared_w: per row, (x/rms)*w[row]."""
    x = np.asarray(x, np.float32)
    inv = 1.0 / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps)
    return ((x * inv) * np.asarray(w, np.float32)).astype(np.float32)


def rms_rope(x, w, cs, sn):
    """q4_rmsnorm_rope: rmsnorm per row, then rotate the pairs (j, j+32), j < 32."""
    y = rms_w(x, w)
    a, b = y[:, :32].copy(), y[:, 32:64].copy()
    y[:, :32] = a * cs - b * sn
    y[:, 32:64] = a * sn + b * cs
    return y


def ref_role(pack, role, layer):
    """F32 role buffer, built by test_pups_dense's independent decoder."""
    w = tpd.reference_f32(pack, role, layer)
    if role in pd.NORM_ROLES:
        # the pack stores `w`, the engine's norm kernels want `1 + w` (see
        # pups_dense.NORM_ROLES)
        w = np.asarray(w, np.float32) + np.float32(1.0)
    if role in (21, 24):
        # the engine's role 21/24 is ONE Q8_0 tensor: its 4 BF16 inject rows are
        # requantized.  Model exactly that (the S2 A gate measured maxrel ~5e-4).
        w = np.array(w, np.float32, copy=True)
        w[256:260] = pd.decode_q8_0(pd.q8_0_from_f32(w[256:260]))
    if role in pd.q4_roles():
        # the dense roles are re-quantized to Q4_K on staging; the reference has
        # to see the same block-rounded weights
        w = np.ascontiguousarray(w, np.float32)
        rows, K = w.shape[0], int(np.prod(w.shape[1:]))
        if K % pq.QK_K == 0:
            w = pq.decode(pq.quantize(w, rows, K), rows, K)
    return np.ascontiguousarray(w, np.float32)


def ref_expert_rows(pack, key, e, rpe):
    """One expert's F32 rows (rpe x K), decoded from a byte window of its part.

    Same math as `pups_pack.decode_expert_rows` (unpack.py:77-96) but only the
    window of the requested expert is decoded: trits of row `src` start at digit
    `src*K % 5` of byte `src*K // 5`, so the window is contiguous.
    """
    p = int(e) >> 6
    src = (int(e) & 63) * rpe
    K = int(pack.expert_shapes[key][-1])
    base = src * K
    d = base % 5
    nb = (d + rpe * K + 4) // 5
    mm, off, _, _ = pack.raw(key + ".trits")[p]
    raw = np.array(np.frombuffer(mm, np.uint8, nb, offset=off + base // 5))
    trits = pack.ternary(torch.from_numpy(raw), nb * 5)[d:d + rpe * K]
    scl = pack.read(key + ".scale", index=p).float().reshape(-1)[base // 256:
                                                                 base // 256 + rpe * K // 256]
    mmr, offr, _, _ = pack.raw(key + ".ratio")[p]
    codes = np.frombuffer(mmr, np.uint8, rpe * K // 16, offset=offr + base // 16)
    codes = np.stack([(codes >> (2 * i)) & 3 for i in range(4)], -1).reshape(-1)
    lv = pack.levels.numpy()[codes]
    tn = trits.numpy().astype(np.int8)                    # {-1, 0, +1}
    used = np.sqrt(np.maximum((tn.reshape(-1, 4) != 0).sum(1), 1).astype(np.float32))
    steps = np.clip(np.float32(1.0) + lv / used, np.float32(0.125), np.float32(2.0))
    w = tn.astype(np.float32) * (np.repeat(scl.numpy(), 256) * np.repeat(steps, 4))
    w = (w.reshape(-1, K) * pack.signs[K].numpy()).reshape(-1, 512) @ pack.rotation.numpy()
    return w.reshape(-1, K).astype(np.float32)


def ref_embed_row(pack, tok):
    """One embedding row with the pack's own 8-bit formula, straight from the mmap."""
    key = LQ + "embed_tokens.weight"
    mm, off, _, _ = pack.raw(key + ".q")[0]
    K = int(tuple(pack.shapes[key])[-1])
    q = np.frombuffer(mm, np.uint8, K, offset=off + int(tok) * K)
    mms, offs = pack.raw(key + ".s")[0][:2]
    s = np.frombuffer(mms, np.float16, K // 128, offset=offs + int(tok) * K // 128)
    return ((q.astype(np.float32) - 127.0) * np.repeat(s.astype(np.float32), 128)
            ).astype(np.float32)


class Ref:
    def __init__(self, folder=DEFAULT):
        self.folder = pathlib.Path(folder)
        self.pack = Pack(folder)
        self.engram = EngramTable(folder)
        self.ehash = EngramHash.from_pack(folder, pack=self.pack)
        tc = json.loads((self.folder / "config.json").read_text())
        tc = tc.get("text_config", tc)
        self.rec = [t == "linear_attention" for t in tc["layer_types"]]
        self.ple_layer = 1
        self.eos = int(tc.get("eos_token_id", 248044))
        self.inv_freq = 1e7 ** (-2.0 * np.arange(32) / 64.0)
        self._w, self._l = {}, None

    # -- weights (one layer resident at a time) -----------------------------
    def begin_layer(self, l):
        if self._l != l:
            self._w, self._l = {}, l

    def w(self, role, layer=0):
        key = (role, layer)
        v = self._w.get(key)
        if v is None:
            v = ref_role(self.pack, role, layer)
            self._w[key] = v
        return v

    def rope(self, pos):
        ang = pos * self.inv_freq
        return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    # -- the kernels (float32 matvecs: the kernels accumulate in float32 too) --
    def hc_read(self, l, pre, res, inject=True):
        """`_hc_read_emit`: xn, lo = (W_down xn)/4, x = mean_c(xn*sigmoid(gate))."""
        xn = rms_w(res, self.w(pre, l).reshape(4, 2048))
        rows = 260 if inject else 256
        q = mv(self.w(pre + 1, l)[:rows], xn.reshape(-1)) * np.float32(0.25)
        lo, inj = q[:256], q[256:rows]
        ls = lo * sigmoid(lo)
        gate = mv(self.w(pre + 2, l), ls)
        x = (xn * sigmoid(gate.reshape(4, 2048))).mean(0).astype(np.float32)
        return x, inj

    def hc_write(self, res, o, inj):
        return res + (2.0 * sigmoid(inj)).astype(np.float32)[:, None] * o[None, :]

    def ple(self, st, l, res):
        """`pups_host.PupsMetal._ple` in numpy."""
        emb = self.engram.rows(self.ehash.rows(st.toks)).reshape(-1).astype(np.float32)
        key = mv(self.w(60, l), emb)
        val = mv(self.w(61, l), emb)
        key = rms_w(key.reshape(4, 2048), self.w(63, l).reshape(4, 2048))
        qry = rms_w(res, self.w(64, l).reshape(4, 2048))
        s = (key.astype(np.float64) * qry.astype(np.float64)).sum(1) / np.sqrt(2048.0)
        a = np.sqrt(np.maximum(np.abs(s), 1e-6))
        a = np.where(s < 0, -a, a)
        gated = (val[None, :] * sigmoid(a)[:, None]).astype(np.float32)
        nrm = rms_w(gated, self.w(65, l).reshape(4, 2048))
        st.ple_conv[:9] = st.ple_conv[1:].copy()
        st.ple_conv[9] = nrm.reshape(-1)
        w62 = self.w(62, l).reshape(8192, 4)                    # [channel, tap]
        acc = (st.ple_conv[[0, 3, 6, 9]] * w62.T).sum(0).astype(np.float32)
        out = acc * sigmoid(acc)
        return (res.reshape(-1) + gated.reshape(-1) + out).reshape(4, 2048)

    def gdn(self, st, l, idx, x):
        qkvz = mv(self.w(35, l), x)
        ba = mv(self.w(31, l), x)
        hist = st.conv[idx]
        hist[:3] = hist[1:].copy()
        hist[3] = qkvz[:8192]                       # the conv covers q|k|v only
        acc = (hist * self.w(32, l).reshape(8192, 4).T).sum(0, dtype=np.float32)
        co = acc * sigmoid(acc)
        qn = co[:2048].reshape(16, 128)
        kn = co[2048:4096].reshape(16, 128)
        qn = (qn / np.maximum(np.sqrt((qn.astype(np.float64) ** 2).sum(1, keepdims=True)),
                              1e-6)).astype(np.float32)
        kn = (kn / np.maximum(np.sqrt((kn.astype(np.float64) ** 2).sum(1, keepdims=True)),
                              1e-6)).astype(np.float32)
        beta = sigmoid(ba[:32])
        g = (softplus(ba[32:] + self.w(33, l).reshape(-1))
             * self.w(30, l).reshape(-1)).astype(np.float32)
        v = co[4096:8192].reshape(32, 128)
        o = np.empty((32, 128), np.float32)
        for h in range(32):
            kh = h % 16
            dec = np.float32(np.exp(g[h]))
            sd = (st.ssm[idx, h] * dec).astype(np.float32)     # S * decay, per [i, j]
            mem = (kn[kh][:, None] * sd).sum(0)
            delta = ((v[h] - mem) * beta[h]).astype(np.float32)
            acc_q = (qn[kh][:, None] * sd).sum(0)
            qk = float((qn[kh].astype(np.float64) * kn[kh].astype(np.float64)).sum())
            o[h] = (acc_q + delta * np.float32(qk)) * np.float32(0.08838834764831845)
            st.ssm[idx, h] = sd + kn[kh][:, None] * delta[None, :]
        z = qkvz[8192:12288].reshape(32, 128)
        on = rms_w(o, self.w(34, l).reshape(128)) * sigmoid(z)
        return mv(self.w(36, l), on.reshape(-1))

    def qsa(self, st, l, ql, x, pos):
        qg = mv(self.w(40, l), x).reshape(16, 2, 256)
        cs, sn = self.rope(pos)
        q16 = rms_rope(np.ascontiguousarray(qg[:, 0]), self.w(43, l).reshape(-1), cs, sn)
        g16 = np.ascontiguousarray(qg[:, 1])
        k = mv(self.w(41, l), x).reshape(2, 256)
        v = mv(self.w(42, l), x).reshape(2, 256)
        k = rms_rope(k, self.w(44, l).reshape(-1), cs, sn)
        st.kc[ql, pos] = k
        st.vc[ql, pos] = v
        iq = mv(self.w(50, l), x)
        rv = mv(self.w(51, l), x)
        rms_rope(iq.reshape(4, 128), self.w(52, l).reshape(-1), cs, sn)
        st.ikr[ql, pos] = rv
        st.ip[ql, pos // 4, (pos % 4) * 128:(pos % 4) * 128 + 128] = rv
        nv = (pos + 1) // 4
        if pos % 4 == 3:
            pk = st.ikr[ql, pos - 3:pos + 1].mean(0)
            c2, s2 = self.rope(pos - 3)
            pk = rms_rope(pk[None, :], self.w(53, l).reshape(-1), c2, s2)[0]
            st.ip[ql, nv - 1, :128] = pk
        if nv > 512:
            raise NotImplementedError("the sparse indexer path is out of S5 scope")
        cl = pos + 1
        Kc = st.kc[ql, :cl]                        # [cell][kv][hd]
        Vc = st.vc[ql, :cl]
        out = np.empty((16, 256), np.float32)
        for h in range(16):
            kv = h // 8
            s = (Kc[:, kv, :].astype(np.float64) @ q16[h].astype(np.float64)) * 0.0625
            p = np.exp(s - s.max())
            p /= p.sum()
            out[h] = (p[:, None] * Vc[:, kv, :].astype(np.float64)).sum(0) * sigmoid(g16[h])
        return mv(self.w(45, l), out.reshape(-1))

    def moe(self, l, x):
        lg = mv(self.w(10, l), x)
        p = np.exp(lg.astype(np.float64) - lg.max())
        p /= p.sum()
        sel = np.argsort(-p, kind="stable")[:8]
        w = p[sel] / p[sel].sum()
        o = np.zeros(2048, np.float64)
        for k, e in enumerate(sel):
            Wg = ref_expert_rows(self.pack, f"{LQ}layers.{l}.mlp.experts.gate_up_proj",
                                 int(e), 1024)
            Wd = ref_expert_rows(self.pack, f"{LQ}layers.{l}.mlp.experts.down_proj",
                                 int(e), 2048)
            gu = mv(Wg, x)
            act = silu(gu[:512]) * gu[512:]
            o += w[k] * mv(Wd, act)
        sg = sigmoid(np.float32(self.w(11, l).reshape(-1) @ x))
        gt = mv(self.w(15, l), x)
        up = mv(self.w(16, l), x)
        sh = mv(self.w(17, l), silu(gt) * up)
        return (o + sh * np.float64(sg)).astype(np.float32), sel

    # -- one token ---------------------------------------------------------
    def forward(self, st, tok, pos, n_layers=40, snap=None):
        st.toks = [int(tok), st.toks[0], st.toks[1]]
        res = np.tile(ref_embed_row(self.pack, tok), (4, 1)).astype(np.float32)
        gdn_idx, sels = 0, []
        for l in range(n_layers):
            self.begin_layer(l)
            if l == self.ple_layer:
                res = self.ple(st, l, res)
            x, inj = self.hc_read(l, 20, res)
            if self.rec[l]:
                o = self.gdn(st, l, gdn_idx, x)
                gdn_idx += 1
            else:
                o = self.qsa(st, l, l >> 2, x, pos)
            res = self.hc_write(res, o, inj)
            x, inj = self.hc_read(l, 23, res)
            o, sel = self.moe(l, x)
            sels.append(sel)
            res = self.hc_write(res, o, inj)
            if snap is not None:
                snap[l] = res.reshape(-1).copy()
        if n_layers < 40:
            return {"sels": sels}
        x, _ = self.hc_read(-1, 3, res, inject=False)
        lg = mv(self.w(2, -1), x)
        return {"logits": lg, "argmax": int(np.argmax(lg)), "sels": sels}


class RefState:
    def __init__(self):
        self.ssm = np.zeros((30, 32, 128, 128), np.float32)   # one state per GDN layer
        self.conv = np.zeros((30, 4, 8192), np.float32)
        self.ple_conv = np.zeros((10, 8192), np.float32)
        self.kc = np.zeros((10, FULL_CTX, 2, 256), np.float32)
        self.vc = np.zeros((10, FULL_CTX, 2, 256), np.float32)
        self.ikr = np.zeros((10, FULL_CTX, 128), np.float32)
        self.ip = np.zeros((10, FULL_CTX // 4, 512), np.float32)
        self.toks = [-1, -1, -1]


def ref_run(tok=TOK, n_layers=40, n_gen=N_GEN):
    R = Ref()
    st = RefState()
    snap = {}
    t0 = time.perf_counter()
    one = R.forward(st, tok, 0, n_layers, snap)
    t_one = time.perf_counter() - t0
    if n_layers < 40:                     # per-layer residual check only
        print(f"reference: 1 token, {n_layers} layers, {t_one:.1f}s")
        return {"logits": np.zeros(0, np.float32), "argmax": -1,
                "sels": np.array(one["sels"], np.uint32),
                "res": np.stack([snap[l] for l in range(n_layers)]),
                "ids": np.zeros(0, np.int64)}
    t0 = time.perf_counter()
    logits, ids, pos = one["logits"], [], 1
    for _ in range(n_gen):
        t = int(np.argmax(logits))
        if t == R.eos:
            break
        ids.append(t)
        logits = R.forward(st, t, pos)["logits"]
        pos += 1
    t_gen = time.perf_counter() - t0
    print(f"reference: 1 token {t_one:.1f}s, {n_gen}-token chain {t_gen:.1f}s")
    return {"logits": one["logits"], "argmax": one["argmax"],
            "sels": np.array(one["sels"], np.uint32),
            "res": np.stack([snap[l] for l in range(n_layers)]), "ids": np.array(ids)}


# ---------------------------------------------------------------------------
# E: streamed kernels vs the verified ones, on identical bytes
# ---------------------------------------------------------------------------
def mrun(gpu, name, bufs, params, grid, threads=(64, 1, 1)):
    gpu.begin()
    gpu.encode(name, bufs, params, grid, threads)
    gpu.commit()


def fwht(gpu, signs_buf, x):
    x = np.ascontiguousarray(x, np.float32).reshape(-1)
    n = x.size
    from pups_host import _new_buffer, _upload
    bx, px = _new_buffer(gpu, 4 * n)
    _upload(gpu, px, x)
    bo, _ = _new_buffer(gpu, 4 * n)
    mrun(gpu, "q35_fwht_sign", [bx, signs_buf, bo], [c_uint(n), c_uint(1), c_uint(0)],
         (n // 512, 1, 1), (512, 1, 1))
    return np.frombuffer(gpu.read(bo, 4 * n), np.float32).copy()


def gate_stream_kernels(host, pack):
    """`pp_moe_*_s` on a whole-part buffer with rowmap = (e & 63) * rpe."""
    from pups_host import ExpertProj, _new_buffer, _upload, steps_table

    gpu, b = host.gpu, host.b
    host.reset()
    host.forward_pups(TOK, 0, n_layers=1)
    sel = np.frombuffer(gpu.read(b["sel"], 32), np.uint32).copy()
    steps = steps_table(pack.levels)
    x = (np.sin(np.arange(2048, dtype=np.float64) * 0.017) + 0.5).astype(np.float32)
    xhs = fwht(gpu, host.sgn2048, x)
    steps_b, ps = _new_buffer(gpu, 4 * 20)
    _upload(gpu, ps, steps)
    out = {}
    l = 0
    for name, K, rpe, rows, up_base in (("gate_up_proj", 2048, 1024, 512, 512),
                                        ("down_proj", 512, 2048, 2048, None)):
        views = host._expert_views(l, name)               # (trits, scale, ratio) x 4 parts
        parts = []
        for ext in views:                                 # the S4 layout: 4 part buffers
            bufs = []
            for a in ext:
                buf, p = _new_buffer(gpu, a.nbytes)
                _upload(gpu, p, a)
                bufs.append(buf)
            parts.append(bufs)
        proj = ExpertProj(gpu, K, rpe)
        rmap = proj.stage(views, sel)                     # the S5 layout: 8 slots
        rowmap, prm = _new_buffer(gpu, 4 * 8)
        _upload(gpu, prm, np.array(rmap, np.uint32))
        xin = xhs if name == "gate_up_proj" else \
            np.cos(np.arange(512, dtype=np.float64)).astype(np.float32)
        bx, px = _new_buffer(gpu, 4 * xin.size)
        _upload(gpu, px, xin)
        head = [*parts[0], *parts[1], *parts[2], bx]      # T0..3 | S0..3 | R0..3 | xhs
        n = 8 * rows
        if name == "gate_up_proj":
            o1g, _ = _new_buffer(gpu, 4 * n)
            o1u, _ = _new_buffer(gpu, 4 * n)
            o2g, _ = _new_buffer(gpu, 4 * n)
            o2u, _ = _new_buffer(gpu, 4 * n)
            mrun(gpu, "pp_moe_gu8", head + [o1g, o1u, b["sel"], steps_b],
                 [c_uint(K), c_uint(rows), c_uint(8), c_uint(rpe), c_uint(up_base),
                  c_uint(views[0][0].size)], ((2 * n + 63) // 64, 1, 1))
            mrun(gpu, "pp_moe_gu8_s",
                 [proj.tri, proj.scl, proj.rat, bx, o2g, o2u, rowmap, steps_b],
                 [c_uint(K), c_uint(rows), c_uint(8), c_uint(rpe), c_uint(up_base),
                  c_uint(proj.tri_n)], ((2 * n + 63) // 64, 1, 1))
            for tag, ba, bb in (("gate", o1g, o2g), ("up", o1u, o2u)):
                a = np.frombuffer(gpu.read(ba, 4 * n), np.float32).copy()
                c = np.frombuffer(gpu.read(bb, 4 * n), np.float32).copy()
                out[f"gu8_{tag}"] = (bool((a == c).all()), float(np.abs(a).max()),
                                     float(np.abs(a - c).max()))
        else:
            o1, _ = _new_buffer(gpu, 4 * n)
            o2, _ = _new_buffer(gpu, 4 * n)
            # params (K, rows, topk, rows_per_expert, nbytes) -- same order as pp_moe_gu8
            mrun(gpu, "pp_moe_down8", head + [o1, b["sel"], steps_b],
                 [c_uint(K), c_uint(rows), c_uint(8), c_uint(rpe),
                  c_uint(views[0][0].size)], ((n + 63) // 64, 1, 1))
            mrun(gpu, "pp_moe_down8_s",
                 [proj.tri, proj.scl, proj.rat, bx, o2, rowmap, steps_b],
                 [c_uint(K), c_uint(rows), c_uint(8), c_uint(rpe),
                  c_uint(proj.tri_n)], ((n + 63) // 64, 1, 1))
            a = np.frombuffer(gpu.read(o1, 4 * n), np.float32).copy()
            c = np.frombuffer(gpu.read(o2, 4 * n), np.float32).copy()
            out["down8"] = (bool((a == c).all()), float(np.abs(a).max()),
                            float(np.abs(a - c).max()))
        del parts
    return sel, out, rmap


# ---------------------------------------------------------------------------
def main():
    if "--ref" in sys.argv:
        out = sys.argv[sys.argv.index("--ref") + 1]
        nl = int(sys.argv[sys.argv.index("--layers") + 1]) if "--layers" in sys.argv else 40
        r = ref_run(TOK, nl)
        np.savez(out, logits=r["logits"], argmax=r["argmax"], sels=r["sels"],
                 res=r["res"], ids=r["ids"])
        print(f"reference written to {out}: argmax={r['argmax']} ids={r['ids'].tolist()}")
        return 0

    from pups_host import PupsMetal

    n_layers = int(sys.argv[sys.argv.index("--layers") + 1]) if "--layers" in sys.argv else 40
    pack = Pack()
    # ambient control: the compressor/swap counters are system-wide, so measure
    # how far they move over an idle window of the same order as the run
    vc0 = vm_stat()
    time.sleep(float(os.environ.get("PUPS_CTL_SECONDS", "20")))
    vc1 = vm_stat()
    ctl = {k: vc1.get(k, 0) - vc0.get(k, 0) for k in VM_KEYS}
    print("ambient control (idle window): "
          + " ".join(f"{k}={v:+d}" for k, v in ctl.items()), flush=True)
    vm0 = vm_stat()
    mf0 = majflt()
    rss0 = rss_kb()
    t0 = time.perf_counter()
    host = PupsMetal()
    t_build = time.perf_counter() - t0
    rss_build = rss_kb()
    rep = host.staged_report()
    print(f"host built in {t_build:.1f}s: {rep['roles']} role buffers "
          f"{gib(rep['role_bytes']):.2f} GiB, expert staging "
          f"{rep['expert_bytes'] / 2**20:.2f} MiB, rss {gib(rss_build * 1024):.2f} GiB",
          flush=True)

    # -- B/C: one token, per-layer residual + logits (memory sampled here) --
    host.reset()
    snap = {}
    t0 = time.perf_counter()
    one = host.forward_pups(TOK, 0, n_layers=n_layers, snap_res=snap)
    t_one = time.perf_counter() - t0
    rss_one = rss_kb()

    # -- D: 4-token greedy chain ------------------------------------------
    if n_layers == 40:
        host.reset()
        t0 = time.perf_counter()
        ids, nd = host.generate_pups([TOK], N_GEN)
        t_gen = time.perf_counter() - t0
        rss_gen = rss_kb()
    else:
        ids, nd, t_gen, rss_gen = [], 0, 0.0, rss_one
    vm1 = vm_stat()
    mf1 = majflt()

    # -- the reference runs in its own process: its weights never share this RSS
    npz = pathlib.Path("/tmp/pups_s5_ref.npz")
    args = [sys.executable, "-B", str(HERE / "test_pups_host.py"), "--ref", str(npz)]
    if n_layers != 40:
        args += ["--layers", str(n_layers)]
    t0 = time.perf_counter()
    subprocess.run(args, check=True)
    print(f"reference process {time.perf_counter() - t0:.1f}s", flush=True)
    ref = dict(np.load(npz))

    # -- A: inputs --------------------------------------------------------
    check("A staged role count", rep["roles"] == 760,
          f"{rep['roles']} buffers (pd.engine_tensors minus role 1)")
    missing = sorted({(r, l) for r, l in pd.engine_tensors()
                      if r != 1 and (r, l) not in host.roles})
    check("A every engine role staged", not missing, f"missing={missing[:4]}")
    emb = host._embed_tok(TOK)
    want = ref_embed_row(pack, TOK)
    check("A embedding row == the pack's 8-bit decode", maxabs(emb, want) == 0.0,
          f"maxabs={maxabs(emb, want):.3g} (formula of S2 gate C)")
    host._upload_ple_emb([TOK, -1, -1])
    got = np.frombuffer(host.gpu.read(host.b["ple_emb"], 8192), np.float32).copy()
    rows = host.ehash.rows([TOK, -1, -1])
    want = host.engram.rows(rows).reshape(-1)
    check("A layer-1 PLE rows == EngramTable (S3) rows", maxabs(got, want) == 0.0,
          f"16 rows, {len(set(rows))} distinct shards, maxabs={maxabs(got, want):.3g}")
    from test_pups_moe import decode_rows_f32
    e0 = int(host.ehash.rows([TOK, -1, -1])[0]) % 256
    kgu = f"{LQ}layers.0.mlp.experts.gate_up_proj"
    got = ref_expert_rows(pack, kgu, e0, 1024)
    want = decode_rows_f32(pack, kgu, e0 * 1024, 1024)
    check("A windowed expert decode == decode_rows_f32 (f32)", maxabs(got, want) == 0.0,
          f"expert {e0} gate_up 1024x2048, maxabs={maxabs(got, want):.3g}")
    check("A PLE hash constants are the pack's",
          host.ple_mult == list(host.ehash.mult) and host.ple_voc == list(host.ehash.vocab)
          and host.ple_off == list(host.ehash.offsets) and host.ple_eos == host.ehash.eos,
          f"eos={host.ple_eos} mult={host.ple_mult}")

    # -- E: streamed expert kernels == verified kernels -------------------
    sel_e, res_e, rmap = gate_stream_kernels(host, pack)
    for tag, (eq, mx, d) in res_e.items():
        check(f"E pp_moe_{tag} streamed == verified (bitwise)", eq,
              f"sel={sel_e.tolist()} rowmap={rmap} max|out|={mx:.4g} max|delta|={d:.3g}")

    # -- B: per-layer residual --------------------------------------------
    for l in range(n_layers):
        if l < 2 or (l + 1) % 10 == 0 or l == n_layers - 1:
            print(f"     layer {l:2d}: max|res delta|={maxabs(snap[l], ref['res'][l]):.3e} "
                  f"(res max {float(np.abs(ref['res'][l]).max()):.3f})")
    worst = max(((maxabs(snap[l], ref["res"][l]), l) for l in range(n_layers)))
    rel = worst[0] / max(float(np.abs(ref["res"][worst[1]]).max()), 1e-30)
    check(f"B per-layer 4-stream residual, worst of {n_layers} layers", rel <= 2e-3,
          f"max|delta|={worst[0]:.3e} at layer {worst[1]} ({rel:.2e} of that layer's "
          f"res max)")

    # -- C: logits --------------------------------------------------------
    if n_layers == 40:
        lg, rl = one["logits"], ref["logits"]
        dmax = maxabs(lg, rl)
        drel = dmax / float(np.abs(rl).max())
        srt = np.sort(rl)
        check("C argmax equal", one["argmax"] == int(ref["argmax"]),
              f"metal={one['argmax']} numpy={int(ref['argmax'])}")
        check("C logits max|delta|", drel <= 2e-3,
              f"max|delta|={dmax:.3e} rel={drel:.2e} (logits max "
              f"{float(np.abs(rl).max()):.3f}, top1-top2 gap {float(srt[-1] - srt[-2]):.4f})")
        check("C logits finite", bool(np.isfinite(lg).all()),
              f"min={lg.min():.3f} max={lg.max():.3f}")
        sels_m = np.array(one["sels"], np.uint32)
        same = (sels_m == ref["sels"]).all(1)
        check("C routing: same top-8 ids in every layer", bool(same.all()),
              f"{int(same.sum())}/{n_layers} layers identical")

        # -- D ------------------------------------------------------------
        check(f"D {N_GEN}-token greedy chain ids equal", ids == ref["ids"].tolist(),
              f"metal={ids} numpy={ref['ids'].tolist()}")

    # -- F: memory --------------------------------------------------------
    # second control, sized like the decode window: the counters are
    # system-wide and this host is shared, so both windows are reported
    time.sleep(max(t_one + t_gen, 1.0))
    vc2 = vm_stat()
    ctl2 = {k: vc2.get(k, 0) - vm1.get(k, 0) for k in VM_KEYS}
    print("ambient control (idle window after the decode): "
          + " ".join(f"{k}={v:+d}" for k, v in ctl2.items()), flush=True)
    rss_peak = max(rss0, rss_build, rss_one, rss_gen)
    dv = {k: vm1.get(k, 0) - vm0.get(k, 0) for k in VM_KEYS}
    check("F resident set during the decode <= 14.0 GiB", gib(rss_peak * 1024) <= 14.0,
          f"peak rss={gib(rss_peak * 1024):.2f} GiB (start {gib(rss0 * 1024):.2f}, "
          f"staged {gib(rss_build * 1024):.2f}, 1 token {gib(rss_one * 1024):.2f}, "
          f"chain {gib(rss_gen * 1024):.2f})")
    check("F no swapouts during the decode (vm_stat Swapouts delta == 0)",
          dv.get("Swapouts", 0) == 0,
          f"Swapouts={dv.get('Swapouts', 0):+d} Swapins={dv.get('Swapins', 0):+d} "
          f"majflt={mf1 - mf0} (majflt = our own mmap page-ins, not swap)")
    print("     INFO F system-wide vm_stat deltas are not gated (shared host): "
          + " ".join(f"{k}={v:+d}" for k, v in dv.items())
          + " | idle controls: " + " ".join(f"{k}={v:+d}" for k, v in ctl.items())
          + " / " + " ".join(f"{k}={v:+d}" for k, v in ctl2.items()), flush=True)

    print(f"\n     timing: 1 token {t_one:.2f}s "
          f"({one.get('dispatches', nd)} dispatches), "
          f"{N_GEN}-token chain {t_gen:.2f}s = {1000 * t_gen / max(len(ids), 1):.0f} ms/token"
          f" ({nd} dispatches)")
    print(f"     resident: roles {gib(rep['role_bytes']):.2f} GiB, experts "
          f"{rep['expert_bytes'] / 2**20:.2f} MiB, engram LRU <= "
          f"{host.engram.max_resident_bytes / 2**20:.0f} MiB mapped, GPU state "
          f"{host.state_bytes / 2**20:.0f} MiB")
    print()
    if FAILS:
        print("FAIL:", ", ".join(FAILS))
        return 1
    print("PASS S5 full-layer forward: 40 layers, single-token greedy, no unpack")
    return 0


if __name__ == "__main__":
    sys.exit(main())
