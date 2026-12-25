#!/usr/bin/env python3
"""Single-token Metal decode host for Ternary-Bonsai-2-4B-PTQ1_0 (qwen35).

Implements the full 32-layer single-token decode on Apple M4 Metal, reusing the
qwen4 Metal engine (M4Metal + q4_* kernels) and the qwen35-specific MSL kernels
(q35_fwht_sign, q35_gdn_norm_gate).  All numerical details follow
``QWEN35_BONSAI_SPEC.md`` (F1-F9) and ``qwen35_ref.py``:

  * 24 GDN layers + 8 full-attention layers, compact slot mapping §4.4
  * PTQ1_0 (dtype 143) weights mmap'd with page-aligned buffer_nocopy (§4.4 F3),
    every tensor offset shifted by delta = 11104
  * FWD_K keyed by activation buffer identity (§3.2 F2), separate scratch per
    activation tensor; INV_2560 for tied embedding lookup
  * GDN state j-contiguous for q4_gdn_rec, eg = raw log-decay g (§4.2/F6),
    silu(z) output gate via q35_gdn_norm_gate, PERM_GDN before FWHT_4096
  * full attention with per-head [q256|gate256] deinterleave, per-head q/k RMS,
    64-dim NEOX RoPE, f32 KV cache, GQA 4:1 scale 0.0625

Usage:
    python3 -I 01-qwen3-inference/arm64/metal/qwen35_host.py --verify
    python3 -I 01-qwen3-inference/arm64/metal/qwen35_host.py --verify --save /tmp/q35_metal.bin
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import c_float, c_uint
import mmap
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen35_gguf  # noqa: E402
import qwen35_hadamard as qh  # noqa: E402
import qwen35_ref as ref  # noqa: E402
from qwen4_host import M4Metal  # noqa: E402

GGUF_PATH = qwen35_gguf.DEFAULT_GGUF
REF_PATH = pathlib.Path("/tmp/q35_probe/recheck_gpu.bin")
EPS = 1e-6
CTX = 4096
N_LAYER = 32
N_EMBD = 2560
N_FF = 9216
N_Q_HEAD = 16
N_KV_HEAD = 4
HEAD_DIM = 256
D_STATE = 128
N_V_HEAD = 32
CONV_C = 8192
VOCAB = 248320
DTYPE_PTQ1_0 = qwen35_gguf.GGML_PTQ1_0
DTYPE_F32 = qwen35_gguf.GGML_F32


class _Dyn:
    """Sentinel in the dispatch plan for position-dependent KV/attention specs."""
    __slots__ = ("q",)

    def __init__(self, q: int):
        self.q = q


def load_source() -> str:
    """One newLibraryWithSource: compilation of all three MSL sources."""
    return "\n".join(
        (HERE / name).read_text()
        for name in ("q4exp_tables.msl", "kptq1_table.msl", "kernels_qwen4.msl", "kernels_qwen35.msl")
    )


class BonsaiMetal:
    """Stateful single-token Metal decoder for Ternary-Bonsai-2-4B-PTQ1_0."""

    def __init__(self, gguf: str | os.PathLike = GGUF_PATH):
        self.reader = qwen35_gguf.GGUFReader(gguf)
        audit = self.reader.verify_offsets()
        assert audit["n_tensors"] == 426 and audit["offset_mismatches"] == 0, audit
        assert audit["data_start"] == 11037536 and audit["payload_bytes"] == 938512384, audit
        self.by_name = self.reader.by_name
        self.data_start = self.reader.data_start
        self.file_size = self.reader.size
        self.f = open(gguf, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.addr = np.frombuffer(self.mm, dtype=np.uint8).ctypes.data

        # §4.4 F3: page-align data_start DOWN, never truncate the tail length.
        page = os.sysconf("SC_PAGESIZE")
        base = self.data_start & ~(page - 1)
        delta = self.data_start - base
        size = self.file_size - base
        size_aligned = size + (-size % page)
        assert (base, delta, size_aligned) == (11026432, 11104, 938524672), (
            base, delta, size_aligned)
        self.base, self.delta, self.size_aligned = base, delta, size_aligned
        for info in self.by_name.values():
            assert delta + info.offset + info.packed_bytes <= size, info.name

        self.gpu = M4Metal(load_source())
        # Zero-copy nocopy buffer for the whole GGUF data section (weights only).
        self.W = self.gpu.buffer_nocopy(self.addr + base, size_aligned)
        self.signs, hdr = qh.load_signs(gguf)
        assert tuple(int(w) for w in hdr["kv"]["prism.hadamard.sign_widths"]) == (2560, 4096, 9216)
        self.sbuf = self.gpu.buffer(np.concatenate(
            [self.signs[2560], self.signs[4096], self.signs[9216]]).astype(np.float32))
        self.soff = {2560: 0, 4096: 2560 * 4, 9216: (2560 + 4096) * 4}

        self.gdn_layers = [il for il in range(N_LAYER) if (il + 1) % 4 != 0]
        self.full_layers = [il for il in range(N_LAYER) if (il + 1) % 4 == 0]
        assert len(self.gdn_layers) == 24 and len(self.full_layers) == 8
        self.gdn_slot = {il: g for g, il in enumerate(self.gdn_layers)}
        self.full_slot = {il: q for q, il in enumerate(self.full_layers)}

        self._alloc_state()
        self._build_plan()
        self.pos = 0
        self._dyn_cache: dict[int, list] = {}

    def _alloc_state(self):
        g = self.gpu
        f32 = lambda n: g.buffer(np.zeros(n, dtype=np.float32))
        self.b = {
            # recurrent / cache state (all zero-initialized, §4.1-4.4)
            "ssm": f32(24 * N_V_HEAD * D_STATE * D_STATE),     # 48 MiB
            "conv": f32(24 * 4 * CONV_C),                       # 3 MiB (4-row hist)
            "kcache": f32(8 * CTX * N_KV_HEAD * HEAD_DIM),      # 128 MiB
            "vcache": f32(8 * CTX * N_KV_HEAD * HEAD_DIM),      # 128 MiB
            # common activation scratch (distinct object per activation: F2)
            "x": f32(N_EMBD), "hn": f32(N_EMBD), "hx": f32(N_EMBD),
            "hn2": f32(N_EMBD), "hx2": f32(N_EMBD),
            "hn_final": f32(N_EMBD), "y_head": f32(N_EMBD),
            "delta": f32(N_EMBD), "zero": f32(N_EMBD),
            "emb_z": f32(N_EMBD),
            # FFN
            "g9": f32(N_FF), "u9": f32(N_FF), "gu": f32(N_FF), "hgu": f32(N_FF),
            # GDN
            "qkv": f32(CONV_C), "z": f32(N_V_HEAD * D_STATE), "co": f32(CONV_C),
            "q": f32(16 * D_STATE), "k": f32(16 * D_STATE),
            "o": f32(N_V_HEAD * D_STATE), "u": f32(N_V_HEAD * D_STATE),
            "u_perm": f32(N_V_HEAD * D_STATE), "ho": f32(N_V_HEAD * D_STATE),
            "ba": f32(64), "beta": f32(32), "g": f32(32),
            # full attention
            "qg": f32(N_Q_HEAD * 2 * HEAD_DIM), "kk": f32(N_KV_HEAD * HEAD_DIM),
            "vv": f32(N_KV_HEAD * HEAD_DIM), "qattn": f32(N_Q_HEAD * HEAD_DIM),
            "gate": f32(N_Q_HEAD * HEAD_DIM), "oattn": f32(N_Q_HEAD * HEAD_DIM),
            # RoPE / attention indices / output
            "cos": f32(64), "sin": f32(64),
            "cells": g.buffer(np.zeros(CTX, dtype=np.uint32)),
            "logits": f32(VOCAB),
            "argmax": g.buffer(np.zeros(1, dtype=np.uint32)),
        }

    def woff(self, name: str) -> int:
        """Byte offset of a GGUF weight tensor inside the nocopy Metal buffer."""
        return self.delta + self.by_name[name].offset

    def _p(self, name, buffers, params=(), grid=(1, 1, 1), threads=None, offsets=None):
        return self.gpu.prepare(name, buffers, params, grid, threads, offsets)

    def _fwht(self, src, dst, width, inverse=0, perm=0):
        return self._p(
            "q35_fwht_sign", [src, self.sbuf, dst],
            [c_uint(width), c_uint(inverse), c_uint(perm)],
            (width // 512, 1, 1), threads=(256, 1, 1),
            offsets=[0, self.soff[width], 0],
        )

    def _norm(self, src, wname, dst):
        return self._p(
            "q35_rmsnorm_w", [src, self.W, dst],
            [c_uint(N_EMBD), c_float(EPS)], (1, 1, 1), threads=(128, 1, 1),
            offsets=[0, self.woff(wname), 0],
        )

    def _gemv(self, wname, src, dst, rows, k, dtype=DTYPE_PTQ1_0, dst_off=0):
        if dtype == DTYPE_PTQ1_0:
            # llama.cpp half-subnormal LUT kernel (mul_mv.metal:1518):
            # 4 rows/threadgroup, 128 threads, 3 loads per row per 128-value block.
            return self._p(
                "q35_gemv_ptq1_lut", [self.W, src, dst],
                [c_uint(k), c_uint(rows)],
                ((rows + 3) // 4, 1, 1), threads=(128, 1, 1),
                offsets=[self.woff(wname), 0, dst_off],
            )
        if dtype == DTYPE_F32:
            return self._p(
                "q35_gemv_f32", [self.W, src, dst], [c_uint(k)],
                (rows, 1, 1), threads=(32, 1, 1),
                offsets=[self.woff(wname), 0, dst_off],
            )
        return self._p(
            "q4_gemv", [self.W, src, dst],
            [c_uint(rows), c_uint(k), c_uint(dtype), c_uint(0)],
            (rows, 1, 1), offsets=[self.woff(wname), 0, dst_off],
        )

    def _add_norm(self, src, wname, dst):
        return self._p(
            "q35_add_rmsnorm_w", [self.b["x"], src, self.W, dst],
            [c_uint(N_EMBD), c_float(EPS)], (1, 1, 1), threads=(128, 1, 1),
            offsets=[0, 0, self.woff(wname), 0],
        )

    def _build_plan(self):
        """Pre-resolve all position-independent dispatches into one replayable plan."""
        b, W = self.b, self.W
        plan = []
        for il in range(N_LAYER):
            p = f"blk.{il}."
            plan.append(self._norm(b["x"], p + "attn_norm.weight", b["hn"]))
            plan.append(self._fwht(b["hn"], b["hx"], N_EMBD))
            if (il + 1) % 4 == 0:
                q = self.full_slot[il]
                plan.append(self._gemv(p + "attn_q.weight", b["hx"], b["qg"], 8192, N_EMBD))
                plan.append(self._gemv(p + "attn_k.weight", b["hx"], b["kk"], 1024, N_EMBD))
                plan.append(self._gemv(p + "attn_v.weight", b["hx"], b["vv"], 1024, N_EMBD))
                plan.append(self._p(
                    "q4_qsa_deint", [b["qg"], b["qattn"], b["gate"]],
                    [c_uint(N_Q_HEAD), c_uint(HEAD_DIM)], (N_Q_HEAD * HEAD_DIM, 1, 1)))
                plan.append(self._p(
                    "q4_rmsnorm_rope", [b["qattn"], W, b["cos"], b["sin"]],
                    [c_uint(HEAD_DIM), c_float(EPS)], (N_Q_HEAD, 1, 1), threads=(32, 1, 1),
                    offsets=[0, self.woff(p + "attn_q_norm.weight"), 0, 0]))
                plan.append(self._p(
                    "q4_rmsnorm_rope", [b["kk"], W, b["cos"], b["sin"]],
                    [c_uint(HEAD_DIM), c_float(EPS)], (N_KV_HEAD, 1, 1), threads=(32, 1, 1),
                    offsets=[0, self.woff(p + "attn_k_norm.weight"), 0, 0]))
                plan.append(_Dyn(q))
                plan.append(self._fwht(b["oattn"], b["ho"], 4096))
                plan.append(self._gemv(p + "attn_output.weight", b["ho"], b["delta"], N_EMBD, 4096))
            else:
                gdn = self.gdn_slot[il]
                cbase = gdn * 4 * CONV_C * 4
                sbase = gdn * N_V_HEAD * D_STATE * D_STATE * 4
                plan.append(self._gemv(p + "attn_qkv.weight", b["hx"], b["qkv"], CONV_C, N_EMBD))
                plan.append(self._gemv(p + "attn_gate.weight", b["hx"], b["z"], 4096, N_EMBD))
                plan.append(self._p(
                    "q35_gemv_f32_ba", [W, W, b["hn"], b["ba"]], [c_uint(N_EMBD)],
                    (32, 1, 1), threads=(32, 1, 1),
                    offsets=[self.woff(p + "ssm_beta.weight"), self.woff(p + "ssm_alpha.weight"), 0, 0]))
                plan.append(self._p(
                    "q4_gdn_conv_step",
                    [b["conv"], b["qkv"], W, b["co"], b["conv"]],
                    [c_uint(CONV_C), c_uint(0)], (CONV_C, 1, 1),
                    offsets=[cbase, 0, self.woff(p + "ssm_conv1d.weight"), 0, cbase]))
                plan.append(self._p(
                    "q4_l2norm_qk",
                    [b["co"], b["q"], b["k"], b["ba"], W, W,
                     b["beta"], b["g"]],
                    [c_float(EPS)], (32, 1, 1), threads=(32, 1, 1),
                    offsets=[0, 0, 0, 0,
                             self.woff(p + "ssm_dt.bias"), self.woff(p + "ssm_a"), 0, 0]))
                plan.append(self._p(
                    "q4_gdn_rec",
                    [b["ssm"], b["q"], b["k"], b["co"], b["o"], b["beta"], b["g"]],
                    [], (128, 32, 1), threads=(32, 1, 1),
                    offsets=[sbase, 0, 0, 4096 * 4, 0, 0, 0]))
                plan.append(self._p(
                    "q35_gdn_gate_fwd",
                    [b["o"], W, b["z"], self.sbuf, b["u_perm"]],
                    [c_float(EPS)], (8, 1, 1), threads=(512, 1, 1),
                    offsets=[0, self.woff(p + "ssm_norm.weight"), 0, self.soff[4096], 0]))
                plan.append(self._gemv(p + "ssm_out.weight", b["u_perm"], b["delta"], N_EMBD, 4096))
            plan.append(self._add_norm(b["delta"], p + "post_attention_norm.weight", b["hn2"]))
            plan.append(self._fwht(b["hn2"], b["hx2"], N_EMBD))
            plan.append(self._gemv(p + "ffn_gate.weight", b["hx2"], b["g9"], N_FF, N_EMBD))
            plan.append(self._gemv(p + "ffn_up.weight", b["hx2"], b["u9"], N_FF, N_EMBD))
            plan.append(self._p(
                "q35_silu_fwht", [b["g9"], b["u9"], self.sbuf, b["hgu"]],
                [], (N_FF // 512, 1, 1), threads=(512, 1, 1),
                offsets=[0, 0, self.soff[N_FF], 0]))
            plan.append(self._gemv(p + "ffn_down.weight", b["hgu"], b["delta"], N_EMBD, N_FF))
            nxt = f"blk.{il + 1}.attn_norm.weight" if il + 1 < N_LAYER else "output_norm.weight"
            plan.append(self._add_norm(b["delta"], nxt, b["hn_final"] if il + 1 == N_LAYER else b["hn"]))
        if N_LAYER == 0:
            plan.append(self._norm(b["x"], "output_norm.weight", b["hn_final"]))
        plan.append(self._fwht(b["hn_final"], b["y_head"], N_EMBD))
        plan.append(self._gemv("token_embd.weight", b["y_head"], b["logits"], VOCAB, N_EMBD))
        plan.append(self._p(
            "q4_argmax", [b["logits"], b["argmax"]], [c_uint(VOCAB)],
            (1, 1, 1), threads=(1024, 1, 1)))
        self.plan = plan

    def _dyn_specs(self, pos: int) -> dict[int, tuple]:
        """Position-dependent KV-cache write + dense GQA attention specs per ql slot."""
        cached = self._dyn_cache.get(pos)
        if cached is not None:
            return cached
        b = self.b
        cell_len = pos + 1
        specs = {}
        for q in self.full_slot.values():
            kbase = q * CTX * N_KV_HEAD * HEAD_DIM * 4
            kv = self._p(
                "q4_cache_kv", [b["kk"], b["vv"], b["kcache"], b["vcache"]],
                [c_uint(N_KV_HEAD * HEAD_DIM), c_uint(pos * N_KV_HEAD * HEAD_DIM)],
                (N_KV_HEAD * HEAD_DIM, 1, 1),
                offsets=[0, 0, kbase, kbase])
            attn = self._p(
                "q4_qsa_attn",
                [b["qattn"], b["gate"], b["kcache"], b["vcache"], b["cells"], b["oattn"]],
                [c_uint(cell_len), c_uint(N_Q_HEAD), c_uint(N_KV_HEAD),
                 c_uint(HEAD_DIM), c_float(0.0625)],
                (N_Q_HEAD, 1, 1), threads=(32, 1, 1),
                offsets=[0, 0, kbase, kbase, 0, 0])
            specs[q] = (kv, attn)
        self._dyn_cache[pos] = specs
        return specs

    def embed(self, tok: int) -> np.ndarray:
        info = self.by_name["token_embd.weight"]
        rb = (N_EMBD // 128) * 28  # 560 B, PTQ1_0 row
        off = self.data_start + info.offset + tok * rb
        return qh.dequant_row_ptq1_0(self.mm[off:off + rb], N_EMBD)

    def step(self, tok: int, pos: int | None = None, want_logits: bool = False) -> np.ndarray | int:
        """Advance one token; return argmax id (or full logits if want_logits)."""
        if pos is None:
            pos = self.pos
        assert pos == self.pos and 0 <= pos < CTX, (pos, self.pos)
        g, b = self.gpu, self.b
        # Embedded row is INV_2560(z) = signs * (FWHT(z)) (§2.4).
        g.upload(b["emb_z"], self.embed(tok))
        if pos < CTX:
            g.upload(b["cells"], np.arange(pos + 1, dtype=np.uint32))
        i = np.arange(32, dtype=np.float64)
        a = pos * np.power(ref.ROPE_BASE, -i / 32.0)
        cs = np.zeros(64, dtype=np.float32)
        sn = np.zeros(64, dtype=np.float32)
        cs[:32], sn[:32] = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
        g.upload(b["cos"], cs)
        g.upload(b["sin"], sn)

        g.begin()
        g.encode_prepared(self._fwht(b["emb_z"], b["x"], N_EMBD, inverse=1))
        di = 0
        for item in self.plan:
            if isinstance(item, _Dyn):
                for spec in self._dyn_specs(pos)[item.q]:
                    g.encode_prepared(spec)
            else:
                g.encode_prepared(item)
        g.commit()
        self.pos += 1
        if want_logits:
            return np.frombuffer(g.read(b["logits"], VOCAB * 4), dtype=np.float32).copy()
        return int(np.frombuffer(g.read(b["argmax"], 4), dtype=np.uint32)[0])

    def reset(self):
        """Clear all recurrent / KV state and rewind position."""
        g, b = self.gpu, self.b
        # Bulk zero all recurrent / KV state buffers.
        g.upload(b["conv"], np.zeros(24 * 4 * CONV_C, dtype=np.float32))
        g.upload(b["ssm"], np.zeros(24 * N_V_HEAD * D_STATE * D_STATE, dtype=np.float32))
        g.upload(b["kcache"], np.zeros(8 * CTX * N_KV_HEAD * HEAD_DIM, dtype=np.float32))
        g.upload(b["vcache"], np.zeros(8 * CTX * N_KV_HEAD * HEAD_DIM, dtype=np.float32))
        self.pos = 0
        self._dyn_cache.clear()

    def close(self):
        del self.b
        del self.W
        del self.gpu
        self.mm.close()
        self.f.close()
        self.reader.close()


def verify(gguf: str | os.PathLike = GGUF_PATH, ref_bin: str | os.PathLike = REF_PATH,
           ids: list[int] | None = None, save: str | os.PathLike | None = None) -> int:
    ref_bin = pathlib.Path(ref_bin)
    ref1 = pathlib.Path(str(ref_bin) + ".step1")
    if not ref_bin.is_file() or not ref1.is_file():
        print(f"missing reference logits: {ref_bin} / {ref1}", file=sys.stderr)
        return 2
    ids = ref.PROMPT_IDS if ids is None else list(ids)
    want_argmax = 9419 if ids is None else None
    want_top5 = ref.WANT_TOP5 if ids is None else None
    want_step1 = ref.WANT_STEP1 if ids is None else None

    t0 = time.perf_counter()
    dec = BonsaiMetal(gguf)
    t_init = time.perf_counter() - t0
    print(f"init={t_init:.2f}s page_base={dec.base} delta={dec.delta} "
          f"size_aligned={dec.size_aligned} dispatches/token={len(dec.plan) + len(dec.full_layers) + 1}")
    logits = None
    t_start = None
    for pos, tok in enumerate(ids):
        last = (pos == len(ids) - 1)
        if pos == 1:
            t_start = time.perf_counter()
        logits = dec.step(tok, pos, want_logits=last)
    t_end = time.perf_counter()
    dec_times = 0.0
    argmax = int(np.argmax(logits))
    c0 = ref.compare("prompt", logits, np.fromfile(ref_bin, dtype=np.float32),
                     int(np.argmax(np.fromfile(ref_bin, dtype=np.float32))) if want_argmax is None else want_argmax,
                     want_top5)
    s1 = dec.step(argmax, len(ids), want_logits=True)
    c1 = ref.compare("step1", s1, np.fromfile(ref1, dtype=np.float32),
                     int(np.argmax(np.fromfile(ref1, dtype=np.float32))) if want_step1 is None else want_step1)
    if save is not None:
        logits.tofile(str(save))
        s1.tofile(str(save) + ".step1")
        print(f"saved logits -> {save} / {save}.step1")
    ms = (t_end - t_start) / (len(ids) - 1) * 1000.0
    print(f"single-token decode: {ms:.3f} ms/token ({1000.0 / ms:.2f} t/s) over {len(ids) - 1} timed steps")
    dec.close()
    return 0 if (c0["ok"] and c1["ok"]) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="run the 19-id + step1 logits gate")
    ap.add_argument("--gguf", default=str(GGUF_PATH))
    ap.add_argument("--ref", default=str(REF_PATH))
    ap.add_argument("--ids", default=None, help="comma-separated prompt ids (default: 19-id gate)")
    ap.add_argument("--save", default=None, help="optional path prefix to save computed logits")
    args = ap.parse_args()
    if not args.verify:
        ap.print_help()
        return 2
    ids = [int(x) for x in args.ids.split(",")] if args.ids else None
    return verify(args.gguf, args.ref, ids, args.save)


if __name__ == "__main__":
    raise SystemExit(main())
