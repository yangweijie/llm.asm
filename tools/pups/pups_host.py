#!/usr/bin/env python3
"""S5: 40-layer single-token greedy forward of Pack-of-Pups on Metal, no unpack.

`qwen4_host.Qwen4Metal` already encodes the whole architecture for this exact
geometry (D=2048, 40 layers = 30 GDN + 10 QSA, 256 experts top-8, ff=512,
16/2 heads, hc=4, PLE at layer 1, `kernels_qwen4.msl` + `kernels_qwen35.msl`).
S5 therefore keeps that control flow -- `_ple`, `_hc_read`, `_gdn`, `_qsa`,
`_hc_write` are inherited unchanged -- and replaces only the weight source:

  dense roles   `pups_dense.stage_role` (S2, bit-level verified) builds the role
                buffers the engine expects: Q8_0 (dtype 8) for the 426 8-bit
                pairs, BF16 passthrough (dtype 30) and the exact BF16->F32
                widening (dtype 0).  Each role buffer becomes its own MTLBuffer,
                so `_wbuf()` is `(buffer, 0)` and `_t()` reports the staged
                dtype; `_gemv` then picks q4_gemv_sg4 / _bf16 / _f32 by itself.
  embedding     rows are decoded from the pack's mmap per token (`_embed_tok`),
                the same way the engine decodes its IQ4_NL embedding rows.
  lm_head       staged Q8_0 like every other role (540 MB), so the final GEMV is
                the engine's own `q4_gemv_sg4`.
  PLE rows      `pups_engram.EngramTable` (S3): 16 rows x 128 ternary values per
                token, gathered from the LRU-cached `lookup/*.tern` shards at
                28 B per row.  `_ple_emb_row` is the only override the PLE path
                needs; the hash constants come from the pack's own metadata.
  experts       `kernels_pups_moe.msl` (S4) `pp_moe_*` with the activation-side
                `q35_fwht_sign(inverse=1, perm=0)`.  Only the 8 routed experts of
                a layer are streamed into compact buffers
                (`kernels_pups_moe_stream.msl`, which reuses `pp_row_dot`
                verbatim and takes a row map), so ~7 MB of expert bytes stay
                resident instead of the 8.7 GB of trits.
  MTP           not implemented: `pack.json` has no MTP tensors (spec §3.1), so
                the decode is plain single-token greedy.

Routing decides *which* expert bytes to stream, so a layer is two command
buffers: CB1 ends at `q4_moe_route`, the host reads `sel[8]`, copies the byte
ranges of those 8 experts, then CB2 runs the expert kernels.  That is 80
command buffers per token instead of one; it is a correctness/memory stage
(spec ⑥ S5), not a latency one.

Nothing is unpacked: every weight byte is a slice of the pack's mmap, decoded
by the verified S2/S3/S4 modules or by the kernels themselves.

Usage:
    python3 -B tools/pups/pups_host.py [tok]          # one forward, print top-2
    python3 -B tools/pups/pups_host.py [tok] --gen 4  # + 4-token greedy chain
"""
from __future__ import annotations

import collections
import ctypes
import fcntl
import json
import mmap
import os
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float, c_uint, c_uint64, c_void_p

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METAL = ROOT / "01-qwen3-inference" / "arm64" / "metal"
sys.path.insert(0, str(METAL))
sys.path.insert(0, str(HERE))

import qwen4_host as q4h  # noqa: E402
import pups_dense as pd  # noqa: E402
from pups_engram import EngramHash, EngramTable  # noqa: E402
from pups_pack import DEFAULT, Pack  # noqa: E402
from qwen4_host import CTX, M4Metal, Qwen4Metal  # noqa: E402

# staged dtype -> the engine's ggml dtype code (`_gemv` and the kernels switch on it)
DTYPE_CODE = {"q8_0": 8, "q4_k": 12, "bf16": 30, "f32": 0, "i64": 31}

# Concatenated into ONE Metal source, in this order (the same set qwen35_host.py
# compiles, plus the S4/S5 expert kernels): kernels_qwen35.msl uses q4_sigmoid
# from kernels_qwen4.msl and ptq1_0_lut from kptq1_table.msl, and
# kernels_pups_moe_stream.msl uses pp_row_dot / kT5 / kTF / kNz from
# kernels_pups_moe.msl.
SOURCE_FILES = ("q4exp_tables.msl", "kptq1_table.msl", "kernels_qwen4.msl",
                "kernels_qwen35.msl", "kernels_pups_moe.msl",
                "kernels_pups_moe_stream.msl")

EMBED_KEY = "model.language_model.embed_tokens.weight"
F_NOCACHE = 48          # fcntl(F_NOCACHE): read the expert bytes from the device, not the page cache


def load_source() -> str:
    return "\n".join((METAL / f).read_text() for f in SOURCE_FILES)


def steps_table(levels) -> np.ndarray:
    """steps[code*5 + nnz] = clamp(1 + levels[code]/sqrt(max(nnz,1)), .125, 2) in f32.

    Same table `kernels_pups_moe.msl:64-66` documents and test_pups_moe.py builds.
    """
    lv = np.asarray(levels, np.float32)
    t = np.zeros(20, np.float32)
    for c in range(4):
        for nz in range(5):
            used = np.float32(np.sqrt(np.float32(max(nz, 1))))
            v = np.float32(1.0) + lv[c] / used
            t[c * 5 + nz] = min(max(v, np.float32(0.125)), np.float32(2.0))
    return t


class Role:
    """One staged engine buffer: its ggml dtype code, geometry and MTLBuffer."""
    __slots__ = ("dtype", "rows", "K", "buf", "nbytes")

    def __init__(self, dtype, rows, K, buf, nbytes):
        self.dtype, self.rows, self.K, self.buf, self.nbytes = dtype, rows, K, buf, nbytes


class ExpertProj:
    """The 8 routed experts of one projection, packed into compact buffers.

    Slot `k` holds expert `sel[k]` at row `rowmap[k]`; see
    kernels_pups_moe_stream.msl for the row-map / base-3 phase contract.
    """

    def __init__(self, gpu, K: int, rpe: int, nslots: int = 8):
        self.K, self.rpe, self.nslots = K, rpe, nslots
        self.tri_n = (nslots * (rpe + 8) * K) // 5 + 64
        self.scl_n = (nslots * (rpe + 8) * K) // 256 + 64      # f16 entries
        self.rat_n = (nslots * (rpe + 8) * K) // 16 + 64       # bytes
        self.tri, self.tri_p = _new_buffer(gpu, self.tri_n)
        self.scl, self.scl_p = _new_buffer(gpu, 2 * self.scl_n)
        self.rat, self.rat_p = _new_buffer(gpu, self.rat_n)
        self.rowmap, self.rowmap_p = _new_buffer(gpu, 4 * nslots)
        self.rowmap_np = np.zeros(nslots, np.uint32)

    @property
    def bytes(self) -> int:
        return self.tri_n + 2 * self.scl_n + self.rat_n + 4 * self.nslots

    def _slot(self, k, e, prev_row, prev_end):
        """Row for slot k holding expert e: phase-correct and past the last slot."""
        K, rpe = self.K, self.rpe
        d = ((e & 63) * rpe * K) % 5
        r = k * rpe if prev_row is None else max(k * rpe, prev_row + rpe)
        for _ in range(64):
            # row*K must keep the source phase, and the trit byte span must
            # not reach into the previous slot
            if (r * K) % 5 == d and (r * K) // 5 >= prev_end:
                return r
            r += 1
        raise RuntimeError("no phase-correct slot")          # pragma: no cover

    def stage(self, views, sel) -> list[int]:
        """Copy the byte ranges of `sel` into the slots; returns the row map."""
        tri, scl, rat = views
        prev_row, prev_end = None, 0
        for k, e in enumerate(sel):
            e = int(e)
            p, src = e >> 6, (e & 63) * self.rpe
            base = src * self.K
            d = base % 5                                    # source digit phase
            nb = (d + self.rpe * self.K + 4) // 5           # bytes the slot needs
            r = self._slot(k, e, prev_row, prev_end)
            dst = (r * self.K) // 5
            ctypes.memmove(self.tri_p + dst, tri[p].ctypes.data + base // 5, nb)
            nsc = (self.rpe * self.K) // 256
            ctypes.memmove(self.scl_p + 2 * ((r * self.K) // 256),
                           scl[p].ctypes.data + 2 * (base // 256), 2 * nsc)
            nrt = (self.rpe * self.K) // 16
            ctypes.memmove(self.rat_p + (r * self.K) // 16,
                           rat[p].ctypes.data + base // 16, nrt)
            self.rowmap_np[k] = r
            prev_row, prev_end = r, dst + nb
        ctypes.memmove(self.rowmap_p, self.rowmap_np.ctypes.data, 4 * self.nslots)
        return [int(x) for x in self.rowmap_np]

    def stage_slots(self, parts, sel, pool=None, slot_of=None) -> list[int]:
        """`stage` from per-slot arrays instead of the pack's mmap views.

        `parts[k]` is the (trits, scale, ratio) byte arrays of slot k's expert,
        each starting at that expert's first trit / first scale / first ratio
        -- exactly what `stage` copies out of the pack.  Used by the expert
        LRU cache: a hit is a RAM memmove instead of a page-in.

        The slot rows are computed first (they depend on each other), then the
        copies run on `pool` when one is given: in-chain each layer's source
        arrays are cold, so a single thread gets ~6 GB/s where 4-8 threads
        reach the machine's RAM bandwidth.
        """
        if slot_of is None:
            slot_of = list(range(len(sel)))
        plan = []
        prev_row, prev_end = None, 0
        rows = [0] * len(parts)
        for k, e in enumerate(sel):
            e = int(e)
            tri, scl, rat = parts[k]
            r = self._slot(k, e, prev_row, prev_end)
            dst = (r * self.K) // 5
            plan.append((k, r, dst))
            rows[k] = r
            prev_row, prev_end = r, dst + tri.nbytes

        def copy(item):
            k, r, dst = item
            tri, scl, rat = parts[k]
            ctypes.memmove(self.tri_p + dst, tri.ctypes.data, tri.nbytes)
            ctypes.memmove(self.scl_p + 2 * ((r * self.K) // 256),
                           scl.ctypes.data, scl.nbytes)
            ctypes.memmove(self.rat_p + (r * self.K) // 16, rat.ctypes.data, rat.nbytes)

        if pool is None or len(plan) < 2:
            for item in plan:
                copy(item)
        else:
            list(pool.map(copy, plan))
        for i, k in enumerate(slot_of):
            self.rowmap_np[i] = rows[k]
        ctypes.memmove(self.rowmap_p, self.rowmap_np.ctypes.data, 4 * self.nslots)
        return [int(x) for x in self.rowmap_np]


class SlotPool:
    """Phase-correct expert slots for one projection, held in GPU buffers.

    An expert's trits are a base-3 stream, so its bytes must start at a row
    whose phase `(row * K) % 5` equals the expert's own phase
    `((e & 63) * rpe * K) % 5`.  Slot k sits at row `k * S` with `S = rpe + 8`,
    which is wide enough that consecutive slots never overlap, and its phase is
    `(k * S * K) % 5` -- a bijection on Z/5 as long as `S * K % 5 != 0`
    (gate_up: 1, down: 2), so every phase appears once per 5 consecutive slots.

    Caching the expert *in* the slot removes the per-layer memmove: a hit only
    writes the slot's row into `rowmap`.
    """

    def __init__(self, gpu, K: int, rpe: int, nslots: int):
        self.K, self.rpe, self.nslots = K, rpe, nslots
        self.S = rpe + 8
        self.pmul = (self.S * K) % 5
        if self.pmul == 0:
            raise ValueError("slot spacing has a fixed phase")
        self.tri_n = nslots * self.S * K // 5 + 64
        self.scl_n = nslots * self.S * K // 256 + 64
        self.rat_n = nslots * self.S * K // 16 + 64
        self.tri, self.tri_p = _new_buffer(gpu, self.tri_n)
        self.scl, self.scl_p = _new_buffer(gpu, 2 * self.scl_n)
        self.rat, self.rat_p = _new_buffer(gpu, self.rat_n)
        # free lists are indexed by PHASE, not by slot index: for `down` the
        # phase is (2k) % 5, so slot k does not belong to list k.
        self.free = [[] for _ in range(5)]
        for k in range(nslots):
            self.free[self.phase_of(k)].append(k)

    def row(self, k: int) -> int:
        return k * self.S

    def phase_of(self, k: int) -> int:
        return (k * self.pmul) % 5

    def take(self, phase: int):
        """Pop a free slot whose phase matches, or None."""
        return self.free[phase].pop() if self.free[phase] else None

    def give(self, k: int):
        self.free[self.phase_of(k)].append(k)

    def write(self, k: int, tri, scl, rat):
        ctypes.memmove(self.tri_p + (self.row(k) * self.K) // 5, tri.ctypes.data, tri.nbytes)
        ctypes.memmove(self.scl_p + 2 * ((self.row(k) * self.K) // 256), scl.ctypes.data, scl.nbytes)
        ctypes.memmove(self.rat_p + (self.row(k) * self.K) // 16, rat.ctypes.data, rat.nbytes)


def _new_buffer(gpu, nbytes: int):
    """MTLBuffer of `nbytes` plus its host pointer (no extra Python copy)."""
    buf = q4h._send(gpu.device, "newBufferWithLength:options:", c_void_p,
                    [c_uint64, c_uint64], nbytes, 0)
    if not buf:
        raise RuntimeError(f"newBufferWithLength({nbytes}) failed")
    return buf, q4h._send(buf, "contents", c_void_p, [])


def _upload(gpu, buf_p, arr):
    arr = np.ascontiguousarray(arr)
    ctypes.memmove(buf_p, arr.ctypes.data, arr.nbytes)


class PupsMetal(Qwen4Metal):
    """`Qwen4Metal` with the pack as its weight source (see the module docstring)."""

    def __init__(self, folder=DEFAULT, hot_shards: int = 30, verbose: bool = True,
                 xcache_mb: int | None = None):
        self.folder = pathlib.Path(folder)
        self.pack = Pack(folder)
        self.engram = EngramTable(folder, hot=hot_shards)
        self.ehash = EngramHash.from_pack(folder, pack=self.pack)
        tc = json.loads((self.folder / "config.json").read_text())
        tc = tc.get("text_config", tc)

        # layer schedule: `full_attention_interval` 4 -> QSA at 3,7,...,39
        types = tc["layer_types"]
        if len(types) != 40:
            raise ValueError(f"{len(types)} layer types")
        self.rec_mask = sum(1 << l for l, t in enumerate(types) if t == "linear_attention")
        ple = sorted({int(k.split(".")[3]) for k in self.pack.shapes
                      if k.endswith("ple.key_proj.weight")})
        self.ple_layer = ple[0]                     # 0-based; config says [2] (1-based)
        self.ple_eos = int(tc.get("eos_token_id", 248044))
        self.ple_n, self.ple_per = 3, 8
        self.ple_mult = list(self.ehash.mult)
        self.ple_off = list(self.ehash.offsets)
        self.ple_voc = list(self.ehash.vocab)
        self.inv_freq = np.array([self.THETA ** (-2.0 * i / self.RDIM)
                                  for i in range(self.RDIM // 2)], dtype=np.float64)

        self.gpu = M4Metal(load_source())
        self.Wbufs = []                             # every weight is a staged buffer
        self.tensors = {}
        self.extra_bufs = {}
        self.toks = [-1, -1, -1]
        self._enc_ctx = None
        self._spec_cache = {}
        self._ssm_swap = 0
        self._rope_cache, self._rope_state = {}, {}
        self._cells_cache, self._cells_state = {}, {}
        self._wbuf_cache = {}
        self._emb_cache = {}
        self._ple_row_cache = {}
        self._exv = {}
        # expert LRU cache (see _stage_experts); PUPS_XCACHE_MB=0 disables it
        mb = int(os.environ.get("PUPS_XCACHE_MB", xcache_mb if xcache_mb is not None else 6144))
        self.xcache_cap = max(mb, 0) << 20
        self.xcache = collections.OrderedDict()
        self.xcache_bytes = self.xcache_hit = self.xcache_miss = 0
        self.xcache_qd = int(os.environ.get("PUPS_XCACHE_QD", 16))
        self.xread_bytes = 0
        self._xfile, self._xname, self._fds = {}, {}, {}
        self.mtp_roles = {}
        self.mtp_bytes = 0
        self._xpool = None
        self._alloc_state_pups()
        self._stage_roles(verbose)
        self._init_expert_buffers()
        if (pathlib.Path(self.folder) / "mtp" / "mtp.bin").exists():
            self._load_mtp()
        self._ndisp = 0

    # -- GPU state ---------------------------------------------------------
    def _alloc_state_pups(self):
        """`qwen4_host.py:420-458` minus the two-token (b2) and MTP scratch.

        Keys and sizes are the engine's, so its methods work unchanged; a
        single-token path never touches b2, and the pack has no MTP tensors.
        The buffers are plain MTLBuffers (no `M4Metal.buffer` string copy kept
        alive), which is 286 MB of the budget that would otherwise be doubled.
        """
        def mk(nbytes):
            buf, p = _new_buffer(self.gpu, max(int(nbytes), 4))
            ctypes.memset(p, 0, int(nbytes))
            return buf

        spec = {                                   # itemsize, count
            "res": (4, 8192), "xn": (4, 8192), "li": (4, 260), "lo": (4, 256),
            "lo_silu": (4, 256), "gate": (4, 8192), "x": (4, 2048), "o": (4, 4096),
            "o2": (4, 2048), "inj": (4, 4), "qkvz": (4, 12288), "ba": (4, 64),
            "co": (4, 8192), "qn": (4, 2048), "kn": (4, 2048), "beta": (4, 32),
            "g": (4, 32), "zsig": (4, 4096), "qg": (4, 8192), "q16": (4, 4096),
            "g16": (4, 4096), "k": (4, 512), "v": (4, 512), "kn2": (4, 512),
            "iq": (4, 512), "R": (4, 128), "pk": (4, 128), "attn_o": (4, 4096),
            "cells": (4, 2051), "scores": (4, 2051), "top": (4, q4h.NTOP),
            "used": (1, q4h.NB), "logits_e": (4, 256), "sel": (4, 8), "w": (4, 8),
            "gt": (4, 512), "up": (4, 512), "gu": (4, 512), "down": (4, 2048),
            "gt8": (4, 8 * 512), "up8": (4, 8 * 512), "gu8": (4, 8 * 512),
            "down8": (4, 8 * 2048),
            "sh": (4, 2048), "sg": (4, 1), "ple_emb": (4, 2048),
            "ple_key": (4, 8192), "ple_val": (4, 2048), "ple_qry": (4, 8192),
            "ple_gated": (4, 8192), "ple_nrm": (4, 8192), "ple_conv": (4, 10 * 8192),
            "ple_out": (4, 8192), "ple_w": (4, 32768), "cos": (4, 32), "sin": (4, 32),
            "cos2": (4, 32), "sin2": (4, 32),
            "ssm": (4, 30 * 32 * 128 * 128), "gdn_conv": (4, 30 * 4 * 8192),
            "kcache": (4, q4h.NQSA * CTX * 2 * 256), "vcache": (4, q4h.NQSA * CTX * 2 * 256),
            "ikr_hist": (4, q4h.NQSA * CTX * 128), "ip": (4, q4h.NQSA * q4h.NB * 512),
            "logits": (4, 248320), "am_idx": (4, 4),
            # MTP (nextn) draft head scratch: e/e2/h2, the 4-stream eh_proj
            # output, the draft residual and its logits (qwen4_host.py:445-448)
            "e": (4, 2048), "e2": (4, 2048), "h2": (4, 8192),
            "mtp_eh": (4, 4 * 4096), "mtp_R": (4, 8192), "mtp_logits": (4, 248320),
        }
        self._spec = spec
        self.b = {k: mk(it * n) for k, (it, n) in spec.items()}
        self.state_bytes = sum(it * n for it, n in spec.values())
        # two-token verify pass: every scratch buffer exists twice (qwen4_host.py:453)
        self.b2 = {k: (mk(it * n), mk(it * n)) for k, (it, n) in spec.items()}
        # the two-token SSM ping-pong writes token 0's whole state here
        self.snap_ssm = mk(4 * 30 * 32 * 128 * 128)
        self.snap_conv = mk(4 * 30 * 4 * 8192)
        self.snap_ple = mk(4 * 10 * 8192)

    # -- dense roles -------------------------------------------------------
    def _stage_roles(self, verbose=True):
        self.roles = {}
        total = 0
        # Two passes so the 1.81 GB shared.safetensors page cache is released
        # before the second pass's buffers exist: pass 0 is every role whose
        # first part lives in shared.safetensors, pass 1 the native/lm_head ones.
        shared = self.pack._files["shared.safetensors"][0]

        def first_file(role, layer):
            key = pd.role_parts(role, layer)[0].key
            if key + ".q" in self.pack._where:
                return self.pack.raw(key + ".q")[0][0]
            return self.pack.raw(key)[0][0]

        todo = [rl for rl in pd.engine_tensors() if rl[0] != 1]
        todo.sort(key=lambda rl: 0 if first_file(*rl) is shared else 1)
        for role, layer in todo:
            if role == 1:                    # embedding rows: decoded per token
                continue
            st = pd.stage_role(self.pack, role, layer)
            data, dtype = st.data, st.dtype
            if role == 11:
                # q4_shexp_finish1 takes `device const float *`; the pack's
                # shared_expert_gate is BF16, so widen exactly (as pups_dense does
                # for the roles in its F32_ROLES).
                data = pd.bf16_to_f32(np.asarray(data, np.uint16))
                dtype = "f32"
            arr = np.ascontiguousarray(data)
            buf, _ = _new_buffer(self.gpu, arr.nbytes)
            _upload(self.gpu, q4h._send(buf, "contents", c_void_p, []), arr)
            self.roles[(role, layer)] = Role(DTYPE_CODE[dtype], st.rows, st.K, buf, arr.nbytes)
            total += arr.nbytes
            if (len(self.roles) % 96) == 0:
                self._drop_staged_pages()    # release files that are complete
        self.staged_bytes = total
        dropped = self._drop_staged_pages()
        if verbose:
            print(f"staged {len(self.roles)} role buffers, {total / 2**30:.2f} GiB "
                  f"(Q8_0 / BF16 / F32 as pups_dense produces them); "
                  f"{dropped} fully-staged files released from the page cache", flush=True)

    def _drop_staged_pages(self):
        """MADV_DONTNEED every dense file whose tensors are all GPU buffers now.

        The pack's mmaps are read once while staging; a file that nothing reads
        again (shared.safetensors, 1.81 GB) does not need to stay resident.
        embeddings (embed rows per token) and experts / lookup (per layer) are
        kept, and `logical <= keys` makes the rule fail safe.
        """
        import mmap as _mm
        if not hasattr(_mm, "MADV_DONTNEED"):
            return 0
        keys = set()
        for role, layer in self.roles:
            for part in pd.role_parts(role, layer):
                keys.add(part.key)
        dropped = 0
        for name, (mm, _start) in self.pack._files.items():
            if not name.endswith(".safetensors"):
                continue
            phys = [k for k, v in self.pack._where.items() if v[0][0] is mm]
            if not phys:
                continue
            logical = {(k[:-2] if k.endswith((".q", ".s")) else k) for k in phys}
            if logical <= keys:
                try:
                    mm.madvise(_mm.MADV_DONTNEED)
                    dropped += 1
                except (OSError, ValueError):
                    pass
        return dropped

    def _role(self, role, layer):
        """A staged pack role, or the MTP head's layer-40 tensor (second source)."""
        key = (role, 0 if layer < 0 else layer)
        r = self.roles.get(key)
        if r is None:
            r = self.mtp_roles.get(key)
        if r is None:
            raise KeyError(f"role {role} layer {layer} not staged")
        return r

    def _t(self, role, layer):
        r = self._role(role, layer)
        return (r.dtype, (r.K, r.rows, 1, 1), 0, 0)

    def _wbuf(self, role, layer):
        return (self._role(role, layer).buf, 0)

    def _tensor_bytes(self, role, layer):
        return self._role(role, layer).nbytes

    # -- token-dependent inputs -------------------------------------------
    def _q8_rows(self, key, r0, n):
        """F32 decode of rows [r0, r0+n) of an 8-bit pack tensor, straight from the mmap."""
        mm, off, dtype, _ = self.pack.raw(key + ".q")[0]
        shape = tuple(self.pack.shapes[key])          # the .q entry itself is flat
        rows, K = int(np.prod(shape[:-1])), int(shape[-1])
        if dtype != "U8":
            raise ValueError(f"{key}.q is {dtype}")
        q = np.frombuffer(mm, np.uint8, n * K, offset=off + r0 * K)
        mms, offs = self.pack.raw(key + ".s")[0][:2]
        s = np.frombuffer(mms, np.float16, n * K // 128, offset=offs + r0 * K // 128)
        # unpack.py:114-118; the clamp is a no-op for this pack (every .s >= 1e-8)
        w = (q.astype(np.float32) - 127.0) * np.repeat(
            np.maximum(s.astype(np.float32), np.float32(1e-8)), 128)
        return w.reshape(n, K)

    def _embed_tok(self, tok):
        e = self._emb_cache.get(tok)
        if e is None:
            e = self._q8_rows(EMBED_KEY, int(tok), 1)[0]
            if len(self._emb_cache) >= 4096:
                self._emb_cache.clear()
            self._emb_cache[tok] = e
        return e

    def _ple_emb_row(self, r):
        """One Engram row (128 exact float32) from the LRU-cached `.tern` shards."""
        e = self._ple_row_cache.get(r)
        if e is None:
            e = self.engram.row(int(r))
            if len(self._ple_row_cache) >= 8192:
                self._ple_row_cache.clear()
            self._ple_row_cache[r] = e
        return e

    # -- MTP (nextn) draft head -------------------------------------------
    # The pack has no MTP tensors; `mtp/mtp.bin` next to the pack holds the base
    # model's layer-40 head (30 tensors, IQ1_S + F32/BF16, extracted by
    # tools/pups/extract_mtp.py).  It is a second weight source, addressed with
    # layer 40 through `_role`.
    def _load_mtp(self):
        import json as _json
        mdir = pathlib.Path(self.folder) / "mtp"
        idx = _json.loads((mdir / "mtp_index.json").read_text())
        f = open(mdir / "mtp.bin", "rb")
        self._mtp_file = f
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        total = 0
        for t in idx["tensors"]:
            off, n = t["offset"], t["nbytes"]
            arr = np.frombuffer(mm, np.uint8, n, offset=off)
            buf, _ = _new_buffer(self.gpu, n)
            _upload(self.gpu, q4h._send(buf, "contents", c_void_p, []), arr)
            dims = [d for d in t["dims"] if d]
            K = int(dims[0])
            rows = int(np.prod(dims[1:])) if len(dims) > 1 else 1
            self.mtp_roles[(t["role"], 40)] = Role(int(t["dtype"]), rows, K, buf, n)
            total += n
        self.mtp_bytes = total

    def mtp_draft(self, res_np, tok, pos):
        """One draft step: the token the MTP head predicts after `tok` at `pos`."""
        self.gpu.upload(self.b["mtp_R"], np.asarray(res_np, np.float32))
        self._mtp_draft_encode(self.b["mtp_R"], int(tok), int(pos), argmax_only=True)
        self.gpu.commit()
        return int(np.frombuffer(self.gpu.read(self.b["am_idx"], 4), np.uint32)[0])

    # -- two-token verify pass (MTP speculative decoding) ------------------
    # The base class's 2-token path reads roles 31/35/41/42 through
    # q4_gemv2wr_* kernels, which stride a row in 256-value blocks (Q5_K).
    # The pack stages them as Q8_0 (32-value blocks), so the same rows must go
    # through row-wise `_gemv2`, exactly like the single-token `_qsa_a_emit`.
    def _qsa2_a_emit(self, l):
        b = self.b2
        x0, x1 = b["x"]
        self._gemv2(40, l, x0, x1, b["qg"][0], b["qg"][1], 8192, 2048)
        self._ctx_encode("q4_qsa_deint2", [b["qg"][0], b["q16"][0], b["g16"][0],
                                           b["qg"][1], b["q16"][1], b["g16"][1]],
                         [c_uint(16), c_uint(256)], [4096, 1, 1])
        W43, off43 = self._wbuf(43, l)
        self._ctx_encode("q4_rmsnorm_rope2", [b["q16"][0], b["q16"][1], W43,
                                              b["cos"][0], b["sin"][0], b["cos"][1], b["sin"][1]],
                         [c_uint(256), c_float(self.EPS)], [16, 1, 1], threads=(32, 1, 1),
                         offsets=[0, 0, off43, 0, 0, 0, 0])
        self._gemv2(41, l, x0, x1, b["k"][0], b["k"][1], 512, 2048)
        self._gemv2(42, l, x0, x1, b["v"][0], b["v"][1], 512, 2048)
        W44, off44 = self._wbuf(44, l)
        self._ctx_encode("q4_rmsnorm_rope2", [b["k"][0], b["k"][1], W44,
                                              b["cos"][0], b["sin"][0], b["cos"][1], b["sin"][1]],
                         [c_uint(256), c_float(self.EPS)], [2, 1, 1], threads=(32, 1, 1),
                         offsets=[0, 0, off44, 0, 0, 0, 0])

    def _gdn2_emit(self, l, idx, swap):
        g, b = self.gpu, self.b2
        cbase, sbase = idx * 4 * 8192 * 4, idx * 32 * 128 * 128 * 4
        x0, x1 = b["x"]
        self._gemv2(35, l, x0, x1, b["qkvz"][0], b["qkvz"][1], 12288, 2048)
        self._gemv2(31, l, x0, x1, b["ba"][0], b["ba"][1], 64, 2048)
        Wdt, offdt = self._wbuf(33, l)
        Wsa, offsa = self._wbuf(30, l)
        W32, off32 = self._wbuf(32, l)
        W34, off34 = self._wbuf(34, l)
        for t in (0, 1):  # conv history is sequential in position order
            self._ctx_encode("q4_gdn_conv_step",
                     [self.b["gdn_conv"], b["qkvz"][t], W32, b["co"][t], self.snap_conv],
                     [c_uint(8192), c_uint(1 if t == 0 else 0)], [8192, 1, 1],
                     offsets=[cbase, 0, off32, 0, cbase])
        self._ctx_encode("q4_l2norm_qk2",
                 [b["co"][0], b["co"][1], b["qn"][0], b["qn"][1], b["kn"][0], b["kn"][1],
                  b["ba"][0], b["ba"][1], Wdt, Wsa,
                  b["beta"][0], b["beta"][1], b["g"][0], b["g"][1]],
                 [c_float(self.EPS)], [32, 1, 1], threads=(32, 1, 1),
                 offsets=[0, 0, 0, 0, 0, 0, 0, 0, offdt, offsa, 0, 0, 0, 0])
        cur = self.b["ssm"] if swap == 0 else self.snap_ssm
        oth = self.snap_ssm if swap == 0 else self.b["ssm"]
        for t in (0, 1):
            sin_buf = cur if t == 0 else oth
            sout_buf = oth if t == 0 else cur
            self._ctx_encode("q4_gdn_rec_io", [sin_buf, sout_buf, b["qn"][t], b["kn"][t], b["co"][t],
                                               b["o"][t], b["beta"][t], b["g"][t]],
                             [], [4, 32, 1], threads=(32, 1, 1),
                             offsets=[sbase, sbase, 0, 0, 16384, 0, 0, 0])
        self._ctx_encode("q4_gdn_norm_gate2",
                 [b["o"][0], b["o"][1], W34, b["o"][0], b["o"][1], b["qkvz"][0], b["qkvz"][1]],
                 [c_uint(128), c_float(self.EPS)], [32, 1, 1], threads=(32, 1, 1),
                 offsets=[0, 0, off34, 0, 0, 32768, 32768])
        self._gemv2(36, l, b["o"][0], b["o"][1], b["o2"][0], b["o2"][1], 2048, 4096)

    def _ple2(self, l, ctx0, ctx1, defer_ple=False):
        """`_ple` for two tokens; the pack's role 62 is already F32 (no deq_f16)."""
        g, b = self.gpu, self.b2
        W60, o60 = self._wbuf(60, l)
        W61, o61 = self._wbuf(61, l)
        W62, o62 = self._wbuf(62, l)
        W63, o63 = self._wbuf(63, l)
        W64, o64 = self._wbuf(64, l)
        W65, o65 = self._wbuf(65, l)
        if not defer_ple:
            self._upload_ple_emb_ctx(ctx0, b["ple_emb"][0])
            self._upload_ple_emb_ctx(ctx1, b["ple_emb"][1])
        self._gemv2(60, l, b["ple_emb"][0], b["ple_emb"][1], b["ple_key"][0], b["ple_key"][1], 8192, 2048)
        self._gemv2(61, l, b["ple_emb"][0], b["ple_emb"][1], b["ple_val"][0], b["ple_val"][1], 2048, 2048)
        for t in (0, 1):
            g.encode("q4_rmsnorm_w", [b["ple_key"][t], W63, b["ple_key"][t]],
                     [c_uint(2048), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                     offsets=[0, o63, 0])
            g.encode("q4_rmsnorm_w", [b["res"][t], W64, b["ple_qry"][t]],
                     [c_uint(2048), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                     offsets=[0, o64, 0])
        g.encode("q4_ple_gate2", [b["ple_key"][0], b["ple_qry"][0], b["ple_val"][0], b["ple_gated"][0],
                                  b["ple_key"][1], b["ple_qry"][1], b["ple_val"][1], b["ple_gated"][1]],
                 [c_uint(2048), c_uint(4)], [4, 1, 1], threads=(32, 1, 1))
        for t in (0, 1):
            g.encode("q4_rmsnorm_w", [b["ple_gated"][t], W65, b["ple_nrm"][t]],
                     [c_uint(2048), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                     offsets=[0, o65, 0])
        for t in (0, 1):  # PLE conv history is sequential in position order
            g.encode("q4_shift_rows", [self.b["ple_conv"]], [c_uint(8192), c_uint(10)], [8192, 1, 1])
            g.encode("q4_copy", [b["ple_nrm"][t], self.b["ple_conv"]], [c_uint(8192)], [8192, 1, 1],
                     offsets=[0, 9 * 32768, 0])
            if t == 0:
                g.encode("q4_copy", [self.b["ple_conv"], self.snap_ple], [c_uint(10 * 8192)],
                         [10 * 8192, 1, 1])
            g.encode("q4_ple_conv", [self.b["ple_conv"], W62, b["ple_out"][t]],
                     [c_uint(8192)], [8192, 1, 1], offsets=[0, o62, 0])
        g.encode("q4_vec_add3_2", [b["res"][0], b["ple_gated"][0], b["ple_out"][0],
                                   b["res"][1], b["ple_gated"][1], b["ple_out"][1]],
                 [c_uint(8192)], [8192, 1, 1])

    def _moe2_route(self, l):
        self._run_cached(("moe2_route", l), self._moe2_route_emit, l)

    def _moe2_route_emit(self, l):
        b = self.b2
        self._gemv2(10, l, b["x"][0], b["x"][1], b["logits_e"][0], b["logits_e"][1], 256, 2048)
        self._ctx_encode("q4_moe_route2", [b["logits_e"][0], b["logits_e"][1],
                                           b["sel"][0], b["sel"][1], b["w"][0], b["w"][1]],
                         [c_uint(256), c_uint(8)], [2, 1, 1], threads=(32, 1, 1))

    def _moe2_experts(self, l):
        self._run_cached(("moe2_experts", l), self._moe2_experts_emit, l)

    def _moe2_experts_emit(self, l):
        """Steps A-F for both tokens: slots 0-7 are token 0's experts, 8-15 token 1's."""
        b = self.b2
        gu, dn = self.gu, self.dn
        for t, xhs in ((0, self.xhs0), (1, self.xhs2)):
            self._ctx_encode("q35_fwht_sign", [b["x"][t], self.sgn2048, xhs],
                             [c_uint(2048), c_uint(1), c_uint(0)], [4, 1, 1], threads=(512, 1, 1))
        gt_, gs_, gr_, grm_, gtn_ = self._exp_bufs("gate_up_proj", l)
        dt_, ds_, dr_, drm_, dtn_ = self._exp_bufs("down_proj", l)
        for t, xhs, act in ((0, self.xhs0, self.act8_0), (1, self.xhs2, self.act8_2)):
            self._ctx_encode("pp_moe_gu8_s",
                             [gt_, gs_, gr_, xhs, b["gt8"][t], b["up8"][t],
                              grm_, self.steps],
                             [c_uint(2048), c_uint(512), c_uint(8), c_uint(1024),
                              c_uint(512), c_uint(gtn_)],
                             [((2 * 8 * 512) + 63) // 64, 1, 1], threads=(64, 1, 1),
                             offsets=[0, 0, 0, 0, 0, 0, t * 32, 0])
            self._ctx_encode("q4_silu_mul", [b["gt8"][t], b["up8"][t], b["gu8"][t]],
                             [c_uint(8 * 512)], [8 * 512, 1, 1])
            self._ctx_encode("q35_fwht_sign", [b["gu8"][t], self.sgn512x8, act],
                             [c_uint(8 * 512), c_uint(1), c_uint(0)], [8, 1, 1], threads=(512, 1, 1))
            self._ctx_encode("pp_moe_down8_s",
                             [dt_, ds_, dr_, act, b["down8"][t], drm_, self.steps],
                             [c_uint(512), c_uint(2048), c_uint(8), c_uint(2048), c_uint(dtn_)],
                             [((8 * 2048) + 63) // 64, 1, 1], threads=(64, 1, 1),
                             offsets=[0, 0, 0, 0, 0, t * 32, 0])
            self._ctx_encode("q4_moe_combine8", [b["o"][t], b["down8"][t], b["w"][t]],
                             [c_uint(2048), c_uint(8)], [2048, 1, 1])
        # shared expert (roles 15/16/17 are staged Q8_0 -> row-wise gemv2)
        self._gemv2(15, l, b["x"][0], b["x"][1], b["gt"][0], b["gt"][1], 512, 2048)
        self._gemv2(16, l, b["x"][0], b["x"][1], b["up"][0], b["up"][1], 512, 2048)
        self._ctx_encode("q4_silu_mul2", [b["gt"][0], b["up"][0], b["gu"][0],
                                          b["gt"][1], b["up"][1], b["gu"][1]],
                         [c_uint(512)], [512, 1, 1])
        self._gemv2(17, l, b["gu"][0], b["gu"][1], b["sh"][0], b["sh"][1], 2048, 512)
        W11, off11 = self._wbuf(11, l)
        self._ctx_encode("q4_shexp_finish2",
                         [b["o"][0], b["o"][1], b["sh"][0], b["sh"][1], b["x"][0], b["x"][1], W11],
                         [c_uint(2048), c_uint(0)], [1, 1, 1], threads=(256, 1, 1),
                         offsets=[0, 0, 0, 0, 0, 0, off11])

    def _stage_experts2(self, l, sel0, sel1):
        """Stage 16 experts (token 0's in slots 0-7, token 1's in 8-15)."""
        if self.pools:
            self._stage_pool(l, [(l, int(e)) for e in sel0] + [(l, int(e)) for e in sel1], 16)
            return None
        sels = [int(e) for e in sel0] + [int(e) for e in sel1]
        keys = [(l, e) for e in sels]
        # the two tokens often pick the same expert: pop once, reuse the entry
        ent, seen, miss = [None] * len(keys), {}, []
        for i, k in enumerate(keys):
            if k in seen:
                ent[i] = seen[k]
                self.xcache_hit += 1
                continue
            e_ = self.xcache.pop(k, None)
            if e_ is not None:
                seen[k] = ent[i] = e_
                self.xcache[k] = e_
                self.xcache_hit += 1
            else:
                miss.append(i)
        if miss:
            jobs = []
            for i in miss:
                l_, e = keys[i]
                for proj in ("gate_up_proj", "down_proj"):
                    p_, spans = self._expert_reqs(l_, e, proj)
                    jobs += [(i, l_, proj, p_, ext, n, off) for ext, n, off in spans]
            if self._xpool is None:
                self._xpool = ThreadPoolExecutor(self.xcache_qd)
            got = {}
            for i, proj, ext, arr in self._xpool.map(self._read_task, jobs):
                got.setdefault(i, {}).setdefault(proj, {})[ext] = arr
                self.xread_bytes += arr.nbytes
            for i in miss:
                g_ = got[i]
                ent[i] = self._cache_put(
                    keys[i],
                    tuple(g_["gate_up_proj"][k] for k in ("trits", "scale", "ratio")),
                    tuple(g_["down_proj"][k] for k in ("trits", "scale", "ratio")))
        # the two tokens often pick the same expert: stage it once and point
        # both row-map entries at it (the kernels only need the row)
        uniq, slot_of, seen2 = [], [], {}
        for k in keys:
            if k not in seen2:
                seen2[k] = len(uniq)
                uniq.append(k)
            slot_of.append(seen2[k])
        ents = [ent[keys.index(k)] for k in uniq]
        usel = [k[1] for k in uniq]
        self.gu.stage_slots([x[0] for x in ents], usel, pool=self._xpool, slot_of=slot_of)
        self.dn.stage_slots([x[1] for x in ents], usel, pool=self._xpool, slot_of=slot_of)

    def forward2_pups(self, tok0, tok1, pos, ctx_prev=(-1, -1)):
        """Two-token verify pass; returns (argmax0, argmax1, res0, res1)."""
        if not 0 <= pos < CTX - 1:
            raise ValueError(f"pos {pos} out of range [0, {CTX - 1})")
        g, b = self.gpu, self.b2
        g.upload(b["res"][0], np.tile(self._embed_tok(tok0), 4))
        g.upload(b["res"][1], np.tile(self._embed_tok(tok1), 4))
        ctx0 = self._ple_ctx([tok0, ctx_prev[0], ctx_prev[1]])
        ctx1 = self._ple_ctx([tok1, tok0, ctx_prev[0]])
        g.begin()
        gdn_idx = 0
        for l in range(40):
            if l == self.ple_layer:
                self._ple2(l, ctx0, ctx1)
            self._hc_read2(20, l)
            if (self.rec_mask >> l) & 1:
                self._gdn2(l, gdn_idx)
                gdn_idx += 1
                src = "o2"
            else:
                self._qsa2(l, l >> 2, pos)
                src = "o"
            self._hc_write2(src_key=src)
            self._hc_read2(23, l)
            self._moe2_route(l)
            self._flush()                       # both sels decide which bytes to stream
            sel0 = np.frombuffer(g.read(b["sel"][0], 32), np.uint32).copy()
            sel1 = np.frombuffer(g.read(b["sel"][1], 32), np.uint32).copy()
            self._stage_experts2(l, sel0, sel1)
            g.begin()
            self._moe2_experts(l)
            self._hc_write2()
        self._hc_read2(3, -1)
        self._gemv2(2, -1, b["x"][0], b["x"][1], b["logits"][0], b["logits"][1], 248320, 2048)
        for t in (0, 1):
            self._ctx_encode("q4_argmax", [b["logits"][t], b["am_idx"][t]],
                             [c_uint(248320)], [1, 1, 1], threads=(1024, 1, 1))
        self._flush()
        i0 = int(np.frombuffer(g.read(b["am_idx"][0], 4), np.uint32)[0])
        i1 = int(np.frombuffer(g.read(b["am_idx"][1], 4), np.uint32)[0])
        r0 = np.frombuffer(g.read(b["res"][0], 8192 * 4), np.float32).copy()
        r1 = np.frombuffer(g.read(b["res"][1], 8192 * 4), np.float32).copy()
        return i0, i1, r0, r1

    def generate_mtp_pups(self, prompt_ids, n_tokens, stop_ids=None):
        """Greedy speculative decode with the MTP draft head (exact greedy)."""
        stop = {self.ple_eos} if stop_ids is None else set(stop_ids)
        self.reset()
        hist = list(prompt_ids)
        pos, logits, res_prev = 0, None, np.zeros(8192, np.float32)
        for t in prompt_ids:
            sr = {}
            r = self.forward_pups(int(t), pos, snap_res=sr)
            logits, res_prev, pos = r["logits"], sr[39], pos + 1
        self.toks = [hist[-1], hist[-2] if len(hist) > 1 else -1,
                     hist[-3] if len(hist) > 2 else -1]
        pending = int(np.argmax(logits))
        out, stats = [], {"rounds": 0, "drafts": 0, "accepted": 0}
        while len(out) < n_tokens:
            if pending in stop:
                break
            out.append(pending)
            if len(out) >= n_tokens:
                break
            ctx_prev = (hist[-1] if hist else -1, hist[-2] if len(hist) > 1 else -1)
            d = self.mtp_draft(res_prev, pending, pos)
            stats["drafts"] += 1
            stats["rounds"] += 1
            i0, i1, r0, r1 = self.forward2_pups(pending, d, pos, ctx_prev=ctx_prev)
            if i0 == d:
                stats["accepted"] += 1
                hist += [pending, d]
                self.toks = [d, pending, ctx_prev[0]]
                pos += 2
                res_prev = r1
                if i0 in stop:
                    break
                out.append(i0)
                if len(out) >= n_tokens:
                    break
                pending = i1
            else:
                self.rollback_to_tok0()
                hist.append(pending)
                pos += 1
                res_prev = r0
                pending = i0
        return out, stats

    # -- PLE (only the conv weight handling differs) -----------------------
    def _ple(self, l):
        """`qwen4_host.py:665-692` with the role-62 F16 dequant removed.

        The pack's `ple.conv1d.weight` is native F16 and `pups_dense` widens it
        to F32 (role 62 is in F32_ROLES, because q4_ple_conv reads float*), so
        the engine's q4_deq_f16 staging step has nothing left to do.
        """
        g, b = self.gpu, self.b
        self._upload_ple_emb(self.toks)
        self._gemv(60, l, b["ple_emb"], b["ple_key"], 8192, 2048)
        self._gemv(61, l, b["ple_emb"], b["ple_val"], 2048, 2048)
        W, off = self._wbuf(63, l)
        g.encode("q4_rmsnorm_w", [b["ple_key"], W, b["ple_key"]],
                 [c_uint(2048), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                 offsets=[0, off, 0])
        W, off = self._wbuf(64, l)
        g.encode("q4_rmsnorm_w", [b["res"], W, b["ple_qry"]],
                 [c_uint(2048), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                 offsets=[0, off, 0])
        g.encode("q4_ple_gate", [b["ple_key"], b["ple_qry"], b["ple_val"], b["ple_gated"]],
                 [c_uint(2048), c_uint(4)], [4, 1, 1], threads=(32, 1, 1))
        W, off = self._wbuf(65, l)
        g.encode("q4_rmsnorm_w", [b["ple_gated"], W, b["ple_nrm"]],
                 [c_uint(2048), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                 offsets=[0, off, 0])
        g.encode("q4_shift_rows", [b["ple_conv"]], [c_uint(8192), c_uint(10)], [8192, 1, 1])
        g.encode("q4_copy", [b["ple_nrm"], b["ple_conv"]], [c_uint(8192)], [8192, 1, 1],
                 offsets=[0, 9 * 32768, 0])
        W62, o62 = self._wbuf(62, l)
        g.encode("q4_ple_conv", [b["ple_conv"], W62, b["ple_out"]],
                 [c_uint(8192)], [8192, 1, 1], offsets=[0, o62, 0])
        g.encode("q4_vec_add3", [b["res"], b["ple_gated"], b["ple_out"]],
                 [c_uint(8192)], [8192, 1, 1])

    # -- QSA (k/v projections avoid the 256-block fused kernel) ------------
    def _qsa_a_emit(self, l):
        """`qwen4_host.py:769-787` with q4_gemv2wr_s split into two GEMVs.

        q4_gemv2wr_s strides a row in 256-value blocks, which is what the
        engine's Q5_K roles 41/42 need; a staged Q8_0 row is 32-value blocks,
        so it would read only K/8 of each row.
        """
        b = self.b
        self._gemv(40, l, b["x"], b["qg"], 8192, 2048)
        self._ctx_encode("q4_qsa_deint", [b["qg"], b["q16"], b["g16"]],
                         [c_uint(16), c_uint(256)], [4096, 1, 1])
        W43, off43 = self._wbuf(43, l)
        self._ctx_encode("q4_rmsnorm_rope", [b["q16"], W43, b["cos"], b["sin"]],
                         [c_uint(256), c_float(self.EPS)], [16, 1, 1], threads=(32, 1, 1),
                         offsets=[0, off43, 0, 0])
        self._gemv(41, l, b["x"], b["k"], 512, 2048)
        self._gemv(42, l, b["x"], b["v"], 512, 2048)
        W44, off44 = self._wbuf(44, l)
        self._ctx_encode("q4_rmsnorm_rope", [b["k"], W44, b["cos"], b["sin"]],
                         [c_uint(256), c_float(self.EPS)], [2, 1, 1], threads=(32, 1, 1),
                         offsets=[0, off44, 0, 0])

    # -- experts -----------------------------------------------------------
    def _init_expert_buffers(self):
        b = self.b
        self.steps, self.steps_p = _new_buffer(self.gpu, 4 * 20)
        _upload(self.gpu, self.steps_p, steps_table(self.pack.levels))
        s512 = self.pack.signs[512].numpy()
        s2048 = self.pack.signs[2048].numpy()
        self.sgn2048, p = _new_buffer(self.gpu, 4 * s2048.size)
        _upload(self.gpu, p, s2048)
        self.sgn512x8, p = _new_buffer(self.gpu, 4 * 8 * s512.size)
        _upload(self.gpu, p, np.tile(s512, 8))
        self.xhs, self.xhs_p = _new_buffer(self.gpu, 4 * 2048)
        self.act8, self.act8_p = _new_buffer(self.gpu, 4 * 8 * 512)
        # two-token pass: per-token rotated activations + 16 expert slots
        self.xhs2, self.xhs2_p = _new_buffer(self.gpu, 4 * 2048)
        self.act8_2, self.act8_2_p = _new_buffer(self.gpu, 4 * 8 * 512)
        self.xhs0, self.act8_0 = self.xhs, self.act8
        # one packed part holds 64 experts: rows_per_expert * 64 = prod(shape[:-1])
        self.gu = ExpertProj(self.gpu, 2048, 1024, nslots=16)   # gate_up: [256,1024,2048]
        self.dn = ExpertProj(self.gpu, 512, 2048, nslots=16)    # down:    [256,2048,512]
        # zero-copy slot pools (used when the cache is on): one slot per cached
        # (layer, expert), so a hit only rewrites the row map
        # One slot pool per (layer, projection): the kernels index experts as
        # `row * K` in 32 bits, so a single global pool would overflow.  Per
        # layer the working set is ~50 experts (mean 50.6, max 101 over 64
        # tokens), so `slots_per_layer` covers it and the LRU is per layer too.
        self.slots_per_layer = 0
        self.pools = {}
        self.gu_rm = self.dn_rm = None
        self.gu_rm_p = self.dn_rm_p = None
        if self.xcache_cap:
            self.slots_per_layer = max(16, self.xcache_cap // (40 * 849 * 1024))
            self.slots_per_layer = min(self.slots_per_layer, 2032)   # row*K < 2^32
            for l in range(40):
                self.pools[(l, "gate_up_proj")] = SlotPool(
                    self.gpu, 2048, 1024, self.slots_per_layer)
                self.pools[(l, "down_proj")] = SlotPool(
                    self.gpu, 512, 2048, self.slots_per_layer)
            self.gu_rm, self.gu_rm_p = _new_buffer(self.gpu, 4 * 16)
            self.dn_rm, self.dn_rm_p = _new_buffer(self.gpu, 4 * 16)
            self.gu_rm_np = np.zeros(16, np.uint32)
            self.dn_rm_np = np.zeros(16, np.uint32)
        self.expert_bytes = self.gu.bytes + self.dn.bytes
        b["_xhs"] = self.xhs

    def _expert_views(self, l, name):
        key = (l, name)
        v = self._exv.get(key)
        if v is None:
            pre = f"model.language_model.layers.{l}.mlp.experts.{name}"
            v = []
            for ext, dt in (("trits", np.uint8), ("scale", np.float16), ("ratio", np.uint8)):
                lst = []
                for mm, off, _dt, shape in self.pack.raw(pre + "." + ext):
                    lst.append(np.frombuffer(mm, dt, int(np.prod(shape)), offset=off))
                if len(lst) != 4:
                    raise ValueError(f"{pre}.{ext}: {len(lst)} parts")
                v.append(lst)
            self._exv[key] = tuple(v)
        return v

    # -- expert LRU cache --------------------------------------------------
    # 8 of 256 experts per layer, but consecutive tokens re-pick the same
    # (layer, expert) pairs: 64 tokens of greedy decode touch 2,023 distinct
    # pairs out of 20,480 picks (90.1% repeat, working set ~1.7 GB).  The pack
    # lives on a USB SSD that delivers 0.37 GiB/s for these scattered reads, so
    # a RAM copy of the hot expert bytes is what makes a token cheap: a hit is
    # 849 KB of memmove (~0.04 ms) instead of ~7 ms of page-in.
    #
    # The miss path matters as much: the device curve (F_NOCACHE preadv on this
    # volume) is 0.12 GiB/s for our 566 KiB records at queue depth 1, 0.56 at
    # 256 KiB sequential, and ~1.0 GiB/s at QD 8-16 (10 Gbps link ceiling 1.20).
    # Page-fault-driven mmap readahead runs at QD 1, i.e. the worst point of the
    # curve, so misses go through `preadv` on a thread pool instead.
    def _expert_file(self, l, proj, ext, p):
        """(path, file offset) of part p of one expert tensor."""
        key = (l, proj, ext, p)
        got = self._xfile.get(key)
        if got is None:
            mm, off, _dt, _shape = self.pack.raw(
                f"model.language_model.layers.{l}.mlp.experts.{proj}.{ext}")[p]
            name = self._xname.get(id(mm))
            if name is None:
                name = next(n for n, (m, _s) in self.pack._files.items() if m is mm)
                self._xname[id(mm)] = name
            got = self._xfile[key] = (pathlib.Path(self.pack.folder) / name, off)
        return got

    def _fd(self, path):
        """Read-only fd on an expert shard, F_NOCACHE, opened once per process."""
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)       # device, not the page cache
            old = self._fds.setdefault(path, fd)
            if old != fd:
                os.close(fd)
                fd = old
        return fd

    @staticmethod
    def _pread_exact(fd, off, n):
        a = np.empty(n, np.uint8)
        got = 0
        while got < n:
            r = os.preadv(fd, [a[got:].data], off + got)
            if r <= 0:
                raise IOError(f"short read at {off}+{got} ({got}/{n})")
            got += r
        return a

    def _expert_reqs(self, l, e, proj):
        """(part, [(ext, nbytes, offset)]) of one expert's three byte slices.

        The three slices are exactly what `ExpertProj.stage` copies (same
        offsets, same lengths), so `stage_slots` is bit-identical to `stage`.
        """
        K, rpe = (self.gu.K, self.gu.rpe) if proj == "gate_up_proj" else (self.dn.K, self.dn.rpe)
        p, src = e >> 6, (e & 63) * rpe
        base = src * K
        return p, (("trits", (base % 5 + rpe * K + 4) // 5, base // 5),
                   ("scale", (rpe * K) // 256 * 2, base // 256 * 2),
                   ("ratio", (rpe * K) // 16, base // 16))

    def _read_task(self, job):
        """One pread of one slice; runs on the pool (see _stage_experts)."""
        i, l, proj, p, ext, n, off = job
        path, foff = self._expert_file(l, proj, ext, p)
        return i, proj, ext, self._pread_exact(self._fd(path), foff + off, n)

    def _cache_put(self, key, gu, dn):
        ent = (gu, dn)
        self.xcache[key] = ent
        self.xcache_bytes += sum(a.nbytes for a in gu) + sum(a.nbytes for a in dn)
        while self.xcache_bytes > self.xcache_cap and len(self.xcache) > 1:
            _, old = self.xcache.popitem(last=False)
            self.xcache_bytes -= sum(a.nbytes for a in old[0]) + sum(a.nbytes for a in old[1])
        self.xcache_miss += 1
        return ent

    def _exp_bufs(self, proj, l=0):
        """(trits, scales, ratios, rowmap, trit_len) for the active path."""
        if self.pools:
            pool = self.pools[(l, proj)]
            rm = self.gu_rm if proj == "gate_up_proj" else self.dn_rm
            return pool.tri, pool.scl, pool.rat, rm, pool.tri_n
        ep = self.gu if proj == "gate_up_proj" else self.dn
        return ep.tri, ep.scl, ep.rat, ep.rowmap, ep.tri_n

    def _alloc_slot(self, l, proj, phase):
        """A free slot row of this layer's pool, evicting that layer's LRU."""
        pool = self.pools[(l, proj)]
        k = pool.take(phase)
        if k is not None:
            return pool.row(k)
        for key in list(self.xcache):
            if key[0] != l:
                continue
            old = self.xcache.pop(key)
            self.pools[(l, "gate_up_proj")].give(old[0] // self.pools[(l, "gate_up_proj")].S)
            self.pools[(l, "down_proj")].give(old[1] // self.pools[(l, "down_proj")].S)
            k = pool.take(phase)
            if k is not None:
                return pool.row(k)
        raise RuntimeError(f"layer {l} slot pool exhausted")

    def _pread_into(self, ptr, fd, off, n):
        a = np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(ptr))
        got = 0
        while got < n:
            r = os.preadv(fd, [a[got:].data], off + got)
            if r <= 0:
                raise IOError(f"short read at {off}+{got}")
            got += r

    def _pool_read_task(self, job):
        i, l, proj, p, ext, n, off, k = job
        pool = self.pools[(l, proj)]
        path, foff = self._expert_file(l, proj, ext, p)
        fd = self._fd(path)
        K = pool.K
        if ext == "trits":
            ptr = pool.tri_p + (pool.row(k) * K) // 5
        elif ext == "scale":
            ptr = pool.scl_p + 2 * ((pool.row(k) * K) // 256)
        else:
            ptr = pool.rat_p + (pool.row(k) * K) // 16
        self._pread_into(ptr, fd, foff + off, n)
        return i, n

    def _stage_pool(self, l, keys, nslots):
        """Fill `keys` (len <= nslots) into pool slots and write the row maps."""
        rows = {"gate_up_proj": [0] * nslots, "down_proj": [0] * nslots}
        miss, seen = [], {}
        for i, key in enumerate(keys):
            if key in seen:
                rows["gate_up_proj"][i], rows["down_proj"][i] = seen[key]
                self.xcache_hit += 1
                continue
            ent = self.xcache.pop(key, None)
            if ent is not None:
                self.xcache[key] = ent
                seen[key] = ent
                rows["gate_up_proj"][i], rows["down_proj"][i] = ent
                self.xcache_hit += 1
            else:
                miss.append(i)
        if miss:
            jobs = []
            for i in miss:
                l_, e = keys[i]
                for proj, pool in (("gate_up_proj", self.pools[(l_, "gate_up_proj")]),
                                   ("down_proj", self.pools[(l_, "down_proj")])):
                    p_, spans = self._expert_reqs(l_, e, proj)
                    phase = ((e & 63) * pool.rpe * pool.K) % 5
                    row = self._alloc_slot(l_, proj, phase)     # the row base
                    rows[proj][i] = row
                    jobs += [(i, l_, proj, p_, ext, n, off, row // pool.S) for ext, n, off in spans]
            if self._xpool is None:
                self._xpool = ThreadPoolExecutor(self.xcache_qd)
            for i, n in self._xpool.map(self._pool_read_task, jobs):
                self.xread_bytes += n
            for i in miss:
                key = keys[i]
                self.xcache[key] = (rows["gate_up_proj"][i], rows["down_proj"][i])
                self.xcache_miss += 1
                self.xcache_bytes += 849 * 1024
        self.gu_rm_np[:nslots] = rows["gate_up_proj"]
        self.dn_rm_np[:nslots] = rows["down_proj"]
        ctypes.memmove(self.gu_rm_p, self.gu_rm_np.ctypes.data, 4 * 16)
        ctypes.memmove(self.dn_rm_p, self.dn_rm_np.ctypes.data, 4 * 16)

    def _stage_experts(self, l, sel):
        if self.pools:
            self._stage_pool(l, [(l, int(e)) for e in sel], len(sel))
            return None
        if not self.xcache_cap:                     # control mode: no cache
            rows = (self.gu.stage(self._expert_views(l, "gate_up_proj"), sel),
                    self.dn.stage(self._expert_views(l, "down_proj"), sel))
            return rows
        keys = [(l, int(e)) for e in sel]
        ent = [self.xcache.pop(k, None) for k in keys]
        miss = [i for i, x in enumerate(ent) if x is None]
        for i, k in enumerate(keys):
            if ent[i] is not None:
                self.xcache[k] = ent[i]             # refresh recency
                self.xcache_hit += 1
        if miss:
            # Every slice of every missing expert becomes one request, so the
            # pool sees QD = 8 experts x 2 projections x 3 tensors = 48 and the
            # device curve's ~1 GiB/s point instead of 6 serial preads per
            # expert (~2 ms each).  The pool is created once: building one per
            # layer costs more than the reads it schedules.
            jobs = []
            for i in miss:
                l_, e = keys[i]
                for proj in ("gate_up_proj", "down_proj"):
                    p_, spans = self._expert_reqs(l_, e, proj)
                    jobs += [(i, l_, proj, p_, ext, n, off) for ext, n, off in spans]
            if self._xpool is None:
                self._xpool = ThreadPoolExecutor(self.xcache_qd)
            got = {}
            for i, proj, ext, arr in self._xpool.map(self._read_task, jobs):
                got.setdefault(i, {}).setdefault(proj, {})[ext] = arr
                self.xread_bytes += arr.nbytes
            for i in miss:
                g = got[i]
                ent[i] = self._cache_put(
                    keys[i],
                    tuple(g["gate_up_proj"][k] for k in ("trits", "scale", "ratio")),
                    tuple(g["down_proj"][k] for k in ("trits", "scale", "ratio")))
        rows = (self.gu.stage_slots([x[0] for x in ent], sel, pool=self._xpool),
                self.dn.stage_slots([x[1] for x in ent], sel, pool=self._xpool))
        return rows

    def _moe_route_emit(self, l):
        b = self.b
        self._gemv(10, l, b["x"], b["logits_e"], 256, 2048)
        self._ctx_encode("q4_moe_route", [b["logits_e"], b["sel"], b["w"]],
                         [c_uint(256), c_uint(8)], [1, 1, 1], threads=(32, 1, 1))

    def _moe_route(self, l):
        self._run_cached(("moe_route", l), self._moe_route_emit, l)

    def _moe_experts_emit(self, l):
        """Steps A-F of kernels_pups_moe.msl's wiring, one layer's 8 experts."""
        b = self.b
        gu, dn = self.gu, self.dn
        # A. xhs_in = signs[2048] * (H512 x)/sqrt(512), 4 blocks of 512
        self._ctx_encode("q35_fwht_sign", [b["x"], self.sgn2048, self.xhs],
                         [c_uint(2048), c_uint(1), c_uint(0)], [4, 1, 1], threads=(512, 1, 1))
        # B. gate/up straight from the packed trits (up rows = 512..1023)
        gt_, gs_, gr_, grm_, gtn_ = self._exp_bufs("gate_up_proj", l)
        self._ctx_encode("pp_moe_gu8_s",
                         [gt_, gs_, gr_, self.xhs, b["gt8"], b["up8"],
                          grm_, self.steps],
                         [c_uint(2048), c_uint(512), c_uint(8), c_uint(1024),
                          c_uint(512), c_uint(gtn_)],
                         [((2 * 8 * 512) + 63) // 64, 1, 1], threads=(64, 1, 1))
        # C. silu(gate) * up
        self._ctx_encode("q4_silu_mul", [b["gt8"], b["up8"], b["gu8"]],
                         [c_uint(8 * 512)], [8 * 512, 1, 1])
        # D. that product is the down_proj input, so it is rotated per expert
        #    (signs[512] tiled 8x: block k reads signs[idx % 512])
        self._ctx_encode("q35_fwht_sign", [b["gu8"], self.sgn512x8, self.act8],
                         [c_uint(8 * 512), c_uint(1), c_uint(0)], [8, 1, 1], threads=(512, 1, 1))
        # E. down_proj of the 8 experts, K = 512
        dt_, ds_, dr_, drm_, dtn_ = self._exp_bufs("down_proj", l)
        self._ctx_encode("pp_moe_down8_s",
                         [dt_, ds_, dr_, self.act8, b["down8"],
                          drm_, self.steps],
                         [c_uint(512), c_uint(2048), c_uint(8), c_uint(2048), c_uint(dtn_)],
                         [((8 * 2048) + 63) // 64, 1, 1], threads=(64, 1, 1))
        # F. weighted combine (q4_moe_combine8 overwrites o)
        self._ctx_encode("q4_moe_combine8", [b["o"], b["down8"], b["w"]],
                         [c_uint(2048), c_uint(8)], [2048, 1, 1])
        # shared expert: q8 roles 15/16/17 + the float gate of role 11.
        # The engine fuses gate/up with q4_gemv2w_s, but that kernel strides the
        # row in 256-value blocks (`K/256`, `q4_dot_block(..., 256)`) which only
        # holds for its Q5_K roles; a staged Q8_0 row is 32-value blocks, so the
        # fused kernel would read 1/8 of K.  Two q4_gemv_sg4 calls instead.
        self._gemv(15, l, b["x"], b["gt"], 512, 2048)
        self._gemv(16, l, b["x"], b["up"], 512, 2048)
        self._ctx_encode("q4_silu_mul", [b["gt"], b["up"], b["gu"]], [c_uint(512)], [512, 1, 1])
        self._gemv(17, l, b["gu"], b["sh"], 2048, 512)
        W11, o11 = self._wbuf(11, l)
        self._ctx_encode("q4_shexp_finish1", [b["o"], b["sh"], b["x"], W11],
                         [c_uint(2048), c_uint(0)], [1, 1, 1], threads=(256, 1, 1),
                         offsets=[0, 0, 0, o11])

    def _moe_experts(self, l):
        self._run_cached(("moe_experts", l), self._moe_experts_emit, l)

    # -- forward -----------------------------------------------------------
    def _flush(self):
        n = self.gpu.dispatches
        self.gpu.commit()
        self._ndisp += n
        return n

    def forward_pups(self, tok, pos, n_layers: int = 40, snap_res=None,
                     snap_x=False):
        """One token through `n_layers` layers + the output head; returns a dict.

        `snap_res[l]` (if a dict) receives the 4-stream residual after layer l.
        """
        if not 0 <= pos < CTX:
            raise ValueError(f"pos {pos} out of range [0, {CTX})")
        self.toks = [int(tok), self.toks[0], self.toks[1]]
        g, b = self.gpu, self.b
        self._ndisp = 0
        # embed: 4 identical streams, as qwen4_host.py:1268
        g.upload(b["res"], np.tile(self._embed_tok(tok), 4))
        g.begin()
        gdn_idx = 0
        sels = []
        for l in range(n_layers):
            if l == self.ple_layer:
                self._ple(l)
            self._hc_read(20, l)
            if (self.rec_mask >> l) & 1:
                self._gdn(l, gdn_idx)
                gdn_idx += 1
                src = "o2"
            else:
                self._qsa(l, l >> 2, pos)
                src = "o"
            self._hc_write(src_key=src)
            self._hc_read(23, l)
            self._moe_route(l)
            self._flush()                       # sel decides which bytes to stream
            sel = np.frombuffer(g.read(b["sel"], 32), np.uint32).copy()
            sels.append(sel)
            self._stage_experts(l, sel)
            g.begin()
            self._moe_experts(l)
            self._hc_write()
            if snap_res is not None or (snap_x and l == n_layers - 1):
                self._flush()
                if snap_res is not None:
                    snap_res[l] = np.frombuffer(g.read(b["res"], 8192 * 4), np.float32).copy()
                if snap_x and l == n_layers - 1:
                    snap_res["x"] = np.frombuffer(g.read(b["x"], 2048 * 4), np.float32).copy()
                g.begin()
        out = {"sels": sels}
        if n_layers < 40:
            self._flush()
            return out
        # output hyper-connection (role 4 has 256 rows, so inject=False) + head
        self._hc_read(3, -1, inject=False)
        self._gemv(2, -1, b["x"], b["logits"], 248320, 2048)
        self._ctx_encode("q4_argmax", [b["logits"], b["am_idx"]], [c_uint(248320)],
                         [1, 1, 1], threads=(1024, 1, 1))
        self._flush()
        out["logits"] = np.frombuffer(g.read(b["logits"], 248320 * 4), np.float32).copy()
        out["argmax"] = int(np.frombuffer(g.read(b["am_idx"], 4), np.uint32)[0])
        out["dispatches"] = self._ndisp
        return out

    def generate_pups(self, prompt_ids, n_tokens: int, stop_ids=None):
        """Greedy decode, no MTP: prefill one token at a time, then argmax."""
        stop = {self.ple_eos} if stop_ids is None else set(stop_ids)
        self.reset()
        pos, logits, n = 0, None, 0
        for t in prompt_ids:
            r = self.forward_pups(int(t), pos)
            logits, pos = r["logits"], pos + 1
        out = []
        for _ in range(n_tokens):
            t = int(np.argmax(logits))
            if t in stop:
                break
            out.append(t)
            r = self.forward_pups(t, pos)
            logits, pos, n = r["logits"], pos + 1, r["dispatches"]
        return out, n

    def staged_report(self):
        return {"roles": len(self.roles), "role_bytes": self.staged_bytes,
                "expert_bytes": self.expert_bytes}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    tok = int(args[0]) if args else 9707
    n_gen = int(sys.argv[sys.argv.index("--gen") + 1]) if "--gen" in sys.argv else 0
    h = PupsMetal()
    r = h.forward_pups(tok, 0)
    top = np.argsort(r["logits"])[-2:]
    print(f"tok={tok} dispatches={r['dispatches']} argmax={r['argmax']} "
          f"top2={top.tolist()} gap={float(r['logits'][top[1]] - r['logits'][top[0]]):.6f}")
    print(f"logits finite={bool(np.isfinite(r['logits']).all())} "
          f"min={r['logits'].min():.4f} max={r['logits'].max():.4f}")
    if n_gen:
        ids, n = h.generate_pups([tok], n_gen)
        print(f"greedy {n_gen}: ids={ids} dispatches={n}")


if __name__ == "__main__":
    main()
