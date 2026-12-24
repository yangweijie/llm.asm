#!/usr/bin/env python3
"""Single-command-buffer Metal host for Qwen4-35B-A3B (qwen4exp).

Encodes one full token forward (40 layers: PLE, hyper-connections, GDN,
QSA, MoE and output head) into ONE MTLCommandBuffer, using zero-copy
mmap-backed MTLBuffers for the two GGUF shards.

Usage:
    python3 metal/qwen4_host.py [tok] [--compare]
"""
import ctypes
from ctypes import (POINTER, addressof, byref, c_char_p, c_float, c_uint, c_uint32, c_uint64,
                    c_void_p, cast, create_string_buffer, sizeof, string_at)
import hashlib
import mmap
import os
import pathlib
import struct
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ARM64 = HERE.parent
ROOT = ARM64.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

import qwen4_quants as qq  # noqa: E402

# Must match Q4_CTX / Q4_NB / Q4_TOPK_CELLS in ../../q4exp_model.S: the QSA
# key/value caches and indexer history are sized for CTX positions.
CTX = 4096
NB = CTX // 4            # packed indexer blocks (one block = 4 positions)
NQSA = 11                # 10 trunk QSA layers (3,7,..,39) + MTP blk.40
# indexer.top_k in the GGUF; QSA_TOPK mirrors scripts/qwen4_ref.py so the sparse
# path can be exercised at a small pos (e.g. QSA_TOPK=16).
TOPK_CELLS = int(os.environ.get("QSA_TOPK", 2048))
NTOP = TOPK_CELLS // 4
if not 0 < TOPK_CELLS <= 2048:
    raise ValueError(f"QSA_TOPK={TOPK_CELLS} out of range (1..2048): cells/scores hold 2051")

_objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
_metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
_objc.objc_getClass.argtypes = [c_char_p]
_objc.objc_getClass.restype = c_void_p
_objc.sel_registerName.argtypes = [c_char_p]
_objc.sel_registerName.restype = c_void_p
_msg_addr = cast(_objc.objc_msgSend, c_void_p).value
_metal.MTLCreateSystemDefaultDevice.restype = c_void_p
_SEL, _PROTO = {}, {}



# Optional tiny C shim for replaying prepared dispatch specs: one ctypes call
# per dispatch instead of O(buffers + params) objc_msgSend calls from Python
# (0.7us vs 4.5-5us per dispatch). Compiled on first use into ~/.cache/q4shim
# and cached by source hash; falls back to the pure-Python path on failure.
_SHIM_C = r"""
#include <stdint.h>
#include <stdlib.h>
typedef struct { uint64_t w, h, d; } MSize;
typedef struct { void *buf; uint64_t off; } BufArg;
typedef struct { void *ptr; uint32_t size; uint32_t idx; } ValArg;
typedef struct {
    void *pso;
    uint32_t nbuf, nval;
    BufArg bufs[16];
    ValArg vals[12];
    MSize grid, threads;
} Spec;
static void *g_msg, *s_pso, *s_buf, *s_bytes, *s_disp;
void q4_init(uint64_t msg, uint64_t pso, uint64_t buf, uint64_t bytes, uint64_t disp) {
    g_msg = (void *)msg; s_pso = (void *)pso; s_buf = (void *)buf;
    s_bytes = (void *)bytes; s_disp = (void *)disp;
}
uint64_t q4_spec_new(uint64_t pso, uint32_t nbuf, uint32_t nval,
                     uint64_t gw, uint64_t gh, uint64_t gd,
                     uint64_t tw, uint64_t th, uint64_t td) {
    Spec *s = (Spec *)calloc(1, sizeof(Spec));
    if (!s) return 0;
    s->pso = (void *)pso; s->nbuf = nbuf; s->nval = nval;
    s->grid.w = gw; s->grid.h = gh; s->grid.d = gd;
    s->threads.w = tw; s->threads.h = th; s->threads.d = td;
    return (uint64_t)s;
}
void q4_spec_buf(uint64_t sp, uint32_t j, uint64_t buf, uint64_t off) {
    Spec *s = (Spec *)sp;
    s->bufs[j].buf = (void *)buf; s->bufs[j].off = off;
}
void q4_spec_val(uint64_t sp, uint32_t j, uint64_t ptr, uint32_t size, uint32_t idx) {
    Spec *s = (Spec *)sp;
    s->vals[j].ptr = (void *)ptr; s->vals[j].size = size; s->vals[j].idx = idx;
}
void q4_run(uint64_t enc, uint64_t sp) {
    Spec *s = (Spec *)sp;
    void (*setpso)(void *, void *, void *) = (void (*)(void *, void *, void *))g_msg;
    setpso((void *)enc, s_pso, s->pso);
    void (*setbuf)(void *, void *, void *, uint64_t, uint64_t) =
        (void (*)(void *, void *, void *, uint64_t, uint64_t))g_msg;
    for (uint32_t j = 0; j < s->nbuf; ++j)
        setbuf((void *)enc, s_buf, s->bufs[j].buf, s->bufs[j].off, j);
    void (*setbytes)(void *, void *, void *, uint64_t, uint64_t) =
        (void (*)(void *, void *, void *, uint64_t, uint64_t))g_msg;
    for (uint32_t j = 0; j < s->nval; ++j)
        setbytes((void *)enc, s_bytes, s->vals[j].ptr, s->vals[j].size, s->vals[j].idx);
    void (*disp)(void *, void *, MSize, MSize) = (void (*)(void *, void *, MSize, MSize))g_msg;
    disp((void *)enc, s_disp, s->grid, s->threads);
}
"""
_SHIM = None
_SHIM_TRIED = False


def _load_shim():
    global _SHIM, _SHIM_TRIED
    if _SHIM_TRIED:
        return _SHIM
    _SHIM_TRIED = True
    try:
        tag = hashlib.sha1(_SHIM_C.encode()).hexdigest()[:12]
        cache = os.path.join(os.path.expanduser("~"), ".cache", "q4shim")
        os.makedirs(cache, exist_ok=True)
        cpath = os.path.join(cache, f"shim_{tag}.c")
        dpath = os.path.join(cache, f"shim_{tag}.dylib")
        if not os.path.exists(dpath):
            with open(cpath, "w") as f:
                f.write(_SHIM_C)
            tmp = f"{dpath}.tmp{os.getpid()}"
            subprocess.run(["clang", "-O2", "-dynamiclib", "-o", tmp, cpath],
                           check=True, capture_output=True)
            os.replace(tmp, dpath)
        lib = ctypes.CDLL(dpath)
        lib.q4_init.argtypes = [c_uint64] * 5
        lib.q4_spec_new.argtypes = [c_uint64, c_uint32, c_uint32] + [c_uint64] * 6
        lib.q4_spec_new.restype = c_uint64
        lib.q4_spec_buf.argtypes = [c_uint64, c_uint32, c_uint64, c_uint64]
        lib.q4_spec_val.argtypes = [c_uint64, c_uint32, c_uint64, c_uint32, c_uint32]
        lib.q4_run.argtypes = [c_uint64, c_uint64]
        _SHIM = lib
    except Exception:
        _SHIM = None
    return _SHIM

class MTLSize(ctypes.Structure):
    _fields_ = [("width", c_uint64), ("height", c_uint64), ("depth", c_uint64)]


def _sel(name):
    if name not in _SEL:
        _SEL[name] = _objc.sel_registerName(name.encode())
    return _SEL[name]


def _send(obj, sel, restype, argtypes, *args):
    key = (sel, restype, tuple(argtypes))
    fn = _PROTO.get(key)
    if fn is None:
        fn = ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes)(_msg_addr)
        _PROTO[key] = fn
    return fn(obj, _sel(sel), *args)


def _bind(sel, restype, argtypes):
    return (ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes)(_msg_addr), _sel(sel))


def _nsstr(text):
    return _send(_objc.objc_getClass(b"NSString"), "stringWithUTF8String:",
                 c_void_p, [c_char_p], text.encode())


class M4Metal:
    def __init__(self, source):
        self.device = _metal.MTLCreateSystemDefaultDevice()
        if not self.device:
            raise RuntimeError("no Metal device")
        self.queue = _send(self.device, "newCommandQueue", c_void_p, [])
        err = c_void_p()
        self.lib = _send(self.device, "newLibraryWithSource:options:error:", c_void_p,
                         [c_void_p, c_void_p, POINTER(c_void_p)], _nsstr(source), None, byref(err))
        if not self.lib:
            desc = _send(err, "localizedDescription", c_void_p, []) if err else None
            raise RuntimeError("MSL compile failed: " +
                               (_send(desc, "UTF8String", c_char_p, []).decode() if desc else "unknown"))
        self._pso, self._keep = {}, []
        self._cmd = self._enc = None
        self.dispatches = 0
        # pre-bound objc_msgSend pairs for the hot encode path
        self._b_pso = _bind("setComputePipelineState:", None, [c_void_p])
        self._b_buf = _bind("setBuffer:offset:atIndex:", None, [c_void_p, c_uint64, c_uint64])
        self._b_bytes = _bind("setBytes:length:atIndex:", None, [c_void_p, c_uint64, c_uint64])
        self._b_disp = _bind("dispatchThreadgroups:threadsPerThreadgroup:", None, [MTLSize, MTLSize])
        self._msize = {}
        self._shim = _load_shim()
        if self._shim is not None:
            try:
                self._shim.q4_init(_msg_addr, int(self._b_pso[1]), int(self._b_buf[1]),
                                   int(self._b_bytes[1]), int(self._b_disp[1]))
            except Exception:
                self._shim = None

    def _pipeline(self, name):
        pso = self._pso.get(name)
        if pso is None:
            fn = _send(self.lib, "newFunctionWithName:", c_void_p, [c_void_p], _nsstr(name))
            if not fn:
                raise RuntimeError(f"MSL kernel not found: {name}")
            err = c_void_p()
            pso = _send(self.device, "newComputePipelineStateWithFunction:error:", c_void_p,
                        [c_void_p, POINTER(c_void_p)], fn, byref(err))
            if not pso:
                desc = _send(err, "localizedDescription", c_void_p, []) if err else None
                raise RuntimeError(f"pipeline {name} failed: " +
                                   (_send(desc, "UTF8String", c_char_p, []).decode() if desc else "unknown"))
            self._pso[name] = pso
        return pso

    def buffer(self, data):
        raw = data.tobytes() if isinstance(data, np.ndarray) else bytes(data)
        keep = create_string_buffer(raw, max(len(raw), 1))
        buf = _send(self.device, "newBufferWithBytes:length:options:", c_void_p,
                    [c_void_p, c_uint64, c_uint64], cast(keep, c_void_p), len(raw), 0)
        if not buf:
            raise RuntimeError("newBufferWithBytes failed")
        self._keep.append(keep)
        return buf

    def buffer_nocopy(self, ptr, nbytes):
        buf = _send(self.device, "newBufferWithBytesNoCopy:length:options:deallocator:", c_void_p,
                    [c_void_p, c_uint64, c_uint64, c_void_p], c_void_p(ptr), nbytes, 0, None)
        if not buf:
            raise RuntimeError("newBufferWithBytesNoCopy failed")
        return buf

    def upload(self, buf, arr):
        arr = np.ascontiguousarray(arr)
        p = _send(buf, "contents", c_void_p, [])
        ctypes.memmove(p, arr.ctypes.data, arr.nbytes)

    def read(self, buf, nbytes, offset=0):
        return string_at(_send(buf, "contents", c_void_p, []) + offset, nbytes)

    def begin(self):
        self._cmd = _send(self.queue, "commandBuffer", c_void_p, [])
        self._enc = _send(self._cmd, "computeCommandEncoder", c_void_p, [])
        self.dispatches = 0

    def _norm_dispatch(self, grid, threads):
        if threads is None:
            # 1D grids of >=64 threads: pack 64 per threadgroup (lower dispatch
            # overhead; every 1D kernel guards i >= n so rounding up is safe).
            if grid[1] == 1 and grid[2] == 1 and grid[0] >= 64:
                n = grid[0]
                grid, threads = ((n + 63) // 64, 1, 1), (64, 1, 1)
            else:
                threads = (1, 1, 1)
        key = (tuple(grid), threads)
        sz = self._msize.get(key)
        if sz is None:
            sz = (MTLSize(*grid), MTLSize(*threads))
            self._msize[key] = sz
        return sz

    def encode(self, name, buffers, params=(), grid=(1, 1, 1), threads=None, offsets=None):
        enc = self._enc
        fn, sel = self._b_pso
        fn(enc, sel, self._pipeline(name))
        fn, sel = self._b_buf
        if offsets is None:
            for j, buf in enumerate(buffers):
                fn(enc, sel, buf, 0, j)
        else:
            for j, buf in enumerate(buffers):
                fn(enc, sel, buf, offsets[j], j)
        fn, sel = self._b_bytes
        base = len(buffers)
        for j, value in enumerate(params):
            fn(enc, sel, byref(value), sizeof(value), base + j)
        fn, sel = self._b_disp
        sz = self._norm_dispatch(grid, threads)
        fn(enc, sel, sz[0], sz[1])
        self.dispatches += 1

    def prepare(self, name, buffers, params=(), grid=(1, 1, 1), threads=None, offsets=None):
        """Resolve a dispatch into a reusable argument tuple for encode_prepared."""
        pso = self._pso.get(name)
        if pso is None:
            pso = self._pipeline(name)
        sz = self._norm_dispatch(grid, threads)
        if offsets is None:
            buf_args = tuple((buf, 0, j) for j, buf in enumerate(buffers))
        else:
            buf_args = tuple((buf, offsets[j], j) for j, buf in enumerate(buffers))
        base = len(buffers)
        val_args = tuple((byref(v), sizeof(v), base + j) for j, v in enumerate(params))
        keep = tuple(params)
        cs = 0
        shim = self._shim
        if shim is not None and len(buffers) <= 16 and len(params) <= 12:
            cs = shim.q4_spec_new(pso, len(buffers), len(params),
                                  sz[0].width, sz[0].height, sz[0].depth,
                                  sz[1].width, sz[1].height, sz[1].depth)
            for j, buf in enumerate(buffers):
                shim.q4_spec_buf(cs, j, int(buf), offsets[j] if offsets is not None else 0)
            for j, v in enumerate(params):
                shim.q4_spec_val(cs, j, addressof(v), sizeof(v), base + j)
        return (pso, buf_args, val_args, sz[0], sz[1], keep, cs)

    def encode_prepared(self, spec):
        pso, buf_args, val_args, gs, ts, _keep, cs = spec
        enc = self._enc
        if cs and self._shim is not None:
            self._shim.q4_run(enc, cs)
            self.dispatches += 1
            return
        fn, sel = self._b_pso
        fn(enc, sel, pso)
        fn, sel = self._b_buf
        for buf, off, idx in buf_args:
            fn(enc, sel, buf, off, idx)
        fn, sel = self._b_bytes
        for ptr, size, idx in val_args:
            fn(enc, sel, ptr, size, idx)
        fn, sel = self._b_disp
        fn(enc, sel, gs, ts)
        self.dispatches += 1

    def commit(self):
        cb = self.commit_async()
        self.wait(cb)

    def commit_async(self):
        """Submit without waiting, so the CPU can keep encoding the next pass
        while this one runs. Pair with wait(cb)."""
        _send(self._enc, "endEncoding", None, [])
        cb = self._cmd
        _send(cb, "commit", None, [])
        self._cmd = self._enc = None
        return cb

    def wait(self, cb):
        _send(cb, "waitUntilCompleted", None, [])


def load_source():
    return ((HERE / "q4exp_tables.msl").read_text() + "\n" +
            (HERE / "kernels_qwen4.msl").read_text())


class _SpecBuilder:
    """Records encode() calls as reusable prepared dispatch specs."""
    def __init__(self, gpu):
        self.gpu = gpu
        self.items = []

    def encode(self, name, buffers, params=(), grid=(1, 1, 1), threads=None, offsets=None):
        self.items.append(self.gpu.prepare(name, buffers, params, grid, threads, offsets))


def _mmap(path):
    f = open(path, "rb")
    return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), f


class Qwen4Metal:
    EPS = 1e-6
    THETA = 1e7
    RDIM = 64

    def __init__(self, base=None):
        base = base or os.path.join(ROOT, "models", "qwen4-35b-a3b", "UD-IQ1_S")
        self.idx, self.fi = _mmap(os.path.join(base, "qwen4.q4idx"))
        self.f0, self.fm = _mmap(os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"))
        self.f1, self.fp = _mmap(os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"))
        self.gpu = M4Metal(load_source())
        self.Wbufs = []  # (file_start, buffer) covering each mmap in <=8 GiB chunks
        for f in (self.f0, self.f1):
            base_ptr = np.frombuffer(f, np.uint8).ctypes.data
            CHUNK = 4 * 1024 ** 3
            for start in range(0, len(f), CHUNK):
                length = min(CHUNK, len(f) - start)
                length &= ~0x3FFF  # 16 KiB alignment
                if length == 0:
                    continue
                self.Wbufs.append((start, self.gpu.buffer_nocopy(base_ptr + start, length)))
        self.tensors = {}
        nt = struct.unpack_from("<I", self.idx, 8)[0]
        for i in range(nt):
            role, layer, dtype, ndims = struct.unpack_from("<IIII", self.idx, 512 + i * 64)
            dims = struct.unpack_from("<4Q", self.idx, 512 + i * 64 + 16)
            fid, _, off = struct.unpack_from("<IIQ", self.idx, 512 + i * 64 + 48)
            self.tensors[(role, -1 if layer == 0xFFFFFFFF else layer)] = (dtype, dims, fid, off)
        self.cfg = struct.unpack_from("<25I", self.idx, 48)
        self.rec_mask = struct.unpack_from("<Q", self.idx, 152)[0]
        self.ple_layer = self.cfg[15]
        self.ple_eos = self.cfg[24]
        self.ple_n, self.ple_per = 3, 8
        self.ple_off = list(struct.unpack_from("<16Q", self.idx, 160))
        self.ple_voc = list(struct.unpack_from("<16Q", self.idx, 288))
        self.ple_mult = list(struct.unpack_from("<3Q", self.idx, 416))
        self.inv_freq = np.array([self.THETA ** (-2.0 * i / self.RDIM)
                                  for i in range(self.RDIM // 2)], dtype=np.float64)
        self.toks = [-1, -1, -1]
        self.extra_bufs = {}
        self._enc_ctx = None
        self._spec_cache = {}
        self._ssm_swap = 0
        self._rope_cache = {}
        self._rope_state = {}
        self._cells_cache = {}
        self._cells_state = {}
        self._wbuf_cache = {}
        self._emb_cache = {}
        self._ple_row_cache = {}
        self._alloc_state()

    def _alloc_state(self):
        f32 = lambda n: self.gpu.buffer(np.zeros(n, np.float32))
        u32 = lambda n: self.gpu.buffer(np.zeros(n, np.uint32))
        u8 = lambda n: self.gpu.buffer(np.zeros(n, np.uint8))
        spec = {
            "res": (f32, 8192), "xn": (f32, 8192), "li": (f32, 260), "lo": (f32, 256),
            "lo_silu": (f32, 256), "gate": (f32, 8192), "x": (f32, 2048), "o": (f32, 4096),
            "o2": (f32, 2048), "inj": (f32, 4), "qkvz": (f32, 12288), "ba": (f32, 64),
            "co": (f32, 8192), "qn": (f32, 2048), "kn": (f32, 2048), "beta": (f32, 32),
            "g": (f32, 32), "zsig": (f32, 4096), "qg": (f32, 8192), "q16": (f32, 4096),
            "g16": (f32, 4096), "k": (f32, 512), "v": (f32, 512), "kn2": (f32, 512),
            "iq": (f32, 512), "R": (f32, 128), "pk": (f32, 128), "attn_o": (f32, 4096),
            "cells": (u32, 2051), "scores": (f32, 2051), "top": (u32, NTOP),
            "used": (u8, NB), "logits_e": (f32, 256), "sel": (u32, 8), "w": (f32, 8),
            "gt": (f32, 512), "up": (f32, 512), "gu": (f32, 512), "down": (f32, 2048),
            "gt8": (f32, 8 * 512), "up8": (f32, 8 * 512), "gu8": (f32, 8 * 512),
            "down8": (f32, 8 * 2048),
            "sh": (f32, 2048), "sg": (f32, 1), "ple_emb": (f32, 2048),
            "ple_key": (f32, 8192), "ple_val": (f32, 2048), "ple_qry": (f32, 8192),
            "ple_gated": (f32, 8192), "ple_nrm": (f32, 8192), "ple_conv": (f32, 10 * 8192),
            "ple_out": (f32, 8192), "ple_w": (f32, 32768), "cos": (f32, 32), "sin": (f32, 32),
            "cos2": (f32, 32), "sin2": (f32, 32),
            "ssm": (f32, 30 * 32 * 128 * 128), "gdn_conv": (f32, 30 * 4 * 8192),
            "kcache": (f32, NQSA * CTX * 2 * 256), "vcache": (f32, NQSA * CTX * 2 * 256),
            "ikr_hist": (f32, NQSA * CTX * 128), "ip": (f32, NQSA * NB * 512),
            "logits": (f32, 248320),
            # MTP (nextn) draft head scratch
            "e": (f32, 2048), "e2": (f32, 2048), "h2": (f32, 8192),
            "mtp_eh": (f32, 4 * 4096), "mtp_R": (f32, 8192), "mtp_logits": (f32, 248320),
            "am_idx": (u32, 4),
        }
        self._spec = spec
        self.b = {k: mk(n) for k, (mk, n) in spec.items()}
        # two-token verify pass: per-token pairs of every scratch buffer
        self.b2 = {k: (mk(n), mk(n)) for k, (mk, n) in spec.items()}
        # per-GDN-layer state snapshot taken after token 0 (rollback on reject)
        self.snap_ssm = self.gpu.buffer(np.zeros(30 * 32 * 128 * 128, np.float32))
        self.snap_conv = self.gpu.buffer(np.zeros(30 * 4 * 8192, np.float32))
        self.snap_ple = self.gpu.buffer(np.zeros(10 * 8192, np.float32))

    def _t(self, role, layer):
        return self.tensors[(role, layer)]

    def _ctx_encode(self, *args, **kwargs):
        ctx = self._enc_ctx
        if ctx is not None:
            return ctx.encode(*args, **kwargs)
        return self.gpu.encode(*args, **kwargs)

    def _run_cached(self, key, emit, *args):
        specs = self._spec_cache.get(key)
        if specs is None:
            rb = _SpecBuilder(self.gpu)
            prev = self._enc_ctx
            self._enc_ctx = rb
            try:
                emit(*args)
            finally:
                self._enc_ctx = prev
            specs = rb.items
            self._spec_cache[key] = specs
        enc = self.gpu.encode_prepared
        for sp in specs:
            enc(sp)

    def _tensor_bytes(self, role, layer):
        dtype, dims, _, _ = self._t(role, layer)
        K = int(dims[0])
        rows = int(np.prod(dims[1:]))
        if dtype in (0, 1, 30):
            rb = K * {0: 4, 1: 2, 30: 2}[dtype]
        else:
            bv, bb = qq.BLOCK_VALS[dtype], qq.BLOCK_BYTES[dtype]
            rb = (K // bv) * bb
        return rows * rb

    def _wbuf(self, role, layer):
        key = (role, layer)
        hit = self._wbuf_cache.get(key)
        if hit is not None:
            return hit
        dtype, dims, fid, off = self._t(role, layer)
        file_off = (192 if fid else 11006560) + off
        nbytes = self._tensor_bytes(role, layer)
        res = None
        for start, buf in self.Wbufs:
            if start <= file_off and file_off + nbytes <= start + 4 * 1024 ** 3:
                res = (buf, file_off - start)
                break
        if res is None:
            # tensor straddles a chunk boundary: stage a private copy once
            if key not in self.extra_bufs:
                src = self.f1 if fid else self.f0
                self.extra_bufs[key] = self.gpu.buffer(src[file_off:file_off + nbytes])
            res = (self.extra_bufs[key], 0)
        self._wbuf_cache[key] = res
        return res

    def _gemv(self, role, layer, xbuf, outbuf, rows, K, row_offset=0):
        dtype = self._t(role, layer)[0]
        Wbuf, off = self._wbuf(role, layer)
        if dtype == 8 and K % 256 == 0:
            self._ctx_encode("q4_gemv_sg4", [Wbuf, xbuf, outbuf],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [(rows + 3) // 4, 1, 1], threads=(32, 1, 1), offsets=[off, 0, 0])
        elif dtype == 30 and K % 256 == 0:
            self._ctx_encode("q4_gemv_sg4_bf16", [Wbuf, xbuf, outbuf],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [(rows + 3) // 4, 1, 1], threads=(32, 1, 1), offsets=[off, 0, 0])
        elif dtype == 0 and K % 256 == 0:
            self._ctx_encode("q4_gemv_sg4_f32", [Wbuf, xbuf, outbuf],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [(rows + 3) // 4, 1, 1], threads=(32, 1, 1), offsets=[off, 0, 0])
        elif dtype in (12, 13) and K % 512 == 0 and rows <= 2048:
            self._ctx_encode("q4_gemv_split", [Wbuf, xbuf, outbuf],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [2 * rows, 1, 1], offsets=[off, 0, 0])
        else:
            self._ctx_encode("q4_gemv", [Wbuf, xbuf, outbuf],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [rows, 1, 1], offsets=[off, 0, 0])

    def _rope_cs(self, pos, cos_buf, sin_buf):
        if self._rope_state.get(cos_buf) == pos:
            return
        arrs = self._rope_cache.get(pos)
        if arrs is None:
            ang = pos * self.inv_freq
            arrs = (np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32))
            if len(self._rope_cache) >= 4096:
                self._rope_cache.clear()
            self._rope_cache[pos] = arrs
        self.gpu.upload(cos_buf, arrs[0])
        self.gpu.upload(sin_buf, arrs[1])
        self._rope_state[cos_buf] = pos

    def _upload_cells_dense(self, buf, p):
        if self._cells_state.get(buf) == p:
            return
        arr = self._cells_cache.get(p)
        if arr is None:
            arr = np.full(2051, 0x7FFFFFFF, np.uint32)
            arr[:p + 1] = np.arange(p + 1, dtype=np.uint32)
            if len(self._cells_cache) >= 1024:
                self._cells_cache.clear()
            self._cells_cache[p] = arr
        self.gpu.upload(buf, arr)
        self._cells_state[buf] = p

    def _emb_row_bytes(self, dtype, K):
        """Bytes per embedding row for the tensor's *real* dtype.

        These rows used to be decoded as IQ4_NL unconditionally (1152 B / 2048 and
        72 B / 128). Deriving both the dtype and the stride from the index keeps
        that a no-op for an IQ4_NL model and makes a quantized-embedding fixture
        (e.g. the Prism/Bonsai formats) decode correctly instead of silently
        reading the wrong number of bytes.
        """
        if dtype not in qq.BLOCK_VALS:
            raise ValueError(f"unsupported embedding dtype {dtype}")
        return K // qq.BLOCK_VALS[dtype] * qq.BLOCK_BYTES[dtype]

    def _embed_tok(self, tok):
        e = self._emb_cache.get(tok)
        if e is None:
            dtype, dims, fid, off = self._t(1, -1)
            src = self.f1 if fid else self.f0
            K = int(dims[0])
            rb = self._emb_row_bytes(dtype, K)
            base = (192 if fid else 11006560) + off + tok * rb
            e = qq.dequant_row(src[base:base + rb], dtype, K).astype(np.float32)
            if len(self._emb_cache) >= 4096:
                self._emb_cache.clear()
            self._emb_cache[tok] = e
        return e

    def _ple_emb_row(self, r):
        e = self._ple_row_cache.get(r)
        if e is None:
            dtype, dims, fid, off = self._t(6, -1)
            src = self.f1 if fid else self.f0
            K = int(dims[0])
            rb = self._emb_row_bytes(dtype, K)
            base = (192 if fid else 11006560) + off
            e = qq.dequant_row(src[base + r * rb: base + (r + 1) * rb], dtype, K).astype(np.float32)
            if len(self._ple_row_cache) >= 8192:
                self._ple_row_cache.clear()
            self._ple_row_cache[r] = e
        return e

    def _upload_ple_emb(self, toks):
        M = (1 << 64) - 1
        ctx = [toks[0]]
        cut = False
        # self.toks is newest-first: [cur, prev, prev2]
        for s in range(1, self.ple_n):
            tok = None if cut or s >= len(toks) or toks[s] < 0 else toks[s]
            cut = cut or tok is None or tok == self.ple_eos
            ctx.append(self.ple_eos if cut else tok)
        rows = []
        for n in range(2, self.ple_n + 1):
            mixed = (ctx[0] * self.ple_mult[0]) & M
            for j in range(1, n):
                mixed ^= (ctx[j] * self.ple_mult[j]) & M
            for gi in range(self.ple_per):
                h = (n - 2) * self.ple_per + gi
                rows.append(mixed % self.ple_voc[h] + self.ple_off[h])
        emb = np.zeros(2048, np.float32)
        for i, r in enumerate(rows):
            emb[i * 128:(i + 1) * 128] = self._ple_emb_row(r)
        self.gpu.upload(self.b["ple_emb"], emb)

    def _hc_read_emit(self, pre, l, res_key="res", inject=True):
        b = self.b
        W, off = self._wbuf(pre, l)
        self._ctx_encode("q4_hc_norm4_w", [b[res_key], W, b["xn"]],
                         [c_uint(2048), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                         offsets=[0, off, 0])
        Wd, offd = self._wbuf(pre + 1, l)
        rows = 260 if inject else 256
        if self._t(pre + 1, l)[0] == 8:
            self._ctx_encode("q4_hc_down1",
                             [Wd, b["xn"], b["lo"], b["inj"], b["lo_silu"]],
                             [c_uint(rows), c_uint(8192), c_uint(0)],
                             [(rows + 3) // 4, 1, 1], threads=(32, 1, 1),
                             offsets=[offd, 0, 0, 0, 0])
        else:  # draft head hc_down is Q4_K (role 74)
            self._gemv(pre + 1, l, b["xn"], b["li"], rows, 8192)
            self._ctx_encode("q4_hc_prep", [b["li"], b["lo"], b["inj"], b["lo_silu"]],
                             [c_uint(256)], [rows, 1, 1])
        self._gemv(pre + 2, l, b["lo_silu"], b["gate"], 8192, 256)
        self._ctx_encode("q4_hc_mix", [b["xn"], b["gate"], b["x"]],
                         [c_uint(2048), c_uint(4)], [2048, 1, 1])

    def _hc_read(self, pre, l, res_key="res", inject=True):
        self._run_cached(("hc_read", pre, l, res_key, inject), self._hc_read_emit,
                         pre, l, res_key, inject)

    def _hc_write_emit(self, res_key="res", src_key="o"):
        self._ctx_encode("q4_hc_combine", [self.b[res_key], self.b[src_key], self.b["inj"]],
                        [c_uint(2048), c_uint(4)], [8192, 1, 1])

    def _hc_write(self, res_key="res", src_key="o"):
        self._run_cached(("hc_write", res_key, src_key), self._hc_write_emit, res_key, src_key)

    def _ple(self, l):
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
        W, off = self._wbuf(62, l)
        g.encode("q4_deq_f16", [W, b["ple_w"]], [c_uint(32768)], [32768, 1, 1], offsets=[off, 0, 0])
        g.encode("q4_ple_conv", [b["ple_conv"], b["ple_w"], b["ple_out"]],
                 [c_uint(8192)], [8192, 1, 1])
        g.encode("q4_vec_add3", [b["res"], b["ple_gated"], b["ple_out"]],
                 [c_uint(8192)], [8192, 1, 1])

    def _gdn_emit(self, l, idx):
        g, b = self.gpu, self.b
        cbase, sbase = idx * 4 * 8192 * 4, idx * 32 * 128 * 128 * 4
        W35, off35 = self._wbuf(35, l)
        W31, off31 = self._wbuf(31, l)
        self._ctx_encode("q4_gemv2wr", [W35, W31, b["x"], b["qkvz"], b["ba"]],
                 [c_uint(12288), c_uint(64), c_uint(2048),
                  c_uint(self._t(35, l)[0]), c_uint(self._t(31, l)[0])],
                 [12288 + 64, 1, 1], offsets=[off35, off31, 0, 0, 0])
        Wdt, offdt = self._wbuf(33, l)
        Wsa, offsa = self._wbuf(30, l)
        W32, off32 = self._wbuf(32, l)
        self._ctx_encode("q4_gdn_conv_step",
                 [b["gdn_conv"], b["qkvz"], W32, b["co"], self.snap_conv],
                 [c_uint(8192), c_uint(0)], [8192, 1, 1],
                 offsets=[cbase, 0, off32, 0, cbase])
        self._ctx_encode("q4_l2norm_qk",
                 [b["co"], b["qn"], b["kn"], b["ba"], Wdt, Wsa, b["beta"], b["g"]],
                 [c_float(self.EPS)], [32, 1, 1], threads=(32, 1, 1),
                 offsets=[0, 0, 0, 0, offdt, offsa, 0, 0])
        self._ctx_encode("q4_gdn_rec", [b["ssm"], b["qn"], b["kn"], b["co"], b["o"], b["beta"], b["g"]],
                 [], [4, 32, 1], threads=(32, 1, 1), offsets=[sbase, 0, 0, 16384, 0, 0, 0])
        W34, off34 = self._wbuf(34, l)
        self._ctx_encode("q4_gdn_norm_gate", [b["o"], W34, b["o"], b["qkvz"]],
                 [c_uint(128), c_float(self.EPS)], [32, 1, 1], threads=(32, 1, 1),
                 offsets=[0, off34, 0, 32768])
        self._gemv(36, l, b["o"], b["o2"], 2048, 4096)

    def _gdn(self, l, idx):
        self._run_cached(("gdn", l, idx), self._gdn_emit, l, idx)

    def _qsa(self, l, ql, pos):
        b = self.b
        self._rope_cs(pos, b["cos"], b["sin"])
        self._run_cached(("qsa_a", l), self._qsa_a_emit, l)
        g = self.gpu
        g.encode("q4_cache_kv", [b["k"], b["v"], b["kcache"], b["vcache"]],
                 [c_uint(512), c_uint(pos * 512)], [512, 1, 1],
                 offsets=[0, 0, ql * CTX * 2048, ql * CTX * 2048])
        self._run_cached(("qsa_b", l), self._qsa_b_emit, l)
        roff = ql * CTX * 512 + pos * 512      # bytes: [layer][pos][128 floats]
        g.encode("q4_copy", [b["R"], b["ikr_hist"]], [c_uint(128)], [128, 1, 1],
                 offsets=[0, roff, 0])
        nv = (pos + 1) // 4
        if pos % 4 == 3:
            W53, off53 = self._wbuf(53, l)
            self._rope_cs(pos - 3, b["cos2"], b["sin2"])
            g.encode("q4_pool_pk", [b["ikr_hist"], W53, b["cos2"], b["sin2"], b["pk"]],
                     [c_uint(ql), c_uint(pos)], [128, 1, 1], offsets=[0, off53, 0, 0, 0])
            g.encode("q4_rmsnorm_rope", [b["pk"], W53, b["cos2"], b["sin2"]],
                     [c_uint(128), c_float(self.EPS)], [1, 1, 1], threads=(32, 1, 1),
                     offsets=[0, off53, 0, 0])
            g.encode("q4_copy", [b["pk"], b["ip"]], [c_uint(128)], [128, 1, 1],
                     offsets=[0, ql * CTX * 512 + (nv - 1) * 2048, 0])
        if nv <= NTOP:
            self._upload_cells_dense(b["cells"], pos)
            cl = pos + 1
        else:
            self._cells_state.pop(b["cells"], None)
            g.encode("q4_indexer_scores", [b["ip"], b["iq"], b["scores"]],
                     [c_uint(nv), c_uint(4), c_uint(128)], [nv, 1, 1],
                     offsets=[ql * CTX * 512, 0, 0])
            g.encode("q4_topk_blocks", [b["scores"], b["top"], b["used"]],
                     [c_uint(nv), c_uint(NTOP)], [1, 1, 1])
            g.encode("q4_expand_cells", [b["top"], b["cells"]],
                     [c_uint(pos), c_uint(nv), c_uint(TOPK_CELLS)], [2051, 1, 1])
            g.encode("q4_zero", [b["used"]], [c_uint(NB // 4)], [NB // 4, 1, 1])
            cl = TOPK_CELLS
        g.encode("q4_qsa_attn", [b["q16"], b["g16"], b["kcache"], b["vcache"],
                                 b["cells"], b["attn_o"]],
                 [c_uint(cl), c_uint(16), c_uint(2), c_uint(256), c_float(0.0625)], [16, 1, 1],
                 threads=(32, 1, 1),
                 offsets=[0, 0, ql * CTX * 2048, ql * CTX * 2048, 0, 0])
        self._run_cached(("qsa_c", l), self._qsa_c_emit, l)

    def _qsa_a_emit(self, l):
        b = self.b
        self._gemv(40, l, b["x"], b["qg"], 8192, 2048)
        self._ctx_encode("q4_qsa_deint", [b["qg"], b["q16"], b["g16"]],
                         [c_uint(16), c_uint(256)], [4096, 1, 1])
        W43, off43 = self._wbuf(43, l)
        self._ctx_encode("q4_rmsnorm_rope", [b["q16"], W43, b["cos"], b["sin"]],
                         [c_uint(256), c_float(self.EPS)], [16, 1, 1], threads=(32, 1, 1),
                         offsets=[0, off43, 0, 0])
        W41, off41 = self._wbuf(41, l)
        W42, off42 = self._wbuf(42, l)
        self._ctx_encode("q4_gemv2wr_s", [W41, W42, b["x"], b["k"], b["v"]],
                         [c_uint(512), c_uint(512), c_uint(2048),
                          c_uint(self._t(41, l)[0]), c_uint(self._t(42, l)[0])],
                         [2 * 1024, 1, 1], offsets=[off41, off42, 0, 0, 0])
        W44, off44 = self._wbuf(44, l)
        self._ctx_encode("q4_rmsnorm_rope", [b["k"], W44, b["cos"], b["sin"]],
                         [c_uint(256), c_float(self.EPS)], [2, 1, 1], threads=(32, 1, 1),
                         offsets=[0, off44, 0, 0])

    def _qsa_b_emit(self, l):
        b = self.b
        self._gemv(50, l, b["x"], b["iq"], 512, 2048)
        self._gemv(51, l, b["x"], b["R"], 128, 2048)
        W52, off52 = self._wbuf(52, l)
        self._ctx_encode("q4_rmsnorm_rope", [b["iq"], W52, b["cos"], b["sin"]],
                         [c_uint(128), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                         offsets=[0, off52, 0, 0])

    def _qsa_c_emit(self, l):
        b = self.b
        self._gemv(45, l, b["attn_o"], b["o"], 2048, 4096)

    def _moe_emit(self, l):
        g, b = self.gpu, self.b
        self._gemv(10, l, b["x"], b["logits_e"], 256, 2048)
        self._ctx_encode("q4_moe_route", [b["logits_e"], b["sel"], b["w"]],
                 [c_uint(256), c_uint(8)], [1, 1, 1], threads=(32, 1, 1))
        W12, off12 = self._wbuf(12, l)
        W13, off13 = self._wbuf(13, l)
        W14, off14 = self._wbuf(14, l)
        dt12 = self._t(12, l)[0]
        dt13 = self._t(13, l)[0]
        dt14 = self._t(14, l)[0]
        self._ctx_encode("q4_moe_gu8s", [W12, W13, b["x"], b["gt8"], b["up8"], b["sel"]],
                 [c_uint(512), c_uint(2048), c_uint(dt12), c_uint(dt13), c_uint(8), c_uint(512)],
                 [2 * 8 * 2 * 512, 1, 1], offsets=[off12, off13, 0, 0, 0, 0])
        self._ctx_encode("q4_silu_mul", [b["gt8"], b["up8"], b["gu8"]], [c_uint(8 * 512)], [8 * 512, 1, 1])
        self._ctx_encode("q4_moe_down8", [W14, b["gu8"], b["down8"], b["sel"]],
                 [c_uint(2048), c_uint(512), c_uint(dt14), c_uint(8), c_uint(2048)],
                 [8 * 2048, 1, 1], offsets=[off14, 0, 0, 0, 0])
        self._ctx_encode("q4_moe_combine8", [b["o"], b["down8"], b["w"]],
                 [c_uint(2048), c_uint(8)], [2048, 1, 1])
        W15, off15 = self._wbuf(15, l)
        W16, off16 = self._wbuf(16, l)
        self._ctx_encode("q4_gemv2w_s", [W15, W16, b["x"], b["gt"], b["up"]],
                 [c_uint(512), c_uint(2048), c_uint(self._t(15, l)[0]), c_uint(self._t(16, l)[0])],
                 [2 * 2 * 512, 1, 1], offsets=[off15, off16, 0, 0, 0])
        self._ctx_encode("q4_silu_mul", [b["gt"], b["up"], b["gu"]], [c_uint(512)], [512, 1, 1])
        self._gemv(17, l, b["gu"], b["sh"], 2048, 512)
        W11, off11 = self._wbuf(11, l)
        self._ctx_encode("q4_shexp_finish1", [b["o"], b["sh"], b["x"], W11],
                 [c_uint(2048), c_uint(0)], [1, 1, 1], threads=(256, 1, 1),
                 offsets=[0, 0, 0, off11])

    # ------------------------------------------------------------------
    # Two-token verify path (MTP speculative decoding). All per-layer weight
    # matrices are read once for both tokens; recurrent state is updated
    # token 0 then token 1 in position order.
    # ------------------------------------------------------------------
    def _moe(self, l):
        self._run_cached(("moe", l), self._moe_emit, l)

    def _gemv2(self, role, layer, x0, x1, o0, o1, rows, K, row_offset=0):
        dtype = self._t(role, layer)[0]
        Wbuf, off = self._wbuf(role, layer)
        if dtype == 8 and K % 256 == 0:
            self._ctx_encode("q4_gemv2_sg4", [Wbuf, x0, x1, o0, o1],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [(rows + 3) // 4, 1, 1], threads=(32, 1, 1), offsets=[off, 0, 0, 0, 0])
        elif dtype == 30 and K % 256 == 0:
            self._ctx_encode("q4_gemv2_sg4_bf16", [Wbuf, x0, x1, o0, o1],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [(rows + 3) // 4, 1, 1], threads=(32, 1, 1), offsets=[off, 0, 0, 0, 0])
        elif dtype == 0 and K % 256 == 0:
            self._ctx_encode("q4_gemv2_sg4_f32", [Wbuf, x0, x1, o0, o1],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [(rows + 3) // 4, 1, 1], threads=(32, 1, 1), offsets=[off, 0, 0, 0, 0])
        elif dtype in (12, 13) and K % 512 == 0 and rows <= 2048:
            self._ctx_encode("q4_gemv2_split", [Wbuf, x0, x1, o0, o1],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [2 * rows, 1, 1], offsets=[off, 0, 0, 0, 0])
        else:
            self._ctx_encode("q4_gemv2", [Wbuf, x0, x1, o0, o1],
                            [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                            [rows, 1, 1], offsets=[off, 0, 0, 0, 0])

    def _hc_read2_emit(self, pre, l, res_key="res"):
        b = self.b2
        W, off = self._wbuf(pre, l)
        x0, x1 = b[res_key]
        n0, n1 = b["xn"]
        self._ctx_encode("q4_hc_norm4_w2", [x0, x1, W, n0, n1],
                         [c_uint(2048), c_float(self.EPS)], [8, 1, 1], threads=(32, 1, 1),
                         offsets=[0, 0, off, 0, 0])
        Wd, offd = self._wbuf(pre + 1, l)
        lo0, lo1 = b["lo"]
        inj0, inj1 = b["inj"]
        ls0, ls1 = b["lo_silu"]
        if self._t(pre + 1, l)[0] == 8:
            self._ctx_encode("q4_hc_down2",
                             [Wd, n0, n1, lo0, lo1, inj0, inj1, ls0, ls1],
                             [c_uint(260), c_uint(8192), c_uint(0)], [65, 1, 1], threads=(32, 1, 1),
                             offsets=[offd, 0, 0, 0, 0, 0, 0, 0, 0])
        else:
            li0, li1 = b["li"]
            self._gemv2(pre + 1, l, n0, n1, li0, li1, 260, 8192)
            self._ctx_encode("q4_hc_prep2", [li0, lo0, inj0, ls0, li1, lo1, inj1, ls1],
                             [c_uint(256)], [260, 1, 1])
        gate0, gate1 = b["gate"]
        self._gemv2(pre + 2, l, ls0, ls1, gate0, gate1, 8192, 256)
        xo0, xo1 = b["x"]
        self._ctx_encode("q4_hc_mix2", [n0, gate0, xo0, n1, gate1, xo1],
                         [c_uint(2048), c_uint(4)], [2048, 1, 1])

    def _hc_read2(self, pre, l, res_key="res"):
        self._run_cached(("hc_read2", pre, l, res_key), self._hc_read2_emit, pre, l, res_key)

    def _hc_write2_emit(self, res_key="res", src_key="o"):
        g, b = self.gpu, self.b2
        r0, r1 = b[res_key]
        o0, o1 = b[src_key]
        i0, i1 = b["inj"]
        self._ctx_encode("q4_hc_combine2", [r0, o0, i0, r1, o1, i1],
                 [c_uint(2048), c_uint(4)], [8192, 1, 1])

    def _hc_write2(self, res_key="res", src_key="o"):
        self._run_cached(("hc_write2", res_key, src_key), self._hc_write2_emit, res_key, src_key)

    def _ple2(self, l, ctx0, ctx1, defer_ple=False):
        g, b = self.gpu, self.b2
        W60, o60 = self._wbuf(60, l)
        W61, o61 = self._wbuf(61, l)
        W62, o62 = self._wbuf(62, l)
        W63, o63 = self._wbuf(63, l)
        W64, o64 = self._wbuf(64, l)
        W65, o65 = self._wbuf(65, l)
        if not defer_ple:  # forward2_encode defers these until tok1 is known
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
        g.encode("q4_deq_f16", [W62, b["ple_w"][0]], [c_uint(32768)], [32768, 1, 1],
                 offsets=[o62, 0, 0])
        for t in (0, 1):  # PLE conv history is sequential in position order
            g.encode("q4_shift_rows", [self.b["ple_conv"]], [c_uint(8192), c_uint(10)], [8192, 1, 1])
            g.encode("q4_copy", [b["ple_nrm"][t], self.b["ple_conv"]], [c_uint(8192)], [8192, 1, 1],
                     offsets=[0, 9 * 32768, 0])
            if t == 0:
                g.encode("q4_copy", [self.b["ple_conv"], self.snap_ple], [c_uint(10 * 8192)],
                         [10 * 8192, 1, 1])
            g.encode("q4_ple_conv", [self.b["ple_conv"], b["ple_w"][0], b["ple_out"][t]],
                     [c_uint(8192)], [8192, 1, 1])
        g.encode("q4_vec_add3_2", [b["res"][0], b["ple_gated"][0], b["ple_out"][0],
                                   b["res"][1], b["ple_gated"][1], b["ple_out"][1]],
                 [c_uint(8192)], [8192, 1, 1])

    def _gdn2_emit(self, l, idx, swap):
        g, b = self.gpu, self.b2
        cbase, sbase = idx * 4 * 8192 * 4, idx * 32 * 128 * 128 * 4
        x0, x1 = b["x"]
        W35, off35 = self._wbuf(35, l)
        W31, off31 = self._wbuf(31, l)
        self._ctx_encode("q4_gemv2wr_2", [W35, W31, x0, x1,
                                  b["qkvz"][0], b["ba"][0], b["qkvz"][1], b["ba"][1]],
                 [c_uint(12288), c_uint(64), c_uint(2048),
                  c_uint(self._t(35, l)[0]), c_uint(self._t(31, l)[0])],
                 [12288 + 64, 1, 1], offsets=[off35, off31, 0, 0, 0, 0, 0, 0])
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
        # Ping-pong the SSM state: token 0's post-state lands in oth (the
        # rollback target) and token 1's in cur, so no 2MB snapshot copy.
        # After a rejected draft, rollback_to_tok0() just flips _ssm_swap.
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

    def _gdn2(self, l, idx):
        swap = self._ssm_swap
        self._run_cached(("gdn2", l, idx, swap), self._gdn2_emit, l, idx, swap)

    def _qsa2(self, l, ql, pos):
        b = self.b2
        self._rope_cs(pos, b["cos"][0], b["sin"][0])
        self._rope_cs(pos + 1, b["cos"][1], b["sin"][1])
        self._run_cached(("qsa2_a", l), self._qsa2_a_emit, l)
        g = self.gpu
        g.encode("q4_cache_kv2", [b["k"][0], b["v"][0], b["k"][1], b["v"][1],
                                  self.b["kcache"], self.b["vcache"]],
                 [c_uint(512), c_uint(pos * 512), c_uint((pos + 1) * 512)], [512, 1, 1],
                 offsets=[0, 0, 0, 0, ql * CTX * 2048, ql * CTX * 2048])
        self._run_cached(("qsa2_b", l), self._qsa2_b_emit, l)
        roff0 = ql * CTX * 512 + pos * 512
        roff1 = ql * CTX * 512 + (pos + 1) * 512
        g.encode("q4_copy2", [b["R"][0], self.b["ikr_hist"], b["R"][1], self.b["ikr_hist"]],
                 [c_uint(128)], [128, 1, 1], offsets=[0, roff0, 0, roff1])
        for t, p in ((0, pos), (1, pos + 1)):
            nv = (p + 1) // 4
            if p % 4 == 3:
                W53, off53 = self._wbuf(53, l)
                self._rope_cs(p - 3, b["cos2"][t], b["sin2"][t])
                g.encode("q4_pool_pk", [self.b["ikr_hist"], W53, b["cos2"][t], b["sin2"][t], b["pk"][t]],
                         [c_uint(ql), c_uint(p)], [128, 1, 1], offsets=[0, off53, 0, 0, 0])
                g.encode("q4_rmsnorm_rope", [b["pk"][t], W53, b["cos2"][t], b["sin2"][t]],
                         [c_uint(128), c_float(self.EPS)], [1, 1, 1], threads=(32, 1, 1),
                         offsets=[0, off53, 0, 0])
                g.encode("q4_copy", [b["pk"][t], self.b["ip"]], [c_uint(128)], [128, 1, 1],
                         offsets=[0, ql * CTX * 512 + (nv - 1) * 2048, 0])
        for t, p in ((0, pos), (1, pos + 1)):
            nv = (p + 1) // 4
            if nv <= NTOP:
                self._upload_cells_dense(b["cells"][t], p)
                cl = p + 1
            else:
                self._cells_state.pop(b["cells"][t], None)
                g.encode("q4_indexer_scores", [self.b["ip"], b["iq"][t], b["scores"][t]],
                         [c_uint(nv), c_uint(4), c_uint(128)], [nv, 1, 1],
                         offsets=[ql * CTX * 512, 0, 0])
                g.encode("q4_topk_blocks", [b["scores"][t], b["top"][t], b["used"][t]],
                         [c_uint(nv), c_uint(NTOP)], [1, 1, 1])
                g.encode("q4_expand_cells", [b["top"][t], b["cells"][t]],
                         [c_uint(p), c_uint(nv), c_uint(TOPK_CELLS)], [2051, 1, 1])
                g.encode("q4_zero", [b["used"][t]], [c_uint(NB // 4)], [NB // 4, 1, 1])
                cl = TOPK_CELLS
            g.encode("q4_qsa_attn", [b["q16"][t], b["g16"][t], self.b["kcache"], self.b["vcache"],
                                     b["cells"][t], b["attn_o"][t]],
                     [c_uint(cl), c_uint(16), c_uint(2), c_uint(256), c_float(0.0625)],
                     [16, 1, 1], threads=(32, 1, 1),
                     offsets=[0, 0, ql * CTX * 2048, ql * CTX * 2048, 0, 0])
        self._run_cached(("qsa2_c", l), self._qsa2_c_emit, l)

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
        W41, off41 = self._wbuf(41, l)
        W42, off42 = self._wbuf(42, l)
        self._ctx_encode("q4_gemv2wr_2s", [W41, W42, x0, x1,
                                           b["k"][0], b["v"][0], b["k"][1], b["v"][1]],
                         [c_uint(512), c_uint(512), c_uint(2048),
                          c_uint(self._t(41, l)[0]), c_uint(self._t(42, l)[0])],
                         [2 * 1024, 1, 1], offsets=[off41, off42, 0, 0, 0, 0, 0, 0])
        W44, off44 = self._wbuf(44, l)
        self._ctx_encode("q4_rmsnorm_rope2", [b["k"][0], b["k"][1], W44,
                                              b["cos"][0], b["sin"][0], b["cos"][1], b["sin"][1]],
                         [c_uint(256), c_float(self.EPS)], [2, 1, 1], threads=(32, 1, 1),
                         offsets=[0, 0, off44, 0, 0, 0, 0])

    def _qsa2_b_emit(self, l):
        b = self.b2
        x0, x1 = b["x"]
        self._gemv2(50, l, x0, x1, b["iq"][0], b["iq"][1], 512, 2048)
        self._gemv2(51, l, x0, x1, b["R"][0], b["R"][1], 128, 2048)
        W52, off52 = self._wbuf(52, l)
        self._ctx_encode("q4_rmsnorm_rope2", [b["iq"][0], b["iq"][1], W52,
                                              b["cos"][0], b["sin"][0], b["cos"][1], b["sin"][1]],
                         [c_uint(128), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                         offsets=[0, 0, off52, 0, 0, 0, 0])

    def _qsa2_c_emit(self, l):
        b = self.b2
        self._gemv2(45, l, b["attn_o"][0], b["attn_o"][1], b["o"][0], b["o"][1], 2048, 4096)

    def _moe2_emit(self, l):
        g, b = self.gpu, self.b2
        self._gemv2(10, l, b["x"][0], b["x"][1], b["logits_e"][0], b["logits_e"][1], 256, 2048)
        self._ctx_encode("q4_moe_route2", [b["logits_e"][0], b["logits_e"][1],
                                   b["sel"][0], b["sel"][1], b["w"][0], b["w"][1]],
                 [c_uint(256), c_uint(8)], [2, 1, 1], threads=(32, 1, 1))
        W12, off12 = self._wbuf(12, l)
        W13, off13 = self._wbuf(13, l)
        W14, off14 = self._wbuf(14, l)
        dt12 = self._t(12, l)[0]
        dt13 = self._t(13, l)[0]
        dt14 = self._t(14, l)[0]
        self._ctx_encode("q4_moe_gu8_2", [W12, W13, b["x"][0], b["x"][1],
                                  b["gt8"][0], b["up8"][0], b["gt8"][1], b["up8"][1],
                                  b["sel"][0], b["sel"][1]],
                 [c_uint(512), c_uint(2048), c_uint(dt12), c_uint(dt13), c_uint(8), c_uint(512)],
                 [2 * 2 * 8 * 2 * 512, 1, 1],
                 offsets=[off12, off13, 0, 0, 0, 0, 0, 0, 0, 0])
        self._ctx_encode("q4_silu_mul2", [b["gt8"][0], b["up8"][0], b["gu8"][0],
                                  b["gt8"][1], b["up8"][1], b["gu8"][1]],
                 [c_uint(8 * 512)], [8 * 512, 1, 1])
        self._ctx_encode("q4_moe_down8_2", [W14, b["gu8"][0], b["gu8"][1],
                                    b["down8"][0], b["down8"][1], b["sel"][0], b["sel"][1]],
                 [c_uint(2048), c_uint(512), c_uint(dt14), c_uint(8), c_uint(2048)],
                 [2 * 8 * 2048, 1, 1], offsets=[off14, 0, 0, 0, 0, 0, 0])
        self._ctx_encode("q4_moe_combine8_2", [b["o"][0], b["down8"][0], b["w"][0],
                                       b["o"][1], b["down8"][1], b["w"][1]],
                 [c_uint(2048), c_uint(8)], [2048, 1, 1])
        W15, off15 = self._wbuf(15, l)
        W16, off16 = self._wbuf(16, l)
        self._ctx_encode("q4_gemv2w_2s", [W15, W16, b["x"][0], b["x"][1],
                                  b["gt"][0], b["up"][0], b["gt"][1], b["up"][1]],
                 [c_uint(512), c_uint(2048), c_uint(self._t(15, l)[0]), c_uint(self._t(16, l)[0])],
                 [2 * 2 * 512, 1, 1], offsets=[off15, off16, 0, 0, 0, 0, 0, 0])
        self._ctx_encode("q4_silu_mul2", [b["gt"][0], b["up"][0], b["gu"][0],
                                  b["gt"][1], b["up"][1], b["gu"][1]], [c_uint(512)], [512, 1, 1])
        self._gemv2(17, l, b["gu"][0], b["gu"][1], b["sh"][0], b["sh"][1], 2048, 512)
        W11, off11 = self._wbuf(11, l)
        self._ctx_encode("q4_shexp_finish2",
                 [b["o"][0], b["o"][1], b["sh"][0], b["sh"][1], b["x"][0], b["x"][1], W11],
                 [c_uint(2048), c_uint(0)], [1, 1, 1], threads=(256, 1, 1),
                 offsets=[0, 0, 0, 0, 0, 0, off11])

    def _moe2(self, l):
        self._run_cached(("moe2", l), self._moe2_emit, l)

    def _upload_ple_emb_ctx(self, ctx, buf):
        M = (1 << 64) - 1
        rows = []
        for n in range(2, self.ple_n + 1):
            mixed = (ctx[0] * self.ple_mult[0]) & M
            for j in range(1, n):
                mixed ^= (ctx[j] * self.ple_mult[j]) & M
            for gi in range(self.ple_per):
                h = (n - 2) * self.ple_per + gi
                rows.append(mixed % self.ple_voc[h] + self.ple_off[h])
        emb = np.zeros(2048, np.float32)
        for i, r in enumerate(rows):
            emb[i * 128:(i + 1) * 128] = self._ple_emb_row(r)
        self.gpu.upload(buf, emb)

    def _ple_ctx(self, toks):
        """Expand a 3-token context newest-first with EOS padding and cut rule."""
        ctx = [toks[0]]
        cut = False
        for s in range(1, self.ple_n):
            tok = None if cut or s >= len(toks) or toks[s] < 0 else toks[s]
            cut = cut or tok is None or tok == self.ple_eos
            ctx.append(self.ple_eos if cut else tok)
        return ctx

    def forward2(self, tok0, tok1, pos, ctx_prev=(-1, -1), stop_layer=None, argmax_only=False):
        """Verify pass: run tokens [tok0, tok1] at positions [pos, pos+1] in ONE
        command buffer with shared weight reads.

        Returns (logits0, logits1, res0, res1, dispatches). State is left after
        both tokens; call `rollback_to_tok0()` to restore the post-tok0 state.
        """
        ctx0, ctx1, _ = self.forward2_encode(tok0, tok1, pos, ctx_prev, stop_layer, argmax_only)
        if stop_layer is not None:
            return self._f2_early
        return self.forward2_commit(tok0, tok1, ctx0, ctx1, ctx_prev, argmax_only)

    def forward2_encode(self, tok0, tok1, pos, ctx_prev=(-1, -1), stop_layer=None,
                        argmax_only=False):
        """Encode the whole verify pass WITHOUT committing it.

        The dispatches only reference buffers, so encoding does not depend on
        tok1's value: the caller may pass a placeholder for tok1, encode while
        some other command buffer runs on the GPU, then call forward2_commit
        with the real tok1 (which re-uploads the tok1-dependent values).
        """
        if not 0 <= pos < CTX - 1:
            raise ValueError(f"pos {pos} out of range [0, {CTX - 1})")
        g, b = self.gpu, self.b2
        g.upload(b["res"][0], np.tile(self._embed_tok(tok0), 4))
        ctx0 = self._ple_ctx([tok0, ctx_prev[0], ctx_prev[1]])
        ctx1 = self._ple_ctx([tok1, tok0, ctx_prev[0]])
        g.begin()
        gdn_idx = 0
        for l in range(40):
            if l == self.ple_layer:
                self._ple2(l, ctx0, ctx1, defer_ple=True)
            self._hc_read2(20, l)
            if (self.rec_mask >> l) & 1:
                self._gdn2(l, gdn_idx)
                gdn_idx += 1
                self._hc_write2(src_key="o2")
            else:
                self._qsa2(l, (l >> 2), pos)
                self._hc_write2()
            self._hc_read2(23, l)
            self._moe2(l)
            self._hc_write2()
            if stop_layer is not None and l == stop_layer:
                n = g.dispatches
                g.commit()
                r0 = np.frombuffer(g.read(b["res"][0], 8192 * 4), np.float32).copy()
                r1 = np.frombuffer(g.read(b["res"][1], 8192 * 4), np.float32).copy()
                self._f2_early = (None, None, r0, r1, n)
                return ctx0, ctx1, n
        # output head for both tokens
        self._hc_read2(3, -1)
        self._gemv2(2, -1, b["x"][0], b["x"][1], b["logits"][0], b["logits"][1], 248320, 2048)
        if argmax_only:
            for t in (0, 1):
                self._ctx_encode("q4_argmax", [b["logits"][t], b["am_idx"][t]],
                                 [c_uint(248320)], [1, 1, 1], threads=(1024, 1, 1))
        return ctx0, ctx1, g.dispatches

    def forward2_commit(self, tok0, tok1, ctx0, ctx1, ctx_prev=(-1, -1), argmax_only=False):
        """Upload the tok1-dependent values, then submit and read the pass.

        Split from forward2_encode so the encode (and tok0's upload) can overlap
        another command buffer -- in decode that is the MTP draft, ~6.4 ms of GPU
        time against ~1 ms of encoding.
        """
        g, b = self.gpu, self.b2
        # ctx1 was built from the placeholder tok1 during the encode; rebuild both
        # contexts now that the real tok1 (the accepted draft) is known.
        ctx0 = self._ple_ctx([tok0, ctx_prev[0], ctx_prev[1]])
        ctx1 = self._ple_ctx([tok1, tok0, ctx_prev[0]])
        g.upload(b["res"][1], np.tile(self._embed_tok(tok1), 4))
        self._upload_ple_emb_ctx(ctx0, b["ple_emb"][0])
        self._upload_ple_emb_ctx(ctx1, b["ple_emb"][1])
        n = g.dispatches
        g.commit()
        if argmax_only:
            i0 = int(np.frombuffer(g.read(b["am_idx"][0], 4), np.uint32)[0])
            i1 = int(np.frombuffer(g.read(b["am_idx"][1], 4), np.uint32)[0])
            r0 = np.frombuffer(g.read(b["res"][0], 8192 * 4), np.float32).copy()
            r1 = np.frombuffer(g.read(b["res"][1], 8192 * 4), np.float32).copy()
            return i0, i1, r0, r1, n
        lg0 = np.frombuffer(g.read(b["logits"][0], 248320 * 4), np.float32).copy()
        lg1 = np.frombuffer(g.read(b["logits"][1], 248320 * 4), np.float32).copy()
        r0 = np.frombuffer(g.read(b["res"][0], 8192 * 4), np.float32).copy()
        r1 = np.frombuffer(g.read(b["res"][1], 8192 * 4), np.float32).copy()
        return lg0, lg1, r0, r1, n

    def rollback_to_tok0(self):
        """Restore the recurrent state to just after token 0 of forward2()."""
        # The ping-pong already left token 0's SSM state in the "other" slot:
        # flip the orientation instead of copying 60 MB of SSM state.
        self._ssm_swap ^= 1
        g = self.gpu
        g.begin()
        g.encode("q4_copy", [self.snap_conv, self.b["gdn_conv"]], [c_uint(30 * 4 * 8192)],
                 [30 * 4 * 8192, 1, 1])
        g.encode("q4_copy", [self.snap_ple, self.b["ple_conv"]], [c_uint(10 * 8192)],
                 [10 * 8192, 1, 1])
        g.commit()

    def forward(self, tok, pos, stop_layer=None, stop_stage=None, stop_stage_layer=0,
                return_res=False):
        """Encode and execute the full forward in ONE MTLCommandBuffer; return logits."""
        if not 0 <= pos < CTX:
            raise ValueError(f"pos {pos} out of range [0, {CTX})")
        self.toks = [int(tok), self.toks[0], self.toks[1]]
        g, b = self.gpu, self.b
        # embed: dequant_row_iq4_nl(token_embd[tok]) -> res (4 identical streams)
        g.upload(b["res"], np.tile(self._embed_tok(tok), 4))
        g.begin()
        gdn_idx = 0
        for l in range(40):
            if l == self.ple_layer:
                self._ple(l)
            self._hc_read(20, l)
            if stop_stage_layer == l and stop_stage == 1 :
                g.commit(); return np.frombuffer(g.read(b["x"], 2048*4), np.float32), g.dispatches
            if (self.rec_mask >> l) & 1:
                self._gdn(l, gdn_idx)
                gdn_idx += 1
            else:
                self._qsa(l, (l >> 2), pos)
            if stop_stage_layer == l and stop_stage == 2 :
                g.commit(); return np.frombuffer(g.read(b["o"], 2048*4), np.float32), g.dispatches
            self._hc_write(src_key="o2" if ((self.rec_mask >> l) & 1) else "o")
            if stop_stage_layer == l and stop_stage == 3 :
                g.commit(); return np.frombuffer(g.read(b["res"], 8192*4), np.float32), g.dispatches
            self._hc_read(23, l)
            if stop_stage_layer == l and stop_stage == 4 :
                g.commit(); return np.frombuffer(g.read(b["x"], 2048*4), np.float32), g.dispatches
            self._moe(l)
            if stop_stage_layer == l and stop_stage == 5 :
                g.commit(); return np.frombuffer(g.read(b["o"], 2048*4), np.float32), g.dispatches
            self._hc_write()
            if stop_stage_layer == l and stop_stage == 6 :
                g.commit(); return np.frombuffer(g.read(b["res"], 8192*4), np.float32), g.dispatches
            if stop_layer is not None and l == stop_layer:
                break
        if stop_layer is not None:
            g.commit()
            return np.frombuffer(g.read(b["res"], 8192 * 4), np.float32), g.dispatches
        self._hc_read(3, -1)
        self._gemv(2, -1, b["x"], b["logits"], 248320, 2048)
        n = g.dispatches
        g.commit()
        logits = np.frombuffer(g.read(b["logits"], 248320 * 4), np.float32)
        if return_res:
            res = np.frombuffer(g.read(b["res"], 8192 * 4), np.float32).copy()
            return logits, n, res
        return logits, n

    def _mtp_draft(self, res_buf, tok, pos, want_logits=False):
        """Run the MTP (nextn) draft head at KV position `pos` in ONE command buffer.

        `res_buf` is an MTLBuffer holding the 4-stream trunk residual (8192
        floats) for the token at pos-1; `tok` is the token at `pos`. Returns
        (draft_id, dispatches), or (logits, dispatches) when want_logits=True.
        """
        n = self._mtp_draft_encode(res_buf, tok, pos)
        self.gpu.commit()
        logits = np.frombuffer(self.gpu.read(self.b["mtp_logits"], 248320 * 4), np.float32)
        return (logits, n) if want_logits else (int(logits.argmax()), n)

    def _mtp_draft_encode(self, res_buf, tok, pos, argmax_only=False):
        """Encode the draft head without committing (see forward2_encode)."""
        g, b = self.gpu, self.b
        g.upload(b["e"], self._embed_tok(tok))
        g.begin()
        W70, o70 = self._wbuf(70, 40)
        g.encode("q4_rmsnorm_shared_w", [b["e"], W70, b["e2"]],
                 [c_uint(2048), c_float(self.EPS)], [1, 1, 1], offsets=[0, o70, 0], threads=(32, 1, 1))
        W71, o71 = self._wbuf(71, 40)
        g.encode("q4_hc_norm4_w", [res_buf, W71, b["h2"]],
                 [c_uint(2048), c_float(self.EPS)], [4, 1, 1], threads=(32, 1, 1),
                 offsets=[0, o71, 0])
        g.encode("q4_mtp_pack_eh", [b["e2"], b["h2"], b["mtp_eh"]],
                 [c_uint(2048)], [4 * 4096, 1, 1])
        # eh_proj [K=4096, N=2048] is shared by all 4 streams
        W72, off72 = self._wbuf(72, 40)
        dt72 = self._t(72, 40)[0]
        for c in range(4):
            g.encode("q4_gemv", [W72, b["mtp_eh"], b["mtp_R"]],
                     [c_uint(2048), c_uint(4096), c_uint(dt72), c_uint(0)],
                     [2048, 1, 1], offsets=[off72, c * 4096 * 4, c * 2048 * 4])
        self._hc_read(20, 40, "mtp_R")
        self._qsa(40, 10, pos)
        self._hc_write("mtp_R")
        self._hc_read(23, 40, "mtp_R")
        self._moe(40)
        self._hc_write("mtp_R")
        self._hc_read(73, 40, "mtp_R", inject=False)
        self._gemv(2, -1, b["x"], b["mtp_logits"], 248320, 2048)
        if argmax_only:
            self._ctx_encode("q4_argmax", [b["mtp_logits"], b["am_idx"]],
                             [c_uint(248320)], [1, 1, 1], threads=(1024, 1, 1))
        return g.dispatches

    def reset(self):
        """Zero the recurrent state (GDN, QSA caches, PLE conv) so a fresh
        sequence can start again at pos 0."""
        g, b = self.gpu, self.b
        g.begin()
        for key, n in (("ssm", 30 * 32 * 128 * 128), ("gdn_conv", 30 * 4 * 8192),
                       ("kcache", NQSA * CTX * 2 * 256), ("vcache", NQSA * CTX * 2 * 256),
                       ("ikr_hist", NQSA * CTX * 128), ("ip", NQSA * NB * 512),
                       ("ple_conv", 10 * 8192)):
            g.encode("q4_zero", [b[key]], [c_uint(n)], [n, 1, 1])
        g.commit()
        self._ssm_swap = 0
        self._rope_state.clear()
        self._cells_state.clear()
        self.toks = [-1, -1, -1]

    def generate_mtp(self, prompt_ids, n_tokens, stop_ids=None):
        """Greedy speculative decoding with the MTP (nextn) draft head.

        Produces exactly the same token sequence as greedy `generate()`; the
        draft only decides how many tokens each verify pass accepts.
        Returns (ids, stats) with stats = {rounds, drafts, accepted}.
        """
        stop = {self.ple_eos} if stop_ids is None else set(stop_ids)
        res_buf = self.gpu.buffer(np.zeros(8192, np.float32))
        hist = list(prompt_ids)
        pos = 0
        res_prev = np.zeros(8192, np.float32)
        logits = None
        for t in prompt_ids:
            logits, _, res_prev = self.forward(t, pos, return_res=True)
            pos += 1
        self.toks = [hist[-1], hist[-2] if len(hist) > 1 else -1,
                     hist[-3] if len(hist) > 2 else -1]
        pending = int(np.argmax(logits))
        out = []
        stats = {"rounds": 0, "drafts": 0, "accepted": 0}
        while len(out) < n_tokens:
            if pending in stop:
                break
            out.append(pending)
            if len(out) >= n_tokens:
                break
            ctx_prev = (hist[-1] if hist else -1, hist[-2] if len(hist) > 1 else -1)
            # Draft the token at pos+1 from (res_prev, pending @ pos) and submit it
            # without waiting: the verify pass is encoded while the draft runs on the
            # GPU (its dispatches only reference buffers, so tok1 is a placeholder
            # until forward2_commit re-uploads the tok1-dependent values).
            self.gpu.upload(res_buf, res_prev)
            self._mtp_draft_encode(res_buf, pending, pos, argmax_only=True)
            cb_draft = self.gpu.commit_async()
            stats["drafts"] += 1
            stats["rounds"] += 1
            ctx0, ctx1, _ = self.forward2_encode(pending, pending, pos, ctx_prev=ctx_prev,
                                                 argmax_only=True)
            self.gpu.wait(cb_draft)
            d = int(np.frombuffer(self.gpu.read(self.b["am_idx"], 4), np.uint32)[0])
            lg0, lg1, r0, r1, _ = self.forward2_commit(pending, d, ctx0, ctx1, ctx_prev,
                                                       argmax_only=True)
            t1 = int(lg0)
            if t1 == d:
                stats["accepted"] += 1
                hist += [pending, d]
                self.toks = [d, pending, ctx_prev[0]]
                pos += 2
                res_prev = r1
                if t1 in stop:
                    break
                out.append(t1)
                if len(out) >= n_tokens:
                    break
                pending = int(lg1)
            else:
                self.rollback_to_tok0()
                hist.append(pending)
                self.toks = [pending, ctx_prev[0], ctx_prev[1]]
                pos += 1
                res_prev = r0
                pending = t1
        return out, stats

    def generate(self, prompt_ids, n_tokens, temperature=0.0, top_k=0, top_p=1.0, seed=0,
                 stop_ids=None):
        """Prefill the prompt one token at a time, then sample n_tokens tokens.

        Greedy when temperature <= 0. Sampling stops early on an EOS id (the PLE
        EOS by default). Returns (ids, dispatches of the last command buffer).
        """
        from qwen4_text import sample
        stop = {self.ple_eos} if stop_ids is None else set(stop_ids)
        rng = np.random.default_rng(seed)
        pos, logits, n = 0, None, 0
        for t in prompt_ids:
            logits, n = self.forward(t, pos)
            pos += 1
        out = []
        for _ in range(n_tokens):
            t = sample(logits, temperature, top_k, top_p, rng)
            if t in stop:
                break
            out.append(t)
            logits, n = self.forward(t, pos)
            pos += 1
        return out, n


def main():
    tok = int(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else 9707
    host = Qwen4Metal()
    if "--text" in sys.argv or "--prompt" in sys.argv:
        from qwen4_text import Tokenizer
        arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
        tk = Tokenizer.from_gguf(host.fm.name)
        prompt = arg("--prompt", ".")
        ids = tk.encode(prompt)
        t0 = time.perf_counter()
        out, _ = host.generate(ids, arg("--n", 16), arg("--temp", 0.0),
                               arg("--top-k", 0), arg("--top-p", 1.0), arg("--seed", 0))
        dt = time.perf_counter() - t0
        print(f"prompt={prompt!r} prompt_ids={len(ids)} generated={len(out)} "
              f"{dt * 1000 / max(len(ids) + len(out), 1):.0f} ms/tok", flush=True)
        print(prompt + tk.decode(out), flush=True)
        return
    stop = int(sys.argv[sys.argv.index("--stop") + 1]) if "--stop" in sys.argv else None
    stage = int(sys.argv[sys.argv.index("--stage") + 1]) if "--stage" in sys.argv else None
    sl = int(sys.argv[sys.argv.index("--stage-layer") + 1]) if "--stage-layer" in sys.argv else 0
    out, n = host.forward(tok, 0, stop_layer=stop, stop_stage=stage, stop_stage_layer=sl)
    if stop is not None:
        ref = np.load("/tmp/qwen4dump/res%02d.npy" % stop)
        print(f"stop={stop} dispatches={n} res maxerr={np.abs(out - ref).max():.4e} got={out[:4]} want={ref[:4]}")
        return
    if stage is not None:
        names = {1: "xa", 2: "oa", 4: "xf", 5: "of", 6: "res"}
        if stage in names:
            ref = np.load("/tmp/qwen4dump/" + names[stage] + "%02d.npy" % sl)
            print(f"stage={stage} dispatches={n} maxerr={np.abs(out - ref).max():.4e} got={out[:4]} want={ref[:4]}")
        else:
            print(f"stage={stage} dispatches={n} got={out[:4]} finite={np.isfinite(out).all()}")
        return
    logits = out
    top = np.argsort(logits)[-2:]
    print(f"dispatches={n} top2={top} gap={float(logits[top[1]] - logits[top[0]]):.6f}")
    if "--compare" in sys.argv:
        sys.path.insert(0, str(ARM64))
        import test_q4exp_model as m4
        base = os.path.join(ROOT, "models", "qwen4-35b-a3b", "UD-IQ1_S")
        idx, fi = m4.mmap_file(os.path.join(base, "qwen4.q4idx"))
        f0, fm = m4.mmap_file(os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"))
        f1, fp = m4.mmap_file(os.path.join(base, "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"))
        ia = np.frombuffer(idx, np.uint8).ctypes.data
        a0 = np.frombuffer(f0, np.uint8).ctypes.data
        a1 = np.frombuffer(f1, np.uint8).ctypes.data
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            lib = m4.Lib(pathlib.Path(t))
            assert lib.lib.t_init(ia, a0, a1) == 0
            ref = np.zeros(248320, np.float32)
            lib.lib.t_forward(tok, 0, ref.ctypes.data)
        print(f"vs arm64 CPU: maxerr={np.abs(logits - ref).max():.4e} "
              f"argmax={int(logits.argmax())} vs {int(ref.argmax())}")


if __name__ == "__main__":
    main()
