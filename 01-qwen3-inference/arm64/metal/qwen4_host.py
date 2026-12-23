#!/usr/bin/env python3
"""Single-command-buffer Metal host for Qwen4-35B-A3B (qwen4exp).

Encodes one full token forward (40 layers: PLE, hyper-connections, GDN,
QSA, MoE and output head) into ONE MTLCommandBuffer, using zero-copy
mmap-backed MTLBuffers for the two GGUF shards.

Usage:
    python3 metal/qwen4_host.py [tok] [--compare]
"""
import ctypes
from ctypes import (POINTER, byref, c_char_p, c_float, c_uint, c_uint64, c_void_p,
                    cast, create_string_buffer, sizeof, string_at)
import mmap
import os
import pathlib
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ARM64 = HERE.parent
ROOT = ARM64.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

import qwen4_quants as qq  # noqa: E402

_objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
_metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
_objc.objc_getClass.argtypes = [c_char_p]
_objc.objc_getClass.restype = c_void_p
_objc.sel_registerName.argtypes = [c_char_p]
_objc.sel_registerName.restype = c_void_p
_msg_addr = cast(_objc.objc_msgSend, c_void_p).value
_metal.MTLCreateSystemDefaultDevice.restype = c_void_p
_SEL, _PROTO = {}, {}


class MTLSize(ctypes.Structure):
    _fields_ = [("width", c_uint64), ("height", c_uint64), ("depth", c_uint64)]


def _sel(name):
    if name not in _SEL:
        _SEL[name] = _objc.sel_registerName(name.encode())
    return _SEL[name]


def _send(obj, sel, restype, argtypes, *args):
    key = (sel, restype, tuple(argtypes))
    proto = _PROTO.get(key)
    if proto is None:
        proto = ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes)
        _PROTO[key] = proto
    return proto(_msg_addr)(obj, _sel(sel), *args)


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

    def encode(self, name, buffers, params=(), grid=(1, 1, 1), threads=(1, 1, 1), offsets=None):
        _send(self._enc, "setComputePipelineState:", None, [c_void_p], self._pipeline(name))
        for j, buf in enumerate(buffers):
            off = 0 if offsets is None else offsets[j]
            _send(self._enc, "setBuffer:offset:atIndex:", None, [c_void_p, c_uint64, c_uint64],
                  buf, off, j)
        base = len(buffers)
        for j, value in enumerate(params):
            _send(self._enc, "setBytes:length:atIndex:", None, [c_void_p, c_uint64, c_uint64],
                  cast(byref(value), c_void_p), sizeof(value), base + j)
        _send(self._enc, "dispatchThreadgroups:threadsPerThreadgroup:", None, [MTLSize, MTLSize],
              MTLSize(*grid), MTLSize(*threads))
        self.dispatches += 1

    def commit(self):
        _send(self._enc, "endEncoding", None, [])
        _send(self._cmd, "commit", None, [])
        _send(self._cmd, "waitUntilCompleted", None, [])
        self._cmd = self._enc = None


def load_source():
    return ((HERE / "q4exp_tables.msl").read_text() + "\n" +
            (HERE / "kernels_qwen4.msl").read_text())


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
        self._alloc_state()

    def _alloc_state(self):
        f32 = lambda n: self.gpu.buffer(np.zeros(n, np.float32))
        u32 = lambda n: self.gpu.buffer(np.zeros(n, np.uint32))
        u8 = lambda n: self.gpu.buffer(np.zeros(n, np.uint8))
        self.b = {
            "res": f32(8192), "xn": f32(8192), "li": f32(260), "lo": f32(256),
            "lo_silu": f32(256), "gate": f32(8192), "x": f32(2048), "o": f32(4096), "o2": f32(2048),
            "inj": f32(4), "qkvz": f32(12288), "ba": f32(64), "co": f32(8192),
            "qn": f32(2048), "kn": f32(2048), "beta": f32(32), "g": f32(32),
            "zsig": f32(4096), "qg": f32(8192), "q16": f32(4096), "g16": f32(4096),
            "k": f32(512), "v": f32(512), "kn2": f32(512), "iq": f32(512), "R": f32(128),
            "pk": f32(128), "attn_o": f32(4096), "cells": u32(2051), "scores": f32(2051),
            "top": u32(512), "used": u8(512), "logits_e": f32(256),
            "sel": u32(8), "w": f32(8), "gt": f32(512), "up": f32(512),
            "gu": f32(512), "down": f32(2048), "sh": f32(2048), "sg": f32(1),
            "ple_emb": f32(2048), "ple_key": f32(8192), "ple_val": f32(2048),
            "ple_qry": f32(8192), "ple_gated": f32(8192), "ple_nrm": f32(8192),
            "ple_conv": f32(10 * 8192), "ple_out": f32(8192), "ple_w": f32(32768),
            "cos": f32(32), "sin": f32(32), "cos2": f32(32), "sin2": f32(32),
            "ssm": f32(30 * 32 * 128 * 128),
            "gdn_conv": f32(30 * 4 * 8192),
            "kcache": f32(10 * 64 * 2 * 256),
            "vcache": f32(10 * 64 * 2 * 256),
            "ikr_hist": f32(10 * 64 * 128),
            "ip": f32(10 * 64 * 128),
            "logits": f32(248320),
        }

    def _t(self, role, layer):
        return self.tensors[(role, layer)]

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
        dtype, dims, fid, off = self._t(role, layer)
        file_off = (192 if fid else 11006560) + off
        nbytes = self._tensor_bytes(role, layer)
        for start, buf in self.Wbufs:
            if start <= file_off and file_off + nbytes <= start + 4 * 1024 ** 3:
                return buf, file_off - start
        # tensor straddles a chunk boundary: stage a private copy once
        key = (role, layer)
        if key not in self.extra_bufs:
            src = self.f1 if fid else self.f0
            self.extra_bufs[key] = self.gpu.buffer(src[file_off:file_off + nbytes])
        return self.extra_bufs[key], 0

    def _gemv(self, role, layer, xbuf, outbuf, rows, K, row_offset=0):
        dtype = self._t(role, layer)[0]
        Wbuf, off = self._wbuf(role, layer)
        self.gpu.encode("q4_gemv", [Wbuf, xbuf, outbuf],
                        [c_uint(rows), c_uint(K), c_uint(dtype), c_uint(row_offset)],
                        [rows, 1, 1], offsets=[off, 0, 0])

    def _rope_cs(self, pos, cos_buf, sin_buf):
        ang = pos * self.inv_freq
        self.gpu.upload(cos_buf, np.cos(ang).astype(np.float32))
        self.gpu.upload(sin_buf, np.sin(ang).astype(np.float32))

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
        dtype, dims, fid, off = self._t(6, -1)
        src = self.f1 if fid else self.f0
        base = (192 if fid else 11006560) + off
        emb = np.zeros(2048, np.float32)
        for i, r in enumerate(rows):
            emb[i * 128:(i + 1) * 128] = qq.dequant_row(src[base + r * 72: base + (r + 1) * 72], 20, 128)
        self.gpu.upload(self.b["ple_emb"], emb)

    def _hc_read(self, pre, l):
        g, b = self.gpu, self.b
        W, off = self._wbuf(pre, l)
        g.encode("q4_hc_norm4", [b["res"], W, b["xn"]],
                 [c_uint(2048), c_float(self.EPS)], [4, 1, 1], offsets=[0, off, 0])
        self._gemv(pre + 1, l, b["xn"], b["li"], 260, 8192)
        g.encode("q4_hc_scale4", [b["li"]], [c_uint(260), c_float(0.25)], [260, 1, 1])
        g.encode("q4_copy", [b["li"], b["lo"]], [c_uint(1024)], [1024, 1, 1])
        g.encode("q4_copy", [b["li"], b["inj"]], [c_uint(4)], [4, 1, 1], offsets=[1024, 0, 0])
        g.encode("q4_vec_silu", [b["lo"], b["lo_silu"]], [c_uint(256)], [256, 1, 1])
        self._gemv(pre + 2, l, b["lo_silu"], b["gate"], 8192, 256)
        g.encode("q4_hc_mix", [b["xn"], b["gate"], b["x"]], [c_uint(2048), c_uint(4)], [2048, 1, 1])

    def _hc_write(self):
        self.gpu.encode("q4_hc_combine", [self.b["res"], self.b["o"], self.b["inj"]],
                        [c_uint(2048), c_uint(4)], [8192, 1, 1])

    def _ple(self, l):
        g, b = self.gpu, self.b
        self._upload_ple_emb(self.toks)
        self._gemv(60, l, b["ple_emb"], b["ple_key"], 8192, 2048)
        self._gemv(61, l, b["ple_emb"], b["ple_val"], 2048, 2048)
        for c in range(4):
            W, off = self._wbuf(63, l)
            g.encode("q4_rmsnorm", [b["ple_key"], W, b["ple_key"]],
                     [c_uint(2048), c_float(self.EPS)], [1, 1, 1],
                     offsets=[c * 8192, off + c * 8192, c * 8192])
        for c in range(4):
            W, off = self._wbuf(64, l)
            g.encode("q4_rmsnorm", [b["res"], W, b["ple_qry"]],
                     [c_uint(2048), c_float(self.EPS)], [1, 1, 1],
                     offsets=[c * 8192, off + c * 8192, c * 8192])
        g.encode("q4_ple_gate", [b["ple_key"], b["ple_qry"], b["ple_val"], b["ple_gated"]],
                 [c_uint(2048), c_uint(4)], [4, 1, 1])
        W, off = self._wbuf(65, l)
        g.encode("q4_rmsnorm", [b["ple_gated"], W, b["ple_nrm"]],
                 [c_uint(2048), c_float(self.EPS)], [4, 1, 1], offsets=[0, off, 0])
        g.encode("q4_shift_rows", [b["ple_conv"]], [c_uint(8192), c_uint(10)], [1, 1, 1])
        g.encode("q4_copy", [b["ple_nrm"], b["ple_conv"]], [c_uint(8192)], [8192, 1, 1],
                 offsets=[0, 9 * 32768, 0])
        W, off = self._wbuf(62, l)
        g.encode("q4_deq_f16", [W, b["ple_w"]], [c_uint(32768)], [32768, 1, 1], offsets=[off, 0, 0])
        g.encode("q4_ple_conv", [b["ple_conv"], b["ple_w"], b["ple_out"]],
                 [c_uint(8192)], [8192, 1, 1])
        g.encode("q4_vec_add3", [b["res"], b["ple_gated"], b["ple_out"]],
                 [c_uint(8192)], [8192, 1, 1])

    def _gdn(self, l, idx):
        g, b = self.gpu, self.b
        cbase, sbase = idx * 4 * 8192 * 4, idx * 32 * 128 * 128 * 4
        self._gemv(35, l, b["x"], b["qkvz"], 12288, 2048)
        self._gemv(31, l, b["x"], b["ba"], 64, 2048)
        Wdt, offdt = self._wbuf(33, l)
        Wsa, offsa = self._wbuf(30, l)
        g.encode("q4_gdn_beta_g", [b["ba"], Wdt, Wsa, b["beta"], b["g"]],
                 [c_uint(32)], [32, 1, 1], offsets=[0, offdt, offsa, 0, 0])
        g.encode("q4_shift_rows", [b["gdn_conv"]], [c_uint(8192), c_uint(4)], [1, 1, 1],
                 offsets=[cbase, 0, 0])
        g.encode("q4_copy", [b["qkvz"], b["gdn_conv"]], [c_uint(8192)], [8192, 1, 1],
                 offsets=[0, cbase + 3 * 32768, 0])
        W32, off32 = self._wbuf(32, l)
        g.encode("q4_conv1d_silu", [b["gdn_conv"], W32, b["co"]], [c_uint(8192)],
                 [8192, 1, 1], offsets=[cbase, off32, 0])
        g.encode("q4_l2norm_rows", [b["co"], b["co"], b["qn"]],
                 [c_uint(16), c_uint(128), c_float(self.EPS), c_uint(0)], [16, 1, 1])
        g.encode("q4_l2norm_rows", [b["co"], b["co"], b["kn"]],
                 [c_uint(16), c_uint(128), c_float(self.EPS), c_uint(0)], [16, 1, 1],
                 offsets=[8192, 0, 0, 0, 0])
        g.encode("q4_gdn_rec", [b["ssm"], b["qn"], b["kn"], b["co"], b["o"], b["beta"], b["g"]],
                 [], [128, 32, 1], offsets=[sbase, 0, 0, 16384, 0, 0, 0])
        W34, off34 = self._wbuf(34, l)
        g.encode("q4_vec_sigmoid", [b["qkvz"], b["zsig"]], [c_uint(4096)], [4096, 1, 1],
                 offsets=[32768, 0, 0])
        for h in range(32):
            g.encode("q4_rmsnorm_shared", [b["o"], W34, b["o"]],
                     [c_uint(128), c_float(self.EPS)], [1, 1, 1],
                     offsets=[h * 512, off34, h * 512])
        g.encode("q4_vec_mul", [b["o"], b["zsig"], b["o"]], [c_uint(4096)], [4096, 1, 1])
        self._gemv(36, l, b["o"], b["o2"], 2048, 4096)
        g.encode("q4_copy", [b["o2"], b["o"]], [c_uint(2048)], [2048, 1, 1])

    def _qsa(self, l, ql, pos):
        g, b = self.gpu, self.b
        self._rope_cs(pos, b["cos"], b["sin"])
        self._gemv(40, l, b["x"], b["qg"], 8192, 2048)
        g.encode("q4_qsa_deint", [b["qg"], b["q16"], b["g16"]],
                 [c_uint(16), c_uint(256)], [4096, 1, 1])
        W43, off43 = self._wbuf(43, l)
        g.encode("q4_rmsnorm_shared", [b["q16"], W43, b["q16"]],
                 [c_uint(256), c_float(self.EPS)], [16, 1, 1], offsets=[0, off43, 0])
        g.encode("q4_rope_partial", [b["q16"], b["cos"], b["sin"]],
                 [c_uint(16), c_uint(256), c_uint(64)], [16 * 32, 1, 1])
        self._gemv(41, l, b["x"], b["k"], 512, 2048)
        self._gemv(42, l, b["x"], b["v"], 512, 2048)
        W44, off44 = self._wbuf(44, l)
        g.encode("q4_copy", [b["k"], b["kn2"]], [c_uint(512)], [512, 1, 1])
        g.encode("q4_rmsnorm_shared", [b["kn2"], W44, b["kn2"]],
                 [c_uint(256), c_float(self.EPS)], [2, 1, 1], offsets=[0, off44, 0])
        g.encode("q4_rope_partial", [b["kn2"], b["cos"], b["sin"]],
                 [c_uint(2), c_uint(256), c_uint(64)], [2 * 32, 1, 1])
        coff = ql * 131072 + pos * 2048
        g.encode("q4_copy", [b["kn2"], b["kcache"]], [c_uint(512)], [512, 1, 1],
                 offsets=[0, coff, 0])
        g.encode("q4_copy", [b["v"], b["vcache"]], [c_uint(512)], [512, 1, 1],
                 offsets=[0, coff, 0])
        self._gemv(50, l, b["x"], b["iq"], 512, 2048)
        W52, off52 = self._wbuf(52, l)
        g.encode("q4_rmsnorm_shared", [b["iq"], W52, b["iq"]],
                 [c_uint(128), c_float(self.EPS)], [4, 1, 1], offsets=[0, off52, 0])
        g.encode("q4_rope_partial", [b["iq"], b["cos"], b["sin"]],
                 [c_uint(4), c_uint(128), c_uint(64)], [4 * 32, 1, 1])
        self._gemv(51, l, b["x"], b["R"], 128, 2048)
        roff = ql * 8192 + pos * 512
        g.encode("q4_copy", [b["R"], b["ikr_hist"]], [c_uint(128)], [128, 1, 1],
                 offsets=[0, roff, 0])
        nv = (pos + 1) // 4
        if pos % 4 == 3:
            W53, off53 = self._wbuf(53, l)
            self._rope_cs(pos - 3, b["cos2"], b["sin2"])
            g.encode("q4_pool_pk", [b["ikr_hist"], W53, b["cos2"], b["sin2"], b["pk"]],
                     [c_uint(ql), c_uint(pos)], [128, 1, 1], offsets=[0, off53, 0, 0, 0])
            g.encode("q4_rmsnorm_shared", [b["pk"], W53, b["pk"]],
                     [c_uint(128), c_float(self.EPS)], [1, 1, 1])
            g.encode("q4_rope_partial", [b["pk"], b["cos2"], b["sin2"]],
                     [c_uint(1), c_uint(128), c_uint(64)], [32, 1, 1])
            g.encode("q4_copy", [b["pk"], b["ip"]], [c_uint(128)], [128, 1, 1],
                     offsets=[0, ql * 8192 + (nv - 1) * 512, 0])
        if nv <= 512:
            arr = np.full(2051, 0x7FFFFFFF, np.uint32)
            arr[:pos + 1] = np.arange(pos + 1, dtype=np.uint32)
            g.upload(b["cells"], arr)
            cl = pos + 1
        else:
            g.encode("q4_indexer_scores", [b["ip"], b["iq"], b["scores"]],
                     [c_uint(nv), c_uint(4), c_uint(128)], [nv, 1, 1],
                     offsets=[ql * 8192, 0, 0])
            g.encode("q4_topk_blocks", [b["scores"], b["top"], b["used"]],
                     [c_uint(nv), c_uint(512)], [1, 1, 1])
            g.encode("q4_expand_cells", [b["top"], b["cells"]],
                     [c_uint(pos), c_uint(nv)], [2051, 1, 1])
            g.encode("q4_hc_scale4", [b["used"]], [c_uint(512), c_float(0.0)], [512, 1, 1])
            cl = 2048
        g.encode("q4_qsa_attn", [b["q16"], b["g16"], b["kcache"], b["vcache"],
                                 b["cells"], b["attn_o"]],
                 [c_uint(cl), c_uint(16), c_uint(2), c_uint(256), c_float(0.0625)], [16, 1, 1],
                 offsets=[0, 0, ql * 131072, ql * 131072, 0, 0])
        self._gemv(45, l, b["attn_o"], b["o"], 2048, 4096)

    def _moe(self, l):
        g, b = self.gpu, self.b
        self._gemv(10, l, b["x"], b["logits_e"], 256, 2048)
        g.encode("q4_moe_route", [b["logits_e"], b["sel"], b["w"]],
                 [c_uint(256), c_uint(8)], [1, 1, 1])
        g.encode("q4_zero", [b["o"]], [c_uint(4096)], [4096, 1, 1])
        W12, off12 = self._wbuf(12, l)
        W13, off13 = self._wbuf(13, l)
        W14, off14 = self._wbuf(14, l)
        dt12 = self._t(12, l)[0]
        dt14 = self._t(14, l)[0]
        for k in range(8):
            g.encode("q4_gemv_idx", [W12, b["x"], b["gt"], b["sel"]],
                     [c_uint(512), c_uint(2048), c_uint(dt12), c_uint(k), c_uint(512)],
                     [512, 1, 1], offsets=[off12, 0, 0, 0, 0])
            g.encode("q4_gemv_idx", [W13, b["x"], b["up"], b["sel"]],
                     [c_uint(512), c_uint(2048), c_uint(dt12), c_uint(k), c_uint(512)],
                     [512, 1, 1], offsets=[off13, 0, 0, 0, 0])
            g.encode("q4_silu_mul", [b["gt"], b["up"], b["gu"]], [c_uint(512)], [512, 1, 1])
            g.encode("q4_gemv_idx", [W14, b["gu"], b["down"], b["sel"]],
                     [c_uint(2048), c_uint(512), c_uint(dt14), c_uint(k), c_uint(2048)],
                     [2048, 1, 1], offsets=[off14, 0, 0, 0, 0])
            g.encode("q4_saxpy_idx", [b["o"], b["down"], b["w"]],
                     [c_uint(2048), c_uint(k)], [2048, 1, 1])
        self._gemv(15, l, b["x"], b["gt"], 512, 2048)
        self._gemv(16, l, b["x"], b["up"], 512, 2048)
        g.encode("q4_silu_mul", [b["gt"], b["up"], b["gu"]], [c_uint(512)], [512, 1, 1])
        self._gemv(17, l, b["gu"], b["sh"], 2048, 512)
        W11, off11 = self._wbuf(11, l)
        g.encode("q4_gemv", [W11, b["x"], b["sg"]],
                 [c_uint(1), c_uint(2048), c_uint(0), c_uint(0)], [1, 1, 1],
                 offsets=[off11, 0, 0])
        g.encode("q4_vec_sigmoid", [b["sg"], b["sg"]], [c_uint(1)], [1, 1, 1])
        g.encode("q4_scale_buf", [b["sh"], b["sg"]], [c_uint(2048)], [2048, 1, 1])
        g.encode("q4_saxpy", [b["o"], b["sh"]], [c_uint(2048), c_float(1.0)], [2048, 1, 1])

    def forward(self, tok, pos, stop_layer=None, stop_stage=None, stop_stage_layer=0):
        """Encode and execute the full forward in ONE MTLCommandBuffer; return logits."""
        self.toks = [int(tok), self.toks[0], self.toks[1]]
        g, b = self.gpu, self.b
        # embed: dequant_row_iq4_nl(token_embd[tok]) -> res (4 identical streams)
        dtype, dims, fid, off = self._t(1, -1)
        src = self.f1 if fid else self.f0
        base = (192 if fid else 11006560) + off + tok * 1152
        e = qq.dequant_row(src[base:base + 1152], 20, 2048).astype(np.float32)
        g.upload(b["res"], np.tile(e, 4))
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
            self._hc_write()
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
        return np.frombuffer(g.read(b["logits"], 248320 * 4), np.float32), n


def main():
    tok = int(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else 9707
    host = Qwen4Metal()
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
