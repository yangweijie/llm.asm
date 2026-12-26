#!/usr/bin/env python3
"""Read Pack-of-Pups directly from its packed files, without unpack.py.

No 112 GB bf16 output is ever written: tensors are decoded on demand from the
11 safetensors + 128 lookup/*.tern files, optionally for a row range only.

Layout (verified against pack.json and every safetensors header):
  data_start = 8 + u64 header length; absolute byte = data_start + data_offsets[0]
  4 storage classes: native (small.safetensors), 8-bit (.q U8 / .s F16 pairs),
  expert ternary (.shape I64 / .scale F16 / .trits U8 + .ratio U8 across 4 shards),
  lookup (128 x lookup/NNN.tern = 5-base-3 codes + f16 row scales).
"""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import numpy as np
import torch

DEFAULT = Path("/Volumes/data/.lmstudio/models/LoyalAI/Pack-of-Pups")


def _header(f) -> dict:
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n))


class Pack:
    """Packed-model index plus on-demand decoders (torch, float32 math)."""

    def __init__(self, folder=DEFAULT, device="cpu"):
        self.folder = Path(folder)
        self.device = device
        self.meta = json.loads((self.folder / "pack.json").read_text())
        self.weight_map = self.meta["weight_map"]
        self.shapes = self.meta["shapes"]
        self.expert_shapes = self.meta["expert_shapes"]
        self.lookup = self.meta["lookup"]
        self.lookup_shape = self.meta["lookup_shape"]
        self.levels = torch.tensor(self.meta["levels"], dtype=torch.float32)
        self.signs = {int(n): torch.tensor(s, dtype=torch.float32)
                      for n, s in self.meta["signs"].items()}
        # Sylvester Hadamard, normalised (unpack.py:62-65)
        h = torch.ones((1, 1), dtype=torch.float64)
        for _ in range(9):
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        self.rotation = (h / 512 ** 0.5).float()

        self._files = {}          # name -> (mmap, data_start)
        self._where = {}          # physical tensor key -> [(file, abs_off, dtype, shape)]
        self._open()

    # -- file access -------------------------------------------------------
    def _open(self):
        for name in self.meta["files"]:
            p = self.folder / name
            with p.open("rb") as f:
                hdr = _header(f)
            fh = p.open("rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            start = 8 + struct.unpack_from("<Q", mm, 0)[0]
            self._files[name] = (mm, start)
            for key, info in hdr.items():
                if key == "__metadata__":
                    continue
                self._where.setdefault(key, []).append(
                    (mm, start + info["data_offsets"][0], info["dtype"], tuple(info["shape"])))
        for i in range(128):
            name = f"lookup/{i:03d}.tern"
            p = self.folder / name
            fh = p.open("rb")
            self._files[name] = (mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ), 0)

    def raw(self, key):
        """Physical tensors may repeat across shards: return the list."""
        return self._where[key]

    def read(self, key, index=0):
        mm, off, dtype, shape = self._where[key][index]
        npdt = {"U8": np.uint8, "F16": np.float16, "BF16": None, "I64": np.int64}[dtype]
        n = int(np.prod(shape))
        if dtype == "BF16":
            buf = np.frombuffer(mm, dtype=np.uint16, count=n, offset=off)
            return torch.from_numpy(buf.copy()).view(torch.bfloat16).reshape(shape)
        arr = np.frombuffer(mm, dtype=npdt, count=n, offset=off).copy()
        return torch.from_numpy(arr).reshape(shape)

    # -- decoders ----------------------------------------------------------
    @staticmethod
    def ternary(packed: torch.Tensor, count: int) -> torch.Tensor:
        """Five base-3 digits per byte, lowest first; result in {-1,0,+1}."""
        p = packed.reshape(-1).to(torch.int64)
        digits = []
        for _ in range(5):
            digits.append((p % 3).to(torch.int8))
            p = p // 3
        return torch.stack(digits, -1).flatten()[:count] - 1

    def decode_8bit(self, key):
        q = self.read(key + ".q")          # U8, one byte per weight
        s = self.read(key + ".s").float()  # F16, one scale per 128 weights
        vals = (q.float().view(s.numel(), -1) - 127) * s.view(-1, 1)
        return vals.view(self.shapes[key]).to(torch.bfloat16)

    def decode_lookup(self, key):
        rows, width = self.lookup_shape
        size = (rows * width + 4) // 5
        mm = self._files[self.lookup[key]][0]
        codes = self.ternary(torch.from_numpy(np.frombuffer(mm, np.uint8, size).copy()), rows * width)
        scale = torch.from_numpy(np.frombuffer(mm, np.uint16, rows, offset=size).copy()).view(torch.float16)
        return (codes.view(rows, width).float() * scale.float().clamp_min(1e-8).view(-1, 1)).bfloat16()

    def decode_expert_rows(self, key, row0=0, nrows=None):
        """Decode rows [row0, row0+nrows) of an expert tensor (o rows, n cols)."""
        shape = self.expert_shapes[key]
        o_total, n = int(np.prod(shape[:-1])), shape[-1]
        nrows = o_total - row0 if nrows is None else min(nrows, o_total - row0)
        out = torch.empty((nrows, n), dtype=torch.bfloat16)
        at_total = 0
        for i, ((mm_t, off_t, _, _), (mm_r, off_r, _, _)) in enumerate(zip(
                self._where[key + ".trits"], self._where[key + ".ratio"])):
            o, nn = self.read(key + ".shape").tolist()
            assert nn == n
            trits_all = self.ternary(torch.from_numpy(
                np.frombuffer(mm_t, np.uint8, (o * n + 4) // 5, offset=off_t).copy()), o * n).view(-1, 4)
            scale = self.read(key + ".scale", index=i).float().reshape(-1, 1)
            codes = torch.from_numpy(np.frombuffer(mm_r, np.uint8, o * n // 16, offset=off_r).copy())
            codes = torch.stack([(codes >> (2 * i)) & 3 for i in range(4)], -1).flatten().long()
            used = (trits_all != 0).sum(1, dtype=torch.int32).float().clamp_min_(1).sqrt()
            steps = (1 + self.levels[codes] / used).clamp_(0.125, 2.0)
            lo = max(row0 - at_total, 0)
            hi = min(row0 + nrows - at_total, o)
            if lo < hi:
                t = trits_all[lo * n // 4:hi * n // 4]
                w = t.float() * (scale * steps.view(-1, 64))[lo * n // 256:hi * n // 256].reshape(-1, 1)
                w = (w.view(-1, n) * self.signs[n]).view(-1, 512) @ self.rotation
                out[at_total + lo - row0:at_total + hi - row0] = w.view(-1, n).bfloat16()
            at_total += o
        return out

    def decode_native(self, key):
        return self.read(key)

    def tensor(self, key, row0=0, nrows=None):
        if key in self.lookup:
            return self.decode_lookup(key)
        if key in self.expert_shapes:
            return self.decode_expert_rows(key, row0, nrows)
        if key in self._where:
            return self.decode_native(key)
        return self.decode_8bit(key)
