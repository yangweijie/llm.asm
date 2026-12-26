#!/usr/bin/env python3
"""S3: Pack-of-Pups Engram lookup-table gather and the PLE row path.

The PLE embedding of layer 1 is not a dense tensor: it is 128 ternary lookup
shards (`lookup/NNN.tern`) addressed by an ngram hash, so a token needs 16 rows
of 128 values gathered from 16 (usually different) shards.  This module is the
row-gather half of S3; the GPU kernel is `kernels_pups_ple.msl:pp_ple_emb_row`.

Layout facts, all re-read from the pack in `EngramTable.__init__` and asserted
against PUPS_PACKED_SPEC.md §1.3 / §5.3:

  lookup_shape = [1250028, 128]          -> 160,003,584 logical rows = 128 shards
  per shard: codes  (1250028*128+4)//5 = 32,000,717 B, 5 base-3 digits per byte,
             low digit first, packed *continuously* over the whole shard (a row
             is NOT byte aligned: row r starts at digit (r*128) % 5 of byte
             r*128//5, so a row's code span is 26 or 27 bytes)
             scales 1250028*2 = 2,500,056 B of f16, one per row
             file   32,000,717 + 2,500,056 = 34,500,773 B
  the scale region starts at byte 32,000,717, which is ODD (32,000,717 % 16384 =
  2765), so it can never be re-typed as `half*`: every scale is rebuilt from
  two bytes (spec §1.2 "不能直接把 mmap 区 zero-copy 重解释为 half*").
  zero-copy budget per shard: buf_len = align_up(34,500,773, 16384) = 34,504,704.

Row id -> location: `locate(r)` = (r // 1250028, r % 1250028); the global row id
comes from the ngram hash (`ple_rows`, the same formula as
`qwen4_host.py:610-630` with the pack's own `layer_multipliers`,
`ngram_heads_offsets`, `ngram_heads_vocab_sizes`).

Value semantics: a row is trit * scale with trit in {-1,0,+1}, exact in float32
(the reference decoder `pups_pack.Pack.decode_lookup` then rounds to bf16, so
bit-level equality with it is checked on bf16 patterns - `to_bf16_bits`).

Usage:
    from pups_engram import EngramTable, EngramHash
    t = EngramTable()                      # LRU of at most 30 hot shards
    h = EngramHash.from_pack()
    h.emb([9707, 220, 13], t)              # (16, 128) float32 PLE rows
"""
from __future__ import annotations

import json
import mmap
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

DEFAULT = Path("/Volumes/data/.lmstudio/models/LoyalAI/Pack-of-Pups")


def align_up(n: int, a: int) -> int:
    return -(-n // a) * a


# lookup geometry (pack.json: lookup_shape, and the 128-entry lookup map)
ROWS = 1_250_028
WIDTH = 128
SHARDS = 128
VOCAB = SHARDS * ROWS                       # 160,003,584
CODES_BYTES = (ROWS * WIDTH + 4) // 5       # 32,000,717
SCALE_BYTES = ROWS * 2                      # 2,500,056
TERN_BYTES = CODES_BYTES + SCALE_BYTES      # 34,500,773
PAD_TRITS = CODES_BYTES * 5 - ROWS * WIDTH  # 1 filler trit, never read
PAGE = 16384
BUF_LEN = align_up(TERN_BYTES, PAGE)        # 34,504,704
SCALE_OFF = CODES_BYTES                     # odd byte, see module docstring
HOT_SHARDS = 30                             # spec §5.2 hot-Engram ceiling
HOT_BYTES = HOT_SHARDS * BUF_LEN            # 0.964 GiB

# PLE hash shape (config.json text_config: ngram_size 3, heads_per_ngram 8,
# ple_embed_dim 2048 = (3-1)*8*128)
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 8
PLE_ROWS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM   # 16
PLE_DIM = PLE_ROWS * WIDTH                      # 2048
M64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------
def locate(r: int) -> tuple[int, int]:
    """Global Engram row -> (shard, row inside the shard)."""
    if not 0 <= r < VOCAB:
        raise ValueError(f"Engram row {r} outside [0,{VOCAB})")
    return r // ROWS, r % ROWS


def shard_path(shard: int, folder=DEFAULT) -> Path:
    if not 0 <= shard < SHARDS:
        raise ValueError(f"shard {shard} outside [0,{SHARDS})")
    return Path(folder) / "lookup" / f"{shard:03d}.tern"


def row_code_span(row_local: int, width: int = WIDTH) -> tuple[int, int, int]:
    """(first code byte, bytes needed, digit offset inside that byte)."""
    k0 = row_local * width
    return k0 // 5, (k0 % 5 + width + 4) // 5, k0 % 5


def decode_row_bytes(raw: bytes, skip: int, width: int = WIDTH) -> np.ndarray:
    """26/27 packed bytes -> `width` trits in {-1,0,+1} as float32.

    `skip` is the digit index of the row's first element inside `raw` (k0 % 5).
    """
    b = np.frombuffer(raw, np.uint8).astype(np.int64)
    digs = np.empty((b.size, 5), np.int64)
    p = b
    for d in range(5):                      # low digit first
        digs[:, d] = p % 3
        p = p // 3
    return (digs.reshape(-1)[skip:skip + width] - 1).astype(np.float32)


def decode_scale_bytes(two: bytes) -> np.float32:
    """Two raw bytes at an odd offset -> f16 scale (never a `half*` cast)."""
    return np.frombuffer(two, "<f2")[0].astype(np.float32)


def to_bf16_bits(a) -> np.ndarray:
    """float32 -> bf16 bit patterns, round-to-nearest-even (matches torch)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def ple_rows(tokens, mult, offsets, vocab, eos, per: int = HEADS_PER_NGRAM,
             ngram_size: int = NGRAM_SIZE) -> list[int]:
    """Ngram hash -> 16 global Engram row ids for one token window.

    `tokens` is newest-first ([cur, prev, prev2]), the order `qwen4_host.py`
    keeps in `self.toks`.  Mirrors `qwen4_host.py:610-630`: the window is cut at
    a missing/negative/eos predecessor and padded with eos from there on; order
    n (2..ngram_size) uses mult[0..n-1] and head block (n-2)*per.
    """
    if not tokens or tokens[0] < 0:
        raise ValueError("need at least the current token")
    ctx = [int(tokens[0])]
    cut = False
    for s in range(1, ngram_size):
        tok = None if (cut or s >= len(tokens) or tokens[s] < 0) else int(tokens[s])
        cut = cut or tok is None or tok == eos
        ctx.append(eos if cut else tok)
    out = []
    for n in range(2, ngram_size + 1):
        mixed = (ctx[0] * int(mult[0])) & M64
        for j in range(1, n):
            mixed ^= (ctx[j] * int(mult[j])) & M64
        for gi in range(per):
            h = (n - 2) * per + gi
            out.append(mixed % int(vocab[h]) + int(offsets[h]))
    return out


# ---------------------------------------------------------------------------
# shard LRU
# ---------------------------------------------------------------------------
class EngramTable:
    """Row-addressed view of the 128 `.tern` shards with an LRU shard cache.

    Only `hot` shards (default 30, spec §5.2) are mapped at a time; the resident
    budget is therefore `hot * 34,504,704 B` (0.964 GiB at 30), independent of
    how many distinct shards the token stream touches.
    """

    def __init__(self, folder=DEFAULT, hot: int = HOT_SHARDS, madvise: bool = True):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "pack.json").read_text())
        shape = tuple(int(x) for x in meta["lookup_shape"])
        if shape != (ROWS, WIDTH):
            raise ValueError(f"lookup_shape {shape} != ({ROWS},{WIDTH})")
        if len(meta["lookup"]) != SHARDS:
            raise ValueError(f"{len(meta['lookup'])} lookup keys != {SHARDS}")
        self.n_rows, self.width = shape        # per-shard rows, row width
        self.hot = int(hot)
        self._madvise = madvise and hasattr(mmap, "madvise")
        self._cache: OrderedDict[int, mmap.mmap] = OrderedDict()
        self._files = {}
        self.hits = self.misses = self.evictions = 0

    # -- shard cache -------------------------------------------------------
    def _open(self, shard: int) -> mmap.mmap:
        p = shard_path(shard, self.folder)
        fh = p.open("rb")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._files[shard] = fh
        size = os.fstat(fh.fileno()).st_size
        if size != TERN_BYTES:
            mm.close()
            fh.close()
            self._files.pop(shard, None)
            raise ValueError(f"{p} is {size} B, expected {TERN_BYTES} B")
        if self._madvise:
            mm.madvise(mmap.MADV_RANDOM)
        return mm

    def _release(self, shard: int) -> None:
        mm = self._cache.pop(shard, None)
        if mm is not None:
            if self._madvise:
                try:
                    mm.madvise(mmap.MADV_DONTNEED)
                except (OSError, ValueError):
                    pass
            try:
                mm.close()
            except BufferError:            # a live view; let GC close it
                pass
        fh = self._files.pop(shard, None)
        if fh is not None:
            fh.close()

    def shard_mmap(self, shard: int) -> mmap.mmap:
        """Mapped shard bytes, counting as one LRU slot."""
        mm = self._cache.get(shard)
        if mm is not None:
            self._cache.move_to_end(shard)
            self.hits += 1
            return mm
        mm = self._open(shard)
        self._cache[shard] = mm
        self.misses += 1
        while len(self._cache) > self.hot:
            self._release(next(iter(self._cache)))
            self.evictions += 1
        return mm

    @property
    def resident_shards(self) -> int:
        return len(self._cache)

    @property
    def resident_bytes(self) -> int:
        return len(self._cache) * BUF_LEN

    @property
    def max_resident_bytes(self) -> int:
        return self.hot * BUF_LEN

    def close(self) -> None:
        for shard in list(self._cache):
            self._release(shard)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- rows --------------------------------------------------------------
    def row(self, r: int) -> np.ndarray:
        """One global Engram row as 128 exact float32 (trit * f16 scale)."""
        shard, row_local = locate(r)
        mm = self.shard_mmap(shard)
        b0, nb, skip = row_code_span(row_local, self.width)
        codes = decode_row_bytes(mm[b0:b0 + nb], skip, self.width)
        sbyte = SCALE_OFF + 2 * row_local
        scale = np.maximum(decode_scale_bytes(mm[sbyte:sbyte + 2]),
                           np.float32(1e-8))   # decode_lookup's clamp (no-op)
        return codes * scale

    def rows(self, rs) -> np.ndarray:
        out = np.empty((len(rs), self.width), np.float32)
        for i, r in enumerate(rs):
            out[i] = self.row(int(r))
        return out

    def shard_bytes(self, shard: int) -> bytes:
        """Raw file bytes (34,500,773 B) for a Metal upload."""
        return shard_path(shard, self.folder).read_bytes()


# ---------------------------------------------------------------------------
# ngram hash (pack metadata -> row ids)
# ---------------------------------------------------------------------------
class EngramHash:
    """The layer-1 PLE ngram hash, fed from the pack's own metadata tensors."""

    def __init__(self, mult, offsets, vocab, eos: int,
                 per: int = HEADS_PER_NGRAM, ngram_size: int = NGRAM_SIZE):
        self.mult = [int(x) for x in mult]
        self.offsets = [int(x) for x in offsets]
        self.vocab = [int(x) for x in vocab]
        self.eos = int(eos)
        self.per = int(per)
        self.ngram_size = int(ngram_size)
        if len(self.offsets) != (ngram_size - 1) * per:
            raise ValueError("offsets length != (ngram_size-1)*heads_per_ngram")
        if max(o + v for o, v in zip(self.offsets, self.vocab)) > VOCAB:
            raise ValueError("ngram vocab exceeds the 160,003,584-row space")

    @classmethod
    def from_pack(cls, folder=DEFAULT, pack=None):
        if pack is None:
            from pups_pack import Pack
            pack = Pack(folder)
        pre = "model.language_model.layers.1.ple.ple_embedding."
        mult = pack.tensor(pre + "layer_multipliers").tolist()
        off = pack.tensor(pre + "ngram_heads_offsets").tolist()
        voc = pack.tensor(pre + "ngram_heads_vocab_sizes").tolist()
        eos = 248044
        cfg_path = Path(folder) / "config.json"
        if cfg_path.exists():
            tc = json.loads(cfg_path.read_text()).get("text_config", {})
            eos = int(tc.get("eos_token_id", eos))
            if int(tc.get("ple_embed_dim", PLE_DIM)) != PLE_DIM:
                raise ValueError("ple_embed_dim != 16*128")
            if int(tc.get("heads_per_ngram", HEADS_PER_NGRAM)) != HEADS_PER_NGRAM:
                raise ValueError("heads_per_ngram != 8")
        return cls(mult, off, voc, eos)

    def rows(self, tokens) -> list[int]:
        return ple_rows(tokens, self.mult, self.offsets, self.vocab, self.eos,
                        self.per, self.ngram_size)

    def emb(self, tokens, table: EngramTable) -> np.ndarray:
        """(16, 128) float32 PLE rows for one token window (newest first)."""
        return table.rows(self.rows(tokens))

    def flat(self, tokens, table: EngramTable) -> np.ndarray:
        """(2048,) float32, the `ple_emb` buffer layout of qwen4_host.py:627-629."""
        return self.emb(tokens, table).reshape(-1)
