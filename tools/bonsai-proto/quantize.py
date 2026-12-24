#!/usr/bin/env python3
"""numpy quantizers for the Prism/Bonsai ternary formats.

Mirrors llama.cpp-PrismML's reference quantizers so a fixture can be produced
without the upstream build:

  quantize_row_pq1_0_ref  (ggml/src/ggml-quants.c:2235-2254)
  quantize_row_pq2_0_ref  (ggml/src/ggml-quants.c:113-145)
  quantize_row_ptq1_0_ref (ggml/src/ggml-quants.c:2326-2374)

Byte-exactness against the reference C is checked by check_quantize.py. Two
details decide it: lroundf is round-half-away-from-zero (not half-even), and
PTQ1_0 packs five base-3 trits per byte with a ceiling division by 243.

Formats (ggml/src/ggml-common.h:190-246):
  PQ1_0  144  10 B / 64   sign bits, LSB first, one fp16 scale
  PQ2_0  142  34 B / 128  2-bit codes {0,1,2,3} -> {-1,0,+1,+2}*d
  PTQ1_0 143  28 B / 128  qs[24] (5 trits/byte) + qh[2] (4 trits/byte) + d
"""
import numpy as np

QK = {144: 64, 142: 128, 143: 128}
BB = {144: 10, 142: 34, 143: 28}


def _round_half_away(v):
    """lroundf: round to nearest, ties away from zero."""
    return np.floor(np.abs(v) + 0.5) * np.sign(v)


def _fp16(d):
    return np.float16(d)


def quantize_pq1_0(x, K):
    """x: (nb*64,) float32 -> bytes of nb blocks."""
    x = np.asarray(x, np.float32).reshape(-1, 64)
    d = _fp16(np.abs(x).sum(axis=1) / 64.0)
    bits = (x >= 0.0).astype(np.uint8)                       # LSB first per byte
    packed = np.packbits(bits, axis=1, bitorder="little")     # (nb, 8)
    out = np.empty((x.shape[0], 10), np.uint8)
    out[:, 0:2] = np.frombuffer(d.tobytes(), np.uint8).reshape(-1, 2)
    out[:, 2:10] = packed
    return out.reshape(-1).tobytes()


def quantize_pq2_0(x, K):
    """x: (nb*128,) float32 -> bytes of nb blocks."""
    x = np.asarray(x, np.float32).reshape(-1, 128)
    amax = np.abs(x).max(axis=1)
    d = amax.astype(np.float32)
    with np.errstate(divide="ignore"):
        id_ = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1.0), np.float32(0.0))
    q = _round_half_away(x * id_[:, None]).astype(np.int32) + 1
    q = np.clip(q, 0, 3).astype(np.uint8)                     # (nb, 128)
    qs = (q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 34), np.uint8)
    out[:, 0:2] = np.frombuffer(_fp16(d).tobytes(), np.uint8).reshape(-1, 2)
    out[:, 2:34] = qs
    return out.reshape(-1).tobytes()


def _trit_byte(trits):
    """trits: (..., 5) in {0,1,2} -> packed byte via ceil(q*256/243)."""
    q = np.zeros(trits.shape[:-1], np.int32)
    for n in range(trits.shape[-1]):
        q = q * 3 + trits[..., n]
    return ((q * 256 + 242) // 243).astype(np.uint8)


def quantize_ptq1_0(x, K):
    """x: (nb*128,) float32 -> bytes of nb blocks (qs[24], qh[2], d)."""
    x = np.asarray(x, np.float32).reshape(-1, 128)
    nb = x.shape[0]
    amax = np.abs(x).max(axis=1)
    d = amax.astype(np.float32)
    with np.errstate(divide="ignore"):
        id_ = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1.0), np.float32(0.0))
    tr = np.clip(_round_half_away(x * id_[:, None]).astype(np.int32) + 1, 0, 2).astype(np.uint8)

    out = np.empty((nb, 28), np.uint8)
    # stage 1: bytes 0..15, source order m + 16*n (five trits per byte)
    q5 = np.zeros((nb, 16), np.int32)
    for n in range(5):
        q5 = q5 * 3 + tr[:, 16 * n:16 * n + 16]
    out[:, 0:16] = ((q5 * 256 + 242) // 243).astype(np.uint8)
    # stage 2: bytes 16..23, source order 80 + m + 8*n
    q8 = np.zeros((nb, 8), np.int32)
    for n in range(5):
        q8 = q8 * 3 + tr[:, 80 + 8 * n:88 + 8 * n]
    out[:, 16:24] = ((q8 * 256 + 242) // 243).astype(np.uint8)
    # qh: four trits then a *3 shift (most significant trit), ceil(q*256/243)
    for h in range(2):
        q = np.zeros(nb, np.int32)
        for m in range(4):
            q = q * 3 + tr[:, 120 + h + 2 * m]
        q = q * 3
        out[:, 24 + h] = ((q * 256 + 242) // 243).astype(np.uint8)
    out[:, 26:28] = np.frombuffer(_fp16(d).tobytes(), np.uint8).reshape(-1, 2)
    return out.reshape(-1).tobytes()


QUANTIZERS = {144: quantize_pq1_0, 142: quantize_pq2_0, 143: quantize_ptq1_0}
