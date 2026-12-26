#!/usr/bin/env python3
"""GGML IQ quants (numpy reference) for the qwen4exp arm64 port.

Ported from llama.cpp ggml-quants.c (MIT):
  dequantize_row_iq1_s, dequantize_row_iq1_m, dequantize_row_iq2_xxs,
  dequantize_row_iq2_xs, dequantize_row_iq4_nl
plus BF16 -> float32. Block geometry:
  IQ1_S   50 B / 256: d f16, qs[32], qh[8] u16
  IQ1_M   56 B / 256: qs[32], qh[16], scales[8]
  IQ2_XXS 66 B / 256: d f16, qs[16] u16
  IQ2_XS  74 B / 256: d f16, qs[32] u16, scales[8]
  IQ4_NL  18 B / 32 : d f16, qs[16]
"""
import numpy as np

from qwen4_tables import iq1s_grid, iq2xxs_grid, iq2xs_grid, kmask_iq2xs, ksigns_iq2xs, kvalues_iq4nl

IQ1S_DELTA = 0.125
IQ4NL_VALUES = np.frombuffer(kvalues_iq4nl, dtype=np.int8).astype(np.float32)   # [16]
_IQ2_KMASK = np.frombuffer(kmask_iq2xs, dtype=np.uint8)                          # [8]
_IQ2_KSIGNS = np.frombuffer(ksigns_iq2xs, dtype=np.uint8)                        # [128]


def _grid(raw):
    return np.frombuffer(raw, dtype="<u8").view(np.uint8).reshape(-1, 8)


IQ2XXS_GRID_U8 = _grid(iq2xxs_grid)                      # [256, 8] uint8
IQ2XS_GRID_U8 = _grid(iq2xs_grid)                        # [512, 8] uint8
IQ1S_GRID_I8 = np.frombuffer(iq1s_grid, dtype="<u8").view(np.int8).reshape(-1, 8)  # [2048, 8] int8


def _signs(idx):
    """ksigns_iq2xs[idx] as float ±1 [..., 8]."""
    s = _IQ2_KSIGNS[idx][..., None]                      # [..., 1]
    neg = (s & _IQ2_KMASK) != 0
    return np.where(neg, -1.0, 1.0).astype(np.float32)


def deq_iq2_xxs(raw, nblocks):
    """raw: (nblocks, 66) uint8 -> float32 (nblocks * 256)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 66)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(nblocks)   # [nb]
    qs = b[:, 2:66].copy().view("<u4").reshape(nblocks, 8, 2)
    a0, a1 = qs[:, :, 0], qs[:, :, 1]                        # [nb, 8]
    l = np.arange(4)
    idx = ((a0[:, :, None] >> (8 * l)) & 0xFF).astype(np.int64)      # [nb, 8, 4]
    sgn = _signs(((a1[:, :, None] >> (7 * l)) & 127).astype(np.int64))  # [nb, 8, 4, 8]
    db = d[:, None] * (0.5 + (a1 >> 28).astype(np.float32)) * 0.25   # [nb, 8]
    y = db[:, :, None, None] * IQ2XXS_GRID_U8[idx].astype(np.float32) * sgn
    return y.reshape(nblocks * 256)


def deq_iq2_xs(raw, nblocks):
    """raw: (nblocks, 74) uint8 -> float32 (nblocks * 256)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 74)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(nblocks)
    qs = b[:, 2:66].copy().view("<u2").reshape(nblocks, 8, 4)        # [nb, 8, 4]
    sc = b[:, 66:74].astype(np.uint8)                                # [nb, 8]
    db0 = d[:, None] * (0.5 + (sc & 0xF).astype(np.float32)) * 0.25
    db1 = d[:, None] * (0.5 + (sc >> 4).astype(np.float32)) * 0.25
    idx = (qs & 511).astype(np.int64)
    sgn = _signs((qs >> 9).astype(np.int64))                         # [nb, 8, 4, 8]
    db = np.stack([db0, db0, db1, db1], axis=2)                      # [nb, 8, 4]: l//2
    y = db[:, :, :, None] * IQ2XS_GRID_U8[idx].astype(np.float32) * sgn
    return y.reshape(nblocks * 256)


def deq_iq1_s(raw, nblocks):
    """raw: (nblocks, 50) uint8 -> float32 (nblocks * 256)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 50)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(nblocks)
    qs = b[:, 2:34]                                                  # [nb, 32]
    qh = b[:, 34:50].copy().view("<u2")                              # [nb, 8]
    l = np.arange(4)
    ib = np.arange(8)
    dl = d[:, None] * (2.0 * ((qh >> 12) & 7).astype(np.float32) + 1.0)   # [nb, 8]
    delta = np.where((qh & 0x8000) != 0, -IQ1S_DELTA, IQ1S_DELTA).astype(np.float32)
    idx = qs.reshape(nblocks, 8, 4).astype(np.int64) | ((((qh[:, :, None] >> (3 * l)) & 7).astype(np.int64)) << 8)
    g = IQ1S_GRID_I8[idx].astype(np.float32)                         # [nb, 8, 4, 8]
    y = dl[:, :, None, None] * (g + delta[:, :, None, None])
    return y.reshape(nblocks * 256)


def deq_iq1_m(raw, nblocks):
    """raw: (nblocks, 56) uint8 -> float32 (nblocks * 256)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 56)
    qs = b[:, 0:32].reshape(nblocks, 8, 4)                           # [nb, 8, 4]
    qh = b[:, 32:48].reshape(nblocks, 8, 2)                          # [nb, 8, 2]
    sc = b[:, 48:56].copy().view("<u2")                              # [nb, 4]
    scale_u16 = (sc[:, 0] >> 12) | ((sc[:, 1] >> 8) & 0x00F0) | ((sc[:, 2] >> 4) & 0x0F00) | (sc[:, 3] & 0xF000)
    d = scale_u16.astype("<u2").view("<f2").astype(np.float32)       # [nb]
    ib = np.arange(8)
    pair, half = ib // 2, ib % 2
    dl1 = d[:, None] * (2.0 * ((sc[:, pair] >> (6 * half)) & 7).astype(np.float32) + 1.0)
    dl2 = d[:, None] * (2.0 * ((sc[:, pair] >> (6 * half + 3)) & 7).astype(np.float32) + 1.0)
    h0 = qh[:, :, 0].astype(np.uint32)
    h1 = qh[:, :, 1].astype(np.uint32)
    q = qs.astype(np.uint32)
    idx = np.stack([
        q[:, :, 0] | ((h0 << 8) & 0x700),
        q[:, :, 1] | ((h0 << 4) & 0x700),
        q[:, :, 2] | ((h1 << 8) & 0x700),
        q[:, :, 3] | ((h1 << 4) & 0x700),
    ], axis=2).astype(np.int64)                                      # [nb, 8, 4]
    delta = np.stack([
        np.where((qh[:, :, 0] & 0x08) != 0, -IQ1S_DELTA, IQ1S_DELTA),
        np.where((qh[:, :, 0] & 0x80) != 0, -IQ1S_DELTA, IQ1S_DELTA),
        np.where((qh[:, :, 1] & 0x08) != 0, -IQ1S_DELTA, IQ1S_DELTA),
        np.where((qh[:, :, 1] & 0x80) != 0, -IQ1S_DELTA, IQ1S_DELTA),
    ], axis=2).astype(np.float32)                                    # [nb, 8, 4]
    g = IQ1S_GRID_I8[idx].astype(np.float32)
    dl = np.stack([dl1, dl1, dl2, dl2], axis=2)                      # [nb, 8, 4]
    y = dl[:, :, :, None] * (g + delta[:, :, :, None])
    return y.reshape(nblocks * 256)


def deq_iq4_nl(raw, nblocks):
    """raw: (nblocks, 18) uint8 -> float32 (nblocks * 32)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 18)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(nblocks)
    q = b[:, 2:18]
    idx = np.concatenate([q & 0xF, q >> 4], axis=1).astype(np.int64)
    return (IQ4NL_VALUES[idx] * d[:, None]).reshape(nblocks * 32)


def deq_bf16(raw):
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (u << 16).view(np.float32)


def deq_f16(raw):
    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


def deq_f32(raw):
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


BLOCK_BYTES = {0: 4, 1: 2, 30: 2, 19: 50, 29: 56, 16: 66, 17: 74, 20: 18}
BLOCK_VALS = {0: 1, 1: 1, 30: 1, 19: 256, 29: 256, 16: 256, 17: 256, 20: 32}
DECODERS = {19: deq_iq1_s, 29: deq_iq1_m, 16: deq_iq2_xxs, 17: deq_iq2_xs, 20: deq_iq4_nl}


def dequant_row(raw, dtype, ncols):
    """Decode one row (ncols values) of a GGML block type to float32."""
    if dtype == 0:
        return deq_f32(raw[: 4 * ncols])
    if dtype == 1:
        return deq_f16(raw[: 2 * ncols])
    if dtype == 30:
        return deq_bf16(raw[: 2 * ncols])
    vals = BLOCK_VALS[dtype]
    nb = ncols // vals
    return DECODERS[dtype](raw[: nb * BLOCK_BYTES[dtype]], nb)


if __name__ == "__main__":
    # self-test: block geometry and value ranges
    import os
    import struct
    rs = np.random.default_rng(1)
    for name, fn, bsz, nb in (("IQ1_S", deq_iq1_s, 50, 3), ("IQ1_M", deq_iq1_m, 56, 3),
                              ("IQ2_XXS", deq_iq2_xxs, 66, 3), ("IQ2_XS", deq_iq2_xs, 74, 3),
                              ("IQ4_NL", deq_iq4_nl, 18, 24)):
        raw = bytearray()
        for i in range(nb):
            body = rs.integers(0, 256, bsz, dtype=np.uint8).tobytes()
            if name in ("IQ1_S", "IQ2_XXS", "IQ2_XS"):
                raw += struct.pack("<e", 0.01) + body[2:]
            elif name == "IQ4_NL":
                raw += struct.pack("<e", 0.01) + body[2:]
            else:
                raw += body
        y = fn(bytes(raw), nb)
        assert y.size == nb * (32 if name == "IQ4_NL" else 256), (name, y.size)
        assert np.isfinite(y).all(), name
        print(f"{name}: ok, absmax {np.abs(y).max():.4f}")
    print("PASS qwen4_quants self-test")


# ---- GGML K-quants and IQ4_XS (block decoders, float32) --------------------
def _f16_col(raw, a):
    return raw[:, a:a + 2].copy().view("<f2").astype(np.float32)[:, 0]


def _kscales(raw):
    sc = raw[:, 4:16].astype(np.int32)
    s = np.zeros((raw.shape[0], 8), np.int32)
    m = np.zeros((raw.shape[0], 8), np.int32)
    s[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 15) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return s, m


def deq_q8_0(raw, nblocks):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 34)
    d = _f16_col(b, 0)
    q = b[:, 2:34].copy().view(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(nblocks * 32)


def deq_q4_k(raw, nblocks):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 144)
    d, dmin = _f16_col(b, 0), _f16_col(b, 2)
    s, m = _kscales(b)
    qs = b[:, 16:144].reshape(nblocks, 4, 32).astype(np.int32)
    q = np.empty((nblocks, 8, 32), np.int32)
    q[:, 0::2] = qs & 15
    q[:, 1::2] = qs >> 4
    v = d[:, None, None] * s[:, :, None].astype(np.float32) * q - dmin[:, None, None] * m[:, :, None].astype(np.float32)
    return v.reshape(nblocks * 256)


def deq_q5_k(raw, nblocks):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 176)
    d, dmin = _f16_col(b, 0), _f16_col(b, 2)
    s, m = _kscales(b)
    qh = b[:, 16:48].astype(np.int32)
    qs = b[:, 48:176].reshape(nblocks, 4, 32).astype(np.int32)
    q = np.empty((nblocks, 8, 32), np.int32)
    for c in range(4):
        q[:, 2 * c] = (qs[:, c] & 15) | (((qh >> (2 * c)) & 1) << 4)
        q[:, 2 * c + 1] = (qs[:, c] >> 4) | (((qh >> (2 * c + 1)) & 1) << 4)
    v = d[:, None, None] * s[:, :, None].astype(np.float32) * q - dmin[:, None, None] * m[:, :, None].astype(np.float32)
    return v.reshape(nblocks * 256)


def deq_q6_k(raw, nblocks):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 210)
    ql = b[:, 0:128].astype(np.int32)
    qh = b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = _f16_col(b, 208)
    q = np.empty((nblocks, 256), np.int32)
    for n in range(2):
        L = ql[:, 64 * n:64 * n + 64]
        H = qh[:, 32 * n:32 * n + 32]
        y = 128 * n
        q[:, y + 0:y + 32] = (L[:, 0:32] & 15) | ((H & 3) << 4)
        q[:, y + 32:y + 64] = (L[:, 32:64] & 15) | (((H >> 2) & 3) << 4)
        q[:, y + 64:y + 96] = (L[:, 0:32] >> 4) | (((H >> 4) & 3) << 4)
        q[:, y + 96:y + 128] = (L[:, 32:64] >> 4) | (((H >> 6) & 3) << 4)
    scale = np.repeat(sc, 16, axis=1)
    return (d[:, None] * scale * (q - 32)).reshape(nblocks * 256)


def deq_iq4_xs(raw, nblocks):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 136)
    d = _f16_col(b, 0)
    sh = b[:, 2:4].copy().view("<u2").astype(np.int32)[:, 0]
    sl = b[:, 4:8].astype(np.int32)
    ib = np.arange(8)
    ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 15) | (((sh[:, None] >> (2 * ib)) & 3) << 4)
    qs = b[:, 8:136].reshape(nblocks, 8, 16).astype(np.int32)
    q = np.concatenate([qs & 15, qs >> 4], axis=2)
    v = (d[:, None] * (ls - 32).astype(np.float32))[:, :, None] * IQ4NL_VALUES[q]
    return v.reshape(nblocks * 256)


# --- Prism / Bonsai ternary family (llama.cpp-PrismML) -------------------------------
# Reference: ggml/src/ggml-common.h:190-246 (block structs), ggml/src/ggml-quants.c
# (dequantize_row_pq1_0 :2256, dequantize_row_pq2_0 :537, dequantize_row_ptq1_0 :2376).


def deq_pq1_0(raw, nblocks):
    """raw: (nblocks, 10) uint8 -> float32 (nblocks * 64). Sign bits, LSB first."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 10)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(nblocks, 1)
    bits = np.unpackbits(b[:, 2:10], axis=1, bitorder="little").astype(np.float32)
    return ((bits * 2.0 - 1.0) * d).reshape(nblocks * 64)     # bit ? +d : -d


def deq_pq2_0(raw, nblocks):
    """raw: (nblocks, 34) uint8 -> float32 (nblocks * 128). 2-bit code -> (q-1)*d."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 34)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(nblocks, 1)
    qs = b[:, 2:34].astype(np.uint16).reshape(nblocks, 32, 1)
    q = np.concatenate([(qs >> (2 * k)) & 3 for k in range(4)], axis=2).reshape(nblocks, 128)
    return ((q.astype(np.float32) - 1.0) * d).reshape(nblocks * 128)


def deq_ptq1_0(raw, nblocks):
    """raw: (nblocks, 28) uint8 -> float32 (nblocks * 128). Base-3 trits -> (xi-1)*d.

    Layout (ggml/src/ggml-quants.c:2376, element order per
    ggml/src/ggml-cpu/arch/x86/quants.c:643-647): qs[0:16] -> index 16*nn+m,
    qs[16:24] -> 80+8*nn+m, qh -> 120+2*nn+h, with nn the trit position in 0..4 / 0..3.
    """
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, 28)
    d = b[:, 26:28].copy().view("<f2").astype(np.float32).reshape(nblocks, 1)
    qs = b[:, 0:24].astype(np.uint16)
    qh = b[:, 24:26].astype(np.uint16)
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)

    def trit(vals, n):
        q = (vals * pow3[n]) & 0xFF                       # uint8 wrap, as in the C
        return ((q * 3) >> 8).astype(np.float32)          # xi in {0,1,2}

    out = np.empty((nblocks, 128), np.float32)
    for n in range(5):
        out[:, n * 16:(n + 1) * 16] = trit(qs[:, 0:16], n)
        out[:, 80 + n * 8:88 + n * 8] = trit(qs[:, 16:24], n)
    for n in range(4):
        out[:, 120 + n * 2:122 + n * 2] = trit(qh, n)
    return ((out - 1.0) * d).reshape(nblocks * 128)


BLOCK_BYTES.update({8: 34, 12: 144, 13: 176, 14: 210, 23: 136})
BLOCK_VALS.update({8: 32, 12: 256, 13: 256, 14: 256, 23: 256})
DECODERS.update({8: deq_q8_0, 12: deq_q4_k, 13: deq_q5_k, 14: deq_q6_k, 23: deq_iq4_xs})
# Prism / Bonsai ternary family: PQ1_0 = 144 (10B/64), PQ2_0 = 142 (34B/128),
# PTQ1_0 = 143 (28B/128). See ggml/include/ggml.h:435-438 in llama.cpp-PrismML.
BLOCK_BYTES.update({144: 10, 142: 34, 143: 28})
BLOCK_VALS.update({144: 64, 142: 128, 143: 128})
DECODERS.update({144: deq_pq1_0, 142: deq_pq2_0, 143: deq_ptq1_0})


def dequant_rows(raw, dtype, nrows, ncols):
    """Decode nrows rows (nrows*ncols values) of a GGML block type to float32."""
    if dtype in (0, 1, 30):
        n = nrows * ncols
        if dtype == 0:
            return np.frombuffer(raw[:4 * n], dtype="<f4").astype(np.float32)
        if dtype == 1:
            return np.frombuffer(raw[:2 * n], dtype="<f2").astype(np.float32)
        return deq_bf16(raw[:2 * n])
    vals = BLOCK_VALS[dtype]
    nb = nrows * ncols // vals
    return DECODERS[dtype](raw[: nb * BLOCK_BYTES[dtype]], nb)
