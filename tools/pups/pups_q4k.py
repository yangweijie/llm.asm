#!/usr/bin/env python3
"""Q4_K (dtype 12) quantizer + decoder for the pups dense roles.

The pack stores its dense roles as 8-bit Q8_128 (`[u16 d][128 codes]`, 34 B per
32 values after `pups_dense.stage_role` widens the scale).  Re-quantizing those
to Q4_K halves the per-token bytes -- the dense part is 1808 MiB of the 2.48 GiB
ledger -- and the engine already has Q4_K kernels (`q4_gemv_split` /
`q4_gemv2_split`, `kernels_qwen4.msl`), because the q4idx checkpoint stores
several of the same roles as Q4_K.

Block layout, read off the Metal decoder (`kernels_qwen4.msl:1536-1560`, the
`case 12:` arm of `q4_dot_block`), 144 B per 256 values:

    [0:2]   d     f16          super-block scale
    [2:4]   dmin  f16          super-block min scale
    [4:16]  sc[12]             8 sub-block scales and 8 sub-block mins, 6 bits each
    [16:144] qs[128]           8 sub-blocks of 32 nibbles, pairs of sub-blocks
                               sharing 32 bytes (even sub-block low nibble, odd high)

    s[j] = sc[j] & 63                      (j < 4)
    s[j+4] = (sc[8+j] & 15) | ((sc[j] >> 6) << 4)
    m[j] = sc[4+j] & 63                    (j < 4)
    m[j+4] = (sc[8+j] >> 4) | ((sc[4+j] >> 6) << 4)
    y[j][k] = d * s[j] * q[j][k] - dmin * m[j]

That is the standard ggml Q4_K semantics: the sub-block minimum is `-dmin*m[j]`,
so a sub-block whose values are all positive gets `m[j] = 0`.

Quantizer: per 256-value block, take each 32-value sub-block's min and max,
encode the minimum as a 6-bit `m[j]` against a shared `dmin` and the step as a
6-bit `s[j]` against a shared `d`.  Both super-scales are rounded to f16 *before*
the codes are computed, so the codes are consistent with what the kernel decodes
(otherwise every block carries a systematic bias).
"""
from __future__ import annotations

import numpy as np

QK_K = 256
BLOCK = 144
QS_OFS = 16


def _f16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def quantize(data: np.ndarray, rows: int | None = None, K: int | None = None) -> np.ndarray:
    """F32 [rows, K] -> Q4_K bytes [rows, K//256*144] (uint8, C-contiguous)."""
    x = np.ascontiguousarray(data, dtype=np.float32)
    if rows is None:
        rows = x.shape[0]
    if K is None:
        K = int(np.prod(x.shape[1:]))
    if K % QK_K:
        raise ValueError(f"K={K} is not a multiple of {QK_K}")
    x = x.reshape(rows, K)
    nb = K // QK_K
    v = x.reshape(rows, nb, 8, 32)                       # [rows, block, sub, 32]

    mn = v.min(axis=3)                                   # [rows, nb, 8]
    mx = v.max(axis=3)
    out = np.zeros((rows, nb, BLOCK), dtype=np.uint8)

    # --- 6-bit sub-block mins against a shared dmin -------------------------
    neg = np.maximum(-mn, 0.0)                           # sub-block minimum offset
    dmin_f = neg.max(axis=2, keepdims=True) / 63.0
    dmin = _f16(dmin_f)
    dmin_safe = np.where(dmin > 0, dmin, np.float32(1.0))
    m = np.where(dmin > 0, np.rint(neg / dmin_safe), np.float32(0.0))
    m = np.clip(m, 0.0, 63.0)
    base = -dmin * m                                     # decoded sub-block minimum

    # --- 6-bit steps against a shared d ------------------------------------
    step = (mx - base) / 15.0
    step = np.maximum(step, 0.0)
    d_f = step.max(axis=2, keepdims=True) / 63.0
    d = _f16(d_f)
    d_safe = np.where(d > 0, d, np.float32(1.0))
    s = np.where(d > 0, np.rint(step / d_safe), np.float32(0.0))
    s = np.clip(s, 0.0, 63.0)

    scale = d * s                                        # [rows, nb, 8] decoded step
    scale_safe = np.where(scale > 0, scale, np.float32(1.0))
    live = (scale > 0)[..., None]
    q = np.where(live, np.rint((v - base[..., None]) / scale_safe[..., None]), 0.0)
    q = np.clip(q, 0.0, 15.0).astype(np.uint8)           # [rows, nb, 8, 32]

    # --- pack ---------------------------------------------------------------
    out[:, :, 0:2] = d.astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:4] = dmin.astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    s_i = s.astype(np.uint8)
    m_i = m.astype(np.uint8)
    for j in range(4):
        out[:, :, 4 + j] = (s_i[:, :, j] & 63) | ((s_i[:, :, j + 4] >> 4) << 6)
        out[:, :, 8 + j] = (m_i[:, :, j] & 63) | ((m_i[:, :, j + 4] >> 4) << 6)
        out[:, :, 12 + j] = (s_i[:, :, j + 4] & 15) | ((m_i[:, :, j + 4] & 15) << 4)
    for c in range(4):                                   # sub-block pair (2c, 2c+1)
        lo = q[:, :, 2 * c, :]
        hi = q[:, :, 2 * c + 1, :]
        out[:, :, QS_OFS + 32 * c:QS_OFS + 32 * (c + 1)] = lo | (hi << 4)
    return out.reshape(rows, nb * BLOCK)


def decode(blocks: np.ndarray, rows: int | None = None, K: int | None = None) -> np.ndarray:
    """Q4_K bytes -> F32 [rows, K], the arithmetic `q4_dot_block` case 12 does."""
    b = np.ascontiguousarray(blocks, dtype=np.uint8)
    if rows is None:
        rows = b.shape[0]
    if K is None:
        K = (int(np.prod(b.shape[1:])) // BLOCK) * QK_K
    nb = K // QK_K
    b = b.reshape(rows, nb, BLOCK)
    d = b[:, :, 0:2].copy().view(np.float16).astype(np.float32).reshape(rows, nb)
    dmin = b[:, :, 2:4].copy().view(np.float16).astype(np.float32).reshape(rows, nb)
    sc = b[:, :, 4:16].astype(np.uint32)
    s = np.zeros((rows, nb, 8), dtype=np.float32)
    m = np.zeros((rows, nb, 8), dtype=np.float32)
    for j in range(4):
        s[:, :, j] = (sc[:, :, j] & 63).astype(np.float32)
        s[:, :, j + 4] = ((sc[:, :, 8 + j] & 15) | ((sc[:, :, j] >> 6) << 4)).astype(np.float32)
        m[:, :, j] = (sc[:, :, 4 + j] & 63).astype(np.float32)
        m[:, :, j + 4] = ((sc[:, :, 8 + j] >> 4) | ((sc[:, :, 4 + j] >> 6) << 4)).astype(np.float32)
    qs = b[:, :, QS_OFS:QS_OFS + 128]
    y = np.empty((rows, nb, 8, 32), dtype=np.float32)
    for c in range(4):
        pair = qs[:, :, 32 * c:32 * (c + 1)]
        y[:, :, 2 * c, :] = (pair & 15).astype(np.float32)
        y[:, :, 2 * c + 1, :] = (pair >> 4).astype(np.float32)
    scale = d[:, :, None] * s                       # [rows, nb, 8]
    base = dmin[:, :, None] * m
    return (y * scale[..., None] - base[..., None]).reshape(rows, K)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows, K = 64, 2048
    x = rng.standard_normal((rows, K)).astype(np.float32) * 0.05
    x[:4] = 0.0                                     # degenerate blocks
    x[4:8] = 3.5                                    # all-positive
    x[8:12] = -2.25                                 # all-negative
    blocks = quantize(x, rows, K)
    y = decode(blocks, rows, K)
    err = np.abs(y - x)
    print(f"round-trip: bytes {blocks.nbytes} vs f32 {x.nbytes} "
          f"({x.nbytes / blocks.nbytes:.2f}x), max|Δ| {err.max():.3e} "
          f"rel {np.linalg.norm(y - x) / np.linalg.norm(x):.4e}")
    print(f"constant +3.5 -> {y[4, 0]:.5f} / -2.25 -> {y[8, 0]:.5f} / zeros max {err[:4].max():.3e}")
