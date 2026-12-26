"""Bit-exact numpy dequantizers for the Prism-private ggml types.

Formats (all little-endian, all fields native byte order):

  PQ2_0   (type 142) 34 B / 128 weights  : [d: fp16][qs: 32 B]  y = (c-1)*d, c = 2-bit code
  PQ1_0   (type 144) 10 B /  64 weights  : [d: fp16][qs:  8 B]  y = bit ? +d : -d
  PTQ1_0  (type 143) 28 B / 128 weights  : [qs: 24 B][qh: 2 B][d: fp16]  y = (xi-1)*d, base-3 trits

Reference implementation (read for this file, not guessed):
  ggml/src/ggml-common.h:197-245            block_pq1_0 / block_pq2_0 / block_ptq1_0
  ggml/src/ggml-quants.c:537-555            dequantize_row_pq2_0
  ggml/src/ggml-quants.c:2256-2266          dequantize_row_pq1_0
  ggml/src/ggml-quants.c:2324-2406          dequantize_row_ptq1_0 (+ ptq1_0_stages)
  ggml/src/ggml-impl.h:396-419,448          ggml_compute_fp16_to_fp32 (GGML_FP16_TO_FP32)

Every output element is an exact float32: the integer code is converted to float
exactly (|code| <= 2) and multiplied by the block scale in fp32, with no FMA and no
reassociation, so the result matches the C code bit for bit (NaN payload/sign aside --
see note_fp16_nan()).

Only dequantization is implemented here; the reference quantizers
(ggml-quants.c:113-145, 2235-2254, 2326-2374) are not needed to read weights.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "FORMATS",
    "dequantize_pq2_0",
    "dequantize_pq1_0",
    "dequantize_ptq1_0",
    "dequantize",
    "note_fp16_nan",
]

# name -> (ggml type id, weights per block, bytes per block)
FORMATS = {
    "pq2_0": (142, 128, 34),
    "pq1_0": (144, 64, 10),
    "ptq1_0": (143, 128, 28),
}


def _as_blocks(data, nblocks, block_bytes, name):
    """View `data` as (nblocks, block_bytes) uint8, validating the length."""
    if nblocks < 0:
        raise ValueError(f"{name}: negative block count {nblocks}")
    if isinstance(data, np.ndarray):
        raw = np.ascontiguousarray(data, dtype=np.uint8).reshape(-1)
    else:
        raw = np.frombuffer(data, dtype=np.uint8)
    want = nblocks * block_bytes
    if raw.size != want:
        raise ValueError(
            f"{name}: got {raw.size} bytes, expected {nblocks} blocks * {block_bytes} = {want}"
        )
    return raw.reshape(nblocks, block_bytes)


def _fp16_field(blk, off):
    """d = GGML_FP16_TO_FP32(block[off..off+2]) as a float32 array, shape (nblocks,).

    The two bytes are assembled explicitly little-endian (lo, then hi) so the result
    does not depend on the host's byte order, then converted with numpy's IEEE-754
    binary16 -> binary32 cast (exact for all finite values, subnormals included).
    """
    bits = blk[:, off].astype(np.uint16) | (blk[:, off + 1].astype(np.uint16) << 8)
    # numpy warns when a signalling NaN pattern is cast; the value itself is correct
    # (payload preserved, quieted, exactly like ggml_compute_fp16_to_fp32).
    with np.errstate(invalid="ignore"):
        return bits.view(np.float16).astype(np.float32)


def dequantize_pq2_0(data, nblocks):
    """PQ2_0 (ggml type 142): 34-byte blocks of 128 weights, y = (c-1)*d.

    qs[j>>2] holds elements 4b..4b+3, LSB pair first; one fp16 scale per 128 weights.
    Codes: 0 -> -d, 1 -> 0, 2 -> +d, 3 -> +2d.
    """
    nk, bb = FORMATS["pq2_0"][1], FORMATS["pq2_0"][2]
    blk = _as_blocks(data, nblocks, bb, "pq2_0")
    d = _fp16_field(blk, 0)                       # (nblocks,)
    qs = blk[:, 2:2 + nk // 4]                    # 32 bytes -> 128 weights
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    codes = ((qs[:, :, None] >> shifts) & 0x03).reshape(blk.shape[0], nk)  # j = 4*b + k
    with np.errstate(invalid="ignore"):  # 0 * inf -> NaN is the expected result
        return (codes.astype(np.float32) - np.float32(1.0)) * d[:, None]


def dequantize_pq1_0(data, nblocks):
    """PQ1_0 (ggml type 144): 10-byte blocks of 64 weights, y = bit ? +d : -d.

    Weight j of a block lives in bit (j%8) of qs[j/8], LSB first; one fp16 scale per 64.
    """
    nk, bb = FORMATS["pq1_0"][1], FORMATS["pq1_0"][2]
    blk = _as_blocks(data, nblocks, bb, "pq1_0")
    d = _fp16_field(blk, 0)                       # (nblocks,)
    qs = blk[:, 2:2 + nk // 8]                    # 8 bytes -> 64 weights
    bit_shifts = np.arange(8, dtype=np.uint8)
    bits = ((qs[:, :, None] >> bit_shifts) & 0x01).reshape(blk.shape[0], nk)  # j = 8*b + k
    return np.where(bits != 0, d[:, None], -d[:, None]).astype(np.float32)


_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint32)


def _trit_digits(qbytes):
    """Base-3 digit extraction exactly as ggml-quants.c:2395-2396.

    q = (byte * pow3[n]) & 0xFF  (uint8 wrap-around is REQUIRED), then xi = (q*3)>>8.
    qbytes (nb, nbytes) -> xi (nb, 5, nbytes), digits 0..2 (biased, trit + 1).
    """
    q = (qbytes.astype(np.uint32)[:, None, :] * _POW3[None, :, None]) & 0xFF
    return (q * 3) >> 8


def dequantize_ptq1_0(data, nblocks):
    """PTQ1_0 (ggml type 143): 28-byte blocks of 128 ternary weights.

    Layout is [qs: 24 B][qh: 2 B][d: fp16] -- d is the LAST field (offset 26).
    Element order (ggml-quants.c:2387-2404, stages {32,16,8}): trit n of qs[0..15] ->
    16*n + m, trit n of qs[16..23] -> 80 + 8*n + m, trit n of qh[0..1] -> 120 + 2*n + h.
    Value = (xi - 1) * d.
    """
    nk, bb = FORMATS["ptq1_0"][1], FORMATS["ptq1_0"][2]
    blk = _as_blocks(data, nblocks, bb, "ptq1_0")
    d = _fp16_field(blk, 26)                      # (nblocks,)
    n = blk.shape[0]
    xi_qs = _trit_digits(blk[:, 0:24])            # (nb, 5, 24)
    xi_qh = _trit_digits(blk[:, 24:26])           # (nb, 5, 2)
    xi = np.concatenate(
        [
            xi_qs[:, :, 0:16].reshape(n, 80),     # 16*n + m,  elements   0..79
            xi_qs[:, :, 16:24].reshape(n, 40),    # 80 + 8*n + m, elements 80..119
            xi_qh[:, 0:4, :].reshape(n, 8),       # 120 + 2*n + h, elements 120..127
        ],
        axis=1,
    )
    assert xi.shape[1] == nk
    with np.errstate(invalid="ignore"):  # 0 * inf -> NaN is the expected result
        return (xi.astype(np.float32) - np.float32(1.0)) * d[:, None]


_DISPATCH = {
    "pq2_0": dequantize_pq2_0,
    "pq1_0": dequantize_pq1_0,
    "ptq1_0": dequantize_ptq1_0,
}


def dequantize(fmt, data, nblocks):
    """Dispatch by format name ("pq2_0" / "pq1_0" / "ptq1_0")."""
    try:
        fn = _DISPATCH[fmt]
    except KeyError:
        raise ValueError(f"unknown format {fmt!r}; known: {sorted(_DISPATCH)}") from None
    return fn(data, nblocks)


def note_fp16_nan():
    """NaN handling, as measured rather than assumed.

    A NaN fp16 scale makes every element of the block NaN. The sign and payload of a
    NaN produced by `(q-1) * d` are implementation-defined by IEEE-754. Measured here
    (check_dequant.py, exhaustive sweep over all 65536 fp16 scale patterns for each of
    the three formats, 2026-12-24, macOS arm64 / numpy 2.3.5): numpy's *array*
    multiply propagates NaN sign exactly like the C hardware multiply, so the outputs
    are bit-identical including NaN payload and sign.

    numpy's *scalar* path does not: float32(-1.0) * float32(nan_from_0x7C01) gives
    0x7FC02000 while C gives 0xFFC02000. check_dequant.py therefore treats "both NaN"
    as equal for the pass/fail gate and reports the number of NaN elements whose bits
    still differ (`nanBitDiffs=`), which is 0 on this platform.
    """
    return __doc__


if __name__ == "__main__":  # tiny self-demo: block sizes and one hand-built block
    import sys

    for name, (tid, nk, bb) in sorted(FORMATS.items()):
        print(f"{name:7s} type={tid:3d} weights/block={nk:3d} bytes/block={bb:2d}")
    # PQ2_0 with d = 1.0 and qs[0] = 0xE4 (codes 0,1,2,3) -> -1, 0, +1, +2
    blk = bytearray(34)
    blk[0:2] = (0x3C00).to_bytes(2, "little")
    blk[2] = 0xE4
    print("pq2_0 d=1.0 qs[0]=0xE4 ->", dequantize_pq2_0(bytes(blk), 1)[:8].tolist())
    sys.exit(0)
