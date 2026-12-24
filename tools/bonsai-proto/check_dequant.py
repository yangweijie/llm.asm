#!/usr/bin/env python3
"""Differential check: tools/bonsai-proto/dequant.py (numpy) vs the reference C code.

Compiles the reference dequantizers out of the Prism ggml tree
(ggml/src/ggml-quants.c + ggml-common.h + ggml-impl.h) into a small harness, feeds
both sides the exact same bytes, and compares the float32 outputs bit for bit.

The only dependency outside the standard library is numpy and clang. If the reference
tree is not found, a verbatim copy of the three dequantizers is compiled instead
(`--embedded` forces that path); the copy is byte-identical to the reference lines
quoted in dequant.py.

  usage: python3 -I check_dequant.py [--ref DIR] [--embedded] [--keep]

Exit 0 = every format matched, printing maxAbsError per format.
Exit 1 = at least one mismatch, printing the first 10 differences per format.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dequant import FORMATS, dequantize  # noqa: E402

DEFAULT_REF = "/Volumes/data/git/c/llama.cpp-PrismML"

# --------------------------------------------------------------------------------------
# C harness
# --------------------------------------------------------------------------------------

MAIN_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <type_id> <nblocks> <in.bin> <out.bin>\n", argv[0]);
        return 2;
    }
    const int type = atoi(argv[1]);
    const long nb = atol(argv[2]);
    if (nb < 0) { fprintf(stderr, "bad nblocks\n"); return 2; }

    size_t blk_bytes; int qk;
    switch (type) {
        case 142: blk_bytes = sizeof(block_pq2_0); qk = QK_PQ2_0;  break;
        case 144: blk_bytes = sizeof(block_pq1_0); qk = QK_PQ1_0;  break;
        case 143: blk_bytes = sizeof(block_ptq1_0); qk = QK_PTQ1_0; break;
        default: fprintf(stderr, "unknown type %d\n", type); return 2;
    }
    const size_t nbytes = blk_bytes * (size_t) nb;
    const size_t nelem  = (size_t) qk * (size_t) nb;

    uint8_t * buf = (uint8_t *) malloc(nbytes ? nbytes : 1);
    float   * y   = (float   *) malloc(sizeof(float) * (nelem ? nelem : 1));
    if (!buf || !y) { fprintf(stderr, "oom\n"); return 3; }

    FILE * f = fopen(argv[3], "rb");
    if (!f) { perror("open in"); return 3; }
    if (fread(buf, 1, nbytes, f) != nbytes) { fprintf(stderr, "short read\n"); return 3; }
    fclose(f);

    if (type == 142) dequantize_row_pq2_0((const block_pq2_0  *) buf, y, (int64_t) nelem);
    if (type == 144) dequantize_row_pq1_0((const block_pq1_0  *) buf, y, (int64_t) nelem);
    if (type == 143) dequantize_row_ptq1_0((const block_ptq1_0 *) buf, y, (int64_t) nelem);

    f = fopen(argv[4], "wb");
    if (!f) { perror("open out"); return 3; }
    if (fwrite(y, sizeof(float), nelem, f) != nelem) { fprintf(stderr, "short write\n"); return 3; }
    fclose(f);
    free(buf); free(y);
    return 0;
}
"""

# Real reference: include the upstream translation unit with three linker stubs.
WRAPPER_REAL = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <assert.h>
#include <string.h>
#include "ggml-common.h"
#include "ggml-impl.h"

/* stubs for symbols ggml-quants.c references but this harness never calls */
void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "ggml_abort %s:%d: %s\n", file, line, fmt); exit(3);
}
size_t ggml_row_size(enum ggml_type t, int64_t n) { (void) t; (void) n; return 0; }
size_t ggml_type_size(enum ggml_type t) { (void) t; return 0; }
const char * ggml_type_name(enum ggml_type t) { (void) t; return "stub"; }

#include "ggml-quants.c"
"""

# Fallback: verbatim copies (ggml-common.h:197-245, ggml-quants.c:537-555 / 2256-2266 /
# 2324-2406, ggml-impl.h:396-419 + 448).
WRAPPER_EMBEDDED = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <assert.h>
#include <string.h>

typedef uint16_t ggml_half;

#define QK_PQ1_0 64
typedef struct { ggml_half d; uint8_t qs[QK_PQ1_0 / 8]; } block_pq1_0;
#define QK_PQ2_0 128
typedef struct { ggml_half d; uint8_t qs[QK_PQ2_0 / 4]; } block_pq2_0;
#define QK_PTQ1_0 128
typedef struct {
    uint8_t qs[(QK_PTQ1_0 - 4*QK_PTQ1_0/64)/5];
    uint8_t qh[QK_PTQ1_0/64];
    ggml_half d;
} block_ptq1_0;

typedef union { float as_value; uint32_t as_bits; } fp32_u;
static float fp32_from_bits(uint32_t v) { fp32_u u; u.as_bits = v; return u.as_value; }
static uint32_t fp32_to_bits(float v) { fp32_u u; u.as_value = v; return u.as_bits; }

static inline float ggml_compute_fp16_to_fp32(ggml_half h) {
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;
    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? fp32_to_bits(denormalized_value) : fp32_to_bits(normalized_value));
    return fp32_from_bits(result);
}
#define GGML_FP16_TO_FP32(x) ggml_compute_fp16_to_fp32(x)

void dequantize_row_pq2_0(const block_pq2_0 * x, float * y, int64_t k) {
    static const int qk = QK_PQ2_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < qk; ++j) {
            const int byte_index = j / 4;
            const int bit_offset = (j % 4) * 2;
            const uint8_t q = (x[i].qs[byte_index] >> bit_offset) & 0x03;
            y[i*qk + j] = ((int)q - 1) * d;
        }
    }
}

void dequantize_row_pq1_0(const block_pq1_0 * x, float * y, int64_t k) {
    static const int qk = QK_PQ1_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < qk; ++j) {
            y[i*qk + j] = ((x[i].qs[j / 8] >> (j % 8)) & 1) ? d : -d;
        }
    }
}

static const size_t ptq1_0_stages[3] = {32, 16, 8};

void dequantize_row_ptq1_0(const block_ptq1_0 * x, float * y, int64_t k) {
    assert(k % QK_PTQ1_0 == 0);
    const int64_t nb = k / QK_PTQ1_0;
    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        size_t j = 0;
        for (size_t s = 0; s < 3; ++s) {
            const size_t c = ptq1_0_stages[s];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t n = 0; n < 5; ++n) {
                    for (size_t m = 0; m < c; ++m) {
                        uint8_t q = x[i].qs[j + m] * pow3[n];
                        int16_t xi = ((uint16_t) q * 3) >> 8;
                        *y++ = (float) (xi - 1) * d;
                    }
                }
            }
        }
        for (size_t n = 0; n < 4; ++n) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                uint8_t q = x[i].qh[h] * pow3[n];
                int16_t xi = ((uint16_t) q * 3) >> 8;
                *y++ = (float) (xi - 1) * d;
            }
        }
    }
}
"""


def build_harness(tmpdir, refdir):
    """Compile the harness; returns (binary_path, description)."""
    if refdir is not None:
        wrapper = WRAPPER_REAL
        inc = ["-I" + os.path.join(refdir, "ggml", "src"),
               "-I" + os.path.join(refdir, "ggml", "include")]
        desc = "reference tree " + refdir
    else:
        wrapper = WRAPPER_EMBEDDED
        inc = []
        desc = "embedded verbatim copy"
    src = os.path.join(tmpdir, "refdequant.c")
    exe = os.path.join(tmpdir, "refdequant")
    with open(src, "w") as f:
        f.write(wrapper + MAIN_SRC)
    cmd = ["clang", "-O2", "-std=c11", "-fno-fast-math", "-fno-vectorize",
           "-fno-slp-vectorize", src, "-o", exe, "-lm"] + inc
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"error: clang failed for the {desc} harness")
    if proc.stderr.strip():
        sys.stderr.write("[clang warnings]\n" + proc.stderr)
    return exe, desc


def run_ref(exe, type_id, blocks, tmpdir):
    """Run the C dequantizer on a (nblocks, block_bytes) uint8 array."""
    nblocks, block_bytes = blocks.shape
    inp = os.path.join(tmpdir, "in.bin")
    outp = os.path.join(tmpdir, "out.bin")
    blocks.astype(np.uint8).tofile(inp)
    proc = subprocess.run([exe, str(type_id), str(nblocks), inp, outp],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"error: harness failed ({proc.returncode}): {proc.stderr.strip()}")
    out = np.fromfile(outp, dtype=np.float32)
    expected = nblocks * FORMATS_BY_ID[type_id][1]
    if out.size != expected:
        raise SystemExit(f"error: harness returned {out.size} floats, expected {expected}")
    return out.reshape(nblocks, FORMATS_BY_ID[type_id][1])


FORMATS_BY_ID = {v[0]: (k, v[1], v[2]) for k, v in FORMATS.items()}

# --------------------------------------------------------------------------------------
# Test data
# --------------------------------------------------------------------------------------

HALF_ONE = 0x3C00
D_OFFSET = {"pq2_0": 0, "pq1_0": 0, "ptq1_0": 26}

SPECIAL_HALFS = [
    0x0000,  # +0.0
    0x8000,  # -0.0
    0x0001,  # smallest positive subnormal
    0x03FF,  # largest subnormal
    0x0200,  # subnormal, exact power of two
    0x83FF,  # negative largest subnormal
    0x0400,  # smallest normal
    0x7BFF,  # largest finite
    0xFBFF,  # most negative finite
    0x7C00,  # +inf
    0xFC00,  # -inf
    0x7E00,  # quiet NaN
    0x7DFF,  # NaN, all mantissa bits set
    0x7C01,  # signalling NaN
    0xFC01,  # negative signalling NaN
    0xFE00,  # negative quiet NaN
]


def set_scale(blocks, fmt, halfs):
    off = D_OFFSET[fmt]
    h = np.asarray(halfs, dtype=np.uint16)
    blocks[:, off] = (h & 0xFF).astype(np.uint8)
    blocks[:, off + 1] = (h >> 8).astype(np.uint8)
    return blocks


def make_cases(fmt, rng):
    """List of (case_name, (nblocks, block_bytes) uint8 array)."""
    _, nk, bb = FORMATS[fmt]
    cases = []

    def blank(nb):
        return np.zeros((nb, bb), dtype=np.uint8)

    def rand_payload(nb):
        return rng.integers(0, 256, size=(nb, bb), dtype=np.uint8)

    b = blank(4)
    set_scale(b, fmt, [HALF_ONE] * 4)
    cases.append(("all_zero_codes_d=1", b))

    b = np.full((4, bb), 0xFF, dtype=np.uint8)
    set_scale(b, fmt, [HALF_ONE] * 4)
    cases.append(("all_max_codes_d=1", b))

    b = np.zeros((4, bb), dtype=np.uint8)
    for i in range(4):
        b[i, :] = 0x55 if i % 2 == 0 else 0xAA
    set_scale(b, fmt, [HALF_ONE] * 4)
    cases.append(("alt_codes_d=1", b))

    b = rand_payload(256)
    set_scale(b, fmt, [HALF_ONE] * 256)
    cases.append(("random_codes_d=1", b))

    b = rand_payload(512)
    d = rng.integers(0x0400, 0x7C00, size=512) | (rng.integers(0, 2, 512) << 15)
    set_scale(b, fmt, d)
    cases.append(("random_codes_random_normal_d", b))

    b = rand_payload(len(SPECIAL_HALFS) * 4)
    set_scale(b, fmt, np.repeat(np.array(SPECIAL_HALFS, dtype=np.uint16), 4))
    cases.append(("special_d_zero_subnormal_inf_nan", b))

    n = 4096
    b = rand_payload(n)
    set_scale(b, fmt, rng.integers(0, 65536, size=n))
    cases.append(("random_d_all_16bit_patterns", b))

    # exhaustive: every one of the 65536 fp16 scale patterns, random codes each
    b = rand_payload(65536)
    set_scale(b, fmt, np.arange(65536, dtype=np.uint16))
    cases.append(("all_65536_fp16_scales", b))

    n = 1024
    b = rand_payload(n)
    set_scale(b, fmt, rng.integers(0, 65536, size=n))
    cases.append(("stress_random_everything", b))
    return cases


# --------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------


def fmt_float(v):
    u = np.array([v], dtype=np.float32).view(np.uint32)[0]
    return f"{float(v)!r} (0x{u:08x})"


def compare(nk, blocks, ref, py):
    """Return (mismatch_count, nan_bit_diffs, first_differences, max_abs_err, nan_count)."""
    ref = np.ascontiguousarray(ref, dtype=np.float32).reshape(-1)
    py = np.ascontiguousarray(py, dtype=np.float32).reshape(-1)
    if ref.size != py.size:
        raise SystemExit(f"error: size mismatch {ref.size} vs {py.size}")
    ru = ref.view(np.uint32)
    pu = py.view(np.uint32)
    nan_r = np.isnan(ref)
    nan_p = np.isnan(py)
    both_nan = nan_r & nan_p
    # NaN sign/payload is implementation-defined (see dequant.note_fp16_nan), so NaN
    # elements are required to be NaN on both sides, everything else bit-identical.
    bad = (ru != pu) & ~both_nan
    bad |= nan_r ^ nan_p
    # NaN elements whose bits still differ: not a failure (IEEE leaves NaN sign and
    # payload implementation-defined) but reported, because on this platform it is 0.
    soft = (ru != pu) & both_nan
    diffs = []
    idxs = np.flatnonzero(bad)[:10]
    for k in idxs:
        blk = k // nk
        elem = k % nk
        diffs.append(
            f"  block {blk:5d} elem {elem:3d}: C={fmt_float(ref[k]):>28s}  "
            f"numpy={fmt_float(py[k]):>28s}  bytes={blocks[blk].tobytes().hex()}"
        )
    finite = np.isfinite(ref) & np.isfinite(py)
    max_abs = float(np.max(np.abs(ref[finite] - py[finite]))) if finite.any() else 0.0
    return int(bad.sum()), int(soft.sum()), diffs, max_abs, int(nan_r.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default=os.environ.get("GGML_REF", DEFAULT_REF),
                    help=f"Prism llama.cpp tree (default: {DEFAULT_REF})")
    ap.add_argument("--embedded", action="store_true",
                    help="compile the embedded verbatim copy instead of the reference tree")
    ap.add_argument("--keep", action="store_true", help="keep the temp build directory")
    ap.add_argument("--seed", type=int, default=20240607)
    args = ap.parse_args()

    refdir = None
    if not args.embedded:
        needed = [os.path.join(args.ref, "ggml", "src", "ggml-quants.c"),
                  os.path.join(args.ref, "ggml", "src", "ggml-common.h"),
                  os.path.join(args.ref, "ggml", "src", "ggml-impl.h")]
        if all(os.path.exists(p) for p in needed):
            refdir = args.ref
        else:
            print(f"[warn] reference tree not found at {args.ref}; "
                  f"falling back to the embedded verbatim copy", file=sys.stderr)

    tmpdir = tempfile.mkdtemp(prefix="check_dequant_")
    try:
        exe, desc = build_harness(tmpdir, refdir)
        print(f"C side   : {desc}")
        print(f"numpy side: {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dequant.py')}")
        rng = np.random.default_rng(args.seed)
        failures = 0
        worst = {}
        for fmt in ("pq2_0", "pq1_0", "ptq1_0"):
            type_id, nk, bb = FORMATS[fmt]
            cases = make_cases(fmt, rng)
            blocks = np.concatenate([c[1] for c in cases], axis=0)
            ref_all = run_ref(exe, type_id, blocks, tmpdir)
            py_all = dequantize(fmt, blocks.tobytes(), blocks.shape[0])
            offset = 0
            max_abs = 0.0
            mism = 0
            nans = 0
            soft = 0
            for name, blk in cases:
                nb = blk.shape[0]
                ref = ref_all[offset:offset + nb]
                py = py_all[offset:offset + nb]
                offset += nb
                n_bad, n_soft, diffs, case_max, n_nan = compare(nk, blk, ref, py)
                nans += n_nan
                soft += n_soft
                max_abs = max(max_abs, case_max)
                if n_bad:
                    mism += n_bad
                    failures += 1
                    print(f"\nFAIL {fmt} / {name}: {n_bad} of {ref.size} elements differ")
                    for line in diffs:
                        print(line)
            worst[fmt] = (max_abs, blocks.shape[0], mism, nans, soft)
            print(f"\n{fmt:7s} type={type_id:3d} blocks={blocks.shape[0]:5d} "
                  f"elements={blocks.shape[0] * nk:7d} "
                  f"mismatches={mism:6d} maxAbsError={max_abs!r} nanElements={nans} "
                  f"nanBitDiffs={soft}")
        print()
        if failures:
            print(f"RESULT: FAIL ({failures} case(s) mismatched)")
            return 1
        print("RESULT: PASS (bit-identical for every non-NaN element; "
              "NaN elements NaN on both sides)")
        for fmt, (max_abs, nblk, _, nans, soft) in worst.items():
            print(f"  maxAbsError[{fmt}] = {max_abs!r}  ({nblk} blocks, {nans} NaN elements, "
                  f"{soft} NaN elements with differing bits)")
        return 0
    finally:
        if args.keep:
            print(f"[kept build dir] {tmpdir}")
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
