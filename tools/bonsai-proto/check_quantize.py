#!/usr/bin/env python3
"""Byte-level check of the numpy quantizers against the reference C.

Compiles the upstream translation unit (ggml/src/ggml-quants.c, with the same
linker stubs check_dequant.py uses) and compares the *packed bytes* produced by
`quantize_row_{pq1_0,pq2_0,ptq1_0}_ref` with tools/bonsai-proto/quantize.py.

Bytes are the thing that matters for a fixture: if the packing matches, the
fixture is a real Bonsai file rather than bytes that merely decode plausibly.
Round-half-away-from-zero and the base-3 ceiling division are the two places a
numpy reimplementation usually drifts, so the cases below include exact .5 ties.

Usage: python3 check_quantize.py [--ref /path/to/llama.cpp-PrismML]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quantize as qz  # noqa: E402

DEFAULT_REF = "/Volumes/data/git/c/llama.cpp-PrismML"

MAIN = r"""
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s type K rows floatfile\n", argv[0]); return 2; }
    const int type = atoi(argv[1]);
    const long K = atol(argv[2]);
    const long rows = atol(argv[3]);
    FILE *f = fopen(argv[4], "rb");
    if (!f) { perror("open"); return 2; }
    float *x = (float *) malloc(sizeof(float) * (size_t) K * (size_t) rows);
    if (fread(x, sizeof(float), (size_t) K * (size_t) rows, f) != (size_t) K * (size_t) rows) return 2;
    fclose(f);
    const size_t bb = type == 144 ? 10u : (type == 142 ? 34u : 28u);
    const size_t vals = type == 144 ? 64u : 128u;
    const size_t rb = (size_t) K / vals * bb;
    unsigned char *y = (unsigned char *) malloc(rb * (size_t) rows);
    for (long r = 0; r < rows; ++r) {
        const float *xr = x + (size_t) r * (size_t) K;
        unsigned char *yr = y + (size_t) r * rb;
        if (type == 144)      quantize_row_pq1_0_ref(xr, (block_pq1_0 *) yr, K);
        else if (type == 142) quantize_row_pq2_0_ref(xr, (block_pq2_0 *) yr, K);
        else                  quantize_row_ptq1_0_ref(xr, (block_ptq1_0 *) yr, K);
    }
    fwrite(y, 1, rb * (size_t) rows, stdout);
    return 0;
}
"""


def build(refdir, tmpdir):
    src = os.path.join(tmpdir, "qwrap.c")
    exe = os.path.join(tmpdir, "qwrap")
    text = (
        "#include <stdio.h>\n#include <stdlib.h>\n#include <stdint.h>\n#include <math.h>\n"
        "#include <assert.h>\n#include <string.h>\n"
        '#include "ggml-common.h"\n#include "ggml-impl.h"\n'
        "void ggml_abort(const char * file, int line, const char * fmt, ...) {\n"
        '    fprintf(stderr, "ggml_abort %s:%d: %s\\n", file, line, fmt); exit(3); }\n'
        "size_t ggml_row_size(enum ggml_type t, int64_t n) { (void) t; (void) n; return 0; }\n"
        "size_t ggml_type_size(enum ggml_type t) { (void) t; return 0; }\n"
        'const char * ggml_type_name(enum ggml_type t) { (void) t; return "stub"; }\n'
        '#include "ggml-quants.c"\n' + MAIN
    )
    with open(src, "w") as fh:
        fh.write(text)
    cmd = ["clang", "-O2", "-std=c11", "-fno-fast-math", "-fno-vectorize",
           "-I" + os.path.join(refdir, "ggml", "include"),
           "-I" + os.path.join(refdir, "ggml", "src"), src, "-o", exe]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit("error: clang failed for the quantizer harness")
    return exe


def cases(rng, K):
    """Rows that stress rounding and packing."""
    n = K
    out = {}
    out["uniform"] = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    out["normal"] = (rng.standard_normal(n) * 0.3).astype(np.float32)
    # exact .5 ties in units of the block scale: values are k + 0.5 for k in -3..3
    out["ties"] = np.repeat(np.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5], np.float32),
                            n // 8)[:n]
    out["zeros"] = np.zeros(n, np.float32)
    out["tiny"] = (rng.uniform(-1, 1, n) * 1e-7).astype(np.float32)
    out["huge"] = (rng.uniform(-1, 1, n) * 1e4).astype(np.float32)
    # every trit / code value exactly, scaled so the quantizer sees exact integers
    out["grid"] = np.tile(np.array([-1.0, 0.0, 1.0, 2.0], np.float32), n // 4)[:n]
    return out


def main():
    args = sys.argv[1:]
    ref = DEFAULT_REF
    if "--ref" in args:
        ref = args[args.index("--ref") + 1]
    if not os.path.isdir(ref):
        raise SystemExit(f"error: reference tree not found at {ref}")
    rng = np.random.default_rng(7)
    ok = True
    with tempfile.TemporaryDirectory(prefix="bonsai-q-") as td:
        exe = build(ref, td)
        for dt in (144, 142, 143):
            K = 512
            rows = cases(rng, K)
            payload = np.stack([rows[k] for k in rows]).astype(np.float32)
            fp = os.path.join(td, "x.f32")
            payload.tofile(fp)
            p = subprocess.run([exe, str(dt), str(K), str(payload.shape[0]), fp],
                               capture_output=True)
            if p.returncode != 0:
                raise SystemExit(f"error: harness failed for dtype {dt}")
            ref_bytes = p.stdout
            for i, name in enumerate(rows):
                x = payload[i]
                mine = qz.QUANTIZERS[dt](x, K)
                rb = K // qz.QK[dt] * qz.BB[dt]
                theirs = ref_bytes[i * rb:(i + 1) * rb]
                same = mine == theirs
                if not same:
                    diff = [j for j in range(rb) if mine[j] != theirs[j]][:6]
                    print(f"FAIL dtype={dt} {name:8s}: {len(diff)}+ bytes differ at {diff} "
                          f"mine={[mine[j] for j in diff]} ref={[theirs[j] for j in diff]}")
                    ok = False
                else:
                    print(f"PASS dtype={dt} {name:8s}: {rb} bytes identical")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
