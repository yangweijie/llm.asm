/* Reference C FWHT for the S2 gate (qwen35_hadamard.py).
 *
 * Calls the REAL compiled ggml CPU backend of llama.cpp-PrismML:
 * ggml_mul_mat_set_hint(dst, GGML_HINT_SRC0_IS_HADAMARD) dispatches
 * ggml_compute_forward_fwht (ggml/src/ggml-cpu/ops.cpp:12867, 12791-12862),
 * which scales by 1/sqrtf(n) and then performs the natural-order butterfly
 * passes on src1 (n = ne10, one row per block). src0's values are ignored.
 *
 * Usage: fwht_ref <in.f32> <out.f32> <nrows>      (N = 512)
 *   input  : nrows * 512 little-endian float32
 *   output : nrows * 512 little-endian float32
 *
 * Build (see qwen35_hadamard.py --self-test):
 *   clang -O2 -I $GGML_ROOT/ggml/include fwht_ref.c \
 *         -L $GGML_ROOT/build/bin -lggml -lggml-base -lggml-cpu \
 *         -Wl,-rpath,$GGML_ROOT/build/bin -o /tmp/q35_fwht_ref/fwht_ref
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "ggml.h"
#include "ggml-cpu.h"

#define N 512

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s in.f32 out.f32 nrows\n", argv[0]);
        return 2;
    }
    int nrows = atoi(argv[3]);
    if (nrows <= 0) return 2;
    size_t count = (size_t) nrows * N;

    FILE * fi = fopen(argv[1], "rb");
    if (!fi) return 3;
    float * in = (float *) malloc(count * sizeof(float));
    if (!in) return 6;
    if (fread(in, sizeof(float), count, fi) != count) { free(in); fclose(fi); return 4; }
    fclose(fi);

    struct ggml_init_params params = { 64u * 1024u * 1024u, NULL, false };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, nrows);
    struct ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
    memcpy(ggml_get_data(w), in, N * sizeof(float)); /* ignored by the hint */
    memcpy(ggml_get_data(src), in, count * sizeof(float));
    struct ggml_tensor * dst = ggml_mul_mat(ctx, w, src);
    ggml_mul_mat_set_hint(dst, GGML_HINT_SRC0_IS_HADAMARD);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    ggml_backend_graph_compute(cpu, gf);

    FILE * fo = fopen(argv[2], "wb");
    if (!fo) return 5;
    fwrite(ggml_get_data_f32(dst), sizeof(float), count, fo);
    fclose(fo);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    free(in);
    return 0;
}
