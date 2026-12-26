/* Qwen4 (qwen4exp) GGML dequant kernels for AArch64 (prototype). Zero C, zero libc.

 * All six kernels decode one GGML block row (the in-file layout, no repack):
 *   dequant_row_bf16(x0=row, x1=FP32 out, x2=K)      2 B/val
 *   dequant_row_iq4_nl(x0, x1, x2)                   18 B / 32:  d f16, qs[16]
 *   dequant_row_iq1_s(x0, x1, x2)                    50 B / 256: d f16, qs[32], qh[8] u16
 *   dequant_row_iq1_m(x0, x1, x2)                    56 B / 256: qs[32], qh[16], scales[8]
 *   dequant_row_iq2_xxs(x0, x1, x2)                  66 B / 256: d f16, qs[16] u16
 *   dequant_row_iq2_xs(x0, x1, x2)                   74 B / 256: d f16, qs[32] u16, scales[8]
 * K must be a multiple of the block's value count (bf16: any K). The float32
 * arithmetic follows llama.cpp's ggml-quants.c dequantize_row_* in the same
 * operation order as scripts/qwen4_quants.py, which is the bit-exact oracle:
 *   IQ1_S  y = fl(dl * fl(grid + delta)), dl = fl(d * fl(2*scale + 1)), delta = ±0.125
 *   IQ1_M  same with two scales per 32-value group (dl1 for l=0,1; dl2 for l=2,3)
 *   IQ2_*  y = fl(fl(db * grid) * (±1)), db = fl(fl(d * fl(0.5 + scale)) * 0.25)
 *   IQ4_NL y = fl(d * kvalues_iq4nl[code])
 *   BF16   bits << 16
 * The lookup tables live in q4exp_tables.inc (generated from llama.cpp's
 * ggml-common.h). These are correctness-first scalar kernels; the Metal
 * kernels and vectorized versions come later.
 *
 * Clobbers: x0-x15, w13-w15, s0-s5, NZCV (all restored to nothing).
 */
    .text
    .global dequant_row_bf16, dequant_row_iq4_nl, dequant_row_iq1_s
    .global dequant_row_iq1_m, dequant_row_iq2_xxs, dequant_row_iq2_xs
    .global dequant_row_pq1_0, dequant_row_pq2_0, dequant_row_ptq1_0
    .global matmul_iq1_s, matmul_iq1_m, matmul_iq2_xxs, matmul_iq2_xs
    .global gdn_rec_head, conv1d_silu, q4exp_expf, rmsnorm_f32, moe_route
    .global matmul_q8_0_ggml, matmul_f32, matmul_bf16, matmul_f16
    .global dequant_row_q4_k_ggml, dequant_row_q5_k_ggml, matmul_f32_q8_0
    .global q4exp_sigmoid, q4exp_silu, q4exp_softplus
    .global q4exp_vec_sigmoid, q4exp_vec_silu, q4exp_vec_softplus
    .global rope_partial, l2norm_rows
    .global hc_norm4, hc_scale4, hc_mix_gate, hc_combine, ple_gate
    .global ple_hash, qsa_attn, indexer_scores, topk_blocks
    .global dequant_row_f16

    .macro adrl reg, sym
    .ifdef DARWIN
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
    .else
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endif
    .endm

/* 8 signed grid bytes at [x12] -> out: s3 = fl(fl(grid[j] + delta) * dl) */
    .macro grid_q1 delta, dl
    ldr     x13, [x12]
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    sbfx    x14, x13, #(8*\j), #8
    scvtf   s3, w14
    fadd    s3, s3, \delta
    fmul    s3, s3, \dl
    str     s3, [x1], #4
    .endr
    .endm

/* 8 unsigned grid bytes at [x12], sign bits in \signs -> out:
 * s3 = fl(fl(db * grid[j]) * (±1)), bit j of \signs is (1 << j). */
    .macro grid_q2 db, signs
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    ldrb    w11, [x12, #\j]
    scvtf   s3, w11
    fmul    s3, s3, \db
    tst     \signs, #(1 << \j)
    b.eq    1f
    fneg    s3, s3
1:
    str     s3, [x1], #4
    .endr
    .endm

/* x0=row, x1=out, x2=K (any K). */
dequant_row_bf16:
    cbz     x2, .Lbf_done
.Lbf_loop:
    ldrh    w3, [x0], #2
    lsl     w3, w3, #16
    str     w3, [x1], #4
    subs    x2, x2, #1
    b.ne    .Lbf_loop
.Lbf_done:
    ret

/* x0=row, x1=out, x2=K (multiple of 32). */
dequant_row_iq4_nl:
    cbz     x2, .Lnl_done
    adrl    x3, kvalues_iq4nl
.Lnl_blk:
    ldrh    w4, [x0]
    fmov    h1, w4
    fcvt    s0, h1                      /* d */
    add     x5, x0, #2                  /* qs[16] */
    add     x0, x0, #18
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    ldrb    w6, [x5, #\j]
    and     w7, w6, #15
    ldrb    w7, [x3, x7]
    sxtb    w7, w7
    scvtf   s1, w7
    fmul    s1, s1, s0
    str     s1, [x1, #(4*\j)]
    lsr     w6, w6, #4
    ldrb    w6, [x3, x6]
    sxtb    w6, w6
    scvtf   s1, w6
    fmul    s1, s1, s0
    str     s1, [x1, #(64 + 4*\j)]
    .endr
    add     x1, x1, #128
    subs    x2, x2, #32
    b.ne    .Lnl_blk
.Lnl_done:
    ret

/* x0=row, x1=out, x2=K (multiple of 256). */
dequant_row_iq1_s:
    cbz     x2, .Lq1s_done
    adrl    x3, iq1s_grid
    movz    w15, #0x3e00, lsl #16       /* 0.125f */
.Lq1s_blk:
    ldrh    w4, [x0]
    fmov    h1, w4
    fcvt    s0, h1                      /* d */
    add     x5, x0, #2                  /* qs[32] */
    add     x6, x0, #34                 /* qh[8] u16 */
    mov     w7, #8
.Lq1s_ib:
    ldrh    w8, [x6], #2                /* qh[ib] */
    ubfx    w9, w8, #12, #3
    lsl     w9, w9, #1
    add     w9, w9, #1
    scvtf   s1, w9
    fmul    s1, s0, s1                  /* dl = fl(d * fl(2*s+1)) */
    fmov    s2, w15
    tst     w8, #0x8000
    b.eq    3f
    fneg    s2, s2                      /* delta = -0.125 */
3:
    .irp l, 0, 1, 2, 3
    ldrb    w10, [x5], #1
    ubfx    w11, w8, #(3*\l), #3
    orr     w10, w10, w11, lsl #8
    add     x12, x3, x10, lsl #3
    grid_q1 s2, s1
    .endr
    subs    w7, w7, #1
    b.ne    .Lq1s_ib
    add     x0, x0, #50
    subs    x2, x2, #256
    b.ne    .Lq1s_blk
.Lq1s_done:
    ret

/* x0=row, x1=out, x2=K (multiple of 256). */
/* dequant_row_pq1_0(x0=row, x1=out f32, x2=K): Prism PQ1_0, 10 B / 64 values.
 * Sign bits, LSB first: y = bit ? +d : -d (ggml-quants.c dequantize_row_pq1_0). */
dequant_row_pq1_0:
    cbz     x2, .Lpq_early
.Lpq1_blk:
    ldr     h3, [x0], #2
    fcvt    s0, h3                      /* d */
    fneg    s1, s0                      /* -d */
    mov     x4, #8                      /* 8 sign bytes */
.Lpq1_byte:
    ldrb    w5, [x0], #1
    mov     x6, #8
.Lpq1_bit:
    tst     w5, #1
    fcsel   s2, s0, s1, ne
    str     s2, [x1], #4
    lsr     w5, w5, #1
    subs    x6, x6, #1
    b.ne    .Lpq1_bit
    subs    x4, x4, #1
    b.ne    .Lpq1_byte
    subs    x2, x2, #64
    b.ne    .Lpq1_blk
    ret

/* dequant_row_pq2_0(x0=row, x1=out f32, x2=K): Prism PQ2_0, 34 B / 128 values.
 * 2-bit code, low pair first: y = (q - 1) * d  (00=-1 01=0 10=+1 11=+2). */
dequant_row_pq2_0:
    cbz     x2, .Lpq_early
.Lpq2_blk:
    ldr     h3, [x0], #2
    fcvt    s0, h3
    mov     x4, #32                     /* 32 code bytes */
.Lpq2_byte:
    ldrb    w5, [x0], #1
    mov     x6, #4
.Lpq2_q:
    and     w7, w5, #3
    sub     w7, w7, #1
    scvtf   s1, w7
    fmul    s1, s1, s0
    str     s1, [x1], #4
    lsr     w5, w5, #2
    subs    x6, x6, #1
    b.ne    .Lpq2_q
    subs    x4, x4, #1
    b.ne    .Lpq2_byte
    subs    x2, x2, #128
    b.ne    .Lpq2_blk
    ret

/* dequant_row_ptq1_0(x0=row, x1=out f32, x2=K): Prism PTQ1_0, 28 B / 128 values.
 * qs[24] + qh[2] + d f16. Element order: qs[0..15] -> 16*nn+m, qs[16..23] ->
 * 80+8*nn+m, qh -> 120+2*nn+h. Trit: q = (b * 3^nn) & 0xFF; xi = (q*3)>>8;
 * y = (xi - 1) * d  (ggml-quants.c dequantize_row_ptq1_0). */
dequant_row_ptq1_0:
    cbz     x2, .Lpq_early
    stp     x29, x30, [sp, #-16]!       /* .Lptq_byte is a bl'd leaf */
    mov     x29, sp
.Lptq_blk:
    mov     x10, x0                     /* block base */
    ldr     h3, [x0, #26]
    fcvt    s0, h3
    /* stage 1: qs[0..15], for n in 0..4 for m in 0..15  -> out[0..79] */
    mov     w11, #1
    mov     x4, #5
.Lptq_s1n:
    add     x6, x10, #0
    mov     x7, #16
.Lptq_s1m:
    bl      .Lptq_byte
    subs    x7, x7, #1
    b.ne    .Lptq_s1m
    mov     w12, #3
    mul     w11, w11, w12
    subs    x4, x4, #1
    b.ne    .Lptq_s1n
    /* stage 2: qs[16..23], for n in 0..4 for m in 0..7  -> out[80..119] */
    mov     w11, #1
    mov     x4, #5
.Lptq_s2n:
    add     x6, x10, #16
    mov     x7, #8
.Lptq_s2m:
    bl      .Lptq_byte
    subs    x7, x7, #1
    b.ne    .Lptq_s2m
    mov     w12, #3
    mul     w11, w11, w12
    subs    x4, x4, #1
    b.ne    .Lptq_s2n
    /* stage 3: qh, for n in 0..3 for h in 0..1  -> out[120..127] */
    mov     w11, #1
    mov     x4, #4
.Lptq_s3n:
    add     x6, x10, #24
    bl      .Lptq_byte
    bl      .Lptq_byte
    mov     w12, #3
    mul     w11, w11, w12
    subs    x4, x4, #1
    b.ne    .Lptq_s3n
    add     x0, x10, #28
    subs    x2, x2, #128
    b.ne    .Lptq_blk
    ldp     x29, x30, [sp], #16
    ret
/* x6=byte ptr, w11=3^nn, s0=d; advances x6 and x1 */
.Lptq_byte:
    ldrb    w5, [x6], #1
    mul     w5, w5, w11
    and     w5, w5, #0xFF
    mov     w12, #3                     /* not w7: x7 is the loop counter */
    mul     w5, w5, w12
    lsr     w5, w5, #8
    sub     w5, w5, #1
    scvtf   s1, w5
    fmul    s1, s1, s0
    str     s1, [x1], #4
    ret

.Lpq_early:
    ret

dequant_row_iq1_m:
    cbz     x2, .Lq1m_done
    adrl    x3, iq1s_grid
    movz    w15, #0x3e00, lsl #16       /* 0.125f */
.Lq1m_blk:
    ldrh    w4, [x0, #48]               /* sc[0] */
    ldrh    w5, [x0, #50]               /* sc[1] */
    ldrh    w6, [x0, #52]               /* sc[2] */
    ldrh    w7, [x0, #54]               /* sc[3] */
    /* scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0xF0) | ((sc2 >> 4) & 0xF00) | (sc3 & 0xF000) */
    lsr     w8, w4, #12
    lsr     w9, w5, #8
    and     w9, w9, #0xf0
    orr     w8, w8, w9
    lsr     w9, w6, #4
    and     w9, w9, #0xf00
    orr     w8, w8, w9
    and     w9, w7, #0xf000
    orr     w8, w8, w9
    fmov    h1, w8
    fcvt    s0, h1                      /* d */
    add     x10, x0, #0                 /* qs cursor (4 per ib) */
    add     x11, x0, #32                /* qh cursor (2 per ib) */
    mov     w9, #0                      /* ib 0..7 */
.Lq1m_ib:
    lsr     w13, w9, #1
    add     x14, x0, #48
    ldrh    w13, [x14, x13, lsl #1]     /* sc_pair = sc[ib/2] */
    and     w14, w9, #1
    add     w14, w14, w14, lsl #1       /* 3*half */
    lsl     w14, w14, #1                /* 6*half */
    lsr     w4, w13, w14
    and     w4, w4, #7
    lsl     w4, w4, #1
    add     w4, w4, #1
    scvtf   s1, w4
    fmul    s1, s0, s1                  /* dl1 */
    add     w4, w14, #3
    lsr     w4, w13, w4
    and     w4, w4, #7
    lsl     w4, w4, #1
    add     w4, w4, #1
    scvtf   s4, w4
    fmul    s4, s0, s4                  /* dl2 */
    ldrb    w5, [x11], #1               /* qh[2*ib] */
    ldrb    w6, [x11], #1               /* qh[2*ib+1] */
    /* l=0: idx0 = qs0 | ((qh0 << 8) & 0x700), delta from qh0 bit 3, dl1 */
    ldrb    w7, [x10], #1
    lsl     w8, w5, #8
    and     w8, w8, #0x700
    orr     w7, w7, w8
    add     x12, x3, x7, lsl #3
    fmov    s2, w15
    tst     w5, #0x08
    b.eq    4f
    fneg    s2, s2
4:
    grid_q1 s2, s1
    /* l=1: idx1 = qs1 | ((qh0 << 4) & 0x700), delta from qh0 bit 7, dl1 */
    ldrb    w7, [x10], #1
    lsl     w8, w5, #4
    and     w8, w8, #0x700
    orr     w7, w7, w8
    add     x12, x3, x7, lsl #3
    fmov    s2, w15
    tst     w5, #0x80
    b.eq    5f
    fneg    s2, s2
5:
    grid_q1 s2, s1
    /* l=2: idx2 = qs2 | ((qh1 << 8) & 0x700), delta from qh1 bit 3, dl2 */
    ldrb    w7, [x10], #1
    lsl     w8, w6, #8
    and     w8, w8, #0x700
    orr     w7, w7, w8
    add     x12, x3, x7, lsl #3
    fmov    s2, w15
    tst     w6, #0x08
    b.eq    6f
    fneg    s2, s2
6:
    grid_q1 s2, s4
    /* l=3: idx3 = qs3 | ((qh1 << 4) & 0x700), delta from qh1 bit 7, dl2 */
    ldrb    w7, [x10], #1
    lsl     w8, w6, #4
    and     w8, w8, #0x700
    orr     w7, w7, w8
    add     x12, x3, x7, lsl #3
    fmov    s2, w15
    tst     w6, #0x80
    b.eq    7f
    fneg    s2, s2
7:
    grid_q1 s2, s4
    add     w9, w9, #1
    cmp     w9, #8
    b.ne    .Lq1m_ib
    add     x0, x0, #56
    subs    x2, x2, #256
    b.ne    .Lq1m_blk
.Lq1m_done:
    ret

/* x0=row, x1=out, x2=K (multiple of 256). */
dequant_row_iq2_xxs:
    cbz     x2, .Lq2x_done
    adrl    x3, iq2xxs_grid
    adrl    x4, ksigns_iq2xs
    movz    w15, #0x3f00, lsl #16       /* 0.5f */
    movz    w14, #0x3e80, lsl #16       /* 0.25f */
.Lq2x_blk:
    ldrh    w5, [x0]
    fmov    h1, w5
    fcvt    s0, h1                      /* d */
    add     x5, x0, #2                  /* qs[32] = 8 x (a0, a1) */
    mov     w7, #8
.Lq2x_ib:
    ldr     w8, [x5]                    /* a0: 4 grid indices */
    ldr     w9, [x5, #4]                /* a1: scale nibble + 4 sign indices */
    add     x5, x5, #8
    lsr     w10, w9, #28
    scvtf   s2, w10
    fmov    s4, w15
    fadd    s2, s2, s4                  /* fl(0.5 + scale) */
    fmul    s2, s0, s2                  /* fl(d * ...) */
    fmov    s4, w14
    fmul    s2, s2, s4                  /* fl(... * 0.25) = db */
    .irp l, 0, 1, 2, 3
    ubfx    w11, w8, #(8*\l), #8
    add     x12, x3, x11, lsl #3
    ubfx    w13, w9, #(7*\l), #7
    ldrb    w13, [x4, x13]
    grid_q2 s2, w13
    .endr
    subs    w7, w7, #1
    b.ne    .Lq2x_ib
    add     x0, x0, #66
    subs    x2, x2, #256
    b.ne    .Lq2x_blk
.Lq2x_done:
    ret

/* Two 8-value groups of IQ2_XS sharing the same db. */
    .macro q2s_pair db
    .irp l, 0, 1
    ldrh    w10, [x5], #2
    and     w11, w10, #511
    add     x12, x3, x11, lsl #3
    lsr     w13, w10, #9
    ldrb    w13, [x4, x13]
    grid_q2 \db, w13
    .endr
    .endm

/* x0=row, x1=out, x2=K (multiple of 256). */
dequant_row_iq2_xs:
    cbz     x2, .Lq2s_done
    adrl    x3, iq2xs_grid
    adrl    x4, ksigns_iq2xs
    movz    w15, #0x3f00, lsl #16       /* 0.5f */
    movz    w14, #0x3e80, lsl #16       /* 0.25f */
.Lq2s_blk:
    ldrh    w5, [x0]
    fmov    h1, w5
    fcvt    s0, h1                      /* d */
    add     x5, x0, #2                  /* qs[32] u16 */
    add     x6, x0, #66                 /* scales[8] */
    mov     w7, #8
.Lq2s_ib:
    ldrb    w8, [x6], #1                /* scales[ib] */
    and     w9, w8, #15
    scvtf   s2, w9
    fmov    s4, w15
    fadd    s2, s2, s4
    fmul    s2, s0, s2
    fmov    s4, w14
    fmul    s2, s2, s4                  /* db0 (l = 0, 1) */
    lsr     w9, w8, #4
    scvtf   s5, w9
    fmov    s4, w15
    fadd    s5, s5, s4
    fmul    s5, s0, s5
    fmov    s4, w14
    fmul    s5, s5, s4                  /* db1 (l = 2, 3) */
    q2s_pair s2
    q2s_pair s5
    subs    w7, w7, #1
    b.ne    .Lq2s_ib
    add     x0, x0, #74
    subs    x2, x2, #256
    b.ne    .Lq2s_blk
.Lq2s_done:
    ret


/* ---------------------------------------------------------------------------
 * IQ matmuls (x is packed Q8_0: K int8 codes then K/32 fp32 scales).
 * Accumulation order (the arm64 engine spec; Metal mirrors it):
 *   per 32-value block b (ascending), xs_b = fl(xs[b]), xsum_b = xsum[b]:
 *     for l = 0..3 (8-value sub-groups inside the block):
 *       T  = exact integer sum of (signed grid code) * xq over the 8 values
 *       S  = fl(dl * xs_b)                dl = the sub-group's fp32 scale
 *       F  = fma(float(T), S, F)
 *   IQ1_S / IQ1_M (w = dl * (grid + delta)):
 *       M  = fl(dl * delta)               delta = ±0.125
 *       G  = fma(M, xsum_b, G)
 *   out = fl(F + G)   (IQ2_XXS / IQ2_XS: out = F)
 * F and G start at +0.0f. xsum_b = fl(xs_b * float(sum of the 32 xq)) is
 * computed on the stack first (nb = K/32 entries) for the IQ1 types.
 * ------------------------------------------------------------------------- */
    .macro dot8_q1 tacc
    mov     \tacc, #0
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    sbfx    x25, x23, #(8*\j), #8
    ldrsb   w26, [x10], #1
    madd    \tacc, w25, w26, \tacc
    .endr
    .endm

    .macro dot8_q2 tacc, signs
    mov     \tacc, #0
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    ubfx    x25, x23, #(8*\j), #8
    ldrsb   w26, [x10], #1
    tst     \signs, #(1 << \j)
    b.eq    6f
    neg     w25, w25
6:
    madd    \tacc, w25, w26, \tacc
    .endr
    .endm

    .macro xsum_buf
    lsr     x6, x4, #5
    lsl     x7, x6, #2
    add     x7, x7, #15
    bic     x7, x7, #15
    sub     sp, sp, x7
    mov     x9, x1
    mov     x13, sp
    add     x14, x1, x4
    mov     x11, x6
1:
    mov     w10, #32
    mov     w12, #0
2:
    ldrsb   w15, [x9], #1
    add     w12, w12, w15
    subs    w10, w10, #1
    b.ne    2b
    ldr     s1, [x14], #4
    scvtf   s2, w12
    fmul    s2, s2, s1
    str     s2, [x13], #4
    subs    x11, x11, #1
    b.ne    1b
    .endm

/* x0=W, x1=packed x, x2=out, x3=rows, x4=K (multiple of 256). */
matmul_iq1_s:
    cbz     x3, .Lq1sm_ret
    xsum_buf
    adrl    x8, iq1s_grid
    movz    w16, #0x3e00, lsl #16
    fmov    s7, w16                     /* 0.125f */
    lsr     x17, x4, #8                 /* blocks of 256 */
    mov     x18, #50
    mul     x18, x17, x18               /* row stride */
.Lq1sm_row:
    mov     x9, x0
    mov     x10, x1
    add     x11, x1, x4
    mov     x12, sp
    fmov    s0, wzr
    fmov    s1, wzr
    mov     x5, x17
.Lq1sm_blk:
    ldrh    w16, [x9]
    fmov    h3, w16
    fcvt    s2, h3                      /* d */
    add     x13, x9, #2                 /* qs */
    add     x15, x9, #34                /* qh */
    mov     w19, #8
.Lq1sm_ib:
    ldrh    w16, [x15], #2              /* qh[ib] */
    ubfx    w20, w16, #12, #3
    lsl     w20, w20, #1
    add     w20, w20, #1
    scvtf   s3, w20
    fmul    s3, s2, s3                  /* dl */
    fmov    s4, s7
    tst     w16, #0x8000
    b.eq    2f
    fneg    s4, s4                      /* delta */
2:
    ldr     s5, [x11], #4               /* xs_b */
    fmul    s5, s3, s5                  /* S = fl(dl * xs_b) */
    fmul    s6, s3, s4                  /* M = fl(dl * delta) */
    ldr     s10, [x12], #4              /* xsum_b */
    .irp l, 0, 1, 2, 3
    ldrb    w22, [x13], #1
    ubfx    w27, w16, #(3*\l), #3
    orr     w22, w22, w27, lsl #8
    add     x22, x8, x22, lsl #3
    ldr     x23, [x22]
    dot8_q1 w24
    scvtf   s11, w24
    fmadd   s0, s11, s5, s0
    fmadd   s1, s6, s10, s1
    .endr
    subs    w19, w19, #1
    b.ne    .Lq1sm_ib
    add     x9, x9, #50
    subs    x5, x5, #1
    b.ne    .Lq1sm_blk
    fadd    s0, s0, s1
    str     s0, [x2], #4
    add     x0, x0, x18
    subs    x3, x3, #1
    b.ne    .Lq1sm_row
    add     sp, sp, x7
.Lq1sm_ret:
    ret

/* One IQ1_M 8-value group: qh byte \qhreg, index shift \sh, delta bit \bit,
 * scale register \dlreg; xs_b in s5, xsum_b in s10. */
    .macro iq1m_l qhreg, sh, bit, dlreg
    ldrb    w22, [x13], #1
    lsl     w27, \qhreg, #\sh
    and     w27, w27, #0x700
    orr     w22, w22, w27
    add     x22, x8, x22, lsl #3
    ldr     x23, [x22]
    fmov    s4, s7
    tst     \qhreg, #\bit
    b.eq    5f
    fneg    s4, s4
5:
    dot8_q1 w24
    fmul    s9, \dlreg, s5              /* S = fl(dl * xs_b) */
    scvtf   s11, w24
    fmadd   s0, s11, s9, s0
    fmul    s12, \dlreg, s4             /* M = fl(dl * delta) */
    fmadd   s1, s12, s10, s1
    .endm

/* x0=W, x1=packed x, x2=out, x3=rows, x4=K (multiple of 256). */
matmul_iq1_m:
    cbz     x3, .Lq1mm_ret
    xsum_buf
    adrl    x8, iq1s_grid
    movz    w16, #0x3e00, lsl #16
    fmov    s7, w16
    lsr     x17, x4, #8
    mov     x18, #56
    mul     x18, x17, x18
.Lq1mm_row:
    mov     x9, x0
    mov     x10, x1
    add     x11, x1, x4
    mov     x12, sp
    fmov    s0, wzr
    fmov    s1, wzr
    mov     x5, x17
.Lq1mm_blk:
    ldrh    w16, [x9, #48]
    ldrh    w28, [x9, #50]
    ldrh    w20, [x9, #52]
    ldrh    w21, [x9, #54]
    lsr     w22, w16, #12
    lsr     w23, w28, #8
    and     w23, w23, #0xf0
    orr     w22, w22, w23
    lsr     w23, w20, #4
    and     w23, w23, #0xf00
    orr     w22, w22, w23
    and     w23, w21, #0xf000
    orr     w22, w22, w23
    fmov    h3, w22
    fcvt    s2, h3                      /* d */
    mov     x13, x9                     /* qs[32] */
    add     x15, x9, #32                /* qh[16] */
    mov     w19, #0                     /* ib = 0..7 */
.Lq1mm_ib:
    lsr     w22, w19, #1
    and     w22, w22, #3
    add     w22, w22, w22
    add     x22, x9, x22
    ldrh    w22, [x22, #48]             /* sc[ib/2] */
    and     w23, w19, #1
    add     w23, w23, w23, lsl #1
    lsl     w23, w23, #1                /* 6*half */
    lsr     w24, w22, w23
    and     w24, w24, #7
    lsl     w24, w24, #1
    add     w24, w24, #1
    scvtf   s3, w24
    fmul    s3, s2, s3                  /* dl1 */
    add     w24, w23, #3
    lsr     w24, w22, w24
    and     w24, w24, #7
    lsl     w24, w24, #1
    add     w24, w24, #1
    scvtf   s8, w24
    fmul    s8, s2, s8                  /* dl2 */
    ldrb    w16, [x15], #1              /* qh[2*ib] */
    ldrb    w6, [x15], #1               /* qh[2*ib+1] */
    ldr     s5, [x11], #4               /* xs_b */
    ldr     s10, [x12], #4              /* xsum_b */
    iq1m_l  w16, 8, 0x08, s3
    iq1m_l  w16, 4, 0x80, s3
    iq1m_l  w6, 8, 0x08, s8
    iq1m_l  w6, 4, 0x80, s8
    add     w19, w19, #1
    cmp     w19, #8
    b.ne    .Lq1mm_ib
    add     x9, x9, #56
    subs    x5, x5, #1
    b.ne    .Lq1mm_blk
    fadd    s0, s0, s1
    str     s0, [x2], #4
    add     x0, x0, x18
    subs    x3, x3, #1
    b.ne    .Lq1mm_row
    add     sp, sp, x7
.Lq1mm_ret:
    ret

/* x0=W, x1=packed x, x2=out, x3=rows, x4=K (multiple of 256). */
matmul_iq2_xxs:
    cbz     x3, .Lq2xm_ret
    adrl    x8, iq2xxs_grid
    adrl    x16, ksigns_iq2xs
    movz    w17, #0x3f00, lsl #16
    fmov    s7, w17                     /* 0.5f */
    movz    w17, #0x3e80, lsl #16
    fmov    s8, w17                     /* 0.25f */
    lsr     x17, x4, #8
    mov     x18, #66
    mul     x18, x17, x18
.Lq2xm_row:
    mov     x9, x0
    mov     x10, x1
    add     x11, x1, x4
    fmov    s0, wzr
    mov     x5, x17
.Lq2xm_blk:
    ldrh    w20, [x9]
    fmov    h3, w20
    fcvt    s2, h3                      /* d */
    add     x13, x9, #2                 /* qs = 8 x (a0, a1) */
    mov     w19, #8
.Lq2xm_ib:
    ldr     w21, [x13]                  /* a0 */
    ldr     w28, [x13, #4]              /* a1 */
    add     x13, x13, #8
    lsr     w23, w28, #28
    scvtf   s3, w23
    fadd    s3, s3, s7
    fmul    s3, s2, s3
    fmul    s3, s3, s8                  /* db */
    ldr     s5, [x11], #4               /* xs_b */
    fmul    s3, s3, s5                  /* S = fl(db * xs_b) */
    .irp l, 0, 1, 2, 3
    ubfx    w24, w21, #(8*\l), #8
    add     x22, x8, x24, lsl #3
    ldr     x23, [x22]
    ubfx    w27, w28, #(7*\l), #7
    ldrb    w27, [x16, w27, uxtw]
    dot8_q2 w24, w27
    scvtf   s11, w24
    fmadd   s0, s11, s3, s0
    .endr
    subs    w19, w19, #1
    b.ne    .Lq2xm_ib
    add     x9, x9, #66
    subs    x5, x5, #1
    b.ne    .Lq2xm_blk
    str     s0, [x2], #4
    add     x0, x0, x18
    subs    x3, x3, #1
    b.ne    .Lq2xm_row
.Lq2xm_ret:
    ret

/* x0=W, x1=packed x, x2=out, x3=rows, x4=K (multiple of 256). */
matmul_iq2_xs:
    cbz     x3, .Lq2sm_ret
    adrl    x8, iq2xs_grid
    adrl    x16, ksigns_iq2xs
    movz    w17, #0x3f00, lsl #16
    fmov    s7, w17
    movz    w17, #0x3e80, lsl #16
    fmov    s8, w17
    lsr     x17, x4, #8
    mov     x18, #74
    mul     x18, x17, x18
.Lq2sm_row:
    mov     x9, x0
    mov     x10, x1
    add     x11, x1, x4
    fmov    s0, wzr
    mov     x5, x17
.Lq2sm_blk:
    ldrh    w20, [x9]
    fmov    h3, w20
    fcvt    s2, h3
    add     x13, x9, #2                 /* qs[32] u16 */
    add     x15, x9, #66                /* scales[8] */
    mov     w19, #8
.Lq2sm_ib:
    ldrb    w20, [x15], #1
    and     w21, w20, #15
    scvtf   s3, w21
    fadd    s3, s3, s7
    fmul    s3, s2, s3
    fmul    s3, s3, s8                  /* db0 (l=0,1) */
    lsr     w21, w20, #4
    scvtf   s4, w21
    fadd    s4, s4, s7
    fmul    s4, s2, s4
    fmul    s4, s4, s8                  /* db1 (l=2,3) */
    ldr     s5, [x11], #4               /* xs_b */
    fmul    s3, s3, s5                  /* S0 */
    fmul    s4, s4, s5                  /* S1 */
    .irp l, 0, 1, 2, 3
    ldrh    w24, [x13], #2
    and     w25, w24, #511
    add     x22, x8, x25, lsl #3
    ldr     x23, [x22]
    lsr     w27, w24, #9
    ldrb    w27, [x16, w27, uxtw]
    dot8_q2 w24, w27
    scvtf   s11, w24
    .if \l < 2
    fmadd   s0, s11, s3, s0
    .else
    fmadd   s0, s11, s4, s0
    .endif
    .endr
    subs    w19, w19, #1
    b.ne    .Lq2sm_ib
    add     x9, x9, #74
    subs    x5, x5, #1
    b.ne    .Lq2sm_blk
    str     s0, [x2], #4
    add     x0, x0, x18
    subs    x3, x3, #1
    b.ne    .Lq2sm_row
.Lq2sm_ret:
    ret


/* ---------------------------------------------------------------------------
 * DeltaNet single-head recurrence (Gated DeltaNet, dk = 128).
 * gdn_rec_head(x0=S, x1=q, x2=k, x3=v, x4=out, s0=beta, s1=eg)
 *   S: 128 x 128 float32 row-major (row i = k index, column j = v index, row
 *      stride 512 B), updated in place. q, k, v, out: 128 float32 each.
 *      eg = exp(g) is passed in by the caller.
 * Spec (float32; columns in chunks of 4, rows i ascending):
 *   S[i][j]  = fl(S[i][j] * eg)
 *   mem[j]   = fma(k[i], S[i][j], mem[j])        i = 0..127 from +0.0f
 *   delta[j] = fl(fl(v[j] - mem[j]) * beta)
 *   S[i][j]  = fma(k[i], delta[j], S[i][j])
 *   out[j]   = fl(sum_i fma(q[i], S[i][j])) * fl(1/sqrt(128))
 * Clobbers x0-x11, v0-v4, v8, v9, NZCV.
 * ------------------------------------------------------------------------- */
gdn_rec_head:
    mov     x10, x2                     /* k base */
    mov     x11, x1                     /* q base */
    adrl    x5, gdn_inv_sqrt128
    ldr     s9, [x5]
    dup     v9.4s, v9.s[0]
    dup     v2.4s, v1.s[0]              /* eg (s1) */
    dup     v8.4s, v0.s[0]              /* beta (s0) */
    mov     x5, #0                      /* chunk 0..31 (4 columns) */
.Lgdn_chunk:
    lsl     x6, x5, #4                  /* column byte offset */
    add     x7, x0, x6
    movi    v0.4s, #0                   /* mem */
    mov     x8, x7
    mov     x2, x10
    mov     x9, #128
.Lgdn_p1:
    ldr     q1, [x8]
    fmul    v1.4s, v1.4s, v2.4s
    str     q1, [x8]
    ldr     s3, [x2], #4
    dup     v3.4s, v3.s[0]
    fmla    v0.4s, v3.4s, v1.4s
    add     x8, x8, #512
    subs    x9, x9, #1
    b.ne    .Lgdn_p1
    add     x8, x3, x6
    ldr     q4, [x8]
    fsub    v4.4s, v4.4s, v0.4s
    fmul    v0.4s, v4.4s, v8.4s         /* delta */
    mov     x8, x7
    mov     x2, x10
    mov     x9, #128
.Lgdn_p2:
    ldr     q1, [x8]
    ldr     s3, [x2], #4
    dup     v3.4s, v3.s[0]
    fmla    v1.4s, v3.4s, v0.4s
    str     q1, [x8]
    add     x8, x8, #512
    subs    x9, x9, #1
    b.ne    .Lgdn_p2
    movi    v4.4s, #0
    mov     x8, x7
    mov     x2, x11
    mov     x9, #128
.Lgdn_p3:
    ldr     q1, [x8]
    ldr     s3, [x2], #4
    dup     v3.4s, v3.s[0]
    fmla    v4.4s, v3.4s, v1.4s
    add     x8, x8, #512
    subs    x9, x9, #1
    b.ne    .Lgdn_p3
    fmul    v4.4s, v4.4s, v9.4s
    add     x8, x4, x6
    str     q4, [x8]
    add     x5, x5, #1
    cmp     x5, #32
    b.ne    .Lgdn_chunk
    ret

/* ---------------------------------------------------------------------------
 * q4exp_expf(s0) -> s0: fast_expf on a scalar (duplicated to 4 lanes).
 * Tail-calls the shared fast_expf (shared/arm64/math.S); clobbers v0-v6, x9.
 * ------------------------------------------------------------------------- */
q4exp_expf:
    dup     v0.4s, v0.s[0]
    b       fast_expf

/* ---------------------------------------------------------------------------
 * 4-tap conv1d + SiLU (Gated DeltaNet conv and PLE conv share the shape).
 * conv1d_silu(x0=seq, x1=w, x2=out, x3=C)
 *   seq: 4 x C float32, oldest first (seq[k*C + c]); w: C x 4 float32
 *        (w[c*4 + k]); out: C float32.
 * Spec (float32, per channel c):
 *   acc = fma(seq[3][c], w[c][3], fma(seq[2][c], w[c][2],
 *             fma(seq[1][c], w[c][1], fma(seq[0][c], w[c][0], +0.0f))))
 *   e   = fl(fast_expf(-acc))
 *   out[c] = fl(acc * fl(1 / fl(1 + e)))
 * Clobbers x4-x12, s0-s3, s8, v0-v6, NZCV; preserves x30 via the stack.
 * ------------------------------------------------------------------------- */
conv1d_silu:
    str     x30, [sp, #-16]!            /* bl inside: keep LR */
    cbz     x3, .Lconv_ret
    mov     x4, #0                      /* c */
    lsl     x5, x3, #2                  /* C*4 bytes: seq row stride */
.Lconv_loop:
    lsl     x6, x4, #2                  /* 4*c bytes */
    lsl     x7, x4, #4                  /* 16*c bytes */
    add     x8, x0, x6                  /* &seq[0][c] */
    add     x10, x1, x7                 /* &w[c][0] */
    fmov    s8, wzr                     /* acc */
    mov     x11, #4
.Lconv_k:
    ldr     s1, [x8]
    ldr     s2, [x10], #4
    fmadd   s8, s1, s2, s8
    add     x8, x8, x5
    subs    x11, x11, #1
    b.ne    .Lconv_k
    fneg    s0, s8
    bl      q4exp_expf                  /* s0 = e = exp(-acc) */
    movz    w12, #0x3f80, lsl #16
    fmov    s2, w12                     /* 1.0f */
    fadd    s1, s0, s2                  /* 1 + e */
    fdiv    s1, s2, s1                  /* 1 / (1 + e) */
    fmul    s1, s8, s1                  /* acc * sigmoid(acc) */
    str     s1, [x2, x6]
    add     x4, x4, #1
    cmp     x4, x3
    b.ne    .Lconv_loop
.Lconv_ret:
    ldr     x30, [sp], #16
    ret


/* ---------------------------------------------------------------------------
 * RMSNorm with weight, float32.
 * rmsnorm_f32(x0=x, x1=w, x2=out, x3=n, s0=eps)
 * Spec (float32, sequential ascending i):
 *   s = fma(x[i], x[i], s) from +0.0f
 *   mean = fl(s / float(n)); inv = fl(1 / fl(sqrt(fl(mean + eps))))
 *   out[i] = fl(fl(x[i] * inv) * w[i])
 * Clobbers x4-x8, s0-s3, s8, s9, NZCV.
 * ------------------------------------------------------------------------- */
rmsnorm_f32:
    cbz     x3, .Lrms_ret
    mov     x5, x0                      /* x base */
    fmov    s8, wzr
    mov     x4, x0
    mov     x6, x3
.Lrms_sum:
    ldr     s1, [x4], #4
    fmadd   s8, s1, s1, s8
    subs    x6, x6, #1
    b.ne    .Lrms_sum
    scvtf   s2, w3                      /* float(n) */
    fdiv    s3, s8, s2                  /* mean */
    fadd    s3, s3, s0
    fsqrt   s3, s3
    movz    w7, #0x3f80, lsl #16
    fmov    s2, w7                      /* 1.0f */
    fdiv    s9, s2, s3                  /* inv */
    mov     x4, x5
    mov     x7, x1
    mov     x8, x2
    mov     x6, x3
.Lrms_out:
    ldr     s1, [x4], #4
    fmul    s1, s1, s9
    ldr     s2, [x7], #4
    fmul    s1, s1, s2
    str     s1, [x8], #4
    subs    x6, x6, #1
    b.ne    .Lrms_out
.Lrms_ret:
    ret


/* ---------------------------------------------------------------------------
 * MoE routing: softmax over E logits, stable top-8, renormalized weights.
 * moe_route(x0=logits (f32 E), x1=sel (u32 8), x2=w (f32 8), x3=E)
 * Spec (float32):
 *   mx = max(logits)                                   (first occurrence)
 *   p[i] = fl(fast_expf(fl(logits[i] - mx)))
 *   sum = fl(sum + p[i]) over i ascending from +0.0f; p[i] = fl(p[i] / sum)
 *   sel[k]: k = 0..7, argmax over unused entries, strict >, lowest index wins
 *           (chosen entries are set to -1.0f)
 *   wsum = fl(sum of the 8 selected p) ascending; w[k] = fl(p[sel[k]] / wsum)
 * Uses a stack buffer for p (16-byte aligned); keeps LR around the expf calls.
 * Clobbers x4-x8, x10-x12, s0-s3, s7, s8, NZCV.
 * ------------------------------------------------------------------------- */
moe_route:
    str     x30, [sp, #-16]!
    lsl     x4, x3, #2
    add     x4, x4, #15
    bic     x4, x4, #15
    sub     sp, sp, x4
    /* mx */
    ldr     s7, [x0]
    mov     x5, #1
.Lmr_max:
    cmp     x5, x3
    b.hs    .Lmr_max_done
    ldr     s1, [x0, x5, lsl #2]
    fcmp    s1, s7
    b.le    .Lmr_max_next
    fmov    s7, s1
.Lmr_max_next:
    add     x5, x5, #1
    b       .Lmr_max
.Lmr_max_done:
    /* p[i] = exp(logits[i] - mx), sum */
    fmov    s8, wzr
    mov     x5, #0
.Lmr_exp:
    ldr     s1, [x0, x5, lsl #2]
    fsub    s0, s1, s7
    bl      q4exp_expf
    str     s0, [sp, x5, lsl #2]
    fadd    s8, s8, s0
    add     x5, x5, #1
    cmp     x5, x3
    b.ne    .Lmr_exp
    /* p[i] /= sum */
    mov     x5, #0
.Lmr_norm:
    ldr     s1, [sp, x5, lsl #2]
    fdiv    s1, s1, s8
    str     s1, [sp, x5, lsl #2]
    add     x5, x5, #1
    cmp     x5, x3
    b.ne    .Lmr_norm
    /* top-8 selection */
    mov     x6, #0
.Lmr_sel:
    movz    w12, #0xbf80, lsl #16       /* -1.0f */
    fmov    s0, w12
    mov     x10, #0
    mov     x11, #0
.Lmr_scan:
    ldr     s1, [sp, x11, lsl #2]
    fcmp    s1, s0
    b.le    .Lmr_scan_next
    fmov    s0, s1
    mov     x10, x11
.Lmr_scan_next:
    add     x11, x11, #1
    cmp     x11, x3
    b.ne    .Lmr_scan
    str     w10, [x1, x6, lsl #2]
    str     s0, [x2, x6, lsl #2]
    fmov    s2, w12
    str     s2, [sp, x10, lsl #2]
    add     x6, x6, #1
    cmp     x6, #8
    b.ne    .Lmr_sel
    /* renormalize w */
    fmov    s3, wzr
    mov     x6, #0
.Lmr_wsum:
    ldr     s1, [x2, x6, lsl #2]
    fadd    s3, s3, s1
    add     x6, x6, #1
    cmp     x6, #8
    b.ne    .Lmr_wsum
    mov     x6, #0
.Lmr_wnorm:
    ldr     s1, [x2, x6, lsl #2]
    fdiv    s1, s1, s3
    str     s1, [x2, x6, lsl #2]
    add     x6, x6, #1
    cmp     x6, #8
    b.ne    .Lmr_wnorm
    add     sp, sp, x4
    ldr     x30, [sp], #16
    ret


/* ---------------------------------------------------------------------------
 * GGML-layout Q8_0 matmul (weights stay in the in-file block layout).
 * matmul_q8_0_ggml(x0=W, x1=packed Q8_0 x, x2=out, x3=rows, x4=K)
 *   W rows: K/32 blocks of 34 bytes: d f16, 32 int8 codes.
 *   x: K int8 codes then K/32 fp32 scales (arm64 engine layout).
 * Spec (float32; 32-value blocks ascending, F from +0.0f):
 *   T = exact integer sum of q[j] * xq[j] over the block
 *   S = fl(d * xs_b);  F = fma(float(T), S, F);  out = F
 * Clobbers x5-x15, s0-s3, NZCV.
 * ------------------------------------------------------------------------- */
matmul_q8_0_ggml:
    cbz     x3, .Lm8_ret
    lsr     x5, x4, #5                  /* nb = K/32 */
    mov     x6, #34
    mul     x6, x5, x6                  /* row stride */
.Lm8_row:
    mov     x7, x0
    mov     x8, x1
    add     x9, x1, x4
    fmov    s0, wzr
    mov     x10, x5
.Lm8_blk:
    ldrh    w11, [x7]
    fmov    h1, w11
    fcvt    s1, h1                      /* d */
    mov     w13, #0                     /* T */
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    ldrsb   w14, [x7, #(2+\j)]
    ldrsb   w15, [x8], #1
    madd    w13, w14, w15, w13
    .endr
    ldr     s2, [x9], #4
    fmul    s2, s1, s2
    scvtf   s3, w13
    fmadd   s0, s3, s2, s0
    add     x7, x7, #34
    subs    x10, x10, #1
    b.ne    .Lm8_blk
    str     s0, [x2], #4
    add     x0, x0, x6
    subs    x3, x3, #1
    b.ne    .Lm8_row
.Lm8_ret:
    ret


/* ---------------------------------------------------------------------------
 * float32-activation gemvs (router, PLE key/value, indexer).
 * matmul_f32(x0=W, x1=x, x2=out, x3=rows, x4=K):  W rows of K float32.
 * matmul_bf16(x0=W, x1=x, x2=out, x3=rows, x4=K): W rows of K bf16
 *   (u16 << 16 as float32 bits).
 * Spec (float32, sequential k ascending, F from +0.0f):
 *   F = fma(w[r][k], x[k], F); out[r] = F
 * Clobbers x5-x9, s0-s2, NZCV.
 * ------------------------------------------------------------------------- */
matmul_f32:
    cbz     x3, .Lmf_ret
    lsl     x5, x4, #2
.Lmf_row:
    mov     x6, x0
    mov     x7, x1
    fmov    s0, wzr
    mov     x8, x4
.Lmf_k:
    ldr     s1, [x6], #4
    ldr     s2, [x7], #4
    fmadd   s0, s1, s2, s0
    subs    x8, x8, #1
    b.ne    .Lmf_k
    str     s0, [x2], #4
    add     x0, x0, x5
    subs    x3, x3, #1
    b.ne    .Lmf_row
.Lmf_ret:
    ret

matmul_bf16:
    cbz     x3, .Lmb_ret
    lsl     x5, x4, #1
.Lmb_row:
    mov     x6, x0
    mov     x7, x1
    fmov    s0, wzr
    mov     x8, x4
.Lmb_k:
    ldrh    w9, [x6], #2
    lsl     w9, w9, #16
    fmov    s1, w9
    ldr     s2, [x7], #4
    fmadd   s0, s1, s2, s0
    subs    x8, x8, #1
    b.ne    .Lmb_k
    str     s0, [x2], #4
    add     x0, x0, x5
    subs    x3, x3, #1
    b.ne    .Lmb_row
.Lmb_ret:
    ret


/* matmul_f16(x0=W, x1=x, x2=out, x3=rows, x4=K): W rows of K f16.
 * Spec (float32, sequential k ascending, F from +0.0f):
 *   F = fma(w[r][k], x[k], F); out[r] = F
 * Clobbers x5-x9, s0-s2, NZCV.
 * ------------------------------------------------------------------------- */
matmul_f16:
    cbz     x3, .Lmh_ret
    lsl     x5, x4, #1
.Lmh_row:
    mov     x6, x0
    mov     x7, x1
    fmov    s0, wzr
    mov     x8, x4
.Lmh_k:
    ldrh    w9, [x6], #2
    fmov    h1, w9
    fcvt    s1, h1
    ldr     s2, [x7], #4
    fmadd   s0, s1, s2, s0
    subs    x8, x8, #1
    b.ne    .Lmh_k
    str     s0, [x2], #4
    add     x0, x0, x5
    subs    x3, x3, #1
    b.ne    .Lmh_row
.Lmh_ret:
    ret


/* sc_byte(lo_off, lo_shift, mask, hi_off, dst_off):
 *   [sp, #dst_off] = (([sp, #lo_off] >> lo_shift) & mask) |
 *                    (([sp, #hi_off] >> 2) & 0x30)
 * Clobbers w5, w6. */
    .macro sc_byte_lo off, shift, mask, dst_off
    ldrb    w5, [sp, #\off]
    lsr     w5, w5, #\shift
    and     w5, w5, #\mask
    strb    w5, [sp, #\dst_off]
    .endm

/* sc_byte(lo_off, lo_shift, mask, hi_off, dst_off):
 *   [sp, #dst_off] = (([sp, #lo_off] >> lo_shift) & mask) |
 *                    (([sp, #hi_off] >> 2) & 0x30)
 * Clobbers w5, w6. */
    .macro sc_byte lo_off, lo_shift, mask, hi_off, dst_off
    ldrb    w5, [sp, #\lo_off]
    lsr     w5, w5, #\lo_shift
    and     w5, w5, #\mask
    ldrb    w6, [sp, #\hi_off]
    lsr     w6, w6, #2
    and     w6, w6, #0x30
    orr     w5, w5, w6
    strb    w5, [sp, #\dst_off]
    .endm

/* ---------------------------------------------------------------------------
 * GGML K-quant dequant rows + unified float32-W x packed-Q8_0-x dot.
 *
 * dequant_row_q4_k_ggml(x0=row, x1=FP32 out, x2=K)   144 B / 256 values
 * dequant_row_q5_k_ggml(x0=row, x1=FP32 out, x2=K)   176 B / 256 values
 *   [0:2] d f16, [2:4] dmin f16, [4:16] 12 bytes of 8x6-bit s/m scales,
 *   [16:144] (Q4_K) or [48:176] (Q5_K) qs[128] (4 chunks of 32 B;
 *   chunk c = j>>1 holds sub-block 2c in its low nibble, 2c+1 in its high),
 *   Q5_K additionally has qh[32] at [16:48] (byte 16+k bit j).
 *   Spec (float32, matches scripts/qwen4_quants.py deq_q4_k / deq_q5_k):
 *     s[0..3] = sc[0..3] & 63, m[0..3] = sc[4..7] & 63
 *     s[4..7] = (sc[8..11] & 15) | ((sc[0..3] >> 6) << 4)
 *     m[4..7] = (sc[8..11] >> 4) | ((sc[4..7] >> 6) << 4)
 *     q = nibble (Q4_K) | (high bit << 4) (Q5_K)
 *     out[32*j + k] = fl(fl(fl(d * s[j]) * float(q)) - fl(dmin * m[j]))
 *
 * Clobbers x3-x15, s0-s4, NZCV; uses a 48-byte stack frame.
 * ------------------------------------------------------------------------- */
    .macro deq_kq_ggml q5, bsz
    sub     sp, sp, #48
    str     x30, [sp, #40]
.Lkq_hdr\@:
    ldr     h3, [x0], #2
    fcvt    s0, h3                      /* d */
    ldr     h3, [x0], #2
    fcvt    s1, h3                      /* dmin */
    /* decode sc[0..11] into s[8] at [sp], m[8] at [sp, #8] */
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
    ldrb    w5, [x0], #1
    strb    w5, [sp, #(16+\j)]
    .endr
    .irp j, 0, 1, 2, 3
    /* s[j] = sc[j] & 63 */
    sc_byte_lo (16+\j), 0, 63, \j
    /* s[j+4] = (sc[8+j] & 15) | ((sc[j] >> 6) << 4) */
    sc_byte (24+\j), 0, 15, (16+\j), (4+\j)
    /* m[j] = sc[4+j] & 63 */
    sc_byte_lo (20+\j), 0, 63, (8+\j)
    /* m[j+4] = (sc[8+j] >> 4) | ((sc[4+j] >> 6) << 4) */
    sc_byte (24+\j), 4, 15, (20+\j), (12+\j)
    .endr
    /* x0 now points to qh (Q5_K) or qs (Q4_K) */
    mov     x5, #0                      /* sub-block j = 0..7 */
.Lkq_blk\@:
    add     x3, sp, x5
    ldrb    w3, [x3]
    scvtf   s2, w3
    fmul    s2, s0, s2                 /* fl(d * s[j]) */
    add     x3, sp, #8
    add     x3, x3, x5
    ldrb    w3, [x3]
    scvtf   s3, w3
    fmul    s3, s1, s3                 /* fl(dmin * m[j]) */
    lsr     x4, x5, #1                  /* c = j >> 1 */
    and     x6, x5, #1                  /* half = j & 1 */
    lsl     x6, x6, #2                  /* half * 4 */
    mov     x11, x5                     /* 2*c + half = j */
    .if \q5
    mov     x7, x0                      /* qh[32] at row+16 */
    add     x8, x0, #32                 /* qs[128] at row+48 */
    .else
    mov     x7, x0
    mov     x8, x0
    .endif
    add     x8, x8, x4, lsl #5          /* &qs[32*c] */
    mov     x9, #0                      /* k = 0..31 */
.Lkq_val\@:
    ldrb    w10, [x8, x9]
    lsr     w10, w10, w6
    and     w10, w10, #15
    .if \q5
    ldrb    w12, [x7, x9]
    lsr     w12, w12, w11
    and     w12, w12, #1
    orr     w10, w10, w12, lsl #4
    .endif
    scvtf   s4, w10
    fmul    s4, s2, s4                 /* fl(fl(d*s[j]) * q) */
    fsub    s4, s4, s3                 /* - fl(dmin*m[j]) */
    str     s4, [x1], #4
    add     x9, x9, #1
    cmp     x9, #32
    b.ne    .Lkq_val\@
    add     x5, x5, #1
    cmp     x5, #8
    b.ne    .Lkq_blk\@
    add     x0, x0, #(\bsz - 16)        /* post-header -> next block start */
    subs    x2, x2, #256
    b.eq    .Lkq_done\@
    b       .Lkq_hdr\@
.Lkq_done\@:
    ldr     x30, [sp, #40]
    add     sp, sp, #48
    ret
    .endm

dequant_row_q4_k_ggml:
    deq_kq_ggml 0, 144

dequant_row_q5_k_ggml:
    deq_kq_ggml 1, 176

/* ---------------------------------------------------------------------------
 * Unified float32-W x packed-Q8_0-x dot (any K multiple of 32).
 * matmul_f32_q8_0(x0=W f32, x1=packed Q8_0 x, x2=out, x3=rows, x4=K)
 *   x: K int8 codes then K/32 fp32 scales (arm64 engine layout).
 * Spec (float32; 32-value blocks ascending, F from +0.0f):
 *   T_b = fma(W[r][32b+k], float(xq[32b+k]), T_b)  for k = 0..31 (from +0.0f)
 *   F   = fma(T_b, xs_b, F)
 *   out = F
 * Clobbers x5-x13, s0-s3, NZCV.
 * ------------------------------------------------------------------------- */
matmul_f32_q8_0:
    cbz     x3, .Lmfq_ret
    lsr     x13, x4, #5                 /* nb = K/32 */
    lsl     x6, x4, #2                  /* row stride in bytes */
    add     x5, x1, x4                  /* xs base */
.Lmfq_row:
    mov     x7, x0                      /* W row */
    mov     x8, x1                      /* codes */
    mov     x9, x5                      /* scales */
    fmov    s0, wzr                     /* F */
    mov     x11, x13                    /* nb */
.Lmfq_blk:
    fmov    s1, wzr                     /* T */
    mov     x10, #32
.Lmfq_k:
    ldr     s2, [x7], #4
    ldrsb   w12, [x8], #1
    scvtf   s3, w12
    fmadd   s1, s2, s3, s1
    subs    x10, x10, #1
    b.ne    .Lmfq_k
    ldr     s2, [x9], #4
    fmadd   s0, s1, s2, s0
    subs    x11, x11, #1
    b.ne    .Lmfq_blk
    str     s0, [x2], #4
    add     x0, x0, x6
    subs    x3, x3, #1
    b.ne    .Lmfq_row
.Lmfq_ret:
    ret

/* ---------------------------------------------------------------------------
 * Scalar / vector activations and head ops for the qwen4exp forward.
 *
 * q4exp_sigmoid(s0) -> s0:  fl(1.0f / fl(1.0f + expf(fl(-x))))
 * q4exp_silu(s0)     -> s0:  fl(x * sigmoid(x))
 * q4exp_softplus(s0) -> s0:  x > 20 ? x : fl(log_f64(1 + exp_f64(min(x,20))))
 *   Uses shared/arm64/math.S fast_expf / exp_f64 / log_f64; clobbers x9,
 *   v0-v6, NZCV (except where noted).
 * vec_*(x0=in, x1=out, x2=n): applies the scalar op elementwise.
 * ------------------------------------------------------------------------- */
q4exp_sigmoid:
    str     x30, [sp, #-16]!
    fneg    s0, s0
    bl      q4exp_expf
    movz    w9, #0x3f80, lsl #16            /* 1.0f */
    fmov    s2, w9
    fadd    s1, s2, s0                      /* 1 + exp(-x) */
    fdiv    s0, s2, s1
    ldr     x30, [sp], #16
    ret

q4exp_silu:
    str     x30, [sp, #-16]!
    str     s0, [sp, #8]
    bl      q4exp_sigmoid
    ldr     s1, [sp, #8]
    fmul    s0, s0, s1
    ldr     x30, [sp], #16
    ret

q4exp_softplus:
    str     x30, [sp, #-16]!
    movz    w9, #0x41a0, lsl #16            /* 20.0f */
    fmov    s1, w9
    fcmp    s0, s1
    b.gt    .Lsp_ret
    fmin    s0, s0, s1
    fcvt    d0, s0
    bl      exp_f64
    movz    x9, #0x3ff0, lsl #48            /* 1.0 double */
    fmov    d1, x9
    fadd    d0, d0, d1
    bl      log_f64
    fcvt    s0, d0
.Lsp_ret:
    ldr     x30, [sp], #16
    ret

    .macro vec_op fn
    sub     sp, sp, #48
    stp     x0, x1, [sp, #0]
    stp     x2, x30, [sp, #16]
    cbz     x2, .Lvo_done\@
.Lvo_lp\@:
    ldr     s0, [x0]
    stp     x0, x1, [sp, #0]
    str     x2, [sp, #16]
    bl      \fn
    ldp     x0, x1, [sp, #0]
    ldr     x2, [sp, #16]
    str     s0, [x1]
    add     x0, x0, #4
    add     x1, x1, #4
    subs    x2, x2, #1
    b.ne    .Lvo_lp\@
.Lvo_done\@:
    ldp     x2, x30, [sp, #16]
    ldp     x0, x1, [sp, #0]
    add     sp, sp, #48
    ret
    .endm

q4exp_vec_sigmoid:
    vec_op q4exp_sigmoid
q4exp_vec_silu:
    vec_op q4exp_silu
q4exp_vec_softplus:
    vec_op q4exp_softplus

/* ---------------------------------------------------------------------------
 * Partial NeoX RoPE: rotate the first rdim dims of each head (split half).
 * rope_partial(x0=x [nh,hd], x1=cos[rdim/2], x2=sin[rdim/2],
 *              x3=nh, x4=hd, x5=rdim)
 * Clobbers x6-x13, s0-s3, NZCV.
 * ------------------------------------------------------------------------- */
rope_partial:
    cbz     x3, .Lrp_done
    lsr     x6, x5, #1                      /* half */
    lsl     x7, x4, #2                      /* head stride in bytes */
    lsl     x8, x6, #2                      /* half in bytes */
.Lrp_head:
    add     x9, x0, x8                      /* second half of this head */
    mov     x10, #0
.Lrp_i:
    ldr     s0, [x0, x10, lsl #2]
    ldr     s1, [x9, x10, lsl #2]
    ldr     s2, [x1, x10, lsl #2]
    ldr     s3, [x2, x10, lsl #2]
    fmul    s2, s0, s2                      /* a*c */
    fmul    s3, s1, s3                      /* b*s */
    fsub    s2, s2, s3
    str     s2, [x0, x10, lsl #2]
    ldr     s3, [x2, x10, lsl #2]           /* sin[i] */
    fmul    s3, s0, s3                      /* a*s */
    ldr     s2, [x1, x10, lsl #2]
    fmul    s2, s1, s2                      /* b*c */
    fadd    s2, s3, s2
    str     s2, [x9, x10, lsl #2]
    add     x10, x10, #1
    cmp     x10, x6
    b.ne    .Lrp_i
    add     x0, x0, x7
    subs    x3, x3, #1
    b.ne    .Lrp_head
.Lrp_done:
    ret

/* ---------------------------------------------------------------------------
 * Row L2 normalization (Gated DeltaNet q/k), optional per-channel weight.
 * l2norm_rows(x0=x, x1=w (or 0), x2=out, x3=nrows, x4=d, s0=eps)
 *   sum = fma(x[i], x[i], sum) from +0.0f; nrm = max(sqrt(sum), eps)
 *   inv = fl(1.0f / nrm)
 *   out[i] = fl(fl(x[i] * inv) * (w ? w[i] : 1.0f))
 * Clobbers x5-x10, s1-s4, NZCV.
 * ------------------------------------------------------------------------- */
l2norm_rows:
    cbz     x3, .Lln_done
    lsl     x5, x4, #2
.Lln_row:
    mov     x6, x0
    mov     x7, x4
    fmov    s1, wzr
.Lln_sum:
    ldr     s2, [x6], #4
    fmadd   s1, s2, s2, s1
    subs    x7, x7, #1
    b.ne    .Lln_sum
    fsqrt   s2, s1
    fmax    s2, s2, s0
    movz    w8, #0x3f80, lsl #16
    fmov    s3, w8
    fdiv    s3, s3, s2
    mov     x6, x0
    mov     x7, x1
    mov     x8, x2
    mov     x9, x4
.Lln_out:
    ldr     s1, [x6], #4
    fmul    s1, s1, s3
    cbz     x7, 1f
    ldr     s4, [x7], #4
    fmul    s1, s1, s4
1:
    str     s1, [x8], #4
    subs    x9, x9, #1
    b.ne    .Lln_out
    add     x0, x0, x5
    add     x2, x2, x5
    subs    x3, x3, #1
    b.ne    .Lln_row
.Lln_done:
    ret

/* ---------------------------------------------------------------------------
 * Hyper-connection and PLE gate ops (float32, hc=4 streams of D=2048).
 * hc_norm4(res, w, out, D, hc, eps): per-stream rmsnorm_f32.
 * hc_scale4(x, n, scale): x[i] *= scale (used for li / 4).
 * hc_mix_gate(xn, gate, out, D, hc):
 *   out[i] = fl((1/hc) * sum_c fl(xn[c*D+i] * fl(sigmoid(gate[c*D+i]))))
 * hc_combine(res, out, inj (or 0), D, hc):
 *   res[c*D+i] += fl(fl(2*sigmoid(inj[c]/4)) * out[i])
 * ple_gate(key, qry, val, gated, D, hc):
 *   s_c = fl(dot(key[c], qry[c]) / sqrt(D))
 *   g_c = sigmoid(sign(s_c) * sqrt(max(|s_c|, 1e-6)))
 *   gated[c*D+i] = fl(val[i] * g_c)
 * ------------------------------------------------------------------------- */
hc_norm4:
    sub     sp, sp, #64
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    str     s0, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    lsl     x6, x3, #2                      /* D bytes */
    str     x6, [sp, #56]
.Lhn_lp:
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x22
    ldr     s0, [sp, #48]
    bl      rmsnorm_f32
    ldr     x6, [sp, #56]
    add     x19, x19, x6
    add     x20, x20, x6
    add     x21, x21, x6
    subs    x23, x23, #1
    b.ne    .Lhn_lp
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #64
    ret

hc_scale4:
    dup     v0.4s, v0.s[0]
    lsl     x2, x1, #2                  /* n in x1 */
.Lhs_lp:
    cmp     x2, #32
    b.lt    .Lhs_tail
    ldr     q1, [x0]
    ldr     q2, [x0, #16]
    fmul    v1.4s, v1.4s, v0.4s
    fmul    v2.4s, v2.4s, v0.4s
    str     q1, [x0], #16
    str     q2, [x0], #16
    sub     x2, x2, #32
    b       .Lhs_lp
.Lhs_tail:
    lsr     x2, x2, #2                  /* bytes -> float count */
    cbz     x2, .Lhs_done
.Lhs_t1:
    ldr     s1, [x0]
    fmul    s1, s1, s0
    str     s1, [x0], #4
    subs    x2, x2, #1
    b.ne    .Lhs_t1
.Lhs_done:
    ret

hc_mix_gate:
    sub     sp, sp, #112
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]
    str     d8, [sp, #64]
    mov     x19, x0                      /* xn */
    mov     x20, x1                      /* gate */
    mov     x21, x2                      /* out */
    mov     x22, x3                      /* D */
    mov     x23, x4                      /* hc */
    lsl     x6, x3, #2                   /* D bytes */
    mov     x24, #0                      /* i */
.Lhmg_i:
    mov     x7, x19
    add     x8, x20, x24, lsl #2
    fmov    s8, wzr                      /* sum */
    mov     x9, x23
.Lhmg_c:
    ldr     s0, [x8]
    stp     x7, x8, [sp, #72]
    stp     x9, x24, [sp, #88]
    str     s8, [sp, #104]
    bl      q4exp_sigmoid
    ldr     s8, [sp, #104]
    ldp     x9, x24, [sp, #88]
    ldp     x7, x8, [sp, #72]
    ldr     s1, [x7, x24, lsl #2]
    fmul    s1, s1, s0
    fadd    s8, s8, s1
    add     x7, x7, x6
    add     x8, x8, x6
    subs    x9, x9, #1
    b.ne    .Lhmg_c
    movz    w10, #0x3f80, lsl #16         /* 1.0f */
    fmov    s0, w10
    scvtf   s1, w23
    fdiv    s0, s0, s1                   /* 1/hc */
    fmul    s8, s8, s0
    str     s8, [x21, x24, lsl #2]
    add     x24, x24, #1
    cmp     x24, x22
    b.ne    .Lhmg_i
    ldr     d8, [sp, #64]
    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #112
    ret

hc_combine:
    sub     sp, sp, #80
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                      /* res */
    mov     x20, x1                      /* out */
    mov     x21, x2                      /* inj (or 0) */
    mov     x22, x3                      /* D */
    mov     x23, x4                      /* hc */
    lsl     x6, x3, #2                   /* D bytes */
.Lhc_lp:
    movz    w10, #0x4000, lsl #16         /* 2.0f */
    fmov    s0, w10
    cbz     x21, .Lhc_saxpy
    ldr     s0, [x21]                    /* inj (already /hc in hc_mix) */
    stp     x19, x20, [sp, #48]
    stp     x21, x22, [sp, #64]
    bl      q4exp_sigmoid                /* sigmoid(inj) */
    ldp     x21, x22, [sp, #64]
    ldp     x19, x20, [sp, #48]
    movz    w10, #0x4000, lsl #16         /* 2.0f */
    fmov    s2, w10
    fmul    s0, s0, s2                   /* 2*sigmoid(-inj/4) */
.Lhc_saxpy:
    mov     x0, x19
    mov     x1, x20
    mov     x2, x22
    bl      saxpy_f32
    add     x19, x19, x6
    cbz     x21, .Lhc_next
    add     x21, x21, #4
.Lhc_next:
    subs    x23, x23, #1
    b.ne    .Lhc_lp
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #80
    ret

ple_gate:
    sub     sp, sp, #128
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]
    stp     d8, d9, [sp, #64]
    mov     x19, x0                      /* key */
    mov     x20, x1                      /* qry */
    mov     x21, x2                      /* val */
    mov     x22, x3                      /* gated */
    mov     x23, x4                      /* D */
    mov     x24, x5                      /* hc */
    lsl     x6, x4, #2                   /* D bytes */
    scvtf   s9, w23                      /* float(D) */
    fsqrt   s9, s9                       /* sqrt(D) */
.Lpg_c:
    mov     x7, x19
    mov     x8, x20
    mov     x9, x23
    fmov    s8, wzr                      /* dot */
.Lpg_dot:
    ldr     s0, [x7], #4
    ldr     s1, [x8], #4
    fmadd   s8, s0, s1, s8
    subs    x9, x9, #1
    b.ne    .Lpg_dot
    fdiv    s0, s8, s9                   /* s = dot / sqrt(D) */
    fabs    s1, s0
    movz    w10, #0x3586, lsl #16
    movk    w10, #0x37bd
    fmov    s2, w10                      /* 1e-6f */
    fmax    s1, s1, s2
    fsqrt   s1, s1
    fcmp    s0, #0.0
    b.ge    1f
    fneg    s1, s1
1:
    fmov    s0, s1
    stp     x19, x20, [sp, #80]
    stp     x21, x22, [sp, #96]
    bl      q4exp_sigmoid
    ldp     x21, x22, [sp, #96]
    ldp     x19, x20, [sp, #80]
    str     s0, [sp, #112]               /* gate */
    mov     x7, x21
    mov     x8, x22
    mov     x9, x23
.Lpg_out:
    ldr     s1, [x7], #4
    fmul    s1, s1, s0
    str     s1, [x8], #4
    subs    x9, x9, #1
    b.ne    .Lpg_out
    add     x19, x19, x6
    add     x20, x20, x6
    add     x22, x22, x6
    subs    x24, x24, #1
    b.ne    .Lpg_c
    ldp     d8, d9, [sp, #64]
    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #128
    ret

/* ---------------------------------------------------------------------------
 * PLE n-gram hash and QSA attention / indexer helpers.
 *
 * ple_hash(hist[0..ple_n-1] u64, mult[3] u64, voc[16] u64, off[16] u64,
 *          out_rows[16] u64, ple_n, ple_per)
 *   For n = 2..ple_n: mixed = (hist[0]*mult[0]) & 2^64-1, then
 *   mixed ^= (hist[j]*mult[j]) & 2^64-1 for j=1..n-1;
 *   out_rows[(n-2)*ple_per+gi] = (mixed % voc[h]) + off[h].
 * ------------------------------------------------------------------------- */
ple_hash:
    mov     x7, #2                      /* n */
.Lph_n:
    cmp     x7, x5
    b.hi    .Lph_done
    ldr     x9, [x0]
    ldr     x10, [x1]
    mul     x9, x9, x10                 /* low 64 bits = & ((1<<64)-1) */
    mov     x8, #1
.Lph_xor:
    cmp     x8, x7
    b.hs    .Lph_rows
    ldr     x10, [x0, x8, lsl #3]
    ldr     x11, [x1, x8, lsl #3]
    mul     x10, x10, x11
    eor     x9, x9, x10
    add     x8, x8, #1
    b       .Lph_xor
.Lph_rows:
    sub     x14, x7, #2
    mul     x14, x14, x6                /* h base */
    mov     x16, #0                     /* gi */
.Lph_gi:
    add     x15, x14, x16
    ldr     x13, [x2, x15, lsl #3]      /* voc[h] */
    udiv    x12, x9, x13
    msub    x12, x13, x12, x9           /* mixed % voc[h] */
    ldr     x17, [x3, x15, lsl #3]      /* off[h] */
    add     x12, x12, x17
    str     x12, [x4, x15, lsl #3]
    add     x16, x16, #1
    cmp     x16, x6
    b.ne    .Lph_gi
    add     x7, x7, #1
    b       .Lph_n
.Lph_done:
    ret

/* ---------------------------------------------------------------------------
 * Indexer scores: scores[b] = sum_h relu(dot(P[b,h,:], iq[h,:])).
 * indexer_scores(P, iq, scores, nv, ih, ikr)
 * ------------------------------------------------------------------------- */
indexer_scores:
    cbz     x3, .Lis_done
    mul     x6, x4, x5
    lsl     x6, x6, #2                  /* block bytes */
    mov     x14, x1                     /* iq base */
    mov     x15, x2                     /* scores base */
    mov     x7, #0                      /* b */
.Lis_b:
    mul     x8, x7, x6
    add     x11, x0, x8                 /* &P[b] */
    mov     x13, x14                    /* iq cursor */
    fmov    s0, wzr                     /* sum over heads */
    mov     x9, x4                      /* ih */
.Lis_h:
    mov     x12, x13
    fmov    s1, wzr                     /* dot */
    mov     x10, x5                     /* ikr */
.Lis_k:
    ldr     s2, [x11], #4
    ldr     s3, [x12], #4
    fmadd   s1, s2, s3, s1
    subs    x10, x10, #1
    b.ne    .Lis_k
    fmov    s2, wzr
    fmax    s1, s1, s2                  /* relu */
    fadd    s0, s0, s1
    add     x13, x13, x5, lsl #2        /* next iq head */
    subs    x9, x9, #1
    b.ne    .Lis_h
    str     s0, [x15, x7, lsl #2]
    add     x7, x7, #1
    cmp     x7, x3
    b.ne    .Lis_b
.Lis_done:
    ret

/* ---------------------------------------------------------------------------
 * Top-ntop stable descending selection + ascending sort of block indices.
 * topk_blocks(scores, nv, ntop, sel_out, used)
 * ------------------------------------------------------------------------- */
topk_blocks:
    cbz     x2, .Ltk_done
    mov     x5, #0                      /* k */
.Ltk_k:
    movz    w9, #0xffff, lsl #16        /* -FLT_MAX */
    movk    w9, #0xff7f, lsl #16
    movk    w9, #0xffff
    fmov    s0, w9
    mov     x10, #-1                    /* best */
    mov     x11, #0                     /* j */
.Ltk_scan:
    ldrb    w12, [x4, x11]
    cbnz    w12, .Ltk_next
    ldr     s1, [x0, x11, lsl #2]
    fcmp    s1, s0
    b.le    .Ltk_next
    fmov    s0, s1
    mov     x10, x11
.Ltk_next:
    add     x11, x11, #1
    cmp     x11, x1
    b.ne    .Ltk_scan
    cmp     x10, #0
    b.ge    2f
    mov     x10, #0                     /* every block already used: never emit -1 */
2:  str     w10, [x3, x5, lsl #2]
    mov     w12, #1
    strb    w12, [x4, x10]
    add     x5, x5, #1
    cmp     x5, x2
    b.ne    .Ltk_k
    /* insertion sort ascending on sel_out[0..ntop-1] */
    mov     x6, #1
.Ltk_sort_i:
    cmp     x6, x2
    b.hs    .Ltk_done
    ldr     w13, [x3, x6, lsl #2]
    sub     x7, x6, #1
.Ltk_sort_j:
    cmp     x7, #0
    b.lt    .Ltk_place
    ldr     w14, [x3, x7, lsl #2]
    cmp     w14, w13
    b.ls    .Ltk_place
    add     x16, x3, x7, lsl #2
    str     w14, [x16, #4]
    sub     x7, x7, #1
    b       .Ltk_sort_j
.Ltk_place:
    add     x16, x3, x7, lsl #2
    str     w13, [x16, #4]
    add     x6, x6, #1
    b       .Ltk_sort_i
.Ltk_done:
    ret

/* ---------------------------------------------------------------------------
 * QSA attention over selected cells (hd=256, GQA 16/2, sigmoid output gate).
 * qsa_attn(q, gate, kcache, vcache, cells, out, scores, cfg, scale(s0))
 *   cfg = u64[4] {cell_len, nh, nkv, hd}; scores is scratch f32[cell_len].
 *   kcache/vcache layout [t, nkv, hd] float32.
 * ------------------------------------------------------------------------- */
qsa_attn:
    sub     sp, sp, #128
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    str     d8, [sp, #88]
    str     s0, [sp, #96]
    mov     x19, x0                      /* q */
    mov     x20, x1                      /* gate */
    mov     x21, x2                      /* kcache */
    mov     x22, x3                      /* vcache */
    mov     x23, x4                      /* cells */
    mov     x25, x5                      /* out */
    mov     x11, x6                      /* scores */
    str     x11, [sp, #100]
    ldr     x24, [x7]                    /* cell_len */
    ldr     x26, [x7, #8]                /* nh */
    ldr     x27, [x7, #16]               /* nkv */
    ldr     x28, [x7, #24]               /* hd */
    udiv    x13, x26, x27                /* grp = nh / nkv */
    lsl     x6, x28, #2                  /* head bytes */
    mul     x12, x27, x6                 /* cache stride per token */
    mov     x14, #0                      /* h */
.Lqa_h:
    udiv    x15, x14, x13                /* kv = h / grp */
    mul     x15, x15, x6                 /* kv offset in cache */
    mul     x17, x14, x6
    add     x18, x19, x17                /* q[h] */
    mov     x16, #0                      /* t */
.Lqa_score:
    ldr     w9, [x23, x16, lsl #2]       /* cells[t] */
    mul     x10, x9, x12
    add     x11, x21, x10
    add     x11, x11, x15                /* kcache[cells[t], kv] */
    mov     x5, x18                      /* q[h] */
    mov     x4, x28
    fmov    s8, wzr
.Lqa_dot:
    ldr     s0, [x11], #4
    ldr     s1, [x5], #4
    fmadd   s8, s0, s1, s8
    subs    x4, x4, #1
    b.ne    .Lqa_dot
    ldr     s0, [sp, #96]
    fmul    s8, s8, s0
    ldr     x11, [sp, #100]
    str     s8, [x11, x16, lsl #2]
    add     x16, x16, #1
    cmp     x16, x24
    b.ne    .Lqa_score
    ldr     x11, [sp, #100]
    mov     x0, x11
    mov     x1, x24
    bl      softmax                     /* in-place on scores, x0 = scores */
    /* zero out[h] */
    mul     x9, x14, x6
    add     x10, x25, x9
    mov     x11, #0
.Lqa_zero:
    str     wzr, [x10, x11, lsl #2]
    add     x11, x11, #1
    cmp     x11, x28
    b.ne    .Lqa_zero
    /* accumulate p[t] * vcache[cells[t], kv] */
    mov     x16, #0
.Lqa_out_t:
    ldr     w9, [x23, x16, lsl #2]
    mul     x5, x9, x12
    add     x11, x22, x5
    add     x11, x11, x15                /* vcache[cells[t], kv] */
    ldr     s8, [x0, x16, lsl #2]        /* p[t] */
    mov     x4, #0
.Lqa_out_k:
    ldr     s0, [x11], #4
    ldr     s1, [x10, x4, lsl #2]
    fmadd   s1, s8, s0, s1
    str     s1, [x10, x4, lsl #2]
    add     x4, x4, #1
    cmp     x4, x28
    b.ne    .Lqa_out_k
    add     x16, x16, #1
    cmp     x16, x24
    b.ne    .Lqa_out_t
    /* multiply by sigmoid(gate[h]) */
    mul     x9, x14, x6
    add     x5, x20, x9
    mov     x4, #0
.Lqa_gate:
    ldr     s0, [x5, x4, lsl #2]
    str     x30, [sp, #120]
    bl      q4exp_sigmoid
    ldr     x30, [sp, #120]
    ldr     s1, [x10, x4, lsl #2]
    fmul    s1, s1, s0
    str     s1, [x10, x4, lsl #2]
    add     x4, x4, #1
    cmp     x4, x28
    b.ne    .Lqa_gate
    add     x14, x14, #1
    cmp     x14, x26
    b.ne    .Lqa_h
    ldr     d8, [sp, #88]
    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #128
    ret

/* dequant_row_f16(x0=row, x1=out f32, x2=K) */
dequant_row_f16:
    cbz     x2, .Ldf16_done
.Ldf16_lp:
    ldr     h3, [x0], #2
    fcvt    s0, h3
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.ne    .Ldf16_lp
.Ldf16_done:
    ret

    .ifdef DARWIN
    .const
    .else
    .section .rodata
    .endif
    .align 4
gdn_inv_sqrt128:
    .word   0x3db504f3            /* fl(1/sqrt(128)) */
    .include "q4exp_tables.inc"
