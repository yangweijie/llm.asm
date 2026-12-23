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

    .ifdef DARWIN
    .const
    .else
    .section .rodata
    .endif
    .align 4
    .include "q4exp_tables.inc"
