/* Q4_K x Q8_0 kernels for AArch64 (prototype). Zero C, zero libc.

 * Weight row layout (.asmbin v4 Q4_K, HDR_FLAG_Q4K = 32, see
 * scripts/export_weights.py quantize_matrix_q4k_row_split / dequantize_q4k_rows):
 *   K is nonzero and divisible by 256; a 256-value super-block holds
 *     128 packed bytes: 4 chunks of 32 bytes, Q4_0 group order. Chunk c
 *       holds sub-block 2c in its low nibbles and sub-block 2c+1 in its
 *       high nibbles; byte j of a chunk is weight 32j+... i.e. chunk byte j
 *       low nibble = q[64c + j], high nibble = q[64c + 32 + j], q in [0,15].
 *     16 header bytes: [0:2] fp16 d, [2:4] fp16 dmin, [4:12] eight bytes
 *       b_j = (sc_j & 15) | ((mn_j & 15) << 4), [12:16] little-endian u32 hb
 *       whose bits [2j:2j+1] are sc_j >> 4 and bits [16+2j:17+2j] are
 *       mn_j >> 4 (j = 0..7, sub-block order).
 *   Row layout is row-split: [0, K/2) packed bytes, then K/256 headers of
 *   16 bytes. row_stride = K/2 + K/16.
 *   Decode: w = q * (d * sc_j) - (dmin * mn_j).
 *
 * dequant_row_q4_k(x0=row, x1=FP32 out, x2=K)
 *   out[i] = fl(fl(q * fl(d * sc_j)) - fl(dmin * mn_j)), sub-block order,
 *   non-fused multiply then subtract (same semantics as the Python decoder).
 *
 * matmul_q4_k(x0=W, x1=packed Q8_0 x, x2=FP32 out, x3=rows, x4=K)
 *   x1 is quantize_x_q8_0 output: K signed bytes then K/32 FP32 scales
 *   (arm64 engine layout, shared/arm64/matmul.S).
 *
 *   Accumulation order: bit-identical to the x86-64 AVX2 reference
 *   matmul_q4k_range in shared/matmul.asm (Q4-A5 exact arithmetic):
 *     T_b = exact integer sum of the 32 products q*xq of sub-block b
 *     xs_b, xsum_b = xs_b * float(sum of the 32 activation codes of b)
 *     S_j = fl(fl(sc_j * d) * xs_j),  M_j = fl(mn_j * dmin)
 *     per super-block, lanes l = 0..3, in this order:
 *       F[l] = fma(float(T_l),   S_l,   F[l]); then
 *       F[l] = fma(float(T_l+4), S_l+4, F[l])
 *       G[l] = fma(M_l,   xsum_l,   G[l]); then
 *       G[l] = fma(M_l+4, xsum_l+4, G[l])
 *     F and G persist across super-blocks in ascending order, starting at
 *     +0.0f; out = ((F0+F1)+(F2+F3)) - ((G0+G1)+(G2+G3)).
 *   The xsum_b term is recomputed here from x1's codes and scales because
 *   the arm64 packed input carries no xsum array; the integer sum is exact
 *   so the product equals the x86 q8_xsum bytes.
 *
 * Clobbers (both): x0-x15, v0-v7, v16-v29, NZCV; matmul_q4_k also moves sp
 * (16-byte aligned, restored before return).
 */
    .text
    .global dequant_row_q4_k, matmul_q4_k

    .macro adrl reg, sym
    .ifdef DARWIN
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
    .else
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endif
    .endm

/* v22 = 0x0F bytes, v23 = 3 (32-bit lanes), v18/v19 = right-shift amounts
 * (0,2,4,6) and (8,10,12,14) as signed ushl counts. */

/* 32 packed bytes at [x9] -> v0,v1 low nibbles (sub-block 2c), v2,v3 high. */
    .macro unpack_q4k
    ldp     q0, q1, [x9], #32
    ushr    v2.16b, v0.16b, #4
    ushr    v3.16b, v1.16b, #4
    and     v0.16b, v0.16b, v22.16b
    and     v1.16b, v1.16b, v22.16b
    .endm

/* Decode the 16-byte header at [x10]:
 *   v20 = [fl(sc_j*d)  j=0..3], v21 = [j=4..7]
 *   v24 = [fl(mn_j*dmin) j=0..3], v25 = [j=4..7]
 * Clobbers v0-v7, v28, v29, w11. */
    .macro decode_hdr
    ldr     h0, [x10]
    fcvt    s0, h0
    ldr     h1, [x10, #2]
    fcvt    s1, h1
    dup     v28.4s, v0.s[0]             /* d */
    dup     v29.4s, v1.s[0]             /* dmin */
    ldr     d0, [x10, #4]               /* b_j = sc_lo | mn_lo << 4 */
    uxtl    v0.8h, v0.8b
    ushr    v1.16b, v0.16b, #4          /* mn_lo, 8 x 16-bit */
    and     v0.16b, v0.16b, v22.16b     /* sc_lo, 8 x 16-bit */
    ldr     w11, [x10, #12]             /* hb: high bits */
    dup     v2.4s, w11
    ushl    v3.4s, v2.4s, v18.4s        /* hb >> (0,2,4,6) */
    ushl    v4.4s, v2.4s, v19.4s        /* hb >> (8,10,12,14) */
    and     v5.16b, v3.16b, v23.16b     /* sc_hi j=0..3 */
    ushr    v6.4s, v3.4s, #16
    and     v6.16b, v6.16b, v23.16b     /* mn_hi j=0..3 */
    and     v7.16b, v4.16b, v23.16b     /* sc_hi j=4..7 */
    ushr    v2.4s, v4.4s, #16
    and     v2.16b, v2.16b, v23.16b     /* mn_hi j=4..7 */
    shl     v5.4s, v5.4s, #4
    shl     v6.4s, v6.4s, #4
    shl     v7.4s, v7.4s, #4
    shl     v2.4s, v2.4s, #4
    uxtl    v20.4s, v0.4h
    uxtl2   v21.4s, v0.8h
    uxtl    v24.4s, v1.4h
    uxtl2   v25.4s, v1.8h
    orr     v20.16b, v20.16b, v5.16b    /* sc_j, j=0..3 */
    orr     v21.16b, v21.16b, v7.16b    /* sc_j, j=4..7 */
    orr     v24.16b, v24.16b, v6.16b    /* mn_j, j=0..3 */
    orr     v25.16b, v25.16b, v2.16b    /* mn_j, j=4..7 */
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    fmul    v20.4s, v20.4s, v28.4s      /* fl(sc_j * d) */
    fmul    v21.4s, v21.4s, v28.4s
    fmul    v24.4s, v24.4s, v29.4s      /* fl(mn_j * dmin) */
    fmul    v25.4s, v25.4s, v29.4s
    .endm

/* 16 codes in \src -> 16 FP32: q * v4 - v5, stored at [x1]. */
    .macro dq16 src
    uxtl    v6.8h, \src\().8b
    uxtl2   v7.8h, \src\().16b
    uxtl    v26.4s, v6.4h
    uxtl2   v27.4s, v6.8h
    uxtl    v28.4s, v7.4h
    uxtl2   v29.4s, v7.8h
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    scvtf   v28.4s, v28.4s
    scvtf   v29.4s, v29.4s
    fmul    v26.4s, v26.4s, v4.4s
    fmul    v27.4s, v27.4s, v4.4s
    fmul    v28.4s, v28.4s, v4.4s
    fmul    v29.4s, v29.4s, v4.4s
    fsub    v26.4s, v26.4s, v5.4s
    fsub    v27.4s, v27.4s, v5.4s
    fsub    v28.4s, v28.4s, v5.4s
    fsub    v29.4s, v29.4s, v5.4s
    stp     q26, q27, [x1], #32
    stp     q28, q29, [x1], #32
    .endm

/* One chunk: sub-blocks 2c (lanes l0 of s/m) and 2c+1 (lanes l1). */
    .macro dq_chunk sreg, mreg, l0, l1
    unpack_q4k
    dup     v4.4s, \sreg\().s[\l0]
    dup     v5.4s, \mreg\().s[\l0]
    dq16    v0
    dq16    v1
    dup     v4.4s, \sreg\().s[\l1]
    dup     v5.4s, \mreg\().s[\l1]
    dq16    v2
    dq16    v3
    .endm

/* x0=row, x1=FP32 output, x2=K. */
dequant_row_q4_k:
    cbz     x2, .Ldq_done
    movi    v22.16b, #15
    movi    v23.4s, #3
    adrl    x15, q4k_shifts
    ldr     q18, [x15]
    ldr     q19, [x15, #16]
    mov     x9, x0                      /* packed codes */
    add     x10, x0, x2, lsr #1         /* super-block headers */
.Ldq_sb:
    decode_hdr
    dq_chunk v20, v24, 0, 1
    dq_chunk v20, v24, 2, 3
    dq_chunk v21, v25, 0, 1
    dq_chunk v21, v25, 2, 3
    add     x10, x10, #16
    subs    x2, x2, #256
    b.ne    .Ldq_sb
.Ldq_done:
    ret

/* One 32-code sub-block dot: \a,\b codes (16 B each), x at [x12] (advances
 * 32 B), exact integer sum written to lane \lane of \dst. */
    .macro kdot32 a, b, dst, lane
    ldp     q4, q5, [x12], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, \a\().16b, v4.16b
    sdot    v6.4s, \b\().16b, v5.16b
    .else
    /* Two signed products fit int16: 15 * 127 = 1905, pair 3810. */
    smull   v6.8h, \a\().8b, v4.8b
    smull2  v7.8h, \a\().16b, v4.16b
    smlal   v6.8h, \b\().8b, v5.8b
    smlal2  v7.8h, \b\().16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     \dst\().s[\lane], v6.s[0]
    .endm

/* x0=W, x1=packed Q8_0 input, x2=FP32 output, x3=rows, x4=K. */
matmul_q4_k:
    cbz     x3, .Lmm_done
    movi    v22.16b, #15
    movi    v23.4s, #3
    adrl    x15, q4k_shifts
    ldr     q18, [x15]
    ldr     q19, [x15, #16]
    lsr     x5, x4, #1
    add     x5, x5, x4, lsr #4          /* row_stride = K/2 + K/16 */
    /* Stack buffer: xsum[b] = fl(xs[b] * float(sum of block b codes)),
     * 4 bytes per 32-value block, 16-byte aligned. */
    lsr     x6, x4, #5                  /* nb = K/32 */
    lsl     x7, x6, #2
    add     x7, x7, #15
    bic     x7, x7, #15
    sub     sp, sp, x7
    mov     x9, x1
    mov     x13, sp
    add     x14, x1, x4
    mov     x11, x6
.Lxsum:
    ldp     q0, q1, [x9], #32
    .ifdef DOTPROD
    movi    v2.16b, #1
    movi    v3.4s, #0
    sdot    v3.4s, v2.16b, v0.16b
    sdot    v3.4s, v2.16b, v1.16b
    addv    s3, v3.4s
    .else
    sxtl    v2.8h, v0.8b
    sxtl2   v3.8h, v0.16b
    sxtl    v4.8h, v1.8b
    sxtl2   v5.8h, v1.16b
    saddlp  v2.4s, v2.8h
    saddlp  v3.4s, v3.8h
    sadalp  v2.4s, v4.8h
    sadalp  v3.4s, v5.8h
    add     v2.4s, v2.4s, v3.4s
    addv    s3, v2.4s
    .endif
    ldr     s2, [x14], #4
    scvtf   s3, s3
    fmul    s3, s3, s2
    str     s3, [x13], #4
    subs    x11, x11, #1
    b.ne    .Lxsum

.Lmm_row:
    mov     x9, x0
    add     x10, x0, x4, lsr #1         /* headers */
    mov     x12, x1                     /* activation codes */
    mov     x13, sp                     /* xsum */
    add     x14, x1, x4                 /* activation scales */
    movi    v16.4s, #0                  /* F0..F3 */
    movi    v17.4s, #0                  /* G0..G3 */
    lsr     x15, x6, #3                 /* super-blocks = K/256 */
.Lmm_sb:
    decode_hdr
    /* S_j = fl(fl(sc_j*d) * xs_j) */
    ldr     q0, [x14], #16
    ldr     q1, [x14], #16
    fmul    v20.4s, v20.4s, v0.4s
    fmul    v21.4s, v21.4s, v1.4s
    /* G += M * xsum, j = 0..3 then j = 4..7 */
    ldr     q2, [x13], #16
    ldr     q3, [x13], #16
    fmla    v17.4s, v24.4s, v2.4s
    fmla    v17.4s, v25.4s, v3.4s
    /* T_0..T_7 exact integer dots -> float */
    movi    v26.4s, #0
    movi    v27.4s, #0
    unpack_q4k
    kdot32  v0, v1, v26, 0
    kdot32  v2, v3, v26, 1
    unpack_q4k
    kdot32  v0, v1, v26, 2
    kdot32  v2, v3, v26, 3
    unpack_q4k
    kdot32  v0, v1, v27, 0
    kdot32  v2, v3, v27, 1
    unpack_q4k
    kdot32  v0, v1, v27, 2
    kdot32  v2, v3, v27, 3
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    /* F += T * S, j = 0..3 then j = 4..7 */
    fmla    v16.4s, v26.4s, v20.4s
    fmla    v16.4s, v27.4s, v21.4s
    add     x10, x10, #16
    subs    x15, x15, #1
    b.ne    .Lmm_sb
    faddp   v0.4s, v16.4s, v16.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v1.4s, v17.4s, v17.4s
    faddp   v1.4s, v1.4s, v1.4s
    fsub    s0, s0, s1
    str     s0, [x2], #4
    add     x0, x0, x5
    subs    x3, x3, #1
    b.ne    .Lmm_row
    add     sp, sp, x7
.Lmm_done:
    ret

    .ifdef DARWIN
    .const
    .else
    .section .rodata
    .endif
    .align 4
q4k_shifts:
    .word   0, -2, -4, -6, -8, -10, -12, -14
