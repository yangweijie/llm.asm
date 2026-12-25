/* ARM64 NEON PTQ1_0 GEMV for Qwen3.5 / Ternary-Bonsai-2-4B.
 *
 * q35_gemv_ptq1_0_asm(x0=W, x1=x, x2=out, x3=rows, x4=K)
 *   W: packed GGUF PTQ1_0 rows, row stride (K/128)*28 B
 *      block = qs[24] + qh[2] + d(f16 at +26)
 *   x: float32[K], out: float32[rows]
 *
 * Reference: q = (b * 3^nn) & 0xFF ; xi = (q * 3) >> 8 ; w = (xi - 1) * d.
 * NEON computes 8 trits at once: u8 mul gives the mod-256 wrap, umull + shrn
 * gives xi in 0..2, scvtf + fmla consumes them in the FP pipe.
 */
    .text
    .align 4
    .global _q35_gemv_ptq1_0_asm
    .global q35_gemv_ptq1_0_asm

/* 8 bytes in vq.8b, p3 in wp3; x values at xbase + xoff (byte offset).
 * Accumulates into v8.4s. Clobbers v16..v24, x9. */
.macro TRIT8 vq, wp3, xbase, xoff
    dup     v16.8b, \wp3
    mul     v16.8b, v16.8b, \vq          /* (b * 3^nn) & 0xFF */
    umull   v18.8h, v16.8b, v17.8b       /* q * 3 (8 x u16) */
    shrn    v19.8b, v18.8h, #8           /* xi in 0..2 */
    uxtl    v20.8h, v19.8b
    sub     v20.8h, v20.8h, v27.8h           /* xi - 1 (s16 view) */
    sshll   v23.4s, v20.4h, #0
    scvtf   v23.4s, v23.4s
    sshll2  v24.4s, v20.8h, #0
    scvtf   v24.4s, v24.4s
    add     x9, \xbase, #\xoff
    ld1     {v21.4s, v22.4s}, [x9]
    fmla    v8.4s, v23.4s, v21.4s
    fmla    v8.4s, v24.4s, v22.4s
.endm

_q35_gemv_ptq1_0_asm:
q35_gemv_ptq1_0_asm:
    cbz     x3, .Lq35_ret
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
    stp     x27, x28, [sp, #-16]!

    mov     x19, x0                     /* W */
    mov     x20, x1                     /* x */
    mov     x21, x2                     /* out */
    mov     x22, x3                     /* rows */
    mov     x23, x4                     /* K */
    lsr     x24, x23, #7                /* nb = K / 128 */
    mov     x25, x24
    lsl     x25, x25, #5
    sub     x25, x25, x24, lsl #2       /* rb = nb * 28 */
    movi    v17.8b, #3                  /* constant 3 for umull */
    movi    v27.8h, #1                  /* constant 1 for xi - 1 */

    mov     x26, #0                     /* row */
.Lq35_row:
    cmp     x26, x22
    b.hs    .Lq35_done
    mul     x9, x26, x25
    add     x27, x19, x9                /* W_row */
    fmov    s9, wzr                     /* row accumulator */
    mov     x28, #0                     /* blk */
.Lq35_blk:
    cmp     x28, x24
    b.hs    .Lq35_row_end
    /* p = W_row + blk * 28 = (blk << 5) - (blk << 2) */
    add     x10, x27, x28, lsl #5
    sub     x10, x10, x28, lsl #2
    add     x11, x20, x28, lsl #9       /* xb = x + blk * 128 f32 = blk * 512 B */

    movi    v8.4s, #0                   /* 4-lane partial sum */
    mov     w12, #1                     /* p3 = 3^nn */

    /* stage 1: qs[0..15] -> x[16*nn + m], nn = 0..4 (x11 advances 16 f32) */
    mov     w13, #5
.Lq35_s1:
    ld1     {v6.8b}, [x10]
    TRIT8   v6.8b, w12, x11, 0
    add     x9, x10, #8
    ld1     {v7.8b}, [x9]
    TRIT8   v7.8b, w12, x11, 32
    mov     w14, #3
    mul     w12, w12, w14
    add     x11, x11, #64
    subs    w13, w13, #1
    b.ne    .Lq35_s1

    /* stage 2: qs[16..23] -> x[80 + 8*nn + m], nn = 0..4 (x11 advances 8 f32) */
    mov     w12, #1
    mov     w13, #5
.Lq35_s2:
    add     x9, x10, #16
    ld1     {v7.8b}, [x9]
    TRIT8   v7.8b, w12, x11, 0
    mov     w14, #3
    mul     w12, w12, w14
    add     x11, x11, #32
    subs    w13, w13, #1
    b.ne    .Lq35_s2

    /* stage 3: qh[0..1] -> x[120 + 2*nn + h], nn = 0..3.
     * Place the 2-byte qh pair at byte offset 2*nn of an 8-byte vector
     * (other 6 bytes zero), so 4 TRIT8 calls with p3 = 1,3,9,27 land in
     * disjoint x positions. */
    mov     x14, #0x7f                  /* decodes to trit 1 (weight 0) */
    orr     x14, x14, x14, lsl #8
    orr     x14, x14, x14, lsl #16
    orr     x14, x14, x14, lsl #32
    ldrb    w5, [x10, #24]
    ldrb    w6, [x10, #25]
    orr     x5, x5, x6, lsl #8          /* qh pair (16-bit) */
    mov     w12, #1
    mov     w13, #4
    mov     x17, #0
.Lq35_s3:
    mov     x9, x14
    movz    w16, #0xffff
    lsl     x16, x16, x17
    bic     x9, x9, x16
    lsl     x6, x5, x17
    orr     x9, x9, x6
    str     x9, [sp, #-16]!
    ld1     {v7.8b}, [sp]
    add     sp, sp, #16
    TRIT8   v7.8b, w12, x11, 0
    add     x17, x17, #16
    mov     w16, #3
    mul     w12, w12, w16
    subs    w13, w13, #1
    b.ne    .Lq35_s3

    /* horizontal sum of v8.4s, multiply by d, add to row accumulator */
    faddp   v8.4s, v8.4s, v8.4s
    faddp   v8.4s, v8.4s, v8.4s
    ldr     h3, [x10, #26]
    fcvt    s0, h3
    fmul    s0, s0, s8
    fadd    s9, s9, s0

    add     x28, x28, #1
    b       .Lq35_blk
.Lq35_row_end:
    str     s9, [x21, x26, lsl #2]
    add     x26, x26, #1
    b       .Lq35_row
.Lq35_done:
    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
.Lq35_ret:
    ret
