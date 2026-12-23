/* ARMv8-A Advanced SIMD and scalar FP kernels for the Qwen3 math tests.
 * Default FPCR (round to nearest, gradual underflow). The log and exp
 * helpers below are for RoPE frequencies, not general libm replacements.
 */
    .text
    .globl fast_expf, fast_sincosf, fast_sincos_f64, init_rope_freqs, rmsnorm, silu_mul
    .globl log_f64, exp_f64

/* LLVM's integrated assembler needs a relocation modifier for forward
 * .equ operands in loads. Each :lo12: operand is an absolute byte offset
 * from the table base in x9. Both tables are size-checked below. */

/* Mach-O uses local literal loads from the end of __text. The ELF
 * build keeps the original page-relative rodata addressing. */
.macro load_mc reg, off
    .ifdef DARWIN
    ldr     \reg, L\off
    .else
    ldr     \reg, [x9, :lo12:\off]
    .endif
    .endm

/* Broadcast one word from the float constant table. */
.macro BC vd, off
    load_mc s6, \off
    dup     v\vd\().4s, v6.s[0]
.endm

/* ===================================================================
 * v0.4s = fast_expf(v0), clamped to the same range as shared/math.asm.
 * Also called by silu_mul. Clobbers x9 and v0-v6 only.
 * =================================================================== */
fast_expf:
.Lexp4:
    .ifndef DARWIN
    adrp    x9, mc_f
    add     x9, x9, :lo12:mc_f
    .endif
    BC      4, F_EXP_LO
    fcmge   v5.4s, v0.4s, v4.4s
    fmax    v0.4s, v0.4s, v4.4s
    BC      4, F_EXP_HI
    fmin    v0.4s, v0.4s, v4.4s
    BC      4, F_LOG2E
    fmul    v1.4s, v0.4s, v4.4s
    frintn  v1.4s, v1.4s
    fcvtzs  v2.4s, v1.4s
    BC      4, F_LN2_HI
    fmls    v0.4s, v1.4s, v4.4s
    BC      4, F_LN2_LO
    fmls    v0.4s, v1.4s, v4.4s
    /* Match the fused Horner steps in fast_expf_avx2. */
    BC      3, F_C6
    BC      4, F_C5
    fmla    v4.4s, v3.4s, v0.4s
    BC      3, F_C4
    fmla    v3.4s, v4.4s, v0.4s
    BC      4, F_C3
    fmla    v4.4s, v3.4s, v0.4s
    BC      3, F_C2
    fmla    v3.4s, v4.4s, v0.4s
    fmov    v4.4s, #1.0
    fmla    v4.4s, v3.4s, v0.4s
    fmov    v3.4s, #1.0
    fmla    v3.4s, v4.4s, v0.4s
    BC      4, I_127
    add     v2.4s, v2.4s, v4.4s
    shl     v2.4s, v2.4s, #23
    fmul    v0.4s, v3.4s, v2.4s
    and     v0.16b, v0.16b, v5.16b
    ret

/* ===================================================================
 * (d0=sin, d1=cos) = fast_sincos_f64(d0) - clobbers x0, d0-d5, x9
 * =================================================================== */
fast_sincos_f64:
    .ifndef DARWIN
    adrp    x9, mc_d
    add     x9, x9, :lo12:mc_d
    .endif
    load_mc d1, D_INV_PIO2
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtzs  x0, d1
    /* FMSUB computes the addend minus the product. Subtract both
     * halves of q * pi/2 before evaluating the polynomials. */
    load_mc d2, D_PIO2_HI
    fmsub   d0, d1, d2, d0
    load_mc d2, D_PIO2_LO
    fmsub   d0, d1, d2, d0
    fmul    d2, d0, d0                      /* r^2 */
    load_mc d3, D_SIN_S5             /* Horner evaluation in r^2 */
    load_mc d4, D_SIN_S4
    fmadd   d3, d3, d2, d4
    load_mc d4, D_SIN_S3
    fmadd   d3, d3, d2, d4
    load_mc d4, D_SIN_S2
    fmadd   d3, d3, d2, d4
    load_mc d4, D_SIN_S1
    fmadd   d3, d3, d2, d4
    load_mc d4, D_ONE
    fmadd   d3, d3, d2, d4
    fmul    d3, d3, d0                      /* sin(r) = r*poly */
    load_mc d4, D_COS_C5
    load_mc d5, D_COS_C4
    fmadd   d4, d4, d2, d5
    load_mc d5, D_COS_C3
    fmadd   d4, d4, d2, d5
    load_mc d5, D_COS_C2
    fmadd   d4, d4, d2, d5
    load_mc d5, D_COS_C1
    fmadd   d4, d4, d2, d5
    load_mc d5, D_ONE
    fmadd   d4, d4, d2, d5                  /* cos(r) */
    ands    x0, x0, #3
    b.eq    .Lsc_q0
    cmp     x0, #1
    b.eq    .Lsc_q1
    cmp     x0, #2
    b.eq    .Lsc_q2
    fneg    d0, d4                          /* q3: sin=-cos_r */
    fmov    d1, d3
    ret
.Lsc_q0:
    fmov    d0, d3
    fmov    d1, d4
    ret
.Lsc_q1:
    fmov    d0, d4
    fneg    d1, d3
    ret
.Lsc_q2:
    fneg    d0, d3
    fneg    d1, d4
    ret

fast_sincosf:
    str     x30, [sp, #-16]!
    fcvt    d0, s0
    bl      fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    ldr     x30, [sp], #16
    ret

/* ===================================================================
 * d0 = log_f64(d0)
 * =================================================================== */
log_f64:
    .ifndef DARWIN
    adrp    x9, mc_d
    add     x9, x9, :lo12:mc_d
    .endif
    fmov    x1, d0
    lsr     x2, x1, #52
    sub     x2, x2, #1023
    load_mc x3, D_LOWMASK
    and     x1, x1, x3
    load_mc x3, D_EXP1023
    orr     x1, x1, x3
    fmov    d0, x1
    load_mc d1, D_SQRT2
    fcmp    d0, d1
    b.lo    .Llg_red
    load_mc d1, D_HALF
    fmul    d0, d0, d1
    add     x2, x2, #1
.Llg_red:
    load_mc d1, D_ONE
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d0, d2, d3
    fmul    d2, d0, d0
    load_mc d3, D_INV13
    load_mc d4, D_INV11
    fmadd   d3, d3, d2, d4
    load_mc d4, D_INV9
    fmadd   d3, d3, d2, d4
    load_mc d4, D_INV7
    fmadd   d3, d3, d2, d4
    load_mc d4, D_INV5
    fmadd   d3, d3, d2, d4
    load_mc d4, D_INV3
    fmadd   d3, d3, d2, d4
    load_mc d4, D_ONE
    fmadd   d3, d3, d2, d4
    fmul    d3, d3, d0
    fadd    d3, d3, d3
    scvtf   d4, x2
    load_mc d5, D_LN2
    fmadd   d3, d4, d5, d3                      /* acc + e*ln2 */
    fmov    d0, d3
    ret

/* ===================================================================
 * d0 = exp_f64(d0)
 * =================================================================== */
exp_f64:
    .ifndef DARWIN
    adrp    x9, mc_d
    add     x9, x9, :lo12:mc_d
    .endif
    load_mc d1, D_LOG2E
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtzs  x0, d1
    load_mc d2, D_LN2
    fmsub   d0, d1, d2, d0
    load_mc d3, D_E10
    load_mc d4, D_E9
    fmadd   d3, d3, d0, d4
    load_mc d4, D_E8
    fmadd   d3, d3, d0, d4
    load_mc d4, D_E7
    fmadd   d3, d3, d0, d4
    load_mc d4, D_E6
    fmadd   d3, d3, d0, d4
    load_mc d4, D_E5
    fmadd   d3, d3, d0, d4
    load_mc d4, D_E4
    fmadd   d3, d3, d0, d4
    load_mc d4, D_E3
    fmadd   d3, d3, d0, d4
    load_mc d4, D_HALF
    fmadd   d3, d3, d0, d4
    load_mc d4, D_ONE
    fmadd   d3, d3, d0, d4
    fmadd   d3, d3, d0, d4
    add     x0, x0, #1023
    lsl     x0, x0, #52
    fmov    d2, x0
    fmul    d0, d3, d2
    ret

/* ===================================================================
 * void init_rope_freqs(double *out x0, uint64 head_dim x1, float theta s0)
 * =================================================================== */
init_rope_freqs:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x29, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0                         /* out */
    mov     x20, x1                         /* head_dim */
    fcvt    d0, s0
    bl      log_f64
    ucvtf   d1, x20
    fdiv    d0, d0, d1
    fneg    d0, d0
    str     d0, [sp, #40]                   /* step */
    lsr     x21, x20, #1
    mov     x20, xzr                        /* i */
.Lir_lp:
    cmp     x20, x21
    b.hs    .Lir_done
    add     x2, x20, x20
    ucvtf   d0, x2
    ldr     d1, [sp, #40]
    fmul    d0, d0, d1
    bl      exp_f64
    str     d0, [x19, x20, lsl #3]
    add     x20, x20, #1
    b       .Lir_lp
.Lir_done:
    ldr     x30, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* rmsnorm(out, x, weights, n, eps). Allow out == x and arbitrary n. */
rmsnorm:
    cbz     x3, .Lrn_done
    mov     x4, x1
    /* Qwen3 widths are multiples of 32. Match the four 8-lane
     * accumulators and reduction order of shared/math.asm. A change
     * of a single ULP here can affect subsequent Q8 rounding. */
    tst     x3, #31
    b.ne    .Lrn_narrow
    lsr     x5, x3, #5
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
.Lrn_wide:
    ldp     q2, q3, [x4], #32
    fmla    v16.4s, v2.4s, v2.4s
    fmla    v17.4s, v3.4s, v3.4s
    ldp     q2, q3, [x4], #32
    fmla    v18.4s, v2.4s, v2.4s
    fmla    v19.4s, v3.4s, v3.4s
    ldp     q2, q3, [x4], #32
    fmla    v20.4s, v2.4s, v2.4s
    fmla    v21.4s, v3.4s, v3.4s
    ldp     q2, q3, [x4], #32
    fmla    v22.4s, v2.4s, v2.4s
    fmla    v23.4s, v3.4s, v3.4s
    subs    x5, x5, #1
    b.ne    .Lrn_wide
    fadd    v16.4s, v16.4s, v18.4s
    fadd    v17.4s, v17.4s, v19.4s
    fadd    v20.4s, v20.4s, v22.4s
    fadd    v21.4s, v21.4s, v23.4s
    fadd    v16.4s, v16.4s, v20.4s
    fadd    v17.4s, v17.4s, v21.4s
    fadd    v16.4s, v16.4s, v17.4s
    mov     v1.16b, v16.16b
    b       .Lrn_reduce
.Lrn_narrow:
    lsr     x5, x3, #2
    movi    v1.4s, #0
    cbz     x5, .Lrn_reduce
.Lrn_sum:
    ldr     q2, [x4], #16
    fmla    v1.4s, v2.4s, v2.4s
    subs    x5, x5, #1
    b.ne    .Lrn_sum
.Lrn_reduce:
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    ands    x5, x3, #3
    b.eq    .Lrn_scale
.Lrn_tail:
    ldr     s2, [x4], #4
    fmadd   s1, s2, s2, s1
    subs    x5, x5, #1
    b.ne    .Lrn_tail
.Lrn_scale:
    ucvtf   s2, x3
    fdiv    s1, s1, s2
    fadd    s1, s1, s0
    fsqrt   s1, s1
    fmov    s0, #1.0
    fdiv    s1, s0, s1
    dup     v1.4s, v1.s[0]
    lsr     x5, x3, #2
    cbz     x5, .Lrn_last
.Lrn_apply:
    ldr     q2, [x1], #16
    ldr     q3, [x2], #16
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v2.4s, v2.4s, v3.4s
    str     q2, [x0], #16
    subs    x5, x5, #1
    b.ne    .Lrn_apply
.Lrn_last:
    ands    x5, x3, #3
    b.eq    .Lrn_done
.Lrn_scalar:
    ldr     s2, [x1], #4
    ldr     s3, [x2], #4
    fmul    s2, s2, s1
    fmul    s2, s2, s3
    str     s2, [x0], #4
    subs    x5, x5, #1
    b.ne    .Lrn_scalar
.Lrn_done:
    ret

/* silu_mul(gate, up, n) in place. Use exp(-abs(gate)) to avoid overflow. */
silu_mul:
    str     x30, [sp, #-16]!
    fmov    v17.4s, #1.0
    cbz     x2, .Lsu_done
.Lsu_loop:
    cmp     x2, #4
    b.lo    .Lsu_scalar
    ldr     q16, [x0]
    ldr     q7, [x1], #16
    b       .Lsu_compute
.Lsu_scalar:
    ldr     s16, [x0]
    ldr     s7, [x1], #4
.Lsu_compute:
    fabs    v0.4s, v16.4s
    fneg    v0.4s, v0.4s
    bl      .Lexp4
    fcmlt   v1.4s, v16.4s, #0.0
    bsl     v1.16b, v0.16b, v17.16b
    fadd    v0.4s, v0.4s, v17.4s
    fmul    v1.4s, v1.4s, v16.4s
    fdiv    v1.4s, v1.4s, v0.4s
    fmul    v1.4s, v1.4s, v7.4s
    cmp     x2, #4
    b.lo    .Lsu_store_one
    str     q1, [x0], #16
    subs    x2, x2, #4
    b.ne    .Lsu_loop
    b       .Lsu_done
.Lsu_store_one:
    str     s1, [x0], #4
    subs    x2, x2, #1
    b.ne    .Lsu_loop
.Lsu_done:
    ldr     x30, [sp], #16
    ret

    .ifndef DARWIN
    .section .rodata
    .endif
    /* Derive offsets from the layout so the two cannot drift apart. */
.macro constant name, base, type, value
    .ifdef DARWIN
L\name:
    .else
    .equ    \name, . - \base
    .endif
    .\type  \value
.endm

    .align 4
mc_f:
    constant F_ONE,        mc_f, float,   1.0
    constant F_EXP_HI,     mc_f, float,   88.3762626647949
    constant F_EXP_LO,     mc_f, float,   -87.3365447504000
    constant F_LOG2E,      mc_f, float,   1.4426950408889634
    constant F_LN2_HI,     mc_f, float,   0.693359375
    constant F_LN2_LO,     mc_f, float,   -0.000212194440
    constant F_C2,         mc_f, float,   0.5
    constant F_C3,         mc_f, float,   0.1666666716337204
    constant F_C4,         mc_f, float,   0.0416666679084301
    constant F_C5,         mc_f, float,   0.008333333767950535
    constant F_C6,         mc_f, float,   0.0013888889225199819
    constant I_127,        mc_f, word,    127
    .if (. - mc_f) > 4096
    .error "mc_f exceeds the 12-bit offset range"
    .endif
    .align 4
mc_d:
    constant D_ONE,        mc_d, double,  1.0
    constant D_HALF,       mc_d, double,  0.5
    constant D_SQRT2,      mc_d, double,  1.4142135623730951
    constant D_LN2,        mc_d, double,  0.69314718055994530942
    constant D_LOG2E,      mc_d, double,  1.44269504088896340736
    constant D_INV_PIO2,   mc_d, double,  0.63661977236758134308
    constant D_PIO2_HI,    mc_d, quad,    0x3FF921FB54400000
    constant D_PIO2_LO,    mc_d, quad,    0x3DD0B4611A626331
    constant D_SIN_S1,     mc_d, double,  -0.16666666666666666667
    constant D_SIN_S2,     mc_d, double,  0.00833333333333333333
    constant D_SIN_S3,     mc_d, double,  -0.00019841269841269841
    constant D_SIN_S4,     mc_d, double,  0.00000275573192239859
    constant D_SIN_S5,     mc_d, double,  -0.00000002505210838544
    constant D_COS_C1,     mc_d, double,  -0.5
    constant D_COS_C2,     mc_d, double,  0.04166666666666666667
    constant D_COS_C3,     mc_d, double,  -0.00138888888888888889
    constant D_COS_C4,     mc_d, double,  0.00002480158730158730
    constant D_COS_C5,     mc_d, double,  -0.00000027557319223986
    constant D_INV3,       mc_d, double,  0.33333333333333333333
    constant D_INV5,       mc_d, double,  0.2
    constant D_INV7,       mc_d, double,  0.14285714285714285714
    constant D_INV9,       mc_d, double,  0.11111111111111111111
    constant D_INV11,      mc_d, double,  0.09090909090909090909
    constant D_INV13,      mc_d, double,  0.07692307692307692308
    constant D_E3,         mc_d, double,  0.16666666666666666667
    constant D_E4,         mc_d, double,  0.04166666666666666667
    constant D_E5,         mc_d, double,  0.00833333333333333333
    constant D_E6,         mc_d, double,  0.00138888888888888889
    constant D_E7,         mc_d, double,  0.00019841269841269841
    constant D_E8,         mc_d, double,  0.00002480158730158730
    constant D_E9,         mc_d, double,  0.00000275573192239859
    constant D_E10,        mc_d, double,  0.00000027557319223986
    constant D_LOWMASK,    mc_d, quad,    0x000FFFFFFFFFFFFF
    constant D_EXP1023,    mc_d, quad,    0x3FF0000000000000
    .if (. - mc_d) > 4096
    .error "mc_d exceeds the 12-bit offset range"
    .endif
