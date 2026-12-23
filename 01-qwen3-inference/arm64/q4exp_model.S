/* Qwen4-35B-A3B (qwen4exp) CPU forward for AArch64. Zero C, zero libc.
 *
 * q4_init(idx_ptr, f0_ptr, f1_ptr) -> 0 on success, -1 on bad magic.
 *   Parses the fixed-layout q4idx sidecar (512 B header + 64 B entries)
 *   produced by scripts/qwen4_pack.py and builds direct mmap pointers for
 *   every tensor. All GGUF weights stay in their on-disk layouts.
 *
 * q4_dequant_row(dtype, W_row, out_f32, K) -> void
 *   Dispatches to the matching q4exp.S dequant_row_* kernel.
 *
 * q4_proj_q8(W, x_packed, out, rows, K, dtype, tmp_f32) -> void
 *   dequantizes one weight row at a time into tmp_f32 (K floats) and
 *   computes out[r] = dot(dequant(W[r]), x_packed) via matmul_f32_q8_0.
 *   Q8_0 weights use matmul_q8_0_ggml directly (exact integer dot).
 *
 * q4_proj_f32(W, x_f32, out, rows, K) -> void
 *   tail call to matmul_f32 (for F32 router / shared-expert gate tensors).
 */
    .text
    .global q4_init, q4_dequant_row, q4_proj_q8, q4_proj_f32
    .global q4_row_bytes, q4_tensor, q4_tensor_dtype

    .macro adrl reg, sym
    .ifdef DARWIN
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
    .else
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endif
    .endm

/* q4_init(x0=idx, x1=f0, x2=f1) -> x0=0 or -1 */
q4_init:
    sub     sp, sp, #96
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    ldr     w9, [x0]
    ldr     w10, =0x58493451             /* "Q4IX" little-endian */
    cmp     w9, w10
    b.ne    .Lqi_fail
    mov     x19, x0                      /* idx */
    mov     x20, x1                      /* f0 */
    mov     x21, x2                      /* f1 */
    /* copy 512-byte header */
    adrl    x22, q4_hdr
    mov     x23, #31                     /* 31..0 -> 32 * 16 B = 512 B */
.Lqi_hdr:
    ldr     q0, [x19, x23, lsl #4]
    str     q0, [x22, x23, lsl #4]
    subs    x23, x23, #1
    b.pl    .Lqi_hdr
    /* tensor table */
    adrl    x9, q4_hdr
    ldr     w23, [x9, #8]                /* n_tensors */
    add     x24, x19, #512               /* entry cursor */
    mov     x25, #0                      /* i */
.Lqi_entry:
    cmp     x25, x23
    b.hs    .Lqi_ok
    ldr     w9, [x24, #0]                /* role */
    ldr     w10, [x24, #4]               /* layer */
    ldr     w11, [x24, #8]               /* dtype */
    ldr     w12, [x24, #12]              /* ndims */
    ldr     x13, [x24, #16]              /* dims[0] = K */
    ldr     w14, [x24, #48]              /* file */
    ldr     x15, [x24, #56]              /* offset */
    cbz     w14, 1f
    mov     x16, x21
    b       2f
1:
    mov     x16, x20
2:
    add     x16, x16, x15               /* direct tensor pointer */
    cmn     w10, #1                      /* layer == 0xFFFFFFFF (global) */
    b.ne    .Lqi_layer
    /* global role 1..7 */
    cmp     w9, #8
    b.hs    .Lqi_next
    adrl    x17, q4_t_global
    str     x16, [x17, x9, lsl #3]
    adrl    x17, q4_g_dtype
    str     w11, [x17, x9, lsl #2]
    adrl    x17, q4_g_K
    str     w13, [x17, x9, lsl #2]
    b       .Lqi_next
.Lqi_layer:
    cmp     w9, #10
    b.lo    .Lqi_next
    cmp     w9, #80
    b.hs    .Lqi_next
    cmp     w10, #40
    b.hs    .Lqi_next
    sub     w9, w9, #10
    mov     x17, #70
    mul     x17, x10, x17
    add     x17, x17, x9
    adrl    x14, q4_t_layer
    str     x16, [x14, x17, lsl #3]
    adrl    x14, q4_t_dtype
    str     w11, [x14, x17, lsl #2]
    adrl    x14, q4_t_K
    str     w13, [x14, x17, lsl #2]
.Lqi_next:
    add     x24, x24, #64
    add     x25, x25, #1
    b       .Lqi_entry
.Lqi_ok:
    mov     x0, #0
    b       .Lqi_ret
.Lqi_fail:
    mov     x0, #-1
.Lqi_ret:
    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #96
    ret

/* q4_tensor(role, layer) -> x0 = pointer (layer = -1 for global) */
q4_tensor:
    cmp     x1, #0
    b.lt    .Lqt_global
    cmp     x1, #40
    b.hs    .Lqt_null
    cmp     x0, #10
    b.lo    .Lqt_null
    cmp     x0, #80
    b.hs    .Lqt_null
    sub     x0, x0, #10
    mov     x2, #70
    mul     x1, x1, x2
    add     x0, x1, x0
    adrl    x2, q4_t_layer
    ldr     x0, [x2, x0, lsl #3]
    ret
.Lqt_global:
    cmp     x0, #8
    b.hs    .Lqt_null
    adrl    x2, q4_t_global
    ldr     x0, [x2, x0, lsl #3]
    ret
.Lqt_null:
    mov     x0, #0
    ret

/* q4_tensor_dtype(role, layer) -> x0 = dtype (layer = -1 for global) */
q4_tensor_dtype:
    cmp     x1, #0
    b.lt    .Lqd_global
    cmp     x1, #40
    b.hs    .Lqd_null
    cmp     x0, #10
    b.lo    .Lqd_null
    cmp     x0, #80
    b.hs    .Lqd_null
    sub     x0, x0, #10
    mov     x2, #70
    mul     x1, x1, x2
    add     x0, x1, x0
    adrl    x2, q4_t_dtype
    ldr     w0, [x2, x0, lsl #2]
    ret
.Lqd_global:
    cmp     x0, #8
    b.hs    .Lqd_null
    adrl    x2, q4_g_dtype
    ldr     w0, [x2, x0, lsl #2]
    ret
.Lqd_null:
    mov     w0, #0
    ret

/* q4_row_bytes(dtype w0, K w1) -> x0 = bytes per row */
q4_row_bytes:
    cmp     w0, #0                      /* F32 */
    b.eq    .Lrb_f32
    cmp     w0, #30                     /* BF16 */
    b.eq    .Lrb_f16
    cmp     w0, #1                      /* F16 */
    b.eq    .Lrb_f16
    cmp     w0, #8                      /* Q8_0: 34 B / 32 */
    b.eq    .Lrb_q8
    cmp     w0, #20                     /* IQ4_NL: 18 B / 32 */
    b.eq    .Lrb_iq4nl
    cmp     w0, #12                     /* Q4_K: 144 B / 256 */
    b.eq    .Lrb_q4k
    cmp     w0, #13                     /* Q5_K: 176 B / 256 */
    b.eq    .Lrb_q5k
    cmp     w0, #16                     /* IQ2_XXS: 66 B / 256 */
    b.eq    .Lrb_iq2xxs
    cmp     w0, #17                     /* IQ2_XS: 74 B / 256 */
    b.eq    .Lrb_iq2xs
    cmp     w0, #19                     /* IQ1_S: 50 B / 256 */
    b.eq    .Lrb_iq1s
    cmp     w0, #29                     /* IQ1_M: 56 B / 256 */
    b.eq    .Lrb_iq1m
    mov     x0, #0
    ret
.Lrb_f32:
    lsl     x0, x1, #2
    ret
.Lrb_f16:
    lsl     x0, x1, #1
    ret
.Lrb_q8:
    lsr     x0, x1, #5
    mov     x2, #34
    mul     x0, x0, x2
    ret
.Lrb_iq4nl:
    lsr     x0, x1, #5
    mov     x2, #18
    mul     x0, x0, x2
    ret
.Lrb_q4k:
    lsr     x0, x1, #8
    mov     x2, #144
    mul     x0, x0, x2
    ret
.Lrb_q5k:
    lsr     x0, x1, #8
    mov     x2, #176
    mul     x0, x0, x2
    ret
.Lrb_iq2xxs:
    lsr     x0, x1, #8
    mov     x2, #66
    mul     x0, x0, x2
    ret
.Lrb_iq2xs:
    lsr     x0, x1, #8
    mov     x2, #74
    mul     x0, x0, x2
    ret
.Lrb_iq1s:
    lsr     x0, x1, #8
    mov     x2, #50
    mul     x0, x0, x2
    ret
.Lrb_iq1m:
    lsr     x0, x1, #8
    mov     x2, #56
    mul     x0, x0, x2
    ret

/* q4_dequant_row(dtype w0, W_row x1, out x2, K x3) */
q4_dequant_row:
    mov     w9, w0
    mov     x0, x1
    mov     x1, x2
    mov     x2, x3                      /* ABI of dequant_row_*: (row, out, K) */
    cmp     w9, #0
    b.eq    .Ldq_f32
    cmp     w9, #1
    b.eq    .Ldq_f16
    cmp     w9, #8
    b.eq    .Ldq_q8
    cmp     w9, #12
    b.eq    .Ldq_q4k
    cmp     w9, #13
    b.eq    .Ldq_q5k
    cmp     w9, #16
    b.eq    .Ldq_iq2xxs
    cmp     w9, #17
    b.eq    .Ldq_iq2xs
    cmp     w9, #19
    b.eq    .Ldq_iq1s
    cmp     w9, #20
    b.eq    .Ldq_iq4nl
    cmp     w9, #29
    b.eq    .Ldq_iq1m
    cmp     w9, #30
    b.eq    .Ldq_bf16
    ret
.Ldq_f32:
    lsl     x4, x2, #2
.Ldq_f32_lp:
    cbz     x4, .Ldq_done
    ldr     s0, [x0], #4
    str     s0, [x1], #4
    sub     x4, x4, #4
    b       .Ldq_f32_lp
.Ldq_f16:
    b       dequant_row_f16
.Ldq_q8:
    b       deq_q8_0_row
.Ldq_q4k:
    b       dequant_row_q4_k_ggml
.Ldq_q5k:
    b       dequant_row_q5_k_ggml
.Ldq_iq2xxs:
    b       dequant_row_iq2_xxs
.Ldq_iq2xs:
    b       dequant_row_iq2_xs
.Ldq_iq1s:
    b       dequant_row_iq1_s
.Ldq_iq4nl:
    b       dequant_row_iq4_nl
.Ldq_iq1m:
    b       dequant_row_iq1_m
.Ldq_bf16:
    b       dequant_row_bf16
.Ldq_done:
    ret

/* deq_q8_0_row(x0=row, x1=out f32, x2=K): GGML Q8_0 block row */
deq_q8_0_row:
    cbz     x2, .Ldq_done
    ldr     h3, [x0], #2
    fcvt    s0, h3
    mov     x4, #32
.Ldq_q8_lp:
    ldrsb   w5, [x0], #1
    scvtf   s1, w5
    fmul    s1, s1, s0
    str     s1, [x1], #4
    subs    x4, x4, #1
    b.ne    .Ldq_q8_lp
    subs    x2, x2, #32
    b.ne    deq_q8_0_row
    ret

/* q4_proj_q8(x0=W, x1=x_packed, x2=out, x3=rows, x4=K, x5=dtype, x6=tmp) */
q4_proj_q8:
    cbz     x3, .Lpq_done
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    mov     x19, x0                      /* W */
    mov     x20, x1                      /* x_packed */
    mov     x21, x2                      /* out */
    mov     x22, x3                      /* rows */
    mov     x23, x6                      /* tmp */
    mov     x24, x4                      /* K (callee-saved across dot calls) */
    mov     x25, x5                      /* dtype */
    mov     x0, x25
    mov     x1, x24                      /* K */
    bl      q4_row_bytes
    mov     x26, x0                      /* row_bytes (callee-saved) */
    cmp     w25, #8                      /* Q8_0: exact integer dot path */
    b.eq    .Lpq_q8
.Lpq_row:
    mov     x0, x25
    mov     x1, x19
    mov     x2, x23
    mov     x3, x24
    bl      q4_dequant_row
    mov     x0, x23
    mov     x1, x20
    mov     x2, x21
    mov     x3, #1
    mov     x4, x24
    bl      matmul_f32_q8_0
    add     x19, x19, x26
    add     x21, x21, #4
    subs    x22, x22, #1
    b.ne    .Lpq_row
    b       .Lpq_ret
.Lpq_q8:
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, #1
    mov     x4, x24
    bl      matmul_q8_0_ggml
    add     x19, x19, x26
    add     x21, x21, #4
    subs    x22, x22, #1
    b.ne    .Lpq_q8
.Lpq_ret:
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
.Lpq_done:
    ret

/* q4_proj_f32(x0=W, x1=x, x2=out, x3=rows, x4=K) */
q4_proj_f32:
    b       matmul_f32

    .bss
    .align 4
q4_hdr:
    .space 512
q4_t_global:
    .space 8*8
q4_g_dtype:
    .space 8*4
q4_g_K:
    .space 8*4
q4_t_layer:
    .space 40*70*8
q4_t_dtype:
    .space 40*70*4
q4_t_K:
    .space 40*70*4
