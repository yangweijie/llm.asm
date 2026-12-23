    .include "constants.inc"
/* Qwen3 .asmbin v4 split Q4_0 rows: K/2 packed bytes then K/32 FP16
 * scales. A group of 32 bytes stores the low block first, then the high.
 * K is nonzero and divisible by 64. */
    .text
    .global matmul_q4_0, dequant_row_q4_0

    .macro unpack_pair
    ldp     q0, q1, [x9], #32
    ushr    v2.16b, v0.16b, #4
    ushr    v3.16b, v1.16b, #4
    and     v0.16b, v0.16b, v30.16b
    and     v1.16b, v1.16b, v30.16b
    .irp v,v0.16b,v1.16b,v2.16b,v3.16b
    sub     \v, \v, v31.16b
    .endr
    .endm

/* x0=row, x1=FP32 output, x2=K. Clobbers x0-x2,x9,v0-v7,v16,v30-v31,NZCV. */
dequant_row_q4_0:
    movi    v30.16b, #15
    movi    v31.16b, #8
    mov     x9, x0
    add     x0, x0, x2, lsr #1
.Lembed:
    unpack_pair
    .macro expand16 src
    sxtl    v4.8h, \src\().8b
    sxtl2   v5.8h, \src\().16b
    sxtl    v6.4s, v4\().4h
    sxtl2   v7.4s, v4\().8h
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v16.s[0]
    fmul    v7.4s, v7.4s, v16.s[0]
    stp     q6, q7, [x1], #32
    sxtl    v6.4s, v5\().4h
    sxtl2   v7.4s, v5\().8h
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v16.s[0]
    fmul    v7.4s, v7.4s, v16.s[0]
    stp     q6, q7, [x1], #32
    .endm
    ldr     h16, [x0], #2
    fcvt    s16, h16
    expand16 v0
    expand16 v1
    ldr     h16, [x0], #2
    fcvt    s16, h16
    expand16 v2
    expand16 v3
    subs    x2, x2, #64
    b.ne    .Lembed
    ret

/* x0=W, x1=packed Q8_0 input, x2=FP32 output, x3=rows, x4=K.
 * Clobbers x0,x2,x3,x9-x14,v0-v7,v16-v20,v30-v31,NZCV. */
    .macro dot32 a,b,lane
    ldp     q4, q5, [x10], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, \a\().16b, v4.16b
    sdot    v6.4s, \b\().16b, v5.16b
    .else
    /* Two signed products fit int16 even for (-8)*(-128). */
    smull   v6.8h, \a\().8b, v4.8b
    smull2  v7.8h, \a\().16b, v4.16b
    smlal   v6.8h, \b\().8b, v5.8b
    smlal2  v7.8h, \b\().16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     v18.s[\lane], v6.s[0]
    .endm

matmul_q4_0:
    cbz     x3, .Ldone
    movi    v30.16b, #15
    movi    v31.16b, #8
    lsr     x14, x4, #1
    add     x14, x14, x4, lsr #4
.Lrow:
    mov     x9, x0
    mov     x10, x1
    add     x11, x0, x4, lsr #1
    add     x12, x1, x4
    lsr     x13, x4, #7
    movi    v16.4s, #0
    fmov    s17, wzr
    cbz     x13, .Ltail
.Lgroup:
    unpack_pair
    dot32   v0,v1,0
    dot32   v2,v3,1
    unpack_pair
    dot32   v0,v1,2
    dot32   v2,v3,3
    ldr     d19, [x11], #8
    fcvtl   v19.4s, v19.4h
    ldr     q20, [x12], #16
    scvtf   v18.4s, v18.4s
    fmul    v19.4s, v19.4s, v20.4s
    fmla    v16.4s, v18.4s, v19.4s
    subs    x13, x13, #1
    b.ne    .Lgroup
.Ltail:
    /* The AVX2 reference accumulates two remaining blocks separately. */
    tbz     x4, #6, .Lstore
    unpack_pair
    dot32   v0,v1,0
    dot32   v2,v3,1
    ldr     s19, [x11]
    fcvtl   v19.4s, v19.4h
    ldr     d20, [x12]
    scvtf   v18.2s, v18.2s
    fmul    v19.2s, v19.2s, v20.2s
    fmadd   s17, s18, s19, s17
    dup     s18, v18.s[1]
    fmla    s17, s18, v19.s[1]
.Lstore:
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fadd    s16, s16, s17
    str     s16, [x2], #4
    add     x0, x0, x14
    subs    x3, x3, #1
    b.ne    .Lrow
.Ldone:
    ret

/* x0=128-byte header. Return w0=projection mask plus bit 7 for embedding,
 * or -1 on unsupported flags. Clobbers x0-x3 and NZCV. Caller validates
 * dimensions and tensor spans separately. */
    .global q4_mask
q4_mask:
    ldr     w1, [x0, #HDR_FLAGS]
    ldr     w2, [x0, #HDR_VERSION]
    cmp     w2, #ASMBIN_VERSION_V4
    b.eq    .Lv4
    tst     w1, #~7
    b.ne    .Linvalid
    mov     w0, wzr
    ret
.Lv4:
    tst     w1, #~63                    /* excludes Q1 (bits 0..5 allowed) */
    b.ne    .Linvalid
    tst     w1, #HDR_FLAG_FP16_SCALES
    b.eq    .Linvalid
    tst     w1, #(HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED)
    b.eq    .Linvalid
    tst     w1, #HDR_FLAG_Q4K
    b.eq    .Lq4k_ok
    tst     w1, #HDR_FLAG_Q4_LAYERS      /* Q4_K only for layer projections */
    b.eq    .Linvalid
.Lq4k_ok:
    ldr     w0, [x0, #HDR_Q4_MASK]
    tst     w0, #~127
    b.ne    .Linvalid
    tst     w1, #HDR_FLAG_Q4_LAYERS
    b.ne    .Llayers
    cbnz    w0, .Linvalid
    b       .Lembedding
.Llayers:
    cbnz    w0, .Lgroups
    mov     w0, #127                    /* legacy all-Q4 mask */
.Lgroups:
    and     w2, w0, #7
    cbz     w2, .Lgate
    cmp     w2, #7
    b.ne    .Linvalid
.Lgate:
    and     w2, w0, #0x30
    cbz     w2, .Lembedding
    cmp     w2, #0x30
    b.ne    .Linvalid
.Lembedding:
    tst     w1, #HDR_FLAG_Q4_EMBED
    b.eq    .Lvalid
    tst     w1, #HDR_FLAG_TIED_EMB
    b.eq    .Linvalid
    orr     w0, w0, #128
.Lvalid:
    ret
.Linvalid:
    mov     w0, #-1
    ret
