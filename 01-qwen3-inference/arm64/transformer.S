/* Qwen3 v1/v2 Q8_0 and optional v4 Q4_0 loader and single-token forward pass for AArch64.
 * The caller validates token IDs and limits the context to prompt + decode.
 */
    .include "constants.inc"

/* ---- transformer_forward frame (96B saves + 128B locals = 224) ---------- */
    .set F_POS,     96            /* u64 token position                      */
    .set F_LOG,     104           /* u64 compute_logits                      */
    .set F_L,       112           /* u64 layer index                         */
    .set F_IN,      120           /* p_in_norm                               */
    .set F_QN,      128           /* p_q_norm                                */
    .set F_KN,      136           /* p_k_norm                                */
    .set F_POST,    144           /* p_post_norm                             */
    .set F_QP,      152           /* p_q_proj (contig k/v)                   */
    .set F_OP,      176
    .set F_GP,      184           /* p_gate_proj (contig up)                 */
    .set F_DP,      200
    .set F_AS,      208           /* f32 att_scale                           */
    .set F_GQA,     212           /* u32 gqa_ratio                           */
    .set F_LKVB,    216           /* layer_kv_base bytes                     */
    .ifdef PREFILL
    .set F_IDS,     160
    .set F_LIMIT,   168
    .set F_BASE,    192
    .endif
    .set TF_FRAME,  224

/* ---- model_init frame (96B saves + stat buf 160B = 256) ------------------ */
    .set M_STAT,    96
    .set MI_FRAME,  256

/* ---- gqa_attn_range frame (96B saves + 64B locals = 160) ----------------- */
    .set G_BASE,    96            /* u64 layer_kv_base                       */
    .set G_POS,     104           /* u64 pos                                 */
    .set G_SC,      112           /* u32 att_scale bits                      */
    .set G_R,       116           /* u32 gqa_ratio                           */
    .set G_H1,      120           /* u64 h end                               */
    .set G_KVS,     128           /* u64 kv_head_stride                      */
    .set GA_FRAME,  160

    .macro adrl reg, sym
    .ifdef DARWIN
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
    .else
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endif
    .endm

/* ALLOC_BUF: like the x86 macro — align running offset x24, stash relative
 * offset into ctx slot x19+slot, advance by size register.                */
    .macro abuf slot, sz
    add     x24, x24, #63
    bic     x24, x24, #63
    str     x24, [x19, #\slot]
    add     x24, x24, \sz
    .endm

    .ifdef PREFILL
    .macro next_lane target
    add     x19, x19, #CTX_SIZE
    ldr     x8, [sp, #F_LIMIT]
    cmp     x19, x8
    b.lo    \target
    adrl    x19, g_ctx
    .endm
    .macro project_lanes
    ldr     x5, [sp, #F_LIMIT]
    bl      project_tile
    .endm
    .else
    .macro project_lanes
    bl      project
    .endm
    .endif

    .text

    .ifdef Q4
    /* x9 is the scale shift. w15 holds the validated projection mask,
     * including bit 7 for a tied Q4_0 embedding. Only codes halve in size. */
    .macro row_stride dst, k, bit
    lsr     \dst, \k, x9
    add     \dst, \dst, \k
    tbz     w15, #\bit, 1f
    sub     \dst, \dst, \k, lsr #1
1:
    .endm
    .endif

    .globl g_ctx
    .globl model_init
    .globl model_free
    .globl transformer_forward

/* ======================================================================
 * model_init(x0 = Linux path or bare-metal byte count, x1 = max_seq_override)
 * 0 on success, negative error code on failure.
 * ====================================================================== */
model_init:
    stp     x19, x20, [sp, #-MI_FRAME]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    adrl    x19, g_ctx
    mov     x22, x1                         /* max_seq_override */

    .ifdef BAREMETAL
    /* Phase 2 bounds the externally supplied byte count before entry. */
    ldr     x20, =model_base
    mov     x21, x0
    .else
    bl      sys_openat_ro
    cmp     x0, #0
    b.lt    .mi_err
    mov     x23, x0                         /* fd */
    add     x1, sp, #M_STAT
    bl      sys_fstat                       /* x0 = fd still */
    cmp     x0, #0
    b.lt    .mi_err_close
    ldr     x21, [sp, #M_STAT + STAT_ST_SIZE]   /* file size */

    cbz     x21, .mi_err_close
    mov     x0, x21
    mov     x1, x23
    bl      sys_mmap_file
    mov     x20, x0                         /* mmap base */
    mov     x0, x23
    bl      sys_close
    cmp     x20, #0
    b.lt    .mi_err_mmap
    .endif

    cmp     x21, #128
    b.lo    .mi_check

    /* Header magic and model versions supported by this build. */
    ldr     w8, =ASMBIN_MAGIC
    ldr     w9, [x20, #HDR_MAGIC]
    cmp     w9, w8
    b.ne    .mi_err_badhdr
    ldr     w9, [x20, #HDR_VERSION]
    cmp     w9, #ASMBIN_VERSION
    b.eq    .mi_check
    .ifdef Q4
    cmp     w9, #ASMBIN_VERSION_V4
    b.eq    .mi_check
    .endif
    cmp     w9, #ASMBIN_VERSION_V2
    b.ne    .mi_err_badhdr
.mi_check:
    mov     x0, x20                         /* base */
    mov     x1, x21                         /* file size */
    bl      model_check
    mov     x9, x0
    cbz     x9, .mi_check_ok
    adrl    x10, g_model_err
    str     x9, [x10]                         /* message pointer for main */
    mov     x0, x20
    mov     x1, x21
    bl      sys_munmap
    ldr     x0, =-5
    b       .mi_ret
.mi_check_ok:
    .ifdef Q4
    mov     x0, x20
    bl      q4_mask
    str     w0, [x19, #CTX_Q4_MASK]
    ldr     w9, [x20, #HDR_FLAGS]
    tst     w9, #HDR_FLAG_Q4K
    mov     w10, #1                     /* Q4_0 rows */
    mov     w11, #2                     /* Q4_K rows */
    csel    w10, w11, w10, ne
    str     w10, [x19, #CTX_Q4_TYPE]
    .endif
    ldr     w9, [x20, #HDR_VERSION]      /* model_check returned status in x0 */
    ldr     w10, [x20, #HDR_FLAGS]
    tst     w10, #HDR_FLAG_FP16_SCALES
    cset    w11, ne
    cmp     w9, #ASMBIN_VERSION_V2
    b.lo    1f
    mov     w11, #1                         /* v2 always fp16 scales */
1:  str     w11, [x19, #CTX_FP16_SCALES]
    add     w12, w11, #3                    /* scale shift: 3 fp32 / 4 fp16 */
    str     w12, [x19, #CTX_SCALE_SHIFT]
    stp     x20, x21, [x19, #CTX_MMAP_BASE]

    /* scalar dimensions */
    ldr     w8, [x20, #HDR_DIM]
    str     x8, [x19, #CTX_DIM]
    ldr     w8, [x20, #HDR_HIDDEN_DIM]
    str     x8, [x19, #CTX_HIDDEN_DIM]
    ldr     w8, [x20, #HDR_N_LAYERS]
    str     x8, [x19, #CTX_N_LAYERS]
    ldr     w8, [x20, #HDR_N_HEADS]
    str     x8, [x19, #CTX_N_HEADS]
    ldr     w8, [x20, #HDR_N_KV_HEADS]
    str     x8, [x19, #CTX_N_KV_HEADS]
    ldr     w8, [x20, #HDR_HEAD_DIM]
    str     x8, [x19, #CTX_HEAD_DIM]

    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_HEAD_DIM]
    mul     x8, x8, x9
    str     x8, [x19, #CTX_Q_DIM]
    ldr     x8, [x19, #CTX_N_KV_HEADS]
    mul     x8, x8, x9
    str     x8, [x19, #CTX_KV_DIM]

    ldr     w8, [x20, #HDR_VOCAB_SIZE]
    str     x8, [x19, #CTX_VOCAB_SIZE]
    ldr     w8, [x20, #HDR_MAX_SEQ_LEN]     /* x8 zero-extended */
    cbz     x22, .mi_usehdr
    cmp     x22, x8
    b.hi    .mi_usehdr
    mov     x8, x22
.mi_usehdr:
    str     x8, [x19, #CTX_MAX_SEQ]

    ldr     x8, [x20, #HDR_LAYER_STRIDE]
    str     x8, [x19, #CTX_LAYER_STRIDE]
    ldr     w8, [x20, #HDR_EOS_1]
    str     x8, [x19, #CTX_EOS_1]
    ldr     w8, [x20, #HDR_EOS_2]
    str     x8, [x19, #CTX_EOS_2]
    ldr     w8, [x20, #HDR_RMS_EPS]
    str     w8, [x19, #CTX_RMS_EPS]
    ldr     w8, [x20, #HDR_ROPE_THETA]
    str     w8, [x19, #CTX_ROPE_THETA]

    ldr     x8, [x20, #HDR_OFF_EMBED]
    add     x8, x8, x20
    str     x8, [x19, #CTX_EMB_PTR]
    ldr     x9, [x20, #HDR_OFF_LM_HEAD]
    cmp     x9, #0
    add     x9, x9, x20
    csel    x9, x8, x9, eq
    str     x9, [x19, #CTX_LM_HEAD_PTR]
    ldr     x8, [x20, #HDR_OFF_LAYERS]
    add     x8, x8, x20
    str     x8, [x19, #CTX_LAYERS_PTR]
    ldr     x8, [x20, #HDR_OFF_FINAL_NORM]
    add     x8, x8, x20
    str     x8, [x19, #CTX_FINAL_NORM_PTR]

    /* Offsets are relative until mmap. With <=255 layers, KV width
     * <=16384, and a 32-bit context, each cache is below 2^56 bytes. */
    mov     x24, xzr                        /* running offset */

    ldr     x8, [x19, #CTX_DIM]
    lsl     x8, x8, #2                      /* dim * 4 */
    abuf    CTX_BUF_X, x8
    abuf    CTX_BUF_XB, x8

    /* Q/K/V contiguous -> one fused matmul */
    ldr     x8, [x19, #CTX_Q_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_Q, x8
    ldr     x8, [x19, #CTX_KV_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_K, x8
    abuf    CTX_BUF_V, x8

    ldr     x8, [x19, #CTX_Q_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_ATT_OUT, x8

    .ifndef PREFILL
    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    lsl     x8, x8, #2                      /* n_heads * max_seq * 4 */
    abuf    CTX_BUF_ATT_SCR, x8
    .endif

    /* gate/up contiguous -> one fused matmul */
    ldr     x8, [x19, #CTX_HIDDEN_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_GATE, x8
    abuf    CTX_BUF_UP, x8

    .ifndef PREFILL
    ldr     x8, [x19, #CTX_VOCAB_SIZE]
    lsl     x8, x8, #2
    abuf    CTX_BUF_LOGITS, x8
    .endif
    /* quantize_x_q8_0 packs K bytes followed by K/32 FP32 scales. */
    ldr     x8, [x19, #CTX_DIM]
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    cmp     x8, x9
    csel    x8, x8, x9, hs
    ldr     x9, [x19, #CTX_Q_DIM]
    cmp     x8, x9
    csel    x8, x8, x9, hs
    add     x8, x8, x8, lsr #3
    abuf    CTX_BUF_XQ, x8

    /* One double and two floats per head pair. */
    ldr     x8, [x19, #CTX_HEAD_DIM]
    lsl     x8, x8, #2
    .ifndef PREFILL
    abuf    CTX_BUF_INV_FREQ, x8
    .endif
    lsr     x8, x8, #1
    abuf    CTX_BUF_COS, x8
    abuf    CTX_BUF_SIN, x8

    .ifdef PREFILL
    /* Replicate only per-token scratch. Attention scores, logits, RoPE
     * frequencies and KV caches are shared by all lanes. */
    add     x24, x24, #63
    bic     x24, x24, #63
    str     x24, [x19, #CTX_LANE_STRIDE]
    mov     x8, #PREFILL_WIDTH
    mul     x24, x24, x8
    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    lsl     x8, x8, #2                      /* n_heads * max_seq * 4 */
    abuf    CTX_BUF_ATT_SCR, x8
    ldr     x8, [x19, #CTX_VOCAB_SIZE]
    lsl     x8, x8, #2
    abuf    CTX_BUF_LOGITS, x8
    ldr     x8, [x19, #CTX_HEAD_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_INV_FREQ, x8
    .endif

    /* KV caches: n_layers * max_seq * kv_dim * 4 each */
    ldr     x8, [x19, #CTX_N_LAYERS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    ldr     x9, [x19, #CTX_KV_DIM]
    mul     x8, x8, x9
    lsl     x8, x8, #2
    abuf    CTX_BUF_K_CACHE, x8
    abuf    CTX_BUF_V_CACHE, x8

    add     x24, x24, #63
    bic     x24, x24, #63
    str     x24, [x19, #CTX_ARENA_SIZE]

    mov     x0, x24
    bl      sys_mmap_anon
    cmp     x0, #0
    b.lt    .mi_err_arena
    mov     x25, x0                         /* arena base */
    str     x25, [x19, #CTX_ARENA_BASE]

    /* relocate all arena offsets */
    add     x9, x19, #CTX_BUF_X
    add     x10, x19, #CTX_BUF_V_CACHE + 8
.mi_reloc:
    ldr     x11, [x9]
    add     x11, x11, x25
    str     x11, [x9]
    add     x9, x9, #8
    cmp     x9, x10
    b.ne    .mi_reloc

    .ifdef PREFILL
    mov     x0, x19
    bl      init_lanes
    .endif

    /* precompute FP64 RoPE inverse frequencies */
    ldr     s0, [x19, #CTX_ROPE_THETA]
    ldr     x0, [x19, #CTX_BUF_INV_FREQ]
    ldr     x1, [x19, #CTX_HEAD_DIM]
    bl      init_rope_freqs

    mov     x0, xzr
    b       .mi_ret
.mi_err_arena:
    mov     x0, x20
    mov     x1, x21
    bl      sys_munmap
    ldr     x0, =-4
    b       .mi_ret
.mi_err_badhdr:
    mov     x0, x20
    mov     x1, x21
    bl      sys_munmap
    ldr     x0, =-3
    b       .mi_ret
    .ifndef BAREMETAL
.mi_err_mmap:
    ldr     x0, =-2
    b       .mi_ret
.mi_err_close:
    mov     x0, x23
    bl      sys_close
.mi_err:
    ldr     x0, =-1
    .endif
.mi_ret:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #MI_FRAME
    ret

/* ======================================================================
 * const char *model_check(const void *base x0, uint64 size x1)
 * Mirrors shared/transformer.asm model_check: returns 0 (NULL) on
 * success, else a pointer to a static NUL-terminated "error: ..." line
 * describing the first violation. Every tensor and tokenizer table is
 * proven to lie inside the file before model_init reports success.
 * 64-bit arithmetic throughout; a length is compared with what is left
 * after its offset before the offset is ever used.
 * ====================================================================== */
    .globl g_model_err
model_check:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]

    mov     x28, x0
    mov     x8, x1                          /* file size */

    cmp     x8, #128
    b.lo    .mc_fail_short

    /* header file size must not exceed the mapped file */
    ldr     x10, [x28, #HDR_FILE_SIZE]
    cmp     x10, x8
    b.hi    .mc_fail_trunc
    /* Trailing file padding must not extend the declared model. */
    cmp     x10, #128
    b.lo    .mc_fail_range
    mov     x8, x10
    /* Tied models reuse the embedding rows. Untied heads have the
     * same row stride and must name a separate aligned tensor. */
    ldr     x11, [x28, #HDR_OFF_LM_HEAD]
    ldr     w10, [x28, #HDR_FLAGS]
    .ifdef Q4
    mov     x0, x28
    bl      q4_mask
    tbnz    w0, #31, .mc_fail_format
    str     w0, [sp, #88]
    .else
    tst     w10, #~(HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES)
    b.ne    .mc_fail_format
    .endif
    tst     w10, #HDR_FLAG_QK_NORM
    b.eq    .mc_fail_qknorm
    tst     w10, #HDR_FLAG_TIED_EMB
    b.eq    .mc_untied
    cbnz    x11, .mc_fail_tied
    b       .mc_tables
.mc_untied:
    cbz     x11, .mc_fail_nohead
    cmp     x11, #128
    b.lo    .mc_fail_head
    tst     x11, #63
    b.ne    .mc_fail_head
.mc_tables:
    /* tokenizer merge table must be 2^19 slots */
    ldr     w10, [x28, #HDR_HT_MASK]
    ldr     w12, =MODEL_HT_MASK
    cmp     w10, w12
    b.ne    .mc_fail_ht
    /* Positive finite FP32 parameters are required for norm and RoPE. */
    mov     w12, #0x7f800000
    ldr     w10, [x28, #HDR_RMS_EPS]
    cbz     w10, .mc_fail_params
    cmp     w10, w12
    b.hs    .mc_fail_params
    ldr     w10, [x28, #HDR_ROPE_THETA]
    cbz     w10, .mc_fail_params
    cmp     w10, w12
    b.hs    .mc_fail_params
    /* the 8 dims must be non-zero */
    add     x11, x28, #HDR_DIM
    mov     x10, #0
.mc_zero:
    ldr     w12, [x11]
    cbz     w12, .mc_fail_zero
    add     x11, x11, #4
    add     x10, x10, #1
    cmp     x10, #8
    b.lt    .mc_zero
    /* named dims */
    ldr     w19, [x28, #HDR_DIM]
    ldr     w20, [x28, #HDR_HIDDEN_DIM]
    ldr     w21, [x28, #HDR_HEAD_DIM]
    ldr     w22, [x28, #HDR_N_LAYERS]
    ldr     w23, [x28, #HDR_N_HEADS]
    ldr     w24, [x28, #HDR_N_KV_HEADS]
    ldr     w25, [x28, #HDR_VOCAB_SIZE]
    /* layer count sanity */
    cmp     x22, #MODEL_MAX_LAYERS
    b.hi    .mc_fail_layers
    /* dim/hidden/head_dim multiples of 32 */
    and     x12, x19, #31
    cbnz    x12, .mc_fail_mul32
    and     x12, x20, #31
    cbnz    x12, .mc_fail_mul32
    and     x12, x21, #31
    cbnz    x12, .mc_fail_hd
    /* GQA divisibility + q_dim/kv_dim */
    udiv    x10, x23, x24
    msub    x11, x10, x24, x23
    cbnz    x11, .mc_fail_gqa
    mul     x26, x23, x21
    mul     x27, x24, x21
    /* dim/hidden/q_dim <= MODEL_MAX_K */
    cmp     x19, #MODEL_MAX_K
    b.hi    .mc_fail_maxk
    cmp     x20, #MODEL_MAX_K
    b.hi    .mc_fail_maxk
    cmp     x26, #MODEL_MAX_K
    b.hi    .mc_fail_maxk
    /* vocab/special-token sanity */
    ldr     x7, =TOK_THINK_END
    cmp     x25, x7
    b.le    .mc_fail_vocab
    ldr     w10, [x28, #HDR_EOS_1]
    cmp     x10, x25
    b.hs    .mc_fail_vocab
    ldr     w10, [x28, #HDR_EOS_2]
    cmp     x10, x25
    b.hs    .mc_fail_vocab
    /* scale shift (fp32=3, fp16/v2=4) */
    ldr     w10, [x28, #HDR_VERSION]
    cmp     w10, #ASMBIN_VERSION_V2
    b.eq    .mc_v2
    ldr     w10, [x28, #HDR_FLAGS]
    tst     w10, #HDR_FLAG_FP16_SCALES
    b.ne    .mc_v2
    mov     x9, #3
    b       .mc_sh
.mc_v2:
    mov     x9, #4
.mc_sh:
    .ifdef Q4
    ldr     w15, [sp, #88]
    ldr     w13, [x28, #HDR_FLAGS]
    tst     w13, #HDR_FLAG_Q4K
    mov     w13, #63                    /* Q4_0: K multiple of 64 */
    mov     w14, #255                   /* Q4_K: K multiple of 256 */
    csel    w13, w14, w13, ne
    tst     w15, #0x80
    b.ne    .mc_q4_dim
    mov     w14, #0x37                  /* fused QKV and gate/up */
    tst     w15, w14
    b.eq    .mc_q4_o
.mc_q4_dim:
    tst     x19, x13
    b.ne    .mc_fail_format
.mc_q4_o:
    tbz     w15, #3, .mc_q4_down
    tst     x26, x13
    b.ne    .mc_fail_format
.mc_q4_down:
    tbz     w15, #6, .mc_q4_ok
    tst     x20, x13
    b.ne    .mc_fail_format
.mc_q4_ok:
    .endif
    /* Each dimension is a multiple of 32. Every projection therefore
     * spans whole 64-byte blocks even when a row has FP16 scales.
     * Reject unaligned layer bases before computing absolute pointers. */
    ldr     x12, [x28, #HDR_LAYER_STRIDE]
    ldr     x11, [x28, #HDR_OFF_LAYERS]
    orr     x13, x11, x12
    tst     x13, #63
    b.ne    .mc_fail_stride
    add     x11, x19, x21
    lsl     x11, x11, #3                  /* four norm vectors */
    .ifdef Q4
    row_stride x10, x19, 0
    add     x13, x26, x27, lsl #1
    madd    x11, x13, x10, x11
    row_stride x10, x26, 3
    madd    x11, x19, x10, x11
    row_stride x10, x19, 4
    add     x13, x20, x20
    madd    x11, x13, x10, x11
    row_stride x10, x20, 6
    madd    x11, x19, x10, x11
    .else
    lsr     x10, x19, x9
    add     x10, x10, x19                 /* row_stride(dim) */
    add     x13, x27, x20
    add     x13, x26, x13, lsl #1         /* Q, K, V, gate, up rows */
    madd    x11, x13, x10, x11
    add     x13, x26, x20
    lsr     x14, x13, x9
    add     x13, x13, x14                 /* O and down strides */
    madd    x11, x13, x19, x11
    .endif
    cmp     x11, x12
    b.hi    .mc_fail_stride
    /* Tensor data must start beyond the 128-byte header. */
    ldr     x11, [x28, #HDR_OFF_LAYERS]
    cmp     x11, #128
    b.lo    .mc_fail_range
    cmp     x11, x8
    b.hi    .mc_fail_range
    sub     x12, x8, x11
    udiv    x13, x12, x22
    ldr     x12, [x28, #HDR_LAYER_STRIDE]
    cmp     x12, x13
    b.hi    .mc_fail_range
    /* embeddings fit */
    mov     x10, x25
    .ifdef Q4
    row_stride x11, x19, 7
    .else
    mov     x11, x19
    lsr     x11, x11, x9
    add     x11, x11, x19
    .endif
    mul     x10, x10, x11                       /* vocab * row_stride(dim) */
    ldr     x12, [x28, #HDR_OFF_EMBED]
    cmp     x12, #128
    b.lo    .mc_fail_range
    cmp     x12, x8
    b.hi    .mc_fail_range
    sub     x13, x8, x12
    cmp     x10, x13
    b.hi    .mc_fail_range
    ldr     x12, [x28, #HDR_OFF_LM_HEAD]
    cbz     x12, .mc_norm
    cmp     x12, x8
    b.hi    .mc_fail_range
    sub     x13, x8, x12
    cmp     x10, x13
    b.hi    .mc_fail_range
    /* Both matrices have x10 bytes. Their starts must be at least
     * that far apart in either order. Both offsets are in file. */
    ldr     x11, [x28, #HDR_OFF_EMBED]
    subs    x11, x12, x11
    cneg    x11, x11, mi
    cmp     x11, x10
    b.lo    .mc_fail_head
.mc_norm:
    /* final norm fits */
    mov     x10, x19
    lsl     x10, x10, #2
    ldr     x12, [x28, #HDR_OFF_FINAL_NORM]
    cmp     x12, #128
    b.lo    .mc_fail_range
    cmp     x12, x8
    b.hi    .mc_fail_range
    sub     x13, x8, x12
    cmp     x10, x13
    b.hi    .mc_fail_range
    /* tokenizer section header */
    ldr     x12, [x28, #HDR_OFF_TOKENIZER]
    cmp     x12, #128
    b.lo    .mc_fail_tokhdr
    cmp     x12, x8
    b.hi    .mc_fail_tokhdr
    sub     x13, x8, x12                        /* room for the tokenizer section */
    cmp     x13, #TOK_HEADER_BYTES
    b.lt    .mc_fail_tokhdr
    add     x14, x28, x12                        /* tok_base */
    /* b2t table lies inside the section */
    ldr     x15, [x14, #TOKH_OFF_B2T]
    cmp     x15, #TOK_HEADER_BYTES
    b.lo    .mc_fail_tok
    cmp     x15, x13
    b.hi    .mc_fail_tok
    sub     x16, x13, x15
    cmp     x16, #TOK_B2T_BYTES
    b.lt    .mc_fail_tok
    /* merge table lies inside the section */
    ldr     x15, [x14, #TOKH_OFF_HT]
    cmp     x15, #TOK_HEADER_BYTES
    b.lo    .mc_fail_tok
    cmp     x15, x13
    b.hi    .mc_fail_tok
    sub     x16, x13, x15
    ldr     x26, =TOK_HT_BYTES
    cmp     x16, x26
    b.lt    .mc_fail_tok
    /* offsets table (vocab+1 entries) lies inside the section */
    ldr     x15, [x14, #TOKH_OFF_OFFSETS]
    cmp     x15, #TOK_HEADER_BYTES
    b.lo    .mc_fail_tok
    cmp     x15, x13
    b.hi    .mc_fail_tok
    sub     x16, x13, x15
    mov     x17, x25
    lsl     x17, x17, #2
    add     x17, x17, #4
    cmp     x17, x16
    b.hi    .mc_fail_tok
    add     x7, x14, x15                        /* tok_offsets abs */
    /* bytes section pointer (checked only against the section) */
    ldr     x12, [x14, #TOKH_OFF_BYTES]
    cmp     x12, #TOK_HEADER_BYTES
    b.lo    .mc_fail_tok
    cmp     x12, x13
    b.hi    .mc_fail_tok
    sub     x15, x13, x12                         /* room for tok_bytes */
    /* tok_offsets must be non-decreasing; last one must fit */
    ldr     w13, [x7]
    mov     x10, xzr
.mc_offs:
    add     x10, x10, #1
    ldr     w17, [x7, x10, lsl #2]
    cmp     x17, x13
    b.lt    .mc_fail_tokoffs
    mov     x13, x17
    cmp     x10, x25
    b.lt    .mc_offs
    cmp     x13, x15
    b.hi    .mc_fail_tokoffs

    mov     x0, xzr
    b       .mc_ret
    /* --- error paths --- */
.mc_fail_trunc:
    adrl    x0, me_trunc
    b       .mc_ret
.mc_fail_short:
    adrl    x0, me_short
    b       .mc_ret
.mc_fail_params:
    adrl    x0, me_params
    b       .mc_ret
.mc_fail_format:
    adrl    x0, me_format
    b       .mc_ret
.mc_fail_tied:
    adrl    x0, me_tied
    b       .mc_ret
.mc_fail_head:
    adrl    x0, me_head
    b       .mc_ret
.mc_fail_nohead:
    adrl    x0, me_nohead
    b       .mc_ret
.mc_fail_qknorm:
    adrl    x0, me_qknorm
    b       .mc_ret
.mc_fail_ht:
    adrl    x0, me_ht
    b       .mc_ret
.mc_fail_zero:
    adrl    x0, me_zero
    b       .mc_ret
.mc_fail_layers:
    adrl    x0, me_layers
    b       .mc_ret
.mc_fail_mul32:
    adrl    x0, me_mul32
    b       .mc_ret
.mc_fail_hd:
    adrl    x0, me_hd
    b       .mc_ret
.mc_fail_gqa:
    adrl    x0, me_gqa
    b       .mc_ret
.mc_fail_maxk:
    adrl    x0, me_maxk
    b       .mc_ret
.mc_fail_vocab:
    adrl    x0, me_vocab
    b       .mc_ret
.mc_fail_stride:
    adrl    x0, me_stride
    b       .mc_ret
.mc_fail_range:
    adrl    x0, me_range
    b       .mc_ret
.mc_fail_tokhdr:
    adrl    x0, me_tokhdr
    b       .mc_ret
.mc_fail_tok:
    adrl    x0, me_tok
    b       .mc_ret
.mc_fail_tokoffs:
    adrl    x0, me_tokoffs
    b       .mc_ret
.mc_ret:
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldr     x30, [sp, #80]
    ldp     x19, x20, [sp], #96
    ret
/* ======================================================================
 * void model_free(void)
 * ====================================================================== */
model_free:
    adrl    x8, g_ctx
    ldr     x0, [x8, #CTX_ARENA_BASE]
    cbz     x0, .mf_model
    ldr     x1, [x8, #CTX_ARENA_SIZE]
    stp     x29, x30, [sp, #-16]!
    bl      sys_munmap
    ldp     x29, x30, [sp], #16
.mf_model:
    adrl    x8, g_ctx
    ldr     x0, [x8, #CTX_MMAP_BASE]
    cbz     x0, .mf_ret
    ldr     x1, [x8, #CTX_MMAP_SIZE]
    b       sys_munmap                      /* tail */
.mf_ret:
    ret

/* ======================================================================
 * void transformer_forward(uint32 token_id x0, uint64 pos x1,
 *                          int compute_logits x2)
 * ====================================================================== */
/* METAL builds replace this CPU forward pass with metal/host.S. */
    .ifndef METAL
/* In PREFILL builds x0 points to x3 validated token IDs (1..4).
 * x19 steps through lane contexts in increasing position order. */
transformer_forward:
    stp     x19, x20, [sp, #-TF_FRAME]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    adrl    x19, g_ctx
    str     x1, [sp, #F_POS]
    str     x2, [sp, #F_LOG]
    .ifdef PREFILL
    str     x0, [sp, #F_IDS]
    str     x1, [sp, #F_BASE]
    mov     x8, #CTX_SIZE
    madd    x8, x3, x8, x19
    str     x8, [sp, #F_LIMIT]
    .else
    mov     x20, x0                         /* token_id */
    .endif

    /* att_scale = 1/sqrt(head_dim) (f32), gqa_ratio = n_heads/n_kv_heads */
    ldr     x8, [x19, #CTX_HEAD_DIM]
    scvtf   s0, x8
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s2, s1, s0
    str     s2, [sp, #F_AS]
    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    udiv    x8, x8, x9
    str     w8, [sp, #F_GQA]

    .ifdef PREFILL
.tf_embed:
    ldr     x8, [sp, #F_IDS]
    ldr     w20, [x8], #4
    str     x8, [sp, #F_IDS]
    .endif
    /* 1. embedding row dequant -> buf_x */
    ldr     x8, [x19, #CTX_DIM]
    ldr     w9, [x19, #CTX_SCALE_SHIFT]
    .ifdef Q4
    ldr     w15, [x19, #CTX_Q4_MASK]
    row_stride x10, x8, 7
    .else
    lsr     x10, x8, x9
    add     x10, x8, x10                    /* emb row stride */
    .endif
    ldr     x11, [x19, #CTX_EMB_PTR]
    madd    x0, x20, x10, x11
    ldr     x1, [x19, #CTX_BUF_X]
    mov     x2, x8
    ldr     w3, [x19, #CTX_FP16_SCALES]
    .ifdef Q4
    tbz     w15, #7, .tf_embed_q8
    bl      dequant_row_q4_0
    b       .tf_embed_done
.tf_embed_q8:
    .endif
    bl      dequant_row_q8_0
    .ifdef Q4
.tf_embed_done:
    .endif

    /* 2. RoPE cos/sin for this position, once for all layers */
    ldr     x0, [x19, #CTX_BUF_COS]
    ldr     x1, [x19, #CTX_BUF_SIN]
    ldr     x2, [x19, #CTX_BUF_INV_FREQ]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    lsr     x3, x3, #1
    ldr     x4, [sp, #F_POS]
    bl      compute_rope_cs
    .ifdef PREFILL
    ldr     x8, [sp, #F_POS]
    add     x8, x8, #1
    str     x8, [sp, #F_POS]
    next_lane .tf_embed
    ldr     x8, [sp, #F_BASE]
    str     x8, [sp, #F_POS]
    .endif

    /* 3. layer loop */
    str     xzr, [sp, #F_L]
.tf_layer:
    ldr     x8, [sp, #F_L]
    ldr     x9, [x19, #CTX_N_LAYERS]
    cmp     x8, x9
    b.ge    .tf_layers_done
    ldr     x9, [x19, #CTX_LAYER_STRIDE]
    mul     x8, x8, x9
    ldr     x9, [x19, #CTX_LAYERS_PTR]
    add     x8, x8, x9

    str     x8, [sp, #F_IN]                 /* in_norm */
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x8, x8, x10
    str     x8, [sp, #F_QN]                 /* q_norm */
    ldr     x10, [x19, #CTX_HEAD_DIM]
    lsl     x10, x10, #2
    add     x8, x8, x10
    str     x8, [sp, #F_KN]                 /* k_norm */
    add     x8, x8, x10
    str     x8, [sp, #F_POST]               /* post_norm */
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x8, x8, x10

    /* row_stride(K) = K + (K >> scale_shift) */
    ldr     w9, [x19, #CTX_SCALE_SHIFT]
    ldr     x20, [x19, #CTX_DIM]
    .ifdef Q4
    ldr     w15, [x19, #CTX_Q4_MASK]
    row_stride x11, x20, 0
    mov     x20, x11
    .else
    mov     x11, x20
    lsr     x11, x11, x9
    add     x20, x20, x11                   /* dim_stride */
    .endif

    str     x8, [sp, #F_QP]                 /* q_proj */
    ldr     x10, [x19, #CTX_Q_DIM]
    mul     x10, x10, x20
    add     x8, x8, x10

    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x10, x10, x20
    add     x8, x8, x10, lsl #1

    str     x8, [sp, #F_OP]                 /* o_proj */
    ldr     x21, [x19, #CTX_Q_DIM]
    .ifdef Q4
    row_stride x11, x21, 3
    mov     x21, x11
    .else
    mov     x11, x21
    lsr     x11, x11, x9
    add     x21, x21, x11                   /* q_dim_stride */
    .endif
    ldr     x10, [x19, #CTX_DIM]
    mul     x21, x21, x10
    add     x8, x8, x21

    .ifdef Q4
    ldr     x11, [x19, #CTX_DIM]
    row_stride x20, x11, 4
    .endif
    str     x8, [sp, #F_GP]                 /* gate_proj */
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    mul     x10, x10, x20
    add     x8, x8, x10, lsl #1

    str     x8, [sp, #F_DP]                 /* down_proj */

    .ifdef PREFILL
.tf_norm:
    .endif
    /* 3a. in RMSNorm -> buf_xb */
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #F_IN]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm

    .ifdef PREFILL
    next_lane .tf_norm
    .endif

    /* 3b. fused QKV projection */
    .ifdef Q4
    mov     w5, #0
    .endif
    ldr     x0, [sp, #F_QP]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_Q]
    ldr     x3, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_KV_DIM]
    add     x3, x3, x9
    add     x3, x3, x9                      /* M = q_dim + 2*kv_dim */
    ldr     x4, [x19, #CTX_DIM]
    project_lanes

    .ifdef PREFILL
.tf_attention:
    .endif
    /* 3c. Per-head Q/K normalization */
    ldr     x21, [x19, #CTX_BUF_Q]
    ldr     x22, [x19, #CTX_N_HEADS]
    ldr     x23, [x19, #CTX_HEAD_DIM]
    lsl     x23, x23, #2                    /* head_bytes */
.tf_qn:
    mov     x0, x21
    mov     x1, x21
    ldr     x2, [sp, #F_QN]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x21, x21, x23
    subs    x22, x22, #1
    b.ne    .tf_qn

    ldr     x21, [x19, #CTX_BUF_K]
    ldr     x22, [x19, #CTX_N_KV_HEADS]
.tf_kn:
    mov     x0, x21
    mov     x1, x21
    ldr     x2, [sp, #F_KN]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x21, x21, x23
    subs    x22, x22, #1
    b.ne    .tf_kn

    /* 3d. split-half RoPE on Q and K */
    ldr     x0, [x19, #CTX_BUF_Q]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      rope_apply
    ldr     x0, [x19, #CTX_BUF_K]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_KV_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      rope_apply

    /* 3e. KV store, head-major layout cache[l, kv_h, pos, head_dim] */
    ldr     x8, [sp, #F_L]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    ldr     x9, [x19, #CTX_KV_DIM]
    mul     x8, x8, x9
    lsl     x8, x8, #2
    str     x8, [sp, #F_LKVB]

    ldr     x20, [x19, #CTX_HEAD_DIM]
    lsl     x20, x20, #2                    /* head_bytes */
    ldr     x21, [x19, #CTX_MAX_SEQ]
    mul     x21, x21, x20                   /* kv_head_stride */
    ldr     x22, [sp, #F_POS]
    mul     x22, x22, x20
    add     x8, x8, x22                     /* + pos offset */

    ldr     x23, [x19, #CTX_BUF_K_CACHE]
    add     x23, x23, x8
    ldr     x24, [x19, #CTX_BUF_V_CACHE]
    add     x24, x24, x8
    ldr     x25, [x19, #CTX_BUF_K]
    ldr     x26, [x19, #CTX_BUF_V]
    ldr     x27, [x19, #CTX_N_KV_HEADS]
.tf_kvh:
    mov     x28, xzr
.tf_kvc:
    cmp     x28, x20
    b.ge    .tf_kvhn
    add     x9, x25, x28
    ldr     q0, [x9]
    ldr     q1, [x9, #16]
    add     x10, x23, x28
    str     q0, [x10]
    str     q1, [x10, #16]
    add     x9, x26, x28
    ldr     q2, [x9]
    ldr     q3, [x9, #16]
    add     x10, x24, x28
    str     q2, [x10]
    str     q3, [x10, #16]
    add     x28, x28, #32
    b       .tf_kvc
.tf_kvhn:
    add     x25, x25, x20
    add     x26, x26, x20
    add     x23, x23, x21
    add     x24, x24, x21
    subs    x27, x27, #1
    b.ne    .tf_kvh

    /* 3f. Grouped-query attention */
    ldr     x0, [sp, #F_LKVB]
    ldr     x1, [sp, #F_POS]
    ldr     w9, [sp, #F_GQA]
    lsl     x9, x9, #32
    ldr     s2, [sp, #F_AS]
    fmov    w10, s2
    orr     x2, x9, x10                     /* packed = ratio<<32 | scale bits */
    ldr     x3, [x19, #CTX_N_HEADS]
    mov     x4, x3
    mov     x3, xzr
    .ifdef PREFILL
    mov     x5, x19
    .endif
    bl      gqa_attn_range
    .ifdef PREFILL
    ldr     x8, [sp, #F_POS]
    add     x8, x8, #1
    str     x8, [sp, #F_POS]
    next_lane .tf_attention
    ldr     x8, [sp, #F_BASE]
    str     x8, [sp, #F_POS]
    .endif

    /* 3g. O-proj + residual */
    .ifdef Q4
    mov     w5, #3
    .endif
    ldr     x0, [sp, #F_OP]
    ldr     x1, [x19, #CTX_BUF_ATT_OUT]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_Q_DIM]
    project_lanes

    .ifdef PREFILL
.tf_post:
    .endif
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add

    /* 3h. post-attn RMSNorm + SwiGLU MLP + residual */
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #F_POST]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    .ifdef PREFILL
    next_lane .tf_post
    .endif

    .ifdef Q4
    mov     w5, #4
    .endif
    ldr     x0, [sp, #F_GP]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_GATE]
    ldr     x3, [x19, #CTX_HIDDEN_DIM]
    lsl     x3, x3, #1                      /* M = 2 * hidden_dim */
    ldr     x4, [x19, #CTX_DIM]
    project_lanes

    .ifdef PREFILL
.tf_silu:
    .endif
    ldr     x0, [x19, #CTX_BUF_GATE]
    ldr     x1, [x19, #CTX_BUF_UP]
    ldr     x2, [x19, #CTX_HIDDEN_DIM]
    bl      silu_mul
    .ifdef PREFILL
    next_lane .tf_silu
    .endif
    ldr     x0, [sp, #F_DP]
    ldr     x1, [x19, #CTX_BUF_GATE]
    .ifdef Q4
    mov     w5, #6
    .endif
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_HIDDEN_DIM]
    project_lanes

    .ifdef PREFILL
.tf_residual:
    .endif
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add
    .ifdef PREFILL
    next_lane .tf_residual
    .endif

    ldr     x8, [sp, #F_L]
    add     x8, x8, #1
    str     x8, [sp, #F_L]
    b       .tf_layer

.tf_layers_done:
    ldr     x8, [sp, #F_LOG]
    cbz     x8, .tf_ret

    .ifdef PREFILL
    ldr     x19, [sp, #F_LIMIT]
    sub     x19, x19, #CTX_SIZE
    .endif
    /* 4. final RMSNorm + LM head */
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    ldr     x0, [x19, #CTX_LM_HEAD_PTR]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     x3, [x19, #CTX_VOCAB_SIZE]
    ldr     x4, [x19, #CTX_DIM]
    .ifdef Q4
    mov     w5, #7
    .endif
    bl      project

.tf_ret:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #TF_FRAME
    ret
    .endif

/* ======================================================================
 * void gqa_attn_range(uint64 layer_kv_base x0, uint64 pos x1,
 *                     uint64 packed x2, uint64 h0 x3, uint64 h1 x4)
 * packed = (gqa_ratio << 32) | att_scale_f32_bits
 * Attention over cache[l, kv_h, pos, head_dim] (head-major).
 * ====================================================================== */
gqa_attn_range:
    stp     x19, x20, [sp, #-GA_FRAME]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    str     x0, [sp, #G_BASE]
    str     x1, [sp, #G_POS]
    str     w2, [sp, #G_SC]
    lsr     x9, x2, #32
    str     w9, [sp, #G_R]
    str     x4, [sp, #G_H1]
    mov     x19, x3                         /* h = h0 */
    .ifdef PREFILL
    mov     x28, x5                         /* current lane */
    .else
    adrl    x28, g_ctx
    .endif

    ldr     x20, [x28, #CTX_HEAD_DIM]
    lsl     x20, x20, #2                    /* head_bytes */
    ldr     x9, [x28, #CTX_MAX_SEQ]
    mul     x9, x9, x20
    str     x9, [sp, #G_KVS]

.ga_h:
    ldr     x8, [sp, #G_H1]
    cmp     x19, x8
    b.ge    .ga_done

    /* kv_h = h / gqa_ratio; x23 = kv slice byte offset */
    ldr     w9, [sp, #G_R]
    udiv    x10, x19, x9
    ldr     x11, [sp, #G_KVS]
    mul     x10, x10, x11
    ldr     x11, [sp, #G_BASE]
    add     x23, x10, x11

    /* q_head = buf_q + h*head_bytes */
    ldr     x21, [x28, #CTX_BUF_Q]
    mul     x10, x19, x20
    add     x21, x21, x10

    /* scr_h = buf_att_scr + h*max_seq*4 */
    mov     x22, x19
    ldr     x9, [x28, #CTX_MAX_SEQ]
    mul     x22, x22, x9
    lsl     x22, x22, #2
    ldr     x9, [x28, #CTX_BUF_ATT_SCR]
    add     x22, x22, x9

    /* scores: dot(q_head, k[t]) * att_scale, t=0..pos.
       LIVE: x21=q_head, x26=k_ptr (callee-saved across dot!), x22=scr, x25=t, x24=n */
    ldr     x26, [x28, #CTX_BUF_K_CACHE]
    add     x26, x26, x23
    ldr     x24, [sp, #G_POS]
    add     x24, x24, #1                  /* n = pos+1 */
    mov     x25, xzr
.ga_sc:
    mov     x0, x21
    mov     x1, x26
    ldr     x2, [x28, #CTX_HEAD_DIM]
    prfm    pldl1strm, [x26, x20]          /* prefetch next k row */
    bl      dot_f32
    ldr     w9, [sp, #G_SC]
    fmov    s1, w9
    fmul    s0, s0, s1
    str     s0, [x22, x25, lsl #2]
    add     x26, x26, x20
    add     x25, x25, #1
    cmp     x25, x24
    b.lt    .ga_sc

    /* softmax over t = 0..pos (x22=scr may advance: copy pointer!) */
    mov     x0, x22
    mov     x1, x24
    bl      softmax

    /* zero att_head = buf_att_out + h*head_bytes */
    ldr     x27, [x28, #CTX_BUF_ATT_OUT]
    mul     x10, x19, x20
    add     x27, x27, x10
    mov     x9, x27
    add     x10, x27, x20
    movi    v0.16b, #0
.ga_z:
    cmp     x9, x10
    b.ge    .ga_vsetup
    stp     q0, q0, [x9], #32
    b       .ga_z
.ga_vsetup:
    /* att_head += prob[t]*v[t]. LIVE: x27=att_head, x26=v_ptr, x23=scr_walk, x25=t, x24=n */
    ldr     x26, [x28, #CTX_BUF_V_CACHE]
    add     x26, x26, x23
    mov     x23, x22                      /* prob walk from scr base */
    mov     x25, xzr
.ga_v:
    ldr     s0, [x23], #4
    mov     x0, x27
    mov     x1, x26
    ldr     x2, [x28, #CTX_HEAD_DIM]
    prfm    pldl1strm, [x26, x20]          /* prefetch next v row */
    bl      saxpy_f32
    add     x26, x26, x20
    add     x25, x25, #1
    cmp     x25, x24
    b.lt    .ga_v

.ga_next:
    add     x19, x19, #1
    b       .ga_h

.ga_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #GA_FRAME
    ret

/* project(W, x, out, rows, K). Q4 builds also take the mask bit
 * index in w5 (0/3/4/6 for fused groups, 7 for the tied output head). */
project:
    .ifdef Q4
    str     x5, [sp, #-16]!
    .endif
    stp     x0, x2, [sp, #-48]!
    stp     x3, x4, [sp, #16]
    stp     x19, x30, [sp, #32]
    adrl    x19, g_ctx
    mov     x0, x1
    mov     x1, x4
    ldr     x2, [x19, #CTX_BUF_XQ]
    bl      quantize_x_q8_0
    ldr     x1, [x19, #CTX_BUF_XQ]
    ldr     w6, [x19, #CTX_FP16_SCALES]
    ldp     x19, x30, [sp, #32]
    ldp     x5, x3, [sp, #16]
    ldp     x0, x2, [sp], #48
    .ifdef Q4
    ldr     x7, [sp], #16
    adrl    x8, g_ctx
    ldr     w8, [x8, #CTX_Q4_MASK]
    lsr     w8, w8, w7
    tbz     w8, #0, .Lproject_q8
    mov     x4, x3
    mov     x3, x5
    adrl    x8, g_ctx
    ldr     w8, [x8, #CTX_Q4_TYPE]
    cmp     w8, #2
    b.ne    .Lproject_q4_0
    cmp     w7, #7
    b.eq    .Lproject_q4_0             /* tied embedding / LM head stays Q4_0 */
    b       matmul_q4_k
.Lproject_q4_0:
    b       matmul_q4_0
.Lproject_q8:
    .endif
    mov     x4, xzr
    .ifdef DARWIN_THREADS
    b       darwin_project
    .else
    b       matmul_q8_0_range
    .endif

/* dequant_row_q8_0(row, out, K, fp16_scales) */
    .globl dequant_row_q8_0
dequant_row_q8_0:
    add     x4, x0, x2
.Ldeq_block:
    cbz     w3, .Ldeq_single
    ldr     h0, [x4], #2
    fcvt    s0, h0
    b       .Ldeq_bytes
.Ldeq_single:
    ldr     s0, [x4], #4
.Ldeq_bytes:
    mov     w5, #32
.Ldeq_loop:
    ldrsb   w6, [x0], #1
    scvtf   s1, w6
    fmul    s1, s1, s0
    str     s1, [x1], #4
    subs    w5, w5, #1
    b.ne    .Ldeq_loop
    subs    x2, x2, #32
    b.ne    .Ldeq_block
    ret

    .ifdef DARWIN
    .const
    .else
    .section .rodata
    .endif
    .align 4
me_short:
    .asciz "error: model file is shorter than the 128-byte .asmbin header\n"
me_trunc:
    .asciz "error: model file is shorter than its header says (truncated or incomplete copy)\n"
me_params:
    .asciz "error: invalid RMS epsilon or RoPE theta\n"
me_format:
    .ifdef Q4
    .asciz "error: unsupported Q8_0/Q4_0 flags or shape\n"
    .else
    .asciz "error: unsupported flags in Q8_0 model\n"
    .endif
me_tied:
    .asciz "error: model header sets both tied embeddings and an lm_head offset\n"
me_head:
    .asciz "error: invalid lm_head offset\n"
me_nohead:
    .asciz "error: model header has neither tied embeddings nor an lm_head\n"
me_qknorm:
    .asciz "error: model header lacks the QK-norm flag: not a Qwen3 .asmbin\n"
me_ht:
    .asciz "error: tokenizer merge table is not 2^19 slots\n"
me_zero:
    .asciz "error: model header has a zero dimension\n"
me_layers:
    .asciz "error: model has more than 255 layers\n"
me_mul32:
    .asciz "error: dim and hidden_dim must be multiples of 32\n"
me_hd:
    .asciz "error: head_dim must be a multiple of 32\n"
me_gqa:
    .asciz "error: n_heads must be a multiple of n_kv_heads\n"
me_maxk:
    .asciz "error: dim, hidden_dim and n_heads*head_dim must be at most 16384\n"
me_vocab:
    .asciz "error: vocab_size is too small for the Qwen3 special tokens\n"
me_stride:
    .asciz "error: layer_stride is smaller than one layer's tensors\n"
me_range:
    .asciz "error: invalid tensor range in the model header\n"
me_tokhdr:
    .asciz "error: tokenizer section header lies outside the file\n"
me_tok:
    .asciz "error: a tokenizer table lies outside the file\n"
me_tokoffs:
    .asciz "error: tokenizer token offsets descend or run past the token bytes\n"

    .bss
    .align 2
    .balign 64
g_ctx:
    .ifdef PREFILL
    .space CTX_SIZE * PREFILL_WIDTH
    .else
    .space CTX_SIZE
    .endif

    .align 3
g_model_err:
    .space 8
