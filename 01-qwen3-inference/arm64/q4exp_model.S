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

/* Long-context workspace sizing. The GGUF advertises 1048576 positions, but
 * the QSA key/value caches here are allocated for Q4_CTX positions; q4_forward
 * rejects pos >= Q4_CTX (returns -1) rather than overrunning them.
 *   dense path  : pos <  top_k (2048) -> cells[0..pos]
 *   sparse path : pos >= top_k        -> top_k selected + <4 tail cells
 * Q4_NB = Q4_CTX/4 packed indexer blocks (one block = 4 positions).
 * Q4_TOPK_CELLS may be overridden at assembly time (-Wa,-defsym,Q4_TOPK_CELLS=16)
 * to exercise the sparse path at a small position. */
    .set    Q4_CTX, 4096
    .set    Q4_NB,  Q4_CTX/4
    .ifndef Q4_TOPK_CELLS
    .set    Q4_TOPK_CELLS, 2048
    .endif
    .set    Q4_NTOP, Q4_TOPK_CELLS/4
    .if     Q4_TOPK_CELLS > 2048
    .error  "Q4_TOPK_CELLS must be <= 2048 (q4_cells / q4_scores hold 2051)"
    .endif

    .macro adrl reg, sym
    .ifdef DARWIN
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
    .else
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endif
    .endm

/* pointer accessors for harness diagnostics (same adrl resolution as kernel) */
    .global q4_ptr_qry, q4_ptr_key, q4_ptr_gated, q4_ptr_ple_out, q4_ptr_nrm, q4_ptr_emb
q4_ptr_qry:    adrl x0, q4_qry; ret
q4_ptr_key:    adrl x0, q4_key; ret
q4_ptr_gated:  adrl x0, q4_gated; ret
q4_ptr_ple_out: adrl x0, q4_ple_out; ret
q4_ptr_nrm:    adrl x0, q4_nrm; ret
q4_ptr_emb:    adrl x0, q4_emb; ret
    .global q4_init, q4_dequant_row, q4_proj_q8, q4_proj_f32q, q4_proj_f32
    .global q4_row_bytes, q4_tensor, q4_tensor_dtype
    .global q4_proj_role, q4_proj_f32_role, q4_hc_read, q4_hc_write
    .global q4_gdn, conv1d_silu_gdn, q4_moe, q4_qsa, q4_ple, q4_forward
    .global q4_cells, q4_scores, q4_q16, q4_g16, q4_inv_freq, q4_cos, q4_sin, q4_ple_h, q4_toks, q4_ple_rows, q4_kcache, q4_vcache, q4_ikr_hist, q4_ip, q4_qg, q4_k, q4_v, q4_iq, q4_R, q4_attn_o, q4_ssm, q4_guq, q4_sh, q4_up, q4_gt, q4_logits, q4_dbg, q4_eps, q4_stop_layer, q4_stop_stage, q4_stop_stagelayer, q4_res, q4_qry, q4_nrm, q4_ple_conv, q4_emb, q4_embq, q4_key, q4_val, q4_gated, q4_ple_out, q4_ple_rows, q4_xq, q4_ba, q4_co, q4_qkvz, q4_qn, q4_kn, q4_conv_seq, q4_gdn_g, q4_gdn_beta, q4_emb, q4_xn, q4_xnq, q4_li, q4_lo, q4_gate, q4_x, q4_o, q4_inj, q4_xn, q4_gate, q4_qkvz, q4_co, q4_sel, q4_w, q4_gu, q4_down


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
    /* q4idx stores GGUF tensor offsets relative to each file's data_start */
    movz    w9, #0xa7, lsl #16           /* 0xa7f260 = 11006560 (main data_start) */
    movk    w9, #0xf260
    add     x20, x20, x9
    add     x21, x21, #192               /* PLE shard data_start */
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
    adrl    x9, q4_theta
    ldr     s0, [x9]
    adrl    x9, q4_eps
    movz    w10, #0x3586, lsl #16       /* 1e-6f */
    movk    w10, #0x37bd
    str     w10, [x9]
    adrl    x9, q4_theta
    movz    w10, #0x4b18, lsl #16       /* 1e7f */
    movk    w10, #0x9680
    str     w10, [x9]
    adrl    x0, q4_inv_freq
    mov     x1, #64
    ldr     s0, [x9]
    bl      init_rope_freqs
    ldr     x9, [x19, #152]              /* recurrent_mask */
    adrl    x17, q4_rec_mask
    str     x9, [x17]
    ldr     w9, [x19, #48 + 15*4]        /* cfg[15] = ple_layer */
    adrl    x17, q4_ple_layer
    str     w9, [x17]
    ldr     w9, [x19, #48 + 24*4]        /* cfg[24] = ple_eos */
    adrl    x17, q4_eos
    str     x9, [x17]
    adrl    x17, q4_stop_stage
    mov     w9, #0
    str     w9, [x17]
    adrl    x17, q4_stop_layer
    mov     w9, #-1
    str     w9, [x17]
    /* no prior tokens yet: q4_toks[0..3] = -1 (PLE EOS padding) */
    adrl    x17, q4_toks
    mov     x9, #-1
    str     x9, [x17, #0]
    str     x9, [x17, #8]
    str     x9, [x17, #16]
    str     x9, [x17, #24]
    adrl    x17, q4_qsa_cfg
    mov     x9, #0
    str     x9, [x17, #0]                /* cell_len (set per call) */
    mov     x9, #16
    str     x9, [x17, #8]                /* nh */
    mov     x9, #2
    str     x9, [x17, #16]               /* nkv */
    mov     x9, #256
    str     x9, [x17, #24]               /* hd */
    /* copy ple_off[16] (idx+160), ple_voc[16] (idx+288), ple_mult[3] (idx+416) */
    adrl    x14, q4_ple_off
    add     x15, x19, #160              /* ple_off */
    add     x16, x19, #288              /* ple_voc */
    add     x17, x14, #128              /* q4_ple_voc */
    mov     x9, #0
2:
    ldr     x11, [x15, x9, lsl #3]
    str     x11, [x14, x9, lsl #3]
    ldr     x11, [x16, x9, lsl #3]
    str     x11, [x17, x9, lsl #3]
    add     x9, x9, #1
    cmp     x9, #16
    b.ne    2b
    adrl    x14, q4_ple_mult
    add     x15, x19, #416              /* ple_mult */
    mov     x9, #0
3:
    ldr     x11, [x15, x9, lsl #3]
    str     x11, [x14, x9, lsl #3]
    add     x9, x9, #1
    cmp     x9, #3
    b.ne    3b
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
    cmp     w10, #41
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
    cmp     x1, #41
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
    cmp     x1, #41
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
    cmp     w0, #144                    /* PQ1_0: 10 B / 64 (sign bits) */
    b.eq    .Lrb_pq1_0
    cmp     w0, #142                    /* PQ2_0: 34 B / 128 (2-bit, 4 levels) */
    b.eq    .Lrb_pq2_0
    cmp     w0, #143                    /* PTQ1_0: 28 B / 128 (base-3 trits) */
    b.eq    .Lrb_ptq1_0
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
.Lrb_pq1_0:
    lsr     x0, x1, #6
    mov     x2, #10
    mul     x0, x0, x2
    ret
.Lrb_pq2_0:
    lsr     x0, x1, #7
    mov     x2, #34
    mul     x0, x0, x2
    ret
.Lrb_ptq1_0:
    lsr     x0, x1, #7
    mov     x2, #28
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
    cmp     w9, #144
    b.eq    .Ldq_pq1_0
    cmp     w9, #142
    b.eq    .Ldq_pq2_0
    cmp     w9, #143
    b.eq    .Ldq_ptq1_0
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
.Ldq_pq1_0:
    b       dequant_row_pq1_0
.Ldq_pq2_0:
    b       dequant_row_pq2_0
.Ldq_ptq1_0:
    b       dequant_row_ptq1_0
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

/* q4_proj_f32q(x0=W, x1=x_f32, x2=out, x3=rows, x4=K, x5=dtype, x6=tmp):
 * like q4_proj_q8 but with float32 activations (reference parity). */
q4_proj_f32q:
    cbz     x3, .Lpf_done
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    mov     x19, x0                      /* W */
    mov     x20, x1                      /* x_f32 */
    mov     x21, x2                      /* out */
    mov     x22, x3                      /* rows */
    mov     x23, x6                      /* tmp */
    mov     x24, x4                      /* K */
    mov     x25, x5                      /* dtype */
    mov     x0, x25
    mov     x1, x24
    bl      q4_row_bytes
    mov     x26, x0                      /* row_bytes */
.Lpf_row:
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
    bl      matmul_f32
    add     x19, x19, x26
    add     x21, x21, #4
    subs    x22, x22, #1
    b.ne    .Lpf_row
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
.Lpf_done:
    ret

/* q4_proj_f32(x0=W, x1=x, x2=out, x3=rows, x4=K) */
q4_proj_f32:
    b       matmul_f32

/* q4_proj_role(role w0, layer w1, x_f32 x2, out x3, rows x4, K x5)
 * Looks up the tensor by role/layer and dispatches to q4_proj_f32q. */
q4_proj_role:
    sub     sp, sp, #64
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     w19, w0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x24, x5                     /* K */
    mov     x0, x19
    mov     x1, x20
    bl      q4_tensor
    mov     x25, x0                     /* W */
    mov     x0, x19
    mov     x1, x20
    bl      q4_tensor_dtype
    mov     x5, x0                      /* dtype */
    mov     x0, x25                     /* W */
    mov     x1, x21                     /* x_packed */
    mov     x2, x22                     /* out */
    mov     x3, x23                     /* rows */
    mov     x4, x24                     /* K */
    adrl    x6, q4_tmp_deq
    bl      q4_proj_f32q
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #64
    ret

/* q4_quant_pad(x0=x_f32, x1=K, x2=dst, x3=Kpad) */
q4_quant_pad:
    sub     sp, sp, #64
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    adrl    x23, q4_qtmp
    mov     x0, x19
    mov     x1, x20
    mov     x2, x23
    bl      quantize_x_q8_0
    mov     x0, x21
    mov     x1, x23
    mov     x2, x20
    bl      memcpy64                    /* codes[0..K-1] */
    mov     x9, x20
.Lqp_zcodes:
    cmp     x9, x22
    b.hs    .Lqp_zcodes_done
    strb    wzr, [x21, x9]
    add     x9, x9, #1
    b       .Lqp_zcodes
.Lqp_zcodes_done:
    add     x0, x21, x22
    add     x1, x23, x20
    lsr     x2, x20, #3
    bl      memcpy64                    /* scales */
    add     x0, x21, x22
    lsr     x9, x20, #3
    lsr     x10, x22, #3
.Lqp_zsc:
    cmp     x9, x10
    b.hs    .Lqp_done
    strb    wzr, [x0, x9]
    add     x9, x9, #1
    b       .Lqp_zsc
.Lqp_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #64
    ret

/* ---------------------------------------------------------------------------
 * Hyper-connection read:
 * q4_hc_read(pre_role w0, layer w1, res x2, x_out x3, inj_out x4)
 *   pre_role = 20/21/22 (hc_attn_), 23/24/25 (hc_ffn_), 3/4/5 (output_hc_)
 *   Uses roles (pre_role, pre_role+1, pre_role+2) for norm/down/up.
 * ------------------------------------------------------------------------- */
q4_hc_read:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    mov     w19, w0                      /* pre_role */
    mov     x20, x1                      /* layer (-1 for global) */
    mov     x21, x2                      /* res */
    mov     x22, x3                      /* x_out */
    mov     x23, x4                      /* inj_out (or 0) */
    /* 1. xn = hc_norm4(res, norm_w, xn, D=2048, hc=4, eps) */
    mov     x0, x19
    mov     x1, x20
    bl      q4_tensor
    mov     x1, x0                      /* norm weight */
    mov     x0, x21
    adrl    x2, q4_xn
    mov     x3, #2048
    mov     x4, #4
    adrl    x9, q4_eps
    ldr     s0, [x9]
    bl      hc_norm4
    /* 2. li = proj(xn, down_inject) / 4 */
    mov     x0, x19
    add     w0, w0, #1
    mov     x1, x20
    bl      q4_tensor_dtype
    mov     w24, w0                      /* down dtype */
    mov     x0, x19
    add     w0, w0, #1
    mov     x1, x20
    bl      q4_tensor
    mov     x25, x0                      /* down W */
    mov     x0, x25
    adrl    x1, q4_xn
    adrl    x2, q4_li
    mov     x3, #260
    mov     x4, #8192
    mov     x5, x24
    adrl    x6, q4_tmp_deq
    bl      q4_proj_f32q
    adrl    x0, q4_li
    mov     x1, #260
    fmov    s0, #0.25
    bl      hc_scale4
    /* split lo[256], inj[4] */
    adrl    x0, q4_lo
    adrl    x1, q4_li
    mov     x2, #1024
    bl      memcpy64
    cbz     x23, 1f
    mov     x0, x23
    adrl    x1, q4_li
    add     x1, x1, #1024
    mov     x2, #16
    bl      memcpy64
1:
    /* 3. gate = proj(silu(lo), up) */
    adrl    x0, q4_lo
    adrl    x1, q4_lo_silu
    mov     x2, #256
    bl      q4exp_vec_silu
    mov     x0, x19
    add     w0, w0, #2
    mov     x1, x20
    bl      q4_tensor_dtype
    mov     w24, w0
    mov     x0, x19
    add     w0, w0, #2
    mov     x1, x20
    bl      q4_tensor
    mov     x0, x0
    adrl    x1, q4_lo_silu
    adrl    x2, q4_gate
    mov     x3, #8192
    mov     x4, #256
    mov     x5, x24
    adrl    x6, q4_tmp_deq
    bl      q4_proj_f32q
    /* 4. mixed = hc_mix_gate(xn, gate, x_out, 2048, 4) */
    adrl    x0, q4_xn
    adrl    x1, q4_gate
    mov     x2, x22
    mov     x3, #2048
    mov     x4, #4
    bl      hc_mix_gate
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

/* q4_hc_write(res x0, out x1, inj x2 (or 0)) */
q4_hc_write:
    mov     x3, #2048
    mov     x4, #4
    b       hc_combine

/* q4_proj_f32_role(role w0, layer w1, x_f32 x2, out x3, rows x4, K x5) */
q4_proj_f32_role:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     w19, w0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x0, x19
    mov     x1, x20
    bl      q4_tensor
    mov     x0, x0
    mov     x1, x21
    mov     x2, x22
    mov     x3, x23
    mov     x4, x5
    bl      matmul_f32
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* q4_compute_rope_cs(pos x0, rdim x1, cos_out x2, sin_out x3):
 * inv_freq[i] = theta^(-2*i/rdim) as double; cos/sin(pos*inv_freq[i]) as f32.
 * Uses q4_inv_freq (32 doubles) computed once from q4_theta in q4_init. */
q4_compute_rope_cs:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]
    mov     x19, x2                     /* cos out */
    mov     x20, x3                     /* sin out */
    mov     x21, x0                     /* pos (x0/x9 are clobbered by fast_sincos_f64) */
    lsr     x22, x1, #1                 /* half = rdim/2 */
    adrl    x23, q4_inv_freq
    mov     x24, #0
1:
    ldr     d0, [x23, x24, lsl #3]
    scvtf   d1, x21
    fmul    d0, d1, d0
    bl      fast_sincos_f64             /* d0=sin, d1=cos; clobbers x0, x9 */
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x20, x24, lsl #2]
    str     s1, [x19, x24, lsl #2]
    add     x24, x24, #1
    cmp     x24, x22
    b.ne    1b
    ldr     x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* memcpy64(dst x0, src x1, bytes x2) */
memcpy64:
    cbz     x2, .Lmc_done
.Lmc_lp:
    ldr     q0, [x1], #16
    str     q0, [x0], #16
    subs    x2, x2, #16
    b.gt    .Lmc_lp
.Lmc_done:
    ret


/* q4_gdn_index(layer w0, rec_mask x1) -> w0 = popcount(mask & ((1<<layer)-1)) */
q4_gdn_index:
    mov     w10, #0
    mov     w11, #0
1:
    cmp     w11, w0
    b.hs    2f
    tst     x1, #1
    b.eq    3f
    add     w10, w10, #1
3:
    lsr     x1, x1, #1
    add     w11, w11, #1
    b       1b
2:
    mov     w0, w10
    ret

/* ---------------------------------------------------------------------------
 * Gated DeltaNet layer (30 of 40 layers).
 * q4_gdn(layer w0, x x1, o x2)
 * ------------------------------------------------------------------------- */
q4_gdn:
    sub     sp, sp, #176
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    str     d8, [sp, #96]
    str     s0, [sp, #104]
    str     x9, [sp, #112]
    str     x10, [sp, #120]
    str     x11, [sp, #128]
    mov     w19, w0                      /* layer */
    mov     x20, x1                      /* x */
    mov     x21, x2                      /* o */
    /* per-layer conv history: gdn_index * 4*8192*4 (131072 B) */
    adrl    x10, q4_rec_mask
    ldr     x1, [x10]
    mov     x0, x19
    bl      q4_gdn_index
    mov     x10, #131072
    mul     x9, x0, x10
    adrl    x10, q4_conv_seq
    add     x9, x10, x9
    str     x9, [sp, #136]               /* this layer's conv_seq base */
    str     x0, [sp, #144]               /* gdn_index */
    /* qkvz = proj(35, layer, x, q4_qkvz, 12288, 2048) */
    mov     w0, #35
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_qkvz
    mov     x4, #12288
    mov     x5, #2048
    bl      q4_proj_role
    /* ba = proj(31, layer, x, q4_ba, 64, 2048) */
    mov     w0, #31
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_ba
    mov     x4, #64
    mov     x5, #2048
    bl      q4_proj_role
    /* beta = sigmoid(ba[0..31]); g = softplus(ba[32..63] + dt.bias) * ssm_a */
    mov     x0, #33
    mov     x1, x19
    bl      q4_tensor
    mov     x22, x0                      /* ssm_dt.bias */
    mov     x0, #30
    mov     x1, x19
    bl      q4_tensor
    mov     x23, x0                      /* ssm_a */
    adrl    x24, q4_ba
    add     x25, x24, #128               /* alpha */
    adrl    x26, q4_gdn_beta
    adrl    x27, q4_gdn_g
    mov     x28, #0
.Lgdn_ba:
    ldr     s0, [x24, x28, lsl #2]
    bl      q4exp_sigmoid
    str     s0, [x26, x28, lsl #2]
    ldr     s0, [x25, x28, lsl #2]
    ldr     s1, [x22, x28, lsl #2]
    fadd    s0, s0, s1                   /* alpha + dt.bias */
    bl      q4exp_softplus
    ldr     s1, [x23, x28, lsl #2]
    fmul    s0, s0, s1                   /* * ssm_a */
    str     s0, [x27, x28, lsl #2]
    add     x28, x28, #1
    cmp     x28, #32
    b.ne    .Lgdn_ba
    /* conv1d history shift: rows 1,2,3 -> 0,1,2 */
    ldr     x0, [sp, #136]
    add     x1, x0, #32768               /* 8192 floats */
    mov     x2, #98304                   /* 3 * 8192 * 4 */
    bl      memcpy64
    ldr     x0, [sp, #136]
    add     x0, x0, #98304               /* row 3 */
    adrl    x1, q4_qkvz
    mov     x2, #32768
    bl      memcpy64
    /* conv1d_silu_gdn(conv_seq, w[4,8192], co, 8192) */
    mov     x0, #32
    mov     x1, x19
    bl      q4_tensor
    mov     x22, x0                      /* ssm_conv1d.weight */
    ldr     x0, [sp, #136]
    mov     x1, x22
    adrl    x2, q4_co
    mov     x3, #8192
    bl      conv1d_silu_gdn
    /* q = co[0..2047], k = co[2048..4095], v = co[4096..8191] */
    adrl    x0, q4_co
    mov     x1, #0
    adrl    x2, q4_qn
    mov     x3, #16
    mov     x4, #128
    adrl    x9, q4_eps
    ldr     s0, [x9]
    bl      l2norm_rows
    adrl    x0, q4_co
    add     x0, x0, #8192
    mov     x1, #0
    adrl    x2, q4_kn
    mov     x3, #16
    mov     x4, #128
    adrl    x9, q4_eps
    ldr     s0, [x9]
    bl      l2norm_rows
    /* recurrence: S = state + gdn_index * 32*128*128*4 (2 MiB) */
    ldr     x0, [sp, #144]
    adrl    x22, q4_ssm
    mov     x9, #2097152
    mul     x9, x0, x9
    add     x22, x22, x9                /* this layer's S */
    adrl    x23, q4_gdn_g
    adrl    x24, q4_gdn_beta
    adrl    x25, q4_co
    add     x25, x25, #16384             /* v */
    adrl    x26, q4_qn
    adrl    x27, q4_kn
    mov     x28, #0                      /* h */
.Lgdn_rec:
    mov     x0, x22                      /* S[h] */
    mov     x29, #65536                  /* 128*128*4 (callee-saved) */
    mul     x10, x28, x29
    add     x0, x0, x10
    mov     x11, x28
    and     x11, x11, #15                /* kh = h % 16 */
    lsl     x11, x11, #9                 /* kh * 128 * 4 */
    add     x1, x26, x11                 /* q[kh] */
    add     x2, x27, x11                 /* k[kh] */
    lsl     x11, x28, #9                 /* h * 128 * 4 */
    add     x3, x25, x11                 /* v[h] */
    add     x4, x21, x11                 /* o[h] */
    ldr     s0, [x23, x28, lsl #2]       /* g[h] */
    bl      q4exp_expf                   /* s0 = exp(g[h]) */
    fmov    s1, s0                       /* eg */
    ldr     s0, [x24, x28, lsl #2]       /* beta */
    bl      gdn_rec_head
    add     x28, x28, #1
    cmp     x28, #32
    b.ne    .Lgdn_rec
    /* ssm_norm * sigmoid(z) */
    mov     x0, #34
    mov     x1, x19
    bl      q4_tensor
    mov     x22, x0                      /* ssm_norm weight[128] */
    adrl    x23, q4_qkvz
    add     x23, x23, #32768             /* z[4096] */
    mov     x28, #0
.Lgdn_norm:
    mov     x29, #512
    mul     x29, x28, x29              /* h * 512 bytes (callee-saved) */
    mov     x0, x21
    add     x0, x0, x29
    mov     x1, x22
    mov     x2, x0
    mov     x3, #128
    adrl    x9, q4_eps
    ldr     s0, [x9]
    bl      rmsnorm_f32
    mov     x0, x23
    add     x0, x0, x29
    adrl    x1, q4_gdn_zsig
    add     x1, x1, x29
    mov     x2, #128
    bl      q4exp_vec_sigmoid
    /* multiply o[h][j] *= zsig[j] */
    mov     x0, x21
    add     x0, x0, x29
    adrl    x1, q4_gdn_zsig
    add     x1, x1, x29
    mov     x9, #0
.Lgdn_gmul:
    ldr     s0, [x1, x9, lsl #2]
    ldr     s1, [x0, x9, lsl #2]
    fmul    s1, s1, s0
    str     s1, [x0, x9, lsl #2]
    add     x9, x9, #1
    cmp     x9, #128
    b.ne    .Lgdn_gmul
    add     x28, x28, #1
    cmp     x28, #32
    b.ne    .Lgdn_norm
    /* ssm_out = proj(36, layer, o[4096], tmp, 2048, 4096); copy to o */
    mov     w0, #36
    mov     w1, w19
    mov     x2, x21
    adrl    x3, q4_proj_tmp
    mov     x4, #2048
    mov     x5, #4096
    bl      q4_proj_role
    mov     x0, x21
    adrl    x1, q4_proj_tmp
    mov     x2, #8192
    bl      memcpy64
    ldr     d8, [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #176
    ret

/* conv1d_silu_gdn(seq x0 (4*C), w x1 (4,C), out x2 (C), C x3) */
conv1d_silu_gdn:
    sub     sp, sp, #48
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    str     d8, [sp, #32]
    str     x30, [sp, #40]
    mov     x19, x0                      /* seq[4,C] */
    mov     x20, x1                      /* w[C,4] */
    mov     x21, x2                      /* out[C] */
    mov     x22, #0                      /* c */
    lsl     x5, x3, #2                   /* C*4 bytes (seq row stride) */
.Lcg_c:
    lsl     x11, x22, #2                 /* c*4 bytes (seq/out) */
    lsl     x12, x22, #4                 /* c*16 bytes (w[C,4]) */
    add     x6, x19, x11                 /* seq[0][c] */
    add     x7, x20, x12                 /* w[c][0] */
    fmov    s8, wzr
    mov     x8, #4
.Lcg_k:
    ldr     s0, [x6]                     /* seq[k][c] */
    ldr     s1, [x7], #4                 /* w[c][k] */
    fmadd   s8, s0, s1, s8
    add     x6, x6, x5
    subs    x8, x8, #1
    b.ne    .Lcg_k
    fneg    s0, s8
    bl      q4exp_expf
    movz    w9, #0x3f80, lsl #16
    fmov    s2, w9
    fadd    s1, s2, s0                   /* 1 + exp(-acc) */
    fdiv    s0, s2, s1                   /* sigmoid(acc) */
    fmul    s0, s8, s0
    str     s0, [x21, x11]
    add     x22, x22, #1
    cmp     x22, x3
    b.ne    .Lcg_c
    ldr     d8, [sp, #32]
    ldr     x30, [sp, #40]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* ---------------------------------------------------------------------------
 * MoE: router + top-8 routed experts + sigmoid-gated shared expert.
 * q4_moe(layer w0, x x1, o x2)
 * ------------------------------------------------------------------------- */
q4_moe:
    sub     sp, sp, #144
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     w19, w0                      /* layer */
    mov     x20, x1                      /* x */
    mov     x21, x2                      /* o */
    /* router logits = proj_f32(10, layer, x, logits[256], 256, 2048) */
    mov     w0, #10
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_logits
    mov     x4, #256
    mov     x5, #2048
    bl      q4_proj_f32_role
    adrl    x0, q4_logits
    adrl    x1, q4_sel
    adrl    x2, q4_w
    mov     x3, #256
    bl      moe_route
    /* zero o[2048] */
    mov     x9, #0
.Lmoe_zero:
    str     wzr, [x21, x9, lsl #2]
    add     x9, x9, #1
    cmp     x9, #2048
    b.ne    .Lmoe_zero
    /* expert weight bases + row bytes */
    mov     x0, #12
    mov     x1, x19
    bl      q4_tensor
    mov     x22, x0                      /* gate_exps base */
    mov     x0, #13
    mov     x1, x19
    bl      q4_tensor
    mov     x23, x0                      /* up_exps base */
    mov     x0, #14
    mov     x1, x19
    bl      q4_tensor
    mov     x24, x0                      /* down_exps base */
    mov     x0, #12
    mov     x1, x19
    bl      q4_tensor_dtype
    mov     w25, w0                      /* gate/up dtype */
    mov     x0, #14
    mov     x1, x19
    bl      q4_tensor_dtype
    mov     w26, w0                      /* down dtype */
    mov     x0, x25
    mov     x1, #2048
    bl      q4_row_bytes
    mov     x27, x0                      /* gate/up row bytes */
    mov     x0, x26
    mov     x1, #512
    bl      q4_row_bytes
    mov     x28, x0                      /* down row bytes */
    mov     x11, #0
    str     x11, [sp, #96]              /* k */
.Lmoe_k:
    ldr     x11, [sp, #96]              /* k */
    adrl    x9, q4_sel
    adrl    x10, q4_w
    ldr     w12, [x9, x11, lsl #2]      /* e */
    str     x12, [sp, #112]
    mov     x13, #512
    mul     x13, x12, x13
    mul     x13, x13, x27               /* gate/up expert offset */
    str     x13, [sp, #120]
    add     x0, x22, x13
    mov     x1, x20
    adrl    x2, q4_gt
    mov     x3, #512
    mov     x4, #2048
    mov     x5, x25
    adrl    x6, q4_tmp_deq
    bl      q4_proj_f32q
    ldr     x13, [sp, #120]
    add     x0, x23, x13
    mov     x1, x20
    adrl    x2, q4_up
    mov     x3, #512
    mov     x4, #2048
    mov     x5, x25
    adrl    x6, q4_tmp_deq
    bl      q4_proj_f32q
    adrl    x0, q4_gt
    adrl    x1, q4_up
    mov     x2, #512
    bl      silu_mul
    ldr     x12, [sp, #112]             /* e */
    mov     x13, #2048
    mul     x13, x12, x13
    mul     x13, x13, x28               /* down expert offset */
    add     x0, x24, x13
    adrl    x1, q4_gt
    adrl    x2, q4_down
    mov     x3, #2048
    mov     x4, #512
    mov     x5, x26
    adrl    x6, q4_tmp_deq
    bl      q4_proj_f32q
    mov     x0, x21
    adrl    x1, q4_down
    mov     x2, #2048
    ldr     x11, [sp, #96]              /* k (caller-saved, clobbered by proj) */
    adrl    x10, q4_w
    ldr     s0, [x10, x11, lsl #2]
    bl      saxpy_f32
    ldr     x11, [sp, #96]
    add     x11, x11, #1
    str     x11, [sp, #96]
    cmp     x11, #8
    b.ne    .Lmoe_k
    /* shared expert */
    mov     w0, #15
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_gt
    mov     x4, #512
    mov     x5, #2048
    bl      q4_proj_role
    mov     w0, #16
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_up
    mov     x4, #512
    mov     x5, #2048
    bl      q4_proj_role
    adrl    x0, q4_gt
    adrl    x1, q4_up
    mov     x2, #512
    bl      silu_mul
    mov     w0, #17
    mov     w1, w19
    adrl    x2, q4_gt
    adrl    x3, q4_sh
    mov     x4, #2048
    mov     x5, #512
    bl      q4_proj_role
    /* sg = sigmoid(dot(ffn_gate_inp_shexp, x)) */
    mov     x0, #11
    mov     x1, x19
    bl      q4_tensor
    mov     x1, x20
    mov     x2, #2048
    bl      dot_f32
    bl      q4exp_sigmoid
    mov     x0, x21
    adrl    x1, q4_sh
    mov     x2, #2048
    bl      saxpy_f32
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #144
    ret


/* ---------------------------------------------------------------------------
 * QSA attention layer (10 of 40 layers, layer = 3,7,...,39).
 * q4_qsa(layer w0, x x1, o x2, pos x3)
 * ------------------------------------------------------------------------- */
q4_qsa:
    sub     sp, sp, #160
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    str     d8, [sp, #96]
    str     s0, [sp, #104]
    str     x9, [sp, #112]
    str     x10, [sp, #120]
    str     x11, [sp, #128]
    str     x12, [sp, #136]
    mov     w19, w0                      /* layer */
    mov     x20, x1                      /* x */
    mov     x21, x2                      /* o */
    mov     x22, x3                      /* pos */
    lsr     x23, x19, #2                 /* QSA layer index 0..9 */
    /* cos/sin at pos */
    mov     x0, x22
    mov     x1, #64
    adrl    x2, q4_cos
    adrl    x3, q4_sin
    bl      q4_compute_rope_cs
    /* qg = proj(40, layer, x, q4_qg, 8192, 2048); rmsnorm + rope on q */
    mov     w0, #40
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_qg
    mov     x4, #8192
    mov     x5, #2048
    bl      q4_proj_role
    /* deinterleave qg[16,512] -> q[16,256], gate[16,256] */
    mov     x9, #0
    adrl    x10, q4_qg
    adrl    x11, q4_q16
    adrl    x12, q4_g16
.Lqsa_deint:
    mov     x13, #0
.Lqsa_deint_i:
    ldr     s0, [x10, x13, lsl #2]
    str     s0, [x11, x13, lsl #2]
    add     x14, x10, x13, lsl #2
    ldr     s1, [x14, #1024]              /* +256 floats */
    str     s1, [x12, x13, lsl #2]
    add     x13, x13, #1
    cmp     x13, #256
    b.ne    .Lqsa_deint_i
    add     x10, x10, #2048
    add     x11, x11, #1024
    add     x12, x12, #1024
    add     x9, x9, #1
    cmp     x9, #16
    b.ne    .Lqsa_deint
    mov     x0, #43
    mov     x1, x19
    bl      q4_tensor
    mov     x24, x0
    adrl    x25, q4_q16
    mov     x9, #0
.Lqsa_qn:
    mov     x0, x25
    mov     x1, x24
    mov     x2, x25
    mov     x3, #256
    adrl    x10, q4_eps
    ldr     s0, [x10]
    bl      rmsnorm_f32
    add     x25, x25, #1024
    add     x9, x9, #1
    cmp     x9, #16
    b.ne    .Lqsa_qn
    adrl    x0, q4_q16
    adrl    x1, q4_cos
    adrl    x2, q4_sin
    mov     x3, #16
    mov     x4, #256
    mov     x5, #64
    bl      rope_partial
    /* k = proj(41), v = proj(42) */
    mov     w0, #41
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_k
    mov     x4, #512
    mov     x5, #2048
    bl      q4_proj_role
    mov     w0, #42
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_v
    mov     x4, #512
    mov     x5, #2048
    bl      q4_proj_role
    /* kn = k; rmsnorm(44); rope */
    adrl    x0, q4_kn
    adrl    x1, q4_k
    mov     x2, #2048
    bl      memcpy64
    mov     x0, #44
    mov     x1, x19
    bl      q4_tensor
    mov     x24, x0
    adrl    x25, q4_kn
    mov     x9, #0
.Lqsa_kn:
    mov     x0, x25
    mov     x1, x24
    mov     x2, x25
    mov     x3, #256
    adrl    x10, q4_eps
    ldr     s0, [x10]
    bl      rmsnorm_f32
    add     x25, x25, #1024
    add     x9, x9, #1
    cmp     x9, #2
    b.ne    .Lqsa_kn
    adrl    x0, q4_kn
    adrl    x1, q4_cos
    adrl    x2, q4_sin
    mov     x3, #2
    mov     x4, #256
    mov     x5, #64
    bl      rope_partial
    /* cache layer base; qsa_attn indexes cells[t]*2048 from the base,
     * so the per-pos offset must only be added for the writes below */
    mov     x9, #Q4_CTX
    lsl     x9, x9, #11                /* Q4_CTX * 2 * 256 * 4 */
    mul     x10, x23, x9
    adrl    x24, q4_kcache
    add     x24, x24, x10              /* kcache layer base */
    adrl    x25, q4_vcache
    add     x25, x25, x10              /* vcache layer base */
    mov     x11, #2048                 /* 2 * 256 * 4 */
    mul     x12, x22, x11
    add     x26, x24, x12              /* write slot for this pos */
    add     x27, x25, x12
    mov     x0, x26
    adrl    x1, q4_kn                    /* cache stores normalized + RoPE'd k */
    mov     x2, x11
    bl      memcpy64
    mov     x0, x27
    adrl    x1, q4_v
    mov     x2, x11
    bl      memcpy64
    /* indexer iq = proj(50), rmsnorm(52) + rope */
    mov     w0, #50
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_iq
    mov     x4, #512
    mov     x5, #2048
    bl      q4_proj_role
    mov     x0, #52
    mov     x1, x19
    bl      q4_tensor
    mov     x26, x0
    adrl    x27, q4_iq
    mov     x9, #0
.Lqsa_iqn:
    mov     x0, x27
    mov     x1, x26
    mov     x2, x27
    mov     x3, #128
    adrl    x10, q4_eps
    ldr     s0, [x10]
    bl      rmsnorm_f32
    add     x27, x27, #512
    add     x9, x9, #1
    cmp     x9, #4
    b.ne    .Lqsa_iqn
    adrl    x0, q4_iq
    adrl    x1, q4_cos
    adrl    x2, q4_sin
    mov     x3, #4
    mov     x4, #128
    mov     x5, #64
    bl      rope_partial
    /* R = proj(51) */
    mov     w0, #51
    mov     w1, w19
    mov     x2, x20
    adrl    x3, q4_R
    mov     x4, #128
    mov     x5, #2048
    bl      q4_proj_role
    /* store R into ikr_hist[layer][pos] */
    mov     x9, #Q4_CTX
    lsl     x9, x9, #9                  /* Q4_CTX * 128 * 4 */
    mul     x10, x23, x9
    lsl     x11, x22, #9                /* pos * 128 * 4 */
    add     x10, x10, x11
    adrl    x26, q4_ikr_hist
    add     x26, x26, x10               /* &ikr_hist[layer][pos] */
    mov     x0, x26
    adrl    x1, q4_R
    mov     x2, #512
    bl      memcpy64
    /* nv = (pos+1)/4 */
    add     x9, x22, #1
    lsr     x27, x9, #2                 /* nv */
    /* if pos % 4 == 3: pool R[-4..-1], rmsnorm(53), rope(pos-3), store P[nv-1] */
    tst     x22, #3
    b.eq    .Lqsa_cells
    mov     x9, #0
.Lqsa_pool:
    ldr     s0, [x26, x9, lsl #2]
    sub     x10, x26, #512
    ldr     s1, [x10, x9, lsl #2]
    sub     x10, x26, #1024
    ldr     s2, [x10, x9, lsl #2]
    sub     x10, x26, #1536
    ldr     s3, [x10, x9, lsl #2]
    fadd    s0, s0, s1
    fadd    s0, s0, s2
    fadd    s0, s0, s3
    movz    w12, #0x3e80, lsl #16       /* 0.25f */
    fmov    s1, w12
    fmul    s0, s0, s1
    adrl    x10, q4_pk
    str     s0, [x10, x9, lsl #2]
    add     x9, x9, #1
    cmp     x9, #128
    b.ne    .Lqsa_pool
    mov     x0, #53
    mov     x1, x19
    bl      q4_tensor
    adrl    x0, q4_pk
    mov     x1, x0
    mov     x2, x0
    mov     x3, #128
    adrl    x10, q4_eps
    ldr     s0, [x10]
    bl      rmsnorm_f32
    sub     x0, x22, #3
    mov     x1, #64
    adrl    x2, q4_cos2
    adrl    x3, q4_sin2
    bl      q4_compute_rope_cs
    adrl    x0, q4_pk
    adrl    x1, q4_cos2
    adrl    x2, q4_sin2
    mov     x3, #1
    mov     x4, #128
    mov     x5, #64
    bl      rope_partial
    mov     x9, #Q4_CTX
    lsl     x9, x9, #9                  /* Q4_NB * 512 * 4 */
    mul     x10, x23, x9
    sub     x11, x27, #1
    lsl     x11, x11, #11               /* * 2048 */
    add     x10, x10, x11
    adrl    x11, q4_ip
    add     x11, x11, x10
    mov     x0, x11
    adrl    x1, q4_pk
    mov     x2, #512
    bl      memcpy64
.Lqsa_cells:
    str     x24, [sp, #104]             /* kcache_layer */
    str     x25, [sp, #112]             /* vcache_layer */
    str     x27, [sp, #120]             /* nv */
    cmp     x27, #Q4_NTOP
    b.hi    .Lqsa_sparse
    adrl    x11, q4_cells
    mov     x9, #0
.Lqsa_dense:
    str     w9, [x11, x9, lsl #2]
    add     x9, x9, #1
    cmp     x9, x22
    b.ls    .Lqsa_dense
    add     x28, x22, #1                /* cell_len */
    b       .Lqsa_attn
.Lqsa_sparse:
    mov     x9, #Q4_CTX
    lsl     x9, x9, #9                  /* Q4_NB * 512 * 4 */
    mul     x10, x23, x9
    adrl    x11, q4_ip
    add     x0, x11, x10
    adrl    x1, q4_iq
    adrl    x2, q4_scores
    mov     x3, x27
    mov     x4, #4
    mov     x5, #128
    bl      indexer_scores
    /* clear the used[] flags for this nv blocks; topk_blocks marks the blocks
     * it picks, and stale flags would make every pick fall through to -1 */
    adrl    x4, q4_used
    mov     x9, #0
1:  strb    wzr, [x4, x9]
    add     x9, x9, #1
    cmp     x9, x27
    b.ne    1b
    adrl    x0, q4_scores
    mov     x1, x27
    mov     x2, #Q4_NTOP
    adrl    x3, q4_top
    adrl    x4, q4_used
    bl      topk_blocks
    adrl    x9, q4_top
    adrl    x11, q4_cells
    mov     x10, #0                     /* t */
.Lqsa_expand:
    ldr     w12, [x9, x10, lsl #2]      /* top[t] */
    lsl     w12, w12, #2                /* 4*top[t] */
    add     x15, x11, x10, lsl #2
    mov     x13, #0
.Lqsa_ej:
    add     w14, w12, w13
    str     w14, [x15, x13, lsl #2]
    add     x13, x13, #1
    cmp     x13, #4
    b.ne    .Lqsa_ej
    add     x10, x10, #1
    cmp     x10, #Q4_NTOP
    b.ne    .Lqsa_expand
    ldr     x27, [sp, #120]             /* nv */
    lsl     x12, x27, #2                /* 4*nv */
    mov     x13, #Q4_TOPK_CELLS         /* cell index */
.Lqsa_tail:
    cmp     x12, x22
    b.gt    1f
    add     x14, x11, x13, lsl #2
    str     w12, [x14]
    add     x12, x12, #1
    add     x13, x13, #1
    b       .Lqsa_tail
1:
    mov     x28, x13                    /* sparse cell_len */
.Lqsa_attn:
    ldr     x24, [sp, #104]
    ldr     x25, [sp, #112]
    adrl    x7, q4_qsa_cfg
    mov     x9, #16
    str     x9, [x7, #8]
    mov     x9, #2
    str     x9, [x7, #16]
    mov     x9, #256
    str     x9, [x7, #24]
    str     x28, [x7]
    adrl    x0, q4_q16                  /* q */
    adrl    x1, q4_g16                  /* gate */
    mov     x2, x24
    mov     x3, x25
    adrl    x4, q4_cells
    adrl    x5, q4_attn_o
    adrl    x6, q4_scores
    movz    w9, #0x3d80, lsl #16         /* 0.0625f */
    fmov    s0, w9
    bl      qsa_attn
    mov     w0, #45
    mov     w1, w19
    adrl    x2, q4_attn_o
    mov     x3, x21
    mov     x4, #2048
    mov     x5, #4096
    bl      q4_proj_role
    ldr     d8, [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #160
    ret


/* ---------------------------------------------------------------------------
 * PLE n-gram table lookup + gated dilated conv (layer 1 only).
 * q4_ple(layer w0, res x1, toks x2 (u64[3]: cur, prev, prev2))
 * ------------------------------------------------------------------------- */
q4_ple:
    sub     sp, sp, #128
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    str     d8, [sp, #96]
    mov     w19, w0                      /* layer */
    mov     x20, x1                      /* res */
    mov     x21, x2                      /* toks (3 u64) */
    adrl    x0, q4_ple_h
    mov     x1, x21
    mov     x2, #24
    bl      memcpy64
    adrl    x0, q4_ple_h
    adrl    x1, q4_ple_mult
    adrl    x2, q4_ple_voc
    adrl    x3, q4_ple_off
    adrl    x4, q4_ple_rows
    mov     x5, #3
    mov     x6, #8
    bl      ple_hash
    /* gather 16 IQ4_NL rows (128 floats, 72 B each) */
    mov     x0, #6
    mov     x1, #-1
    bl      q4_tensor
    mov     x22, x0
    adrl    x23, q4_ple_rows
    adrl    x24, q4_emb
    mov     x9, #0
.Lple_gather:
    ldr     x10, [x23, x9, lsl #3]
    mov     x11, #72
    mul     x10, x10, x11
    add     x0, x22, x10
    add     x1, x24, x9, lsl #9          /* 128 floats = 512 B */
    mov     x2, #128
    bl      dequant_row_iq4_nl
    add     x9, x9, #1
    cmp     x9, #16
    b.ne    .Lple_gather
    mov     w0, #60
    mov     w1, w19
    adrl    x2, q4_emb
    adrl    x3, q4_key
    mov     x4, #8192
    mov     x5, #2048
    bl      q4_proj_role
    mov     w0, #61
    mov     w1, w19
    adrl    x2, q4_emb
    adrl    x3, q4_val
    mov     x4, #2048
    mov     x5, #2048
    bl      q4_proj_role
    mov     x0, #63
    mov     x1, x19
    bl      q4_tensor
    mov     x25, x0
    mov     x0, #64
    mov     x1, x19
    bl      q4_tensor
    mov     x26, x0
    adrl    x27, q4_qry
    mov     x9, #0
.Lple_norm:
    mov     x28, #8192
    mul     x28, x9, x28
    adrl    x0, q4_key
    add     x0, x0, x28
    add     x1, x25, x28
    mov     x2, x0
    mov     x3, #2048
    adrl    x11, q4_eps
    ldr     s0, [x11]
    bl      rmsnorm_f32
    mov     x0, x20
    add     x0, x0, x28
    add     x1, x26, x28
    add     x2, x27, x28
    mov     x3, #2048
    adrl    x11, q4_eps
    ldr     s0, [x11]
    bl      rmsnorm_f32
    add     x9, x9, #1
    cmp     x9, #4
    b.ne    .Lple_norm
    adrl    x0, q4_key
    mov     x1, x27
    adrl    x2, q4_val
    adrl    x3, q4_gated
    mov     x4, #2048
    mov     x5, #4
    bl      ple_gate
    mov     x0, #65
    mov     x1, x19
    bl      q4_tensor
    mov     x25, x0
    mov     x9, #0
.Lple_gnorm:
    mov     x10, #8192
    mul     x10, x9, x10
    adrl    x0, q4_gated
    add     x0, x0, x10
    add     x1, x25, x10
    adrl    x2, q4_nrm
    add     x2, x2, x10
    mov     x3, #2048
    adrl    x11, q4_eps
    ldr     s0, [x11]
    bl      rmsnorm_f32
    add     x9, x9, #1
    cmp     x9, #4
    b.ne    .Lple_gnorm
    /* ring history shift: rows 1..9 -> 0..8 */
    adrl    x0, q4_ple_conv
    add     x1, x0, #32768
    mov     x2, #9
    mov     x11, #32768
    mul     x2, x2, x11
    bl      memcpy64
    adrl    x0, q4_ple_conv
    add     x0, x0, #294912             /* row 9 */
    adrl    x1, q4_nrm
    mov     x2, #32768
    bl      memcpy64
    /* dilated conv + silu (ple_conv1d.weight is F16 [8192,4]) */
    mov     x0, #62
    mov     x1, x19
    bl      q4_tensor
    adrl    x1, q4_tmp_deq
    mov     x2, #32768                   /* 8192 * 4 f16 -> f32 */
    bl      dequant_row_f16
    adrl    x25, q4_tmp_deq              /* w[8192,4] float32 */
    adrl    x26, q4_ple_conv
    adrl    x27, q4_ple_out
    mov     x28, #0                      /* c */
.Lple_conv:
    fmov    s8, wzr
    mov     x10, #0                      /* k */
.Lple_ck:
    mov     x11, #3
    mul     x11, x11, x10                /* 3*k -> 0,3,6,9 (oldest first) */
    lsl     x11, x11, #15                /* * 8192 * 4 */
    add     x13, x26, x11
    ldr     s0, [x13, x28, lsl #2]
    add     x12, x25, x28, lsl #4        /* w[c*4 + k] */
    add     x12, x12, x10, lsl #2
    ldr     s1, [x12]
    fmadd   s8, s0, s1, s8
    add     x10, x10, #1
    cmp     x10, #4
    b.ne    .Lple_ck
    fneg    s0, s8
    bl      q4exp_expf
    movz    w9, #0x3f80, lsl #16
    fmov    s1, w9
    fadd    s1, s1, s0
    fdiv    s0, s8, s1                   /* silu(acc) = acc / (1 + exp(-acc)) */
    str     s0, [x27, x28, lsl #2]
    add     x28, x28, #1
    cmp     x28, #8192
    b.ne    .Lple_conv
    /* res += gated + ple_out */
    mov     x9, #0
.Lple_add:
    add     x10, x20, x9, lsl #2
    ldr     s0, [x10]
    ldr     s1, [x27, x9, lsl #2]
    fadd    s0, s0, s1
    adrl    x11, q4_gated
    ldr     s2, [x11, x9, lsl #2]
    fadd    s0, s0, s2
    str     s0, [x10]
    add     x9, x9, #1
    cmp     x9, #8192
    b.ne    .Lple_add
    ldr     d8, [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #128
    ret


/* ---------------------------------------------------------------------------
 * Full single-token forward pass.
 * q4_forward(tok x0, pos x1, logits_out x2)
 * ------------------------------------------------------------------------- */
q4_forward:
    sub     sp, sp, #128
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x0                      /* tok */
    mov     x20, x1                      /* pos */
    mov     x21, x2                      /* logits_out */
    cmp     x20, #Q4_CTX                 /* workspace bound (see Q4_CTX) */
    b.hs    .Lfw_oob
    /* token history: q4_toks[0] = tok, [1], [2] = previous */
    adrl    x22, q4_toks
    ldr     x23, [x22, #0]
    ldr     x24, [x22, #8]
    str     x23, [x22, #8]
    str     x24, [x22, #16]
    str     x19, [x22, #0]
    /* PLE context (3 u64): EOS-padded */
    adrl    x25, q4_ple_h
    str     x19, [x25, #0]
    adrl    x26, q4_eos
    ldr     x27, [x26]
    mov     x28, #-1                     /* cut flag */
    /* ctx[1] = prev, or EOS when absent / prev == EOS */
    cmp     x23, #0
    b.lt    7f
    cmp     x23, x27
    b.eq    7f
    str     x23, [x25, #8]
    mov     x28, #0
    b       8f
7:
    str     x27, [x25, #8]
8:
    /* ctx[2] = prev2, or EOS when cut / absent / prev2 == EOS */
    cmp     x28, #0
    b.ne    5f
    cmp     x24, #0
    b.lt    5f
    cmp     x24, x27
    b.eq    5f
    str     x24, [x25, #16]
    b       6f
5:
    str     x27, [x25, #16]
6:
    /* embed: dequant_row_iq4_nl(tok_embd + tok*1152, q4_emb, 2048) */
    mov     x0, #1
    mov     x1, #-1
    bl      q4_tensor
    mov     x9, #1152                   /* 2048/32 * 18 B */
    mul     x9, x19, x9
    add     x0, x0, x9
    adrl    x1, q4_emb
    mov     x2, #2048
    bl      dequant_row_iq4_nl
    /* res = 4 identical streams */
    adrl    x22, q4_res
    mov     x9, #0
.Lfw_tile:
    adrl    x10, q4_emb
    ldr     s0, [x10, x9, lsl #2]
    str     s0, [x22, x9, lsl #2]
    add     x10, x22, #8192
    str     s0, [x10, x9, lsl #2]
    add     x10, x22, #16384
    str     s0, [x10, x9, lsl #2]
    add     x10, x22, #24576
    str     s0, [x10, x9, lsl #2]
    add     x9, x9, #1
    cmp     x9, #2048
    b.ne    .Lfw_tile
    /* layer loop */
    mov     x23, #0                      /* layer */
    adrl    x24, q4_rec_mask
    ldr     x24, [x24]
    adrl    x26, q4_ple_layer
    ldr     w26, [x26]                   /* 32-bit: .word, do not read 8 bytes */
.Lfw_layer:
    mov     w28, #0                      /* effective stop stage for this layer */
    adrl    x10, q4_stop_stagelayer
    ldr     w10, [x10]
    cmp     w23, w10
    b.lt    9f
    adrl    x10, q4_stop_stage
    ldr     w28, [x10]
9:
    cmp     x23, x26
    b.ne    1f
    mov     w0, w23
    mov     x1, x22
    adrl    x2, q4_ple_h
    bl      q4_ple
    cmp     w28, #6
    b.eq    .Lfw_stop
1:
    /* x, inj = hc_read(20, layer, res, q4_x, q4_inj) */
    mov     w0, #20
    mov     w1, w23
    mov     x2, x22
    adrl    x3, q4_x
    adrl    x4, q4_inj
    bl      q4_hc_read
    cmp     w28, #1
    b.eq    .Lfw_stop
    /* mixer */
    mov     x9, #1
    lsl     x9, x9, x23
    tst     x24, x9
    b.eq    2f
    mov     w0, w23
    adrl    x1, q4_x
    adrl    x2, q4_o
    bl      q4_gdn
    b       3f
2:
    mov     w0, w23
    adrl    x1, q4_x
    adrl    x2, q4_o
    mov     x3, x20
    bl      q4_qsa
3:
    cmp     w28, #2
    b.eq    .Lfw_stop
    mov     x0, x22
    adrl    x1, q4_o
    adrl    x2, q4_inj
    bl      q4_hc_write
    cmp     w28, #3
    b.eq    .Lfw_stop
    /* x, inj = hc_read(23, layer, res, q4_x, q4_inj) */
    mov     w0, #23
    mov     w1, w23
    mov     x2, x22
    adrl    x3, q4_x
    adrl    x4, q4_inj
    bl      q4_hc_read
    cmp     w28, #4
    b.eq    .Lfw_stop
    mov     w0, w23
    adrl    x1, q4_x
    adrl    x2, q4_o
    bl      q4_moe
    cmp     w28, #5
    b.eq    .Lfw_stop
    mov     x0, x22
    adrl    x1, q4_o
    adrl    x2, q4_inj
    bl      q4_hc_write
    add     x23, x23, #1
    adrl    x10, q4_stop_layer
    ldr     w10, [x10]
    cmp     w23, w10
    b.eq    .Lfw_stop
    cmp     x23, #40
    b.ne    .Lfw_layer
    b       .Lfw_output
.Lfw_stop:
    b       .Lfw_ret
.Lfw_output:
    /* output hc_mix(3, -1, res, q4_x, 0) */
    mov     w0, #3
    mov     x1, #-1
    mov     x2, x22
    adrl    x3, q4_x
    mov     x4, #0
    bl      q4_hc_read
    /* logits = proj(2, -1, q4_x, logits_out, 248320, 2048) */
    mov     w0, #2
    mov     x1, #-1
    adrl    x2, q4_x
    mov     x3, x21
    movz    x4, #3, lsl #16
    movk    x4, #0xca00
    mov     x5, #2048
    bl      q4_proj_role
.Lfw_ret:
    mov     x0, #0                       /* 0 = ok */
.Lfw_out:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #128
    ret
.Lfw_oob:
    mov     x0, #-1                      /* pos >= Q4_CTX */
    b       .Lfw_out

    .bss
    .align 4
q4_eps:     .space 4
q4_theta:   .space 4
q4_hdr:
    .space 512
q4_t_global:
    .space 8*8
q4_g_dtype:
    .space 8*4
q4_g_K:
    .space 8*4
q4_t_layer:
    .space 41*70*8
q4_t_dtype:
    .space 41*70*4
q4_t_K:
    .space 41*70*4
    .align 4
q4_rec_mask: .quad 0
q4_ple_off: .space 16*8
q4_ple_voc: .space 16*8
q4_ple_mult:.space 3*8
    .align 6
q4_xn:      .space 8192*4
q4_xnq:     .space 8192 + 1024       /* align64 + codes + scales */
q4_li:      .space 260*4
q4_lo:      .space 256*4
q4_lo_silu: .space 256*4
q4_loq:     .space 64 + 256 + 8
q4_gate:    .space 8192*4
q4_qtmp:    .space 2304
q4_eos:     .quad 0
q4_ple_layer:.word 0
q4_cos2:    .space 32*4
q4_sin2:    .space 32*4
q4_toks:    .space 4*8
q4_qry:     .space 8192*4

    .align 6
q4_inv_freq:.space 32*8
q4_res:     .space 8192*4
q4_x:       .space 2048*4
q4_xq:      .space 2048 + 256
q4_inj:     .space 4*4
q4_o:       .space 4096*4  /* GDN o[32,128] */
q4_oq:      .space 4096 + 512
q4_qkvz:    .space 12288*4
q4_ba:      .space 64*4
q4_conv_seq:.space 30*4*8192*4           /* per-layer conv history (30 GDN layers) */
q4_co:      .space 8192*4
q4_qn:      .space 2048*4
q4_kn:      .space 2048*4
q4_gdn_beta:.space 32*4
q4_gdn_g:   .space 32*4
q4_gdn_zsig:.space 4096*4
q4_cos:     .space 32*4
q4_sin:     .space 32*4
/* MoE */
q4_logits:  .space 256*4
q4_sel:     .space 8*4
q4_w:       .space 8*4
q4_gt:      .space 512*4
q4_up:      .space 512*4
q4_gu:      .space 512*4
q4_guq:     .space 64 + 512 + 16
q4_down:    .space 2048*4
q4_sh:      .space 2048*4
q4_shexp_g: .space 2048*4
/* QSA */
q4_qg:      .space 8192*4
q4_k:       .space 512*4
q4_v:       .space 512*4
q4_iq:      .space 512*4
q4_R:       .space 128*4
q4_pk:      .space 128*4
q4_attn_o:  .space 4096*4
q4_ip:      .space 10*Q4_NB*512*4        /* [layer][block][4 slots * 128] */
q4_ikr_hist:.space 10*Q4_CTX*128*4
q4_scores:  .space 2051*4                /* indexer scores (nv) / attn scratch (cell_len) */
q4_top:     .space Q4_NTOP*4
q4_used:    .space Q4_NB
q4_cells:   .space 2051*4                /* dense <= 2048, sparse = top_k + tail(<4) */
q4_kcache:  .space 10*Q4_CTX*2*256*4
q4_vcache:  .space 10*Q4_CTX*2*256*4
/* PLE */
q4_emb:     .space 2048*4
q4_embq:    .space 2048 + 256
q4_ple_rows:.space 16*8
q4_ple_h:   .space 3*8
q4_key:     .space 8192*4
q4_val:     .space 2048*4
q4_gated:   .space 8192*4
q4_nrm:     .space 8192*4
q4_ple_conv:.space 10*8192*4
q4_ple_out: .space 8192*4
/* DeltaNet state (30 * 32 * 128 * 128 * 4 = 60 MiB) */
q4_ssm:     .space 30*32*128*128*4
q4_stop_layer: .word 0
q4_stop_stage: .word 0
q4_stop_stagelayer: .word 0
q4_qsa_cfg: .space 4*8
    .align 6
q4_tmp_deq: .space 32768*4             /* dequant row scratch (max K=32768: ple_conv1d F16) */
    .align 6
q4_proj_tmp:.space 4096*4              /* in-place projection scratch */
    .align 6
q4_q16:     .space 4096*4              /* QSA q [16,256] */
q4_g16:     .space 4096*4              /* QSA gate [16,256] */

