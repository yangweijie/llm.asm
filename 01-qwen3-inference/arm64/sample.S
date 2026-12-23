/* Token sampling for Qwen3 text generation (arm64, no C, no libc).
 *
 * sample_token(x0=logits f32*, x1=vocab, w2=temperature bits (0 = greedy),
 *              w3=top_k (0 or >= vocab = no truncation), w4=top_p bits
 *              (>= 1.0 = no truncation), x5=uint64 PRNG state, updated)
 *   -> w0 = token id
 *
 * Greedy (temperature == 0) is identical to argmax_f32: strict >, NaN never
 * wins, ties keep the lower index.
 *
 * Otherwise a candidate list of the 64 largest logits is kept while scanning
 * (descending value, ties keep the lower index); NaN logits never enter it.
 * Weights are fast_expf((v - max) * (1 / temperature)) in float32, then top_k
 * and top_p truncate the prefix (top_p keeps the shortest prefix whose
 * cumulative weight is >= top_p * total, at least one token). xorshift64*
 * produces u in [0, 1) as (top 24 bits) * 2^-24; the token whose cumulative
 * weight first exceeds u * kept_total is returned.
 *
 * Clobbers x0-x13, x16, v0-v7, v16-v31, NZCV. The PRNG must be seeded with a
 * nonzero value (e.g. 0x9E3779B97F4A7C15).
 */
    .include "constants.inc"
    .text
    .globl sample_token

.equ SAMPLE_TOPN, 64
.equ SAMPLE_TOP_K_ENTRIES, SAMPLE_TOPN * 4

sample_token:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
    stp     x27, x28, [sp, #-16]!
    sub     sp, sp, #512                /* [0,256) values, [256,512) indices */
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     w22, w3
    mov     w23, w4
    mov     x24, x5

    cbz     w21, .Lgreedy

    /* ---- scan: sorted top-64 candidate list ---- */
    mov     w25, #0                     /* n */
    mov     x10, #0                     /* i */
.Lscan:
    cmp     x10, x20
    b.hs    .Lscan_done
    ldr     s1, [x19, x10, lsl #2]
    fcmp    s1, s1
    b.vs    .Lscan_next                 /* NaN -> skip */
    cmp     w25, #SAMPLE_TOPN
    b.ne    .Lfind
    ldr     s2, [sp, #252]              /* vals[63] */
    fcmp    s1, s2
    b.le    .Lscan_next
.Lfind:
    mov     x12, #0                     /* p */
.Lfind_loop:
    cmp     x12, x25
    b.hs    .Lfound
    ldr     s2, [sp, x12, lsl #2]
    fcmp    s1, s2
    b.gt    .Lfound
    add     x12, x12, #1
    b       .Lfind_loop
.Lfound:
    mov     x13, x25
    cmp     x13, #SAMPLE_TOPN
    b.lo    .Lshift_hi
    mov     x13, #63
.Lshift_hi:
    add     x16, sp, #SAMPLE_TOP_K_ENTRIES
.Lshift:
    cmp     x13, x12
    b.ls    .Lshift_done
    sub     x14, x13, #1
    ldr     s2, [sp, x14, lsl #2]
    str     s2, [sp, x13, lsl #2]
    ldr     w15, [x16, x14, lsl #2]
    str     w15, [x16, x13, lsl #2]
    sub     x13, x13, #1
    b       .Lshift
.Lshift_done:
    str     s1, [sp, x12, lsl #2]
    str     w10, [x16, x12, lsl #2]
    cmp     w25, #SAMPLE_TOPN
    b.hs    .Lscan_next
    add     w25, w25, #1
.Lscan_next:
    add     x10, x10, #1
    b       .Lscan
.Lscan_done:
    cbnz    w25, .Lhave_cand
    mov     w0, #0
    b       .Lret
.Lhave_cand:
    /* ---- m = min(n, top_k if set) ---- */
    mov     w26, w25
    cbz     w22, .Lm_ok
    cmp     w22, w26
    csel    w26, w22, w26, lo
.Lm_ok:
    ldr     s24, [sp]                   /* max = vals[0] */
    fmov    s23, w21                    /* temperature */
    fmov    s25, w23                    /* top_p */
    fmov    s0, #1.0
    fdiv    s23, s0, s23                /* inv temperature */
    mov     x10, #0
    fmov    s27, wzr                    /* sum */
.Lw:
    cmp     x10, x26
    b.hs    .Lw_done
    ldr     s1, [sp, x10, lsl #2]
    fsub    s1, s1, s24
    fmul    s1, s1, s23
    fmov    s0, s1
    bl      fast_expf                   /* v0.4s -> v0.4s; clobbers x9, v0-v6 */
    str     s0, [sp, x10, lsl #2]       /* weight replaces the logit */
    fadd    s27, s27, s0
    add     x10, x10, #1
    b       .Lw
.Lw_done:
    fcmp    s27, #0.0
    b.gt    .Lp_ok
    ldr     w0, [sp, #SAMPLE_TOP_K_ENTRIES]
    b       .Lret
.Lp_ok:
    fmov    s0, #1.0
    fcmp    s25, s0
    b.ge    .Lkeep_m
    fmul    s28, s25, s27               /* target = top_p * sum */
    fmov    s29, wzr                    /* accumulated kept weight */
    mov     w11, #1
    mov     x10, #0
.Ltop_p:
    cmp     x10, x26
    b.hs    .Ltp_done
    ldr     s1, [sp, x10, lsl #2]
    fadd    s29, s29, s1
    fcmp    s29, s28
    b.ge    .Ltp_take
    add     x10, x10, #1
    add     w11, w10, #1
    b       .Ltop_p
.Ltp_take:
    add     w11, w10, #1
.Ltp_done:
    mov     w26, w11
    b       .Lprng
.Lkeep_m:
    fmov    s29, s27                    /* kept weight is the whole sum */
.Lprng:
    /* ---- xorshift64*, u = (top 24 bits) * 2^-24 ---- */
    ldr     x8, [x24]
    eor     x9, x8, x8, lsr #12
    eor     x9, x9, x9, lsl #25
    eor     x9, x9, x9, lsr #27
    str     x9, [x24]
    ldr     x10, =0x2545F4914F6CDD1D
    mul     x10, x9, x10
    lsr     x10, x10, #40
    ucvtf   s30, w10
    mov     w10, #0x33800000            /* 2^-24 */
    fmov    s31, w10
    fmul    s30, s30, s31               /* u in [0, 1) */
    fmul    s28, s30, s29               /* target = u * kept weight */
    fmov    s29, wzr
    mov     x10, #0
    add     x16, sp, #SAMPLE_TOP_K_ENTRIES
.Lwalk:
    cmp     x10, x26
    b.hs    .Lpick_last
    ldr     s1, [sp, x10, lsl #2]
    fadd    s29, s29, s1
    fcmp    s29, s28
    b.gt    .Lpick
    add     x10, x10, #1
    b       .Lwalk
.Lpick:
    ldr     w0, [x16, x10, lsl #2]
    b       .Lret
.Lpick_last:
    sub     x10, x26, #1
    ldr     w0, [x16, x10, lsl #2]
    b       .Lret

    /* ---- greedy: argmax_f32 semantics ---- */
.Lgreedy:
    ldr     s0, [x19]
    mov     w9, #0
    mov     x10, #1
.Lg_loop:
    cmp     x10, x20
    b.hs    .Lg_done
    ldr     s1, [x19, x10, lsl #2]
    fcmp    s1, s0
    b.le    .Lg_next                    /* NaN and <= never win */
    fmov    s0, s1
    mov     w9, w10
.Lg_next:
    add     x10, x10, #1
    b       .Lg_loop
.Lg_done:
    mov     w0, w9

.Lret:
    add     sp, sp, #512
    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
