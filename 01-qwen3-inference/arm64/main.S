/* Freestanding greedy decode with explicit token IDs. The Linux process
 * and the Phase 2 guest each handle one request.
 */
    .include "constants.inc"
    .text

.macro address reg, sym
    .ifdef DARWIN
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
    .else
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endif
.endm

.macro match name, target
    ldr     x0, [x19]
    address x1, \name
1:  ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    2f
    cbnz    w2, 1b
    b       \target
2:
.endm

    .ifndef BAREMETAL
    .ifdef DARWIN
    .globl _main
_main:
    add     x19, x1, #8                 /* dyld passes argc, argv */
    .else
    .globl _start
_start:
    add     x19, sp, #16                /* argv + 1 */
    .endif
    mov     x20, xzr                    /* model path */
    mov     x21, xzr                    /* prompt CSV */
    mov     x22, xzr                    /* generation limit */
    mov     x23, xzr                    /* --print-tokens */
    .ifdef TEXT
    mov     x28, xzr                    /* bit 0 = -p, bit 1 = --raw */
    .endif
    .ifdef THREADS
    mov     x26, xzr
    .endif
.Largs:
    ldr     x0, [x19]
    cbz     x0, .Lparsed
    match   print_opt, .Lprint
    .ifdef TEXT
    match   raw_opt, .Lraw
    .endif
    ldr     x1, [x19, #8]
    cbz     x1, .Lusage
    match   model_opt, .Lmodel
    match   token_opt, .Ltokens
    .ifdef TEXT
    match   prompt_opt, .Lprompt
    .endif
    match   count_opt, .Lcount
    match   temp_opt, .Ltemperature
    match   topk_opt, .Ltopk
    match   topp_opt, .Ltopp
    match   seed_opt, .Lseed
    .ifdef THREADS
    match   threads_opt, .Lthreads
    .endif
    b       .Lusage
    .ifdef THREADS
.Lthreads:
    cbnz    x26, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lusage
    cmp     x1, #MAX_THREADS
    b.hi    .Lusage
    mov     x26, x1
    b       .Lnext
    .endif
.Lprint:
    cbnz    x23, .Lusage
    mov     x23, #1
    add     x19, x19, #8
    b       .Largs
.Lmodel:
    cbnz    x20, .Lusage
    ldr     x20, [x19, #8]
    b       .Lnext
    .ifdef TEXT
.Lraw:
    tbnz    x28, #1, .Lusage
    orr     x28, x28, #2
    add     x19, x19, #8
    b       .Largs
.Lprompt:
    orr     x28, x28, #1
    .endif
.Ltokens:
    cbnz    x21, .Lusage
    ldr     x21, [x19, #8]
    b       .Lnext
.Lcount:
    cbnz    x22, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lusage
    cmp     x1, #MAX_GEN_TOKENS
    b.hi    .Lusage
    mov     x22, x1
    b       .Lnext
.Ltemperature:
    ldr     x0, [x19, #8]
    bl      parse_float
    cbnz    w1, .Lusage
    address x2, g_temp_bits
    str     w0, [x2]
    b       .Lnext
.Ltopk:
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    address x2, g_top_k
    str     w1, [x2]
    b       .Lnext
.Ltopp:
    ldr     x0, [x19, #8]
    bl      parse_float
    cbnz    w1, .Lusage
    address x2, g_top_p_bits
    str     w0, [x2]
    b       .Lnext
.Lseed:
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lnext                 /* seed 0 keeps the default state */
    address x2, g_seed_state
    str     x1, [x2]
.Lnext:
    add     x19, x19, #16
    b       .Largs

.Lparsed:
    cbz     x20, .Lusage
    cbz     x21, .Lusage
    cbz     x22, .Lusage
    .ifdef TEXT
    tbz     x28, #0, .Lcsv_mode
    cbnz    x23, .Lusage
    address x19, prompt
    mov     x0, x20
    /* Cap the arena before looking up the model's BPE tables. A byte
     * needs at most one token plus the fixed 12-token chat wrapper. */
    mov     x1, #0
.Ltext_length:
    cmp     x1, #MAX_PROMPT_TOKENS
    b.hi    .Lbounds
    ldrb    w8, [x21, x1]
    add     x1, x1, #1
    cbnz    w8, .Ltext_length
    add     x1, x1, #11
    add     x1, x1, x22
    sub     x1, x1, #1
    bl      model_init
    cbnz    x0, .Lload_error
    address x20, g_ctx
    mov     x0, x20
    mov     x1, x21
    mov     x2, x19
    lsr     x3, x28, #1
    bl      text_prompt
    cbz     x0, .Lbounds
    mov     x23, x0
    add     x21, x23, x22
    sub     x21, x21, #1
    b       .Lcheck_context
.Lcsv_mode:
    cbnz    x28, .Lusage
    .endif
    cbz     x23, .Lusage
    .else
    /* Phase 2 supplies a bounded boot request in place of Linux argv. */
    .globl decode
decode:
    mov     x20, x0                     /* mapped model length */
    mov     x21, x1                     /* NUL-terminated token CSV */
    mov     x22, x2
    cbz     x22, .Lusage
    cmp     x22, #MAX_GEN_TOKENS
    b.hi    .Lusage
    .endif
    address x19, prompt
    mov     x23, xzr                    /* prompt length */
    mov     x0, x21
.Lcsv:
    cmp     x23, #MAX_PROMPT_TOKENS
    b.hs    .Lusage
    bl      decimal
    str     w1, [x19, x23, lsl #2]
    add     x23, x23, #1
    cmp     w2, #','
    b.eq    .Lcsv
    cbnz    w2, .Lusage

    mov     x0, x20
    add     x1, x22, x23
    sub     x21, x1, #1                 /* last prediction needs no KV slot */
    mov     x1, x21
    bl      model_init
    cbnz    x0, .Lload_error
    address x20, g_ctx
    .ifdef TEXT
.Lcheck_context:
    .endif
    ldr     x8, [x20, #CTX_MAX_SEQ]
    cmp     x21, x8
    b.hi    .Lbounds
    ldr     x24, [x20, #CTX_VOCAB_SIZE]
    mov     x25, xzr
.Lvalidate:
    ldr     w0, [x19, x25, lsl #2]
    cmp     x0, x24
    b.hs    .Lbounds
    add     x25, x25, #1
    cmp     x25, x23
    b.lo    .Lvalidate

    .ifdef THREADS
    mov     x0, x26
    bl      start_workers
    cbz     x0, .Lready
    address x1, worker_error
    b       .Lreport
.Lready:
    .endif
    mov     x25, xzr                    /* position */
    .ifdef METAL
.Lmprefill:
    add     x8, x25, #4
    sub     x9, x23, #1
    cmp     x8, x9
    b.gt    .Lprefill
    add     x0, x19, x25, lsl #2
    mov     x1, x25
    bl      metal_prefill
    add     x25, x25, #4
    b       .Lmprefill
    .endif
.Lprefill:
    .ifdef PREFILL
    add     x0, x19, x25, lsl #2
    mov     x1, x25
    sub     x3, x23, x25
    mov     x4, #PREFILL_WIDTH
    cmp     x3, x4
    csel    x3, x3, x4, lo
    add     x25, x25, x3
    .else
    ldr     w0, [x19, x25, lsl #2]
    mov     x1, x25
    add     x25, x25, #1
    .endif
    cmp     x25, x23
    cset    x2, eq
    bl      transformer_forward
    cmp     x25, x23
    b.lo    .Lprefill
    .ifdef TEXT
    cbnz    x28, .Lgenerated
    .endif
    mov     x0, #2
    address x1, prefix
    bl      write_cstr
    cbnz    x0, .Lio
    .ifdef TEXT
.Lgenerated:
    .endif
    mov     x26, xzr
.Lpredict:
    ldr     x0, [x20, #CTX_BUF_LOGITS]
    mov     x1, x24
    address x9, g_temp_bits
    ldr     w9, [x9]
    cbz     w9, .Lgreedy_pick
    address x9, g_temp_bits
    ldr     w2, [x9]
    address x9, g_top_k
    ldr     w3, [x9]
    address x9, g_top_p_bits
    ldr     w4, [x9]
    address x5, g_seed_state
    bl      sample_token
    b       .Lpicked
.Lgreedy_pick:
    .ifdef DARWIN_TEST_LOGITS
    bl      __wrap_argmax_f32
    .else
    .ifdef METAL
    bl      metal_argmax
    .else
    bl      argmax_f32
    .endif
    .endif
.Lpicked:
    mov     x27, x0
    ldr     x8, [x20, #CTX_EOS_1]
    cmp     x27, x8
    b.eq    .Ldone
    ldr     x8, [x20, #CTX_EOS_2]
    cmp     x27, x8
    b.eq    .Ldone
    .ifdef TEXT
    cbz     x28, .Lids
    mov     x0, x20
    mov     x1, x27
    bl      text_write
    b       .Lwritten
.Lids:
    .endif
    cbz     x26, .Lemit
    mov     x0, #2
    address x1, comma
    bl      write_cstr
    cbnz    x0, .Lio
.Lemit:
    mov     x0, #2
    mov     x1, x27
    bl      write_u64
    .ifdef TEXT
.Lwritten:
    .endif
    cbnz    x0, .Lio
    add     x26, x26, #1
    cmp     x26, x22
    b.hs    .Ldone
    .ifdef PREFILL
    str     w27, [x19]                  /* prompt storage is now free */
    mov     x0, x19
    mov     x3, #1
    .else
    mov     x0, x27
    .endif
    mov     x1, x25
    mov     x2, #1
    bl      transformer_forward
    add     x25, x25, #1
    b       .Lpredict
.Ldone:
    mov     x0, #2
    .ifdef TEXT
    cbz     x28, .Lnewline
    mov     x0, #1
.Lnewline:
    .endif
    address x1, newline
    bl      write_cstr
    cbnz    x0, .Lio
    bl      model_free
    mov     x0, xzr
    b       .Lexit

/* Read one unsigned decimal. On return x1 is a uint32, w2 is the
 * delimiter and x0 points one byte beyond it. Reject empty fields. */
decimal:
    mov     x1, xzr
    mov     x4, #10
    ldrb    w2, [x0], #1
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.hi    .Lusage
.Ldigit:
    madd    x1, x1, x4, x3
    lsr     x5, x1, #32
    cbnz    x5, .Lusage
    ldrb    w2, [x0], #1
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.ls    .Ldigit
    ret

.Lload_error:
    address x1, g_model_err
    ldr     x1, [x1]
    cbnz    x1, .Lreport
    address x1, load_error
    b       .Lreport
.Lbounds:
    address x1, bounds
    b       .Lreport
.Lusage:
    address x1, usage
.Lreport:
    mov     x0, #2
    bl      write_cstr
.Lio:
    mov     x0, #2
.Lexit:
    .ifdef BAREMETAL
    b       poweroff
    .else
    .ifdef DARWIN
    mov     x16, #SYS_exit
    svc     #0x80
    .else
    mov     x8, #SYS_exit
    svc     #0
    .endif
    .endif

/* parse_float(x0 = NUL string) -> w0 = float bits, w1 = 0 ok / 1 error.
 * Accepts digits with an optional fraction ("0.7", "1", "0.95"). */
parse_float:
    mov     x2, xzr
    mov     x3, xzr
    mov     x4, xzr
    mov     x5, xzr
.Lpf_int:
    ldrb    w6, [x0], #1
    cmp     w6, #'0'
    b.lo    .Lpf_dot
    cmp     w6, #'9'
    b.hi    .Lpf_dot
    sub     w6, w6, #'0'
    mov     x7, #10
    madd    x2, x2, x7, x6
    add     x3, x3, #1
    b       .Lpf_int
.Lpf_dot:
    cmp     w6, #'.'
    b.ne    .Lpf_end
.Lpf_frac:
    ldrb    w6, [x0], #1
    cbz     w6, .Lpf_end
    cmp     w6, #'0'
    b.lo    .Lpf_bad
    cmp     w6, #'9'
    b.hi    .Lpf_bad
    sub     w6, w6, #'0'
    mov     x7, #10
    madd    x4, x4, x7, x6
    add     x5, x5, #1
    cmp     x5, #9
    b.hi    .Lpf_bad
    b       .Lpf_frac
.Lpf_end:
    cbnz    w6, .Lpf_bad
    cbz     x3, .Lpf_bad
    scvtf   s0, x2
    scvtf   s1, x4
.Lpf_div:
    cbz     x5, .Lpf_done
    fmov    s2, #10.0
    fdiv    s1, s1, s2
    subs    x5, x5, #1
    b.ne    .Lpf_div
    fadd    s0, s0, s1
.Lpf_done:
    fmov    w0, s0
    mov     w1, #0
    ret
.Lpf_bad:
    mov     w1, #1
    ret

    .ifdef DARWIN
    .const
    .else
    .section .rodata
    .endif
    .ifndef BAREMETAL
model_opt:  .asciz "-m"
token_opt:  .asciz "--tokens"
count_opt:  .asciz "-n"
print_opt:  .asciz "--print-tokens"
    .ifdef TEXT
prompt_opt: .asciz "-p"
raw_opt:    .asciz "--raw"
    .endif
temp_opt:   .asciz "--temperature"
topk_opt:   .asciz "--top-k"
topp_opt:   .asciz "--top-p"
seed_opt:   .asciz "--seed"
    .endif
prefix:     .asciz "GEN_TOKENS:"
comma:      .asciz ","
newline:    .asciz "\n"
    .ifdef BAREMETAL
usage:      .asciz "error: invalid token CSV or generation count\n"
    .else
    .ifdef THREADS
threads_opt: .asciz "-t"
worker_error: .asciz "error: cannot create worker thread\n"
    .endif
    .ifdef TEXT
usage:      .asciz "usage: asm-llm -m MODEL (-p TEXT [--raw] | --tokens ID[,ID...] --print-tokens) -n COUNT [--temperature T --top-k K --top-p P --seed S]\n"
    .else
    .ifdef THREADS
usage:      .asciz "usage: asm-llm [-t 1..16] -m MODEL --tokens ID[,ID...] -n COUNT --print-tokens\n"
    .else
usage:      .asciz "usage: asm-llm -m MODEL --tokens ID[,ID...] -n COUNT --print-tokens\n"
    .endif
    .endif
    .endif
bounds:     .asciz "error: token or context outside model bounds\n"
load_error: .asciz "error: failed to load .asmbin model\n"

    .bss
    .balign 16
prompt:
    .space MAX_PROMPT_TOKENS * 4

    .data
    .p2align 3
g_seed_state:  .quad 0x9E3779B97F4A7C15
    .p2align 2
g_temp_bits:   .long 0
g_top_k:       .long 0
g_top_p_bits:  .long 0x3F800000
