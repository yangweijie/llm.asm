/* Linux AArch64 syscall numbers, .asmbin fields and local context. */

    .ifdef DARWIN
/* Darwin arm64 BSD trap numbers from the macOS SDK. fstat64 writes
 * 144 bytes, within model_init's 160-byte stat buffer. */
.equ SYS_write,             4
.equ SYS_close,             6
.equ SYS_fstat,             339
.equ SYS_mmap,              197
.equ SYS_munmap,            73
.equ SYS_exit,              1
.equ SYS_open,              5
    .ifdef THREADS
.equ MAX_THREADS,           16
    .endif
.equ PROT_READ,             1
.equ PROT_RW,               3
.equ MAP_PRIVATE,           2
.equ MAP_PRIV_ANON,         0x1002
.equ STAT_ST_SIZE,          96
    .else
.equ SYS_write,             64
.equ SYS_close,             57
.equ SYS_fstat,             80
.equ SYS_mmap,              222
.equ SYS_munmap,            215
    .ifdef THREADS
.equ MAX_THREADS,           16
.equ SYS_exit,              94         /* exit_group */
    .else
.equ SYS_exit,              93
    .endif
.equ SYS_openat,            56

.equ PROT_READ,             1
.equ PROT_RW,               3
.equ MAP_PRIVATE,           2
.equ MAP_PRIV_ANON,         0x22
.equ STAT_ST_SIZE,          48

    .endif

.equ ASMBIN_MAGIC,          0x4C4D5341
.equ ASMBIN_VERSION,        1
.equ ASMBIN_VERSION_V2,     2
.equ HDR_FLAG_TIED_EMB,     1
.equ HDR_FLAG_QK_NORM,      2
.equ HDR_FLAG_FP16_SCALES,  4

    .ifdef Q4
.equ ASMBIN_VERSION_V4,     4
.equ HDR_FLAG_Q4_LAYERS,    8
.equ HDR_FLAG_Q4_EMBED,     16
.equ HDR_FLAG_Q4K,          32
.equ HDR_Q4_MASK,           120
.equ CTX_Q4_MASK,           344
    .endif

.equ HDR_MAGIC,             0
.equ HDR_VERSION,           4
.equ HDR_DIM,               8
.equ HDR_HIDDEN_DIM,        12
.equ HDR_N_LAYERS,          16
.equ HDR_N_HEADS,           20
.equ HDR_N_KV_HEADS,        24
.equ HDR_HEAD_DIM,          28
.equ HDR_VOCAB_SIZE,        32
.equ HDR_MAX_SEQ_LEN,       36
.equ HDR_RMS_EPS,           40
.equ HDR_ROPE_THETA,        44
.equ HDR_EOS_1,             48
.equ HDR_EOS_2,             52
.equ HDR_HT_MASK,           56
.equ HDR_FLAGS,             60
.equ HDR_OFF_TOKENIZER,     64
.equ HDR_OFF_EMBED,         72
.equ HDR_OFF_LAYERS,        80
.equ HDR_LAYER_STRIDE,      88
.equ HDR_OFF_FINAL_NORM,    96
.equ HDR_FILE_SIZE,         104

.equ TOKH_OFF_B2T,          0
.equ TOKH_OFF_OFFSETS,      8
.equ TOKH_OFF_BYTES,        16
.equ TOKH_OFF_HT,           24

.equ TOK_THINK_END,         151668
.equ MODEL_MAX_K,         16384
.equ MODEL_MAX_LAYERS,    255         /* sanity bound; Qwen3-32B has 64 */
.equ MODEL_HT_MASK,       0x7FFFF     /* 2^19 slots */
.equ TOK_HEADER_BYTES,    64          /* tokenizer section fixed header */
.equ TOK_B2T_BYTES,       1024        /* uint32 byte_to_tok[256] */
.equ TOK_HT_BYTES,        8388608     /* (0x7FFFF+1) * 16 */
.equ HDR_OFF_LM_HEAD,     112
.equ MAX_PROMPT_TOKENS,     8192
.equ MAX_GEN_TOKENS,        8192

.equ CTX_MMAP_BASE,         0
.equ CTX_MMAP_SIZE,         8
.equ CTX_ARENA_BASE,        16
.equ CTX_ARENA_SIZE,        24
.equ CTX_LM_HEAD_PTR,       32
.equ CTX_EMB_PTR,           64
.equ CTX_LAYERS_PTR,        72
.equ CTX_FINAL_NORM_PTR,    80
.equ CTX_DIM,               88
.equ CTX_HIDDEN_DIM,        96
.equ CTX_N_LAYERS,          104
.equ CTX_N_HEADS,           112
.equ CTX_N_KV_HEADS,        120
.equ CTX_HEAD_DIM,          128
.equ CTX_Q_DIM,             136
.equ CTX_KV_DIM,            144
.equ CTX_VOCAB_SIZE,        152
.equ CTX_MAX_SEQ,           160
.equ CTX_LAYER_STRIDE,      168
.equ CTX_EOS_1,             184
.equ CTX_EOS_2,             192
.equ CTX_RMS_EPS,           200
.equ CTX_ROPE_THETA,        204

.equ CTX_BUF_X,             208
.equ CTX_BUF_XB,            216
.equ CTX_BUF_Q,             224
.equ CTX_BUF_K,             232
.equ CTX_BUF_V,             240
.equ CTX_BUF_ATT_OUT,       248
.equ CTX_BUF_ATT_SCR,       256
.equ CTX_BUF_GATE,          264
.equ CTX_BUF_UP,            272
.equ CTX_BUF_LOGITS,        280
.equ CTX_BUF_XQ,            288
.equ CTX_BUF_INV_FREQ,      296
.equ CTX_BUF_COS,           304
.equ CTX_BUF_SIN,           312
.equ CTX_BUF_K_CACHE,       320
.equ CTX_BUF_V_CACHE,       328
.equ CTX_FP16_SCALES,       368
.equ CTX_SCALE_SHIFT,       372
    .ifdef Q4
.equ CTX_Q4_TYPE,           376
    .endif
    .ifdef PREFILL
.equ PREFILL_WIDTH,         4
.equ CTX_LANE_STRIDE,       336
    .endif
.equ CTX_SIZE,              384
