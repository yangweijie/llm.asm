; ============================================================================
; qwen4_model.asm - Qwen4-35B-A3B (qwen4exp) decode on AMD RDNA2 (gfx1032) and,
; built by ../gfx1100/Makefile, RDNA3 (gfx1100)
;
; Backend for kernels/sm86/dense/main.asm built with -DQWEN4 (same entry
; points as gpu_model.asm). The main GGUF holds the model; the PLE n-gram
; table is the second split file (-00002-of-00002.gguf), read from the page
; cache per token. Everything but the routed experts lives in VRAM; the
; experts' gate|up (IQ4_XS) and down (Q4_K) blocks fill the VRAM that is
; left (1 GiB kept free) and the rest stays in pinned RAM (KFD USERPTR), which
; the GPU reads over PCIe. One decode step is one pre-baked AQL chain.
;
; Per layer: 4-stream hyper-connection mixer -> Gated DeltaNet (30 layers) or
; QSA attention (10 layers, dense while the context is <= 2048 tokens) ->
; combine -> mixer -> MoE (top 8 of 256 + shared expert) -> combine. PLE at
; layer 1, MTP (blk.40) unused. Math as in llama.cpp src/models/qwen4exp.cpp;
; tools/qwen4_ref.py is the NumPy reference.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"
%include "kfd_consts.inc"
%include "rdna_target.inc"

extern g_kfd, kfd_init, kfd_alloc, kfd_enqueue, kfd_submit, kfd_wait
extern kfd_dispatch, kfd_eputs, kfd_eputu, kfd_avail_vram, kfd_eputhex
extern parse_u64
extern kq_repack_q4k, kq_repack_q5k, kq_repack_q6k, kq_repack_iq4xs, kq_dequant_row
extern gg_parse
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_close, sys_mmap_anon
extern init_rope_freqs, compute_rope_cs
extern sample_temp
extern cm_init, cm_check_isa, cm_layer, cm_batch, cm_prof, cb_prof, cb_nue, cb_ue, cb_ucnt, cm_run_parallel, kfd_csig, kfd_enqueue_barrier, kfd_now_ns, kfd_free_bo, kfd_last_handle

global g_ctx, g_gmod, g_gpu, kv_fp16, pp_serial
global gpu_model_init, gpu_forward, gpu_prefill_batch, gpu_dma_copy, gpu_reset_state, q4_index
global hc_pick, hc_learn, hc_repart, hc_slot, hc_exp, hc_score, hc_Cl, hc_Ntot, hc_qn, hc_q, m_expv, m_hx, m_lw

%define GGML_Q5_K       13
%define GGML_IQ4_XS     23
%define GGML_IQ4_NL     20
%define GGML_BF16       30

%define Q_D             2048
%define Q_HCD           8192
%define Q_NL            40
%define Q_NE            256
%define Q_VOCAB         248320
%define Q_DINJ          260             ; hc down (256) | inject (4)
%define Q_PLE_LAYER     1
%define GU_BLK          1130496         ; IQ4_XS 1024 x 2048, repacked
%define DN_BLK          606208          ; Q4_K 2048 x 512, repacked
; VRAM expert cache (q4_hcache.inc)
%define HC_SLOT     (GU_BLK + DN_BLK)       ; one expert: gate|up block, down block
%define HC_CMAX     253                     ; slot ids 0..252; 254 pending, 255 none
%define HC_PEND     254
%define HC_NONE     255
%ifndef HC_FULL
%define HC_FULL     0                       ; whole expert layers kept in VRAM first
%endif
%ifndef HC_EVERY
%define HC_EVERY    1                       ; tokens between a layer's uploads
%endif
%define HC_QMAX     32                      ; uploads in flight
%define HC_CHUNKS   128                     ; 64 x 16 gate|up rows, 64 x 32 down rows
%define EXP_LAYER       (Q_NE * (GU_BLK + DN_BLK))
%define Q4_DEF_SEQ      4096
%define Q4_MAX_SEQ      131072          ; qsasel keeps max_seq / 4 scores in VGPRs (128 per thread)
%ifndef QSA_TOPK
%define QSA_TOPK        2048            ; indexer.top_k (cells), checked against the GGUF
%endif
%define QSA_NTOP        (QSA_TOPK / 4)  ; blocks kept (compress ratio 4)
%ifndef VRAM_RESERVE
%define VRAM_RESERVE    (512 << 20)    ; left free while another process uses the card
%endif
%define VRAM_RESERVE_SOLO (256 << 20)   ; left free when the card is ours alone
%define VRAM_OTHERS_MAX (96 << 20)      ; others' use below this: the desktop runs elsewhere

%define P_TOK           0
%define P_POS           4
%define P_N             8
%define P_COS           64
%define P_SIN           192
%define P_COS2          320             ; cos / sin of pos - 3 (the pooled block's first cell)
%define P_SIN2          448
%define P_RES_V         1024
%define P_RES_I         1088
%define P_KARG_UPLOAD   2048
%define STAGE_BYTES     (32 << 20)
%define STAGE_HALF      (STAGE_BYTES / 2)
%define DEC_PKTS        1400            ; decode chain records [0, DEC_PKTS)
%ifndef PF_T
%define PF_T            512             ; prompt tokens per prefill chunk (384..512 is fastest)
%endif
%define PF_PKMAX        8192            ; records per prefill sub-chain (the ring refills as it drains)
%ifndef PF_W
%define PF_W            64              ; tokens per sub-batch (work blocks, batched GEMVs)
%endif
%define PF_STG0         (DEC_PKTS + PF_PKMAX + 256) ; staging records of one sub-batch's layer
%define PF_STGMAX       (PF_W * 96 + 512)
%define PF_MAXSEG       12              ; segments (GEMV boundaries + 1) per token and layer
%define PF_HCUP         0x100           ; marker type of a pk_hcmix6 up (hcup_mt)
%define PF_MAXMK        12              ; batched GEMV markers per token and layer
%define MAX_PKTS        (PF_STG0 + PF_STGMAX)
%define PF_SLOT_XF      16384           ; host bytes per token: emb | PLE emb
%define PF_SLOT_HX      16384           ; x | ids | wts for the CPU experts
%define PF_SLOT_HY      8192            ; routed expert sum
%define PK_SIZE         48              ; kd, karg, grid | wg, lds, flags, signal
%define KQ_SERIAL       0x1000          ; prefill: keeps its barrier for every token (state)
%define PK_BARRIER      0x100           ; packet record is a BARRIER_AND on its signal
%define KA_SLOT         64
%define ARGMAX_GROUPS   64
%define MAX_TENSORS     1024
%define GMOD_NUM_PKTS   236

; q4ew modes
%define EW_SILU     0
%define EW_HCMIX    1
%define EW_HCCOMB   2
%define EW_SWIGLU8  3
%define EW_MOECOMB  4
%define EW_BCAST4   5
%define EW_GDNCONV  6
%define EW_PLECONV  7
%define EW_ZERO     8
%define EW_ADDSG    9

; GGUF tensor index entry
struc te
 .name:  resq 1
 .nlen:  resq 1
 .type:  resd 1
 .nd:    resd 1
 .dims:  resq 4
 .data:  resq 1
 .bytes: resq 1                         ; data size, checked to lie inside the file
endstruc

; per-layer device pointers
%define L_HCA_N     0
%define L_HCA_DI    8
%define L_HCA_UP    16
%define L_HCF_N     24
%define L_HCF_DI    32
%define L_HCF_UP    40
%define L_MIX       48                  ; qkvz (GDN, Q5_K) or qkv (QSA, Q8_0)
%define L_BA        56
%define L_CONV      64
%define L_DT        72
%define L_A         80
%define L_SSMN      88
%define L_OUT       96                  ; ssm_out or attn_output (Q8_0)
%define L_QN        104
%define L_KN        112
%define L_ROUT      120                 ; router 256 rows + shared gate row, f16
%define L_SGU       128                 ; shared gate|up Q8_0 1024 x 2048
%define L_SDN       136                 ; shared down Q8_0 2048 x 512
%define L_TAB       144                 ; host page: gate|up table [256], down table [256]
%define L_CST       152                 ; GDN conv state / QSA K cache (Q8_0 SoA)
%define L_SST       160                 ; GDN recurrent state / QSA V cache (Q8_0 SoA)
%define L_RECR      168
%define L_MIXTYPE   176
%define L_CDESC     184                 ; CPU experts: gate, up, down GGUF data
%define L_IDXW      208                 ; QSA indexer q_proj | k_proj bf16 [640][2048]
%define L_IQN       216                 ; indexer q_norm f32 [128]
%define L_IKN       224                 ; indexer k_norm f32 [128]
%define L_IKR       232                 ; indexer raw key ring [4][128] f32
%define L_IKP       240                 ; indexer pooled keys [max_seq / 4][128] f16
%define L_SIZE      248

section .rodata progbits alloc noexec nowrite align=256
rk_start:
%include "copy_kernel.inc"
%include "argmax_kernel.inc"
%include "swiglu_kernel.inc"
%include "gemv_q8_kernel.inc"
%include "gemv_q5k_kernel.inc"
%include "gemv_q5k_gdn_kernel.inc"
%include "gemv_q6k_kernel.inc"
%include "gemv_f32_kernel.inc"
%include "gemv_f16_kernel.inc"
%include "gemv_bf16_kernel.inc"
%include "gemv_iq4xs_moe_kernel.inc"
%include "gemv_q4k_moe512_kernel.inc"
%include "q4ew_kernel.inc"
%include "tstamp_kernel.inc"
%include "hcup_kernel.inc"
%include "gemv_q8_mt_kernel.inc"
%include "gemv_q5k_mt_kernel.inc"
%include "gemv_f32_mt_kernel.inc"
%include "gemv_f16_mt_kernel.inc"
%include "gemv_bf16_mt_kernel.inc"
%include "hcup_mt_kernel.inc"
%include "rmsrows_kernel.inc"
%include "gdn_rec_kernel.inc"
%include "qsaprep_kernel.inc"
%include "qsaidx_kernel.inc"
%include "qsascore_kernel.inc"
%include "qsasel_kernel.inc"
%include "attn256_kernel.inc"
%include "attn256s_kernel.inc"
%include "attncomb_kernel.inc"
%include "prefetch_kernel.inc"
%include "moe_topk_kernel.inc"
%include "moe_router_topk_kernel.inc"
%include "plegate_kernel.inc"
rk_end:

msg_q4:      db "[qwen4] ", 0
msg_seq:     db "max_seq ", 0
%ifdef Q4STATS
st_path:    db "q4stats.bin", 0
%endif
%ifdef Q4TRACE
tr_path:    db "q4trace.bin", 0
%endif
msg_tscpu:   db "cpu-wait-us ", 0
msg_caerr:   db "[qwen4] MADV_COLLAPSE failed, errno ", 0
msg_others:  db " | used by other processes MiB ", 0
msg_resv:    db " | kept free MiB ", 0
msg_wmb:     db " | VRAM weights MiB ", 0
msg_expv:    db " | expert layers in VRAM ", 0
msg_exph:    db " on the CPU from RAM ", 0
msg_hcs:     db " | VRAM expert cache: experts per layer ", 0
msg_hcst:    db "[qwen4] expert cache: GPU served picks / picks / uploads ", 0
msg_sl:      db " / ", 0
msg_free:    db "[qwen4] free VRAM MiB ", 0
msg_nl:      db 10, 0
msg_timeout: db "[qwen4] GPU step timed out", 10, 0
msg_pfover:  db "[qwen4] prefill staging: too many GEMV markers or segments", 10, 0
msg_pfmis:   db "[qwen4] prefill staging: tokens baked different layer graphs", 10, 0
msg_miss:    db "[qwen4] missing or unexpected tensor: ", 0
msg_novram:  db "[qwen4] out of VRAM for the dense weights (the model needs about 2.5 GiB free)", 10, 0
msg_badgguf: db "[qwen4] not a GGUF v3 file this loader can read (truncated, or a type or size out of range)", 10, 0
msg_ple:     db "[qwen4] PLE table file: ", 0
msg_load:    db "[qwen4] uploading experts, layer ", 0
msg_cr:      db 13, 0
dbg_path:    db "q4dbg.bin", 0
msg_sp:      db " ", 0
msg_hang:    db "[qwen4] hang at packet ", 0
msg_kd:      db " kd offset ", 0
path_used_a: db "/sys/class/drm/renderD", 0
path_used_b: db "/device/mem_info_vram_used", 0
s_split1:    db "00001-of-", 0

; q4_shapes: tensor suffix -> dims [0..2] (dims[3] is 1); q4_t refuses any other shape
q4_shapes:
            dq n_tok, 2048, 248320, 1
            dq n_out, 2048, 248320, 1
            dq n_ohn, 8192, 1, 1
            dq n_ohd, 8192, 256, 1
            dq n_ohu, 256, 8192, 1
            dq n_hcan, 8192, 1, 1
            dq n_hcadi, 8192, 260, 1
            dq n_hcau, 256, 8192, 1
            dq n_hcfn, 8192, 1, 1
            dq n_hcfdi, 8192, 260, 1
            dq n_hcfu, 256, 8192, 1
            dq n_qkvz, 2048, 12288, 1
            dq n_ba, 2048, 64, 1
            dq n_conv, 4, 8192, 1
            dq n_dt, 32, 1, 1
            dq n_a, 32, 1, 1
            dq n_ssmn, 128, 1, 1
            dq n_ssmo, 4096, 2048, 1
            dq n_q, 2048, 8192, 1
            dq n_k, 2048, 512, 1
            dq n_v, 2048, 512, 1
            dq n_qn, 256, 1, 1
            dq n_kn, 256, 1, 1
            dq n_o, 4096, 2048, 1
            dq n_iq, 2048, 512, 1
            dq n_ik, 2048, 128, 1
            dq n_iqn, 128, 1, 1
            dq n_ikn, 128, 1, 1
            dq n_rout, 2048, 256, 1
            dq n_rsh, 2048, 1, 1
            dq n_sg, 2048, 512, 1
            dq n_su, 2048, 512, 1
            dq n_sd, 512, 2048, 1
            dq n_eg, 2048, 512, 256
            dq n_eu, 2048, 512, 256
            dq n_ed, 512, 2048, 256
            dq n_pk, 2048, 8192, 1
            dq n_pv, 2048, 2048, 1
            dq n_pnk, 8192, 1, 1
            dq n_pnq, 8192, 1, 1
            dq n_pnc, 8192, 1, 1
            dq n_pcv, 4, 8192, 1
            dq 0
key_names:
    db "qwen4exp.attention.layer_norm_rms_epsilon", 0
    db "qwen4exp.rope.freq_base", 0
    db "qwen4exp.attention.recurrent_layers", 0
    db "qwen4exp.ple.layer_multipliers", 0
    db "qwen4exp.ple.head_offsets", 0
    db "qwen4exp.ple.head_vocab_sizes", 0
    db "qwen4exp.ple.eos_token_id", 0
    db "general.alignment", 0
    db 0
%define K_EPS   0
%define K_THETA 1
%define K_RECR  2
%define K_MULT  3
%define K_OFF   4
%define K_VOC   5
%define K_EOS   6
%define K_ALIGN 7
%define N_KEYS  8

; tensor name suffixes
n_tok:      db "token_embd.weight", 0
n_out:      db "output.weight", 0
n_ohn:      db "output_hc_norm.weight", 0
n_ohd:      db "output_hc_down.weight", 0
n_ohu:      db "output_hc_up.weight", 0
n_pltab:    db "per_layer_token_embd.weight", 0
n_hcan:     db "hc_attn_norm.weight", 0
n_hcadi:    db "hc_attn_down_inject.weight", 0
n_hcau:     db "hc_attn_up.weight", 0
n_hcfn:     db "hc_ffn_norm.weight", 0
n_hcfdi:    db "hc_ffn_down_inject.weight", 0
n_hcfu:     db "hc_ffn_up.weight", 0
n_qkvz:     db "attn_qkv_gate.weight", 0
n_ba:       db "ssm_beta_alpha.weight", 0
n_conv:     db "ssm_conv1d.weight", 0
n_dt:       db "ssm_dt.bias", 0
n_a:        db "ssm_a", 0
n_ssmn:     db "ssm_norm.weight", 0
n_ssmo:     db "ssm_out.weight", 0
n_q:        db "attn_q.weight", 0
n_k:        db "attn_k.weight", 0
n_v:        db "attn_v.weight", 0
n_qn:       db "attn_q_norm.weight", 0
n_kn:       db "attn_k_norm.weight", 0
n_o:        db "attn_output.weight", 0
n_iq:       db "indexer.q_proj.weight", 0
n_ik:       db "indexer.k_proj.weight", 0
n_iqn:      db "indexer.q_norm.weight", 0
n_ikn:      db "indexer.k_norm.weight", 0
n_rout:     db "ffn_gate_inp.weight", 0
n_rsh:      db "ffn_gate_inp_shexp.weight", 0
n_sg:       db "ffn_gate_shexp.weight", 0
n_su:       db "ffn_up_shexp.weight", 0
n_sd:       db "ffn_down_shexp.weight", 0
n_eg:       db "ffn_gate_exps.weight", 0
n_eu:       db "ffn_up_exps.weight", 0
n_ed:       db "ffn_down_exps.weight", 0
n_pk:       db "ple_key.weight", 0
n_pv:       db "ple_value.weight", 0
n_pnk:      db "ple_norm_key.weight", 0
n_pnq:      db "ple_norm_query.weight", 0
n_pnc:      db "ple_norm_conv.weight", 0
n_pcv:      db "ple_conv1d.weight", 0

align 16
kvalues_nl: db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
align 4
f_quarter:  dd 0.25
f_attscale: dd 0.0625

section .bss nobits alloc noexec write align=4096
alignb 64
g_ctx:      resb CTX_SIZE
alignb 64
g_gmod:     resb 4096
g_gpu:      resb 128
kv_fp16:    resd 1
pp_serial:  resd 1
alignb 8
m_code:     resq 1
m_stage:    resq 1
m_P:        resq 1
kp_t0:      resq 1
kp_n:       resd 2
ts_cpu:     resq 1
kp_kd:      resq 256
kp_ns:      resq 256
kp_cnt:     resq 256
ca_err:     resq 1
ts_arg:     resq 1
ts_buf:     resq 1
%ifdef Q4STATS
st_cnt:     resd Q_NL * 256
%endif
%ifdef Q4TRACE
tr_rec:     resd 9
%endif
m_others:   resq 1                      ; VRAM used by other processes at start
m_reserve:  resq 1                      ; VRAM always left free
m_karg:     resq 1
m_xfer:     resq 1                      ; host: emb f32[2048] | ple emb f32[2048]
m_act:      resq 1
m_slot:     resq 1                      ; per-token block being baked (m_act in decode)
m_pk0:      resq 1                      ; first record q4_run sends
pf_mode:    resq 1                      ; baking a prefill chain: no CPU handoff packets
pf_tokb:    resq 1                      ; VRAM [PF_T][PT_BYTES]
pf_P:       resq 1                      ; host [PF_T][4096]
pf_xf:      resq 1
pf_hx:      resq 1
pf_hy:      resq 1
pf_sv:      resq 5                      ; decode m_slot, m_P, m_xfer, m_hx, m_hy
pf_n:       resq 1
pf_totn:    resq 1                      ; total tokens in gpu_prefill_batch call
m_wslot:    resq 1                      ; work block of the token being baked, - PT_BYTES
pf_wk:      resq 1                      ; VRAM [PF_W][WK_BYTES]
pf_collect: resq 1                      ; staging: big Q8_0 / Q5_K GEMVs become markers
pf_mknpk:   resq 1                      ; m_npk at the last marker (NOBAR skips it)
pf_cpos:    resq 1                      ; chain position while staging
pf_j:       resq 1                      ; sub-batch index of the token being staged
pf_nb:      resq 1                      ; tokens in this sub-batch
pf_half:    resq 1
pf_r0:      resq 1                      ; token range of the half being baked
pf_r1:      resq 1
pf_pend:    resq 1                      ; CPU expert layer still to run, or -1
pf_pr0:     resq 1                      ; ... for tokens [pf_pr0, pf_pr1)
pf_pr1:     resq 1
pf_async:   resq 1                      ; q4_run returns after the doorbell
pf_inflight: resq 1
pf_p2:      resq 1                      ; third pointer of the marker being recorded
pf_nseg:    resd PF_W                   ; per token: segments
pf_nmk:     resd PF_W                   ; per token: markers
pf_seg:     resq PF_W * (PF_MAXSEG + 1) ; per token: staging index where segment s starts
pf_mk:      resb PF_W * PF_MAXMK * 64   ; per token: markers (type, N, K, boundary, W, x, y)
pf_tg:      resq 1                      ; Q4PROF: ns in GPU sub-chains
pf_tc:      resq 1                      ; ns in cm_batch
m_npk:      resq 1
m_npk_body: resq 1
m_wbytes:   resq 1
m_expv:     resq 1                      ; layers whose experts are in VRAM
m_ple_ring: resq 1
m_base1:    resq 1                      ; main GGUF mapping
m_base2:    resq 1                      ; PLE GGUF mapping
m_nt1:      resq 1
m_nt2:      resq 1
m_pltab:    resq 1                      ; PLE table entry
m_tok:      resq 1                      ; token_embd entry
m_hist:     resq 1                      ; token ids by position (PLE hash)
ple_ptrs:   resq 16                     ; 16 PLE table row pointers for MADV_WILLNEED + parallel dequant
ple_dst:    resq 1                      ; PLE destination (m_xfer + Q_D * 4)
ple_pend:   resq 1                      ; 1 when decode PLE dequant is overlapped with layer 0
ple_async:  resq 1                      ; 1 during decode q4_prep when layer 0 has a CPU barrier
alignb 64
ple_nx:     resd 16                     ; atomic head counter for ple_worker
alignb 32
ple_buf:    resd Q_D                    ; cached f32[2048] staging buffer before sequential WC store
m_hx:       resq 1                      ; host: x | ids | wts for the CPU experts
m_hy:       resq 1                      ; host: routed expert sum from the CPU
m_sigs:     resq 1                      ; host: per layer GPU->CPU and CPU->GPU signals
m_service:  resq 1
prof_t0:    resq 1
prof_wait:  resq 1
prof_cpu:   resq 1
prof_start: resq 1
prof_first: resq 1
prof_tw:    resq 1
prof_tail:  resq 1                      ; q4_run serves the CPU expert layers
%ifdef Q4KPROF
%define Q4DBG
%endif
%ifdef Q4DBG
m_dbg:      resq 1                      ; host: res after each layer + ids [40][8192 + 64]
%endif
; globals on the device
w_out:      resq 1
w_ohn:      resq 1
w_ohd:      resq 1
w_ohu:      resq 1
w_pk:       resq 1
w_pv:       resq 1
w_pnk:      resq 1
w_pnq:      resq 1
w_pnc:      resq 1
w_pcv:      resq 1
q4_eps:     resd 1
q4_theta:   resd 1
q4_pleeos:  resq 1
q4_mult:    resq 3
q4_off:     resq 16
q4_voc:     resq 16
q4_recr:    resb 64
q4_kv:      resq N_KEYS
q4_align:   resq 1
q4_end:     resq 1                      ; end of the file q4_index reads
q4_depth:   resd 1
; packet helper arguments
ew_d:       resq 1
hcc_fold:   resq 1
hcc_pend:   resq 1                      ; a decode HCCOMB waits for the next RMSNorm
ew_pos:     resq 1
rms_z:      resq 1
gemv_acc:   resd 1                      ; gemv_q8 +40: 0 store, 1 acc, >1 SwiGLU pair half
qsa_ilist_done: resq 1                  ; decode: A_ILIST already filled (when max_seq <= QSA_TOPK)
q4_namebuf: resb 128
q4_path2:   resb 4096
alignb 8
m_invf:     resq 32
m_lw:       resb Q_NL * L_SIZE
alignb 32
q4_rowf:    resd Q_HCD                  ; f32 scratch row (dequantized)
q4_gt:      resb gt_size
q4_gt2:     resb gt_size
alignb 64
m_tab1:     resb MAX_TENSORS * te_size
m_tab2:     resb 64 * te_size
m_pkts:     resb MAX_PKTS * PK_SIZE

; activation offsets (floats) inside m_act
%assign _o 0
%macro ACT 2
%assign %1 _o * 4
%assign _o _o + %2
%endmacro
ACT A_RES, 8192                         ; per token (kept across layers)
ACT A_LI, 512                           ; per token: hc lo | inject (inject read after the CPU)
ACT A_IDS, 64                           ; per token: picks | weights -> host
ACT A_WTS, 64
%if (A_WTS - A_IDS) != 256
%error "moe_router_topk_kernel assumes A_WTS == A_IDS + 256"
%endif
ACT A_SHY, 2048                         ; per token: shared expert output
%assign PT_BYTES ((_o * 4 + 255) & ~255)
%assign _o PT_BYTES / 4
ACT A_XN, 8192
ACT A_X, 2048
ACT A_OUT, 2048
ACT A_LO, 256
ACT A_GATE, 8192
ACT A_RL, 512
ACT A_ILIST, (4 * QSA_NTOP + 8 + 256)   ; QSA cell list (kept across layers when max_seq <= QSA_TOPK)
; Non-overlapping phase scratch union inside WK_BYTES (saves ~45 MiB in pf_wk):
; GDN (28928), MoE (30208), PLE (77824), and QSA (89296; A_APART counters at +89280)
%assign _u0 _o
; Phase 1: GDN mixer
ACT A_QKVZ, 12288
ACT A_BA, 256
ACT A_CO, 8192
ACT A_O, 4096
ACT A_ON, 4096
%assign _u_max _o
; Phase 2: MoE routed + shared
%assign _o _u0
ACT A_Y8, 16384
ACT A_GU8, 8192
ACT A_SGU, 1024                         ; right after A_GU8: one SWIGLU8 for 9 slots
ACT A_H8, 4096
ACT A_SH, 512                           ; right after A_H8
%if _o > _u_max
%assign _u_max _o
%endif
; Phase 3: PLE (layer 1 only, before mixer)
%assign _o _u0
ACT A_PKEY, 8192
ACT A_PVAL, 2048
ACT A_PX, 2048
ACT A_PKN, 8192
ACT A_PQN, 8192
ACT A_PGATED, 8192
ACT A_PNRM, 8192
ACT A_PV, 16384
ACT A_PI, 16384
%if _o > _u_max
%assign _u_max _o
%endif
; Phase 4: QSA mixer (A_ISC aliases lower half of A_APART; counters stay untouched at end)
%assign _o _u0
ACT A_QKV, 9216
ACT A_Q, 4096
ACT A_ATT, 4096
ACT A_IQK, 640
ACT A_IQO, 512
%assign _u_qsa _o
ACT A_ISC, (Q4_MAX_SEQ / 4 + 1024)      ; QSA indexer scores (live only qsascore -> qsasel)
%assign _o _u_qsa
ACT A_APART, (16 * 17 * 260 + 16)       ; attn256s parts + 16 head completion counters at end
%if _o > _u_max
%assign _u_max _o
%endif
%assign _o _u_max
%assign WK_END ((_o * 4 + 255) & ~255)
%assign WK_BYTES (WK_END - PT_BYTES)
%assign _o WK_END / 4
ACT A_LOGITS, 248320
%assign ACT_FLOATS _o

section .text

%macro KD 2                             ; reg, kernel name -> descriptor VA
    mov     %1, [m_code]
    add     %1, amd_%2_kd - rk_start
%endmacro
%macro NOBAR 0                          ; the last packet needs nothing still running
    mov     rax, [m_npk]
    cmp     rax, [pf_mknpk]                 ; the last call was a batched GEMV marker
    je      %%skip
    dec     rax
    imul    rax, rax, PK_SIZE
    lea     rcx, [m_pkts]
    or      dword [rcx + rax + 32], KQ_NOBAR
%%skip:
%endmacro
%macro SERIAL 0                         ; the last packet updates a state token after token
    mov     rax, [m_npk]
    dec     rax
    imul    rax, rax, PK_SIZE
    lea     rcx, [m_pkts]
    or      dword [rcx + rax + 32], KQ_SERIAL
%endmacro
%macro ACTP 2                           ; reg, activation offset -> VA
%if (%2) < PT_BYTES
    mov     %1, [m_slot]                    ; the token's own block (whole prompt chunk)
%elif (%2) < WK_END
    mov     %1, [m_wslot]                   ; the token's work block - PT_BYTES (sub-batch)
%else
    mov     %1, [m_act]
%endif
    add     %1, %2
%endmacro

gpu_dma_copy:
    mov     rax, -1
    ret

%define PK_HCC_PEND
%include "rdna2_common.inc"

; ------------------------------------------------------------- GGUF index ---
; q4_skip(rbx = cursor at a value payload, edi = type) -> rbx past it
; q4_skip(edi = value type, rbx = cursor) -> rbx past the value; eax = 0, or -1
; if the value does not fit before q4_end or its type is unknown. Arrays nest
; at most two deep.
q4_skip:
    cmp     edi, 12
    ja      .bad
    cmp     edi, 8
    je      .str
    cmp     edi, 9
    je      .arr
    lea     rax, [q4_widths]
    movzx   eax, byte [rax + rdi]
    mov     rcx, [q4_end]
    sub     rcx, rbx
    cmp     rax, rcx
    ja      .bad
    add     rbx, rax
    xor     eax, eax
    ret
.str:
    mov     rcx, [q4_end]
    sub     rcx, rbx
    cmp     rcx, 8
    jb      .bad
    sub     rcx, 8
    mov     rax, [rbx]
    cmp     rax, rcx
    ja      .bad
    lea     rbx, [rbx + rax + 8]
    xor     eax, eax
    ret
.arr:
    cmp     dword [q4_depth], 2
    jae     .bad
    mov     rcx, [q4_end]
    sub     rcx, rbx
    cmp     rcx, 12
    jb      .bad
    push    r12
    push    r13
    inc     dword [q4_depth]
    mov     r12d, [rbx]                     ; element type
    mov     r13, [rbx + 4]                  ; count
    add     rbx, 12
.el:
    test    r13, r13
    jz      .arr_ok
    mov     edi, r12d
    call    q4_skip
    test    eax, eax
    jnz     .arr_out
    dec     r13
    jmp     .el
.arr_ok:
    xor     eax, eax
.arr_out:
    dec     dword [q4_depth]
    pop     r13
    pop     r12
    ret
.bad:
    mov     eax, -1
    ret

section .rodata
q4_widths:  db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
section .text

; q4_keymatch(rsi = key bytes, rcx = length) -> eax = key index | -1
q4_keymatch:
    push    rbx
    lea     rdi, [key_names]
    xor     edx, edx
.k:
    cmp     byte [rdi], 0
    je      .none
    ; compare
    xor     eax, eax
.c:
    cmp     rax, rcx
    je      .end
    mov     bl, [rdi + rax]
    test    bl, bl
    jz      .skip
    cmp     bl, [rsi + rax]
    jne     .skip
    inc     rax
    jmp     .c
.end:
    cmp     byte [rdi + rax], 0
    jne     .skip
    mov     eax, edx
    pop     rbx
    ret
.skip:                                      ; next name
    cmp     byte [rdi], 0
    je      .nx
    inc     rdi
    jmp     .skip
.nx:
    inc     rdi
    inc     edx
    jmp     .k
.none:
    mov     eax, -1
    pop     rbx
    ret

; q4_typesz(r11d = GGML type) -> ecx = elements per block, r8d = bytes per
; block; ecx = 0 for a type this loader does not read
q4_typesz:
    lea     rax, [q4_types]
.l:
    mov     ecx, [rax]
    cmp     ecx, -1
    je      .none
    cmp     ecx, r11d
    je      .hit
    add     rax, 12
    jmp     .l
.hit:
    mov     ecx, [rax + 4]
    mov     r8d, [rax + 8]
    ret
.none:
    xor     ecx, ecx
    ret

section .rodata
;              type, block, bytes
q4_types:   dd GGML_F32, 1, 4,  GGML_F16, 1, 2,  GGML_BF16, 1, 2,  GGML_Q8_0, 32, 34
            dd GGML_IQ4_NL, 32, 18,  GGML_Q4_K, 256, 144,  GGML_Q5_K, 256, 176
            dd GGML_Q6_K, 256, 210,  GGML_IQ4_XS, 256, 136,  -1
section .text

; q4_index(rdi = GGUF base, rsi = table, edx = record keys, rcx = file bytes,
;          r8 = table capacity) -> rax = tensor count, or -1 when the file is not
; GGUF v3, its metadata or tensor infos run past the end, a tensor has a type
; this loader does not read, more than 4 dims or a name over 127 bytes, or its
; data does not lie inside the file. Fills te.bytes.
q4_index:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                          ; [rsp] = this shard's general.alignment kv ptr
    mov     r12, rdi
    mov     r15, rsi
    mov     ebp, edx
    lea     rax, [r12 + rcx]
    mov     [q4_end], rax
    mov     dword [q4_depth], 0
    cmp     rcx, 24
    jb      .bad
    cmp     dword [r12], GGUF_MAGIC
    jne     .bad
    cmp     dword [r12 + 4], 3
    jne     .bad
    mov     r13, [r12 + 8]                  ; tensors
    cmp     r13, r8
    ja      .bad
    mov     r14, [r12 + 16]                 ; key/values
    lea     rbx, [r12 + 24]
    mov     qword [rsp], 0
    mov     qword [q4_align], 32
.kv:
    test    r14, r14
    jz      .tens
    mov     rcx, [q4_end]                   ; key length, key, value type
    sub     rcx, rbx
    cmp     rcx, 12
    jb      .bad
    sub     rcx, 12
    mov     rax, [rbx]
    cmp     rax, rcx
    ja      .bad
    mov     rcx, rax
    lea     rsi, [rbx + 8]
    lea     rbx, [rbx + rcx + 8]
    call    q4_keymatch
    mov     edi, [rbx]
    add     rbx, 4
    cmp     eax, -1
    je      .skipv
    lea     rcx, [rbx - 4]
    cmp     eax, K_ALIGN
    jne     .rec_kv
    mov     [rsp], rcx
.rec_kv:
    test    ebp, ebp
    jz      .skipv
    lea     rdx, [q4_kv]
    mov     [rdx + rax * 8], rcx
.skipv:
    call    q4_skip
    test    eax, eax
    jnz     .bad
    dec     r14
    jmp     .kv
.tens:
    mov     rdx, r13
    mov     rdi, r15
.t:
    test    rdx, rdx
    jz      .layout
    mov     rcx, [q4_end]                   ; name length, name, n_dims
    sub     rcx, rbx
    cmp     rcx, 12
    jb      .bad
    sub     rcx, 12
    mov     rax, [rbx]
    cmp     rax, 127
    ja      .bad
    cmp     rax, rcx
    ja      .bad
    lea     rcx, [rbx + 8]
    mov     [rdi + te.name], rcx
    mov     [rdi + te.nlen], rax
    lea     rbx, [rbx + rax + 8]
    mov     ecx, [rbx]
    test    ecx, ecx
    jz      .bad
    cmp     ecx, 4
    ja      .bad
    mov     [rdi + te.nd], ecx
    add     rbx, 4
    mov     rax, [q4_end]                   ; dims, type, offset
    sub     rax, rbx
    lea     r8, [rcx * 8 + 12]
    cmp     r8, rax
    ja      .bad
    mov     qword [rdi + te.dims], 1
    mov     qword [rdi + te.dims + 8], 1
    mov     qword [rdi + te.dims + 16], 1
    mov     qword [rdi + te.dims + 24], 1
    mov     r9d, 1                          ; elements
    xor     eax, eax
.dim:
    cmp     eax, ecx
    jae     .dims_done
    mov     r8, [rbx + rax * 8]
    test    r8, r8
    jle     .bad
    mov     [rdi + te.dims + rax * 8], r8
    imul    r9, r8
    jo      .bad
    inc     eax
    jmp     .dim
.dims_done:
    lea     rbx, [rbx + rcx * 8]
    mov     eax, [rbx]
    mov     [rdi + te.type], eax
    mov     rax, [rbx + 4]
    mov     [rdi + te.data], rax            ; offset into the data section for now
    add     rbx, 12
    mov     r11d, [rdi + te.type]
    call    q4_typesz
    test    ecx, ecx
    jz      .bad
    push    rdx
    mov     rax, [rdi + te.dims]
    xor     edx, edx
    div     rcx
    test    rdx, rdx                        ; rows are whole blocks
    jnz     .bad_pop
    mov     rax, r9
    xor     edx, edx
    div     rcx
    pop     rdx
    imul    rax, r8
    jo      .bad
    mov     [rdi + te.bytes], rax
    add     rdi, te_size
    dec     rdx
    jmp     .t
.layout:
    mov     rax, [rsp]
    test    rax, rax
    jz      .al
    cmp     dword [rax], 4                  ; u32, a power of two up to 64 KiB
    jne     .bad
    mov     eax, [rax + 4]
    test    eax, eax
    jz      .bad
    lea     ecx, [rax - 1]
    test    eax, ecx
    jnz     .bad
    cmp     eax, 1 << 16
    ja      .bad
    mov     [q4_align], rax
.al:
    mov     rax, rbx
    sub     rax, r12
    mov     rcx, [q4_align]
    lea     rax, [rax + rcx - 1]
    neg     rcx
    and     rax, rcx                        ; data section offset
    mov     r9, [q4_end]
    sub     r9, r12                         ; file bytes
    cmp     rax, r9
    ja      .bad
    sub     r9, rax                         ; data section bytes
    add     rax, r12                        ; data start
    mov     rdx, r13
    mov     rdi, r15
.fix:
    test    rdx, rdx
    jz      .done
    mov     rcx, [rdi + te.data]
    cmp     rcx, r9
    ja      .bad
    mov     r8, r9
    sub     r8, rcx
    cmp     [rdi + te.bytes], r8
    ja      .bad
    add     rcx, rax
    mov     [rdi + te.data], rcx
    add     rdi, te_size
    dec     rdx
    jmp     .fix
.done:
    mov     rax, r13
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.bad_pop:
    pop     rdx
.bad:
    mov     rax, -1
    jmp     .ret

; q4_find(rdi = 0-terminated name, rsi = table, rdx = count) -> rax = entry | 0
q4_find:
    push    rbx
    push    r12
    mov     r12, rdi
    xor     ecx, ecx
.len:
    cmp     byte [r12 + rcx], 0
    je      .scan
    inc     rcx
    jmp     .len
.scan:
    test    rdx, rdx
    jz      .none
    cmp     [rsi + te.nlen], rcx
    jne     .next
    mov     r8, [rsi + te.name]
    xor     eax, eax
.cmp:
    cmp     rax, rcx
    je      .hit
    mov     bl, [r8 + rax]
    cmp     bl, [r12 + rax]
    jne     .next
    inc     rax
    jmp     .cmp
.hit:
    mov     rax, rsi
    pop     r12
    pop     rbx
    ret
.next:
    add     rsi, te_size
    dec     rdx
    jmp     .scan
.none:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; q4_t(edi = layer or -1, rsi = suffix) -> rax = main-file entry; exits on a miss
q4_t:
    push    rbx
    push    rsi
    lea     rbx, [q4_namebuf]
    mov     rdx, rbx
    test    edi, edi
    js      .suffix
    mov     dword [rdx], 'blk.'
    add     rdx, 4
    mov     eax, edi
    cmp     eax, 10
    jb      .one
    xor     ecx, ecx
    push    rdx
    mov     ecx, 10
    xor     edx, edx
    div     ecx
    pop     rcx
    add     al, '0'
    mov     [rcx], al
    lea     rcx, [rcx + 1]
    mov     eax, edx
    mov     rdx, rcx
.one:
    add     al, '0'
    mov     [rdx], al
    mov     byte [rdx + 1], '.'
    add     rdx, 2
.suffix:
    mov     al, [rsi]
    mov     [rdx], al
    inc     rsi
    inc     rdx
    test    al, al
    jnz     .suffix
    mov     rdi, rbx
    lea     rsi, [m_tab1]
    mov     rdx, [m_nt1]
    call    q4_find
    test    rax, rax
    jz      .miss
    pop     rsi
    lea     rcx, [q4_shapes]                ; the dims this model must have
.sh:
    mov     rdx, [rcx]
    test    rdx, rdx
    jz      .miss
    cmp     rdx, rsi
    je      .sh_hit
    add     rcx, 32
    jmp     .sh
.sh_hit:
    mov     rdx, [rcx + 8]
    cmp     [rax + te.dims], rdx
    jne     .miss
    mov     rdx, [rcx + 16]
    cmp     [rax + te.dims + 8], rdx
    jne     .miss
    mov     rdx, [rcx + 24]
    cmp     [rax + te.dims + 16], rdx
    jne     .miss
    cmp     qword [rax + te.dims + 24], 1
    jne     .miss
    pop     rbx
    ret
.miss:
    lea     rdi, [msg_miss]
    call    kfd_eputs
    lea     rdi, [q4_namebuf]
    call    kfd_eputs
    lea     rdi, [msg_nl]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 4
    syscall

; q4_rowbytes(edi = type, rsi = cols) -> rax
q4_rowbytes:
    mov     rax, rsi
    cmp     edi, GGML_F32
    je      .x4
    cmp     edi, GGML_F16
    je      .x2
    cmp     edi, GGML_BF16
    je      .x2
    cmp     edi, GGML_Q8_0
    je      .q8
    cmp     edi, GGML_IQ4_NL
    je      .nl
    shr     rax, 8
    cmp     edi, GGML_Q4_K
    je      .q4
    cmp     edi, GGML_Q5_K
    je      .q5
    cmp     edi, GGML_Q6_K
    je      .q6
    imul    rax, rax, 136                   ; IQ4_XS
    ret
.q4:
    imul    rax, rax, 144
    ret
.q5:
    imul    rax, rax, 176
    ret
.q6:
    imul    rax, rax, 210
    ret
.x4:
    shl     rax, 2
    ret
.x2:
    add     rax, rax
    ret
.q8:
    shr     rax, 5
    imul    rax, rax, 34
    ret
.nl:
    shr     rax, 5
    imul    rax, rax, 18
    ret

; q4_mkgt(rdi = entry, rsi = first row, rdx = rows, rcx = gt) : a row-range view
q4_mkgt:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rcx
    mov     [r13 + gt.rows], rdx
    mov     rax, [rbx + te.dims]
    mov     [r13 + gt.cols], rax
    mov     eax, [rbx + te.type]
    mov     [r13 + gt.type], eax
    mov     dword [r13 + gt.rank], 2
    mov     edi, eax
    mov     rsi, [rbx + te.dims]
    call    q4_rowbytes
    mov     [r13 + gt.src_stride], rax
    imul    rax, r12
    add     rax, [rbx + te.data]
    mov     [r13 + gt.src], rax
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------- uploads ---
; vbytes(rdi = bytes, esi = KA flags) -> rax = VA (exits on failure)
vbytes:
    add     rdi, 4095
    and     rdi, -4096
    add     [m_wbytes], rdi
%ifdef Q4VMAP
    push    rdi
    push    rsi
    shr     rdi, 10
    call    kfd_eputu                        ; KiB
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [rsp + 16]                 ; caller
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
    pop     rsi
    pop     rdi
%endif
    call    kfd_alloc
    test    rax, rax
    js      .fail
    ret
.fail:
    lea     rdi, [msg_novram]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 5
    syscall

; q4_chk_kq(rdi = entry): require a type kq_dequant_row / upload_mat implements
q4_chk_kq:
    mov     eax, [rdi + te.type]
    cmp     eax, GGML_Q8_0
    je      .ok
    cmp     eax, GGML_Q4_K
    je      .ok
    cmp     eax, GGML_Q5_K
    je      .ok
    cmp     eax, GGML_Q6_K
    je      .ok
    cmp     eax, GGML_IQ4_XS
    je      .ok
    jmp     q4_badt
.ok:
    ret

; q8_bytes(rsi = N, rdx = K) -> rax = Q8_0-SoA bytes;  kq bytes via the type, or -1
q4_matbytes:                                ; edi = type, rsi = N, rdx = K
    mov     rax, rsi
    imul    rax, rdx
    cmp     edi, GGML_Q8_0
    je      .q8
    cmp     edi, GGML_Q5_K
    je      .q5
    cmp     edi, GGML_Q6_K
    je      .q6
    mov     rax, -1
    ret
.q8:
    mov     rcx, rax
    shr     rcx, 4
    add     rax, rcx
    ret
.q5:
    imul    rax, rax, 45
    shr     rax, 6
    ret
.q6:
    imul    rax, rax, 105
    shr     rax, 7
    ret

; up_q(rdi = entry) -> rax = VRAM VA of the whole matrix in the kernel layout
up_q:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     edi, [rbx + te.type]
    mov     rsi, [rbx + te.dims + 8]
    mov     rdx, [rbx + te.dims]
    call    q4_matbytes
    test    rax, rax
    js      .fail
    mov     rdi, rax
    add     rdi, 1024
    mov     esi, KA_VRAM
    call    vbytes
    mov     r12, rax
    mov     rdi, rbx
    xor     esi, esi
    mov     rdx, [rbx + te.dims + 8]
    lea     rcx, [q4_gt]
    call    q4_mkgt
    mov     rdi, r12
    mov     rsi, [rbx + te.dims + 8]
    xor     edx, edx
    lea     rcx, [q4_gt]
    call    upload_mat
    test    rax, rax
    js      .fail
    mov     rax, r12
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rdi, rbx
    jmp     q4_badt

; q4_badt(rdi = entry): report and exit
q4_badt:
    push    rdi
    lea     rdi, [msg_miss]
    call    kfd_eputs
    pop     rdi
    mov     rsi, [rdi + te.name]
    mov     rcx, [rdi + te.nlen]
    lea     rdi, [q4_namebuf]
    rep     movsb
    mov     byte [rdi], 0
    lea     rdi, [q4_namebuf]
    call    kfd_eputs
    lea     rdi, [msg_nl]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 6
    syscall

; cm_collapse(rdi = gate, up, down pointers in the GGUF mapping): ask for the
; page cache under them as 2 MiB folios mapped by PMDs (MADV_COLLAPSE, ext4
; large folios). The CPU then reads ~25 GB/s instead of ~17.5 GB/s through 4 KiB
; pages, and the folios stay in the page cache for the next run. A failure only
; costs that speed.
cm_collapse:
    push    rbx
    push    r12
    mov     rbx, rdi
    xor     r12d, r12d
.t:
    mov     rdi, [rbx + r12 * 8]
    mov     rsi, 256 * 512 * 1088
    cmp     r12d, 2
    jne     .sz
    mov     rsi, 256 * 2048 * 288
.sz:
    add     rsi, rdi
    add     rdi, (2 << 20) - 1
    and     rdi, -(2 << 20)
    and     rsi, -(2 << 20)
    sub     rsi, rdi
    jbe     .next
    push    rdi
    push    rsi
    mov     eax, SYS_madvise
    mov     edx, 14                         ; MADV_HUGEPAGE
    syscall
    pop     rsi
    pop     rdi
    mov     eax, SYS_madvise
    mov     edx, 25                         ; MADV_COLLAPSE
    syscall
    test    rax, rax
    jns     .next
    cmp     qword [ca_err], 0
    jne     .next
    mov     [ca_err], rax
    neg     rax
    mov     rdi, rax
    push    rdi
    lea     rdi, [msg_caerr]
    call    kfd_eputs
    pop     rdi
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
.next:
    inc     r12d
    cmp     r12d, 3
    jb      .t
    pop     r12
    pop     rbx
    ret

; up_raw(rdi = dst VA, rsi = host source, edx = bytes, a multiple of 1024): a plain copy
up_raw:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     rbx, rsi
    mov     r13d, edx
.chunk:
    test    r13, r13
    jz      .done
    mov     r14, STAGE_HALF
    cmp     r14, r13
    cmova   r14, r13
    mov     rdi, [m_stage]
    mov     rsi, rbx
    mov     rcx, r14
    rep movsb
    sfence
    mov     rdi, r12
    xor     esi, esi
    mov     rdx, r14
    call    stage_copy
    test    rax, rax
    js      .fail
    add     r12, r14
    add     rbx, r14
    sub     r13, r14
    jmp     .chunk
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     eax, SYS_exit_group
    mov     edi, 7
    syscall

; up_cat(rdi = dst, rsi = N total, rdx = first row, rcx = entry): whole tensor into rows of dst
up_cat:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, rcx
    mov     rdi, rbx
    call    q4_chk_kq
    mov     rdi, rbx
    xor     esi, esi
    mov     rdx, [rbx + te.dims + 8]
    lea     rcx, [q4_gt]
    call    q4_mkgt
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    lea     rcx, [q4_gt]
    call    upload_mat
    test    rax, rax
    js      .fail
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rdi, rbx
    jmp     q4_badt

; cvt_rows_f32(rdi = entry, rsi = first element, rdx = count, rcx = out f32): F32/F16/BF16
cvt_f32:
    mov     eax, [rdi + te.type]
    mov     r8, [rdi + te.data]
    cmp     eax, GGML_F32
    je      .f32
    cmp     eax, GGML_F16
    je      .f16
    cmp     eax, GGML_BF16
    jne     q4_badt
.bf16:
    test    rdx, rdx
    jz      .ret
    movzx   eax, word [r8 + rsi * 2]
    shl     eax, 16
    mov     [rcx], eax
    add     rcx, 4
    inc     rsi
    dec     rdx
    jmp     .bf16
.f16:
    test    rdx, rdx
    jz      .ret
    movzx   eax, word [r8 + rsi * 2]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmovss  [rcx], xmm0
    add     rcx, 4
    inc     rsi
    dec     rdx
    jmp     .f16
.f32:
    test    rdx, rdx
    jz      .ret
    mov     eax, [r8 + rsi * 4]
    mov     [rcx], eax
    add     rcx, 4
    inc     rsi
    dec     rdx
    jmp     .f32
.ret:
    ret

; up_f32(rdi = dst, rsi = entry, rdx = elements, rcx = first source element):
; F32/F16/BF16 source as f32 at dst (dst sized to a 1 KiB multiple)
up_f32:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     rbx, rsi
    mov     r13, rdx
    mov     r14, rcx
.chunk:
    test    r13, r13
    jz      .done
    mov     r15, STAGE_HALF / 4
    cmp     r15, r13
    cmova   r15, r13
    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, r15
    mov     rcx, [m_stage]
    call    cvt_f32
    sfence
    mov     rdi, r12
    xor     esi, esi
    lea     rdx, [r15 * 4 + 1023]
    and     rdx, -1024
    call    stage_copy
    test    rax, rax
    js      .fail
    lea     r12, [r12 + r15 * 4]
    add     r14, r15
    sub     r13, r15
    jmp     .chunk
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rdi, rbx
    jmp     q4_badt

; up_f32_as_f16(rdi = VRAM dst, rsi = GGML_F32 entry, rdx = elements (mult of 8))
up_f32_as_f16:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     rbx, rsi                        ; te* (for q4_badt on error)
    cmp     dword [rbx + te.type], GGML_F32
    jne     .fail
    mov     r13, rdx
    xor     r14d, r14d
.chunk:
    test    r13, r13
    jz      .done
    mov     r15, STAGE_HALF / 2
    cmp     r15, r13
    cmova   r15, r13
    mov     rdi, [m_stage]
    mov     rsi, [rbx + te.data]
    lea     rsi, [rsi + r14 * 4]
    xor     ecx, ecx
.cv:
    vmovups ymm0, [rsi + rcx * 4]
    vcvtps2ph [rdi + rcx * 2], ymm0, 0
    add     rcx, 8
    cmp     rcx, r15
    jb      .cv
    vzeroupper
    sfence
    mov     rdi, r12
    xor     esi, esi
    lea     rdx, [r15 * 2 + 1023]
    and     rdx, -1024
    call    stage_copy
    test    rax, rax
    js      .fail
    lea     r12, [r12 + r15 * 2]
    add     r14, r15
    sub     r13, r15
    jmp     .chunk
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rdi, rbx
    jmp     q4_badt

; new_f32(rdi = entry, rsi = elements) -> rax = VRAM copy as f32
new_f32:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    lea     rdi, [r12 * 4 + 1024]
    mov     esi, KA_VRAM
    call    vbytes
    mov     r13, rax
    mov     rdi, rax
    mov     rsi, rbx
    mov     rdx, r12
    xor     ecx, ecx
    call    up_f32
    mov     rax, r13
    pop     r13
    pop     r12
    pop     rbx
    ret

; new_q6r(rdi = entry: Q6_K, 256 columns) -> rax = VRAM rows of 224 bytes (the
; 210-byte block, zero padded, so hcup's scalar loads of scales and d are aligned)
new_q6r:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    cmp     dword [rbx + te.type], GGML_Q6_K
    jne     .bad
    cmp     qword [rbx + te.dims], 256
    jne     .bad
    mov     r12, [rbx + te.dims + 8]        ; rows
    imul    rdi, r12, 224
    add     rdi, 1024
    mov     esi, KA_VRAM
    call    vbytes
    mov     r13, rax                        ; dst
    push    rax
    mov     r14, [rbx + te.data]            ; source rows
    xor     r15d, r15d                      ; row
.chunk:
    cmp     r15, r12
    jae     .done
    mov     rdi, [m_stage]
    mov     rdx, r12
    sub     rdx, r15
    mov     rax, STAGE_HALF / 224
    cmp     rdx, rax
    cmova   rdx, rax
    and     rdx, -32                        ; whole KiB of staging per 32 rows
    jnz     .rows
    mov     rdx, r12
    sub     rdx, r15
.rows:
    push    rdx
    mov     rcx, rdx
.row:
    push    rcx
    mov     rsi, r14
    mov     ecx, 210
    rep movsb
    xor     eax, eax
    mov     ecx, 14
    rep stosb
    add     r14, 210
    pop     rcx
    dec     rcx
    jnz     .row
    sfence
    mov     rdx, [rsp]
    imul    rdx, rdx, 224
    add     rdx, 1023
    and     rdx, -1024
    mov     rdi, r13
    xor     esi, esi
    call    stage_copy
    test    rax, rax
    js      .bad
    pop     rdx
    add     r15, rdx
    imul    rdx, rdx, 224
    add     r13, rdx
    jmp     .chunk
.done:
    pop     rax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.bad:
    mov     rdi, rbx
    jmp     q4_badt

; new_f16(rdi = entry) -> rax = VRAM [rows][cols] f16 of a quantized matrix
new_f16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    call    q4_chk_kq
    mov     rbp, [rbx + te.dims]            ; cols
    mov     r12, [rbx + te.dims + 8]        ; rows
    mov     rdi, rbp
    imul    rdi, r12
    lea     rdi, [rdi * 2 + 1024]
    mov     esi, KA_VRAM
    call    vbytes
    mov     r13, rax                        ; dst
    push    rax
    mov     edi, [rbx + te.type]
    mov     rsi, rbp
    call    q4_rowbytes
    mov     r15, rax                        ; source row bytes
    xor     r14d, r14d                      ; row
.chunk:
    cmp     r14, r12
    jae     .done
    mov     rdi, [m_stage]                  ; fill staging with whole rows
    xor     ecx, ecx                        ; rows in chunk
.row:
    mov     rax, rcx
    inc     rax
    imul    rax, rbp
    add     rax, rax
    cmp     rax, STAGE_HALF
    ja      .flush
    lea     rax, [r14 + rcx]
    cmp     rax, r12
    jae     .flush
    push    rcx
    push    rdi
    mov     rsi, rax
    imul    rsi, r15
    add     rsi, [rbx + te.data]
    lea     rdx, [q4_rowf]
    mov     edi, [rbx + te.type]
    mov     rcx, rbp
    call    kq_dequant_row
    pop     rdi
    pop     rcx
    test    rax, rax
    js      .fail
    xor     eax, eax
.cv:
    vmovups ymm0, [q4_rowf + rax * 4]
    vcvtps2ph [rdi + rax * 2], ymm0, 0
    add     rax, 8
    cmp     rax, rbp
    jb      .cv
    lea     rdi, [rdi + rbp * 2]
    inc     rcx
    jmp     .row
.flush:
    push    rcx
    sfence
    mov     rdi, r13
    xor     esi, esi
    mov     rdx, rcx
    imul    rdx, rbp
    add     rdx, rdx
    add     rdx, 1023
    and     rdx, -1024
    call    stage_copy
    pop     rcx
    test    rax, rax
    js      .fail
    mov     rax, rcx
    imul    rax, rbp
    lea     r13, [r13 + rax * 2]
    add     r14, rcx
    jmp     .chunk
.done:
    vzeroupper
    pop     rax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.fail:
    mov     rdi, rbx
    jmp     q4_badt

; ---------------------------------------------------------------- packets ---
; pk_ew(edi = mode, rsi = a, rdx = b, rcx = c, r8 = out, r9d = n, xmm0 = s); d/pos from ew_d/ew_pos
pk_ew:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    vmovss  [rsp], xmm0
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    mov     ebp, r9d
    KD      rdi, q4ew
    lea     esi, [rbp + 255]
    and     esi, -256
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     [rax + 0], r12
    mov     [rax + 8], r13
    mov     [rax + 16], r14
    mov     [rax + 24], r15
    mov     [rax + 32], ebp
    mov     [rax + 36], ebx
    mov     ecx, [rsp]
    mov     [rax + 40], ecx
    mov     rcx, [ew_d]
    mov     [rax + 48], rcx
    mov     rcx, [ew_pos]
    mov     [rax + 56], rcx
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pk_rms(rdi = x, rsi = w, rdx = out, ecx = rows, r8d = n, r9d = w stride); z = [rms_z]
pk_rms:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    mov     r15d, r8d
    mov     ebp, r9d
    mov     qword [hcc_fold], 0
    cmp     qword [hcc_pend], 0
    je      .nofold
    cmp     qword [rms_z], 0
    jne     .nofold
    ACTP    rcx, A_RES
    cmp     rbx, rcx
    jne     .nofold
    cmp     r15d, Q_D
    jne     .nofold
    mov     qword [hcc_pend], 0             ; this RMSNorm folds the pending combine in
    mov     qword [hcc_fold], 1
.nofold:
    KD      rdi, rmsrows
    mov     esi, r14d
    shl     esi, 7
    mov     edx, 128
    mov     ecx, 16
    call    pk_add
    mov     [rax + 0], rbx
    mov     [rax + 8], r12
    mov     [rax + 16], r13
    mov     rcx, [rms_z]
    mov     [rax + 24], rcx
    mov     [rax + 32], r15d
    mov     ecx, [q4_eps]
    mov     [rax + 36], ecx
    mov     [rax + 40], r15d
    mov     [rax + 44], ebp
    mov     [rax + 48], r15d
    mov     [rax + 52], r15d
    xor     ecx, ecx
    cmp     qword [rms_z], 0
    setne   cl
    mov     [rax + 56], ecx
    cmp     qword [hcc_fold], 0
    je      .r
    mov     dword [rax + 56], 2
    ACTP    rcx, A_OUT
    mov     [rax + 24], rcx
    ACTP    rcx, A_LI + 1024
    mov     [rax + 48], rcx
    mov     ecx, [f_quarter]
    mov     [rax + 60], ecx
.r:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pk_gemv(edi = type, rsi = W, rdx = N, rcx = K, r8 = x, r9 = y)
pk_gemv:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    mov     rbp, r9
    cmp     qword [pf_collect], 0
    je      .direct
    call    pf_marker
    test    eax, eax
    jnz     .out
.direct:
    cmp     ebx, GGML_F32
    je      .dense
    cmp     ebx, GGML_F16
    je      .dense
    cmp     ebx, GGML_BF16
    je      .dense
    KD      rdi, gemv_q8
    cmp     ebx, GGML_Q5_K
    jne     .n5
    KD      rdi, gemv_q5k
.n5:
    cmp     ebx, GGML_Q6_K
    jne     .n6
    KD      rdi, gemv_q6k
.n6:
    ; Q8_0: split K over 1 << r11 waves while the grid is small (gemv_q8 +0x2c)
    xor     r11d, r11d
    xor     ecx, ecx
    cmp     ebx, GGML_Q8_0
    jne     .ks_done
    mov     ecx, 128                        ; LDS for the split sums
    mov     r8d, r14d
    shr     r8d, 10                         ; 1024-column steps
.ks:
    cmp     r11d, 3
    jae     .ks_done
    lea     r9d, [r11 + 1]
    mov     r10d, 1
    shlx    r10d, r10d, r9d
    dec     r10d
    test    r8d, r10d                       ; steps must divide by 2 << r11
    jnz     .ks_done
    mov     r10d, r13d
    shr     r10d, 2
    shlx    r10d, r10d, r11d
    cmp     r10d, 512                       ; enough waves already (avoids LDS split on L_OUT)
    jae     .ks_done
    inc     r11d
    jmp     .ks
.ks_done:
    mov     esi, r13d
    shl     esi, 3
    shlx    esi, esi, r11d
    mov     edx, 256
    call    pk_add
    mov     ecx, [gemv_acc]
    mov     [rax + 40], ecx
    mov     [rax + 44], r11d
    mov     [rax + 0], r12
    mov     [rax + 16], r15
    mov     [rax + 24], rbp
    mov     [rax + 36], r14d
    mov     ecx, r14d
    shr     ecx, 10
    mov     [rax + 32], ecx
    mov     r9, r13
    imul    r9, r14                         ; N*K
    cmp     ebx, GGML_Q8_0
    jne     .k
    lea     r8, [r12 + r9]
    mov     [rax + 8], r8
    jmp     .out
.k:
    mov     r10, r9
    shr     r10, 1
    lea     r8, [r12 + r10]
    mov     [rax + 8], r8                   ; QH / region 2
    cmp     ebx, GGML_Q5_K
    jne     .q6
    mov     r10, r9
    shr     r10, 3
    add     r8, r10
    mov     [rax + 48], r8                  ; S
    mov     r10, r9
    shr     r10, 4
    add     r8, r10
    mov     [rax + 56], r8                  ; D
    jmp     .out
.q6:
    mov     r10, r9
    shr     r10, 2
    add     r8, r10
    mov     [rax + 48], r8                  ; SC
    mov     r10, r9
    shr     r10, 4
    add     r8, r10
    mov     [rax + 56], r8                  ; D
    jmp     .out
.dense:
    KD      rdi, gemv_f32
    cmp     ebx, GGML_F16
    jne     .d16
    KD      rdi, gemv_f16
.d16:
    cmp     ebx, GGML_BF16
    jne     .d32
    KD      rdi, gemv_bf16
.d32:
    lea     esi, [r13 + 7]
    shr     esi, 3
    shl     esi, 8
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     [rax + 0], r12
    mov     [rax + 8], r15
    mov     [rax + 16], rbp
    mov     [rax + 24], r13d
    mov     [rax + 28], r14d
.out:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pf_marker(ebx = type, r12 = W, r13 = N, r14 = K, r15 = x, rbp = y) -> eax = 1 when
; the GEMV was recorded as a marker of the staged token (to be run for the whole
; sub-batch by a multi-token kernel), 0 when it must be baked as it is.
pf_marker:
    xor     eax, eax
    cmp     ebx, GGML_Q8_0
    je      .t
    cmp     ebx, GGML_Q5_K
    je      .t
    cmp     ebx, GGML_F32
    je      .d
    cmp     ebx, GGML_F16
    je      .d
    cmp     ebx, GGML_BF16
    jne     .r
.d:
    test    r14d, 255
    jnz     .r
    jmp     .p
.t:
    cmp     ebx, GGML_Q8_0
    jne     .t1024
    cmp     r14d, 512
    je      .tn
.t1024:
    test    r14d, 1023
    jnz     .r
.tn:
    test    r13d, 3
    jnz     .r
.p:
    mov     rdi, r15
    call    pf_tier
    test    eax, eax
    jz      .r
    mov     rdi, rbp
    call    pf_tier
    test    eax, eax
    jz      .r
    mov     [pf_p2], rbp
    jmp     pf_mkrec
.r:
    ret

; pf_mark_hcup(rdi = U, rsi = li, rdx = xn, rcx = out) -> eax = 1 when recorded
pf_mark_hcup:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     ebx, PF_HCUP
    mov     r12, rdi
    mov     r13d, Q_D
    mov     r14d, 256
    mov     r15, rsi
    mov     rbp, rdx
    mov     [pf_p2], rcx
    xor     eax, eax
    mov     rdi, rsi
    call    pf_tier
    test    eax, eax
    jz      .o
    mov     rdi, rbp
    call    pf_tier
    test    eax, eax
    jz      .o
    mov     rdi, [pf_p2]
    call    pf_tier
    test    eax, eax
    jz      .o
    call    pf_mkrec
.o:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pf_mkrec(ebx = type, r12 = W, r13 = N, r14 = K, r15 / rbp / [pf_p2] = pointers)
; -> eax = 1: the marker of the staged token [pf_j]
pf_mkrec:
    mov     rcx, [pf_j]
    mov     rax, [m_npk]
    cmp     rax, [pf_mknpk]
    je      .same                           ; right after another marker: same boundary
    mov     edx, [pf_nseg + rcx * 4]        ; close segment nseg - 1, open nseg
    cmp     edx, PF_MAXSEG
    jae     .over
    imul    r8, rcx, (PF_MAXSEG + 1) * 8
    lea     r9, [pf_seg]
    add     r8, r9
    mov     [r8 + rdx * 8], rax
    inc     dword [pf_nseg + rcx * 4]
.same:
    mov     [pf_mknpk], rax
    mov     edx, [pf_nmk + rcx * 4]
    cmp     edx, PF_MAXMK
    jae     .over
    inc     dword [pf_nmk + rcx * 4]
    imul    r8, rcx, PF_MAXMK * 64
    shl     edx, 6
    add     r8, rdx
    lea     r9, [pf_mk]
    add     r8, r9
    mov     [r8 + 0], ebx
    mov     [r8 + 4], r13d
    mov     [r8 + 8], r14d
    mov     edx, [pf_nseg + rcx * 4]
    dec     edx
    mov     [r8 + 12], edx                  ; boundary: before segment edx
    mov     [r8 + 16], r12
    mov     [r8 + 24], r15
    mov     [r8 + 32], rbp
    mov     rax, [pf_p2]
    mov     [r8 + 40], rax
    mov     eax, 1
    ret
.over:
    lea     rdi, [msg_pfover]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 6
    syscall

; pf_tier(rdi = VA) -> eax = 1 when inside the token's own or work block
pf_tier:
    mov     rax, rdi
    sub     rax, [m_slot]
    cmp     rax, PT_BYTES
    jb      .y
    mov     rax, rdi
    sub     rax, [m_wslot]
    sub     rax, PT_BYTES
    cmp     rax, WK_BYTES
    jb      .y
    xor     eax, eax
    ret
.y:
    mov     eax, 1
    ret

; pk_hcmix(rdi = norm w, rsi = down|inject (Q8_0, N rows), rdx = up f16, ecx = N)
; res -> A_X (mixed), A_LI (lo | inject, raw)
pk_hcmix:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    ACTP    rdi, A_RES
    mov     rsi, rbx
    ACTP    rdx, A_XN
    mov     ecx, 4
    mov     r8d, Q_D
    mov     r9d, Q_D
    call    pk_rms
    mov     edi, GGML_Q8_0
    mov     rsi, r12
    mov     edx, r14d
    mov     ecx, Q_HCD
    ACTP    r8, A_XN
    ACTP    r9, A_LI
    call    pk_gemv
    mov     edi, EW_SILU
    ACTP    rsi, A_LI
    xor     edx, edx
    xor     ecx, ecx
    ACTP    r8, A_LO
    mov     r9d, 256
    vmovss  xmm0, [f_quarter]
    call    pk_ew
    mov     edi, GGML_F16
    mov     rsi, r13
    mov     edx, Q_HCD
    mov     ecx, 256
    ACTP    r8, A_LO
    ACTP    r9, A_GATE
    call    pk_gemv
    mov     edi, EW_HCMIX
    ACTP    rsi, A_XN
    ACTP    rdx, A_GATE
    xor     ecx, ecx
    ACTP    r8, A_X
    mov     r9d, Q_D
    vmovss  xmm0, [f_quarter]
    call    pk_ew
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pk_hcmix6(rdi = norm w, rsi = down|inject (Q8_0, N rows), rdx = up (Q6_K rows of
; 224 bytes: new_q6r), ecx = N): as pk_hcmix, with SiLU, up and mix in one hcup.
pk_hcmix6:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    ACTP    rdi, A_RES
    mov     rsi, rbx
    ACTP    rdx, A_XN
    mov     ecx, 4
    mov     r8d, Q_D
    mov     r9d, Q_D
    call    pk_rms
    mov     edi, GGML_Q8_0
    mov     rsi, r12
    mov     edx, r14d
    mov     ecx, Q_HCD
    ACTP    r8, A_XN
    ACTP    r9, A_LI
    call    pk_gemv
    cmp     qword [pf_collect], 0
    je      .hdirect
    mov     rdi, r13
    ACTP    rsi, A_LI
    ACTP    rdx, A_XN
    ACTP    rcx, A_X
    call    pf_mark_hcup
    test    eax, eax
    jnz     .hdone
.hdirect:
    KD      rdi, hcup
    mov     esi, Q_D * 32
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     [rax + 0], r13
    ACTP    rcx, A_LI
    mov     [rax + 8], rcx
    ACTP    rcx, A_XN
    mov     [rax + 16], rcx
    ACTP    rcx, A_X
    mov     [rax + 24], rcx
    mov     ecx, [f_quarter]
    mov     [rax + 32], ecx
    mov     [rax + 36], ecx
.hdone:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pk_hccomb(): res += 2 sigmoid(inject / 4) * A_OUT
pk_hccomb:
    cmp     qword [pf_mode], 0
    jne     pk_hccomb_now
    mov     qword [hcc_pend], 1             ; decode: the next RMSNorm of A_RES does it
    ret
pk_hccomb_now:
    mov     edi, EW_HCCOMB
    ACTP    rsi, A_OUT
    xor     edx, edx
    ACTP    rcx, A_LI + 1024
    ACTP    r8, A_RES
    mov     r9d, Q_D
    vmovss  xmm0, [f_quarter]
    jmp     pk_ew

; ------------------------------------------------------------- PLE (CPU) ---
; ple_addrs(edi = token, esi = pos): compute the 16 n-gram PLE row pointers into
; ple_ptrs[] and submit async MADV_WILLNEED readahead for all 16 pages in parallel.
ple_addrs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 40
    mov     rax, [m_hist]
    mov     [rax + rsi * 4], edi
    ; ctx[0] = token, ctx[1], ctx[2] = predecessors (EOS once cut)
    mov     [rsp + 0], rdi
    mov     rbx, [q4_pleeos]
    xor     ebp, ebp                        ; cut
    mov     ecx, 1
.ctx:
    cmp     ecx, 3
    jae     .ctx_done
    mov     r8, rbx
    test    ebp, ebp
    jnz     .put
    mov     eax, esi
    sub     eax, ecx
    js      .cut
    mov     rdx, [m_hist]
    mov     r8d, [rdx + rax * 4]
    cmp     r8, rbx
    jne     .put
.cut:
    mov     ebp, 1
    mov     r8, rbx
.put:
    mov     [rsp + rcx * 8], r8
    inc     ecx
    jmp     .ctx
.ctx_done:
    ; bigram hash -> heads 0..7, trigram -> 8..15
    mov     rax, [rsp + 0]
    imul    rax, [q4_mult]
    mov     rdx, [rsp + 8]
    imul    rdx, [q4_mult + 8]
    xor     rax, rdx
    mov     [rsp + 24], rax
    mov     rdx, [rsp + 16]
    imul    rdx, [q4_mult + 16]
    xor     rax, rdx
    mov     [rsp + 32], rax
    mov     rax, [m_pltab]
    mov     r14, [rax + te.data]
    lea     r12, [ple_ptrs]
    xor     r13d, r13d                      ; head
.head:
    cmp     r13d, 16
    jae     .done
    mov     rax, [rsp + 24]
    cmp     r13d, 8
    jb      .h2
    mov     rax, [rsp + 32]
.h2:
    xor     edx, edx
    lea     rcx, [q4_voc]
    div     qword [rcx + r13 * 8]
    lea     rcx, [q4_off]
    add     rdx, [rcx + r13 * 8]            ; table row
    imul    rdx, rdx, 72                    ; 4 IQ4_NL blocks of 18 bytes
    add     rdx, r14
    mov     [r12 + r13 * 8], rdx
    ; non-blocking async readahead (MADV_WILLNEED = 3)
    mov     rdi, rdx
    and     rdi, -4096
    lea     rsi, [rdx + 71]
    and     rsi, -4096
    sub     rsi, rdi
    add     rsi, 4096
    mov     edx, 3
    mov     eax, SYS_madvise
    syscall
    inc     r13d
    jmp     .head
.done:
    add     rsp, 40
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ple_worker(edi = tid): steal heads from ple_nx, dequantize 4 IQ4_NL blocks -> cached ple_buf
ple_worker:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r13, [ple_ptrs]
    lea     rbx, [ple_buf]
.next:
    mov     eax, 1
    lock xadd [ple_nx], eax
    cmp     eax, 16
    jae     .done
    mov     r14, [r13 + rax * 8]
    shl     rax, 9                          ; head * 128 * 4
    lea     r12, [rbx + rax]
    mov     r15d, 4
.blk:
    movzx   eax, word [r14]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0                    ; d
    xor     ecx, ecx
.v:
    movzx   eax, byte [r14 + 2 + rcx]
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    lea     r8, [kvalues_nl]
    movsx   eax, byte [r8 + rax]
    movsx   edx, byte [r8 + rdx]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm0
    vmovss  [r12 + rcx * 4], xmm1
    vcvtsi2ss xmm1, xmm1, edx
    vmulss  xmm1, xmm1, xmm0
    vmovss  [r12 + rcx * 4 + 64], xmm1
    inc     ecx
    cmp     ecx, 16
    jb      .v
    add     r14, 18
    add     r12, 128
    dec     r15d
    jnz     .blk
    jmp     .next
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ple_finish(): parallel dequant of all 16 PLE heads into ple_buf, then sequential WC store to ple_dst
ple_finish:
    mov     dword [ple_nx], 0
    lea     rdi, [ple_worker]
    call    cm_run_parallel
    lea     rsi, [ple_buf]
    mov     rdi, [ple_dst]
    xor     ecx, ecx
.cp:
    vmovaps ymm0, [rsi + rcx]
    vmovaps ymm1, [rsi + rcx + 32]
    vmovups [rdi + rcx], ymm0
    vmovups [rdi + rcx + 32], ymm1
    add     ecx, 64
    cmp     ecx, Q_D * 4
    jb      .cp
    vzeroupper
    sfence
    mov     qword [ple_pend], 0
    ret

; q4_arr(ecx = key, rdi = dst qwords, edx = max count) -> eax = count | -1
q4_arr:
    mov     rax, [q4_kv + rcx * 8]
    test    rax, rax
    jz      .bad
    cmp     dword [rax], 9
    jne     .bad
    mov     r8d, [rax + 4]                  ; element type: u32/i32 or u64/i64
    cmp     r8d, 4
    je      .ty
    cmp     r8d, 5
    je      .ty
    cmp     r8d, 10
    je      .ty
    cmp     r8d, 11
    jne     .bad
.ty:
    mov     r9, [rax + 8]                   ; count
    cmp     r9, rdx
    ja      .bad
    lea     r10, [rax + 16]
    xor     ecx, ecx
.el:
    cmp     rcx, r9
    jae     .ok
    cmp     r8d, 10
    jae     .w8
.w4:
    mov     eax, [r10 + rcx * 4]
    jmp     .st
.w8:
    mov     rax, [r10 + rcx * 8]
.st:
    mov     [rdi + rcx * 8], rax
    inc     rcx
    jmp     .el
.ok:
    mov     eax, r9d
    ret
.bad:
    mov     eax, -1
    ret

; ------------------------------------------------------------- model init ---
; gpu_model_init(rdi = path, rsi = max_seq override (0 = default), edx = gpu index)
gpu_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 200
    mov     [rsp + 144], rsi
    mov     [rsp + 152], rdx
    mov     [rsp + 160], rdi
    lea     rbx, [g_ctx]
    call    cm_check_isa
    test    eax, eax
    mov     eax, -38
    js      .fail
    mov     eax, -20
    cmp     dword [sample_temp], 0
    jne     .fail

    ; ---- main file
    call    sys_openat_ro
    mov     r12, rax
    mov     eax, -21
    test    r12, r12
    js      .fail
    mov     rdi, r12
    mov     rsi, rsp
    call    sys_fstat
    mov     r13, [rsp + STAT_ST_SIZE]
    mov     rdi, r13
    mov     rsi, r12
    call    sys_mmap_file
    mov     r14, rax
    mov     rdi, r12
    call    sys_close
    mov     eax, -22
    test    r14, r14
    js      .fail
    mov     [rbx + CTX_MMAP_BASE], r14
    mov     [rbx + CTX_MMAP_SIZE], r13
    mov     [m_base1], r14
    mov     eax, -23
    cmp     dword [r14], GGUF_MAGIC
    jne     .fail
    mov     rdi, r14
    mov     rsi, r13
    call    gg_parse                        ; tokenizer + global keys
    test    eax, eax
    mov     eax, -24
    jnz     .fail
    mov     rdi, [m_base1]
    lea     rsi, [m_tab1]
    mov     edx, 1
    mov     rcx, [rbx + CTX_MMAP_SIZE]
    mov     r8d, MAX_TENSORS
    call    q4_index
    test    rax, rax
    mov     ecx, -24
    js      .fail_badgguf
    mov     [m_nt1], rax

    ; ---- hyperparameters
    mov     eax, -25
    mov     rcx, [q4_kv + K_EPS * 8]
    test    rcx, rcx
    jz      .fail
    cmp     dword [rcx], 6                  ; f32
    jne     .fail
    mov     ecx, [rcx + 4]
    mov     [q4_eps], ecx
    mov     [rbx + CTX_RMS_EPS], ecx
    mov     rcx, [q4_kv + K_THETA * 8]
    test    rcx, rcx
    jz      .fail
    cmp     dword [rcx], 6                  ; f32
    jne     .fail
    mov     ecx, [rcx + 4]
    mov     [q4_theta], ecx
    mov     [rbx + CTX_ROPE_THETA], ecx
    mov     rcx, [q4_kv + K_EOS * 8]
    test    rcx, rcx
    jz      .fail
    cmp     dword [rcx], 4                  ; u32
    jne     .fail
    mov     ecx, [rcx + 4]
    mov     [q4_pleeos], rcx
    mov     ecx, K_RECR
    lea     rdi, [rsp + 0]                  ; 41 flags as qwords would not fit: read in parts
    mov     rax, [q4_kv + K_RECR * 8]
    test    rax, rax
    jz      .fail
    cmp     dword [rax], 9                  ; array of bool, one per layer
    jne     .fail
    cmp     dword [rax + 4], 7
    jne     .fail
    cmp     qword [rax + 8], Q_NL
    jb      .fail
    xor     ecx, ecx
.recr:
    mov     dl, [rax + 16 + rcx]
    mov     [q4_recr + rcx], dl
    inc     ecx
    cmp     ecx, Q_NL
    jb      .recr
    mov     ecx, K_MULT
    lea     rdi, [q4_mult]
    mov     edx, 3
    call    q4_arr
    cmp     eax, 3
    mov     eax, -25
    jne     .fail
    mov     ecx, K_OFF
    lea     rdi, [q4_off]
    mov     edx, 16
    call    q4_arr
    cmp     eax, 16
    mov     eax, -25
    jne     .fail
    mov     ecx, K_VOC
    lea     rdi, [q4_voc]
    mov     edx, 16
    call    q4_arr
    cmp     eax, 16
    mov     eax, -25
    jne     .fail
    mov     qword [rbx + CTX_DIM], Q_D
    mov     qword [rbx + CTX_N_LAYERS], Q_NL
    mov     qword [rbx + CTX_N_HEADS], 16
    mov     qword [rbx + CTX_N_KV_HEADS], 2
    mov     qword [rbx + CTX_HEAD_DIM], 256
    mov     qword [rbx + CTX_HIDDEN_DIM], 512
    mov     edi, -1
    lea     rsi, [n_tok]
    call    q4_t
    mov     [m_tok], rax
    mov     rdi, rax
    call    q4_chk_kq
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    test    rcx, rcx
    mov     eax, -25
    jle     .fail
    cmp     rcx, Q_VOCAB
    ja      .fail

    ; ---- PLE file: the second split next to the main one
    mov     rsi, [rsp + 160]
    lea     rdi, [q4_path2]
    xor     r8d, r8d                        ; position of "00001-of-"
.cp:
    mov     eax, -45
    lea     rcx, [q4_path2 + 4096 - 1]
    cmp     rdi, rcx
    jae     .fail
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .cp_done
    cmp     byte [rsi], '0'                 ; byte first: no read past the 0
    jne     .cp_n
    cmp     dword [rsi], '0000'
    jne     .cp_n
    cmp     dword [rsi + 4], '1-of'
    jne     .cp_n
    mov     r8, rdi
.cp_n:
    inc     rsi
    inc     rdi
    jmp     .cp
.cp_done:
    mov     eax, -45
    test    r8, r8
    jz      .fail
    mov     byte [r8 + 4], '2'
    lea     rdi, [msg_ple]
    call    kfd_eputs
    lea     rdi, [q4_path2]
    call    kfd_eputs
    lea     rdi, [msg_nl]
    call    kfd_eputs
    lea     rdi, [q4_path2]
    call    sys_openat_ro
    mov     r12, rax
    mov     eax, -46
    test    r12, r12
    js      .fail
    mov     rdi, r12
    mov     rsi, rsp
    call    sys_fstat
    mov     r13, [rsp + STAT_ST_SIZE]
    mov     rdi, r13
    mov     rsi, r12
    call    sys_mmap_file
    mov     r14, rax
    mov     rdi, r12
    call    sys_close
    mov     eax, -46
    test    r14, r14
    js      .fail
    mov     [m_base2], r14
    ; PLE table is an 11 GiB random-access hash table: disable 128 KiB kernel
    ; readahead so random lookups do not evict 00001's collapsed 2 MiB expert folios
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1                          ; MADV_RANDOM
    mov     eax, SYS_madvise
    syscall
    mov     rdi, r14
    lea     rsi, [m_tab2]
    xor     edx, edx
    mov     rcx, r13
    mov     r8d, 64
    call    q4_index
    test    rax, rax
    mov     ecx, -46
    js      .fail_badgguf
    mov     [m_nt2], rax
    lea     rdi, [n_pltab]
    lea     rsi, [m_tab2]
    mov     rdx, [m_nt2]
    call    q4_find
    mov     ecx, -47
    test    rax, rax
    jz      .fail_ecx
    cmp     dword [rax + te.type], GGML_IQ4_NL
    jne     .fail_ecx
    cmp     qword [rax + te.dims], 128
    jne     .fail_ecx
    cmp     dword [rax + te.nd], 2
    jne     .fail_ecx
    mov     [m_pltab], rax
    ; every head's rows lie in the table: 0 < vocab, offset + vocab <= rows
    mov     r8, [rax + te.dims + 8]
    xor     esi, esi
.plchk:
    mov     rax, [q4_voc + rsi * 8]
    test    rax, rax
    jz      .fail_ecx
    mov     rdx, [q4_off + rsi * 8]
    cmp     rdx, r8
    ja      .fail_ecx
    mov     r9, r8
    sub     r9, rdx
    cmp     rax, r9
    ja      .fail_ecx
    inc     esi
    cmp     esi, 16
    jb      .plchk

    ; ---- context
    mov     rax, [rsp + 144]
    test    rax, rax
    jnz     .seq_set
    mov     eax, Q4_DEF_SEQ
.seq_set:
    mov     ecx, Q4_MAX_SEQ
    cmp     rax, rcx
    cmova   rax, rcx
    and     rax, -8
    mov     ecx, 8
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     [rbx + CTX_MAX_SEQ], rax
    mov     rdi, [rbx + CTX_MAX_SEQ]
    lea     rdi, [rdi * 8 + 4096]
    mov     [rbx + CTX_ARENA_SIZE], rdi
    call    sys_mmap_anon
    test    rax, rax
    mov     ecx, -27
    js      .fail_ecx
    mov     [rbx + CTX_ARENA_BASE], rax
    mov     [rbx + CTX_BUF_PROMPT], rax
    mov     rcx, [rbx + CTX_MAX_SEQ]
    lea     rax, [rax + rcx * 4]
    mov     [rbx + CTX_BUF_GEN], rax
    mov     dword [rbx + CTX_FP16_SCALES], 1
    mov     dword [rbx + CTX_SCALE_SHIFT], 4
    mov     rdi, [rbx + CTX_MAX_SEQ]
    lea     rdi, [rdi * 4 + 4096]
    call    sys_mmap_anon
    test    rax, rax
    mov     ecx, -27
    js      .fail_ecx
    mov     [m_hist], rax

    ; ---- GPU
    mov     rdi, [rsp + 152]
    call    kfd_init
    test    rax, rax
    js      .fail_kfd
    ; who else is on the card? (our own use is still a few pages here)
    call    free_vram
    mov     rcx, [g_kfd + KFD_VRAM_SIZE]
    sub     rcx, rax
    mov     [m_others], rcx
    mov     qword [m_reserve], VRAM_RESERVE
    cmp     rcx, VRAM_OTHERS_MAX
    jae     .shared
    mov     qword [m_reserve], VRAM_RESERVE_SOLO
.shared:
    mov     edi, rk_end - rk_start
    mov     esi, KA_HOST | KA_EXEC
    call    valloc
    mov     ecx, -30
    js      .fail_ecx
    mov     [m_code], rax
    mov     rdi, rax
    lea     rsi, [rk_start]
    mov     ecx, rk_end - rk_start
    rep     movsb
    mov     edi, STAGE_BYTES
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -31
    js      .fail_ecx
    mov     [m_stage], rax
    mov     edi, 4096
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -32
    js      .fail_ecx
    mov     [m_P], rax
    lea     rdi, [rk_start]                 ; run the kernels from VRAM
    mov     esi, rk_end - rk_start
    mov     edx, KA_EXEC
    call    to_vram
    mov     ecx, -30
    test    rax, rax
    js      .fail_ecx
    mov     [m_code], rax
%ifdef Q4TS
    mov     edi, MAX_PKTS * KA_SLOT
    mov     esi, KA_HOST
    call    valloc
    mov     [ts_arg], rax
    mov     edi, MAX_PKTS * 8 + 64
    mov     esi, KA_HOST
    call    valloc
    mov     [ts_buf], rax
%endif
    mov     edi, MAX_PKTS * KA_SLOT
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -33
    js      .fail_ecx
    mov     [m_karg], rax
    mov     edi, 16384
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [m_xfer], rax
    mov     edi, 16384
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [m_hx], rax
    mov     edi, 12288
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [m_hy], rax
    mov     edi, Q_NL * 128
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [m_sigs], rax
    xor     ecx, ecx
.sig_init:                                  ; amd_signal_t: kind USER, value 0
    mov     qword [rax + rcx], 1
    mov     qword [rax + rcx + 8], 0
    add     ecx, 64
    cmp     ecx, Q_NL * 128
    jb      .sig_init
%ifdef Q4DBG
    mov     edi, (Q_NL + 3) * Q_HCD * 8
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [m_dbg], rax
%endif
    mov     qword [m_wbytes], 0
    mov     edi, ACT_FLOATS * 4 + 4096
    mov     esi, KA_VRAM
    call    vbytes
    mov     [m_act], rax
    mov     [m_slot], rax
    mov     [m_wslot], rax
    mov     qword [pf_mknpk], -1
    mov     edi, PF_W * WK_BYTES
    mov     esi, KA_VRAM
    call    vbytes
    mov     [pf_wk], rax
    mov     edi, PF_T * PT_BYTES
    mov     esi, KA_VRAM
    call    vbytes
    mov     [pf_tokb], rax
    mov     edi, PF_T * 4096
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [pf_P], rax
    mov     edi, PF_T * PF_SLOT_XF
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [pf_xf], rax
    mov     edi, PF_T * PF_SLOT_HX
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [pf_hx], rax
    mov     edi, PF_T * PF_SLOT_HY
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [pf_hy], rax

    ; ---- global weights
    mov     edi, -1
    lea     rsi, [n_out]
    call    q4_t
    cmp     dword [rax + te.type], GGML_Q6_K
    jne     .badt
    mov     rdi, rax
    call    up_q
    mov     [w_out], rax
    mov     edi, -1
    lea     rsi, [n_ohn]
    call    q4_t
    mov     rdi, rax
    mov     esi, Q_HCD
    call    new_f32
    mov     [w_ohn], rax
    mov     edi, -1
    lea     rsi, [n_ohd]
    call    q4_t
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rdi, rax
    call    up_q
    mov     [w_ohd], rax
    mov     edi, -1
    lea     rsi, [n_ohu]
    call    q4_t
    mov     rdi, rax
    call    new_f16
    mov     [w_ohu], rax
    ; PLE (layer 1): ple_key and ple_value stay in native GGUF BF16 (-40 MiB VRAM, 2x faster GEMV)
    mov     edi, Q_PLE_LAYER
    lea     rsi, [n_pk]
    call    q4_t
    cmp     dword [rax + te.type], GGML_BF16
    jne     .badt
    mov     r14, [rax + te.data]
    mov     edi, Q_HCD * Q_D * 2 + 1024
    mov     esi, KA_VRAM
    call    vbytes
    mov     [w_pk], rax
    mov     rdi, rax
    mov     rsi, r14
    mov     edx, Q_HCD * Q_D * 2
    call    up_raw
    mov     edi, Q_PLE_LAYER
    lea     rsi, [n_pv]
    call    q4_t
    cmp     dword [rax + te.type], GGML_BF16
    jne     .badt
    mov     r14, [rax + te.data]
    mov     edi, Q_D * Q_D * 2 + 1024
    mov     esi, KA_VRAM
    call    vbytes
    mov     [w_pv], rax
    mov     rdi, rax
    mov     rsi, r14
    mov     edx, Q_D * Q_D * 2
    call    up_raw
    mov     edi, Q_PLE_LAYER
    lea     rsi, [n_pnk]
    call    q4_t
    mov     rdi, rax
    mov     esi, Q_HCD
    call    new_f32
    mov     [w_pnk], rax
    mov     edi, Q_PLE_LAYER
    lea     rsi, [n_pnq]
    call    q4_t
    mov     rdi, rax
    mov     esi, Q_HCD
    call    new_f32
    mov     [w_pnq], rax
    mov     edi, Q_PLE_LAYER
    lea     rsi, [n_pnc]
    call    q4_t
    mov     rdi, rax
    mov     esi, Q_HCD
    call    new_f32
    mov     [w_pnc], rax
    mov     edi, Q_PLE_LAYER
    lea     rsi, [n_pcv]
    call    q4_t
    mov     rdi, rax
    mov     esi, Q_HCD * 4
    call    new_f32
    mov     [w_pcv], rax

    ; ---- per-layer weights (not the routed experts)
    xor     r12d, r12d
.layer:
    cmp     r12d, Q_NL
    jae     .layers_done
    imul    r13, r12, L_SIZE
    lea     rax, [m_lw]
    add     r13, rax
    movzx   eax, byte [q4_recr + r12]
    mov     [r13 + L_RECR], rax
%macro LT 1                                 ; rax = entry of blk.<r12>.%1
    mov     edi, r12d
    lea     rsi, [%1]
    call    q4_t
%endmacro
%macro LF32 3                               ; suffix, elements, slot
    LT      %1
    mov     rdi, rax
    mov     esi, %2
    call    new_f32
    mov     [r13 + %3], rax
%endmacro
    LF32    n_hcan, Q_HCD, L_HCA_N
    LF32    n_hcfn, Q_HCD, L_HCF_N
    LT      n_hcadi
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rdi, rax
    call    up_q
    mov     [r13 + L_HCA_DI], rax
    LT      n_hcfdi
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rdi, rax
    call    up_q
    mov     [r13 + L_HCF_DI], rax
    LT      n_hcau
    mov     rdi, rax
    call    new_q6r
    mov     [r13 + L_HCA_UP], rax
    LT      n_hcfu
    mov     rdi, rax
    call    new_q6r
    mov     [r13 + L_HCF_UP], rax
    cmp     qword [r13 + L_RECR], 0
    je      .attn_w
    ; Gated DeltaNet
    LT      n_qkvz
    mov     ecx, [rax + te.type]
    cmp     ecx, GGML_Q5_K
    je      .gdn_mix_ok
    cmp     ecx, GGML_Q8_0
    jne     .badt
.gdn_mix_ok:
    mov     [r13 + L_MIXTYPE], rcx
    mov     rdi, rax
    call    up_q
    mov     [r13 + L_MIX], rax
    LT      n_ba
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rdi, rax
    call    up_q
    mov     [r13 + L_BA], rax
    LF32    n_conv, Q_HCD * 4, L_CONV
    LF32    n_dt, 32, L_DT
    LF32    n_a, 32, L_A
    LF32    n_ssmn, 128, L_SSMN
    LT      n_ssmo
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rdi, rax
    call    up_q
    mov     [r13 + L_OUT], rax
    ; states: conv [3][8192], recurrent [32][128][128]
    mov     edi, 3 * Q_HCD * 4
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_CST], rax
    mov     edi, 32 * 128 * 128 * 4
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_SST], rax
    jmp     .ffn_w
.attn_w:
    mov     qword [r13 + L_MIXTYPE], GGML_Q8_0
    LT      n_q
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     edi, GGML_Q8_0
    mov     esi, 9216
    mov     edx, Q_D
    call    q4_matbytes
    lea     rdi, [rax + 1024]
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_MIX], rax
    LT      n_q
    mov     rcx, rax
    mov     rdi, [r13 + L_MIX]
    mov     esi, 9216
    xor     edx, edx
    call    up_cat
    LT      n_k
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rcx, rax
    mov     rdi, [r13 + L_MIX]
    mov     esi, 9216
    mov     edx, 8192
    call    up_cat
    LT      n_v
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rcx, rax
    mov     rdi, [r13 + L_MIX]
    mov     esi, 9216
    mov     edx, 8704
    call    up_cat
    LF32    n_qn, 256, L_QN
    LF32    n_kn, 256, L_KN
    ; indexer: q_proj (512 rows) | k_proj (128 rows) as one bf16 matrix
    mov     edi, 640 * Q_D * 2 + 1024
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_IDXW], rax
    LT      n_iq
    cmp     dword [rax + te.type], GGML_BF16
    jne     .badt
    mov     rsi, [rax + te.data]
    mov     rdi, [r13 + L_IDXW]
    mov     edx, 512 * Q_D * 2
    call    up_raw
    LT      n_ik
    cmp     dword [rax + te.type], GGML_BF16
    jne     .badt
    mov     rsi, [rax + te.data]
    mov     rdi, [r13 + L_IDXW]
    add     rdi, 512 * Q_D * 2
    mov     edx, 128 * Q_D * 2
    call    up_raw
    LF32    n_iqn, 128, L_IQN
    LF32    n_ikn, 128, L_IKN
    mov     edi, 4 * 512                    ; raw indexer keys: ring of the open block
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_IKR], rax
    mov     rdi, [rbx + CTX_MAX_SEQ]
    shl     rdi, 6                          ; [max_seq / 4][128] f16 = max_seq * 64 B
    add     rdi, 1024
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_IKP], rax
    LT      n_o
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rdi, rax
    call    up_q
    mov     [r13 + L_OUT], rax
    ; KV cache: [2][max_seq] Q8_0 cells (272 B = 256 i8 + 8 f16 scales each)
    imul    rdi, [rbx + CTX_MAX_SEQ], 2 * 272
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_CST], rax
    imul    rdi, [rbx + CTX_MAX_SEQ], 2 * 272
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_SST], rax
.ffn_w:
    ; router: 256 rows + the shared-expert gate row, f16
    mov     edi, 257 * Q_D * 2 + 1024
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_ROUT], rax
    LT      n_rout
    cmp     dword [rax + te.type], GGML_F32
    jne     .badt
    mov     rsi, rax
    mov     rdi, [r13 + L_ROUT]
    mov     edx, 256 * Q_D
    call    up_f32_as_f16
    LT      n_rsh
    cmp     dword [rax + te.type], GGML_F32
    jne     .badt
    mov     rsi, rax
    mov     rdi, [r13 + L_ROUT]
    add     rdi, 256 * Q_D * 2
    mov     edx, Q_D
    call    up_f32_as_f16
    ; shared expert gate|up (Q8_0) and down (Q8_0)
    mov     edi, GGML_Q8_0
    mov     esi, 1024
    mov     edx, Q_D
    call    q4_matbytes
    lea     rdi, [rax + 1024]
    mov     esi, KA_VRAM
    call    vbytes
    mov     [r13 + L_SGU], rax
    LT      n_sg
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rcx, rax
    mov     rdi, [r13 + L_SGU]
    mov     esi, 1024
    xor     edx, edx
    call    up_cat
    LT      n_su
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rcx, rax
    mov     rdi, [r13 + L_SGU]
    mov     esi, 1024
    mov     edx, 512
    call    up_cat
    LT      n_sd
    cmp     dword [rax + te.type], GGML_Q8_0
    jne     .badt
    mov     rdi, rax
    call    up_q
    mov     [r13 + L_SDN], rax
    ; expert pointer tables (host page)
    mov     edi, 4096
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -34
    js      .fail_ecx
    mov     [r13 + L_TAB], rax
    ; expert tensor types
    LT      n_eg
    cmp     dword [rax + te.type], GGML_IQ4_XS
    jne     .badt
    LT      n_eu
    cmp     dword [rax + te.type], GGML_IQ4_XS
    jne     .badt
    LT      n_ed
    cmp     dword [rax + te.type], GGML_Q4_K
    jne     .badt
    inc     r12d
    jmp     .layer
.layers_done:
    ; PLE conv ring [9][8192]
    mov     edi, 9 * Q_HCD * 4
    mov     esi, KA_VRAM
    call    vbytes
    mov     [m_ple_ring], rax

    ; ---- experts: whole layers into the VRAM that is left, the rest in RAM
    call    free_vram
    mov     [rsp + 168], rax
    lea     rdi, [msg_free]
    call    kfd_eputs
    mov     rdi, [rsp + 168]
    shr     rdi, 20
    call    kfd_eputu
    lea     rdi, [msg_others]
    call    kfd_eputs
    mov     rdi, [m_others]
    shr     rdi, 20
    call    kfd_eputu
    lea     rdi, [msg_resv]
    call    kfd_eputs
    mov     rdi, [m_reserve]
    shr     rdi, 20
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
    mov     rax, [rsp + 168]
    xor     ecx, ecx
    sub     rax, [m_reserve]
    jbe     .expv
    ; whole layers (HC_FULL), then an expert cache over the others
    mov     r8, rax
    sub     r8, 64 << 20
    jbe     .nohc
    mov     rax, r8
    xor     edx, edx
    mov     r9, EXP_LAYER
    div     r9
    mov     ecx, HC_FULL
    cmp     rax, rcx
    cmovb   rcx, rax                        ; whole layers that fit
    imul    rax, rcx, EXP_LAYER
    sub     r8, rax
    mov     rax, r8
    xor     edx, edx
    mov     r9, HC_SLOT
    div     r9                              ; total slots (no wasted remainder!)
    mov     r9d, Q_NL
    sub     r9, rcx
    jz      .nohc
    mov     r10, rax                        ; total slots
    imul    r11, r9, 2                      ; need at least 2 slots/layer
    cmp     r10, r11
    jb      .nohc
    imul    r11, r9, HC_CMAX
    cmp     r10, r11
    cmova   r10, r11
    mov     [hc_Ntot], r10
    mov     [m_expv], rcx
    push    rcx
    push    rcx
    call    hc_pool_init
    pop     rcx
    pop     rcx
    test    rax, rax
    js      .nohc
    mov     qword [hc_on], 1
    jmp     .expv
.nohc:
    call    free_vram
    xor     ecx, ecx
    mov     rdx, [m_reserve]
    add     rdx, 64 << 20
    sub     rax, rdx
    jbe     .expv
    xor     edx, edx
    mov     rcx, EXP_LAYER
    div     rcx
    mov     rcx, rax
    cmp     rcx, Q_NL
    jbe     .expv
    mov     ecx, Q_NL
.expv:
    mov     [m_expv], rcx
    xor     r12d, r12d
.elayer:
    cmp     r12d, Q_NL
    jae     .experts_done
    lea     rdi, [msg_load]
    call    kfd_eputs
    mov     edi, r12d
    call    kfd_eputu
    lea     rdi, [msg_cr]
    call    kfd_eputs
    imul    r13, r12, L_SIZE
    lea     rax, [m_lw]
    add     r13, rax
    cmp     r12, [m_expv]
    jb      .ealloc
    ; CPU layer: the experts stay in the mmapped GGUF (as huge pages: cm_collapse)
    LT      n_eg
    mov     rcx, [rax + te.data]
    mov     [r13 + L_CDESC], rcx
    LT      n_eu
    mov     rcx, [rax + te.data]
    mov     [r13 + L_CDESC + 8], rcx
    LT      n_ed
    mov     rcx, [rax + te.data]
    mov     [r13 + L_CDESC + 16], rcx
    LT      n_eg
    cmp     qword [rax + te.dims], 2048
    jne     .badt
    LT      n_ed
    cmp     qword [rax + te.dims], 512
    jne     .badt
    lea     rdi, [r13 + L_CDESC]
    call    cm_collapse
    cmp     qword [hc_on], 0
    je      .exp_done
    mov     edi, r12d
    call    hc_layer_init
    mov     ecx, -36
    test    rax, rax
    js      .fail_ecx
    jmp     .exp_done
.ealloc:
    mov     rdi, EXP_LAYER
    mov     esi, KA_VRAM
    call    kfd_alloc
    mov     ecx, -36
    test    rax, rax
    js      .fail_ecx
    mov     r14, rax                        ; layer block: gate|up blocks, then down blocks
    xor     r15d, r15d                      ; expert
.exp:
    cmp     r15d, Q_NE
    jae     .exp_done
    mov     rax, [r13 + L_TAB]
    mov     rcx, r15
    imul    rcx, GU_BLK
    add     rcx, r14
    mov     [rax + r15 * 8], rcx            ; gate|up table
    mov     [rsp + 176], rcx
    mov     rcx, r15
    imul    rcx, DN_BLK
    add     rcx, r14
    add     rcx, Q_NE * GU_BLK
    mov     [rax + 2048 + r15 * 8], rcx     ; down table
    mov     [rsp + 184], rcx
    ; gate rows -> 0..511, up rows -> 512..1023 of the expert's 1024-row block
    LT      n_eg
    mov     rdi, rax
    mov     rsi, r15
    shl     rsi, 9
    mov     edx, 512
    lea     rcx, [q4_gt]
    call    q4_mkgt
    mov     rdi, [rsp + 176]
    mov     esi, 1024
    xor     edx, edx
    lea     rcx, [q4_gt]
    call    upload_mat
    test    rax, rax
    js      .fail_up
    LT      n_eu
    mov     rdi, rax
    mov     rsi, r15
    shl     rsi, 9
    mov     edx, 512
    lea     rcx, [q4_gt]
    call    q4_mkgt
    mov     rdi, [rsp + 176]
    mov     esi, 1024
    mov     edx, 512
    lea     rcx, [q4_gt]
    call    upload_mat
    test    rax, rax
    js      .fail_up
    LT      n_ed
    mov     rdi, rax
    mov     rsi, r15
    shl     rsi, 11
    mov     edx, 2048
    lea     rcx, [q4_gt]
    call    q4_mkgt
    mov     rdi, [rsp + 184]
    mov     esi, 2048
    xor     edx, edx
    lea     rcx, [q4_gt]
    call    upload_mat
    test    rax, rax
    js      .fail_up
    inc     r15d
    jmp     .exp
.exp_done:
    inc     r12d
    jmp     .elayer
.experts_done:
    lea     rdi, [msg_nl]
    call    kfd_eputs
    call    cm_init
    mov     ecx, -38
    test    rax, rax
    js      .fail_ecx

    ; ---- RoPE: 32 frequencies over the 64 rotated dims
    lea     rdi, [m_invf]
    mov     esi, 64
    vmovss  xmm0, [q4_theta]
    call    init_rope_freqs

    ; ---- zero the recurrent states, KV caches and the PLE ring
    mov     qword [m_npk], 0
    mov     qword [ew_d], 0
    mov     qword [ew_pos], 0
    mov     qword [rms_z], 0
    xor     r12d, r12d
.zl:
    cmp     r12d, Q_NL
    jae     .zring
    imul    r13, r12, L_SIZE
    lea     rax, [m_lw]
    add     r13, rax
    mov     r9d, 3 * Q_HCD
    mov     r14d, 32 * 128 * 128
    cmp     qword [r13 + L_RECR], 0
    jne     .zst
    imul    r9, [rbx + CTX_MAX_SEQ], (2 * 272) / 4 ; Q8_0 K / V: 136 dwords per cell-pair
    mov     r14, r9
.zst:
    mov     edi, EW_ZERO
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    mov     r8, [r13 + L_CST]
    call    pk_ew
    mov     edi, EW_ZERO
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    mov     r8, [r13 + L_SST]
    mov     r9d, r14d
    call    pk_ew
    inc     r12d
    jmp     .zl
.zring:
    mov     edi, EW_ZERO
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    mov     r8, [m_ple_ring]
    mov     r9d, 9 * Q_HCD
    call    pk_ew
    mov     edi, EW_ZERO                    ; clear A_RL atomic completion counter (+1028)
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    ACTP    r8, A_RL
    mov     r9d, 512
    call    pk_ew
    mov     edi, EW_ZERO                    ; clear decode A_APART head counters
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    ACTP    r8, A_APART + 16 * 17 * 260 * 4
    mov     r9d, 16
    call    pk_ew
    mov     edi, EW_ZERO                    ; clear prefill work buffers (A_APART counters)
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    mov     r8, [pf_wk]
    mov     r9d, (PF_W * WK_BYTES) / 4
    call    pk_ew
    call    q4_run
    test    rax, rax
    mov     ecx, -37
    js      .fail_ecx

    ; ---- bake the decode chain
    mov     qword [m_npk], 0
    mov     qword [qsa_ilist_done], 0
    mov     edi, EW_BCAST4                  ; res = 4 copies of the embedding
    mov     rsi, [m_xfer]
    xor     edx, edx
    xor     ecx, ecx
    ACTP    r8, A_RES
    mov     r9d, Q_D
    vxorps  xmm0, xmm0, xmm0
    call    pk_ew
    xor     r12d, r12d
.bake:
    cmp     r12d, Q_NL
    jae     .bake_tail
    imul    r13, r12, L_SIZE
    lea     rax, [m_lw]
    add     r13, rax
    mov     edi, r12d
    call    bake_layer
    call    pk_hccomb
%ifdef Q4DBG
    mov     edi, r12d
    call    pk_dbg
%endif
    inc     r12d
    jmp     .bake
.bake_tail:
    mov     rax, [m_npk]
    mov     [m_npk_body], rax
    call    bake_tail
    mov     rax, [m_npk]
    mov     [g_gmod + GMOD_NUM_PKTS], eax
    mov     ecx, -41
    cmp     rax, DEC_PKTS                   ; the prefill records start there
    ja      .fail_ecx
    call    kargs_to_vram                   ; the prefill chunks' kernargs change, they stay in GTT
    mov     ecx, -33
    test    rax, rax
    js      .fail_ecx

%ifdef Q4DBG
%macro PHEX 1
    mov     rdi, %1
    call    kfd_eputhex
    lea     rdi, [msg_sp]
    call    kfd_eputs
%endmacro
    PHEX    [m_act]
    PHEX    [m_xfer]
    PHEX    [m_P]
    PHEX    [m_karg]
    PHEX    [m_code]
    PHEX    [m_stage]
    PHEX    [m_dbg]
    PHEX    [w_out]
    PHEX    [m_ple_ring]
    PHEX    [m_lw + L_TAB]
    lea     rdi, [msg_nl]
    call    kfd_eputs
%endif
    ; ---- report
    lea     rdi, [msg_q4]
    call    kfd_eputs
    lea     rdi, [msg_seq]
    call    kfd_eputs
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    kfd_eputu
    lea     rdi, [msg_wmb]
    call    kfd_eputs
    mov     rdi, [m_wbytes]
    shr     rdi, 20
    call    kfd_eputu
    lea     rdi, [msg_expv]
    call    kfd_eputs
    mov     rdi, [m_expv]
    call    kfd_eputu
    lea     rdi, [msg_exph]
    call    kfd_eputs
    mov     edi, Q_NL
    sub     rdi, [m_expv]
    call    kfd_eputu
    cmp     qword [hc_on], 0
    je      .nohcr
    lea     rdi, [msg_hcs]
    call    kfd_eputs
    mov     rdi, [hc_C]
    call    kfd_eputu
.nohcr:
    lea     rdi, [msg_nl]
    call    kfd_eputs
    xor     eax, eax
    jmp     .ret

.badt:
    mov     rdi, rax
    jmp     q4_badt
.fail_up:
    mov     ecx, -35
.fail_badgguf:
    push    rcx
    lea     rdi, [msg_badgguf]
    call    kfd_eputs
    pop     rcx
.fail_ecx:
    mov     eax, ecx
    jmp     .fail
.fail_kfd:
    mov     [g_gpu + 84], eax
    neg     dword [g_gpu + 84]
    mov     eax, -28
.fail:
    movsxd  rax, eax
.ret:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef Q4DBG
; pk_dbgc(edi = layer, rsi = act offset, edx = floats, ecx = record float offset)
; Record of a layer: res [8192] | ids, wts [0:128] | mixer out [1024:3072] |
; ffn input [3072:5120] | moe out [5120:7168] | attn lo|inject [7168:7428]
pk_dbgc:
    push    rbx
    push    r12
    imul    ebx, edi, Q_HCD * 8
    lea     rbx, [rbx + rcx * 4]
    add     rbx, [m_dbg]
    mov     r12, rsi
    KD      rdi, copy
    mov     esi, edx
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    ACTP    rcx, 0
    add     rcx, r12
    mov     [rax + 0], rcx
    mov     [rax + 8], rbx
    pop     r12
    pop     rbx
    ret

pk_dbg:
    push    rbx
    mov     ebx, edi
    mov     esi, A_RES
    mov     edx, Q_HCD
    xor     ecx, ecx
    call    pk_dbgc
    mov     edi, ebx
    mov     esi, A_IDS
    mov     edx, 128
    mov     ecx, Q_HCD
    call    pk_dbgc
    pop     rbx
    ret

; dbg_write(): m_dbg -> ./q4dbg.bin (appended)
dbg_write:
    mov     eax, 2                          ; open
    lea     rdi, [dbg_path]
    mov     esi, 0x441                      ; O_WRONLY | O_CREAT | O_APPEND
    mov     edx, 0x1a4
    syscall
    test    eax, eax
    js      .r
    push    rax
    mov     edi, eax
    mov     eax, 1
    mov     rsi, [m_dbg]
    mov     edx, (Q_NL + 3) * Q_HCD * 8
    syscall
    pop     rdi
    mov     eax, 3
    syscall
.r:
    ret
%endif

; bake_ple(): PLE block on res (layer 1, before its mixer)
bake_ple:
    KD      rdi, copy                       ; the n-gram row: host -> VRAM, read once
    mov     esi, Q_D
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [m_xfer]
    add     rcx, Q_D * 4
    mov     [rax + 0], rcx
    ACTP    rcx, A_PX
    mov     [rax + 8], rcx
    mov     edi, GGML_BF16
    mov     rsi, [w_pk]
    mov     edx, Q_HCD
    mov     ecx, Q_D
    ACTP    r8, A_PX
    ACTP    r9, A_PKEY
    call    pk_gemv
    mov     edi, GGML_BF16
    mov     rsi, [w_pv]
    mov     edx, Q_D
    mov     ecx, Q_D
    ACTP    r8, A_PX
    ACTP    r9, A_PVAL
    call    pk_gemv
    NOBAR                                   ; beside w_pk: both read A_PX only
    ACTP    rdi, A_PKEY
    mov     rsi, [w_pnk]
    ACTP    rdx, A_PKN
    mov     ecx, 4
    mov     r8d, Q_D
    mov     r9d, Q_D
    call    pk_rms
    ACTP    rdi, A_RES
    mov     rsi, [w_pnq]
    ACTP    rdx, A_PQN
    mov     ecx, 4
    mov     r8d, Q_D
    mov     r9d, Q_D
    call    pk_rms
    NOBAR                                   ; beside A_PKEY rms: independent buffers
    KD      rdi, plegate
    mov     esi, 4 * 256
    mov     edx, 256
    mov     ecx, 32
    call    pk_add
    ACTP    rcx, A_PKN
    mov     [rax + 0], rcx
    ACTP    rcx, A_PQN
    mov     [rax + 8], rcx
    ACTP    rcx, A_PVAL
    mov     [rax + 16], rcx
    ACTP    rcx, A_PGATED
    mov     [rax + 24], rcx
    ACTP    rdi, A_PGATED
    mov     rsi, [w_pnc]
    ACTP    rdx, A_PNRM
    mov     ecx, 4
    mov     r8d, Q_D
    mov     r9d, Q_D
    call    pk_rms
    ACTP    rax, A_PGATED
    mov     [ew_d], rax
    mov     rax, [m_P]
    add     rax, P_POS
    mov     [ew_pos], rax
    mov     edi, EW_PLECONV
    ACTP    rsi, A_PNRM
    mov     rdx, [m_ple_ring]
    mov     rcx, [w_pcv]
    ACTP    r8, A_RES
    mov     r9d, Q_HCD
    vxorps  xmm0, xmm0, xmm0
    call    pk_ew
    SERIAL
    mov     qword [ew_d], 0
    mov     qword [ew_pos], 0
    ret

; bake_gdn(rdi = layer): A_X -> A_OUT
bake_gdn:
    push    rbx
    mov     rbx, rdi
    cmp     qword [pf_mode], 0
    jne     .pf_gdn
    cmp     dword [rbx + L_MIXTYPE], GGML_Q5_K
    jne     .pf_gdn
    ; decode: fused Q5_K 12288x2048 + EW_GDNCONV on rows 0..8191 -> A_CO, rows 8192..12287 -> z
    KD      rdi, gemv_q5k_gdn
    mov     esi, 12288 * 8
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [rbx + L_MIX]
    mov     [rax + 0], rcx
    ACTP    rcx, A_X
    mov     [rax + 8], rcx
    ACTP    rcx, A_QKVZ + 8192 * 4
    mov     [rax + 16], rcx
    ACTP    rcx, A_CO
    mov     [rax + 24], rcx
    mov     rcx, [rbx + L_CST]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + L_CONV]
    mov     [rax + 40], rcx
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_BA]
    mov     edx, 64
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_BA
    call    pk_gemv
    NOBAR                                   ; beside qkvz+conv: both read A_X only
    jmp     .gdn_rec
.pf_gdn:
    mov     edi, [rbx + L_MIXTYPE]
    mov     rsi, [rbx + L_MIX]
    mov     edx, 12288
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_QKVZ
    call    pk_gemv
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_BA]
    mov     edx, 64
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_BA
    call    pk_gemv
    NOBAR                                   ; beside qkvz: both read A_X only
    mov     edi, EW_GDNCONV
    ACTP    rsi, A_QKVZ
    mov     rdx, [rbx + L_CST]
    mov     rcx, [rbx + L_CONV]
    ACTP    r8, A_CO
    mov     r9d, Q_HCD
    vxorps  xmm0, xmm0, xmm0
    call    pk_ew
    SERIAL
.gdn_rec:
    KD      rdi, gdn_rec
    mov     esi, 32 * 128
    mov     edx, 128
    mov     ecx, 1056
    call    pk_add
    ACTP    rcx, A_CO
    mov     [rax + 0], rcx
    ACTP    rcx, A_BA
    mov     [rax + 8], rcx
    mov     rcx, [rbx + L_DT]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + L_A]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + L_SST]
    mov     [rax + 32], rcx
    ACTP    rcx, A_QKVZ + 8192 * 4
    mov     [rax + 40], rcx
    mov     rcx, [rbx + L_SSMN]
    mov     [rax + 48], rcx
    mov     ecx, [q4_eps]
    mov     [rax + 56], ecx
    mov     dword [rax + 60], A_ON - (A_QKVZ + 8192 * 4)
    SERIAL
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_OUT]
    mov     edx, Q_D
    mov     ecx, 4096
    ACTP    r8, A_ON
    ACTP    r9, A_OUT
    call    pk_gemv
    pop     rbx
    ret

; bake_qsa(rdi = layer): A_X -> A_OUT
bake_qsa:
    push    rbx
    mov     rbx, rdi
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_MIX]
    mov     edx, 9216
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_QKV
    call    pk_gemv
    ; When max_seq <= QSA_TOPK (2048), nv = (pos+1)/4 <= QSA_NTOP always:
    ; every block is attended, so L_IDXW/qsaidx/qsascore are dead and qsasel
    ; writes [pos+1, 0..pos] (once per decode token into the shared A_ILIST).
    cmp     qword [g_ctx + CTX_MAX_SEQ], QSA_TOPK
    ja      .full_qsa
    KD      rdi, qsaprep
    mov     esi, 18 * 256
    mov     edx, 256
    mov     ecx, 1088
    call    pk_add
    ACTP    rcx, A_QKV
    mov     [rax + 0], rcx
    mov     rcx, [rbx + L_QN]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + L_KN]
    mov     [rax + 16], rcx
    mov     rcx, [m_P]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + L_CST]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + L_SST]
    mov     [rax + 40], rcx
    ACTP    rcx, A_Q
    mov     [rax + 48], rcx
    mov     rcx, [g_ctx + CTX_MAX_SEQ]
    mov     [rax + 56], ecx
    mov     ecx, [q4_eps]
    mov     [rax + 60], ecx
    cmp     qword [pf_mode], 0
    jne     .dense_sel
    cmp     qword [qsa_ilist_done], 0
    jne     .do_attn
    mov     qword [qsa_ilist_done], 1
.dense_sel:
    KD      rdi, qsasel
    mov     esi, 256
    mov     edx, 256
    mov     ecx, 9344
    call    pk_add
    ACTP    rcx, A_ISC
    mov     [rax + 0], rcx
    mov     rcx, [m_P]
    mov     [rax + 8], rcx
    ACTP    rcx, A_ILIST
    mov     [rax + 16], rcx
    mov     dword [rax + 24], QSA_NTOP
    NOBAR                                   ; reads only m_P: overlaps qsaprep
    jmp     .do_attn
.full_qsa:
    ; QSA indexer: which blocks of 4 cells this token attends to
    mov     edi, GGML_BF16
    mov     rsi, [rbx + L_IDXW]
    mov     edx, 640
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_IQK
    call    pk_gemv
    NOBAR                                   ; beside qkv: both read A_X only
    KD      rdi, qsaidx
    mov     esi, 5 * 128
    mov     edx, 128
    mov     ecx, 1024
    call    pk_add
    ACTP    rcx, A_IQK
    mov     [rax + 0], rcx
    mov     rcx, [rbx + L_IQN]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + L_IKN]
    mov     [rax + 16], rcx
    mov     rcx, [m_P]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + L_IKR]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + L_IKP]
    mov     [rax + 40], rcx
    ACTP    rcx, A_IQO
    mov     [rax + 48], rcx
    mov     ecx, [q4_eps]
    mov     [rax + 56], ecx
    SERIAL                                  ; pools the raw keys of the tokens before it
    KD      rdi, qsaprep
    mov     esi, 18 * 256
    mov     edx, 256
    mov     ecx, 1088
    call    pk_add
    ACTP    rcx, A_QKV
    mov     [rax + 0], rcx
    mov     rcx, [rbx + L_QN]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + L_KN]
    mov     [rax + 16], rcx
    mov     rcx, [m_P]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + L_CST]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + L_SST]
    mov     [rax + 40], rcx
    ACTP    rcx, A_Q
    mov     [rax + 48], rcx
    mov     rcx, [g_ctx + CTX_MAX_SEQ]
    mov     [rax + 56], ecx
    mov     ecx, [q4_eps]
    mov     [rax + 60], ecx
    NOBAR                                   ; needs only qkv, done before qsaidx began
    KD      rdi, qsascore
    mov     esi, 112 * 256
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    ACTP    rcx, A_IQO
    mov     [rax + 0], rcx
    mov     rcx, [rbx + L_IKP]
    mov     [rax + 8], rcx
    mov     rcx, [m_P]
    mov     [rax + 16], rcx
    ACTP    rcx, A_ISC
    mov     [rax + 24], rcx
    mov     dword [rax + 32], QSA_NTOP
    KD      rdi, qsasel
    mov     esi, 256
    mov     edx, 256
    mov     ecx, 9344
    call    pk_add
    ACTP    rcx, A_ISC
    mov     [rax + 0], rcx
    mov     rcx, [m_P]
    mov     [rax + 8], rcx
    ACTP    rcx, A_ILIST
    mov     [rax + 16], rcx
    mov     dword [rax + 24], QSA_NTOP
.do_attn:
    KD      rdi, attn256s
    mov     esi, 16 * 17 * 256
    mov     edx, 256
    mov     ecx, 1664
    call    pk_add
    ACTP    rcx, A_Q
    mov     [rax + 0], rcx
    mov     rcx, [rbx + L_CST]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + L_SST]
    mov     [rax + 16], rcx
    ACTP    rcx, A_APART
    mov     [rax + 24], rcx
    ACTP    rcx, A_ATT                      ; fused attncomb output
    mov     [rax + 32], rcx
    mov     rcx, [g_ctx + CTX_MAX_SEQ]
    mov     [rax + 40], ecx
    mov     ecx, [f_attscale]
    mov     [rax + 44], ecx
    ACTP    rcx, A_QKV
    mov     [rax + 48], rcx
    ACTP    rcx, A_ILIST
    mov     [rax + 56], rcx
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_OUT]
    mov     edx, Q_D
    mov     ecx, 4096
    ACTP    r8, A_ATT
    ACTP    r9, A_OUT
    call    pk_gemv
    pop     rbx
    ret

; bake_moe_cpu(rdi = layer, esi = layer index): router and top-k on the GPU,
; x | ids | wts to the host, shared expert on the GPU while the CPU runs the
; routed experts, BARRIER_AND on the CPU's signal, A_OUT = routed + sg * shared
bake_moe_cpu:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    imul    r12d, esi, 128
    add     r12, [m_sigs]                   ; GPU -> CPU at +0, CPU -> GPU at +64
    mov     r13d, esi
    cmp     qword [pf_mode], 0
    jne     .pf_router
    ; decode: fused router GEMV (257x2048) + A_X->m_hx copy + top-8 + signal CPU
    KD      rdi, moe_router_topk
    mov     esi, 65 * 128
    mov     edx, 128
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [rbx + L_ROUT]
    mov     [rax + 0], rcx
    ACTP    rcx, A_X
    mov     [rax + 8], rcx
    ACTP    rcx, A_RL
    mov     [rax + 16], rcx
    ACTP    rcx, A_IDS
    mov     [rax + 24], rcx
    mov     rcx, [m_hx]
    mov     [rax + 32], rcx
    mov     dword [r9 + 32], KQ_SYSTEM | KQ_CSIG
    mov     [r9 + 40], r12
    jmp     .after_topk
.pf_router:
    mov     edi, GGML_F16
    mov     rsi, [rbx + L_ROUT]
    mov     edx, 257
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_RL
    call    pk_gemv
    ; prefill: shared gate|up overlaps the router
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_SGU]
    mov     edx, 1024
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_SGU
    call    pk_gemv
    NOBAR
    KD      rdi, copy                       ; x -> host (coalesced, beside router)
    mov     esi, Q_D
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    ACTP    rcx, A_X
    mov     [rax + 0], rcx
    mov     rcx, [m_hx]
    mov     [rax + 8], rcx
    NOBAR
    KD      rdi, moe_topk
    mov     esi, 32                         ; one wave
    mov     edx, 32
    xor     ecx, ecx
    call    pk_add
    ACTP    rcx, A_RL
    mov     [rax + 0], rcx
    ACTP    rcx, A_IDS
    mov     [rax + 8], rcx
    ACTP    rcx, A_WTS
    mov     [rax + 16], rcx
    mov     rcx, [m_hx]                     ; ids | wts to the host too: signal the CPU
    add     rcx, 8192
    mov     [rax + 24], rcx
    add     rcx, 256
    mov     [rax + 32], rcx
    jmp     .nosig
.after_topk:
    cmp     qword [hc_on], 0
    je      .dec_nohc
    mov     rdi, rbx
    mov     esi, 9                          ; + the shared expert's L_SGU and swiglu
    call    bake_moe_routed                 ; the cached picks (the rest are zero)
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_SDN]
    mov     edx, Q_D
    mov     ecx, 512
    ACTP    r8, A_SH
    ACTP    r9, A_SHY
    call    pk_gemv
    NOBAR                                   ; beside the routed down: A_SH is ready
    jmp     .shared_done
.dec_nohc:
    mov     dword [gemv_acc], 512           ; fused SwiGLU -> A_SH[512]
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_SGU]
    mov     edx, 1024
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_SH
    call    pk_gemv
    mov     dword [gemv_acc], 0
    jmp     .sdn_only
.nosig:
    KD      rdi, swiglu
    mov     esi, 512
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    ACTP    rcx, A_SGU
    mov     [rax + 0], rcx
    ACTP    rcx, A_SH
    mov     [rax + 8], rcx
    mov     dword [rax + 16], 512
.sdn_only:
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_SDN]
    mov     edx, Q_D
    mov     ecx, 512
    ACTP    r8, A_SH
    ACTP    r9, A_SHY
    call    pk_gemv
.shared_done:
    cmp     qword [pf_mode], 0
    jne     .pre_only
    ; while the CPU runs the experts: the next layer's mixer weights into the
    ; Infinity Cache (32 MB), so its first GEMV reads them from there
    cmp     r13d, Q_NL - 1
    jb      .pf_next
    ; last layer: prefetch tail HC + first 24 MiB of lm_head into Infinity Cache while CPU finishes layer 39
    KD      rdi, prefetch
    mov     esi, 112 * 256
    mov     edx, 256
    mov     ecx, 4
    call    pk_add
    mov     rcx, [w_ohd]
    mov     [rax + 0], rcx
    mov     rcx, [w_ohu]
    mov     [rax + 8], rcx
    mov     rcx, [w_out]
    mov     [rax + 16], rcx
    mov     qword [rax + 24], 0
    mov     ecx, (256 * Q_HCD * 17 / 16 + 16383) >> 14
    mov     edx, ecx
    add     edx, (Q_HCD * 224 + 16383) >> 14
    mov     esi, edx
    add     esi, (24 << 20) >> 14
    shl     edx, 16
    or      ecx, edx
    mov     [rax + 32], ecx                 ; g0 | (g1 << 16)
    mov     edx, esi
    shl     esi, 16
    or      edx, esi
    mov     [rax + 36], edx                 ; g2 | (g_tot << 16)
    lea     rcx, [r12 + 64 + 8]
    mov     [rax + 40], rcx
    mov     dword [rax + 48], 256 * Q_HCD * 17 / 16
    mov     dword [rax + 52], Q_HCD * 224
    mov     dword [rax + 56], 24 << 20
    mov     dword [rax + 60], 0
    NOBAR
    jmp     .nopf
.pf_next:
    lea     rdx, [rbx + L_SIZE]
    mov     r8d, 9216 * Q_D
    cmp     qword [rdx + L_RECR], 0
    je      .pfq8
    mov     r8d, 12288 * Q_D
    cmp     qword [rdx + L_MIXTYPE], GGML_Q5_K
    jne     .pfq8
    imul    r8, r8, 45
    shr     r8, 6                           ; Q5_K repacked: 45 / 64 bytes per weight
    jmp     .pfgo
.pfq8:
    imul    r8, r8, 17
    shr     r8, 4                           ; Q8_0 SoA: 17 / 16
.pfgo:
    push    r14
    push    r15
    lea     r14, [rbx + L_SIZE]
    mov     r15d, r8d                       ; n2 = L_MIX bytes
    ; combine up to 4 prefetch buffers into one dispatch (16 KB per group)
    mov     eax, (Q_DINJ * Q_HCD * 17 / 16 + 16383) >> 14
    mov     ecx, (Q_HCD * 224 + 16383) >> 14
    add     ecx, eax                        ; g1
    lea     edx, [r15d + 16383]
    shr     edx, 14
    add     edx, ecx                        ; g2
    mov     esi, edx                        ; total groups
    xor     r8d, r8d                        ; n3
    cmp     qword [r14 + L_RECR], 0
    je      .pfadd                          ; QSA: 21 MB of mixer already
    mov     r8d, Q_D * 4096 * 17 / 16
    add     esi, (Q_D * 4096 * 17 / 16 + 16383) >> 14
.pfadd:
    shl     ecx, 16
    or      eax, ecx                        ; g0 | (g1 << 16)
    shl     esi, 16
    or      edx, esi                        ; g2 | (g_tot << 16)
    push    rax                             ; g01
    push    rdx                             ; g2t
    push    r8                              ; n3
    KD      rdi, prefetch
    mov     esi, 112 * 256
    mov     edx, 256
    mov     ecx, 4
    call    pk_add
    mov     rcx, [r14 + L_HCA_DI]
    mov     [rax + 0], rcx
    mov     rcx, [r14 + L_HCA_UP]
    mov     [rax + 8], rcx
    mov     rcx, [r14 + L_MIX]
    mov     [rax + 16], rcx
    mov     rcx, [r14 + L_OUT]
    mov     [rax + 24], rcx
    pop     r8                              ; n3
    pop     rdx                             ; g2t
    pop     rsi                             ; g01
    mov     [rax + 32], esi
    mov     [rax + 36], edx
    lea     rcx, [r12 + 64 + 8]             ; CPU->GPU barrier signal value
    mov     [rax + 40], rcx
    mov     dword [rax + 48], Q_DINJ * Q_HCD * 17 / 16
    mov     dword [rax + 52], Q_HCD * 224
    mov     [rax + 56], r15d
    mov     [rax + 60], r8d
    NOBAR
    pop     r15
    pop     r14
.nopf:
    ; wait for the CPU (a packet record with no kernel)
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    call    pk_add
    mov     dword [r9 + 32], PK_BARRIER
    mov     [r9 + 36], r13d
    lea     rcx, [r12 + 64]
    mov     [r9 + 40], rcx
    cmp     qword [hc_on], 0
    je      .plainadd
    mov     rax, [m_hy]
    mov     [ew_d], rax                     ; + the CPU's misses
    mov     edi, EW_MOECOMB                 ; GPU routed + shared
    ACTP    rsi, A_Y8
    ACTP    rdx, A_SHY
    ACTP    rcx, A_WTS
    ACTP    r8, A_OUT
    mov     r9d, Q_D
    vxorps  xmm0, xmm0, xmm0
    call    pk_ew
    mov     qword [ew_d], 0
    jmp     .pre_only
.plainadd:
    call    bake_moe_add
.pre_only:
    pop     r13
    pop     r12
    pop     rbx
    ret

; bake_layer(edi = layer): one layer up to its MoE output in A_OUT (no final
; combine). For a CPU expert layer in prefill mode, up to the handoff only.
bake_layer:
    push    r12
    push    r13
    mov     r12d, edi
    imul    r13, r12, L_SIZE
    lea     rax, [m_lw]
    add     r13, rax
    cmp     r12d, Q_PLE_LAYER
    jne     .no_ple
    call    bake_ple
.no_ple:
    mov     rdi, [r13 + L_HCA_N]
    mov     rsi, [r13 + L_HCA_DI]
    mov     rdx, [r13 + L_HCA_UP]
    mov     ecx, Q_DINJ
    call    pk_hcmix6
%ifdef Q4DBG
    mov     edi, r12d
    mov     esi, A_LI
    mov     edx, 260
    mov     ecx, Q_HCD + 7168
    call    pk_dbgc
%endif
    cmp     qword [r13 + L_RECR], 0
    je      .bake_attn
    mov     rdi, r13
    call    bake_gdn
    jmp     .bake_mixed
.bake_attn:
    mov     rdi, r13
    call    bake_qsa
.bake_mixed:
%ifdef Q4DBG
    mov     edi, r12d
    mov     esi, A_OUT
    mov     edx, Q_D
    mov     ecx, Q_HCD + 1024
    call    pk_dbgc
%endif
    call    pk_hccomb
    mov     rdi, [r13 + L_HCF_N]
    mov     rsi, [r13 + L_HCF_DI]
    mov     rdx, [r13 + L_HCF_UP]
    mov     ecx, Q_DINJ
    call    pk_hcmix6
%ifdef Q4DBG
    mov     edi, r12d
    mov     esi, A_X
    mov     edx, Q_D
    mov     ecx, Q_HCD + 3072
    call    pk_dbgc
%endif
    mov     rdi, r13
    cmp     r12, [m_expv]
    jae     .moe_cpu
    call    bake_moe
    jmp     .moe_done
.moe_cpu:
    mov     esi, r12d
    call    bake_moe_cpu
.moe_done:
%ifdef Q4DBG
    mov     edi, r12d
    mov     esi, A_OUT
    mov     edx, Q_D
    mov     ecx, Q_HCD + 5120
    call    pk_dbgc
%endif
%ifdef Q4DBG
    test    r12d, r12d
    jnz     .no_moedbg
%macro DBGP 3                               ; act offset, floats, float offset in records 40..42
    mov     edi, 40
    mov     esi, %1
    mov     edx, %2
    mov     ecx, %3
    call    pk_dbgc
%endmacro
    DBGP    A_GU8, 8192, 0
    DBGP    A_H8, 4096, 8192
    DBGP    A_Y8, 16384, 12288
    DBGP    A_SGU, 1024, 28672
    DBGP    A_SH, 512, 29696
    DBGP    A_SHY, 2048, 30208
    DBGP    A_WTS, 64, 32256
    DBGP    A_IDS, 64, 32320
    DBGP    A_RL, 512, 32384
.no_moedbg:
%endif
    pop     r13
    pop     r12
    ret

; bake_tail(): output hyper-connection, lm head and argmax into [m_P] + P_RES_*
bake_tail:
    push    rbx
    lea     rbx, [g_ctx]
    mov     rdi, [w_ohn]
    mov     rsi, [w_ohd]
    mov     rdx, [w_ohu]
    mov     ecx, 256
    call    pk_hcmix
    mov     edi, GGML_Q6_K
    mov     rsi, [w_out]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_LOGITS
    call    pk_gemv
    KD      rdi, argmax
    mov     esi, ARGMAX_GROUPS * 256
    mov     edx, 256
    mov     ecx, 64
    call    pk_add
    ACTP    rcx, A_LOGITS
    mov     [rax + 0], rcx
    ACTP    rcx, A_PV
    mov     [rax + 16], rcx
    ACTP    rcx, A_PI
    mov     [rax + 24], rcx
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     [rax + 32], ecx
    mov     dword [rax + 36], ARGMAX_GROUPS * 256
    KD      rdi, argmax
    mov     esi, 256
    mov     edx, 256
    mov     ecx, 64
    call    pk_add
    ACTP    rcx, A_PV
    mov     [rax + 0], rcx
    ACTP    rcx, A_PI
    mov     [rax + 8], rcx
    mov     rcx, [m_P]
    lea     rdx, [rcx + P_RES_V]
    mov     [rax + 16], rdx
    lea     rdx, [rcx + P_RES_I]
    mov     [rax + 24], rdx
    mov     dword [rax + 32], ARGMAX_GROUPS
    mov     dword [rax + 36], 256
    pop     rbx
    ret

; bake_moe_add(): A_OUT = shared expert (A_SHY) + routed sum from the CPU ([m_hy])
bake_moe_add:
    mov     edi, EW_ADDSG
    mov     rsi, [m_hy]
    ACTP    rdx, A_SHY
    ACTP    rcx, A_WTS
    ACTP    r8, A_OUT
    mov     r9d, Q_D
    vxorps  xmm0, xmm0, xmm0
    jmp     pk_ew

; bake_moe(rdi = layer): A_X -> A_OUT
bake_moe:
    push    rbx
    mov     rbx, rdi
    mov     edi, GGML_F16
    mov     rsi, [rbx + L_ROUT]
    mov     edx, 257
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_RL
    call    pk_gemv
    KD      rdi, moe_topk
    mov     esi, 32                         ; one wave
    mov     edx, 32
    xor     ecx, ecx
    call    pk_add
    ACTP    rcx, A_RL
    mov     [rax + 0], rcx
    ACTP    rcx, A_IDS
    mov     [rax + 8], rcx
    ACTP    rcx, A_WTS
    mov     [rax + 16], rcx
    ACTP    rcx, A_IDS
    mov     [rax + 24], rcx
    ACTP    rcx, A_WTS
    mov     [rax + 32], rcx
    mov     rdi, rbx
    mov     esi, 8
    call    bake_moe_routed
    jmp     .shared

; bake_moe_routed(rdi = layer): A_Y8[k] = expert ids[k] (A_X) through L_TAB
; esi = SWIGLU8 slots: 8, or 9 to take the shared expert's A_SGU -> A_SH too
bake_moe_routed:
    push    rbx
    push    r12
    push    r12
    mov     rbx, rdi
    mov     r12d, esi
    shl     r12d, 9
    ; routed gate|up: 8 slots x 1024 rows
    KD      rdi, gemv_iq4xs_moe
    mov     esi, 8 * 1024 * 8
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [rbx + L_TAB]
    mov     [rax + 0], rcx
    ACTP    rcx, A_IDS
    mov     [rax + 8], rcx
    ACTP    rcx, A_X
    mov     [rax + 16], rcx
    ACTP    rcx, A_H8                       ; fused SwiGLU -> A_H8[8][512]
    mov     [rax + 24], rcx
    mov     dword [rax + 32], 2
    mov     dword [rax + 36], Q_D
    mov     dword [rax + 40], 0
    mov     dword [rax + 44], 1024
    mov     dword [rax + 48], 0
    cmp     r12d, 9 * 512
    jne     .no_sgu
    mov     dword [gemv_acc], 512           ; shared gate|up + SwiGLU -> A_SH[512]
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_SGU]
    mov     edx, 1024
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_SH
    call    pk_gemv
    mov     dword [gemv_acc], 0
    NOBAR
.no_sgu:
    ; routed down: 8 slots x 2048 rows, K = 512
    KD      rdi, gemv_q4k_moe512
    mov     esi, 8 * 2048 * 4
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [rbx + L_TAB]
    add     rcx, 2048
    mov     [rax + 0], rcx
    ACTP    rcx, A_IDS
    mov     [rax + 8], rcx
    ACTP    rcx, A_H8
    mov     [rax + 16], rcx
    ACTP    rcx, A_Y8
    mov     [rax + 24], rcx
    mov     dword [rax + 32], 1
    mov     dword [rax + 36], 512
    mov     dword [rax + 40], 0
    mov     dword [rax + 44], 2048
    mov     dword [rax + 48], 512 * 4
    pop     r12
    pop     r12
    pop     rbx
    ret

bake_moe.shared:
    ; shared expert
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_SGU]
    mov     edx, 1024
    mov     ecx, Q_D
    ACTP    r8, A_X
    ACTP    r9, A_SGU
    call    pk_gemv
    KD      rdi, swiglu
    mov     esi, 512
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    ACTP    rcx, A_SGU
    mov     [rax + 0], rcx
    ACTP    rcx, A_SH
    mov     [rax + 8], rcx
    mov     dword [rax + 16], 512
    mov     edi, GGML_Q8_0
    mov     rsi, [rbx + L_SDN]
    mov     edx, Q_D
    mov     ecx, 512
    ACTP    r8, A_SH
    ACTP    r9, A_SHY
    call    pk_gemv
    mov     edi, EW_MOECOMB
    ACTP    rsi, A_Y8
    ACTP    rdx, A_SHY
    ACTP    rcx, A_WTS
    ACTP    r8, A_OUT
    mov     r9d, Q_D
    vxorps  xmm0, xmm0, xmm0
    call    pk_ew
    pop     rbx
    ret

; q4_run() -> rax = 0 | negative: send m_npk packets, ring once, serve the CPU
; expert layers in order when m_service is set, wait for the last packet
q4_run:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, [m_npk]
    mov     r15, [m_pk0]
    imul    r14, r15, PK_SIZE
    lea     rax, [m_pkts]
    add     r14, rax
.pk:
%ifdef Q4TS
    mov     rdi, r15
    call    q4_ts
%endif
    test    dword [r14 + 32], PK_BARRIER
    jz      .disp
%ifdef Q4DBG
    mov     edi, [r14 + 36]                 ; one packet at a time: serve it here
    xor     esi, esi
    call    q4_service
    test    rax, rax
    js      .out
%endif
    mov     rdi, [r14 + 40]
    call    kfd_enqueue_barrier
    test    rax, rax
    js      .out
    jmp     .next
.disp:
    xor     r9d, r9d
    cmp     r15, [m_pk0]
    jne     .notfirst
    mov     r9d, KQ_SYSTEM
.notfirst:
    lea     rax, [r15 + 1]
%ifdef Q4TS
    xor     eax, eax                        ; the closing timestamp signals instead
%endif
    cmp     rax, r13
%ifdef Q4DBG
    mov     r9d, KQ_SIGNAL | KQ_SYSTEM      ; one packet at a time
%else
    jne     .send
    or      r9d, KQ_SIGNAL | KQ_SYSTEM
%endif
.send:
    or      r9d, [r14 + 32]                 ; KQ_SYSTEM | KQ_CSIG of this packet
    mov     rax, [r14 + 40]
    mov     [kfd_csig], rax
    mov     rdi, [r14 + 0]
    mov     rsi, [r14 + 8]
    mov     edx, [r14 + 16]
    mov     ecx, [r14 + 20]
    mov     r8, [r14 + 24]
    call    kfd_enqueue
    test    rax, rax
    js      .out
%ifdef Q4DBG
%ifdef Q4KPROF
    call    kfd_now_ns
    mov     [kp_t0], rax
%endif
    call    kfd_submit
    mov     edi, 5000
    call    kfd_wait
%ifdef Q4KPROF
    push    rax
    call    kfd_now_ns
    sub     rax, [kp_t0]
    mov     rdx, [r14 + 0]                  ; key: kd offset | grid << 32
    sub     rdx, [m_code]
    mov     ecx, [r14 + 16]
    shl     rcx, 32
    or      rdx, rcx
    xor     ecx, ecx
.kpf:
    cmp     ecx, [kp_n]
    jae     .kpnew
    cmp     [kp_kd + rcx * 8], rdx
    je      .kpadd
    inc     ecx
    jmp     .kpf
.kpnew:
    mov     [kp_kd + rcx * 8], rdx
    inc     dword [kp_n]
.kpadd:
    add     [kp_ns + rcx * 8], rax
    inc     qword [kp_cnt + rcx * 8]
    pop     rax
%endif
    test    rax, rax
    jns     .next
    push    rax
    lea     rdi, [msg_hang]
    call    kfd_eputs
    mov     rdi, r15
    call    kfd_eputu
    lea     rdi, [msg_kd]
    call    kfd_eputs
    mov     rdi, [r14 + 0]
    sub     rdi, [m_code]
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
    pop     rax
    jmp     .out
%endif
.next:
    add     r14, PK_SIZE
    inc     r15
    cmp     r15, r13
    jb      .pk
%ifdef Q4TS
    mov     rdi, r15
    call    q4_ts
%endif
    call    kfd_submit
    cmp     qword [pf_async], 0
    je      .sync
    xor     eax, eax
    jmp     .out
.sync:
%ifndef Q4DBG
    cmp     qword [m_service], 0
    je      .wait
    mov     r12, [m_expv]
.svc:
    cmp     r12, Q_NL
    jae     .wait
    mov     edi, r12d
    mov     esi, 1
    call    q4_service
    test    rax, rax
    js      .out
    inc     r12
    jmp     .svc
%endif
.wait:
%ifdef Q4TS
    mov     edi, 20000
    call    kfd_wait
    push    rax
%ifdef Q4TSB
    call    q4_tsacc
%else
    call    q4_tsreport
%endif
    pop     rax
    jmp     .out
%endif
%ifdef Q4KPROF
    ; table: kd offset, launches, total us
    xor     r12d, r12d
.kpp:
    cmp     r12d, [kp_n]
    jae     .kpdone
    mov     rdi, [kp_kd + r12 * 8]
    mov     eax, edi
    shr     rdi, 32
    push    rdi
    mov     rdi, rax
    call    kfd_eputu
    lea     rdi, [msg_sp]
    call    kfd_eputs
    pop     rdi
    call    kfd_eputu
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [kp_cnt + r12 * 8]
    call    kfd_eputu
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [kp_ns + r12 * 8]
    shr     rdi, 10
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
    mov     qword [kp_ns + r12 * 8], 0
    mov     qword [kp_cnt + r12 * 8], 0
    inc     r12d
    jmp     .kpp
.kpdone:
%endif
%ifdef Q4PROF
    call    kfd_now_ns
    mov     [prof_tw], rax
%endif
    mov     edi, 20000
    call    kfd_wait
%ifdef Q4PROF
    push    rax
    call    kfd_now_ns
    sub     rax, [prof_tw]
    mov     [prof_tail], rax
    pop     rax
%endif
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%ifdef Q4TS
; q4_ts(rdi = index): a timestamp packet; the closing one (index = m_npk) signals
q4_ts:
    push    rbx
    mov     rbx, rdi
    mov     rax, rdi
    shl     rax, 6
    add     rax, [ts_arg]
    mov     rcx, [ts_buf]
    mov     [rax], rcx
    mov     [rax + 8], ebx
    mov     rsi, rax
    KD      rdi, tstamp
    mov     edx, 1
    mov     ecx, 1
    xor     r8d, r8d
    mov     r9d, KQ_SYSTEM
    cmp     rbx, [m_npk]
    jne     .go
    mov     r9d, KQ_SIGNAL | KQ_SYSTEM
.go:
    call    kfd_enqueue
    pop     rbx
    ret

; q4_tsreport: per (kd offset, grid) sums of ts[r + 1] - ts[r] (10 ns units -> us),
; CPU barrier records summed apart.
q4_tsreport:
    mov     dword [kp_n], 0
    mov     qword [ts_cpu], 0
    call    q4_tsacc
    jmp     q4_tsprint
; q4_tsacc: add the last run's packets [m_pk0, m_npk) to the table
q4_tsacc:
    push    rbx
    push    r12
    push    r13
    mov     r12, [m_pk0]
    imul    r13, r12, PK_SIZE
    lea     rax, [m_pkts]
    add     r13, rax
    xor     ebx, ebx                        ; CPU wait total
.r:
    cmp     r12, [m_npk]
    jae     .print
    mov     rax, [ts_buf]
    mov     rdx, [rax + r12 * 8 + 8]
    sub     rdx, [rax + r12 * 8]
    imul    rdx, rdx, 10                    ; ns
    test    dword [r13 + 32], PK_BARRIER
    jz      .k
    add     rbx, rdx
    jmp     .n
.k:
    mov     rax, rdx
    mov     rdx, [r13 + 0]
    sub     rdx, [m_code]
    mov     ecx, [r13 + 16]
    shl     rcx, 32
    or      rdx, rcx
    xor     ecx, ecx
.f:
    cmp     ecx, [kp_n]
    jae     .new
    cmp     [kp_kd + rcx * 8], rdx
    je      .add
    inc     ecx
    jmp     .f
.new:
    mov     [kp_kd + rcx * 8], rdx
    mov     qword [kp_ns + rcx * 8], 0
    mov     qword [kp_cnt + rcx * 8], 0
    inc     dword [kp_n]
.add:
    add     [kp_ns + rcx * 8], rax
    inc     qword [kp_cnt + rcx * 8]
.n:
    add     r13, PK_SIZE
    inc     r12
    jmp     .r
.print:
    add     [ts_cpu], rbx
    pop     r13
    pop     r12
    pop     rbx
    ret
q4_tsprint:
    push    rbx
    push    r12
    push    r13
    mov     rbx, [ts_cpu]
    xor     r12d, r12d
.p:
    cmp     r12d, [kp_n]
    jae     .done
    mov     rdi, [kp_kd + r12 * 8]
    mov     eax, edi
    shr     rdi, 32
    push    rdi
    mov     rdi, rax
    call    kfd_eputu
    lea     rdi, [msg_sp]
    call    kfd_eputs
    pop     rdi
    call    kfd_eputu
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [kp_cnt + r12 * 8]
    call    kfd_eputu
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [kp_ns + r12 * 8]
    shr     rdi, 10
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
    inc     r12d
    jmp     .p
.done:
    lea     rdi, [msg_tscpu]
    call    kfd_eputs
    mov     rdi, rbx
    shr     rdi, 10
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

; q4_service(edi = layer, esi = wait for the GPU first) -> rax = 0 | -1 (timeout)
; The GPU has written x, ids and weights to m_hx; run the experts on the CPU,
; put the sum in m_hy and release the GPU's barrier.
q4_service:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    imul    ebx, edi, 128
    add     rbx, [m_sigs]
%ifdef Q4PROF
    call    kfd_now_ns
    mov     [prof_t0], rax
%endif
    cmp     qword [ple_pend], 0
    je      .nople
    push    rsi
    push    rsi
    call    ple_finish
    pop     rsi
    pop     rsi
.nople:
    test    esi, esi
    jz      .run
    cmp     qword [rbx + 8], 0
    je      .run
    call    kfd_now_ns
    mov     r13, 5000000000                 ; 5 s deadline
    add     r13, rax
.spin:
    mov     ecx, 4096
.in:
    cmp     qword [rbx + 8], 0
    je      .run
    cmp     qword [hc_on], 0
    je      .nohw
    push    rcx
    push    rcx
    mov     edi, r12d
    call    hc_work                         ; uploads while the GPU works
    pop     rcx
    pop     rcx
    test    eax, eax
    jnz     .in
.nohw:
    pause
    dec     ecx
    jnz     .in
    call    kfd_now_ns
    cmp     rax, r13
    jb      .spin
    mov     rax, -1
    jmp     .out
.run:
%ifdef Q4PROF
    call    kfd_now_ns
    mov     rcx, rax
    sub     rax, [prof_t0]
    add     [prof_wait], rax
    cmp     r12, [m_expv]
    jne     .notfirst_prof
    mov     [prof_first], rax
.notfirst_prof:
    mov     [prof_t0], rcx
%endif
%ifdef Q4TRACE
    mov     rax, [m_hx]                     ; append layer, 8 picks to q4trace.bin
    mov     [tr_rec], r12d
    vmovdqu ymm0, [rax + 8192]
    vmovdqu [tr_rec + 4], ymm0
    vzeroupper
    mov     eax, 2
    lea     rdi, [tr_path]
    mov     esi, 0x441                      ; O_WRONLY | O_CREAT | O_APPEND
    mov     edx, 0x1a4
    syscall
    test    eax, eax
    js      .notr
    push    rax
    mov     edi, eax
    mov     eax, 1
    lea     rsi, [tr_rec]
    mov     edx, 36
    syscall
    pop     rdi
    mov     eax, 3
    syscall
.notr:
%endif
%ifdef Q4STATS
    mov     rax, [m_hx]                     ; count the picks: [layer][expert] u32
    xor     ecx, ecx
.st:
    mov     edx, [rax + 8192 + rcx * 4]
    and     edx, 255
    imul    r8d, r12d, 256
    add     edx, r8d
    lea     r8, [st_cnt]
    inc     dword [r8 + rdx * 4]
    inc     ecx
    cmp     ecx, 8
    jb      .st
    cmp     r12d, Q_NL - 1                  ; after the last layer of a step: dump
    jne     .nost
    mov     eax, 2
    lea     rdi, [st_path]
    mov     esi, 0x241                      ; O_WRONLY | O_CREAT | O_TRUNC
    mov     edx, 0x1a4
    syscall
    test    eax, eax
    js      .nost
    push    rax
    mov     edi, eax
    mov     eax, 1
    lea     rsi, [st_cnt]
    mov     edx, Q_NL * 256 * 4
    syscall
    pop     rdi
    mov     eax, 3
    syscall
.nost:
%endif
    xor     r13d, r13d                      ; picks served by the GPU cache
    cmp     qword [hc_on], 0
    je      .nopick
    mov     edi, r12d
    call    hc_pick
    mov     r13d, eax
.nopick:
    mov     rdi, [m_hx]
    mov     rsi, [m_hy]
    imul    edx, r12d, L_SIZE
    lea     rax, [m_lw]
    lea     rdx, [rax + rdx + L_CDESC]
    mov     ecx, r13d
    call    cm_layer
    mov     qword [rbx + 64 + 8], 0         ; CPU -> GPU
    cmp     qword [hc_on], 0
    je      .nolearn
    mov     edi, r12d
    mov     esi, r13d
    call    hc_learn
%ifdef HCSTAT
    cmp     r12d, Q_NL - 1
    jne     .nolearn
    lea     rdi, [msg_hcst]
    call    kfd_eputs
    mov     rdi, [hc_hits]
    call    kfd_eputu
    lea     rdi, [msg_sl]
    call    kfd_eputs
    mov     rdi, [hc_picks]
    call    kfd_eputu
    lea     rdi, [msg_sl]
    call    kfd_eputs
    mov     rdi, [hc_ups]
    call    kfd_eputu
    lea     rdi, [msg_sl]
    call    kfd_eputs
    mov     rax, [hc_tsc]
    xor     edx, edx
    mov     rcx, [hc_ups]
    test    rcx, rcx
    jnz     .ups
    inc     ecx
.ups:
    div     rcx
    mov     rdi, rax
    shr     rdi, 10
    call    kfd_eputu                        ; kcycles per upload
    lea     rdi, [msg_nl]
    call    kfd_eputs
%endif
.nolearn:
%ifdef Q4PROF
    call    kfd_now_ns
    sub     rax, [prof_t0]
    add     [prof_cpu], rax
%endif
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; gpu_reset_state(): zero GDN recurrent/conv states and PLE ring for a new conversation
; (preserves baked decode chain [0..DEC_PKTS) and VRAM expert cache).
gpu_reset_state:
    push    rbx
    push    r12
    push    r13
    push    qword [m_pk0]
    push    qword [m_npk]
    mov     qword [m_pk0], DEC_PKTS
    mov     qword [m_npk], DEC_PKTS
    mov     qword [m_service], 0
    mov     qword [ew_d], 0
    mov     qword [ew_pos], 0
    xor     r12d, r12d
.l:
    cmp     r12d, Q_NL
    jae     .ring
    imul    r13, r12, L_SIZE
    lea     rax, [m_lw]
    add     r13, rax
    cmp     qword [r13 + L_RECR], 0
    je      .ln
    mov     edi, EW_ZERO
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    mov     r8, [r13 + L_CST]
    mov     r9d, 3 * Q_HCD
    call    pk_ew
    mov     edi, EW_ZERO
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    mov     r8, [r13 + L_SST]
    mov     r9d, 32 * 128 * 128
    call    pk_ew
.ln:
    inc     r12d
    jmp     .l
.ring:
    mov     edi, EW_ZERO
    xor     esi, esi
    xor     edx, edx
    xor     ecx, ecx
    mov     r8, [m_ple_ring]
    mov     r9d, 9 * Q_HCD
    call    pk_ew
    call    q4_run
    push    rax
    mov     qword [qsa_ilist_done], 0
    pop     rax
    pop     qword [m_npk]
    pop     qword [m_pk0]
    pop     r13
    pop     r12
    pop     rbx
    ret

; ------------------------------------------------------------ decode step ---
; gpu_forward(edi = token, rsi = pos, edx = compute_logits) -> eax = argmax token
gpu_forward:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edx
    mov     edx, edi
    mov     ecx, esi
    mov     rdi, [m_P]
    mov     rsi, [m_xfer]
    mov     qword [ple_async], 0
%ifndef Q4DBG
    cmp     qword [m_expv], 0
    jne     .no_aple
    mov     qword [ple_async], 1
.no_aple:
%endif
    call    q4_prep
    mov     qword [ple_async], 0
    mov     rbx, [m_P]
    mov     r13, [m_npk_body]
    test    r12d, r12d
    jz      .count
    mov     r13, [g_gmod + GMOD_NUM_PKTS]
.count:
    mov     rcx, [m_expv]                   ; arm the CPU layers' signals
    mov     rdx, [m_sigs]
.arm:
    cmp     rcx, Q_NL
    jae     .armed
    imul    eax, ecx, 128
    mov     qword [rdx + rax + 8], 1
    mov     qword [rdx + rax + 64 + 8], 1
    inc     rcx
    jmp     .arm
.armed:
    mov     qword [m_service], 1
%ifdef Q4PROF
    mov     qword [prof_wait], 0
    mov     qword [prof_cpu], 0
    call    kfd_now_ns
    mov     [prof_start], rax
%endif
    mov     rax, [m_npk]
    push    rax
    mov     [m_npk], r13
    call    q4_run
    pop     rcx
    mov     [m_npk], rcx
    mov     qword [m_service], 0
%ifdef Q4PROF
    push    rax
    call    kfd_now_ns
    sub     rax, [prof_start]
    mov     rdi, rax
    shr     rdi, 10
    call    kfd_eputu                        ; step us
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [prof_tail]
    shr     rdi, 10
    call    kfd_eputu                        ; final wait
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [prof_first]
    shr     rdi, 10
    call    kfd_eputu                        ; GPU up to the first CPU layer
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [prof_wait]
    shr     rdi, 10
    call    kfd_eputu                        ; CPU waiting for the GPU
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [prof_cpu]
    shr     rdi, 10
    call    kfd_eputu                        ; CPU experts
%assign q 0
%rep 6
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [cm_prof + 8 * q]
    shr     rdi, 12                         ; ~us at 4 GHz
    call    kfd_eputu
    mov     qword [cm_prof + 8 * q], 0
%assign q q + 1
%endrep
    lea     rdi, [msg_nl]
    call    kfd_eputs
    pop     rax
%endif
    test    rax, rax
    js      .timeout
%ifdef Q4DBG
    call    dbg_write
%endif
    xor     eax, eax
    test    r12d, r12d
    jz      .out
    mov     eax, [rbx + P_RES_I]
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.timeout:
    lea     rdi, [msg_timeout]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 3
    syscall

; q4_prep(rdi = P block, rsi = xfer slot, edx = token, ecx = pos): per-token
; parameters (pos, RoPE tables) and the embedding | PLE embedding rows
q4_prep:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    mov     [rbx + P_TOK], edx
    mov     [rbx + P_POS], ecx
    lea     eax, [rcx + 1]
    mov     [rbx + P_N], eax
    lea     rdi, [rbx + P_COS]
    lea     rsi, [rbx + P_SIN]
    lea     rdx, [m_invf]
    mov     ecx, 32
    mov     r8d, [rbx + P_POS]
    call    compute_rope_cs
    lea     rdi, [rbx + P_COS2]
    lea     rsi, [rbx + P_SIN2]
    lea     rdx, [m_invf]
    mov     ecx, 32
    mov     r8d, [rbx + P_POS]
    sub     r8d, 3
    xor     eax, eax
    test    r8d, r8d
    cmovs   r8d, eax
    call    compute_rope_cs
    ; embedding row (Q5_K) and the PLE n-gram embedding, both on the CPU
    mov     rax, [m_tok]
    mov     edi, [rax + te.type]
    mov     rsi, [rax + te.dims]
    call    q4_rowbytes
    mov     ecx, [rbx + P_TOK]
    imul    rax, rcx
    mov     rcx, [m_tok]
    mov     rsi, [rcx + te.data]
    add     rsi, rax
    mov     rdx, r12
    mov     edi, [rcx + te.type]
    mov     rcx, [rcx + te.dims]
    call    kq_dequant_row
    lea     rax, [r12 + Q_D * 4]
    mov     [ple_dst], rax
    mov     edi, [rbx + P_TOK]
    mov     esi, [rbx + P_POS]
    call    ple_addrs
    cmp     qword [ple_async], 0
    je      .sync_ple
    mov     qword [ple_pend], 1
    sfence                                  ; flush tok_emb before GPU launch
    jmp     .prep_done
.sync_ple:
    call    ple_finish
.prep_done:
    pop     r12
    pop     rbx
    ret

; gpu_prefill_batch(rdi = token ids, rsi = n, rdx = first pos, ecx = compute_logits)
; -> eax = next token when compute_logits. Chunks of up to PF_T tokens; see pf_chunk.
gpu_prefill_batch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
%ifdef Q4TS
%ifndef Q4TSB
    jmp     .serial
%endif
%endif
%ifdef Q4DBG
    jmp     .serial
%endif
    ; decode pointers out of the way: pf_slot repoints them per token
    mov     rax, [m_slot]
    mov     [pf_sv], rax
    mov     rax, [m_P]
    mov     [pf_sv + 8], rax
    mov     rax, [m_xfer]
    mov     [pf_sv + 16], rax
    mov     rax, [m_hx]
    mov     [pf_sv + 24], rax
    mov     rax, [m_hy]
    mov     [pf_sv + 32], rax
    push    qword [m_npk]
    sub     rsp, 8
    mov     qword [m_pk0], DEC_PKTS
    mov     qword [pf_mode], 1
    mov     qword [m_service], 0
    mov     [pf_totn], r12
    xor     r15d, r15d
.chunk:
    test    r12, r12
    jz      .cdone
    mov     esi, PF_T
    cmp     r12, rsi
    cmovb   esi, r12d
    xor     ecx, ecx
    cmp     r12, rsi
    cmove   ecx, r14d                       ; logits only after the last chunk
    mov     [rsp], rsi
    mov     rdi, rbx
    mov     rdx, r13
    call    pf_chunk
    mov     r15d, eax
    mov     rsi, [rsp]
    lea     rbx, [rbx + rsi * 4]
    add     r13, rsi
    sub     r12, rsi
    jmp     .chunk
.cdone:
%ifdef Q4TSB
    call    q4_tsprint
%endif
%ifdef Q4PROF
    mov     rdi, [pf_tg]
    shr     rdi, 20
    call    kfd_eputu                        ; prefill: GPU ms
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [pf_tc]
    shr     rdi, 20
    call    kfd_eputu                        ; CPU experts ms
%assign q 0
%rep 6
    lea     rdi, [msg_sp]
    call    kfd_eputs
    mov     rdi, [cb_prof + 8 * q]
%if q < 4
    shr     rdi, 22                         ; ~ms at 4.2 GHz
%endif
    call    kfd_eputu
%assign q q + 1
%endrep
    lea     rdi, [msg_nl]
    call    kfd_eputs
%endif
    add     rsp, 8
    pop     qword [m_npk]
    mov     qword [m_pk0], 0
    mov     qword [pf_mode], 0
    mov     rax, [pf_sv]
    mov     [m_slot], rax
    mov     rax, [pf_sv + 8]
    mov     [m_P], rax
    mov     rax, [pf_sv + 16]
    mov     [m_xfer], rax
    mov     rax, [pf_sv + 24]
    mov     [m_hx], rax
    mov     rax, [pf_sv + 32]
    mov     [m_hy], rax
    cmp     qword [hc_on], 0
    je      .nowarm
    cmp     qword [pf_totn], 64
    jb      .nowarm
    call    hc_pf_warm
.nowarm:
    mov     eax, r15d
    jmp     .out
.serial:
    xor     r15d, r15d
    xor     eax, eax
.tok:
    cmp     r15, r12
    jae     .out
    mov     edi, [rbx + r15 * 4]
    lea     rsi, [r13 + r15]
    xor     edx, edx
    lea     rax, [r15 + 1]
    cmp     rax, r12
    cmove   edx, r14d
    call    gpu_forward
    inc     r15
    jmp     .tok
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pf_slot(edi = token slot, esi = sub-batch index): point the bake globals at
; that token's buffers
pf_slot:
    imul    rcx, rsi, WK_BYTES
    add     rcx, [pf_wk]
    sub     rcx, PT_BYTES
    mov     [m_wslot], rcx
    mov     eax, edi
    imul    rcx, rax, PT_BYTES
    add     rcx, [pf_tokb]
    mov     [m_slot], rcx
    mov     rcx, rax
    shl     rcx, 12
    add     rcx, [pf_P]
    mov     [m_P], rcx
    imul    rcx, rax, PF_SLOT_XF
    add     rcx, [pf_xf]
    mov     [m_xfer], rcx
    imul    rcx, rax, PF_SLOT_HX
    add     rcx, [pf_hx]
    mov     [m_hx], rcx
    imul    rcx, rax, PF_SLOT_HY
    add     rcx, [pf_hy]
    mov     [m_hy], rcx
    ret

; pf_flush(): run the baked prefill records and start a new sub-chain
pf_flush:
    mov     rax, [m_npk]
    cmp     rax, DEC_PKTS
    jbe     .r
%ifdef Q4PROF
    call    kfd_now_ns
    sub     [pf_tg], rax
%endif
    call    q4_run
    test    rax, rax
    js      .timeout
%ifdef Q4PROF
    call    kfd_now_ns
    add     [pf_tg], rax
%endif
    mov     qword [m_npk], DEC_PKTS
.r:
    ret
.timeout:
    lea     rdi, [msg_timeout]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 3
    syscall

; pf_go(): send the baked records without waiting (pf_join waits)
pf_go:
%ifdef Q4TSB
    jmp     pf_flush
%endif
    cmp     qword [m_npk], DEC_PKTS
    jbe     .r
    mov     qword [pf_async], 1
    call    q4_run
    mov     qword [pf_async], 0
    test    rax, rax
    js      pf_flush.timeout
    mov     qword [pf_inflight], 1
    mov     qword [m_npk], DEC_PKTS
.r:
    ret

pf_join:
    cmp     qword [pf_inflight], 0
    je      .r
%ifdef Q4PROF
    call    kfd_now_ns
    sub     [pf_tg], rax
%endif
    mov     edi, 20000
    call    kfd_wait
    test    rax, rax
    js      pf_flush.timeout
%ifdef Q4PROF
    call    kfd_now_ns
    add     [pf_tg], rax
%endif
    mov     qword [pf_inflight], 0
.r:
    ret

; pf_cpu_pend(): the pending CPU expert layer for its tokens
pf_cpu_pend:
    mov     rax, [pf_pend]
    cmp     rax, -1
    je      .r
    mov     rdi, [pf_pr0]
    imul    rdi, rdi, PF_SLOT_HX
    add     rdi, [pf_hx]
    mov     rsi, [pf_pr0]
    imul    rsi, rsi, PF_SLOT_HY
    add     rsi, [pf_hy]
    imul    edx, eax, L_SIZE
    lea     rcx, [m_lw]
    lea     rdx, [rcx + rdx + L_CDESC]
    mov     rcx, [pf_pr1]
    sub     rcx, [pf_pr0]
%ifdef Q4PROF
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    call    kfd_now_ns
    sub     [pf_tc], rax
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
%endif
    call    cm_batch
    mov     edi, [pf_pend]
    call    hc_pf_learn
%ifdef Q4PROF
    call    kfd_now_ns
    add     [pf_tc], rax
%endif
    mov     qword [pf_pend], -1
.r:
    ret

; pf_room(): flush when the sub-chain cannot take another token's layer
pf_room:
    cmp     qword [m_npk], DEC_PKTS + PF_PKMAX - 160
    jae     pf_flush
    ret

; pf_emit(): the staged sub-batch into the chain, segment by segment: the
; markers before segment s as multi-token GEMVs, then every token's records
; of segment s (token order). A segment's first record keeps its barrier.
pf_emit:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    ; every token must have baked the same graph
    mov     eax, [pf_nseg]
    mov     edx, [pf_nmk]
    xor     ecx, ecx
.chk:
    cmp     rcx, [pf_nb]
    jae     .chkd
    cmp     eax, [pf_nseg + rcx * 4]
    jne     .mis
    cmp     edx, [pf_nmk + rcx * 4]
    jne     .mis
    inc     ecx
    jmp     .chk
.chkd:
    xor     r12d, r12d                      ; segment
.seg:
    cmp     r12d, [pf_nseg]
    jae     .done
    ; markers whose boundary is this segment
    xor     r13d, r13d
.mk:
    cmp     r13d, [pf_nmk]
    jae     .mkd
    mov     rdi, r13
    shl     rdi, 6
    lea     rax, [pf_mk]
    add     rdi, rax                        ; token 0's marker
    cmp     [rdi + 12], r12d
    jne     .mkn
    mov     rsi, rdi
    cmp     qword [pf_nb], 1
    jbe     .one
    add     rsi, PF_MAXMK * 64              ; token 1's marker: strides
.one:
    call    pf_gemm
.mkn:
    inc     r13d
    jmp     .mk
.mkd:
    ; same record count for every token: record r of all tokens, then r + 1
    imul    rax, r12, 8
    lea     rcx, [pf_seg]
    mov     rbx, [rcx + rax + 8]
    sub     rbx, [rcx + rax]                ; records of token 0
    mov     edx, 1
.cnt:
    cmp     rdx, [pf_nb]
    jae     .col0
    imul    rax, rdx, (PF_MAXSEG + 1) * 8
    add     rax, rcx
    mov     rsi, [rax + r12 * 8 + 8]
    sub     rsi, [rax + r12 * 8]
    cmp     rsi, rbx
    jne     .torder
    inc     edx
    jmp     .cnt
.col0:
    xor     r13d, r13d                      ; record
.col:
    cmp     r13, rbx
    jae     .tkd
    call    pf_room
    xor     ebp, ebp                        ; token
.ct:
    cmp     rbp, [pf_nb]
    jae     .ctd
    imul    rax, rbp, (PF_MAXSEG + 1) * 8
    lea     rcx, [pf_seg]
    add     rax, rcx
    mov     r14, [rax + r12 * 8]
    add     r14, r13                        ; the staged record
    mov     rax, [m_npk]
    imul    rdi, rax, PK_SIZE
    lea     rcx, [m_pkts]
    add     rdi, rcx
    imul    rsi, r14, PK_SIZE
    add     rsi, rcx
    vmovdqu ymm0, [rsi]
    vmovdqu xmm1, [rsi + 32]
    vmovdqu [rdi], ymm0
    vmovdqu [rdi + 32], xmm1
    shl     rax, 6
    add     rax, [m_karg]
    mov     rdx, r14
    shl     rdx, 6
    add     rdx, [m_karg]
    vmovdqu ymm0, [rdx]
    vmovdqu ymm1, [rdx + 32]
    vmovdqu [rax], ymm0
    vmovdqu [rax + 32], ymm1
    mov     [rdi + 8], rax
    test    rbp, rbp
    jnz     .cto
    test    r13, r13
    jnz     .cnx
    and     dword [rdi + 32], ~KQ_NOBAR     ; the segment's first record waits
    jmp     .cnx
.cto:
    test    dword [rdi + 32], KQ_SERIAL
    jz      .cfree
    and     dword [rdi + 32], ~KQ_NOBAR     ; after the token before it
    jmp     .cnx
.cfree:
    or      dword [rdi + 32], KQ_NOBAR      ; beside the other tokens' copies
.cnx:
    inc     qword [m_npk]
    inc     rbp
    jmp     .ct
.ctd:
    inc     r13
    jmp     .col
.torder:
    xor     r13d, r13d                      ; token
.tk:
    cmp     r13, [pf_nb]
    jae     .tkd
    imul    rax, r13, (PF_MAXSEG + 1) * 8
    lea     rcx, [pf_seg]
    add     rax, rcx
    mov     r14, [rax + r12 * 8]            ; first staged record
    mov     r15, [rax + r12 * 8 + 8]        ; end
    mov     ebx, 1                          ; first record of the segment
.rec:
    cmp     r14, r15
    jae     .recd
    mov     rax, [m_npk]
    imul    rdi, rax, PK_SIZE
    lea     rcx, [m_pkts]
    add     rdi, rcx
    imul    rsi, r14, PK_SIZE
    add     rsi, rcx
    vmovdqu ymm0, [rsi]
    vmovdqu xmm1, [rsi + 32]
    vmovdqu [rdi], ymm0
    vmovdqu [rdi + 32], xmm1
    shl     rax, 6
    add     rax, [m_karg]
    mov     rdx, r14
    shl     rdx, 6
    add     rdx, [m_karg]
    vmovdqu ymm0, [rdx]
    vmovdqu ymm1, [rdx + 32]
    vmovdqu [rax], ymm0
    vmovdqu [rax + 32], ymm1
    mov     [rdi + 8], rax                  ; its kernarg moved with it
    test    ebx, ebx
    jz      .keep
    and     dword [rdi + 32], ~KQ_NOBAR
.keep:
    xor     ebx, ebx
    inc     qword [m_npk]
    inc     r14
    jmp     .rec
.recd:
    call    pf_room
    inc     r13
    jmp     .tk
.tkd:
    inc     r12d
    jmp     .seg
.done:
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mis:
    lea     rdi, [msg_pfmis]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 6
    syscall

; pf_gemm(rdi = token 0's marker, rsi = token 1's marker): the marker's GEMV
; (or hcup) for all [pf_nb] tokens, 4 per launch; strides from the two tokens'
; pointers
pf_gemm:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, [rsi + 24]
    sub     r12, [rbx + 24]                 ; p0 stride
    mov     r13, [rsi + 32]
    sub     r13, [rbx + 32]                 ; p1 stride
    mov     rbp, [rsi + 40]
    sub     rbp, [rbx + 40]                 ; p2 stride
    xor     r14d, r14d                      ; first token of the launch
.g:
    cmp     r14, [pf_nb]
    jae     .d
    call    pf_room
    mov     r15, [pf_nb]
    sub     r15, r14
    mov     eax, 4
    cmp     r15, rax
    cmova   r15, rax                        ; tokens in this launch
    mov     eax, [rbx]
    cmp     eax, PF_HCUP
    je      .hcup
    cmp     eax, GGML_Q8_0
    je      .q8
    cmp     eax, GGML_Q5_K
    je      .q5
    KD      rdi, gemv_f32_mt
    cmp     eax, GGML_F16
    jne     .nf16
    KD      rdi, gemv_f16_mt
.nf16:
    cmp     eax, GGML_BF16
    jne     .nbf
    KD      rdi, gemv_bf16_mt
.nbf:
    mov     esi, [rbx + 4]
    shl     esi, 5                          ; a wave per row
    call    .add
    jmp     .n
.q8:
    KD      rdi, gemv_q8_mt
    jmp     .qk
.q5:
    KD      rdi, gemv_q5k_mt
.qk:
    mov     esi, [rbx + 4]
    shl     esi, 3
    call    .add
    mov     r9d, [rbx + 4]
    mov     ecx, [rbx + 8]
    imul    r9, rcx                         ; N * K
    mov     r8, [rbx + 16]
    cmp     dword [rbx], GGML_Q5_K
    je      .k5
    add     r8, r9
    mov     [rax + 8], r8                   ; f16 scales
    jmp     .n
.k5:
    mov     r10, r9
    shr     r10, 1
    add     r8, r10
    mov     [rax + 8], r8                   ; QH
    mov     r10, r9
    shr     r10, 3
    add     r8, r10
    mov     [rax + 48], r8                  ; S
    mov     r10, r9
    shr     r10, 4
    add     r8, r10
    mov     [rax + 56], r8                  ; D
    jmp     .n
.hcup:
    KD      rdi, hcup_mt
    mov     esi, Q_D * 32
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [rbx + 16]
    mov     [rax + 0], rcx                  ; U
    mov     rcx, r12
    imul    rcx, r14
    add     rcx, [rbx + 24]
    mov     [rax + 8], rcx                  ; li
    mov     rcx, r13
    imul    rcx, r14
    add     rcx, [rbx + 32]
    mov     [rax + 16], rcx                 ; xn
    mov     rcx, rbp
    imul    rcx, r14
    add     rcx, [rbx + 40]
    mov     [rax + 24], rcx                 ; out
    mov     ecx, [f_quarter]
    mov     [rax + 32], ecx
    mov     [rax + 36], ecx
    mov     [rax + 40], r12d
    mov     [rax + 44], r13d
    mov     [rax + 48], ebp
    mov     [rax + 52], r15d
.n:
    add     r14, 4
    jmp     .g
.d:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
; .add(rdi = kd, esi = grid) -> rax = karg with W, x, y, K, ntok and strides
.add:
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [rbx + 16]
    mov     [rax + 0], rcx                  ; W0
    mov     rcx, r12
    imul    rcx, r14
    add     rcx, [rbx + 24]
    mov     [rax + 16], rcx                 ; x of token r14
    mov     rcx, r13
    imul    rcx, r14
    add     rcx, [rbx + 32]
    mov     [rax + 24], rcx
    mov     ecx, [rbx + 8]
    mov     [rax + 32], ecx                 ; K
    mov     [rax + 36], r15d                ; tokens in this launch
    mov     [rax + 40], r12d
    mov     [rax + 44], r13d
    ret

; pf_chunk(rdi = ids, esi = n <= PF_T, rdx = first pos, ecx = logits) -> eax
; Layer by layer: the GPU runs the layer for every token (in token order, so
; the recurrent states and caches see them in sequence); for a CPU expert
; layer it stops at the handoff, the CPU runs the experts of all n tokens at
; once (cm_batch: each picked expert is read once), then the next sub-chain
; starts with the tokens' MoE combines.
pf_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13, rdx
    mov     r14d, ecx
    mov     [pf_n], r12
    xor     ebp, ebp
.prep:
    cmp     ebp, r12d
    jae     .prepd
    mov     rdi, rbp
    shl     rdi, 12
    add     rdi, [pf_P]
    imul    rsi, rbp, PF_SLOT_XF
    add     rsi, [pf_xf]
    mov     edx, [rbx + rbp * 4]
    lea     rcx, [r13 + rbp]
    call    q4_prep
    inc     ebp
    jmp     .prep
.prepd:
    mov     qword [m_npk], DEC_PKTS
    xor     ebp, ebp
.emb:
    cmp     ebp, r12d
    jae     .embd
    mov     edi, ebp
    xor     esi, esi
    call    pf_slot
    mov     edi, EW_BCAST4                  ; res = 4 copies of the embedding
    mov     rsi, [m_xfer]
    xor     edx, edx
    xor     ecx, ecx
    ACTP    r8, A_RES
    mov     r9d, Q_D
    vxorps  xmm0, xmm0, xmm0
    call    pk_ew
    call    pf_room
    inc     ebp
    jmp     .emb
.embd:
    mov     qword [pf_pend], -1
    xor     r15d, r15d                      ; layer
.layer:
    cmp     r15d, Q_NL
    jae     .last
    mov     qword [pf_half], 0
.half:
    ; the chunk's two halves [0, h) and [h, n), h = (n + 1) / 2, pipelined:
    ; the GPU runs (layer, half) while the CPU runs the experts of the step
    ; before it
    lea     eax, [r12 + 1]
    shr     eax, 1
    xor     ecx, ecx
    mov     edx, eax
    cmp     qword [pf_half], 0
    je      .hr
    mov     ecx, eax
    mov     edx, r12d
.hr:
    mov     [pf_r0], rcx
    mov     [pf_r1], rdx
    cmp     ecx, edx
    jae     .hnext
    mov     ebp, ecx                        ; first token of the sub-batch
.sb:
    cmp     rbp, [pf_r1]
    jae     .tokd
    mov     rax, [pf_r1]
    sub     eax, ebp
    mov     ecx, PF_W
    cmp     eax, ecx
    cmova   eax, ecx
    mov     [pf_nb], rax
    ; stage every token's records of this layer, big GEMVs as markers
    mov     rax, [m_npk]
    mov     [pf_cpos], rax
    mov     qword [m_npk], PF_STG0
    mov     qword [pf_collect], 1
    xor     r8d, r8d
.stg:
    cmp     r8, [pf_nb]
    jae     .stgd
    mov     [pf_j], r8
    lea     edi, [rbp + r8]
    mov     esi, r8d
    call    pf_slot
    mov     rcx, [pf_j]
    mov     qword [pf_mknpk], -1
    mov     dword [pf_nseg + rcx * 4], 1
    mov     dword [pf_nmk + rcx * 4], 0
    imul    rdx, rcx, (PF_MAXSEG + 1) * 8
    lea     rax, [pf_seg]
    mov     rdi, [m_npk]
    mov     [rax + rdx], rdi                ; segment 0 starts here
    test    r15d, r15d
    jz      .nopost
    lea     eax, [r15 - 1]
    cmp     rax, [m_expv]
    jb      .nopost
    call    bake_moe_add                    ; finish the previous CPU layer
    call    pk_hccomb
.nopost:
    mov     edi, r15d
    call    bake_layer
    cmp     r15, [m_expv]
    jae     .cpu
    call    pk_hccomb
.cpu:
    mov     rcx, [pf_j]
    mov     eax, [pf_nseg + rcx * 4]
    imul    rdx, rcx, (PF_MAXSEG + 1) * 8
    lea     r8, [pf_seg]
    add     rdx, r8
    mov     rdi, [m_npk]
    mov     [rdx + rax * 8], rdi            ; end of the last segment
    cmp     rdi, PF_STG0 + PF_STGMAX - 128
    jae     .stgover
    lea     r8, [rcx + 1]
    jmp     .stg
.stgover:
    lea     rdi, [msg_pfover]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 6
    syscall
.stgd:
    mov     qword [pf_collect], 0
    mov     qword [pf_mknpk], -1
    mov     rax, [pf_cpos]
    mov     [m_npk], rax
    call    pf_emit
    add     rbp, [pf_nb]
    jmp     .sb
.tokd:
    ; this step's combines read the experts of (layer - 1, same half): run them
    ; first if they are still pending
    mov     rax, [pf_pend]
    cmp     rax, -1
    je      .go
    lea     ecx, [r15 - 1]
    cmp     rax, rcx
    jne     .go
    mov     rax, [pf_pr0]
    cmp     rax, [pf_r0]
    jne     .go
    call    pf_cpu_pend
.go:
    call    pf_go
    call    pf_cpu_pend                     ; overlaps the GPU
    call    pf_join
    cmp     r15, [m_expv]
    jb      .hnext
    mov     [pf_pend], r15
    mov     rax, [pf_r0]
    mov     [pf_pr0], rax
    mov     rax, [pf_r1]
    mov     [pf_pr1], rax
.hnext:
    inc     qword [pf_half]
    cmp     qword [pf_half], 2
    jb      .half
    inc     r15d
    jmp     .layer
.last:
    call    pf_cpu_pend
    mov     eax, Q_NL - 1
    cmp     rax, [m_expv]
    jb      .tail
    xor     ebp, ebp
.lpost:
    cmp     ebp, r12d
    jae     .tail
    mov     edi, ebp
    xor     esi, esi
    call    pf_slot
    call    bake_moe_add
    call    pk_hccomb
    call    pf_room
    inc     ebp
    jmp     .lpost
.tail:
    xor     eax, eax
    test    r14d, r14d
    jz      .run
    lea     edi, [r12 - 1]
    xor     esi, esi
    call    pf_slot
    call    bake_tail
.run:
    call    pf_flush
    xor     eax, eax
    test    r14d, r14d
    jz      .out
    lea     eax, [r12 - 1]
    shl     rax, 12
    add     rax, [pf_P]
    mov     eax, [rax + P_RES_I]
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%include "q4_hcache.inc"
