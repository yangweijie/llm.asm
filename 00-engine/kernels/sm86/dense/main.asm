; ============================================================================
; main.asm - Pure x86-64 NASM + Hand-Assembled SM86 SASS GPU LLM Engine CLI
;            Zero libc. Zero libcuda.so. Zero nvcc. Zero ptxas.
;
; Usage:
;   ./asm-llm-gpu -m model-fp16s.asmbin [-p "prompt" | -f prompt.txt] [-n 64] [--gpu 0]
;                 [--max-seq 2048] [--raw] [--think] [--tokens]
; ============================================================================

bits 64
default rel
%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"      ; x86-64 baseline build: VEX scalar forms -> SSE2
%endif

%include "constants.inc"

extern sys_mmap_anon, sys_munmap, sys_fstat, sys_close
extern gg_im_end, gg_newline, str_len
extern kv_fp16
%ifdef SASS_SM120
extern pp_serial
%endif
extern gg_arch, gg_encode_prompt
extern g_ctx
extern g_gpu
extern gpu_model_init
extern gpu_forward
extern gpu_prefill_batch
extern g_gmod
extern tok_build_chat_prompt
extern tok_write_stdout
extern sys_clock_ns
extern sys_exit_group
extern str_eq
extern sample_temp, sample_init, sample_clear, sample_remember, sample_next, sample_parse_arg
extern parse_u64
extern write_cstr
extern write_u64
extern write_f64_2dp

section .rodata
opt_chat: db "--chat",0
opt_serve_abi: db "--serve-abi",0
opt_model_long: db "--model",0
opt_tg: db "--bench-tg",0
cmd_clear: db "/clear",0
cmd_stats: db "/stats",0
cmd_quit: db "/quit",0
cmd_exit: db "/exit",0
msg_turn: db 10,"> ",0
msg_full: db "Context limit reached. Use /clear or increase --max-seq.",10,0
msg_large: db "Input line is too long.",10,0
msg_state: db "KV ",0
msg_slash: db "/",0
msg_pp: db "  prefill ",0
msg_tg: db " tok/s  decode ",0
msg_tps: db " tok/s",10,0
msg_input_ids: db "Prompt token IDs: ",0
opt_half: db "--kv-fp16",0
opt_full: db "--kv-fp32",0
opt_m:          db "-m", 0
opt_p:          db "-p", 0
opt_f:          db "-f", 0
opt_n:          db "-n", 0
opt_gpu:        db "--gpu", 0
opt_maxseq:     db "--max-seq", 0
opt_raw:        db "--raw", 0
opt_think:      db "--think", 0
opt_tokens:     db "--tokens", 0
opt_serial:     db "--pp-serial", 0
opt_bench_pp:   db "--bench-pp", 0
opt_help:       db "-h", 0
opt_help2:      db "--help", 0

def_prompt:     db "Explain in 2 short sentences what x86-64 assembly is.", 0

%ifdef GFX1201
msg_usage: db "Usage: asm-llm-rdna4 -m MODEL.gguf [-p TEXT | -f FILE] [-n N] [--gpu N] [--max-seq N]",10
%elifdef QWEN4
msg_usage: db "Usage: asm-llm-qwen4 -m MODEL.gguf [-p TEXT | -f FILE] [-n N] [--gpu N] [--max-seq N]",10
%elifdef GFX1100
msg_usage: db "Usage: asm-llm-rdna3 -m MODEL.gguf [-p TEXT | -f FILE] [-n N] [--gpu N] [--max-seq N]",10
%elifdef RDNA2
msg_usage: db "Usage: asm-llm-rdna2 -m MODEL.gguf [-p TEXT | -f FILE] [-n N] [--gpu N] [--max-seq N]",10
%else
msg_usage: db "Usage: asm-llm-gpu -m MODEL.gguf|MODEL.asmbin [-p TEXT | -f FILE] [-n N] [--gpu N] [--max-seq N]",10
%endif
%ifdef GFX1201
           db "       [--chat] [--raw] [--think] [--tokens] [--bench-pp N] [--bench-tg N]",10,0
%else
           db "       [--chat] [--raw] [--think] [--tokens] [--kv-fp16|--kv-fp32] [--pp-serial] [--bench-pp N] [--bench-tg N]",10
           db "       [--temp T] [--top-k K] [--top-p P] [--seed S] [--repeat-penalty R]",10,0
%endif
%ifdef GFX1201
msg_banner:     db "=== llm.asm: Pure x86-64 NASM + Hand-Assembled AMD RDNA4 (gfx1201) ===", 10
                db "    Zero ROCm | Zero libc | Zero LLVM at build time | Direct amdkfd AQL queue", 10, 0
%elifdef GFX1100
msg_banner:     db "=== llm.asm: Pure x86-64 NASM + Hand-Assembled AMD RDNA3 (gfx1100) ===", 10
                db "    Zero ROCm | Zero libc | Zero LLVM at build time | Direct amdkfd AQL queue", 10, 0
%elifdef RDNA2
msg_banner:     db "=== llm.asm: Pure x86-64 NASM + Hand-Assembled AMD RDNA2 (gfx1032) ===", 10
                db "    Zero ROCm | Zero libc | Zero LLVM at build time | Direct amdkfd AQL queue", 10, 0
%else
msg_banner:     db "=== llm.asm Phase 07: Pure x86-64 NASM + Hand-Assembled Ampere SM86 SASS ===", 10
                db "    Zero libcuda.so | Zero libc | Zero nvcc/ptxas | Direct NVRM+GPFIFO+QMDv03_00", 10, 0
%endif
msg_load_ok:    db "[OK] Loaded model into VRAM + baked ", 0
%ifdef GFX1201
msg_load_qmds:  db "-packet AQL graph (", 0
%else
msg_load_qmds:  db "-QMD chained GPU graph (", 0
%endif
msg_ms_end:     db " ms)", 10, 0
msg_load_err:   db "[FAIL] gpu_model_init failed: err=", 0
msg_file_err:   db "[FAIL] Cannot read prompt file: ", 0
%ifdef GFX1201
msg_rm_err:     db " kfdStep=", 0
%else
msg_rm_err:     db " rmStatus=", 0
%endif
msg_prompt_tok: db "[..] Prompt tokens: ", 0
msg_sep:        db 10, "--- Output ---", 10, 0
%ifdef GFX1201
msg_stats1:     db 10, "--- Perf (RDNA4 gfx1201, hand-assembled, 0 ROCm) ---", 10, "Prefill: ", 0
%elifdef GFX1100
msg_stats1:     db 10, "--- Perf (RDNA3 gfx1100, hand-assembled, 0 ROCm) ---", 10, "Prefill: ", 0
%elifdef RDNA2
msg_stats1:     db 10, "--- Perf (RDNA2 gfx1032, hand-assembled, 0 ROCm) ---", 10, "Prefill: ", 0
%else
msg_stats1:     db 10, "--- Perf (RTX 3090, pure SM86 SASS, 0 libcuda) ---", 10, "Prefill: ", 0
%endif
msg_stats2:     db " tok in ", 0
msg_stats3:     db " ms (", 0
msg_stats4:     db " tok/s)", 10, "Decode:  ", 0
msg_stats5:     db " tok/s)", 10, 0
msg_tok_hdr:    db "Gen token IDs: ", 0
msg_sp:         db " ", 0
msg_nl:         db 10, 0

align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0

section .bss
alignb 8
%define CHAT_LINE_BYTES (1<<20)
chat_line: resb CHAT_LINE_BYTES
input_buf: resb 4096
input_pos: resq 1
input_end: resq 1
cfg_chat: resq 1
cfg_serve_abi: resq 1
cfg_maxseq_set: resq 1
cfg_kv_set: resq 1
cfg_bench_tg: resq 1
kv_pos: resq 1
turn_limit: resq 1
last_pp: resq 1
last_tg: resq 1
cfg_model:      resq 1
cfg_prompt:     resq 1
cfg_max_gen:    resq 1
cfg_gpu_idx:    resq 1
cfg_max_seq:    resq 1
cfg_raw:        resq 1
cfg_think:      resq 1
cfg_print_toks: resq 1
cfg_pp_serial:  resq 1
cfg_bench_pp:   resq 1

section .text
global _start

_start:
    ; Linux ELF entry: [rsp] = argc, [rsp+8] = argv[0], ...
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; 16-byte stack alignment

    ; Defaults
    mov     qword [rel cfg_model], 0
    lea     rax, [rel def_prompt]
    mov     [rel cfg_prompt], rax
    mov     qword [rel cfg_max_gen], 64
    mov     qword [rel cfg_gpu_idx], 0
    mov     qword [rel cfg_max_seq], 2048
    mov     qword [rel cfg_raw], 0
    mov     qword [rel cfg_think], 0
    mov     qword [rel cfg_print_toks], 0
    mov     qword [rel cfg_pp_serial], 0
    mov     qword [rel cfg_bench_pp], 0

    ; Parse CLI args
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jae     .args_done
    mov     r14, [r13 + rbx*8]

    mov     rdi,r14
    lea     rsi,[opt_chat]
    call    str_eq
    test    eax,eax
    jz      .try_serve_abi
    mov     qword [cfg_chat],1
    jmp     .advance
.try_serve_abi:
    mov     rdi,r14
    lea     rsi,[opt_serve_abi]
    call    str_eq
    test    eax,eax
    jz      .try_bench
    mov     qword [cfg_serve_abi],1
    jmp     .advance
.try_bench:
    mov     rdi,r14
    lea     rsi,[opt_tg]
    call    str_eq
    test    eax,eax
    jz      .try_half
    inc     rbx
    cmp     rbx,r12
    jae     .show_usage
    mov     rdi,[r13+rbx*8]
    call    parse_u64
    mov     [cfg_bench_tg],rax
    inc     rax
    mov     [cfg_max_gen],rax
    jmp     .advance
.try_half:
    mov     rdi,r14
    lea     rsi,[opt_half]
    call    str_eq
    test    eax,eax
    jz      .try_full
    mov     dword [kv_fp16],1
    mov     qword [cfg_kv_set],1
    jmp     .advance
.try_full:
    mov     rdi,r14
    lea     rsi,[opt_full]
    call    str_eq
    test    eax,eax
    jz      .try_model
    mov     dword [kv_fp16],0
    mov     qword [cfg_kv_set],1
    jmp     .advance
.try_model:
    mov     rdi, r14
    lea     rsi, [rel opt_m]
    call    str_eq
    test    eax, eax
    jnz     .set_m

    mov     rdi, r14
    lea     rsi, [rel opt_model_long]
    call    str_eq
    test    eax, eax
    jnz     .set_m

    mov     rdi, r14
    lea     rsi, [rel opt_p]
    call    str_eq
    test    eax, eax
    jnz     .set_p

    mov     rdi, r14
    lea     rsi, [rel opt_f]
    call    str_eq
    test    eax, eax
    jnz     .set_f

    mov     rdi, r14
    lea     rsi, [rel opt_n]
    call    str_eq
    test    eax, eax
    jnz     .set_n

    mov     rdi, r14
    lea     rsi, [rel opt_gpu]
    call    str_eq
    test    eax, eax
    jnz     .set_gpu

    mov     rdi, r14
    lea     rsi, [rel opt_maxseq]
    call    str_eq
    test    eax, eax
    jnz     .set_maxseq

    mov     rdi, r14
    lea     rsi, [rel opt_raw]
    call    str_eq
    test    eax, eax
    jnz     .set_raw

    mov     rdi, r14
    lea     rsi, [rel opt_think]
    call    str_eq
    test    eax, eax
    jnz     .set_think

    mov     rdi, r14
    lea     rsi, [rel opt_tokens]
    call    str_eq
    test    eax, eax
    jnz     .set_tokens

    mov     rdi, r14
    lea     rsi, [rel opt_serial]
    call    str_eq
    test    eax, eax
    jnz     .set_serial

    mov     rdi, r14
    lea     rsi, [rel opt_bench_pp]
    call    str_eq
    test    eax, eax
    jnz     .set_bench_pp

    mov     rdi, r14
    mov     rsi, [r13 + rbx*8 + 8]     ; argv[argc] is null
    call    sample_parse_arg
    test    eax, eax
    js      .show_usage
    jz      .try_help
    inc     rbx
    jmp     .advance
.try_help:
    mov     rdi, r14
    lea     rsi, [rel opt_help]
    call    str_eq
    test    eax, eax
    jnz     .show_usage

    mov     rdi, r14
    lea     rsi, [rel opt_help2]
    call    str_eq
    test    eax, eax
    jnz     .show_usage

.advance:
    inc     rbx
    jmp     .arg_lp

.set_m:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_model], rax
    inc     rbx
    jmp     .arg_lp

.set_p:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_prompt], rax
    inc     rbx
    jmp     .arg_lp

.set_f:                                 ; -f FILE: prompt from a regular file (argv caps one string at 128 KiB)
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    load_text_file
    test    rax, rax
    jz      .file_err
    mov     [rel cfg_prompt], rax
    inc     rbx
    jmp     .arg_lp

.set_n:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_max_gen], rax
    inc     rbx
    jmp     .arg_lp

.set_gpu:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
%ifdef RDNA2
    extern  kfd_parse_gpu
    call    kfd_parse_gpu
    jc      .show_usage
%else
    call    parse_u64
%endif
    mov     [rel cfg_gpu_idx], rax
    inc     rbx
    jmp     .arg_lp

.set_maxseq:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_max_seq], rax
    mov     qword [rel cfg_maxseq_set], 1
    inc     rbx
    jmp     .arg_lp

.set_raw:
    mov     qword [rel cfg_raw], 1
    inc     rbx
    jmp     .arg_lp

.set_think:
    mov     qword [rel cfg_think], 1
    inc     rbx
    jmp     .arg_lp

.set_tokens:
    mov     qword [rel cfg_print_toks], 1
    inc     rbx
    jmp     .arg_lp

.set_serial:
    mov     qword [rel cfg_pp_serial], 1
%ifdef SASS_SM120
    mov     dword [rel pp_serial], 1    ; gpu_model_init: no split-K scratch
%endif
    inc     rbx
    jmp     .arg_lp

.set_bench_pp:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_pp], rax
    inc     rbx
    jmp     .arg_lp

.file_err:
    mov     edi, 2
    lea     rsi, [rel msg_file_err]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [r13 + rbx*8]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.show_usage:
    mov     edi, 2
    lea     rsi, [rel msg_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.args_done:
    cmp     qword [rel cfg_model], 0
    je      .show_usage

    cmp     qword [rel cfg_serve_abi], 0
    je      .serve_defaults_done
    cmp     qword [rel cfg_maxseq_set], 0
    jne     .serve_kv_chk
    mov     qword [rel cfg_max_seq], 4096
.serve_kv_chk:
    cmp     qword [rel cfg_kv_set], 0
    jne     .serve_defaults_done
    mov     dword [rel kv_fp16], 1
.serve_defaults_done:

    mov     edi, 2
    lea     rsi, [rel msg_banner]
    call    write_cstr

    ; 1. Load model + init RTX 3090 + DMA weights + bake 256 QMD graph
    call    sys_clock_ns
    mov     r14, rax                    ; t_load_0

    mov     rdi, [rel cfg_model]
    mov     rsi, [rel cfg_max_seq]
    mov     edx, [rel cfg_gpu_idx]
    call    gpu_model_init
    test    rax, rax
    jns     .loaded_ok

    neg     rax
    push    rax
    mov     edi, 2
    lea     rsi, [rel msg_load_err]
    call    write_cstr
    pop     rsi
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_rm_err]
    call    write_cstr
    lea     rax, [rel g_gpu]
    mov     esi, [rax + 84]
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.loaded_ok:
    call    sys_clock_ns
    sub     rax, r14
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    sub     rsp, 16
    vmovsd  [rsp], xmm0
    mov     edi, 2
    lea     rsi, [rel msg_load_ok]
    call    write_cstr
    lea     rax, [rel g_gmod]
    mov     esi, [rax + 236]            ; GMOD_NUM_QMDS_DEC (e.g. 145)
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_load_qmds]
    call    write_cstr
    mov     edi, 2
    vmovsd  xmm0, [rsp]
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_end]
    call    write_cstr
    add     rsp, 16

    cmp     dword [sample_temp], 0
    je      .sampler_ready
    mov     rdi, [g_ctx + CTX_VOCAB_SIZE]
    call    sample_init
    test    rax, rax
    js      .show_usage
.sampler_ready:
    cmp     qword [rel cfg_serve_abi], 0
    jne     serve_abi_loop
    ; 2. Tokenize prompt (or synthesize N tokens when --bench-pp N is set)
    lea     rbx, [rel g_ctx]
    mov     rax,[rbx+CTX_MAX_SEQ]
    mov     [turn_limit],rax
    cmp     qword [cfg_chat],0
    je      .one_prompt
    cmp     qword [gg_arch],0
    je      .chat_read
    cmp     dword [gg_im_end],-1
    je      .show_usage
.chat_read:
    mov     edi,2
    lea     rsi,[msg_turn]
    call    write_cstr
    call    read_chat_line
    test    eax,eax
    jz      .exit_ok
    js      .line_too_large
    cmp     byte [chat_line],0
    je      .chat_read
%macro command 2
    lea     rdi,[chat_line]
    lea     rsi,[%1]
    call    str_eq
    test    eax,eax
    jnz     %2
%endmacro
    command cmd_clear,.clear
    command cmd_stats,.stats
    command cmd_quit,.exit_ok
    command cmd_exit,.exit_ok
    lea     rax,[chat_line]
    mov     [cfg_prompt],rax
    mov     qword [cfg_raw],0
    mov     rax,[rbx+CTX_MAX_SEQ]
    mov     edx,2
    cmp     qword [gg_arch],1
    jne     .reserve
    dec     edx
.reserve:
    sub     rax,rdx
    jc      .context_full
    mov     [turn_limit],rax
    jmp     .do_tokenize
.clear:
    call    sample_clear
    mov     qword [kv_pos],0
    mov     qword [last_pp],0
    mov     qword [last_tg],0
    jmp     .chat_read
.stats:
%macro status_text 1
    mov     edi,2
    lea     rsi,[%1]
    call    write_cstr
%endmacro
    status_text msg_state
    mov     edi,2
    mov     rsi,[kv_pos]
    call    write_u64
    status_text msg_slash
    mov     edi,2
    mov     rsi,[rbx+CTX_MAX_SEQ]
    call    write_u64
    status_text msg_pp
    mov     edi,2
    vmovsd  xmm0,[last_pp]
    call    write_f64_2dp
    status_text msg_tg
    mov     edi,2
    vmovsd  xmm0,[last_tg]
    call    write_f64_2dp
    status_text msg_tps
    jmp     .chat_read
.line_too_large:
    status_text msg_large
    jmp     .chat_read
.context_full:
    status_text msg_full
    cmp     qword [cfg_chat],0
    jne     .chat_read
    mov     edi,1
    call    sys_exit_group
.one_prompt:
    mov     r12, [rel cfg_bench_pp]
    test    r12, r12
    jz      .do_tokenize
    cmp     r12, [rbx + CTX_MAX_SEQ]
    jbe     .bp_cap_ok
    mov     r12, [rbx + CTX_MAX_SEQ]
.bp_cap_ok:
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     ecx, ecx
.bp_fill_lp:
    cmp     rcx, r12
    jae     .tokens_ready
    lea     eax, [ecx + 100]
    and     eax, 0x3fff
    cmp     rax,[rbx+CTX_VOCAB_SIZE]
    jb      .bench_id
    xor     edx,edx
    div     qword [rbx+CTX_VOCAB_SIZE]
    mov     eax,edx
.bench_id:
    mov     [rbp + rcx*4], eax
    inc     rcx
    jmp     .bp_fill_lp

.do_tokenize:
    mov     rdi,[cfg_prompt]
    mov     rsi, [rbx + CTX_BUF_PROMPT]
    mov     rdx,[rbx+CTX_MAX_SEQ]
    mov     rcx, [rel cfg_raw]
    mov     r8,  [rel cfg_think]
    cmp     qword [gg_arch],0
    jne     .gg_prompt
    push    rdi
    call    str_len
    mov     r12,rax
    add     r12,16
    lea     rdi,[r12*4]
    call    sys_mmap_anon
    pop     rdi
    test    rax,rax
    js      .context_full
    mov     r15,rax
    mov     rsi,rax
    mov     rdx,r12
    mov     rcx,[cfg_raw]
    mov     r8,[cfg_think]
    call    tok_build_chat_prompt
    mov     r14,rax
    cmp     rax,[rbx+CTX_MAX_SEQ]
    ja      .release_prompt
    mov     rcx,rax
    mov     rdi,[rbx+CTX_BUF_PROMPT]
    mov     rsi,r15
    rep     movsd
.release_prompt:
    mov     rdi,r15
    lea     rsi,[r12*4]
    call    sys_munmap
    mov     rax,r14
    jmp     .encoded
.gg_prompt:
    xor     r9d,r9d
    cmp     qword [kv_pos],0
    sete    r9b
    call    gg_encode_prompt
    test    rax,rax
    js      .context_full
.encoded:
    mov     r12, rax                    ; r12 = n_prompt_tokens
.tokens_ready:
    test    r12, r12
    jz      .exit_ok
    mov     rax,[kv_pos]
    add     rax,r12
    cmp     rax,[turn_limit]
    ja      .context_full
    cmp     qword [cfg_print_toks],0
    je      .input_done
    status_text msg_input_ids
    xor     ebp,ebp
.print_input:
    mov     rax,[rbx+CTX_BUF_PROMPT]
    mov     esi,[rax+rbp*4]
    mov     edi,2
    call    write_u64
    status_text msg_sp
    inc     rbp
    cmp     rbp,r12
    jb      .print_input
    status_text msg_nl
.input_done:
    cmp     dword [sample_temp], 0
    je      .prompt_ready
    mov     rbp, r12
    sub     rbp, 64
    jnc     .remember_prompt
    xor     ebp, ebp
.remember_prompt:
    mov     rax, [rbx + CTX_BUF_PROMPT]
    mov     edi, [rax + rbp*4]
    call    sample_remember
    inc     rbp
    cmp     rbp, r12
    jb      .remember_prompt
.prompt_ready:
    mov     edi, 2
    lea     rsi, [rel msg_prompt_tok]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_sep]
    call    write_cstr

    ; 3. Prefill: Batched Tensor Core (IMMA.16832) by default when n_prompt >= 2!
    call    sys_clock_ns
    mov     r14, rax                    ; t_pref_0

    mov     r13,[kv_pos]
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     r15d, r15d                  ; next_tok

    cmp     qword [rel cfg_pp_serial], 0
    jne     .prefill_lp
    cmp     r12, 2
    jb      .prefill_lp

    mov     rdi, rbp                    ; prompt_ids_ptr
    mov     rsi, r12                    ; n_tokens
    mov     rdx,r13
    mov     ecx, 1                      ; compute_logits = 1
    cmp     qword [rel cfg_max_gen], 0
    jne     .do_batch_pp
    xor     ecx, ecx                    ; -n 0 -> skip lm_head (apples-to-apples pp bench!)
.do_batch_pp:
    call    gpu_prefill_batch
    mov     r15d, eax                   ; first generated token (when compute_logits=1)
    add     r13,r12
    jmp     .prefill_done

.prefill_lp:
    mov     rax,r13
    sub     rax,[kv_pos]
    cmp     rax,r12
    jae     .prefill_done
    mov     edi,[rbp+rax*4]          ; tok_id
    mov     rsi, r13                    ; pos
    xor     edx, edx                    ; compute_logits = 0
    inc     rax
    cmp     rax, r12
    jne     .do_pref_fwd
    cmp     qword [rel cfg_max_gen], 0
    je      .do_pref_fwd
    mov     edx, 1                      ; last prompt token -> compute logits + argmax!
.do_pref_fwd:
    call    gpu_forward
    mov     r15d, eax                   ; next_tok (valid on last prompt token)
    inc     r13
    jmp     .prefill_lp

.prefill_done:
    call    sys_clock_ns
    sub     rax, r14
    push    rax                         ; [rsp] = pref_ns

    ; 4. Decode loop (greedy argmax directly on RTX 3090!)
    call    sys_clock_ns
    mov     r14, rax                    ; t_dec_0

    xor     ebp, ebp                    ; n_gen = 0
    ; First generated token is already in r15d (from last prefill step!)
    cmp     dword [sample_temp], 0
    jne     .sampled_decode

%macro DECODE_LOOP 1
%%decode_lp:
    cmp     rbp, [rel cfg_max_gen]
    jae     .decode_done
    cmp     r13,[turn_limit]
    jae     .decode_done

%if %1
%ifdef PROFILE_QMD
    call    sys_clock_ns
    push    rax
%endif
    call    sample_next
    mov     r15d, eax
%ifdef PROFILE_QMD
    ; Emit the host selection duration in nanoseconds to fd 4.
    call    sys_clock_ns
    sub     rax, [rsp]
    mov     [rsp], rax
    mov     eax, 1
    mov     edi, 4
    mov     rsi, rsp
    mov     edx, 8
    syscall
    add     rsp, 8
%endif
%endif
    cmp     qword [cfg_bench_tg],0
    jne     %%record
    ; Check EOS
    cmp     qword [gg_arch],0
    je      %%model_eos
    cmp     r15d,[gg_im_end]
    je      .decode_done
%%model_eos:
    cmp     r15, [rbx + CTX_EOS_1]
    je      .decode_done
    cmp     r15, [rbx + CTX_EOS_2]
    je      .decode_done

%%record:
%if %1
    mov     edi, r15d
    call    sample_remember
%endif
    ; Record token ID & stream decoded UTF-8 to stdout
    mov     rax, [rbx + CTX_BUF_GEN]
    mov     [rax + rbp*4], r15d
    inc     rbp

    cmp     qword [cfg_bench_tg],0
    jne     %%after_write
    mov     edi, r15d
    call    tok_write_stdout
%%after_write:
    cmp     qword [cfg_chat],0
    jne     %%advance_kv

    ; If we already hit max_gen or max_seq, skip trailing forward
    cmp     rbp, [rel cfg_max_gen]
    jae     .decode_done
    cmp     r13,[turn_limit]
    jae     .decode_done

%%advance_kv:
    ; Run next decode step on RTX 3090 (1 doorbell write -> 256 SM86 SASS kernels!)
    mov     edi, r15d
    mov     rsi, r13
    mov     edx, 1
    call    gpu_forward
    mov     r15d, eax
    inc     r13
    jmp     %%decode_lp

%endmacro
    DECODE_LOOP 0
.sampled_decode:
    DECODE_LOOP 1

.decode_done:
    call    sys_clock_ns
    sub     rax, r14                    ; rax = dec_ns
    pop     r14                         ; r14 = pref_ns
    push    rax                         ; [rsp] = dec_ns

    cmp     qword [cfg_chat],0
    je      .ids
    ; Feed the terminator and newline once. Every emitted assistant token
    ; already has a KV row, including the last token at the generation limit.
    mov     edi,TOK_IM_END
    cmp     qword [gg_arch],0
    cmovne  edi,[gg_im_end]
    cmp     dword [sample_temp], 0
    je      .end_remembered
    call    sample_remember
.end_remembered:
    mov     rsi,r13
    xor     edx,edx
    call    gpu_forward
    inc     r13
    cmp     qword [gg_arch],1
    je      .closed_turn
    mov     edi,TOK_NL
    cmp     qword [gg_arch],0
    cmovne  edi,[gg_newline]
    cmp     dword [sample_temp], 0
    je      .nl_remembered
    call    sample_remember
.nl_remembered:
    mov     rsi,r13
    xor     edx,edx
    call    gpu_forward
    inc     r13
.closed_turn:
    mov     [kv_pos],r13
.ids:
    ; Optional: print raw generated token IDs for exact parity verification
    cmp     qword [rel cfg_print_toks], 0
    je      .print_stats
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel msg_tok_hdr]
    call    write_cstr
    xor     r13d, r13d
.ptok_lp:
    cmp     r13, rbp
    jae     .ptok_done
    mov     rax, [rbx + CTX_BUF_GEN]
    mov     esi, [rax + r13*4]
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_sp]
    call    write_cstr
    inc     r13
    jmp     .ptok_lp
.ptok_done:
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr

.print_stats:
    pop     r15                         ; r15 = dec_ns
    ; Print Prefill stats
    mov     edi, 2
    lea     rsi, [rel msg_stats1]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_stats2]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r14
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_stats3]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, r14
    vdivsd  xmm0, xmm0, xmm1
    vmovsd  [last_pp],xmm0
    mov     edi, 2
    call    write_f64_2dp

    ; Print Decode stats (note: n_gen - 1 forward calls happened during decode loop,
    ; first token came from last prefill step; report (n_gen - 1) decode forwards!)
    mov     edi, 2
    lea     rsi, [rel msg_stats4]
    call    write_cstr
    mov     r13, rbp
    cmp     qword [cfg_chat],0
    jne     .dec_print
    cmp     r13, 1
    jbe     .dec_zero
    dec     r13
    jmp     .dec_print
.dec_zero:
    xor     r13d, r13d
.dec_print:
    mov     edi, 2
    mov     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_stats2]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r15
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_stats3]
    call    write_cstr
    test    r15, r15
    jz      .dec_zero_tps
    vcvtsi2sd xmm0, xmm0, r13
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, r15
    vdivsd  xmm0, xmm0, xmm1
    jmp     .dec_print_tps
.dec_zero_tps:
    vxorpd  xmm0, xmm0, xmm0
.dec_print_tps:
    vmovsd  [last_tg],xmm0
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_stats5]
    call    write_cstr

    cmp     qword [cfg_chat],0
    je      .exit_ok
    mov     rax,[kv_pos]
    cmp     rax,[turn_limit]
    jae     .context_full
    jmp     .chat_read
.exit_ok:
    xor     edi, edi
    call    sys_exit_group

%include "prompt_file.inc"
%include "chat_io.inc"
%include "serve_abi.inc"
