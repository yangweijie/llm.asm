; ============================================================================
; test_select.asm - kfd_init GPU selection test over a fake sysfs topology
;
; Usage: test_select <fixture_root> [gpu_index]
;   Stores argv[1] (fixture topology root, ending in '/') into kfd_topo_root,
;   calls kfd_init(gpu_index) (argv[2] optional: default 0; non-numeric or
;   out-of-range is clamped to 64), and prints the g_kfd fields plus ret:
;     SELECT gpu_id=<dec> gfx=<dec> minor=<dec> cus=<dec> vram=<dec> ret=<signed dec>
;   Exits 0 even when kfd_init fails; tools/test_select.py parses the line.
;
; Linux x86-64 _start stack: [rsp]=argc, [rsp+8]=argv[0], [rsp+16]=argv[1],
; [rsp+24]=argv[2] (same layout test_hello.asm uses).
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

extern g_kfd
extern kfd_init
extern kfd_topo_root
extern kfd_puts
extern kfd_putu

section .rodata
msg_usage:  db "usage: test_select <fixture_root> [gpu_index]", 10, 0
msg_gpu_id: db "SELECT gpu_id=", 0
msg_gfx:    db " gfx=", 0
msg_minor:  db " minor=", 0
msg_cus:    db " cus=", 0
msg_vram:   db " vram=", 0
msg_ret:    db " ret=", 0
msg_dash:   db "-", 0
msg_nl:     db 10, 0

section .text
global _start

; parse_index(rsi = decimal cstr) -> eax = index, or 64 if non-numeric / >= 64
parse_index:
    xor     eax, eax
.l:
    movzx   ecx, byte [rsi]
    test    cl, cl
    jz      .done
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .bad
    imul    eax, eax, 10
    add     eax, ecx
    cmp     eax, 64
    jbe     .ok
    mov     eax, 64
.ok:
    inc     rsi
    jmp     .l
.bad:
    mov     eax, 64
.done:
    ret

; put_signed(rdi = signed value): '-' prefix for negatives, then kfd_putu
put_signed:
    test    rdi, rdi
    jns     kfd_putu
    push    rdi
    lea     rdi, [msg_dash]
    call    kfd_puts
    pop     rdi
    neg     rdi
    jmp     kfd_putu

_start:
    mov     r12, [rsp]                  ; argc
    cmp     r12, 2
    jb      .usage

    mov     rax, [rsp + 16]             ; argv[1] = fixture topology root
    mov     [kfd_topo_root], rax

    xor     ebx, ebx                    ; default gpu index 0
    cmp     r12, 3
    jb      .call_init
    mov     rsi, [rsp + 24]             ; argv[2] = optional gpu index
    call    parse_index
    mov     ebx, eax
.call_init:
    mov     edi, ebx
    call    kfd_init
    mov     r13, rax                    ; ret

    lea     rdi, [msg_gpu_id]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_GPU_ID]
    call    kfd_putu
    lea     rdi, [msg_gfx]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_GFXV]
    call    kfd_putu
    lea     rdi, [msg_minor]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_RENDER_MINOR]
    call    kfd_putu
    lea     rdi, [msg_cus]
    call    kfd_puts
    mov     edi, [g_kfd + KFD_CU_NUM]
    call    kfd_putu
    lea     rdi, [msg_vram]
    call    kfd_puts
    mov     rdi, [g_kfd + KFD_VRAM_SIZE]
    call    kfd_putu
    lea     rdi, [msg_ret]
    call    kfd_puts
    mov     rdi, r13
    call    put_signed
    lea     rdi, [msg_nl]
    call    kfd_puts

    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall

.usage:
    lea     rdi, [msg_usage]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall
