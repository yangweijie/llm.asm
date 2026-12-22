; ============================================================================
; kfd.asm - Linux-static AMD GPU driver layer over raw amdkfd ioctls
;           Zero libc, zero libhsakmt, zero ROCr: x86-64 NASM + syscalls only.
;
; Brings up one AQL compute queue on a single RDNA GPU:
;   /dev/kfd + /dev/dri/renderD<n> -> ACQUIRE_VM -> shared CPU/GPU VA window
;   -> GTT/VRAM BOs mapped at identical CPU and GPU addresses
;   -> CREATE_QUEUE(COMPUTE_AQL) with ring, rptr/wptr page, EOP and CWSR area
;   -> 64-byte AQL dispatch packets + 64-bit doorbell + amd_signal_t polling.
;
; API (SysV ABI):
;   kfd_init(edi = N-th supported GPU index)     -> rax = 0 | -step
;   kfd_alloc(rdi = bytes, esi = KA_* flags)     -> rax = VA | -errno
;   kfd_dispatch(rdi = kernel descriptor VA, rsi = kernarg VA,
;                edx = grid_x, ecx = workgroup_x, r8d = dynamic LDS bytes)
;   kfd_wait(rdi = timeout ms)                   -> rax = 0 | -1 on timeout
;   kfd_puts(rdi = cstr), kfd_putu(rdi), kfd_puthex(rdi)   -> stdout
;   kfd_eputs(rdi = cstr), kfd_eputu(rdi), kfd_eputhex(rdi) -> stderr
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

global g_kfd
global kfd_init
global kfd_topo_root
global kfd_alloc
global kfd_dispatch
global kfd_enqueue
global kfd_avail_vram
global kfd_submit
global kfd_wait
global kfd_puts
global kfd_putu
global kfd_eputs
global kfd_eputu
%ifdef QWEN4
global kfd_eputhex
global kfd_csig, kfd_enqueue_barrier
global kfd_free_bo, kfd_last_handle
%endif
global kfd_puthex
global kfd_now_ns

section .rodata
path_kfd:       db "/dev/kfd", 0
path_topo:      db "/sys/class/kfd/kfd/topology/nodes/", 0
sfx_gpu_id:     db "/gpu_id", 0
sfx_props:      db "/properties", 0
sfx_mem:        db "/mem_banks/0/properties", 0
path_render:    db "/dev/dri/renderD", 0
key_minor:      db "drm_render_minor", 0
key_gfxv:       db "gfx_target_version", 0
key_cwsr:       db "cwsr_size", 0
key_ctl:        db "ctl_stack_size", 0
key_simd:       db "simd_count", 0
key_simd_cu:    db "simd_per_cu", 0
key_memsize:    db "size_in_bytes", 0

section .data
kfd_topo_root:  dq path_topo            ; topology dir prefix, tests may repoint it

section .bss
%ifdef QWEN4
alignb 8
kfd_csig:        resq 1                  ; completion signal for KQ_CSIG dispatches
kfd_last_handle: resq 1                  ; handle from the most recent kfd_alloc
%endif
alignb 64
g_kfd:          resb KFD_STATE_SIZE
alignb 64
args:           resb 128
apertures:      resb AP_SIZEOF * KFD_MAX_APERTURES
pathbuf:        resb 128
filebuf:        resb 8192
numbuf:         resb 32

%ifdef KFD_TRACE
section .rodata
trace_nl: db " <- alloc va size flags", 10, 0
%endif
section .text

; ---------------------------------------------------------------- helpers ---
; kfd_ioctl(esi = cmd, rdx = arg) -> rax (retries EINTR/EAGAIN)
kfd_ioctl:
    mov     edi, [g_kfd + KFD_FD]
.again:
    mov     eax, SYS_ioctl
    push    rdi
    push    rsi
    push    rdx
    syscall
    pop     rdx
    pop     rsi
    pop     rdi
    cmp     rax, -EINTR
    je      .again
    cmp     rax, -EAGAIN
    je      .again
    test    rax, rax
    jns     .ok
    mov     [g_kfd + KFD_LAST_ERR], eax
.ok:
    ret

; strcpy-append: rdi = dst cursor, rsi = src -> rdi = new cursor (at NUL)
str_append:
.l: mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .d
    inc     rsi
    inc     rdi
    jmp     .l
.d: ret

; u32 to decimal append: rdi = dst cursor, eax = value -> rdi = cursor (NUL'd)
dec_append:
    lea     r8, [numbuf + 31]
    mov     byte [r8], 0
    mov     ecx, 10
.l: xor     edx, edx
    div     ecx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    eax, eax
    jnz     .l
    mov     rsi, r8
    jmp     str_append

; topo_path(eax = node, rsi = suffix) -> pathbuf filled
topo_path:
    push    rsi
    push    rax
    lea     rdi, [pathbuf]
    mov     rsi, [kfd_topo_root]
    call    str_append
    pop     rax
    call    dec_append
    pop     rsi
    jmp     str_append

; read_file(pathbuf) -> rax = bytes read (NUL-terminated in filebuf) | -errno
read_file:
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [pathbuf]
    mov     edx, O_RDONLY | O_CLOEXEC
    syscall
    test    eax, eax
    js      .ret
    push    rax
    mov     edi, eax
    xor     eax, eax                ; SYS_read
    lea     rsi, [filebuf]
    mov     edx, 8191
    syscall
    lea     rdx, [filebuf]
    mov     r8, rax
    test    r8, r8
    jns     .term
    xor     r8, r8
.term:
    mov     byte [rdx + r8], 0
    pop     rdi
    push    rax
    mov     eax, SYS_close
    syscall
    pop     rax
.ret:
    ret

; parse_u64(rsi = text) -> rax (stops at first non-digit)
parse_dec:
    xor     eax, eax
.l: movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .d
    imul    rax, rax, 10
    add     rax, rcx
    inc     rsi
    jmp     .l
.d: ret

; prop_get(rdi = key cstr) -> rax = value of "key <n>" line in filebuf | -1
prop_get:
    lea     rsi, [filebuf]
.line:
    cmp     byte [rsi], 0
    je      .missing
    mov     r8, rsi                 ; line start
    mov     r9, rdi                 ; key cursor
.cmp:
    mov     al, [r9]
    test    al, al
    jz      .key_end
    cmp     al, [r8]
    jne     .skip
    inc     r8
    inc     r9
    jmp     .cmp
.key_end:
    cmp     byte [r8], ' '
    jne     .skip
    lea     rsi, [r8 + 1]
    jmp     parse_dec
.skip:
    mov     al, [rsi]
    inc     rsi
    test    al, al
    jz      .missing
    cmp     al, 10
    jne     .skip
    jmp     .line
.missing:
    mov     rax, -1
    ret

; KFD ignores HIP_VISIBLE_DEVICES. Parse --gpu (all RDNA builds) and the R9700
; test index strictly so a typo or overflow cannot silently select GPU 0.
; kfd_parse_gpu(rdi = decimal string) -> eax = index (< 64), CF set on error
global kfd_parse_gpu
kfd_parse_gpu:
    xor     eax, eax
.digit:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .bad
    imul    eax, eax, 10
    add     eax, ecx
    cmp     eax, 64                 ; kfd_init scans at most 64 nodes
    jae     .bad
    inc     rdi
    cmp     byte [rdi], 0
    jne     .digit
    clc
    ret
.bad:
    stc
    ret

; ------------------------------------------------------------------ init ---
; kfd_init(edi = N-th supported GPU, 0-based, KFD node order) -> rax = 0 | -step
;   Supported: GFX1201 {120001}; GFX1100 110000..110099;
;   RDNA2 preferred {100302} (gfx1032) then compatible {100300,100301,100304}.
kfd_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi               ; wanted supported-GPU index
    mov     r13d, 1                 ; step
    xor     r14d, r14d              ; bit0 gpu node seen, bit1 supported seen, bit2 compat pass
    xor     ebx, ebx                ; node
    xor     ebp, ebp                ; supported GPUs seen (across both tiers)

    ; 1. Find the r12-th supported KFD topology node (nonzero gpu_id).
    ;    RDNA2 runs two passes: preferred gfx1032 first, then compatible
    ;    gfx1030/1031/1034; ebp keeps counting across the two passes.
.scan:
    cmp     ebx, 64
    jae     .tier_end
    mov     eax, ebx
    lea     rsi, [sfx_gpu_id]
    call    topo_path
    call    read_file
    test    rax, rax
    js      .tier_end               ; ran out of nodes
    lea     rsi, [filebuf]
    call    parse_dec
    test    eax, eax
    jz      .next
    or      r14d, 1                 ; a GPU node exists
    mov     r15d, eax               ; its gpu_id
    mov     eax, ebx
    lea     rsi, [sfx_props]
    call    topo_path
    call    read_file
    test    rax, rax
    js      .props_fail
    lea     rdi, [key_gfxv]
    call    prop_get
%ifdef GFX1201
    cmp     eax, 120001
    jne     .next
%elifdef GFX1100
    sub     eax, 110000
    cmp     eax, 100
    jae     .next
%else
    test    r14d, 4                 ; compatible pass?
    jnz     .compat
    cmp     eax, 100302             ; preferred: gfx1032 only
    jne     .next
    jmp     .supported
.compat:
    cmp     eax, 100300             ; compatible: gfx1030/1031/1034 only
    je      .supported
    cmp     eax, 100301
    je      .supported
    cmp     eax, 100304
    jne     .next
.supported:
%endif
    or      r14d, 2                 ; a supported GPU exists
    cmp     ebp, r12d
    je      .found
    inc     ebp
.next:
    inc     ebx
    jmp     .scan
.tier_end:
%ifndef GFX1201
%ifndef GFX1100
    test    r14d, 4
    jnz     .no_pick
    or      r14d, 4                 ; switch to compatible pass, keep ebp
    xor     ebx, ebx
    jmp     .scan
.no_pick:
%endif
%endif
    test    r14d, 2                 ; supported GPUs exist but fewer than N+1
    jnz     .fail                   ; step 1 -> -1
    test    r14d, 1                 ; no GPU node at all
    jz      .fail                   ; step 1 -> -1
    mov     r13d, 3                 ; GPU nodes exist, none supported
    jmp     .fail
.props_fail:
    ; An unreadable /properties on a GPU node is an environment error, not an
    ; unsupported GPU: fail with step 2 instead of silently skipping the node.
    mov     r13d, 2                 ; properties unreadable
    jmp     .fail
.found:
    mov     [g_kfd + KFD_GPU_ID], r15d

    ; 2. Node properties: render minor, ISA, CWSR geometry
    mov     r13d, 2
    mov     eax, ebx
    lea     rsi, [sfx_props]
    call    topo_path
    call    read_file
    test    rax, rax
    js      .fail
    lea     rdi, [key_minor]
    call    prop_get
    mov     [g_kfd + KFD_RENDER_MINOR], eax
    lea     rdi, [key_gfxv]
    call    prop_get
    mov     [g_kfd + KFD_GFXV], eax
    lea     rdi, [key_cwsr]
    call    prop_get
    mov     [g_kfd + KFD_CWSR_SIZE], eax
    lea     rdi, [key_ctl]
    call    prop_get
    mov     [g_kfd + KFD_CTL_STACK], eax
    lea     rdi, [key_simd]
    call    prop_get
    mov     r14, rax
    lea     rdi, [key_simd_cu]
    call    prop_get
    mov     rcx, rax
    mov     rax, r14
    xor     edx, edx
    div     rcx
    mov     [g_kfd + KFD_CU_NUM], eax
    ; Select only the ISA for which the embedded kernels were assembled.
    mov     r13d, 3
    mov     eax, [g_kfd + KFD_GFXV]
%ifdef GFX1201
    cmp     eax, 120001             ; gfx1201 (Radeon AI PRO R9700)
    jne     .fail
%elifdef GFX1100
    ; RDNA3: check 110000..110099
    sub     eax, 110000
    cmp     eax, 100
    jae     .fail
%else
    ; RDNA2: discrete gfx1030/1031/1032/1034 only (no APUs 1033/1035+)
    cmp     eax, 100302
    je      .isa_ok
    cmp     eax, 100300
    je      .isa_ok
    cmp     eax, 100301
    je      .isa_ok
    cmp     eax, 100304
    jne     .fail
.isa_ok:
%endif

    mov     eax, ebx
    lea     rsi, [sfx_mem]
    call    topo_path
    call    read_file
    test    rax, rax
    js      .no_mem
    lea     rdi, [key_memsize]
    call    prop_get
    mov     [g_kfd + KFD_VRAM_SIZE], rax
.no_mem:

    ; 3. open /dev/kfd and the GPU's render node
    mov     r13d, 4
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [path_kfd]
    mov     edx, O_RDWR | O_CLOEXEC
    syscall
    test    eax, eax
    js      .fail_errno
    mov     [g_kfd + KFD_FD], eax

    mov     r13d, 5
    lea     rdi, [pathbuf]
    lea     rsi, [path_render]
    call    str_append
    mov     eax, [g_kfd + KFD_RENDER_MINOR]
    call    dec_append
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [pathbuf]
    mov     edx, O_RDWR | O_CLOEXEC
    syscall
    test    eax, eax
    js      .fail_errno
    mov     [g_kfd + KFD_DRM_FD], eax

    ; 3b. One amdgpu ioctl on the render node before touching GPUVM: it runs
    ;     through amdgpu_drm_ioctl, which takes a runtime-PM reference and
    ;     wakes the GPU; KFD's ACQUIRE_VM/ALLOC/MAP do not. Without it, a GPU
    ;     that was idle loses our first page-table updates and the CP faults
    ;     ("not present") on the rptr/wptr page as soon as the queue is
    ;     mapped. ROCr gets the same effect from libdrm's device init.
    mov     r13d, 19
    lea     rdx, [args]
    lea     rax, [filebuf]
    mov     [rdx + 0], rax              ; return_pointer
    mov     dword [rdx + 8], 1024       ; return_size
    mov     dword [rdx + 12], AMDGPU_INFO_DEV_INFO
    mov     qword [rdx + 16], 0
    mov     qword [rdx + 24], 0
    mov     eax, SYS_ioctl
    mov     edi, [g_kfd + KFD_DRM_FD]
    mov     esi, DRM_IOCTL_AMDGPU_INFO
    syscall
    test    rax, rax
    js      .fail_errno
%ifdef GFX1201
    call    gfx1201_sync_vm
    test    rax, rax
    js      .fail_errno
%endif
    mov     eax, [g_kfd + KFD_DRM_FD]

    ; 4. ACQUIRE_VM: bind the render node's GPUVM to this KFD process
    mov     r13d, 6
    lea     rdx, [args]
    mov     [rdx + 0], eax
    mov     ecx, [g_kfd + KFD_GPU_ID]
    mov     [rdx + 4], ecx
    mov     esi, AMDKFD_IOC_ACQUIRE_VM
    call    kfd_ioctl
    test    rax, rax
    js      .fail

    ; 5. GPUVM aperture of our GPU
    ; num_of_nodes = 0 asks for the count; any other value must not exceed it
    mov     r13d, 7
    lea     rdx, [args]
    lea     rax, [apertures]
    mov     [rdx + 0], rax
    mov     qword [rdx + 8], 0
    mov     esi, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW
    call    kfd_ioctl
    test    rax, rax
    js      .fail
    mov     eax, [args + 8]
    mov     ecx, KFD_MAX_APERTURES
    cmp     eax, ecx
    cmova   eax, ecx
    lea     rdx, [args]
    mov     [rdx + 8], eax
    mov     esi, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW
    call    kfd_ioctl
    test    rax, rax
    js      .fail
    mov     ecx, [args + 8]
    lea     r8, [apertures]
    mov     eax, [g_kfd + KFD_GPU_ID]
.ap:
    test    ecx, ecx
    jz      .fail
    cmp     [r8 + AP_GPU_ID], eax
    je      .ap_found
    add     r8, AP_SIZEOF
    dec     ecx
    jmp     .ap
.ap_found:
    mov     rax, [r8 + AP_LDS_BASE]
    mov     [g_kfd + KFD_LDS_BASE], rax
    mov     rax, [r8 + AP_SCRATCH_BASE]
    mov     [g_kfd + KFD_SCRATCH_BASE], rax
    mov     r14, [r8 + AP_GPUVM_BASE]
    mov     r15, [r8 + AP_GPUVM_LIMIT]


    ; 6. Reserve a CPU VA window inside the GPUVM aperture; every BO is placed
    ;    at the same address on both sides (CPU pointer == GPU pointer).
    mov     r13d, 8
    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, KFD_VA_RESERVE + (2 << 20)
    mov     edx, PROT_NONE
    mov     r10d, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
    mov     r8, -1
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      .fail_errno
    add     rax, (2 << 20) - 1
    and     rax, -(2 << 20)
    cmp     rax, r14
    jb      .fail
    mov     [g_kfd + KFD_VA_CUR], rax
    mov     rcx, KFD_VA_RESERVE
    add     rax, rcx
    lea     rcx, [rax - 1]
    cmp     rcx, r15
    ja      .fail
    mov     [g_kfd + KFD_VA_END], rax

    ; 7. Queue buffers (flags mirror what ROCr uses on gfx10.3). The CP
    ;    fetcher raises a no-execute fault on a ring or EOP buffer that is
    ;    not mapped EXECUTABLE.
    mov     r13d, 9
    mov     edi, KFD_RING_BYTES
    mov     esi, KA_HOST | KA_EXEC          ; CPF fetches AQL packets as code
    call    kfd_alloc
    test    rax, rax
    js      .fail
    mov     [g_kfd + KFD_RING], rax
    ; every slot starts as an INVALID packet (header type 1), as ROCr does;
    ; a zero header is a VENDOR_SPECIFIC packet to the CP
    mov     rdi, rax
    mov     ecx, KFD_RING_BYTES / AQL_PKT_SIZE
.ring_init:
    mov     dword [rdi], AQL_TYPE_INVALID
    add     rdi, AQL_PKT_SIZE
    dec     ecx
    jnz     .ring_init

    ; rptr/wptr page = amd_queue_t in a GTT BO. ROCr uses process memory
    ; (USERPTR), but a USERPTR mapping is dropped whenever the kernel moves
    ; or reclaims the page (memory pressure, compaction); the CP then faults
    ; on the rptr/wptr page (CPF "not present"). Seen with an 8.7 GB model
    ; mmapped next to a nearly full VRAM; a GTT BO's pages never move.
    mov     r13d, 10
    mov     edi, 4096
    mov     esi, KA_HOST
    call    kfd_alloc
    test    rax, rax
    js      .fail
    mov     [g_kfd + KFD_PTRS], rax
    ; fill amd_queue_t the way ROCr does; the CP microcode finds the struct
    ; from the rptr address via read_dispatch_id_field_base_byte_offset
    mov     dword [rax + AQLQ_TYPE], 0              ; HSA_QUEUE_TYPE_MULTI
    mov     dword [rax + AQLQ_FEATURES], 1          ; KERNEL_DISPATCH
    mov     rcx, [g_kfd + KFD_RING]
    mov     [rax + AQLQ_BASE], rcx
    mov     dword [rax + AQLQ_SIZE], KFD_RING_BYTES / AQL_PKT_SIZE
    mov     qword [rax + AQLQ_ID], -1
    mov     ecx, [g_kfd + KFD_LDS_BASE + 4]
    mov     [rax + AQLQ_LDS_HI], ecx
    mov     ecx, [g_kfd + KFD_SCRATCH_BASE + 4]
    mov     [rax + AQLQ_SCRATCH_HI], ecx
    mov     ecx, [g_kfd + KFD_CU_NUM]
    dec     ecx
    mov     [rax + AQLQ_MAX_CU], ecx
    mov     dword [rax + AQLQ_MAX_WAVE], 31
    mov     dword [rax + AQLQ_RPTR_OFF], AQLQ_RPTR
    mov     dword [rax + AQLQ_PROPS], 2             ; IS_PTR64

    mov     r13d, 11
    mov     edi, KFD_EOP_BYTES
    mov     esi, KA_VRAM | KA_EXEC
    call    kfd_alloc
    test    rax, rax
    js      .fail
    mov     rbp, rax                ; EOP VA

    ; CWSR area = cwsr_size + debugger area (ALIGN(waves * 32, 64)),
    ; waves = CUs * 32 on gfx10.1+
    mov     r13d, 12
    mov     eax, [g_kfd + KFD_CU_NUM]
    shl     eax, 5 + 5
    add     eax, 63
    and     eax, -64
    mov     edi, [g_kfd + KFD_CWSR_SIZE]
    add     edi, eax
    mov     esi, KA_HOST | KA_EXEC
    call    kfd_alloc
    test    rax, rax
    js      .fail
    mov     rbx, rax                ; CWSR VA

    mov     r13d, 13
    mov     edi, 4096
    mov     esi, KA_HOST | KA_EXEC
    call    kfd_alloc
    test    rax, rax
    js      .fail
    mov     [g_kfd + KFD_SIGNAL], rax
    mov     qword [rax + SIG_KIND], 1     ; AMD_SIGNAL_KIND_USER

    ; 8. CREATE_QUEUE (compute AQL)
    mov     r13d, 14
    lea     rdi, [args]
    xor     eax, eax
    mov     ecx, CQ_SIZE / 8
    rep     stosq
    lea     rdx, [args]
    mov     rax, [g_kfd + KFD_RING]
    mov     [rdx + CQ_RING_BASE], rax
    mov     rax, [g_kfd + KFD_PTRS]
    add     rax, AQLQ_WPTR
    mov     [rdx + CQ_WPTR], rax
    add     rax, AQLQ_RPTR - AQLQ_WPTR
    mov     [rdx + CQ_RPTR], rax
    mov     dword [rdx + CQ_RING_SIZE], KFD_RING_BYTES
    mov     eax, [g_kfd + KFD_GPU_ID]
    mov     [rdx + CQ_GPU_ID], eax
    mov     dword [rdx + CQ_TYPE], KFD_QUEUE_TYPE_COMPUTE_AQL
    mov     dword [rdx + CQ_PERCENT], 100
    mov     dword [rdx + CQ_PRIORITY], 7
    mov     [rdx + CQ_EOP_ADDR], rbp
    mov     qword [rdx + CQ_EOP_SIZE], KFD_EOP_BYTES
    mov     [rdx + CQ_CTX_ADDR], rbx
    mov     eax, [g_kfd + KFD_CWSR_SIZE]
    mov     [rdx + CQ_CTX_SIZE], eax
    mov     eax, [g_kfd + KFD_CTL_STACK]
    mov     [rdx + CQ_CTL_STACK], eax
    mov     esi, AMDKFD_IOC_CREATE_QUEUE
    call    kfd_ioctl
    test    rax, rax
    js      .fail
    mov     eax, [args + CQ_QUEUE_ID]
    mov     [g_kfd + KFD_QUEUE_ID], eax

    ; 9. Map this process's 8 KiB doorbell slice through /dev/kfd
    mov     r13d, 15
    mov     r9, [args + CQ_DOORBELL_OFF]
    mov     rbx, r9
    and     ebx, 8191               ; queue's offset inside the slice
    and     r9, -8192
    mov     eax, SYS_mmap
    xor     edi, edi
    mov     esi, 8192
    mov     edx, PROT_RW
    mov     r10d, MAP_SHARED
    mov     r8d, [g_kfd + KFD_FD]
    syscall
    cmp     rax, -4096
    ja      .fail_errno
    add     rax, rbx
    mov     [g_kfd + KFD_DOORBELL], rax
    mov     qword [g_kfd + KFD_WPTR], 0

    xor     eax, eax
    jmp     .out
.fail_errno:
    mov     [g_kfd + KFD_LAST_ERR], eax
.fail:
    mov     eax, r13d
    neg     rax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef GFX1201
%include "vm_sync.inc"
%endif

; ----------------------------------------------------------------- alloc ---
; kfd_alloc(rdi = bytes, esi = KA_* flags) -> rax = VA | -errno
kfd_alloc:
    push    rbx
    push    r12
    push    r13
    push    r14
    add     rdi, 4095
    and     rdi, -4096
    mov     r12, rdi                ; size
    mov     r13d, esi               ; flags
    mov     rcx, 4095
    mov     rax, (2 << 20) - 1
    cmp     r12, 2 << 20
    cmovae  rcx, rax                ; 2 MiB-align big buffers (huge GPU pages)
    mov     rbx, [g_kfd + KFD_VA_CUR]
    add     rbx, rcx
    not     rcx
    and     rbx, rcx                ; rbx = VA
    lea     rax, [rbx + r12]
    cmp     rax, [g_kfd + KFD_VA_END]
    ja      .nomem
    lea     rcx, [rax + 4096]           ; unmapped guard page between BOs
    mov     [g_kfd + KFD_VA_CUR], rcx

    lea     rdx, [args]
    mov     [rdx + AM_VA], rbx
    mov     [rdx + AM_SIZE], r12
    mov     qword [rdx + AM_HANDLE], 0
    mov     qword [rdx + AM_MMAP_OFF], 0
    mov     eax, [g_kfd + KFD_GPU_ID]
    mov     [rdx + AM_GPU_ID], eax
    mov     eax, KFD_ALLOC_VRAM | KFD_ALLOC_WRITABLE | KFD_ALLOC_NO_SUBSTITUTE
    test    r13d, KA_USERPTR
    jz      .not_userptr
    ; USERPTR: ordinary anonymous pages at VA, pinned and mapped by the GPU
    push    rdx
    mov     eax, SYS_mmap
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED
    mov     r8, -1
    xor     r9d, r9d
    syscall
    pop     rdx
    cmp     rax, -4096
    ja      .errno
    ; Write-fault every page now. Otherwise the GPU pins the shared zero page
    ; and the first CPU store (COW) invalidates the GPU mapping under the CP.
    xor     ecx, ecx
.touch:
    mov     byte [rbx + rcx], 0
    add     rcx, 4096
    cmp     rcx, r12
    jb      .touch
    mov     [rdx + AM_MMAP_OFF], rbx    ; userptr: CPU address
    mov     eax, KFD_ALLOC_USERPTR | KFD_ALLOC_WRITABLE | KFD_ALLOC_NO_SUBSTITUTE | KFD_ALLOC_COHERENT | KFD_ALLOC_UNCACHED
    jmp     .flags_mem
.not_userptr:
%ifdef QWEN4
    test    r13d, KA_PUBLIC
    jz      .not_public
    or      eax, KFD_ALLOC_PUBLIC
    jmp     .flags_mem
.not_public:
%endif
    test    r13d, KA_HOST
    jz      .flags_mem
    mov     eax, KFD_ALLOC_GTT | KFD_ALLOC_WRITABLE | KFD_ALLOC_NO_SUBSTITUTE | KFD_ALLOC_COHERENT | KFD_ALLOC_UNCACHED
.flags_mem:
    test    r13d, KA_EXEC
    jz      .flags_done
    or      eax, KFD_ALLOC_EXECUTABLE
.flags_done:
    mov     [rdx + AM_FLAGS], eax
    mov     esi, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    call    kfd_ioctl
    test    rax, rax
    js      .out
    mov     r14, [args + AM_HANDLE]
%ifdef QWEN4
    mov     [kfd_last_handle], r14
%endif

    test    r13d, KA_USERPTR
    jnz     .map_gpu
%ifdef QWEN4
    test    r13d, KA_HOST | KA_PUBLIC
%else
    test    r13d, KA_HOST
%endif
    jz      .map_gpu
    ; CPU view: map the BO over our reserved window through the render node
    mov     eax, SYS_mmap
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, PROT_RW
    mov     r10d, MAP_SHARED | MAP_FIXED
    mov     r8d, [g_kfd + KFD_DRM_FD]
    mov     r9, [args + AM_MMAP_OFF]
    syscall
    cmp     rax, -4096
%ifdef QWEN4
    ja      .mmap_fail
%else
    ja      .errno
%endif

.map_gpu:
    lea     rdx, [args]
    mov     [rdx + MM_HANDLE], r14
    lea     rax, [g_kfd + KFD_GPU_ID]
    mov     [rdx + MM_DEV_PTR], rax
    mov     dword [rdx + MM_N_DEV], 1
    mov     dword [rdx + MM_N_SUCCESS], 0
    mov     esi, AMDKFD_IOC_MAP_MEMORY_TO_GPU
    call    kfd_ioctl
    test    rax, rax
%ifdef QWEN4
    js      .map_fail
%else
    js      .out
%endif
    mov     rax, rbx
%ifdef KFD_TRACE
    push    rax
    mov     rdi, rax
    call    kfd_puthex
    mov     rdi, r12
    call    kfd_puthex
    mov     edi, r13d
    call    kfd_puthex
    lea     rdi, [trace_nl]
    call    kfd_puts
    pop     rax
%endif
    jmp     .out
.errno:
    mov     [g_kfd + KFD_LAST_ERR], eax
    jmp     .out
%ifdef QWEN4
.map_fail:
    push    rax
    test    r13d, KA_USERPTR
    jnz     .free_bo_only
    test    r13d, KA_HOST | KA_PUBLIC
    jz      .free_bo_only
    mov     eax, 11                         ; SYS_munmap
    mov     rdi, rbx
    mov     rsi, r12
    syscall
    jmp     .free_bo_only
.mmap_fail:
    mov     [g_kfd + KFD_LAST_ERR], eax
    push    rax
.free_bo_only:
    lea     rdx, [args]
    mov     [rdx], r14
    mov     esi, AMDKFD_IOC_FREE_MEMORY_OF_GPU
    call    kfd_ioctl
    pop     rax
    jmp     .out
%endif
.nomem:
    mov     rax, -12
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%ifdef QWEN4
; kfd_free_bo(rdi = handle, rsi = va, rdx = size) -> rax = 0 | negative
kfd_free_bo:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    lea     rdx, [args]
    mov     [rdx + MM_HANDLE], rbx
    lea     rax, [g_kfd + KFD_GPU_ID]
    mov     [rdx + MM_DEV_PTR], rax
    mov     dword [rdx + MM_N_DEV], 1
    mov     dword [rdx + MM_N_SUCCESS], 0
    mov     esi, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU
    call    kfd_ioctl
    mov     eax, 11                         ; SYS_munmap
    mov     rdi, r12
    mov     rsi, r13
    syscall
    lea     rdx, [args]
    mov     [rdx], rbx
    mov     esi, AMDKFD_IOC_FREE_MEMORY_OF_GPU
    call    kfd_ioctl
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

; -------------------------------------------------------------- dispatch ---
; kfd_dispatch(rdi = kd VA, rsi = kernarg VA, edx = grid_x, ecx = wg_x, r8d = LDS)
; Completion: amd_signal_t at g_kfd.SIGNAL counts down to 0.
; -> rax = 0, or -EAGAIN if the ring stayed full. On error nothing was
; enqueued and the signal was not armed, so the caller must not kfd_wait:
; the signal still holds 0 from the last dispatch and the wait would succeed.
kfd_dispatch:
    mov     r9d, KQ_SIGNAL | KQ_SYSTEM
    call    kfd_enqueue
    test    rax, rax
    jz      kfd_submit
    ret

; kfd_enqueue(rdi = kernel descriptor VA, rsi = kernarg VA, edx = grid_x,
;             ecx = workgroup_x, r8d = LDS bytes, r9d = KQ_* flags)
; Writes one barrier-ordered dispatch packet; the CP sees it at kfd_submit.
; Waits for ring space if the CP is a full ring behind.
kfd_enqueue:
    mov     r10, [g_kfd + KFD_WPTR]
    mov     r11, [g_kfd + KFD_PTRS]
.space:
    mov     rax, r10
    sub     rax, [r11 + AQLQ_RPTR]
    cmp     rax, (KFD_RING_BYTES / AQL_PKT_SIZE) - 1
    jb      .room
    ; ring full: the CP is behind. Publish what is queued first: a caller
    ; batching more packets than the ring holds has not called kfd_submit
    ; yet, and the CP cannot drain packets it has not been told about.
    ; Packets stay in order and only the caller's final kfd_submit sees the
    ; last packet (the one carrying the completion signal). Then wait with a
    ; deadline so a dead queue returns an error instead of hanging.
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    push    r9
    call    kfd_submit
    mov     edi, 2000
    call    kfd_wait_rptr
    pop     r9
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
    test    rax, rax
    js      .full
    mov     r10, [g_kfd + KFD_WPTR]
    mov     r11, [g_kfd + KFD_PTRS]
    jmp     .space
.full:
    mov     rax, -11                        ; EAGAIN: queue stopped making progress
    ret
.room:
    mov     rax, r10
    and     eax, (KFD_RING_BYTES / AQL_PKT_SIZE) - 1
    shl     eax, 6
    add     rax, [g_kfd + KFD_RING]
    mov     [rax + 4], cx                   ; workgroup_size_x
    mov     word [rax + 6], 1
    mov     word [rax + 8], 1
    mov     word [rax + 10], 0
    mov     [rax + 12], edx                 ; grid_size_x
    mov     dword [rax + 16], 1
    mov     dword [rax + 20], 1
    mov     dword [rax + 24], 0             ; private_segment_size
    mov     [rax + 28], r8d                 ; group_segment_size
    mov     [rax + 32], rdi                 ; kernel_object
    mov     [rax + 40], rsi                 ; kernarg_address
    mov     qword [rax + 48], 0
    xor     ecx, ecx
%ifdef QWEN4
    test    r9d, KQ_CSIG
    jz      .nocsig
    mov     rcx, [kfd_csig]
.nocsig:
%endif
    test    r9d, KQ_SIGNAL
    jz      .nosig
    mov     rcx, [g_kfd + KFD_SIGNAL]
    mov     qword [rcx + SIG_VALUE], 1
.nosig:
    mov     [rax + 56], rcx                 ; completion_signal (0 = none)
    mov     ecx, AQL_DISPATCH_HDR_AGENT | (1 << 16)
    test    r9d, KQ_SYSTEM
    jz      .hdr
    mov     ecx, AQL_DISPATCH_HDR | (1 << 16)
.hdr:
%ifdef QWEN4
    test    r9d, KQ_NOBAR
    jz      .bar
    and     ecx, ~AQL_BARRIER               ; may start before the previous packet ends
.bar:
%endif
    sfence
    mov     [rax], ecx                      ; publish header + setup(dims = 1) in one store
    inc     r10
    mov     [g_kfd + KFD_WPTR], r10
    xor     eax, eax
    ret

%ifdef QWEN4
; kfd_enqueue_barrier(rdi = signal VA): BARRIER_AND packet; the CP holds the
; queue until the signal's value is 0 (the host sets it), then continues with
; system-scope acquire. Same ring handling as kfd_enqueue.
kfd_enqueue_barrier:
    mov     r10, [g_kfd + KFD_WPTR]
    mov     r11, [g_kfd + KFD_PTRS]
.space:
    mov     rax, r10
    sub     rax, [r11 + AQLQ_RPTR]
    cmp     rax, (KFD_RING_BYTES / AQL_PKT_SIZE) - 1
    jb      .room
    push    rdi
    call    kfd_submit
    mov     edi, 2000
    call    kfd_wait_rptr
    pop     rdi
    test    rax, rax
    js      .full
    mov     r10, [g_kfd + KFD_WPTR]
    mov     r11, [g_kfd + KFD_PTRS]
    jmp     .space
.full:
    mov     rax, -11
    ret
.room:
    mov     rax, r10
    and     eax, (KFD_RING_BYTES / AQL_PKT_SIZE) - 1
    shl     eax, 6
    add     rax, [g_kfd + KFD_RING]
    mov     dword [rax + 4], 0
    mov     [rax + 8], rdi                  ; dep_signal[0]
    xor     ecx, ecx
    mov     [rax + 16], rcx
    mov     [rax + 24], rcx
    mov     [rax + 32], rcx
    mov     [rax + 40], rcx
    mov     [rax + 48], rcx
    mov     [rax + 56], rcx                 ; no completion signal
    mov     ecx, AQL_TYPE_BARRIER_AND | AQL_BARRIER | AQL_ACQ_SYSTEM | AQL_REL_SYSTEM
    sfence
    mov     [rax], ecx
    inc     r10
    mov     [g_kfd + KFD_WPTR], r10
    xor     eax, eax
    ret
%endif

; kfd_avail_vram() -> rax = VRAM bytes KFD will still let this process
; allocate (AVAILABLE_MEMORY), or negative errno
kfd_avail_vram:
    sub     rsp, 24
    mov     qword [rsp], 0
    mov     eax, [g_kfd + KFD_GPU_ID]
    mov     [rsp + 8], eax
    mov     dword [rsp + 12], 0
    mov     esi, AMDKFD_IOC_AVAILABLE_MEMORY
    mov     rdx, rsp
    call    kfd_ioctl
    test    rax, rax
    js      .out
    mov     rax, [rsp]
.out:
    add     rsp, 24
    ret

; kfd_submit(): publish write_dispatch_id and ring the doorbell with the
; index of the last packet enqueued.
kfd_submit:
    mov     rcx, [g_kfd + KFD_WPTR]
    mov     rdx, [g_kfd + KFD_PTRS]
    mov     [rdx + AQLQ_WPTR], rcx          ; write_dispatch_id
    mfence
    dec     rcx
    mov     rdx, [g_kfd + KFD_DOORBELL]
    mov     [rdx], rcx
    xor     eax, eax
    ret

; ------------------------------------------------------------------ wait ---
; kfd_wait(rdi = timeout ms) -> rax = 0 | -1
kfd_wait:
    push    rbx
    push    r12
    sub     rsp, 16
    imul    r12, rdi, 1000000
    call    now_ns
    add     r12, rax                        ; deadline
.spin:
    mov     rdx, [g_kfd + KFD_SIGNAL]
    mov     ebx, 4096
.inner:
    cmp     qword [rdx + SIG_VALUE], 0
    je      .done
    pause
    dec     ebx
    jnz     .inner
    call    now_ns
    cmp     rax, r12
    jb      .spin
    mov     rax, -1
    jmp     .out
.done:
    xor     eax, eax
.out:
    add     rsp, 16
    pop     r12
    pop     rbx
    ret

; kfd_wait_rptr(edi = timeout ms) -> 0 once the ring has a free slot, -1 on timeout
kfd_wait_rptr:
    push    rbx
    push    r12
    sub     rsp, 8
    imul    r12, rdi, 1000000
    call    now_ns
    add     r12, rax
.poll:
    mov     rdx, [g_kfd + KFD_PTRS]
    mov     rax, [g_kfd + KFD_WPTR]
    sub     rax, [rdx + AQLQ_RPTR]
    cmp     rax, (KFD_RING_BYTES / AQL_PKT_SIZE) - 1
    jb      .ok
    mov     ebx, 4096
.spin:
    pause
    dec     ebx
    jnz     .spin
    call    now_ns
    cmp     rax, r12
    jb      .poll
    mov     rax, -1
    jmp     .ret
.ok:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

kfd_now_ns:
now_ns:
    sub     rsp, 24
    mov     eax, SYS_clock_gettime
    mov     edi, 1                          ; CLOCK_MONOTONIC
    mov     rsi, rsp
    syscall
    imul    rax, [rsp], 1000000000
    add     rax, [rsp + 8]
    add     rsp, 24
    ret

; ----------------------------------------------------------------- print ---
; kfd_puts/kfd_putu write to stdout (probe programs); kfd_eputs/kfd_eputu
; write to stderr, for anything linked into the engine: under --serve-abi
; stdout carries binary Engine ABI frames only.
%ifdef QWEN4
; They keep r8 (the fd travels in it internally) and, like any call, clobber
; rax, rcx, rdx, rsi, rdi and r11.
kfd_eputs:
    push    r8
    mov     r8d, 2
    call    put_fd
    pop     r8
    ret
kfd_puts:
    push    r8
    mov     r8d, 1
    call    put_fd
    pop     r8
    ret
%else
kfd_eputs:
    mov     r8d, 2
    jmp     put_fd
kfd_puts:
    mov     r8d, 1
%endif
put_fd:                                     ; rdi = cstr, r8d = fd
    mov     rsi, rdi
    xor     edx, edx
.len:
    cmp     byte [rsi + rdx], 0
    je      .w
    inc     edx
    jmp     .len
.w: mov     eax, SYS_write
    mov     edi, r8d
    syscall
    ret

%ifdef QWEN4
kfd_eputu:
    push    r8
    mov     r8d, 2
    call    putu_fd
    pop     r8
    ret
kfd_putu:
    push    r8
    mov     r8d, 1
    call    putu_fd
    pop     r8
    ret
%else
kfd_eputu:
    mov     r8d, 2
    jmp     putu_fd
kfd_putu:
    mov     r8d, 1
%endif
putu_fd:                                    ; rdi = value, r8d = fd
    mov     rax, rdi
    lea     rsi, [numbuf + 31]
    mov     byte [rsi], 0
    mov     ecx, 10
.l: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    mov     rdi, rsi
    jmp     put_fd

%ifdef QWEN4
kfd_eputhex:
    push    r8
    mov     r8d, 2
    call    puthex_fd
    pop     r8
    ret
kfd_puthex:
    push    r8
    mov     r8d, 1
    call    puthex_fd
    pop     r8
    ret
puthex_fd:                                  ; rdi = value, r8d = fd
%else
kfd_puthex:
%endif
    lea     rsi, [numbuf + 31]
    mov     byte [rsi], 0
    mov     rax, rdi
.l: mov     edx, eax
    and     edx, 15
    movzx   edx, byte [hexdig + rdx]
    dec     rsi
    mov     [rsi], dl
    shr     rax, 4
    jnz     .l
    dec     rsi
    mov     byte [rsi], 'x'
    dec     rsi
    mov     byte [rsi], '0'
    mov     rdi, rsi
%ifdef QWEN4
    jmp     put_fd
%else
    jmp     kfd_puts
%endif

section .rodata
hexdig: db "0123456789abcdef"
