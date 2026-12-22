; q4_hcache.inc - VRAM expert cache for the CPU expert layers (decode).
;
; Every expert layer from m_expv on keeps hc_Cl[l] experts in VRAM slots (BAR-mapped,
; so the CPU repacks them straight into place). The layer's GPU table points
; cached experts at their slot and every other expert at NULL (skipped early on
; the GPU), so the GPU's routed GEMVs cover the hits and the CPU computes only
; the misses; A_OUT = GPU routed + CPU routed + shared.
;
; Picks follow the text: a decayed per-layer count picks what to keep. A miss
; whose count beats the coldest slot's replaces it, at most one upload per layer
; turn (HC_EVERY). The CPU uploads while it waits for the GPU, a 64 KB-ish chunk
; at a time, and only into layers the GPU cannot touch then: waiting for layer w's picks, the
; GPU is done with every layer below w - 1 and cannot pass layer w's barrier,
; so all layers but w - 1 and w are safe.


%ifndef GU_ROW
%define GU_ROW      1088                    ; IQ4_XS row of 2048
%define DN_ROW      288                     ; Q4_K row of 512
%endif

section .data
align 4
hc_decay:   dd 0.98
hc_pf_dec:  dd 0.5
hc_warm_hi: dd 1.5
hc_half:    dd 0.5
hc_admit:   dd 0.8
hc_one:     dd 1.0
hc_big:     dd 1.0e30
msg_hc_rebar: db "[qwen4] note: VRAM expert cache disabled (no CPU-visible VRAM / BAR window for expert slots)", 10, 0
msg_hc_oom:   db "[qwen4] note: VRAM expert cache disabled (too little CPU-visible VRAM; freed partial pool)", 10, 0
msg_hc_part:  db "[qwen4] note: VRAM expert cache partial: ", 0
msg_hc_part2: db " slots/layer (min)", 10, 0

section .bss
alignb 32
hc_score:   resd Q_NL * 256                 ; decayed pick counts
hc_slot:    resb Q_NL * 256                 ; expert -> slot | HC_PEND | HC_NONE
alignb 2
hc_exp:     resw Q_NL * 256                 ; slot -> expert (0x7fff empty), bit 15: reserved
alignb 8
hc_Cl:      resq Q_NL                       ; slots owned by each layer
hc_off:     resq Q_NL                       ; starting global slot index of each layer
hc_newC:    resq Q_NL                       ; scratch for global partition
hc_slot_va: resq Q_NL * 256                 ; global slot index -> VRAM VA
alignb 32
hc_prob:    resd Q_NL * 256                 ; normalized per-layer expert probabilities
hc_Ntot:    resq 1                          ; total pooled VRAM slots
hc_part_dn: resq 1                          ; 1 once global partition applied
hc_q:       resq HC_QMAX                    ; uploads: l | e << 8 | slot << 16 | chunk << 32
hc_qn:      resd 1
hc_budget:  resd 1                      ; uploads this layer may still start
hc_tok:     resd 1                      ; tokens served
hc_on:      resq 1
hc_C:       resq 1
hc_ups:     resq 1                          ; uploads done
hc_hits:    resq 1
hc_picks:   resq 1
hc_tsc:      resq 1
hc_picks_buf: resd 8                        ; snapshot of current layer's 8 picks before GPU barrier release
hc_bo_n:     resq 1                          ; BO chunks allocated by hc_pool_init
hc_bo_h:    resq 512
hc_bo_va:   resq 512
hc_bo_sz:   resq 512
alignb 64
hc_warm_nx: resd 16

section .text

; hc_chunk(edi = layer, esi = expert, edx = slot, ecx = chunk): repack one
; chunk of the expert into its slot. Chunk 0 first unlinks the slot's old
; expert; the last chunk links the new one.
hc_chunk:
%ifdef HCSTAT
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     [hc_tsc], rax
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
    call    hc_chunk_
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     [hc_tsc], rax
    ret
hc_chunk_:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15d, ecx
    lea     rax, [hc_off]
    mov     rax, [rax + r12 * 8]
    add     rax, r14                        ; global slot index
    lea     rcx, [hc_slot_va]
    mov     rbp, [rcx + rax * 8]            ; the slot VA
    imul    rbx, r12, L_SIZE
    lea     rax, [m_lw]
    add     rbx, rax                        ; the layer
    test    r15d, r15d
    jnz     .rep
    mov     rcx, r12
    shl     rcx, 8
    add     rcx, r14
    lea     rax, [hc_exp]
    movzx   edx, word [rax + rcx * 2]
    mov     word [rax + rcx * 2], 0xffff    ; reserved, empty
    and     edx, 0x7fff
    cmp     edx, 0x7fff
    je      .rep
    mov     rax, [rbx + L_TAB]              ; old expert -> NULL (skip on GPU)
    mov     qword [rax + rdx * 8], 0
    mov     qword [rax + 2048 + rdx * 8], 0
    mov     rcx, r12
    shl     rcx, 8
    add     rcx, rdx
    lea     rax, [hc_slot]
    mov     byte [rax + rcx], HC_NONE
.rep:
    cmp     r15d, 64
    jae     .down
    ; 16 gate|up rows: dst rows 16c.., src rows 16 (c & 31) of gate (c < 32) or up
    mov     rsi, [rbx + L_CDESC]
    cmp     r15d, 32
    jb      .gate
    mov     rsi, [rbx + L_CDESC + 8]
.gate:
    imul    rax, r13, 512 * GU_ROW
    add     rsi, rax
    mov     eax, r15d
    and     eax, 31
    imul    eax, eax, 16 * GU_ROW
    add     rsi, rax
    mov     eax, r15d
    shl     eax, 4                          ; dst row
    mov     rdi, rax
    shl     rdi, 10
    add     rdi, rbp                        ; Q: row * 1024
    mov     rdx, rax
    shl     rdx, 6
    lea     rdx, [rbp + rdx + 1024 * 1024]  ; scales: row * 64
    mov     rcx, rax
    shl     rcx, 4
    lea     rcx, [rbp + rcx + 1024 * 1024 + 65536] ; d: row * 16
    mov     ebx, 16 * 8
.gb:
    call    kq_repack_iq4xs
    add     rsi, 136
    add     rdi, 128
    add     rdx, 8
    add     rcx, 2
    dec     ebx
    jnz     .gb
    jmp     .done
.down:
    ; 32 down rows: rows 32 (c - 64)..
    imul    rax, r13, 2048 * DN_ROW
    mov     rsi, [rbx + L_CDESC + 16]
    add     rsi, rax
    mov     eax, r15d
    sub     eax, 64
    shl     eax, 5                          ; row
    imul    r8d, eax, DN_ROW
    add     rsi, r8
    lea     r9, [rbp + GU_BLK]
    mov     rdi, rax
    shl     rdi, 8
    add     rdi, r9                         ; Q: row * 256
    mov     rdx, rax
    shl     rdx, 5
    lea     rdx, [r9 + rdx + 524288]        ; scales: row * 32
    mov     rcx, rax
    shl     rcx, 3
    lea     rcx, [r9 + rcx + 524288 + 65536] ; d: row * 8
    mov     ebx, 32 * 2
.db:
    call    kq_repack_q4k                   ; rdi += 128
    add     rsi, 144
    add     rdx, 16
    add     rcx, 4
    dec     ebx
    jnz     .db
.done:
    cmp     r15d, HC_CHUNKS - 1
    jne     .out
    sfence                                  ; the data before the table entry
    imul    rbx, r12, L_SIZE
    lea     rax, [m_lw]
    mov     rax, [rax + rbx + L_TAB]
    mov     [rax + r13 * 8], rbp
    lea     rcx, [rbp + GU_BLK]
    mov     [rax + 2048 + r13 * 8], rcx
    mov     rcx, r12
    shl     rcx, 8
    lea     rax, [hc_slot]
    add     rax, rcx
    mov     [rax + r13], r14b
    add     rcx, r14
    lea     rax, [hc_exp]
    mov     [rax + rcx * 2], r13w
    lock inc qword [hc_ups]
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; hc_pool_init() -> rax = 0 | negative: allocate hc_Ntot pooled VRAM slots in
; CPU-visible (BAR) BO chunks, starting at 256 slots and stepping the chunk cap
; down (256 -> 64 -> 16 -> 4 -> 1) when an allocation fails, so a small
; CPU-visible VRAM window (no Resizable BAR) still yields a partial pool.
; Fills hc_slot_va[], and initializes uniform hc_Cl[] / hc_off[].
hc_pool_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     qword [hc_bo_n], 0
    xor     r12d, r12d                      ; slots allocated so far
    mov     r13, [hc_Ntot]
    mov     r14d, 256                       ; current BO chunk cap (slots)
.chunk:
    cmp     r12, r13
    jae     .dist
    cmp     qword [hc_bo_n], 512
    jae     .oom_check                      ; BO table full: keep what we have
    mov     rbx, r13
    sub     rbx, r12
    cmp     rbx, r14
    jbe     .alloc
    mov     rbx, r14
.alloc:
    imul    rdi, rbx, HC_SLOT
    mov     esi, KA_PUBLIC
    call    kfd_alloc
    test    rax, rax
    jns     .got
    ; allocation failed: step the chunk cap down and retry at the same slot
    cmp     rbx, 64
    ja      .cap64
    cmp     rbx, 16
    ja      .cap16
    cmp     rbx, 4
    ja      .cap4
    cmp     rbx, 1
    ja      .cap1
    jmp     .oom_check                      ; even 1 slot failed
.cap64:
    mov     r14d, 64
    jmp     .chunk
.cap16:
    mov     r14d, 16
    jmp     .chunk
.cap4:
    mov     r14d, 4
    jmp     .chunk
.cap1:
    mov     r14d, 1
    jmp     .chunk
.oom_check:
    ; partial OOM: keep whatever slots we already allocated if >= 2 per layer
    mov     rcx, Q_NL
    sub     rcx, [m_expv]
    imul    rcx, rcx, 2
    cmp     r12, rcx
    jb      .oom_free
    mov     r13, r12
    mov     [hc_Ntot], r13
    jmp     .dist
.oom_free:
    test    r12, r12
    jnz     .free_partial
    lea     rdi, [msg_hc_rebar]
    call    kfd_eputs
    mov     rax, -12
    jmp     .out
.free_partial:
    xor     ebx, ebx
.flp:
    cmp     rbx, [hc_bo_n]
    jae     .flp_done
    lea     rcx, [hc_bo_h]
    mov     rdi, [rcx + rbx * 8]
    lea     rcx, [hc_bo_va]
    mov     rsi, [rcx + rbx * 8]
    lea     rcx, [hc_bo_sz]
    mov     rdx, [rcx + rbx * 8]
    call    kfd_free_bo
    inc     rbx
    jmp     .flp
.flp_done:
    mov     qword [hc_bo_n], 0
    lea     rdi, [msg_hc_oom]
    call    kfd_eputs
    mov     rax, -12
    jmp     .out
.got:
    mov     rdx, [hc_bo_n]
    cmp     rdx, 512
    jae     .norec
    lea     rcx, [hc_bo_h]
    mov     rsi, [kfd_last_handle]
    mov     [rcx + rdx * 8], rsi
    lea     rcx, [hc_bo_va]
    mov     [rcx + rdx * 8], rax
    lea     rcx, [hc_bo_sz]
    imul    rsi, rbx, HC_SLOT
    mov     [rcx + rdx * 8], rsi
    inc     qword [hc_bo_n]
.norec:
    lea     rcx, [hc_slot_va]
    xor     ebp, ebp
.fill:
    cmp     rbp, rbx
    jae     .chunk
    mov     [rcx + r12 * 8], rax
    add     rax, HC_SLOT
    inc     r12
    inc     rbp
    jmp     .fill
.dist:
    ; distribute hc_Ntot evenly across layers [m_expv .. Q_NL - 1] (zero wasted remainder)
    mov     rcx, Q_NL
    sub     rcx, [m_expv]
    mov     rax, r13
    xor     edx, edx
    div     rcx                             ; rax = base per layer, rdx = remainder
    mov     [hc_C], rax
    mov     r8, [m_expv]
    xor     r9d, r9d                        ; running offset
    lea     r10, [hc_Cl]
    lea     r11, [hc_off]
.dl:
    cmp     r8, Q_NL
    jae     .ok
    mov     rcx, rax
    test    rdx, rdx
    jz      .nrem
    inc     rcx
    dec     rdx
.nrem:
    mov     [r10 + r8 * 8], rcx
    mov     [r11 + r8 * 8], r9
    add     r9, rcx
    inc     r8
    jmp     .dl
.ok:
    mov     qword [hc_part_dn], 0
    cmp     qword [hc_C], 8
    jae     .ok_ret
    lea     rdi, [msg_hc_part]
    call    kfd_eputs
    mov     rdi, [hc_C]
    call    kfd_eputu
    lea     rdi, [msg_hc_part2]
    call    kfd_eputs
.ok_ret:
    xor     eax, eax
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; hc_layer_init(edi = layer) -> rax = 0: populate layer's initial hc_Cl[layer] slots
; with experts 0 .. hc_Cl[layer]-1; every other expert is NULL (skip on GPU).
hc_layer_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    imul    rbx, r12, L_SIZE
    lea     rax, [m_lw]
    add     rbx, rax
    mov     r14, r12
    shl     r14, 8                          ; l * 256
    xor     r13d, r13d
.e:                                         ; all experts: NULL (skip on GPU), none, score 0
    mov     rax, [rbx + L_TAB]
    mov     qword [rax + r13 * 8], 0
    mov     qword [rax + 2048 + r13 * 8], 0
    lea     rax, [hc_slot]
    add     rax, r14
    mov     byte [rax + r13], HC_NONE
    lea     rax, [hc_exp]
    lea     rcx, [r14 + r13]
    mov     word [rax + rcx * 2], 0x7fff
    lea     rax, [hc_score]
    mov     dword [rax + rcx * 4], 0
    inc     r13d
    cmp     r13d, 256
    jb      .e
    xor     r13d, r13d                      ; slot s <- expert s
.s:
    lea     rax, [hc_Cl]
    cmp     r13, [rax + r12 * 8]
    jae     .ok
    xor     ebx, ebx
.c:
    mov     edi, r12d
    mov     esi, r13d
    mov     edx, r13d
    mov     ecx, ebx
    call    hc_chunk
    inc     ebx
    cmp     ebx, HC_CHUNKS
    jb      .c
    inc     r13d
    jmp     .s
.ok:
    xor     eax, eax
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; hc_pick(edi = layer) -> eax = mask of the picks in [m_hx] the GPU serves
hc_pick:
    cmp     rdi, [m_expv]
    jne     .nb
    inc     dword [hc_tok]                  ; first cache layer of the token
.nb:
    ; a layer starts an upload every HC_EVERY tokens, the layers in turn
    mov     eax, [hc_tok]
    add     eax, edi
    xor     edx, edx
    mov     ecx, HC_EVERY
    div     ecx
    xor     eax, eax
    test    edx, edx
    jnz     .nbud
    mov     eax, 1
.nbud:
    mov     [hc_budget], eax
    mov     rsi, [m_hx]
    mov     r8, rdi
    shl     r8, 8
    lea     rax, [hc_slot]
    add     r8, rax
    lea     r9, [hc_picks_buf]
    xor     eax, eax
    xor     ecx, ecx
.k:
    mov     edx, [rsi + 8192 + rcx * 4]
    and     edx, 255
    mov     [r9 + rcx * 4], edx             ; snapshot before GPU barrier release
    cmp     byte [r8 + rdx], HC_PEND
    jae     .m
    bts     eax, ecx
    inc     qword [hc_hits]
.m:
    inc     ecx
    cmp     ecx, 8
    jb      .k
    add     qword [hc_picks], 8
    ret

; hc_learn(edi = layer, esi = hit mask): decay and count the picks, queue the
; misses that beat the coldest slot
hc_learn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12d, edi
    mov     r13d, esi
    mov     r14, r12
    shl     r14, 8                          ; l * 256
    lea     rbx, [hc_score]
    lea     rbx, [rbx + r14 * 4]            ; this layer's scores
    vbroadcastss ymm1, [hc_decay]
    xor     ecx, ecx
.d:
    vmulps  ymm0, ymm1, [rbx + rcx * 4]
    vmovaps [rbx + rcx * 4], ymm0
    add     ecx, 8
    cmp     ecx, 256
    jb      .d
    vzeroupper
    lea     rsi, [hc_picks_buf]
    vmovss  xmm1, [hc_one]
    xor     ecx, ecx
.cnt:
    mov     edx, [rsi + rcx * 4]
    vaddss  xmm0, xmm1, [rbx + rdx * 4]
    vmovss  [rbx + rdx * 4], xmm0
    inc     ecx
    cmp     ecx, 8
    jb      .cnt
    xor     r15d, r15d                      ; pick k
.miss:
    bt      r13d, r15d
    jc      .next
    cmp     dword [hc_budget], 0
    je      .out
    cmp     dword [hc_qn], HC_QMAX
    jae     .out
    lea     rsi, [hc_picks_buf]
    mov     ebp, [rsi + r15 * 4]            ; expert
    lea     rax, [hc_slot]
    add     rax, r14
    cmp     byte [rax + rbp], HC_PEND       ; queued already (or cached)
    jbe     .next
    ; the coldest unreserved slot
    lea     r8, [hc_exp]
    lea     r8, [r8 + r14 * 2]
    mov     r9d, -1                         ; victim slot
    vmovss  xmm2, [hc_big]
    xor     ecx, ecx
.v:
    lea     rax, [hc_Cl]
    cmp     rcx, [rax + r12 * 8]
    jae     .vd
    movzx   eax, word [r8 + rcx * 2]
    test    eax, 0x8000
    jnz     .vn
    vxorps  xmm0, xmm0, xmm0
    vsubss  xmm0, xmm0, [hc_one]             ; empty: -1
    cmp     eax, 0x7fff
    je      .vc
    vmovss  xmm0, [rbx + rax * 4]
.vc:
    vucomiss xmm0, xmm2
    jae     .vn
    vmovss  xmm2, xmm0
    mov     r9d, ecx
.vn:
    inc     ecx
    jmp     .v
.vd:
    test    r9d, r9d
    js      .next
    vmovss  xmm0, [rbx + rbp * 4]
    vmulss  xmm0, xmm0, [hc_admit]
    vucomiss xmm2, xmm0
    jae     .next
    or      word [r8 + r9 * 2], 0x8000      ; reserve the slot
    lea     rax, [hc_slot]
    add     rax, r14
    mov     byte [rax + rbp], HC_PEND
    mov     rax, r9
    shl     rax, 16
    or      rax, r12
    mov     rcx, rbp
    shl     rcx, 8
    or      rax, rcx                        ; l | e << 8 | slot << 16, chunk 0
    mov     ecx, [hc_qn]
    lea     rdx, [hc_q]
    mov     [rdx + rcx * 8], rax
    inc     dword [hc_qn]
    dec     dword [hc_budget]
.next:
    inc     r15d
    cmp     r15d, 8
    jb      .miss
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; hc_work(edi = layer whose picks the CPU waits for) -> eax = 1 if it did a
; chunk: the first queued upload into a layer other than w - 1 and w
hc_work:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi
    xor     ebx, ebx
.f:
    cmp     ebx, [hc_qn]
    jae     .none
    lea     rax, [hc_q]
    mov     rax, [rax + rbx * 8]
    movzx   ecx, al                         ; its layer
    cmp     ecx, r12d
    je      .skip
    lea     edx, [rcx + 1]
    cmp     edx, r12d
    je      .skip
    mov     edi, ecx
    movzx   esi, ah
    mov     rdx, rax
    shr     rdx, 16
    movzx   edx, dx
    mov     rcx, rax
    shr     rcx, 32
    push    rcx
    push    rcx
    call    hc_chunk
    pop     rcx
    pop     rcx
    inc     ecx
    lea     rax, [hc_q]
    cmp     ecx, HC_CHUNKS
    jae     .fin
    mov     edx, ecx
    shl     rdx, 32
    mov     ecx, [rax + rbx * 8]
    or      rdx, rcx
    mov     [rax + rbx * 8], rdx            ; next chunk
    jmp     .did
.fin:
    dec     dword [hc_qn]                   ; done: the last entry takes its place
    mov     ecx, [hc_qn]
    mov     rdx, [rax + rcx * 8]
    mov     [rax + rbx * 8], rdx
.did:
    mov     eax, 1
    jmp     .out
.skip:
    inc     ebx
    jmp     .f
.none:
    xor     eax, eax
.out:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; hc_pf_learn(edi = layer): accumulate prefill chunk expert pick counts (cb_ue/cb_ucnt)
; into hc_score[layer] with chunk decay so recent prompt context dominates.
hc_pf_learn:
    cmp     qword [hc_on], 0
    je      .done
    mov     eax, edi
    cmp     rax, [m_expv]
    jb      .done
    shl     rax, 8
    lea     rdx, [hc_score]
    lea     rdx, [rdx + rax * 4]
    vbroadcastss ymm1, [hc_pf_dec]
    xor     ecx, ecx
.dec:
    vmulps  ymm0, ymm1, [rdx + rcx * 4]
    vmovaps [rdx + rcx * 4], ymm0
    add     ecx, 8
    cmp     ecx, 256
    jb      .dec
    vzeroupper
    mov     r8d, [cb_nue]
    lea     r9, [cb_ue]
    lea     r10, [cb_ucnt]
    xor     ecx, ecx
.add:
    cmp     ecx, r8d
    jae     .done
    mov     eax, [r9 + rcx * 4]
    and     eax, 255
    vcvtsi2ss xmm0, xmm0, dword [r10 + rcx * 4]
    vaddss  xmm0, xmm0, [rdx + rax * 4]
    vmovss  [rdx + rax * 4], xmm0
    inc     ecx
    jmp     .add
.done:
    ret

; hc_pf_warm(): warm VRAM expert cache across all layers in parallel using hc_score
; accumulated during prefill, then normalize scores for smooth decode adaptation.
hc_pf_warm:
    cmp     qword [hc_on], 0
    je      .ret
    mov     dword [hc_qn], 0
    mov     rcx, [m_expv]
    mov     [hc_warm_nx], ecx
    ; clear any pending reservations from an earlier decode turn
    shl     rcx, 8
    lea     rax, [hc_exp]
    lea     rdx, [hc_slot]
.clr:
    cmp     rcx, Q_NL * 256
    jae     .go
    and     word [rax + rcx * 2], 0x7fff
    cmp     byte [rdx + rcx], HC_PEND
    jne     .clrn
    mov     byte [rdx + rcx], HC_NONE
.clrn:
    inc     rcx
    jmp     .clr
.go:
    ; on first long prefill (>= 128 tok), globally partition hc_Ntot across layers
    cmp     qword [hc_part_dn], 0
    jne     .warm_go
    cmp     qword [pf_totn], 128
    jb      .warm_go
    call    hc_repart
.warm_go:
    lea     rdi, [hc_warm_worker]
    call    cm_run_parallel
.ret:
    ret

; hc_repart(): globally partition hc_Ntot VRAM slots across [m_expv .. Q_NL - 1]
; by normalized expert probability P(l, e) via 24-step binary search on threshold T.
hc_repart:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; 1. normalize hc_score[l] -> hc_prob[l]
    mov     r12, [m_expv]
.norml:
    cmp     r12, Q_NL
    jae     .normd
    mov     r14, r12
    shl     r14, 10                         ; l * 256 * 4
    lea     rsi, [hc_score]
    add     rsi, r14
    lea     rdi, [hc_prob]
    add     rdi, r14
    vxorps  xmm0, xmm0, xmm0
    xor     ecx, ecx
.nsum:
    vaddss  xmm0, xmm0, [rsi + rcx * 4]
    inc     ecx
    cmp     ecx, 256
    jb      .nsum
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    jbe     .bail                           ; uninitialized layer -> keep uniform
    vmovss  xmm1, [hc_one]
    vdivss  xmm1, xmm1, xmm0
    vbroadcastss ymm1, xmm1
    xor     ecx, ecx
.ndiv:
    vmulps  ymm0, ymm1, [rsi + rcx * 4]
    vmovaps [rdi + rcx * 4], ymm0
    add     ecx, 8
    cmp     ecx, 256
    jb      .ndiv
    vzeroupper
    inc     r12
    jmp     .norml
.normd:
    ; 2. min_C = min(20, hc_C), max_C = min(144, HC_CMAX)
    mov     r13d, 20
    cmp     r13, [hc_C]
    jbe     .m1
    mov     r13, [hc_C]
.m1:
    mov     r14d, 144
    cmp     r14, HC_CMAX
    jbe     .m2
    mov     r14d, HC_CMAX
.m2:
    cmp     r14, [hc_C]
    ja      .bs0
    mov     r14, [hc_C]
    inc     r14
    cmp     r14, HC_CMAX
    jbe     .bs0
    mov     r14d, HC_CMAX
.bs0:
    vxorps  xmm6, xmm6, xmm6                ; lo = 0.0
    vmovss  xmm7, [hc_one]                  ; hi = 1.0
    mov     ebp, 24
.bs:
    vaddss  xmm5, xmm6, xmm7
    vmulss  xmm5, xmm5, [hc_half]           ; mid
    xor     r10d, r10d                      ; total
    mov     r12, [m_expv]
.bsl:
    cmp     r12, Q_NL
    jae     .bsld
    mov     rax, r12
    shl     rax, 10
    lea     rsi, [hc_prob]
    add     rsi, rax
    xor     edx, edx
    xor     ecx, ecx
.bse:
    vmovss  xmm0, [rsi + rcx * 4]
    vucomiss xmm0, xmm5
    jb      .bsen
    inc     edx
.bsen:
    inc     ecx
    cmp     ecx, 256
    jb      .bse
    cmp     edx, r13d
    cmovb   edx, r13d
    cmp     edx, r14d
    cmova   edx, r14d
    add     r10, rdx
    inc     r12
    jmp     .bsl
.bsld:
    cmp     r10, [hc_Ntot]
    ja      .bs_hi
    vmovss  xmm7, xmm5                      ; total <= Ntot: lower hi
    jmp     .bsn
.bs_hi:
    vmovss  xmm6, xmm5                      ; total > Ntot: raise lo
.bsn:
    dec     ebp
    jnz     .bs
    ; 3. record hc_newC[l] at threshold hi (xmm7)
    xor     r10d, r10d
    mov     r12, [m_expv]
    lea     r11, [hc_newC]
.finl:
    cmp     r12, Q_NL
    jae     .adj
    mov     rax, r12
    shl     rax, 10
    lea     rsi, [hc_prob]
    add     rsi, rax
    xor     edx, edx
    xor     ecx, ecx
.fine:
    vmovss  xmm0, [rsi + rcx * 4]
    vucomiss xmm0, xmm7
    jb      .finen
    inc     edx
.finen:
    inc     ecx
    cmp     ecx, 256
    jb      .fine
    cmp     edx, r13d
    cmovb   edx, r13d
    cmp     edx, r14d
    cmova   edx, r14d
    mov     [r11 + r12 * 8], rdx
    add     r10, rdx
    inc     r12
    jmp     .finl
.adj:
    ; adjust hc_newC[] so sum == hc_Ntot exactly
    cmp     r10, [hc_Ntot]
    je      .apply
    jb      .grow
.shrink:
    mov     r12, [m_expv]
.shl:
    cmp     r10, [hc_Ntot]
    je      .apply
    cmp     r12, Q_NL
    jae     .shrink
    cmp     [r11 + r12 * 8], r13
    jbe     .shn
    dec     qword [r11 + r12 * 8]
    dec     r10
.shn:
    inc     r12
    jmp     .shl
.grow:
    mov     r12, [m_expv]
.grl:
    cmp     r10, [hc_Ntot]
    je      .apply
    cmp     r12, Q_NL
    jae     .grow
    cmp     [r11 + r12 * 8], r14
    jae     .grn
    inc     qword [r11 + r12 * 8]
    inc     r10
.grn:
    inc     r12
    jmp     .grl
.apply:
    ; 4. install hc_Cl[] / hc_off[] and clear L_TAB / hc_slot / hc_exp (slots moved)
    xor     r9d, r9d                        ; running offset
    mov     r12, [m_expv]
.appl:
    cmp     r12, Q_NL
    jae     .done
    mov     rax, [r11 + r12 * 8]
    lea     rcx, [hc_Cl]
    mov     [rcx + r12 * 8], rax
    lea     rcx, [hc_off]
    mov     [rcx + r12 * 8], r9
    add     r9, rax
    imul    rbx, r12, L_SIZE
    lea     rcx, [m_lw]
    mov     rbx, [rcx + rbx + L_TAB]
    mov     r15, r12
    shl     r15, 8
    xor     ecx, ecx
.clre:
    mov     qword [rbx + rcx * 8], 0
    mov     qword [rbx + 2048 + rcx * 8], 0
    lea     rax, [hc_slot]
    add     rax, r15
    mov     byte [rax + rcx], HC_NONE
    lea     rax, [hc_exp]
    lea     rdx, [r15 + rcx]
    mov     word [rax + rdx * 2], 0x7fff
    inc     ecx
    cmp     ecx, 256
    jb      .clre
    inc     r12
    jmp     .appl
.done:
    sfence
    mov     qword [hc_part_dn], 1
.bail:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; hc_warm_worker(edi = tid): steal layers from hc_warm_nx, upload top-hc_Cl[l] experts
hc_warm_worker:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 1544                       ; +0 tmp_score[256], +1024 want[256], +1280 free[256], +1536 max_score, +1540 chunk
.next_layer:
    mov     eax, 1
    lock xadd [hc_warm_nx], eax
    cmp     eax, Q_NL
    jae     .done
    mov     r12d, eax                       ; layer l
    mov     r14, r12
    shl     r14, 8                          ; l * 256
    lea     r13, [hc_score]
    lea     r13, [r13 + r14 * 4]            ; &hc_score[l][0]
    ; copy scores -> [rsp] and find max score
    vxorps  xmm7, xmm7, xmm7                ; max_score
    xor     ecx, ecx
.cp:
    vmovss  xmm0, [r13 + rcx * 4]
    vmovss  [rsp + rcx * 4], xmm0
    vmaxss  xmm7, xmm7, xmm0
    inc     ecx
    cmp     ecx, 256
    jb      .cp
    vxorps  xmm0, xmm0, xmm0
    vucomiss xmm7, xmm0
    jbe     .next_layer                     ; no picks recorded for this layer
    vmovss  [rsp + 1536], xmm7              ; preserve max_score across hc_chunk calls
    ; zero want[256]
    lea     rdi, [rsp + 1024]
    xor     eax, eax
    mov     ecx, 32
    rep     stosq
    ; select top hc_Cl[l] experts with score > 0
    lea     rax, [hc_Cl]
    mov     r15, [rax + r12 * 8]
.sel:
    test    r15, r15
    jz      .seld
    vxorps  xmm1, xmm1, xmm1                ; best score (must be > 0)
    mov     edx, -1                         ; best expert
    xor     ecx, ecx
.sc:
    vmovss  xmm0, [rsp + rcx * 4]
    vucomiss xmm0, xmm1
    jbe     .scn
    vmovss  xmm1, xmm0
    mov     edx, ecx
.scn:
    inc     ecx
    cmp     ecx, 256
    jb      .sc
    test    edx, edx
    js      .seld
    mov     byte [rsp + 1024 + rdx], 1
    mov     dword [rsp + rdx * 4], 0xbf800000 ; -1.0f
    dec     r15
    jmp     .sel
.seld:
    ; pass 1: keep cached slots that are in want[], collect the rest as free slots
    lea     r8, [hc_exp]
    lea     r8, [r8 + r14 * 2]
    xor     ebp, ebp                        ; nfree
    xor     ecx, ecx                        ; slot s
.p1:
    lea     rax, [hc_Cl]
    cmp     rcx, [rax + r12 * 8]
    jae     .p1d
    movzx   eax, word [r8 + rcx * 2]
    and     eax, 0x7fff
    cmp     eax, 256
    jae     .is_free
    cmp     byte [rsp + 1024 + rax], 0
    je      .is_free
    mov     byte [rsp + 1024 + rax], 0      ; already resident in VRAM
    jmp     .p1n
.is_free:
    mov     [rsp + 1280 + rbp], cl
    inc     ebp
.p1n:
    inc     ecx
    jmp     .p1
.p1d:
    ; pass 2: upload wanted experts into free slots
    xor     r15d, r15d                      ; expert e
.p2:
    cmp     r15d, 256
    jae     .norm
    cmp     byte [rsp + 1024 + r15], 0
    je      .p2n
    test    ebp, ebp
    jz      .norm
    dec     ebp
    movzx   ebx, byte [rsp + 1280 + rbp]    ; target slot
    xor     ecx, ecx                        ; chunk
.up:
    mov     [rsp + 1540], ecx
    mov     edi, r12d
    mov     esi, r15d
    mov     edx, ebx
    call    hc_chunk
    mov     ecx, [rsp + 1540]
    inc     ecx
    cmp     ecx, HC_CHUNKS
    jb      .up
.p2n:
    inc     r15d
    jmp     .p2
.norm:
    ; normalize hc_score[l] so max == hc_warm_hi for smooth decode adaptation
    vmovss  xmm0, [hc_warm_hi]
    vdivss  xmm0, xmm0, [rsp + 1536]
    vbroadcastss ymm1, xmm0
    xor     ecx, ecx
.nl:
    vmulps  ymm0, ymm1, [r13 + rcx * 4]
    vmovaps [r13 + rcx * 4], ymm0
    add     ecx, 8
    cmp     ecx, 256
    jb      .nl
    vzeroupper
    jmp     .next_layer
.done:
    add     rsp, 1544
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
