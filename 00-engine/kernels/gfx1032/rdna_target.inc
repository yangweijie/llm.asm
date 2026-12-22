; ISA and display strings for the shared KFD host and test programs.
%ifdef GFX1201
    %include "rdna4.inc"
    %define RDNA_NAME "RDNA4"
    %define RDNA_GFX  "gfx1201"
    %define RDNA_TAG  "[rdna4] "
%elifdef GFX1100
    %include "rdna3.inc"
    %define RDNA_NAME "RDNA3"
    %define RDNA_GFX  "gfx1100"
    %define RDNA_TAG  "[rdna3] "
%else
    %include "rdna2.inc"
    %define RDNA_NAME "RDNA2"
    %define RDNA_GFX  "gfx1032"
    %define RDNA_TAG  "[rdna2] "
%endif

; At _start, select a KFD GPU by its ordinal among the GPUs this build supports
; (kfd_init scans for the ISA match: RDNA2 preferred gfx1032, then the compatible
; dGPUs 100300/100301/100304; APUs / iGPUs are skipped).
; The R9700 probes take an optional GPU argument. Older GEMV/BW probes use GPU 0.
%macro KFD_TEST_GPU 0
    xor     edi, edi
%ifdef GFX1201
    cmp     qword [rsp], 1
    je      %%done
    cmp     qword [rsp], 2
    jne     %%bad
    extern  kfd_parse_gpu
    mov     rdi, [rsp + 16]
    call    kfd_parse_gpu
    mov     edi, eax
    jnc     %%done
%%bad:
    mov     edi, 2
    mov     eax, SYS_exit_group
    syscall
%%done:
%endif
%endmacro
