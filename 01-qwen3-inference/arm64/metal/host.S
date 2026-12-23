// Apple M4 Metal engine — pure arm64 assembly (Darwin Mach-O).
//
// Replaces the CPU transformer_forward of the arm64 engine: main.S parses
// argv and model_init (transformer.S, CPU loader) builds g_ctx, then
// transformer_forward here encodes every decode step as Metal compute
// dispatches (kernels.msl, compiled at runtime). Buffers wrap the mmap'd
// model and the CPU arena (unified memory, no copies).
//
// One command buffer per token: quantization runs on the GPU (quantize_q8_0)
// and every stage of every layer is chained with buffer memory barriers.
// Lazy initialisation on the first forward call.
//
// Build: make asm-llm-metal (see Makefile).

    .include "constants.inc"

// ---- transformer_forward frame: saves 16..95, locals 96.. -----------------
    .set V_POS,     96
    .set V_LOG,     104
    .set V_L,       112
    .set V_IN,      120
    .set V_QN,      128
    .set V_KN,      136
    .set V_POST,    144
    .set V_QP,      152
    .set V_KP,      160
    .set V_VP,      168
    .set V_OP,      176
    .set V_GP,      184
    .set V_UP,      192
    .set V_DP,      200
    .set V_DIMSTR,  208
    .set V_LKVOFF,  216
    .set V_KS,      224                 // f32 att_scale bits
    .set V_GQA,     228                 // u32 gqa_ratio
    .set V_TOKEN,   232
    .set V_FRAME,   256

    .section __TEXT,__cstring,cstring_literals

s_NSString:                                 .asciz "NSString"
s_sel_stringWithUTF8String:                 .asciz "stringWithUTF8String:"
s_sel_newCommandQueue:                      .asciz "newCommandQueue"
s_sel_commandBuffer:                        .asciz "commandBuffer"
s_sel_computeCommandEncoder:                .asciz "computeCommandEncoder"
s_sel_setComputePipelineState:              .asciz "setComputePipelineState:"
s_sel_setBuffer_offset_atIndex:             .asciz "setBuffer:offset:atIndex:"
s_sel_setBytes_length_atIndex:              .asciz "setBytes:length:atIndex:"
s_sel_dispatchThreadgroups_threadsPerThreadgroup: .asciz "dispatchThreadgroups:threadsPerThreadgroup:"
s_sel_memoryBarrierWithScope:               .asciz "memoryBarrierWithScope:"
s_sel_endEncoding:                          .asciz "endEncoding"
s_sel_commit:                               .asciz "commit"
s_sel_waitUntilCompleted:                   .asciz "waitUntilCompleted"
s_sel_newLibraryWithSource_options_error:   .asciz "newLibraryWithSource:options:error:"
s_sel_newFunctionWithName:                  .asciz "newFunctionWithName:"
s_sel_newComputePipelineStateWithFunction_error: .asciz "newComputePipelineStateWithFunction:error:"
s_sel_newBufferWithBytesNoCopy:             .asciz "newBufferWithBytesNoCopy:length:options:deallocator:"
s_sel_newBufferWithLength_options:          .asciz "newBufferWithLength:options:"
s_sel_localizedDescription:                 .asciz "localizedDescription"
s_sel_UTF8String:                           .asciz "UTF8String"
s_sel_status:                               .asciz "status"
s_sel_count:                                .asciz "count"
s_sel_objectAtIndex:                        .asciz "objectAtIndex:"
s_sel_recws:                                .asciz "recommendedMaxWorkingSetSize"
s_sel_contents:                             .asciz "contents"
s_sel_length:                               .asciz "length"
s_env_debug:                                .asciz "METAL_DEBUG"
s_env_device:                               .asciz "METAL_DEVICE"

s_k_gemv:   .asciz "gemv_q8_0"
s_k_rms:    .asciz "rmsnorm"
s_k_rope:   .asciz "rope_apply"
s_k_kv:     .asciz "kv_store"
s_k_attn:   .asciz "attn_decode"
s_k_silu:   .asciz "silu_mul"
s_k_vec:    .asciz "vec_add"
s_k_quant:  .asciz "quantize_q8_0"
s_k_rq:     .asciz "rmsnorm_quantize"
s_k_qk:     .asciz "qk_norm_rope"
s_k_rq_rows: .asciz "rmsnorm_quantize_rows"
s_k_gemv_x4: .asciz "gemv_q8_0_x4"
s_k_q_batch: .asciz "quantize_q8_0_batch"
s_k_silu_b:  .asciz "silu_mul_batch"
s_k_qk_b:    .asciz "qk_norm_rope_batch"
s_k_argmax:  .asciz "argmax_f32"
s_k_gemv_q4: .asciz "gemv_q4_0"
s_k_gemv_q4_16b: .asciz "gemv_q4_0_16b"
s_k_attnq: .asciz "attn_decode_quantize"
s_k_smq_b: .asciz "silu_mul_quantize_batch"
s_k_rrq_b: .asciz "residual_rmsnorm_quantize_rows"
s_k_attnb: .asciz "attn_decode_quantize_batch"
s_k_gemv_x4_16b: .asciz "gemv_q8_0_x4_16b"
s_k_gemv_q4_x4_w8: .asciz "gemv_q4_0_x4_w8"
s_k_attnq_gqa2: .asciz "attn_decode_quantize_gqa2_t256"
s_k_gemv_q4k: .asciz "gemv_q4_k"
s_k_gemv_q4k_x4: .asciz "gemv_q4_k_x4"
s_k_gemv_q4_x4: .asciz "gemv_q4_0_x4"
s_k_rrq: .asciz "residual_rmsnorm_quantize_128"
s_k_smq: .asciz "silu_mul_quantize"

msg_no_device:      .asciz "metal: no Metal device available\n"
msg_q4k:            .asciz "metal: Q4_K models are not supported on Metal yet\n"
msg_ws_warn:        .asciz "metal: warning: working set exceeds recommendedMaxWorkingSetSize, need="
msg_ws_mid:         .asciz " recommended="
msg_lib_failed:     .asciz "metal: newLibraryWithSource failed: "
msg_fn_failed:      .asciz "metal: kernel function missing: "
msg_pso_failed:     .asciz "metal: compute pipeline failed: "
msg_buf_failed:     .asciz "metal: buffer creation failed\n"
msg_cb_status:      .asciz "metal: command buffer failed, status="
msg_no_enc:         .asciz "metal: computeCommandEncoder returned nil\n"
msg_no_pso:         .asciz "metal: dispatch with nil pipeline\n"
msg_nl:             .asciz "\n"
tiny_msl:           .asciz "kernel void f(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 1.0f; }"

    .section __TEXT,__const
    .p2align 2
msl_src:
    .incbin "kernels.msl"
    .byte 0

    .data
    .p2align 3
err_slot:       .quad 0
m_inited:       .quad 0
m_debug:        .quad 0
m_q4_mask:      .quad 0
m_device:       .quad 0
m_queue:        .quad 0
m_lib:          .quad 0
m_pso:          .quad 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
m_model_buf:    .quad 0
m_arena_buf:    .quad 0
m_aux_buf:      .quad 0
m_aux_cpu:      .quad 0
m_batch_buf:    .quad 0
m_batch_cpu:    .quad 0
m_bscr_buf:     .quad 0
m_batch_size:   .quad 0
m_bscr_size:    .quad 0
bo_x:           .quad 0
bo_xb:          .quad 0
bo_qkv:         .quad 0
bo_att:         .quad 0
bo_gu:          .quad 0
bo_xq:          .quad 0
bo_cos:         .quad 0
bo_sin:         .quad 0
bs_xq:          .quad 0
m_model_base:   .quad 0
m_arena_base:   .quad 0
m_cb:           .quad 0
m_enc:          .quad 0
c_sel_setpso: .quad 0
c_sel_setbuffer: .quad 0
c_sel_setbytes: .quad 0
c_sel_dispatch: .quad 0
c_sel_cmdbuf: .quad 0
c_sel_enc: .quad 0
c_sel_endenc: .quad 0
c_sel_commit: .quad 0
c_sel_wait: .quad 0
c_sel_status: .quad 0
c_sel_barrier: .quad 0

pso_names:
    .quad s_k_gemv, s_k_rms, s_k_rope, s_k_kv, s_k_attn, s_k_silu, s_k_vec, s_k_quant, s_k_rq, s_k_qk
    .quad s_k_rq_rows, s_k_gemv_x4, s_k_q_batch, s_k_silu_b, s_k_qk_b, s_k_argmax, s_k_gemv_q4
    .quad s_k_gemv_q4_x4, s_k_rrq, s_k_smq, s_k_gemv_q4_16b, s_k_attnq, s_k_smq_b, s_k_rrq_b, s_k_attnb
    .quad s_k_gemv_x4_16b, s_k_gemv_q4_x4_w8, s_k_attnq_gqa2, s_k_gemv_q4k, s_k_gemv_q4k_x4

// buffer handle tables (filled by metal_init)
b_gemv:     .quad 0, 0, 0               // model, arena, arena
b_rms:      .quad 0, 0, 0               // arena, model, arena
b_arena2:   .quad 0, 0
b_arena3:   .quad 0, 0, 0
b_arena4:   .quad 0, 0, 0, 0
b_arena5:   .quad 0, 0, 0, 0, 0
b_attn:     .quad 0, 0, 0, 0, 0, 0   // arena x5 + aux
b_attnq:    .quad 0, 0, 0, 0, 0, 0, 0  // arena x5 + aux + arena(xq)
b_rqb:      .quad 0, 0, 0, 0          // batch, model, batch, batch
b_gmb:      .quad 0, 0, 0             // model, batch, batch
b_rrq:      .quad 0, 0, 0, 0, 0        // arena x2, model, arena x2
b_smq:      .quad 0, 0                // arena x2
b_smq_b:    .quad 0, 0                // batch x2
b_rrqb:     .quad 0, 0, 0, 0, 0        // batch, batch, model, batch, batch
b_attnb:    .quad 0, 0, 0, 0, 0, 0, 0  // batch, arena x2, batch, bscr, aux, batch
b_qb:       .quad 0, 0                // batch, batch
b_sb:       .quad 0
b_qkb:      .quad 0, 0, 0, 0, 0, 0, 0, 0, 0  // batch x3, model x2, batch x2, arena x2
b_attn_b:   .quad 0, 0, 0, 0, 0, 0    // batch, arena, arena, batch, arena, aux
b_batch2:   .quad 0, 0
b_argmax:   .quad 0, 0              // arena, aux
b_rq:       .quad 0, 0, 0, 0          // arena, model, arena, arena
b_qk:       .quad 0, 0, 0, 0, 0, 0, 0, 0, 0   // q,k,v,qn,kn,cos,sin,kc,vc

// threadgroup / grid shapes (MTLSize = 3 x u64, passed by reference)
t32:        .quad 32, 1, 1
t64:        .quad 64, 1, 1
t128:       .quad 128, 1, 1
t256:       .quad 256, 1, 1
t512:       .quad 512, 1, 1
t1024:      .quad 1024, 1, 1
g_gemv:     .quad 0, 1, 1
g_rms:      .quad 0, 1, 1
g_rope:     .quad 0, 1, 1
g_kv:       .quad 0, 1, 1
g_attn:     .quad 0, 1, 1
g_silu:     .quad 0, 1, 1
g_vec:      .quad 0, 1, 1
g_quant:    .quad 0, 1, 1
g_rq:       .quad 1, 1, 1
g_qk:       .quad 0, 1, 1
g_rqb:      .quad 4, 1, 1
g_gmb:      .quad 0, 1, 1
g_qb:       .quad 0, 1, 1
g_sb:       .quad 0, 1, 1
g_qkb:      .quad 0, 1, 1
g_argmax:   .quad 1, 1, 1
g_rrq:      .quad 1, 1, 1
g_smq:      .quad 0, 1, 1
g_smq_b:    .quad 0, 1, 1
g_attnb:    .quad 0, 1, 1

// scalar parameter tables: {value, size} pairs consumed by encode_dispatch
    .p2align 4
p_gemv:                             // w_off, xq_off, y_off, K, rows, fp16
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_rms:                              // x_off, w_off, o_off, n, eps
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
p_rope:                             // x_off, cos_off, sin_off, head_dim, n
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
p_kv:                               // k, v, kc, vc offsets, head_dim, max_seq, pos, n
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_attn:                             // q, kc, vc, out, scr offsets, hd, max_seq, pos, ratio, scale
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_attnq:                            // p_attn + xq_off, q_dim
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 8
    .quad 0, 4
p_silu:                             // g_off, u_off, n
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
p_vec:                              // d_off, s_off, n
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
p_quant:                            // x_off, o_off, K
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
p_rq:                               // x_off, w_off, o_off, q_off, n, eps
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
p_qk:                               // q,k,v,qn,kn,cos,sin,kc,vc offsets, hd, nh, nkv, maxseq, pos, eps
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4

    .p2align 4
p_rqb:    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_gmb:    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_gq4b:  // w_off, xq_off, y_off, K, rows, xq_stride, y_stride
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_rrq:   // res_off, add_off, w_off, o_off, q_off, n, eps
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
p_smq:   // g_off, q_off, stride, K
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
p_attnb: // q,kc,vc,o,scr offs, hd, max_seq, base_pos, gqa, scale, xq_off, q_dim, q/o/xq strides
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 8
    .quad 0, 4
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
p_rqb_f: // res_off, add_off, w_off, o_off, q_off, n, eps, xq_stride
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_smq_b: // g_off, q_off, hidden, stride, K, xq_stride
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_qb:    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_sb:    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_qkb:    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 8
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
    .quad 0, 4
p_argmax:
    .quad 0, 8
    .quad 0, 4
    .text

.macro addr reg, sym
    adrp \reg, \sym@PAGE
    add  \reg, \reg, \sym@PAGEOFF
.endm

// SEL reg, sym — reg = sel_registerName(sym). Clobbers x0, x16.
.macro SEL reg, sym
    addr x16, \sym
    mov  x0, x16
    bl   _sel_registerName
    mov  \reg, x0
.endm

// print_nserr(x1 = prefix): prefix + [err localizedDescription] + newline -> stderr
print_nserr:
    stp  x29, x30, [sp, #-48]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    mov  x0, #2
    bl   write_cstr                 // x1 still holds prefix
    addr x0, err_slot
    ldr  x20, [x0]
    cbz  x20, .Lpn_nl
    SEL  x9, s_sel_localizedDescription
    mov  x0, x20
    mov  x1, x9
    bl   _objc_msgSend
    cbz  x0, .Lpn_nl
    mov  x20, x0
    SEL  x9, s_sel_UTF8String
    mov  x0, x20
    mov  x1, x9
    bl   _objc_msgSend
    cbz  x0, .Lpn_nl
    mov  x1, x0
    mov  x0, #2
    bl   write_cstr
.Lpn_nl:
    mov  x0, #2
    addr x1, msg_nl
    bl   write_cstr
    ldp  x19, x20, [sp, #16]
    ldp  x21, x22, [sp, #32]
    ldp  x29, x30, [sp], #48
    ret

// die(): exit(3) after the caller already wrote its message
die:
    mov  x16, #SYS_exit
    svc  #0x80

// dbg(x0 = ptr): when METAL_DEBUG is set, write 16 raw bytes to stderr.
dbg:
    mov  x1, #16
// dbgn(x0 = ptr, x1 = len): when METAL_DEBUG is set, write raw bytes to stderr.
dbgn:
    addr x9, m_debug
    ldr  x9, [x9]
    cbz  x9, .Ldbg_ret
    mov  x2, x1
    mov  x1, x0
    mov  x0, #2
    b    sys_write_all
.Ldbg_ret:
    ret

// ---------------------------------------------------------------------------
// metal_init: one-time device/queue/library/pipeline/buffer setup.
// Exits the process on failure (nothing sensible to continue with).
// ---------------------------------------------------------------------------
    .globl metal_init
metal_init:
    stp  x29, x30, [sp, #-80]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]

    // METAL_DEBUG=1 enables the per-stage dumps in transformer_forward.
    addr x0, s_env_debug
    bl   _getenv
    cbz  x0, 1f
    addr x10, m_debug
    mov  x8, #1
    str  x8, [x10]
1:
    bl   _objc_autoreleasePoolPush
    // METAL_DEVICE=<n>: pick the nth device from MTLCopyAllDevices
    addr x0, s_env_device
    bl   _getenv
    cbz  x0, .Lmi_dev_default
    mov  x21, xzr
.Lmi_dev_parse:
    ldrb w8, [x0], #1
    cbz  w8, .Lmi_dev_parsed
    sub  w8, w8, #48
    cmp  w8, #9
    b.hi .Lmi_dev_default
    mov  x9, #10
    madd x21, x21, x9, x8
    b    .Lmi_dev_parse
.Lmi_dev_parsed:
    bl   _MTLCopyAllDevices
    mov  x22, x0
    cbz  x22, .Lmi_dev_default
    SEL  x9, s_sel_count
    mov  x0, x22
    mov  x1, x9
    bl   _objc_msgSend
    cmp  x21, x0
    b.hs .Lmi_dev_default
    SEL  x9, s_sel_objectAtIndex
    mov  x0, x22
    mov  x1, x9
    mov  x2, x21
    bl   _objc_msgSend
    mov  x19, x0
    b    .Lmi_dev_ready
.Lmi_dev_default:
    bl   _MTLCreateSystemDefaultDevice
    mov  x19, x0
.Lmi_dev_ready:
    cbz  x19, .Lmi_err_dev
    addr x10, m_device
    str  x19, [x10]
    addr x0, s_NSString
    bl   _objc_getClass
    mov  x20, x0
    SEL  x9, s_sel_stringWithUTF8String
    mov  x0, x20
    mov  x1, x9
    addr x2, msl_src
    bl   _objc_msgSend
    mov  x21, x0
    addr x10, err_slot
    str  xzr, [x10]
    SEL  x9, s_sel_newLibraryWithSource_options_error
    mov  x0, x19
    mov  x1, x9
    mov  x2, x21
    mov  x3, xzr
    addr x4, err_slot
    bl   _objc_msgSend
    cbz  x0, .Lmi_err_lib
    addr x10, m_lib
    str  x0, [x10]

    // queue = [device newCommandQueue]
    SEL  x9, s_sel_newCommandQueue
    mov  x0, x19
    mov  x1, x9
    bl   _objc_msgSend
    addr x10, m_queue
    str  x0, [x10]

    // pipelines for the seven kernels
    addr x22, pso_names
    addr x23, m_pso
    mov  x24, xzr
.Lmi_pso:
    cmp  x24, #30
    b.hs .Lmi_pso_done
    ldr  x21, [x22, x24, lsl #3]
    SEL  x9, s_sel_stringWithUTF8String
    mov  x0, x20
    mov  x1, x9
    mov  x2, x21
    bl   _objc_msgSend
    mov  x21, x0
    SEL  x9, s_sel_newFunctionWithName
    addr x10, m_lib
    ldr  x0, [x10]
    mov  x1, x9
    mov  x2, x21
    bl   _objc_msgSend
    cbz  x0, .Lmi_err_fn
    mov  x21, x0
    addr x10, err_slot
    str  xzr, [x10]
    SEL  x9, s_sel_newComputePipelineStateWithFunction_error
    mov  x0, x19
    mov  x1, x9
    mov  x2, x21
    addr x3, err_slot
    bl   _objc_msgSend
    cbz  x0, .Lmi_err_pso
    str  x0, [x23, x24, lsl #3]
    add  x24, x24, #1
    b    .Lmi_pso
.Lmi_pso_done:

    // Wrap the model mmap and the CPU arena as shared Metal buffers.
    addr x19, g_ctx
    ldr  w9, [x19, #CTX_Q4_MASK]
    addr x10, m_q4_mask
    str  w9, [x10]
    addr x10, m_model_base
    ldr  x8, [x19, #CTX_MMAP_BASE]
    str  x8, [x10]
    addr x10, m_arena_base
    ldr  x8, [x19, #CTX_ARENA_BASE]
    str  x8, [x10]

    SEL  x9, s_sel_newBufferWithBytesNoCopy
    addr x10, m_device
    ldr  x0, [x10]
    mov  x1, x9
    ldr  x2, [x19, #CTX_MMAP_BASE]
    ldr  x3, [x19, #CTX_MMAP_SIZE]
    mov  x8, #0x3fff
    add  x3, x3, x8
    mov  x9, #0x4000
    sub  x9, x9, #1
    bic  x3, x3, x9
    mov  x4, xzr
    mov  x5, xzr
    bl   _objc_msgSend
    cbz  x0, .Lmi_err_buf
    addr x10, m_model_buf
    str  x0, [x10]

    SEL  x9, s_sel_newBufferWithBytesNoCopy
    addr x10, m_device
    ldr  x0, [x10]
    mov  x1, x9
    ldr  x2, [x19, #CTX_ARENA_BASE]
    ldr  x3, [x19, #CTX_ARENA_SIZE]
    mov  x8, #0x3fff
    add  x3, x3, x8
    mov  x9, #0x4000
    sub  x9, x9, #1
    bic  x3, x3, x9
    mov  x4, xzr
    mov  x5, xzr
    bl   _objc_msgSend
    cbz  x0, .Lmi_err_buf
    addr x10, m_arena_buf
    str  x0, [x10]

    // aux buffer: one float per head for attention's inv
    SEL  x9, s_sel_newBufferWithLength_options
    addr x10, m_device
    ldr  x0, [x10]
    mov  x1, x9
    mov  x2, #8192
    mov  x3, xzr
    bl   _objc_msgSend
    cbz  x0, .Lmi_err_buf
    addr x10, m_aux_buf
    str  x0, [x10]
    mov  x20, x0
    SEL  x9, s_sel_contents
    mov  x0, x20
    mov  x1, x9
    bl   _objc_msgSend
    addr x10, m_aux_cpu
    str  x0, [x10]

    // ---- 4-token prefill scratch buffer ----
    ldr  x1, [x19, #CTX_DIM]
    ldr  x2, [x19, #CTX_HIDDEN_DIM]
    ldr  x3, [x19, #CTX_Q_DIM]
    ldr  x4, [x19, #CTX_KV_DIM]
    ldr  x5, [x19, #CTX_HEAD_DIM]
    mov  x6, x1
    cmp  x2, x6
    csel x6, x2, x6, hi
    cmp  x3, x6
    csel x6, x3, x6, hi
    lsr  x7, x6, #5
    add  x6, x6, x7, lsl #2
    add  x6, x6, #63
    and  x6, x6, #-64
    addr x10, bs_xq
    str  x6, [x10]
    mov  x21, xzr
    addr x10, bo_x
    str  x21, [x10]
    add  x21, x21, x1, lsl #4
    addr x10, bo_xb
    str  x21, [x10]
    add  x21, x21, x1, lsl #4
    addr x10, bo_qkv
    str  x21, [x10]
    add  x7, x3, x4
    add  x7, x7, x4
    add  x21, x21, x7, lsl #4
    addr x10, bo_att
    str  x21, [x10]
    add  x21, x21, x3, lsl #4
    addr x10, bo_gu
    str  x21, [x10]
    add  x21, x21, x2, lsl #5
    addr x10, bo_xq
    str  x21, [x10]
    add  x21, x21, x6, lsl #2
    addr x10, bo_cos
    str  x21, [x10]
    add  x21, x21, x5, lsl #3
    addr x10, bo_sin
    str  x21, [x10]
    add  x21, x21, x5, lsl #3
    mov  x8, #0x4000
    sub  x8, x8, #1
    add  x21, x21, x8
    bic  x21, x21, x8
    SEL  x9, s_sel_newBufferWithLength_options
    addr x10, m_device
    ldr  x0, [x10]
    mov  x1, x9
    mov  x2, x21
    mov  x3, xzr
    bl   _objc_msgSend
    cbz  x0, .Lmi_err_buf
    addr x10, m_batch_buf
    str  x0, [x10]
    addr x10, m_batch_size
    str  x21, [x10]
    mov  x20, x0
    SEL  x9, s_sel_contents
    mov  x0, x20
    mov  x1, x9
    bl   _objc_msgSend
    addr x10, m_batch_cpu
    str  x0, [x10]

    // ---- 4-token batch attention scratch: 4 * n_heads * max_seq floats ----
    ldr  x21, [x19, #CTX_N_HEADS]
    ldr  x2, [x19, #CTX_MAX_SEQ]
    mul  x21, x21, x2
    lsl  x21, x21, #4                // 4 tokens * 4 bytes
    add  x21, x21, #0xff
    bic  x21, x21, #0xff
    mov  x8, #0x4000
    cmp  x21, x8
    csel x21, x21, x8, hi
    SEL  x9, s_sel_newBufferWithLength_options
    addr x10, m_device
    ldr  x0, [x10]
    mov  x1, x9
    mov  x2, x21
    mov  x3, xzr
    bl   _objc_msgSend
    cbz  x0, .Lmi_err_buf
    addr x10, m_bscr_buf
    str  x0, [x10]
    addr x10, m_bscr_size
    str  x21, [x10]

    // buffer tables
    addr x10, m_model_buf
    ldr  x14, [x10]
    addr x10, m_arena_buf
    ldr  x15, [x10]
    addr x10, b_gemv
    str  x14, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    addr x10, b_rms
    str  x15, [x10, #0]
    str  x14, [x10, #8]
    str  x15, [x10, #16]
    addr x10, b_arena2
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    addr x10, b_arena3
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    addr x10, b_arena4
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    str  x15, [x10, #24]
    addr x10, b_arena5
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    str  x15, [x10, #24]
    str  x15, [x10, #32]
    addr x10, b_rq
    str  x15, [x10, #0]
    str  x14, [x10, #8]
    str  x15, [x10, #16]
    str  x15, [x10, #24]
    addr x10, b_qk
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    str  x14, [x10, #24]
    str  x14, [x10, #32]
    str  x15, [x10, #40]
    str  x15, [x10, #48]
    str  x15, [x10, #56]
    str  x15, [x10, #64]
    addr x10, b_attn
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    str  x15, [x10, #24]
    str  x15, [x10, #32]
    addr x9, m_aux_buf
    ldr  x9, [x9]
    str  x9, [x10, #40]
    addr x10, b_attnq
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    str  x15, [x10, #24]
    str  x15, [x10, #32]
    addr x9, m_aux_buf
    ldr  x9, [x9]
    str  x9, [x10, #40]
    str  x15, [x10, #48]
    addr x10, m_batch_buf
    ldr  x13, [x10]
    addr x10, b_rqb
    str  x13, [x10, #0]
    str  x14, [x10, #8]
    str  x13, [x10, #16]
    str  x13, [x10, #24]
    addr x10, b_gmb
    str  x14, [x10, #0]
    str  x13, [x10, #8]
    str  x13, [x10, #16]
    addr x10, b_qb
    str  x13, [x10, #0]
    str  x13, [x10, #8]
    addr x10, b_sb
    str  x13, [x10, #0]
    addr x10, b_qkb
    str  x13, [x10, #0]
    str  x13, [x10, #8]
    str  x13, [x10, #16]
    str  x14, [x10, #24]
    str  x14, [x10, #32]
    str  x13, [x10, #40]
    str  x13, [x10, #48]
    str  x15, [x10, #56]
    str  x15, [x10, #64]
    addr x10, b_attn_b
    str  x13, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    str  x13, [x10, #24]
    str  x15, [x10, #32]
    addr x9, m_aux_buf
    ldr  x9, [x9]
    str  x9, [x10, #40]
    addr x10, b_batch2
    str  x13, [x10, #0]
    str  x13, [x10, #8]
    addr x10, b_argmax
    str  x15, [x10, #0]
    addr x9, m_aux_buf
    ldr  x9, [x9]
    str  x9, [x10, #8]
    addr x10, b_rrq
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    str  x14, [x10, #16]
    str  x15, [x10, #24]
    str  x15, [x10, #32]
    addr x10, b_smq
    str  x15, [x10, #0]
    str  x15, [x10, #8]
    addr x10, b_smq_b
    str  x13, [x10, #0]
    str  x13, [x10, #8]
    addr x10, b_rrqb
    str  x13, [x10, #0]
    str  x13, [x10, #8]
    str  x14, [x10, #16]
    str  x13, [x10, #24]
    str  x13, [x10, #32]
    addr x10, b_attnb
    str  x13, [x10, #0]
    str  x15, [x10, #8]
    str  x15, [x10, #16]
    str  x13, [x10, #24]
    addr x9, m_bscr_buf
    ldr  x9, [x9]
    str  x9, [x10, #32]
    addr x9, m_aux_buf
    ldr  x9, [x9]
    str  x9, [x10, #40]
    str  x13, [x10, #48]

    // working-set budget check
    SEL  x9, s_sel_recws
    addr x10, m_device
    ldr  x0, [x10]
    mov  x1, x9
    bl   _objc_msgSend
    mov  x20, x0                   // recommendedMaxWorkingSetSize
    ldr  x21, [x19, #CTX_MMAP_SIZE]
    ldr  x8, [x19, #CTX_ARENA_SIZE]
    add  x21, x21, x8
    addr x10, m_batch_size
    ldr  x8, [x10]
    add  x21, x21, x8
    addr x10, m_bscr_size
    ldr  x8, [x10]
    add  x21, x21, x8
    cmp  x21, x20
    b.ls .Lmi_ws_ok
    mov  x0, #2
    addr x1, msg_ws_warn
    bl   write_cstr
    mov  x0, #2
    mov  x1, x21
    bl   write_u64
    mov  x0, #2
    addr x1, msg_ws_mid
    bl   write_cstr
    mov  x0, #2
    mov  x1, x20
    bl   write_u64
    mov  x0, #2
    addr x1, msg_nl
    bl   write_cstr
.Lmi_ws_ok:

    // cache hot selectors once (avoids per-dispatch sel_registerName)
    SEL  x9, s_sel_setComputePipelineState
    addr x10, c_sel_setpso
    str  x9, [x10]
    SEL  x9, s_sel_setBuffer_offset_atIndex
    addr x10, c_sel_setbuffer
    str  x9, [x10]
    SEL  x9, s_sel_setBytes_length_atIndex
    addr x10, c_sel_setbytes
    str  x9, [x10]
    SEL  x9, s_sel_dispatchThreadgroups_threadsPerThreadgroup
    addr x10, c_sel_dispatch
    str  x9, [x10]
    SEL  x9, s_sel_commandBuffer
    addr x10, c_sel_cmdbuf
    str  x9, [x10]
    SEL  x9, s_sel_computeCommandEncoder
    addr x10, c_sel_enc
    str  x9, [x10]
    SEL  x9, s_sel_endEncoding
    addr x10, c_sel_endenc
    str  x9, [x10]
    SEL  x9, s_sel_commit
    addr x10, c_sel_commit
    str  x9, [x10]
    SEL  x9, s_sel_waitUntilCompleted
    addr x10, c_sel_wait
    str  x9, [x10]
    SEL  x9, s_sel_status
    addr x10, c_sel_status
    str  x9, [x10]
    SEL  x9, s_sel_memoryBarrierWithScope
    addr x10, c_sel_barrier
    str  x9, [x10]
    addr x10, m_inited
    mov  x8, #1
    str  x8, [x10]
    b    .Lmi_ret

.Lmi_err_dev:
    mov  x0, #2
    addr x1, msg_no_device
    bl   write_cstr
    mov  x0, #3
    bl   die

.Lmi_err_lib:
    addr x1, msg_lib_failed
    bl   print_nserr
    mov  x0, #3
    bl   die
.Lmi_err_pso:
    addr x1, msg_pso_failed
    bl   print_nserr
    mov  x0, #3
    bl   die
.Lmi_err_fn:
    mov  x0, #2
    addr x1, msg_fn_failed
    bl   write_cstr
    mov  x0, x21
    SEL  x9, s_sel_UTF8String
    mov  x1, x9
    bl   _objc_msgSend
    mov  x1, x0
    mov  x0, #2
    bl   write_cstr
    mov  x0, #2
    addr x1, msg_nl
    bl   write_cstr
    mov  x0, #3
    bl   die
.Lmi_err_buf:
    mov  x0, #2
    addr x1, msg_buf_failed
    bl   write_cstr
    mov  x0, #3
    bl   die

.Lmi_ret:
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ---------------------------------------------------------------------------
// encode_dispatch(pso x0, bufs x1, nbufs x2, params x3, nparams x4,
//                 grid x5, threads x6): encodes one dispatch into m_enc.
// ---------------------------------------------------------------------------
encode_dispatch:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    mov  x19, x0
    mov  x20, x1
    mov  x21, x2
    mov  x22, x3
    mov  x23, x4
    mov  x24, x5
    mov  x25, x6
    cbnz x19, 2f
    mov  x0, #2
    addr x1, msg_no_pso
    bl   write_cstr
    mov  x0, #3
    bl   die
2:
    addr x9, c_sel_setpso
    ldr  x9, [x9]
    addr x10, m_enc
    ldr  x0, [x10]
    mov  x1, x9
    mov  x2, x19
    bl   _objc_msgSend

    mov  x26, xzr
.Led_buf:
    cmp  x26, x21
    b.hs .Led_buf_done
    addr x9, c_sel_setbuffer
    ldr  x9, [x9]
    addr x10, m_enc
    ldr  x0, [x10]
    mov  x1, x9
    ldr  x2, [x20, x26, lsl #3]
    mov  x3, xzr
    mov  x4, x26
    bl   _objc_msgSend
    add  x26, x26, #1
    b    .Led_buf
.Led_buf_done:

    mov  x26, xzr
.Led_par:
    cmp  x26, x23
    b.hs .Led_par_done
    addr x9, c_sel_setbytes
    ldr  x9, [x9]
    addr x10, m_enc
    ldr  x0, [x10]
    mov  x1, x9
    add  x2, x22, x26, lsl #4
    ldr  x3, [x2, #8]
    add  x4, x21, x26
    bl   _objc_msgSend
    add  x26, x26, #1
    b    .Led_par
.Led_par_done:

    addr x9, c_sel_dispatch
    ldr  x9, [x9]
    addr x10, m_enc
    ldr  x0, [x10]
    mov  x1, x9
    mov  x2, x24
    mov  x3, x25
    bl   _objc_msgSend

    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// cb_begin: create a command buffer and its compute encoder.
cb_begin:
    stp  x29, x30, [sp, #-32]!
    stp  x19, x20, [sp, #16]
    addr x19, m_cb
    addr x20, m_enc
    addr x9, c_sel_cmdbuf
    ldr  x9, [x9]
    addr x10, m_queue
    ldr  x0, [x10]
    mov  x1, x9
    bl   _objc_msgSend
    str  x0, [x19]
    addr x9, c_sel_enc
    ldr  x9, [x9]
    ldr  x0, [x19]
    mov  x1, x9
    bl   _objc_msgSend
    str  x0, [x20]
    cbnz x0, .Lcb_ok
    mov  x0, #2
    addr x1, msg_no_enc
    bl   write_cstr
    mov  x0, #3
    bl   die
.Lcb_ok:
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret

// cb_wait: endEncoding, commit, waitUntilCompleted.
cb_wait:
    stp  x29, x30, [sp, #-32]!
    stp  x19, x20, [sp, #16]
    addr x19, m_enc
    addr x20, m_cb
    addr x9, c_sel_endenc
    ldr  x9, [x9]
    ldr  x0, [x19]
    mov  x1, x9
    bl   _objc_msgSend
    addr x9, c_sel_commit
    ldr  x9, [x9]
    ldr  x0, [x20]
    mov  x1, x9
    bl   _objc_msgSend
    addr x9, c_sel_wait
    ldr  x9, [x9]
    ldr  x0, [x20]
    mov  x1, x9
    bl   _objc_msgSend
    addr x9, c_sel_status
    ldr  x9, [x9]
    ldr  x0, [x20]
    mov  x1, x9
    bl   _objc_msgSend
    cmp  x0, #4
    b.eq .Lcw_ok
    mov  x19, x0
    mov  x0, #2
    addr x1, msg_cb_status
    bl   write_cstr
    mov  x0, #2
    mov  x1, x19
    bl   write_u64
    mov  x0, #2
    addr x1, msg_nl
    bl   write_cstr
    mov  x0, #3
    bl   die
.Lcw_ok:
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret

// barrier: buffer-scope memory barrier between dispatches in one encoder.
barrier:
    stp  x29, x30, [sp, #-16]!
    addr x9, c_sel_barrier
    ldr  x9, [x9]
    addr x10, m_enc
    ldr  x0, [x10]
    mov  x1, x9
    mov  x2, #1                    // MTLBarrierScopeBuffers
    bl   _objc_msgSend
    ldp  x29, x30, [sp], #16
    ret

// ---------------------------------------------------------------------------
// Kernel wrappers. Each fills a static {value,size} table and encodes one
// dispatch. All of them assume x19 == g_ctx and preserve x19-x28.
// ---------------------------------------------------------------------------

// k_gemv(w x0, xq x1, y x2, K x3, rows x4)
k_gemv:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_model_base
    ldr  x6, [x5]
    sub  x6, x0, x6                 // w_off (model)
    addr x5, m_arena_base
    ldr  x7, [x5]
    sub  x8, x1, x7                 // xq_off (arena)
    sub  x9, x2, x7                 // y_off (arena)
    addr x10, p_gemv
    str  x6, [x10, #0]
    str  x8, [x10, #16]
    str  x9, [x10, #32]
    str  x3, [x10, #48]
    str  x4, [x10, #64]
    ldr  w11, [x19, #CTX_FP16_SCALES]
    str  w11, [x10, #80]
    addr x10, g_gemv
    add  x11, x4, #7
    lsr  x11, x11, #3               // ceil(rows / 8): 8 rows per threadgroup
    mov  x12, #512
    cmp  x11, x12
    csel x11, x11, x12, lo          // cap grid; kernel grid-strides the rest
    str  x11, [x10]
    addr x10, m_pso
    ldr  x0, [x10, #0]
    addr x1, b_gemv
    mov  x2, #3
    addr x3, p_gemv
    mov  x4, #6
    addr x5, g_gemv
    addr x6, t128
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_gemv_q4(w x0, xq x1, y x2, K x3, rows x4): Q4_0 weights, fp16 scales.
// rows >= 4096 uses the 16-byte-load variant (32 rows/threadgroup).
k_gemv_q4:
    stp  x29, x30, [sp, #-16]!
    mov  x13, x5                    // keep the mask bit (x5 is scratch below)
    addr x5, m_model_base
    ldr  x6, [x5]
    sub  x6, x0, x6                 // w_off (model)
    addr x5, m_arena_base
    ldr  x7, [x5]
    sub  x8, x1, x7                 // xq_off (arena)
    sub  x9, x2, x7                 // y_off (arena)
    addr x10, p_gemv
    str  x6, [x10, #0]
    str  x8, [x10, #16]
    str  x9, [x10, #32]
    str  x3, [x10, #48]
    str  x4, [x10, #64]
    addr x10, g_gemv
    ldr  w11, [x19, #CTX_Q4_TYPE]
    cmp  w11, #2
    b.ne .Lgq4_q40
    cmp  w13, #7
    beq .Lgq4_q40                  /* tied embed / LM head stays Q4_0 */
    add  x11, x4, #3
    lsr  x11, x11, #2              /* ceil(rows / 4), same as gemv_q4_0 8b */
    mov  x12, #512
    cmp  x11, x12
    csel x11, x11, x12, lo
    str  x11, [x10]
    addr x10, m_pso
    ldr  x0, [x10, #224]           /* pso[28] gemv_q4_k */
    b    .Lgq4_go
.Lgq4_q40:
    mov  x12, #512
    cmp  x4, #32768
    b.hs .Lgq4_16b
    add  x11, x4, #3
    lsr  x11, x11, #2               // ceil(rows / 4)
    cmp  x11, x12
    csel x11, x11, x12, lo
    str  x11, [x10]
    addr x10, m_pso
    ldr  x0, [x10, #128]            // pso[16] gemv_q4_0
    b    .Lgq4_go
.Lgq4_16b:
    add  x11, x4, #31
    lsr  x11, x11, #5               // ceil(rows / 32)
    cmp  x11, x12
    csel x11, x11, x12, lo
    str  x11, [x10]
    addr x10, m_pso
    ldr  x0, [x10, #160]            // pso[20] gemv_q4_0_16b
.Lgq4_go:
    addr x1, b_gemv
    mov  x2, #3
    addr x3, p_gemv
    mov  x4, #5
    addr x5, g_gemv
    addr x6, t128
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_proj(w x0, xq x1, y x2, K x3, rows x4, q4_bit w5): Q8_0 or Q4_0 by model mask
k_proj:
    addr x6, m_q4_mask
    ldr  w7, [x6]
    lsr  w7, w7, w5
    tbz  w7, #0, .Lkp_q8
    b    k_gemv_q4
.Lkp_q8:
    b    k_gemv

// k_rmsnorm(x x0, w x1, out x2, n x3, rows x4, eps s0)
k_rmsnorm:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_arena_base
    ldr  x6, [x5]
    sub  x7, x0, x6                 // x_off (arena)
    addr x5, m_model_base
    ldr  x8, [x5]
    sub  x8, x1, x8                 // w_off (model)
    sub  x9, x2, x6                 // out_off (arena)
    addr x10, p_rms
    str  x7, [x10, #0]
    str  x8, [x10, #16]
    str  x9, [x10, #32]
    str  x3, [x10, #48]
    fmov w11, s0
    str  w11, [x10, #64]
    addr x10, g_rms
    str  x4, [x10]
    addr x10, m_pso
    ldr  x0, [x10, #8]
    addr x1, b_rms
    mov  x2, #3
    addr x3, p_rms
    mov  x4, #5
    addr x5, g_rms
    addr x6, t32
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_rope(x x0, cos x1, sin x2, head_dim x3, n x4)
k_rope:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_arena_base
    ldr  x6, [x5]
    sub  x7, x0, x6
    sub  x8, x1, x6
    sub  x9, x2, x6
    addr x10, p_rope
    str  x7, [x10, #0]
    str  x8, [x10, #16]
    str  x9, [x10, #32]
    str  x3, [x10, #48]
    str  x4, [x10, #64]
    add  x11, x4, #63
    lsr  x11, x11, #6
    addr x10, g_rope
    str  x11, [x10]
    addr x10, m_pso
    ldr  x0, [x10, #16]
    addr x1, b_arena3
    mov  x2, #3
    addr x3, p_rope
    mov  x4, #5
    addr x5, g_rope
    addr x6, t64
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_kv_store(k x0, v x1, kc x2, vc x3, head_dim x4, max_seq x5, pos x6, n x7)
k_kv_store:
    stp  x29, x30, [sp, #-16]!
    addr x8, m_arena_base
    ldr  x9, [x8]
    sub  x10, x0, x9
    sub  x11, x1, x9
    sub  x12, x2, x9
    sub  x13, x3, x9
    addr x14, p_kv
    str  x10, [x14, #0]
    str  x11, [x14, #16]
    str  x12, [x14, #32]
    str  x13, [x14, #48]
    str  x4, [x14, #64]
    str  x5, [x14, #80]
    str  x6, [x14, #96]
    str  x7, [x14, #112]
    add  x15, x7, #63
    lsr  x15, x15, #6
    addr x14, g_kv
    str  x15, [x14]
    addr x10, m_pso
    ldr  x0, [x10, #24]
    addr x1, b_arena4
    mov  x2, #4
    addr x3, p_kv
    mov  x4, #8
    addr x5, g_kv
    addr x6, t64
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_attn(q x0, kc x1, vc x2, out x3, scr x4, head_dim x5, max_seq x6,
//        pos x7, ratio w8, scale s0)
// k_attn(q x0, kc x1, vc x2, o x3, scr x4, hd x5, max_seq x6, pos x7,
//        gqa w8, scale s0, xq x11): fused attention + quantize of attn_out -> xq
k_attn:
    stp  x29, x30, [sp, #-16]!
    mov  w16, w8
    fmov w15, s0
    mov  x17, x11
    addr x9, m_arena_base
    ldr  x9, [x9]
    sub  x10, x0, x9
    sub  x11, x1, x9
    sub  x12, x2, x9
    sub  x13, x3, x9
    sub  x14, x4, x9
    sub  x17, x17, x9
    addr x9, p_attnq
    str  x10, [x9, #0]
    str  x11, [x9, #16]
    str  x12, [x9, #32]
    str  x13, [x9, #48]
    str  x14, [x9, #64]
    str  x5, [x9, #80]
    str  x6, [x9, #96]
    str  x7, [x9, #112]
    str  w16, [x9, #128]
    str  w15, [x9, #144]
    str  x17, [x9, #160]
    ldr  w10, [x19, #CTX_Q_DIM]
    str  w10, [x9, #176]
    ldr  x10, [x19, #CTX_N_HEADS]
    ldr  x11, [x19, #CTX_N_KV_HEADS]
    udiv x12, x10, x11
    cmp  x12, #2
    b.ne .Lattn_generic
    addr x9, g_attn
    str  x11, [x9]                  // grid = n_kv_heads (2 q heads per tg)
    addr x10, m_pso
    ldr  x0, [x10, #216]            // pso[27] attn_decode_quantize_gqa2_t256
    addr x6, t256
    b    .Lattn_go
.Lattn_generic:
    addr x9, g_attn
    str  x10, [x9]                  // grid = n_heads
    addr x10, m_pso
    ldr  x0, [x10, #168]            // pso[21] attn_decode_quantize
    addr x6, t128
.Lattn_go:
    addr x1, b_attnq
    mov  x2, #7
    addr x3, p_attnq
    mov  x4, #12
    addr x5, g_attn
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_silu(gate x0, up x1, n x2)
k_silu:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_arena_base
    ldr  x6, [x5]
    sub  x7, x0, x6
    sub  x8, x1, x6
    addr x9, p_silu
    str  x7, [x9, #0]
    str  x8, [x9, #16]
    str  x2, [x9, #32]
    add  x10, x2, #63
    lsr  x10, x10, #6
    addr x9, g_silu
    str  x10, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #40]
    addr x1, b_arena2
    mov  x2, #2
    addr x3, p_silu
    mov  x4, #3
    addr x5, g_silu
    addr x6, t64
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_vec_add(dst x0, src x1, n x2)
k_vec_add:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_arena_base
    ldr  x6, [x5]
    sub  x7, x0, x6
    sub  x8, x1, x6
    addr x9, p_vec
    str  x7, [x9, #0]
    str  x8, [x9, #16]
    str  x2, [x9, #32]
    add  x10, x2, #63
    lsr  x10, x10, #6
    addr x9, g_vec
    str  x10, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #48]
    addr x1, b_arena2
    mov  x2, #2
    addr x3, p_vec
    mov  x4, #3
    addr x5, g_vec
    addr x6, t64
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_quantize(x x0, out x1, K x2): quantize_x_q8_0 on the GPU
k_quantize:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_arena_base
    ldr  x6, [x5]
    sub  x7, x0, x6
    sub  x8, x1, x6
    addr x9, p_quant
    str  x7, [x9, #0]
    str  x8, [x9, #16]
    str  x2, [x9, #32]
    lsr  x10, x2, #5
    addr x9, g_quant
    str  x10, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #56]
    addr x1, b_arena2
    mov  x2, #2
    addr x3, p_quant
    mov  x4, #3
    addr x5, g_quant
    addr x6, t32
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_rq(x x0, w x1, out x2, xq x3, n x4, eps s0): fused rmsnorm + quantize
// k_rrq(res x0, add x1, w x2(model), o x3, q x4, n x5, eps s0):
// fused vec_add + rmsnorm_quantize (128 threads, bit-identical to both).
k_rrq:
    stp  x29, x30, [sp, #-16]!
    addr x6, m_arena_base
    ldr  x7, [x6]
    sub  x8, x0, x7                 // res_off
    sub  x9, x1, x7                 // add_off
    sub  x10, x3, x7                // o_off
    sub  x11, x4, x7                // q_off
    addr x6, m_model_base
    ldr  x12, [x6]
    sub  x12, x2, x12               // w_off (model)
    addr x13, p_rrq
    str  x8, [x13, #0]
    str  x9, [x13, #16]
    str  x12, [x13, #32]
    str  x10, [x13, #48]
    str  x11, [x13, #64]
    str  x5, [x13, #80]
    fmov w14, s0
    str  w14, [x13, #96]
    addr x10, m_pso
    ldr  x0, [x10, #144]            // pso[18] residual_rmsnorm_quantize_128
    addr x1, b_rrq
    mov  x2, #5
    addr x3, p_rrq
    mov  x4, #7
    addr x5, g_rrq
    addr x6, t512
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_smq(gate x0, q x1, stride x2(floats), K x3): fused silu_mul + quantize_q8_0
k_smq:
    stp  x29, x30, [sp, #-16]!
    addr x6, m_arena_base
    ldr  x7, [x6]
    sub  x8, x0, x7                 // g_off
    sub  x9, x1, x7                 // q_off
    addr x10, p_smq
    str  x8, [x10, #0]
    str  x9, [x10, #16]
    str  w2, [x10, #32]
    str  w3, [x10, #48]
    addr x10, g_smq
    lsr  x11, x3, #5                // K/32 blocks
    str  x11, [x10]
    addr x10, m_pso
    ldr  x0, [x10, #152]            // pso[19] silu_mul_quantize
    addr x1, b_smq
    mov  x2, #2
    addr x3, p_smq
    mov  x4, #4
    addr x5, g_smq
    addr x6, t32
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_smq_b(): fused silu_mul_batch + quantize_q8_0_batch over the 4-token chunk
k_smq_b:
    stp  x29, x30, [sp, #-16]!
    addr x9, bo_gu
    ldr  x10, [x9]
    addr x8, p_smq_b
    str  x10, [x8, #0]
    addr x9, bo_xq
    ldr  x11, [x9]
    str  x11, [x8, #16]
    ldr  x12, [x19, #CTX_HIDDEN_DIM]
    str  w12, [x8, #32]
    lsl  x13, x12, #1
    str  w13, [x8, #48]
    str  w12, [x8, #64]
    addr x9, bs_xq
    ldr  x14, [x9]
    str  w14, [x8, #80]
    lsr  x15, x12, #5
    lsl  x15, x15, #2
    addr x9, g_smq_b
    str  x15, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #176]            // pso[22] silu_mul_quantize_batch
    addr x1, b_smq_b
    mov  x2, #2
    addr x3, p_smq_b
    mov  x4, #6
    addr x5, g_smq_b
    addr x6, t32
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_attnb_b(lkvoFF x0, base_pos w1): 4-token batched attention + quantize -> bxq
k_attnb_b:
    stp  x29, x30, [sp, #-16]!
    addr x8, p_attnb
    addr x9, bo_qkv
    ldr  x10, [x9]
    str  x10, [x8, #0]               // q_off (batch)
    addr x9, m_arena_base
    ldr  x11, [x9]
    ldr  x12, [x19, #CTX_BUF_K_CACHE]
    sub  x12, x12, x11
    add  x12, x12, x0
    str  x12, [x8, #16]              // kc_off (arena)
    ldr  x12, [x19, #CTX_BUF_V_CACHE]
    sub  x12, x12, x11
    add  x12, x12, x0
    str  x12, [x8, #32]              // vc_off (arena)
    addr x9, bo_att
    ldr  x10, [x9]
    str  x10, [x8, #48]              // o_off (batch)
    mov  x10, xzr
    str  x10, [x8, #64]              // scr_off (bscr base)
    ldr  x10, [x19, #CTX_HEAD_DIM]
    str  w10, [x8, #80]
    ldr  x10, [x19, #CTX_MAX_SEQ]
    str  w10, [x8, #96]
    str  w1, [x8, #112]              // base_pos
    ldr  x10, [x19, #CTX_N_HEADS]
    ldr  x12, [x19, #CTX_N_KV_HEADS]
    udiv x13, x10, x12
    str  w13, [x8, #128]             // gqa_ratio
    ldr  x13, [x19, #CTX_HEAD_DIM]
    scvtf s0, x13
    fsqrt s0, s0
    fmov s1, #1.0
    fdiv s2, s1, s0
    fmov w13, s2
    str  w13, [x8, #144]             // scale
    addr x9, bo_xq
    ldr  x13, [x9]
    str  x13, [x8, #160]             // xq_off (batch)
    ldr  x13, [x19, #CTX_Q_DIM]
    str  w13, [x8, #176]             // q_dim
    ldr  x12, [x19, #CTX_KV_DIM]
    add  x13, x13, x12
    add  x13, x13, x12
    lsl  x13, x13, #2
    str  x13, [x8, #192]             // q_stride
    ldr  x13, [x19, #CTX_Q_DIM]
    lsl  x13, x13, #2
    str  x13, [x8, #208]             // o_stride
    addr x9, bs_xq
    ldr  x13, [x9]
    str  x13, [x8, #224]             // xq_stride (batch xq row = bs_xq)
    ldr  x10, [x19, #CTX_N_HEADS]
    lsl  x10, x10, #2
    addr x9, g_attnb
    str  x10, [x9]                   // grid = 4 * n_heads
    addr x10, m_pso
    ldr  x0, [x10, #192]             // pso[24] attn_decode_quantize_batch
    addr x1, b_attnb
    mov  x2, #7
    addr x3, p_attnb
    mov  x4, #15
    addr x5, g_attnb
    addr x6, t128
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_rqb_res(w x0): fused vec_add_b + rmsnorm_quantize_rows over the 4-token chunk
k_rqb_res:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_model_base
    ldr  x6, [x5]
    sub  x7, x0, x6                  // w_off (model)
    addr x8, p_rqb_f
    addr x9, bo_x
    ldr  x10, [x9]
    str  x10, [x8, #0]               // res_off
    addr x9, bo_xb
    ldr  x10, [x9]
    str  x10, [x8, #16]              // add_off
    str  x7, [x8, #32]               // w_off
    str  x10, [x8, #48]              // o_off = bxb
    addr x9, bo_xq
    ldr  x10, [x9]
    str  x10, [x8, #64]              // q_off
    ldr  x10, [x19, #CTX_DIM]
    str  w10, [x8, #80]              // n
    ldr  w10, [x19, #CTX_RMS_EPS]
    str  w10, [x8, #96]              // eps
    addr x9, bs_xq
    ldr  x10, [x9]
    str  w10, [x8, #112]             // xq_stride
    addr x10, m_pso
    ldr  x0, [x10, #184]             // pso[23] residual_rmsnorm_quantize_rows
    addr x1, b_rrqb
    mov  x2, #5
    addr x3, p_rqb_f
    mov  x4, #8
    addr x5, g_rqb
    addr x6, t256
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

k_rq:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_arena_base
    ldr  x6, [x5]
    sub  x7, x0, x6                 // x_off (arena)
    addr x5, m_model_base
    ldr  x8, [x5]
    sub  x8, x1, x8                 // w_off (model)
    sub  x9, x2, x6                 // o_off (arena)
    sub  x10, x3, x6                // q_off (arena)
    addr x11, p_rq
    str  x7, [x11, #0]
    str  x8, [x11, #16]
    str  x9, [x11, #32]
    str  x10, [x11, #48]
    str  x4, [x11, #64]
    fmov w12, s0
    str  w12, [x11, #80]
    addr x10, m_pso
    ldr  x0, [x10, #64]             // pso[8] = rmsnorm_quantize
    addr x1, b_rq
    mov  x2, #4
    addr x3, p_rq
    mov  x4, #6
    addr x5, g_rq
    addr x6, t256
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_qk(qn x0, kn x1, kc x2, vc x3, pos x4): fused qk RMSNorm + RoPE + KV store.
// Reads q/k/v/q_norm/k_norm/cos/sin/head_dim/n_heads/n_kv_heads/max_seq/eps
// from g_ctx (x19).
k_qk:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_arena_base
    ldr  x6, [x5]                   // arena base
    addr x5, m_model_base
    ldr  x7, [x5]                   // model base
    addr x8, p_qk
    ldr  x9, [x19, #CTX_BUF_Q]
    sub  x9, x9, x6
    str  x9, [x8, #0]
    ldr  x9, [x19, #CTX_BUF_K]
    sub  x9, x9, x6
    str  x9, [x8, #16]
    ldr  x9, [x19, #CTX_BUF_V]
    sub  x9, x9, x6
    str  x9, [x8, #32]
    sub  x9, x0, x7
    str  x9, [x8, #48]
    sub  x9, x1, x7
    str  x9, [x8, #64]
    ldr  x9, [x19, #CTX_BUF_COS]
    sub  x9, x9, x6
    str  x9, [x8, #80]
    ldr  x9, [x19, #CTX_BUF_SIN]
    sub  x9, x9, x6
    str  x9, [x8, #96]
    sub  x9, x2, x6
    str  x9, [x8, #112]
    sub  x9, x3, x6
    str  x9, [x8, #128]
    ldr  x9, [x19, #CTX_HEAD_DIM]
    str  x9, [x8, #144]
    ldr  x9, [x19, #CTX_N_HEADS]
    str  x9, [x8, #160]
    ldr  x9, [x19, #CTX_N_KV_HEADS]
    str  x9, [x8, #176]
    ldr  x9, [x19, #CTX_MAX_SEQ]
    str  x9, [x8, #192]
    str  x4, [x8, #208]
    ldr  w9, [x19, #CTX_RMS_EPS]
    str  w9, [x8, #224]
    ldr  x10, [x19, #CTX_N_HEADS]
    ldr  x11, [x19, #CTX_N_KV_HEADS]
    add  x10, x10, x11
    addr x9, g_qk
    str  x10, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #72]             // pso[9] = qk_norm_rope
    addr x1, b_qk
    mov  x2, #9
    addr x3, p_qk
    mov  x4, #15
    addr x5, g_qk
    addr x6, t32
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// ---------------------------------------------------------------------------
// 4-token prefill wrappers (all read g_ctx via x19).
// ---------------------------------------------------------------------------

// k_rqb(x0 = w ptr in model): rmsnorm_quantize_rows over the 4-token batch.
k_rqb:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_model_base
    ldr  x6, [x5]
    sub  x7, x0, x6
    addr x8, p_rqb
    addr x9, bo_x
    ldr  x10, [x9]
    str  x10, [x8, #0]
    str  x7, [x8, #16]
    addr x9, bo_xb
    ldr  x10, [x9]
    str  x10, [x8, #32]
    addr x9, bo_xq
    ldr  x10, [x9]
    str  x10, [x8, #48]
    ldr  x10, [x19, #CTX_DIM]
    str  x10, [x8, #64]
    ldr  w10, [x19, #CTX_RMS_EPS]
    str  w10, [x8, #80]
    addr x9, bs_xq
    ldr  x10, [x9]
    str  w10, [x8, #96]
    addr x10, m_pso
    ldr  x0, [x10, #80]             // pso[10] rmsnorm_quantize_rows
    addr x1, b_rqb
    mov  x2, #4
    addr x3, p_rqb
    mov  x4, #7
    addr x5, g_rqb
    addr x6, t256
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_gemv_x4(x0 = w ptr in model, x1 = rows, x2 = K, x3 = y_off, x4 = y_stride)
k_gemv_x4:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_model_base
    ldr  x6, [x5]
    sub  x7, x0, x6
    addr x8, p_gmb
    str  x7, [x8, #0]
    addr x9, bo_xq
    ldr  x10, [x9]
    str  x10, [x8, #16]
    str  x3, [x8, #32]
    str  x2, [x8, #48]
    str  x1, [x8, #64]
    ldr  w10, [x19, #CTX_FP16_SCALES]
    str  w10, [x8, #80]
    addr x9, bs_xq
    ldr  x10, [x9]
    str  w10, [x8, #96]
    str  w4, [x8, #112]
    mov  x12, #512
    cmp  x1, #4096
    b.hs .Lgx4_16b
    add  x11, x1, #7
    lsr  x11, x11, #3
    cmp  x11, x12
    csel x11, x11, x12, lo
    addr x9, g_gmb
    str  x11, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #88]             // pso[11] gemv_q8_0_x4
    b    .Lgx4_go
.Lgx4_16b:
    add  x11, x1, #31
    lsr  x11, x11, #5
    cmp  x11, x12
    csel x11, x11, x12, lo
    addr x9, g_gmb
    str  x11, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #200]            // pso[25] gemv_q8_0_x4_16b
.Lgx4_go:
    addr x1, b_gmb
    mov  x2, #3
    addr x3, p_gmb
    mov  x4, #8
    addr x5, g_gmb
    addr x6, t128
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_gemv_q4_x4(w x0, rows x1, K x2, y x3, y_stride x4): Q4_0 weights, 4 tokens
k_gemv_q4_x4:
    stp  x29, x30, [sp, #-16]!
    mov  x13, x5                    // keep the mask bit (x5 is scratch below)
    addr x5, m_model_base
    ldr  x6, [x5]
    sub  x7, x0, x6
    addr x8, p_gq4b
    str  x7, [x8, #0]
    addr x9, bo_xq
    ldr  x10, [x9]
    str  x10, [x8, #16]
    str  x3, [x8, #32]
    str  x2, [x8, #48]
    str  x1, [x8, #64]
    addr x9, bs_xq
    ldr  x10, [x9]
    str  w10, [x8, #80]
    str  w4, [x8, #96]
    mov  x12, #512
    ldr  w11, [x19, #CTX_Q4_TYPE]
    cmp  w11, #2
    b.ne .Lgq4x4_q40
    cmp  w13, #7
    beq .Lgq4x4_q40                /* tied embed / LM head stays Q4_0 */
    add  x11, x1, #15
    lsr  x11, x11, #4              /* ceil(rows / 16): 16 rows per tg */
    cmp  x11, x12
    csel x11, x11, x12, lo
    addr x9, g_gmb
    str  x11, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #232]           /* pso[29] gemv_q4_k_x4 */
    b    .Lgq4x4_go
.Lgq4x4_q40:
    cmp  x1, #2048
    b.hi .Lgq4x4_16b
    add  x11, x1, #15
    lsr  x11, x11, #4               // ceil(rows / 16)
    cmp  x11, x12
    csel x11, x11, x12, lo
    addr x9, g_gmb
    str  x11, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #208]            // pso[26] gemv_q4_0_x4_w8
    b    .Lgq4x4_go
.Lgq4x4_16b:
    add  x11, x1, #31
    lsr  x11, x11, #5
    cmp  x11, x12
    csel x11, x11, x12, lo
    addr x9, g_gmb
    str  x11, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #136]            // pso[17] gemv_q4_0_x4
.Lgq4x4_go:
    addr x1, b_gmb
    mov  x2, #3
    addr x3, p_gq4b
    mov  x4, #7
    addr x5, g_gmb
    addr x6, t128
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_proj_x4(w x0, rows x1, K x2, y x3, y_stride x4, q4_bit w5)
k_proj_x4:
    addr x6, m_q4_mask
    ldr  w7, [x6]
    lsr  w7, w7, w5
    tbz  w7, #0, .Lkpx_q8
    b    k_gemv_q4_x4
.Lkpx_q8:
    b    k_gemv_x4

// k_q_b(x0 = x_off in batch, x1 = K, x2 = x_stride bytes per token):
// quantize_q8_0_batch over 4 tokens.
k_q_b:
    stp  x29, x30, [sp, #-16]!
    addr x8, p_qb
    str  x0, [x8, #0]
    addr x9, bo_xq
    ldr  x10, [x9]
    str  x10, [x8, #16]
    str  x1, [x8, #32]
    str  w2, [x8, #48]
    addr x9, bs_xq
    ldr  x10, [x9]
    str  w10, [x8, #64]
    lsr  x10, x1, #5
    lsl  x10, x10, #2
    addr x9, g_qb
    str  x10, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #96]             // pso[12] quantize_q8_0_batch
    addr x1, b_qb
    mov  x2, #2
    addr x3, p_qb
    mov  x4, #5
    addr x5, g_qb
    addr x6, t32
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_silu_b(): silu_mul_batch over gate_up (4 tokens, stride 2*hidden).
k_silu_b:
    stp  x29, x30, [sp, #-16]!
    addr x8, p_sb
    addr x9, bo_gu
    ldr  x10, [x9]
    str  x10, [x8, #0]
    ldr  x11, [x19, #CTX_HIDDEN_DIM]
    lsl  x12, x11, #2
    str  x12, [x8, #16]
    str  x11, [x8, #32]
    lsl  x13, x11, #1
    str  x13, [x8, #48]
    add  x12, x12, #63
    lsr  x12, x12, #6
    addr x9, g_sb
    str  x12, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #104]            // pso[13] silu_mul_batch
    addr x1, b_sb
    mov  x2, #1
    addr x3, p_sb
    mov  x4, #4
    addr x5, g_sb
    addr x6, t64
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_qk_b(x0 = qn, x1 = kn, x2 = kc layer base, x3 = vc layer base, x4 = base_pos)
k_qk_b:
    stp  x29, x30, [sp, #-16]!
    addr x5, m_model_base
    ldr  x6, [x5]
    sub  x7, x0, x6                  // qn_off
    sub  x8, x1, x6                  // kn_off
    addr x9, p_qkb
    addr x10, bo_qkv
    ldr  x11, [x10]
    str  x11, [x9, #0]               // q_off
    ldr  x12, [x19, #CTX_Q_DIM]
    lsl  x13, x12, #2
    add  x14, x11, x13
    str  x14, [x9, #16]              // k_off
    ldr  x15, [x19, #CTX_KV_DIM]
    lsl  x16, x15, #2
    add  x14, x14, x16
    str  x14, [x9, #32]              // v_off
    str  x7, [x9, #48]               // qn_off
    str  x8, [x9, #64]               // kn_off
    addr x10, bo_cos
    ldr  x11, [x10]
    str  x11, [x9, #80]
    addr x10, bo_sin
    ldr  x11, [x10]
    str  x11, [x9, #96]
    addr x10, m_arena_base
    ldr  x11, [x10]
    sub  x12, x2, x11
    str  x12, [x9, #112]
    sub  x12, x3, x11
    str  x12, [x9, #128]
    ldr  x10, [x19, #CTX_HEAD_DIM]
    str  x10, [x9, #144]
    ldr  x10, [x19, #CTX_N_HEADS]
    str  x10, [x9, #160]
    ldr  x10, [x19, #CTX_N_KV_HEADS]
    str  x10, [x9, #176]
    ldr  x10, [x19, #CTX_MAX_SEQ]
    str  x10, [x9, #192]
    str  x4, [x9, #208]
    ldr  x10, [x19, #CTX_Q_DIM]
    ldr  x11, [x19, #CTX_KV_DIM]
    add  x10, x10, x11
    add  x10, x10, x11
    str  w10, [x9, #224]
    str  w10, [x9, #240]
    ldr  x12, [x19, #CTX_HEAD_DIM]
    lsr  x12, x12, #1
    str  w12, [x9, #256]
    ldr  w10, [x19, #CTX_RMS_EPS]
    str  w10, [x9, #272]
    ldr  x10, [x19, #CTX_N_HEADS]
    ldr  x11, [x19, #CTX_N_KV_HEADS]
    add  x10, x10, x11
    lsl  x10, x10, #2
    addr x9, g_qkb
    str  x10, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #112]             // pso[14] qk_norm_rope_batch
    addr x1, b_qkb
    mov  x2, #9
    addr x3, p_qkb
    mov  x4, #18
    addr x5, g_qkb
    addr x6, t32
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_attn_b(x0 = q_off in batch, x1 = o_off in batch, x2 = pos, x3 = kv layer offset in arena)
k_attn_b:
    stp  x29, x30, [sp, #-16]!
    addr x8, p_attn
    str  x0, [x8, #0]
    addr x9, m_arena_base
    ldr  x10, [x9]
    ldr  x11, [x19, #CTX_BUF_K_CACHE]
    sub  x11, x11, x10
    add  x11, x11, x3
    str  x11, [x8, #16]
    ldr  x11, [x19, #CTX_BUF_V_CACHE]
    sub  x11, x11, x10
    add  x11, x11, x3
    str  x11, [x8, #32]
    str  x1, [x8, #48]
    ldr  x11, [x19, #CTX_BUF_ATT_SCR]
    sub  x11, x11, x10
    str  x11, [x8, #64]
    ldr  x10, [x19, #CTX_HEAD_DIM]
    str  x10, [x8, #80]
    ldr  x10, [x19, #CTX_MAX_SEQ]
    str  x10, [x8, #96]
    str  x2, [x8, #112]
    ldr  x10, [x19, #CTX_N_HEADS]
    ldr  x11, [x19, #CTX_N_KV_HEADS]
    udiv x10, x10, x11
    str  w10, [x8, #128]
    ldr  x10, [x19, #CTX_HEAD_DIM]
    scvtf s0, x10
    fsqrt s0, s0
    fmov s1, #1.0
    fdiv s2, s1, s0
    fmov w10, s2
    str  w10, [x8, #144]
    ldr  x10, [x19, #CTX_N_HEADS]
    addr x9, g_attn
    str  x10, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #32]              // pso[4] attn_decode
    addr x1, b_attn_b
    mov  x2, #6
    addr x3, p_attn
    mov  x4, #10
    addr x5, g_attn
    addr x6, t128
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// k_vec_add_b(): bx += bxb over 4*dim floats.
k_vec_add_b:
    stp  x29, x30, [sp, #-16]!
    addr x8, p_vec
    addr x9, bo_x
    ldr  x10, [x9]
    str  x10, [x8, #0]
    addr x9, bo_xb
    ldr  x10, [x9]
    str  x10, [x8, #16]
    ldr  x11, [x19, #CTX_DIM]
    lsl  x11, x11, #2
    str  w11, [x8, #32]
    add  x12, x11, #63
    lsr  x12, x12, #6
    addr x9, g_vec
    str  x12, [x9]
    addr x10, m_pso
    ldr  x0, [x10, #48]              // pso[6] vec_add
    addr x1, b_batch2
    mov  x2, #2
    addr x3, p_vec
    mov  x4, #3
    addr x5, g_vec
    addr x6, t64
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// ---------------------------------------------------------------------------
// metal_prefill(ids x0, base_pos x1): batched forward for 4 tokens at
// positions base_pos..base_pos+3. Embeddings and RoPE tables are prepared on
// the CPU into the batch buffer; one command buffer runs all layers.
// ---------------------------------------------------------------------------
    .globl metal_prefill
metal_prefill:
    stp  x29, x30, [sp, #-V_FRAME]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    str  x0, [sp, #V_TOKEN]
    str  x1, [sp, #V_POS]

    addr x8, m_inited
    ldr  x8, [x8]
    cbnz x8, .Lpf_ready
    bl   metal_init
.Lpf_ready:
    addr x19, g_ctx

    // embed 4 tokens into batch bx (CPU dequant)
    ldr  x26, [x19, #CTX_DIM]
    ldr  w9, [x19, #CTX_SCALE_SHIFT]
    lsr  x24, x26, x9
    add  x24, x26, x24              // emb row stride
    ldr  x25, [x19, #CTX_EMB_PTR]
    addr x10, m_batch_cpu
    ldr  x21, [x10]
    addr x10, bo_x
    ldr  x11, [x10]
    add  x21, x21, x11              // dst
    ldr  x22, [sp, #V_TOKEN]        // ids walk
    mov  x23, #4
    lsl  x27, x26, #2
    addr x10, m_q4_mask
    ldr  w28, [x10]
    lsr  w28, w28, #7
    and  w28, w28, #1               // embed is Q4_0?
    cbz  w28, .Lpf_emb
    sub  x24, x24, x26, lsr #1      // q4 row stride = dim/2 + dim>>shift
.Lpf_emb:
    ldr  w0, [x22], #4
    madd x0, x0, x24, x25
    mov  x1, x21
    mov  x2, x26
    cbnz w28, .Lpf_emb_q4
    ldr  w3, [x19, #CTX_FP16_SCALES]
    bl   dequant_row_q8_0
    b    .Lpf_emb_next
.Lpf_emb_q4:
    bl   dequant_row_q4_0
.Lpf_emb_next:
    add  x21, x21, x27
    subs x23, x23, #1
    b.ne .Lpf_emb

    // cos/sin for the 4 positions into batch bcos/bsin (CPU)
    addr x10, m_batch_cpu
    ldr  x21, [x10]
    addr x10, bo_cos
    ldr  x11, [x10]
    add  x21, x21, x11
    addr x10, m_batch_cpu
    ldr  x22, [x10]
    addr x10, bo_sin
    ldr  x11, [x10]
    add  x22, x22, x11
    mov  x23, #4
    ldr  x24, [sp, #V_POS]          // pos walk
    ldr  x25, [x19, #CTX_BUF_INV_FREQ]
    ldr  x26, [x19, #CTX_HEAD_DIM]
    lsr  x26, x26, #1               // half dim
    lsl  x27, x26, #2               // bytes per cos/sin row
.Lpf_cs:
    mov  x0, x21
    mov  x1, x22
    mov  x2, x25
    mov  x3, x26
    mov  x4, x24
    bl   compute_rope_cs
    add  x21, x21, x27
    add  x22, x22, x27
    add  x24, x24, #1
    subs x23, x23, #1
    b.ne .Lpf_cs

    // one command buffer for the whole chunk
    bl   cb_begin
    // layer 0 in-norm (no residual yet)
    ldr  x0, [x19, #CTX_LAYERS_PTR]
    bl   k_rqb
    bl   barrier
    str  xzr, [sp, #V_L]
.Lpf_layer:
    ldr  x8, [sp, #V_L]
    ldr  x9, [x19, #CTX_N_LAYERS]
    cmp  x8, x9
    b.ge .Lpf_layers_done

    ldr  x9, [x19, #CTX_LAYER_STRIDE]
    mul  x8, x8, x9
    ldr  x9, [x19, #CTX_LAYERS_PTR]
    add  x20, x8, x9
    str  x20, [sp, #V_IN]
    ldr  x10, [x19, #CTX_DIM]
    lsl  x10, x10, #2
    add  x21, x20, x10
    str  x21, [sp, #V_QN]
    ldr  x10, [x19, #CTX_HEAD_DIM]
    lsl  x10, x10, #2
    add  x21, x21, x10
    str  x21, [sp, #V_KN]
    add  x21, x21, x10
    str  x21, [sp, #V_POST]
    ldr  x10, [x19, #CTX_DIM]
    lsl  x10, x10, #2
    add  x22, x21, x10
    str  x22, [sp, #V_QP]

    ldr  w9, [x19, #CTX_SCALE_SHIFT]
    ldr  x23, [x19, #CTX_DIM]
    lsr  x24, x23, x9
    add  x24, x23, x24              // Q8 dim_stride
    str  x24, [sp, #V_DIMSTR]
    addr x8, m_q4_mask
    ldr  w11, [x8]

    ldr  x25, [x19, #CTX_Q_DIM]
    ldr  x26, [x19, #CTX_KV_DIM]
    mov  x8, x24
    tbz  w11, #0, 5f
    sub  x8, x24, x23, lsr #1       // Q4 qkv row stride
5: mul  x10, x25, x8
    add  x22, x22, x10
    mul  x10, x26, x8
    add  x22, x22, x10
    add  x22, x22, x10
    str  x22, [sp, #V_OP]
    lsr  x8, x25, x9
    add  x8, x25, x8                // q_dim_stride (Q8)
    tbz  w11, #3, 6f
    sub  x8, x8, x25, lsr #1        // Q4 q_dim_stride (o_proj)
6: mul  x10, x8, x23
    add  x22, x22, x10
    str  x22, [sp, #V_GP]
    ldr  x27, [x19, #CTX_HIDDEN_DIM]
    mov  x10, x24
    tbz  w11, #4, 7f
    sub  x10, x24, x23, lsr #1      // Q4 dim_stride (gate/up)
7: mul  x10, x27, x10
    add  x22, x22, x10
    add  x22, x22, x10
    str  x22, [sp, #V_DP]

    ldr  x8, [sp, #V_L]
    ldr  x9, [x19, #CTX_MAX_SEQ]
    mul  x8, x8, x9
    ldr  x9, [x19, #CTX_KV_DIM]
    mul  x8, x8, x9
    lsl  x8, x8, #2
    str  x8, [sp, #V_LKVOFF]

    // qkv gemv_x4 (y in bo_qkv, y_stride = q_dim + 2*kv_dim)
    ldr  x0, [sp, #V_QP]
    ldr  x1, [x19, #CTX_Q_DIM]
    ldr  x2, [x19, #CTX_KV_DIM]
    add  x1, x1, x2
    add  x1, x1, x2
    mov  x4, x1
    ldr  x2, [x19, #CTX_DIM]
    addr x9, bo_qkv
    ldr  x3, [x9]
    mov  w5, #0
    bl   k_proj_x4
    bl   barrier

    // qk norm + rope + kv cache store (4 tokens)
    ldr  x0, [sp, #V_QN]
    ldr  x1, [sp, #V_KN]
    ldr  x2, [x19, #CTX_BUF_K_CACHE]
    ldr  x8, [sp, #V_LKVOFF]
    add  x2, x2, x8
    ldr  x3, [x19, #CTX_BUF_V_CACHE]
    add  x3, x3, x8
    ldr  x4, [sp, #V_POS]
    bl   k_qk_b
    bl   barrier

    // attention for tokens 0..3 (one batched dispatch) + quantize -> bxq
    ldr  x0, [sp, #V_LKVOFF]
    ldr  w1, [sp, #V_POS]
    bl   k_attnb_b
    bl   barrier

    // o gemv_x4 -> bxb (rows=dim, K=q_dim, y_stride=dim)
    ldr  x0, [sp, #V_OP]
    ldr  x1, [x19, #CTX_DIM]
    ldr  x2, [x19, #CTX_Q_DIM]
    addr x9, bo_xb
    ldr  x3, [x9]
    mov  x4, x1
    mov  w5, #3
    bl   k_proj_x4
    bl   barrier
    // fused residual + post-norm + quantize
    ldr  x0, [sp, #V_POST]
    bl   k_rqb_res
    bl   barrier

    // gate/up gemv_x4 -> bgu (rows=2*hidden, K=dim, y_stride=2*hidden)
    ldr  x0, [sp, #V_GP]
    ldr  x1, [x19, #CTX_HIDDEN_DIM]
    lsl  x1, x1, #1
    ldr  x2, [x19, #CTX_DIM]
    addr x9, bo_gu
    ldr  x3, [x9]
    mov  x4, x1
    mov  w5, #4
    bl   k_proj_x4
    bl   barrier
    bl   k_smq_b
    bl   barrier

    // down gemv_x4 -> bxb (rows=dim, K=hidden, y_stride=dim)
    ldr  x0, [sp, #V_DP]
    ldr  x1, [x19, #CTX_DIM]
    ldr  x2, [x19, #CTX_HIDDEN_DIM]
    addr x9, bo_xb
    ldr  x3, [x9]
    mov  x4, x1
    mov  w5, #6
    bl   k_proj_x4
    bl   barrier
    // next layer: fused residual + in-norm (last layer: plain residual add)
    ldr  x8, [sp, #V_L]
    add  x9, x8, #1
    str  x9, [sp, #V_L]
    ldr  x10, [x19, #CTX_N_LAYERS]
    cmp  x9, x10
    b.ge .Lpf_last_res
    ldr  x0, [sp, #V_IN]
    ldr  x1, [x19, #CTX_LAYER_STRIDE]
    add  x0, x0, x1
    bl   k_rqb_res
    bl   barrier
    b    .Lpf_layer
.Lpf_last_res:
    bl   k_vec_add_b
    bl   barrier
    b    .Lpf_layers_done

.Lpf_layers_done:
    bl   cb_wait
.Lpf_ret:
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #V_FRAME
    ret

// k_argmax(): GPU argmax over buf_logits -> aux[0] (float index)
k_argmax:
    stp  x29, x30, [sp, #-16]!
    addr x8, p_argmax
    addr x9, m_arena_base
    ldr  x10, [x9]
    ldr  x11, [x19, #CTX_BUF_LOGITS]
    sub  x11, x11, x10
    str  x11, [x8, #0]
    ldr  x11, [x19, #CTX_VOCAB_SIZE]
    str  w11, [x8, #16]
    addr x10, m_pso
    ldr  x0, [x10, #120]             // pso[15] argmax_f32
    addr x1, b_argmax
    mov  x2, #2
    addr x3, p_argmax
    mov  x4, #2
    addr x5, g_argmax
    addr x6, t1024
    bl   encode_dispatch
    ldp  x29, x30, [sp], #16
    ret

// metal_argmax(): read the GPU argmax index produced by transformer_forward.
    .globl metal_argmax
metal_argmax:
    addr x9, m_aux_cpu
    ldr  x0, [x9]
    ldr  s0, [x0]
    fcvtzu x0, s0
    ret

// ---------------------------------------------------------------------------
// void transformer_forward(uint32 token_id x0, uint64 pos x1, int logits x2)
// ---------------------------------------------------------------------------
    .globl transformer_forward
transformer_forward:
    stp  x29, x30, [sp, #-V_FRAME]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]

    str  x0, [sp, #V_TOKEN]
    str  x1, [sp, #V_POS]
    str  x2, [sp, #V_LOG]

    addr x8, m_inited
    ldr  x8, [x8]
    cbnz x8, .Ltf_ready
    bl   metal_init
.Ltf_ready:
    addr x19, g_ctx

    // att_scale = 1/sqrt(head_dim); gqa_ratio = n_heads / n_kv_heads
    ldr  x8, [x19, #CTX_HEAD_DIM]
    scvtf s0, x8
    fsqrt s0, s0
    fmov s1, #1.0
    fdiv s2, s1, s0
    fmov w9, s2
    str  w9, [sp, #V_KS]
    ldr  x8, [x19, #CTX_N_HEADS]
    ldr  x9, [x19, #CTX_N_KV_HEADS]
    udiv x8, x8, x9
    str  w8, [sp, #V_GQA]

    // 1. embedding row dequant -> buf_x (CPU, existing kernel)
    ldr  x8, [x19, #CTX_DIM]
    ldr  w9, [x19, #CTX_SCALE_SHIFT]
    lsr  x10, x8, x9
    add  x10, x8, x10
    ldr  x11, [x19, #CTX_EMB_PTR]
    ldr  x12, [sp, #V_TOKEN]
    addr x13, m_q4_mask
    ldr  w13, [x13]
    tbnz w13, #7, .Ltf_emb_q4
    madd x0, x12, x10, x11
    ldr  x1, [x19, #CTX_BUF_X]
    mov  x2, x8
    ldr  w3, [x19, #CTX_FP16_SCALES]
    bl   dequant_row_q8_0
    b    .Ltf_emb_done
.Ltf_emb_q4:
    sub  x10, x10, x8, lsr #1
    madd x0, x12, x10, x11
    ldr  x1, [x19, #CTX_BUF_X]
    mov  x2, x8
    bl   dequant_row_q4_0
.Ltf_emb_done:
    ldr  x0, [x19, #CTX_BUF_X]
    bl   dbg
    // 2. RoPE cos/sin for this position (CPU)
    ldr  x0, [x19, #CTX_BUF_COS]
    ldr  x1, [x19, #CTX_BUF_SIN]
    ldr  x2, [x19, #CTX_BUF_INV_FREQ]
    ldr  x3, [x19, #CTX_HEAD_DIM]
    lsr  x3, x3, #1
    ldr  x4, [sp, #V_POS]
    bl   compute_rope_cs

    // 3. one command buffer for the whole token (all layers + final head)
    bl   cb_begin
    // layer 0 in-norm (no residual yet)
    ldr  x0, [x19, #CTX_BUF_X]
    ldr  x1, [x19, #CTX_LAYERS_PTR]
    ldr  x2, [x19, #CTX_BUF_XB]
    ldr  x3, [x19, #CTX_BUF_XQ]
    ldr  x4, [x19, #CTX_DIM]
    ldr  s0, [x19, #CTX_RMS_EPS]
    bl   k_rq
    bl   barrier
    str  xzr, [sp, #V_L]
.Ltf_layer:
    ldr  x8, [sp, #V_L]
    ldr  x9, [x19, #CTX_N_LAYERS]
    cmp  x8, x9
    b.ge .Ltf_layers_done

    ldr  x9, [x19, #CTX_LAYER_STRIDE]
    mul  x8, x8, x9
    ldr  x9, [x19, #CTX_LAYERS_PTR]
    add  x20, x8, x9                // layer base
    str  x20, [sp, #V_IN]
    ldr  x10, [x19, #CTX_DIM]
    lsl  x10, x10, #2
    add  x21, x20, x10
    str  x21, [sp, #V_QN]
    ldr  x10, [x19, #CTX_HEAD_DIM]
    lsl  x10, x10, #2
    add  x21, x21, x10
    str  x21, [sp, #V_KN]
    add  x21, x21, x10
    str  x21, [sp, #V_POST]
    ldr  x10, [x19, #CTX_DIM]
    lsl  x10, x10, #2
    add  x22, x21, x10              // q_proj
    str  x22, [sp, #V_QP]

    ldr  w9, [x19, #CTX_SCALE_SHIFT]
    ldr  x23, [x19, #CTX_DIM]
    lsr  x24, x23, x9
    add  x24, x23, x24              // Q8 dim_stride
    str  x24, [sp, #V_DIMSTR]
    addr x8, m_q4_mask
    ldr  w11, [x8]

    ldr  x25, [x19, #CTX_Q_DIM]
    ldr  x26, [x19, #CTX_KV_DIM]
    mov  x8, x24
    tbz  w11, #0, 1f
    sub  x8, x24, x23, lsr #1       // Q4 qkv row stride
1:  mul  x10, x25, x8               // q_proj bytes
    add  x22, x22, x10
    str  x22, [sp, #V_KP]
    mul  x10, x26, x8               // k_proj bytes
    add  x22, x22, x10
    str  x22, [sp, #V_VP]
    add  x22, x22, x10              // v_proj bytes
    str  x22, [sp, #V_OP]
    lsr  x8, x25, x9
    add  x8, x25, x8                // q_dim_stride (Q8)
    tbz  w11, #3, 2f
    sub  x8, x8, x25, lsr #1        // Q4 q_dim_stride (o_proj)
2:  mul  x10, x8, x23
    add  x22, x22, x10
    str  x22, [sp, #V_GP]
    ldr  x27, [x19, #CTX_HIDDEN_DIM]
    mov  x10, x24
    tbz  w11, #4, 3f
    sub  x10, x24, x23, lsr #1      // Q4 dim_stride (gate/up)
3:  mul  x10, x27, x10
    add  x22, x22, x10
    str  x22, [sp, #V_UP]
    add  x22, x22, x10
    str  x22, [sp, #V_DP]

    ldr  x8, [sp, #V_L]
    ldr  x9, [x19, #CTX_MAX_SEQ]
    mul  x8, x8, x9
    ldr  x9, [x19, #CTX_KV_DIM]
    mul  x8, x8, x9
    lsl  x8, x8, #2
    str  x8, [sp, #V_LKVOFF]

    // 3b. fused QKV GEMV
    ldr  x0, [sp, #V_QP]
    ldr  x1, [x19, #CTX_BUF_XQ]
    ldr  x2, [x19, #CTX_BUF_Q]
    ldr  x3, [x19, #CTX_DIM]
    ldr  x4, [x19, #CTX_Q_DIM]
    ldr  x5, [x19, #CTX_KV_DIM]
    add  x4, x4, x5
    add  x4, x4, x5
    mov  w5, #0
    bl   k_proj
    bl   barrier

    // 3c. fused per-head Q/K RMSNorm + RoPE + KV cache store
    ldr  x0, [sp, #V_QN]
    ldr  x1, [sp, #V_KN]
    ldr  x2, [x19, #CTX_BUF_K_CACHE]
    ldr  x8, [sp, #V_LKVOFF]
    add  x2, x2, x8
    ldr  x3, [x19, #CTX_BUF_V_CACHE]
    add  x3, x3, x8
    ldr  x4, [sp, #V_POS]
    bl   k_qk
    bl   barrier

    // 3f. grouped-query attention
    ldr  x0, [x19, #CTX_BUF_Q]
    ldr  x1, [x19, #CTX_BUF_K_CACHE]
    ldr  x8, [sp, #V_LKVOFF]
    add  x1, x1, x8
    ldr  x2, [x19, #CTX_BUF_V_CACHE]
    add  x2, x2, x8
    ldr  x3, [x19, #CTX_BUF_ATT_OUT]
    ldr  x4, [x19, #CTX_BUF_ATT_SCR]
    ldr  x5, [x19, #CTX_HEAD_DIM]
    ldr  x6, [x19, #CTX_MAX_SEQ]
    ldr  x7, [sp, #V_POS]
    ldr  x11, [x19, #CTX_BUF_XQ]
    ldr  w8, [sp, #V_GQA]
    ldr  w9, [sp, #V_KS]
    fmov s0, w9
    bl   k_attn
    bl   barrier

    // 3g. O-proj + residual + post-attn RMSNorm + quantize
    ldr  x0, [sp, #V_OP]
    ldr  x1, [x19, #CTX_BUF_XQ]
    ldr  x2, [x19, #CTX_BUF_XB]
    ldr  x3, [x19, #CTX_Q_DIM]
    ldr  x4, [x19, #CTX_DIM]
    mov  w5, #3
    bl   k_proj
    bl   barrier
    ldr  x0, [x19, #CTX_BUF_X]
    ldr  x1, [x19, #CTX_BUF_XB]
    ldr  x2, [sp, #V_POST]
    ldr  x3, [x19, #CTX_BUF_XB]
    ldr  x4, [x19, #CTX_BUF_XQ]
    ldr  x5, [x19, #CTX_DIM]
    ldr  s0, [x19, #CTX_RMS_EPS]
    bl   k_rrq
    bl   barrier

    // 3h. SwiGLU MLP + residual
    ldr  x0, [sp, #V_GP]
    ldr  x1, [x19, #CTX_BUF_XQ]
    ldr  x2, [x19, #CTX_BUF_GATE]
    ldr  x3, [x19, #CTX_DIM]
    ldr  x4, [x19, #CTX_HIDDEN_DIM]
    lsl  x4, x4, #1
    mov  w5, #4
    bl   k_proj
    bl   barrier
    ldr  x0, [x19, #CTX_BUF_GATE]
    ldr  x1, [x19, #CTX_BUF_XQ]
    ldr  x2, [x19, #CTX_HIDDEN_DIM]
    mov  x3, x2
    bl   k_smq
    bl   barrier
    ldr  x0, [sp, #V_DP]
    ldr  x1, [x19, #CTX_BUF_XQ]
    ldr  x2, [x19, #CTX_BUF_XB]
    ldr  x3, [x19, #CTX_HIDDEN_DIM]
    ldr  x4, [x19, #CTX_DIM]
    mov  w5, #6
    bl   k_proj
    bl   barrier
    // next layer: fused residual + in-norm (defer the last one to after the loop)
    ldr  x8, [sp, #V_L]
    add  x9, x8, #1
    str  x9, [sp, #V_L]
    ldr  x10, [x19, #CTX_N_LAYERS]
    cmp  x9, x10
    b.ge .Ltf_layers_done
    ldr  x0, [x19, #CTX_BUF_X]
    ldr  x1, [x19, #CTX_BUF_XB]
    ldr  x2, [sp, #V_IN]
    ldr  x3, [x19, #CTX_LAYER_STRIDE]
    add  x2, x2, x3
    ldr  x3, [x19, #CTX_BUF_XB]
    ldr  x4, [x19, #CTX_BUF_XQ]
    ldr  x5, [x19, #CTX_DIM]
    ldr  s0, [x19, #CTX_RMS_EPS]
    bl   k_rrq
    bl   barrier
    b    .Ltf_layer

.Ltf_layers_done:
    ldr  x8, [sp, #V_LOG]
    cbnz x8, .Ltf_final_log
    // no logits: just apply the last residual
    ldr  x0, [x19, #CTX_BUF_X]
    ldr  x1, [x19, #CTX_BUF_XB]
    ldr  x2, [x19, #CTX_DIM]
    bl   k_vec_add
    bl   barrier
    b    .Ltf_commit

.Ltf_final_log:
    // 4. fused final residual + RMSNorm + quantize + LM head
    ldr  x0, [x19, #CTX_BUF_X]
    ldr  x1, [x19, #CTX_BUF_XB]
    ldr  x2, [x19, #CTX_FINAL_NORM_PTR]
    ldr  x3, [x19, #CTX_BUF_X]
    ldr  x4, [x19, #CTX_BUF_XQ]
    ldr  x5, [x19, #CTX_DIM]
    ldr  s0, [x19, #CTX_RMS_EPS]
    bl   k_rrq
    bl   barrier
    ldr  x0, [x19, #CTX_LM_HEAD_PTR]
    ldr  x1, [x19, #CTX_BUF_XQ]
    ldr  x2, [x19, #CTX_BUF_LOGITS]
    ldr  x3, [x19, #CTX_DIM]
    ldr  x4, [x19, #CTX_VOCAB_SIZE]
    mov  w5, #7
    bl   k_proj
    bl   barrier
    bl   k_argmax

.Ltf_commit:
    bl   cb_wait
    // METAL_DEBUG: post-completion snapshots of the final state
    ldr  x0, [x19, #CTX_BUF_X]
    bl   dbg
    ldr  x0, [x19, #CTX_BUF_ATT_OUT]
    bl   dbg
    ldr  x0, [x19, #CTX_BUF_GATE]
    bl   dbg
    ldr  x0, [x19, #CTX_BUF_LOGITS]
    bl   dbg

.Ltf_ret:
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #V_FRAME
    ret
