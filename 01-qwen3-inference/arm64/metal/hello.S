// Apple M4 Metal host skeleton — pure arm64 assembly (Darwin Mach-O).
//
// Calls the Objective-C runtime (sel_registerName + objc_msgSend) and the
// Metal framework directly: no C compiler, no libc. It compiles the embedded
// MSL source at runtime (newLibraryWithSource:), builds a compute pipeline,
// dispatches the `hello` kernel over 32 threads and writes the 32 output
// floats to stdout as 128 raw little-endian bytes. Diagnostics go to stderr.
//
// Build: make   (xcrun clang, links -lobjc -framework Metal -lSystem)

    .section __TEXT,__cstring,cstring_literals

// Objective-C class and selector names
s_NSString:                                 .asciz "NSString"
s_sel_stringWithUTF8String:                 .asciz "stringWithUTF8String:"
s_sel_name:                                 .asciz "name"
s_sel_UTF8String:                           .asciz "UTF8String"
s_sel_newCommandQueue:                      .asciz "newCommandQueue"
s_sel_newBufferWithLength_options:          .asciz "newBufferWithLength:options:"
s_sel_newLibraryWithSource_options_error:   .asciz "newLibraryWithSource:options:error:"
s_sel_newFunctionWithName:                  .asciz "newFunctionWithName:"
s_sel_newComputePipelineStateWithFunction_error: .asciz "newComputePipelineStateWithFunction:error:"
s_sel_commandBuffer:                        .asciz "commandBuffer"
s_sel_computeCommandEncoder:                .asciz "computeCommandEncoder"
s_sel_setComputePipelineState:              .asciz "setComputePipelineState:"
s_sel_setBuffer_offset_atIndex:             .asciz "setBuffer:offset:atIndex:"
s_sel_dispatchThreadgroups_threadsPerThreadgroup: .asciz "dispatchThreadgroups:threadsPerThreadgroup:"
s_sel_endEncoding:                          .asciz "endEncoding"
s_sel_commit:                               .asciz "commit"
s_sel_waitUntilCompleted:                   .asciz "waitUntilCompleted"
s_sel_contents:                             .asciz "contents"
s_sel_localizedDescription:                 .asciz "localizedDescription"
s_hello:                                    .asciz "hello"

// Diagnostics
msg_device:            .asciz "metal: device="
msg_nl:                .asciz "\n"
msg_no_device:         .asciz "metal: MTLCreateSystemDefaultDevice returned nil\n"
msg_library_failed:    .asciz "metal: newLibraryWithSource failed: "
msg_function_missing:  .asciz "metal: newFunctionWithName(hello) returned nil: "
msg_pipeline_failed:   .asciz "metal: newComputePipelineStateWithFunction failed: "
msg_resource_failed:   .asciz "metal: could not create queue/buffer/command buffer\n"

    .section __TEXT,__const
    .p2align 2
msl_src:
    .incbin "kernels.msl"
    .byte 0

    .data
    .p2align 3
err_slot:
    .quad 0
// MTLSize is 24 bytes, so the arm64 ABI passes it by reference (pointer).
    .p2align 3
grid_size:
    .quad 1, 1, 1
threads_per_tg:
    .quad 32, 1, 1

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

// write_bytes(fd x0, buf x1, len x2)
write_bytes:
    stp  x29, x30, [sp, #-32]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    mov  x19, x0
    mov  x20, x1
1:  cbz  x2, 3f
    mov  x0, x19
    mov  x1, x20
    mov  x16, #4                    // SYS_write (Darwin)
    svc  #0x80
    cneg x0, x0, cs                 // carry = error, x0 = errno
    cmp  x0, #0
    b.le 3f
    add  x20, x20, x0
    sub  x2, x2, x0
    b    1b
3:  ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret

// str_len(x0 = ptr) -> x0 = length
str_len:
    mov  x1, x0
1:  ldrb w2, [x1]
    cbz  w2, 2f
    add  x1, x1, #1
    b    1b
2:  sub  x0, x1, x0
    ret

// write_cstr(fd x0, cstr x1)
write_cstr:
    stp  x29, x30, [sp, #-32]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    mov  x19, x0
    mov  x20, x1
    mov  x0, x1
    bl   str_len
    mov  x2, x0
    mov  x0, x19
    mov  x1, x20
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    b    write_bytes

// print_nserr(x1 = prefix cstr): prefix + [err localizedDescription] + newline -> stderr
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

    .globl _main
    .p2align 2
_main:
    stp  x29, x30, [sp, #-128]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]

    bl   _objc_autoreleasePoolPush
    mov  x28, x0                    // pool token

    // x19 = MTLCreateSystemDefaultDevice()
    bl   _MTLCreateSystemDefaultDevice
    mov  x19, x0
    cbnz x19, .Lhave_device
    mov  x0, #2
    addr x1, msg_no_device
    bl   write_cstr
    mov  w0, #2
    b    .Lexit

.Lhave_device:
    // print device name
    SEL  x9, s_sel_name
    mov  x0, x19
    mov  x1, x9
    bl   _objc_msgSend
    str  x0, [sp, #112]             // NSString* name (SEL clobbers caller-saved regs)
    SEL  x9, s_sel_UTF8String
    ldr  x0, [sp, #112]
    mov  x1, x9
    bl   _objc_msgSend
    str  x0, [sp, #96]              // device name C string
    mov  x0, #2
    addr x1, msg_device
    bl   write_cstr
    mov  x0, #2
    ldr  x1, [sp, #96]
    bl   write_cstr
    mov  x0, #2
    addr x1, msg_nl
    bl   write_cstr

    // x20 = [device newCommandQueue]
    SEL  x9, s_sel_newCommandQueue
    mov  x0, x19
    mov  x1, x9
    bl   _objc_msgSend
    mov  x20, x0
    cbz  x20, .Lfail_resource

    // x21 = [device newBufferWithLength:128 options:0]  (shared storage)
    SEL  x9, s_sel_newBufferWithLength_options
    mov  x0, x19
    mov  x1, x9
    mov  x2, #128
    mov  x3, #0
    bl   _objc_msgSend
    mov  x21, x0
    cbz  x21, .Lfail_resource

    // x22 = [NSString stringWithUTF8String: msl_src]
    addr x0, s_NSString
    bl   _objc_getClass
    mov  x27, x0
    SEL  x9, s_sel_stringWithUTF8String
    mov  x0, x27
    mov  x1, x9
    addr x2, msl_src
    bl   _objc_msgSend
    mov  x22, x0
    cbz  x22, .Lfail_resource

    // err_slot = nil
    addr x0, err_slot
    str  xzr, [x0]

    // x22 = [device newLibraryWithSource:source options:nil error:&err]
    SEL  x9, s_sel_newLibraryWithSource_options_error
    mov  x0, x19
    mov  x1, x9
    mov  x2, x22
    mov  x3, #0
    addr x4, err_slot
    bl   _objc_msgSend
    mov  x22, x0
    cbnz x22, .Lhave_library
    addr x1, msg_library_failed
    bl   print_nserr
    mov  w0, #3
    b    .Lexit

.Lhave_library:
    // newFunctionWithName: takes an NSString, not a C string.
    SEL  x9, s_sel_stringWithUTF8String
    mov  x0, x27
    mov  x1, x9
    addr x2, s_hello
    bl   _objc_msgSend
    str  x0, [sp, #112]             // NSString* @"hello"

    // x23 = [library newFunctionWithName:@"hello"]
    SEL  x9, s_sel_newFunctionWithName
    mov  x0, x22
    mov  x1, x9
    ldr  x2, [sp, #112]
    bl   _objc_msgSend
    mov  x23, x0
    cbnz x23, .Lhave_fn
    addr x1, msg_function_missing
    bl   print_nserr
    mov  w0, #4
    b    .Lexit

.Lhave_fn:
    // x24 = [device newComputePipelineStateWithFunction:fn error:&err]
    SEL  x9, s_sel_newComputePipelineStateWithFunction_error
    mov  x0, x19
    mov  x1, x9
    mov  x2, x23
    addr x3, err_slot
    bl   _objc_msgSend
    mov  x24, x0
    cbnz x24, .Lhave_pso
    addr x1, msg_pipeline_failed
    bl   print_nserr
    mov  w0, #5
    b    .Lexit

.Lhave_pso:
    // x25 = [queue commandBuffer]
    SEL  x9, s_sel_commandBuffer
    mov  x0, x20
    mov  x1, x9
    bl   _objc_msgSend
    mov  x25, x0
    cbz  x25, .Lfail_resource

    // x26 = [cb computeCommandEncoder]
    SEL  x9, s_sel_computeCommandEncoder
    mov  x0, x25
    mov  x1, x9
    bl   _objc_msgSend
    mov  x26, x0
    cbz  x26, .Lfail_resource

    // [enc setComputePipelineState:pso]
    SEL  x9, s_sel_setComputePipelineState
    mov  x0, x26
    mov  x1, x9
    mov  x2, x24
    bl   _objc_msgSend

    // [enc setBuffer:buf offset:0 atIndex:0]
    SEL  x9, s_sel_setBuffer_offset_atIndex
    mov  x0, x26
    mov  x1, x9
    mov  x2, x21
    mov  x3, #0
    mov  x4, #0
    bl   _objc_msgSend

    // [enc dispatchThreadgroups:(1,1,1) threadsPerThreadgroup:(32,1,1)]
    // MTLSize (24 bytes) is passed by reference on arm64: x2 = &grid, x3 = &threads.
    SEL  x9, s_sel_dispatchThreadgroups_threadsPerThreadgroup
    mov  x0, x26
    mov  x1, x9
    addr x2, grid_size
    addr x3, threads_per_tg
    bl   _objc_msgSend

    // [enc endEncoding]
    SEL  x9, s_sel_endEncoding
    mov  x0, x26
    mov  x1, x9
    bl   _objc_msgSend

    // [cb commit]; [cb waitUntilCompleted]
    SEL  x9, s_sel_commit
    mov  x0, x25
    mov  x1, x9
    bl   _objc_msgSend
    SEL  x9, s_sel_waitUntilCompleted
    mov  x0, x25
    mov  x1, x9
    bl   _objc_msgSend

    // stdout <- 128 raw bytes from [buf contents]
    SEL  x9, s_sel_contents
    mov  x0, x21
    mov  x1, x9
    bl   _objc_msgSend
    mov  x1, x0
    mov  x0, #1
    mov  x2, #128
    bl   write_bytes
    mov  w0, #0
    b    .Lexit

.Lfail_resource:
    mov  x0, #2
    addr x1, msg_resource_failed
    bl   write_cstr
    mov  w0, #6

.Lexit:
    str  w0, [sp, #104]             // keep exit status across the pool pop
    mov  x0, x28
    bl   _objc_autoreleasePoolPop
    ldr  w0, [sp, #104]
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #128
    ret
