# AMD RDNA2 (gfx1032, RX 6600) Linux-static bring-up over raw amdkfd ioctls.
# Pure NASM + ld; llvm-mc is used only by verify-isa to check encodings.

NASM      := nasm
LD        := ld
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I.
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

.PHONY: all clean test-hello test-select test-gemv test-gemv-k test-cpu bench-bw verify-isa

# Full engine: the sm86/dense host (CLI, GGUF loader, tokenizer, sampler) with
# this directory's gpu_model.asm in place of the NVIDIA backend.
DENSE     := ../sm86/dense
SHARED    := ../../../shared
ENGFLAGS  := $(NASMFLAGS) -I$(DENSE)/ -I../../runtime/http-server/ -I$(SHARED)/
KERNELS   := gemv_q8_kernel.inc gemv_q4k_kernel.inc gemv_q5k_kernel.inc gemv_q6k_kernel.inc gemv_iq4xs_kernel.inc rmsnorm_kernel.inc qkrope_kernel.inc \
             attn_kernel.inc swiglu_kernel.inc argmax_kernel.inc copy_kernel.inc
ENG_OBJS  := $(BUILD)/kfd.o $(BUILD)/gpu_model.o $(BUILD)/kquant_host.o $(BUILD)/main.o $(BUILD)/gguf_loader.o \
             $(BUILD)/tokenizer_gguf.o $(BUILD)/sampling.o $(BUILD)/syscalls.o \
             $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/math.o

# Qwen4-35B-A3B (qwen4exp): same host, qwen4_model.asm backend + CPU MoE
Q4_KERNELS := gemv_f32_kernel.inc gemv_f16_kernel.inc gemv_bf16_kernel.inc gemv_iq4xs_moe_kernel.inc gemv_q4k_moe512_kernel.inc gemv_q5k_gdn_kernel.inc \
             q4ew_kernel.inc hcup_kernel.inc gemv_q8_mt_kernel.inc gemv_q5k_mt_kernel.inc gemv_f32_mt_kernel.inc gemv_f16_mt_kernel.inc gemv_bf16_mt_kernel.inc hcup_mt_kernel.inc tstamp_kernel.inc rmsrows_kernel.inc gdn_rec_kernel.inc qsaprep_kernel.inc qsaidx_kernel.inc qsascore_kernel.inc qsasel_kernel.inc attn256_kernel.inc attn256s_kernel.inc attncomb_kernel.inc prefetch_kernel.inc \
             moe_topk_kernel.inc moe_router_topk_kernel.inc plegate_kernel.inc
Q4_OBJS   := $(BUILD)/kfd_q4.o $(BUILD)/qwen4_model.o $(BUILD)/cpu_moe.o $(BUILD)/kquant_host.o $(BUILD)/main_q4.o $(BUILD)/gguf_loader_q4.o \
             $(BUILD)/tokenizer_gguf.o $(BUILD)/sampling.o $(BUILD)/syscalls.o \
             $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/math.o

all: $(BUILD)/asm-llm-qwen4 $(BUILD)/test_hello $(BUILD)/test_select $(BUILD)/test_bw $(BUILD)/test_gemv $(BUILD)/test_gemv_k $(BUILD)/asm-llm-rdna2

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/kfd.o: kfd.asm kfd_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<
$(BUILD)/kfd_q4.o: kfd.asm kfd_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -DQWEN4 -o $@ $<

$(BUILD)/test_hello.o: test_hello.asm kfd_consts.inc rdna_target.inc rdna2.inc hello_kernel.inc copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_hello: $(BUILD)/kfd.o $(BUILD)/test_hello.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_select.o: test_select.asm kfd_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_select: $(BUILD)/kfd.o $(BUILD)/test_select.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_bw.o: test_bw.asm kfd_consts.inc rdna_target.inc rdna2.inc bw_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_bw: $(BUILD)/kfd.o $(BUILD)/test_bw.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_gemv.o: test_gemv.asm kfd_consts.inc rdna_target.inc rdna2.inc gemv_q8_kernel.inc copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gemv: $(BUILD)/kfd.o $(BUILD)/test_gemv.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_gemv_k.o: test_gemv_k.asm kfd_consts.inc rdna_target.inc rdna2.inc gemv_q4k_kernel.inc gemv_q5k_kernel.inc gemv_q6k_kernel.inc gemv_iq4xs_kernel.inc copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gemv_k: $(BUILD)/kfd.o $(BUILD)/test_gemv_k.o
	$(LD) $(LDFLAGS) -o $@ $^

test-gemv-k: $(BUILD)/test_gemv_k
	$(BUILD)/test_gemv_k

test-gemv: $(BUILD)/test_gemv
	$(BUILD)/test_gemv

bench-bw: $(BUILD)/test_bw
	$(BUILD)/test_bw

test-hello: $(BUILD)/test_hello
	$(BUILD)/test_hello

test-select: $(BUILD)/test_select
	python3 tools/test_select.py --binary $(BUILD)/test_select

verify-isa:
	./verify_isa.sh

clean:
	rm -rf $(BUILD)

$(BUILD)/gpu_model.o: gpu_model.asm rdna2_common.inc kfd_consts.inc rdna_target.inc rdna2.inc $(KERNELS) | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/main.o: $(DENSE)/main.asm $(DENSE)/prompt_file.inc $(DENSE)/serve_abi.inc | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 -o $@ $<

# Q4DBG=1: every decode step appends res and the expert picks of each layer to ./q4dbg.bin
Q4DBG     ?= 0
Q4_STAMP  := $(BUILD)/.q4dbg-$(Q4DBG)
ifeq ($(Q4DBG),1)
Q4_DEFS   := -DQ4DBG
endif
$(BUILD)/.q4dbg-%: | $(BUILD)
	rm -f $(BUILD)/.q4dbg-*
	touch $@

$(BUILD)/qwen4_model.o: qwen4_model.asm q4_hcache.inc rdna2_common.inc kfd_consts.inc rdna2.inc $(KERNELS) $(Q4_KERNELS) $(Q4_STAMP) | $(BUILD)
	$(NASM) $(ENGFLAGS) -DQWEN4 $(Q4_DEFS) -o $@ $<

$(BUILD)/cpu_moe.o: cpu_moe.asm cpu_q8_kernels.inc | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/main_q4.o: $(DENSE)/main.asm $(DENSE)/prompt_file.inc $(DENSE)/serve_abi.inc | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 -DQWEN4 -o $@ $<

$(BUILD)/gguf_loader_q4.o: $(DENSE)/gguf_loader.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 -DQWEN4 -o $@ $<

$(BUILD)/asm-llm-qwen4: $(Q4_OBJS)
	$(LD) $(LDFLAGS) -o $@ $(Q4_OBJS)

Q4_CPU_OBJS := $(filter-out $(BUILD)/main_q4.o $(BUILD)/cpu_moe.o,$(Q4_OBJS))

$(BUILD)/test_q4_cpu.o: test_q4_cpu.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/cpu_moe_t4.o: cpu_moe.asm cpu_q8_kernels.inc | $(BUILD)
	$(NASM) $(ENGFLAGS) -DCM_T=4 -o $@ $<

$(BUILD)/test_q4_cpu: $(BUILD)/test_q4_cpu.o $(BUILD)/cpu_moe.o $(Q4_CPU_OBJS)
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_q4_cpu_t4: $(BUILD)/test_q4_cpu.o $(BUILD)/cpu_moe_t4.o $(Q4_CPU_OBJS)
	$(LD) $(LDFLAGS) -o $@ $^

test-cpu: $(BUILD)/test_q4_cpu $(BUILD)/test_q4_cpu_t4
	python3 test_q4_cpu.py $(BUILD)/test_q4_cpu $(BUILD)/test_q4_cpu_t4

$(BUILD)/kquant_host.o: kquant_host.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<


$(BUILD)/gguf_loader.o: $(DENSE)/gguf_loader.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(DENSE)/tokenizer_gguf.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/sampling.o: $(DENSE)/sampling.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/asm-llm-rdna2: $(ENG_OBJS)
	$(LD) $(LDFLAGS) -o $@ $(ENG_OBJS)
