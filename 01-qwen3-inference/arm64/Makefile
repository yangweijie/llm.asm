SHARED := ../../shared/arm64
include $(SHARED)/linux.mk
ifeq ($(Q4),1)
ifeq ($(PREFILL),1)
$(error The Q4_0 row layout requires single-token projections)
endif
ARM_BUILD := $(ARM_BUILD)/q4
ARM_ASFLAGS += --defsym Q4=1
endif

OBJECTS := main transformer attention syscalls math matmul sample
ifeq ($(THREADS),1)
ARM_BUILD := $(ARM_BUILD)/threads
ARM_ASFLAGS += --defsym THREADS=1
OBJECTS += workers
THREAD_LDFLAGS := --wrap=matmul_q8_0_range
endif

.PHONY: all test smoke
ifeq ($(PREFILL),1)
ARM_BUILD := $(ARM_BUILD)/prefill
ARM_ASFLAGS += --defsym PREFILL=1
OBJECTS += prefill
endif

ifeq ($(TEXT),1)
ARM_BUILD := $(ARM_BUILD)/text
ARM_ASFLAGS += --defsym TEXT=1
OBJECTS += text
endif

all: $(ARM_BUILD)/asm-llm

$(ARM_BUILD):
	mkdir -p $@

vpath %.S $(SHARED)
$(ARM_BUILD)/%.o: %.S constants.inc | $(ARM_BUILD)
	$(CROSS_COMPILE)as $(ARM_ASFLAGS) --fatal-warnings -o $@ $<

$(ARM_BUILD)/asm-llm: $(OBJECTS:%=$(ARM_BUILD)/%.o)
	$(CROSS_COMPILE)ld $(THREAD_LDFLAGS) -static -z noexecstack -o $@ $^

$(ARM_BUILD)/test_logits: $(OBJECTS:%=$(ARM_BUILD)/%.o) $(ARM_BUILD)/test_logits.o
	$(CROSS_COMPILE)ld $(THREAD_LDFLAGS) -static -z noexecstack --wrap=argmax_f32 -o $@ $^

ifeq ($(Q4),1)
$(ARM_BUILD)/asm-llm $(ARM_BUILD)/test_logits: $(ARM_BUILD)/q4.o $(ARM_BUILD)/q4k.o

.PHONY: test-q4
test-q4: $(ARM_BUILD)/asm-llm $(ARM_BUILD)/test_logits
	cd ../.. && python3 -B 01-qwen3-inference/arm64/test_q4.py $(RUNNER) 01-qwen3-inference/arm64/$<
endif

test: $(ARM_BUILD)/asm-llm $(ARM_BUILD)/test_logits
	cd ../.. && python3 01-qwen3-inference/arm64/test_parity.py $(RUNNER) 01-qwen3-inference/arm64/$<

smoke: $(ARM_BUILD)/asm-llm
	cd ../.. && python3 01-qwen3-inference/arm64/test_parity.py --smoke $(RUNNER) 01-qwen3-inference/arm64/$<

ifeq ($(THREADS),1)
.PHONY: test-threads
test-threads: $(ARM_BUILD)/asm-llm $(ARM_BUILD)/test_logits
	cd ../.. && python3 -B 01-qwen3-inference/arm64/test_threads.py $(RUNNER) 01-qwen3-inference/arm64/$<
endif
