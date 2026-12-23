# Apple M4 Metal host (arm64 macOS, pure assembly).
# Needs Xcode Command Line Tools (xcrun clang); Metal is linked and the MSL
# source is compiled at runtime by newLibraryWithSource:.
#
#   make                  -> build/metal-hello (M1) and build/asm-llm-metal (M2)
#   make smoke            -> M1 hello kernel check
#   make test-kernels     -> per-kernel unit tests (ctypes harness)
#   make parity           -> Qwen3 synthetic-model token parity (test_parity.py --smoke)
OUT := build
ASFLAGS := -arch arm64 -x assembler -Wa,-defsym,DARWIN=1 -I..
LDFLAGS := -arch arm64 -nostdlib -Wl,-e,_main -framework Metal -lobjc -lSystem

vpath %.S .. ../../../shared/arm64
ENGINE_OBJECTS := main transformer syscalls attention math matmul sample q4 q4k text

all: $(OUT)/metal-hello $(OUT)/asm-llm-metal

$(OUT):
	mkdir -p $@

# M1 smoke: standalone hello kernel host
$(OUT)/hello.o: hello.S kernels.msl | $(OUT)
	xcrun clang $(ASFLAGS) -c -o $@ hello.S

$(OUT)/metal-hello: $(OUT)/hello.o
	xcrun clang $(LDFLAGS) -o $@ $<

# M2: Qwen3 engine whose transformer_forward is the Metal forward pass
$(OUT)/host.o: host.S kernels.msl | $(OUT)
	xcrun clang $(ASFLAGS) -Wa,-defsym,Q4=1 -c -o $@ host.S

$(OUT)/%.o: %.S | $(OUT)
	xcrun clang $(ASFLAGS) -c -o $@ $<

$(OUT)/transformer.o: transformer.S | $(OUT)
	xcrun clang $(ASFLAGS) -Wa,-defsym,METAL=1 -Wa,-defsym,Q4=1 -c -o $@ $<

$(OUT)/q4.o: q4.S | $(OUT)
	xcrun clang $(ASFLAGS) -Wa,-defsym,Q4=1 -c -o $@ $<

$(OUT)/q4k.o: q4k.S | $(OUT)
	xcrun clang $(ASFLAGS) -Wa,-defsym,Q4=1 -c -o $@ $<

$(OUT)/asm-llm-metal: $(OUT)/host.o $(ENGINE_OBJECTS:%=$(OUT)/%.o)
	xcrun clang $(LDFLAGS) -o $@ $^

$(OUT)/probe.o: main.S | $(OUT)
	xcrun clang $(ASFLAGS) -Wa,-defsym,METAL=1 -Wa,-defsym,TEXT=1 -Wa,-defsym,DARWIN_TEST_LOGITS=1 -c -o $@ $<

$(OUT)/main.o: main.S | $(OUT)
	xcrun clang $(ASFLAGS) -Wa,-defsym,METAL=1 -Wa,-defsym,TEXT=1 -c -o $@ $<

$(OUT)/text.o: text.S | $(OUT)
	xcrun clang $(ASFLAGS) -Wa,-defsym,TEXT=1 -c -o $@ $<

$(OUT)/test_logits: $(OUT)/probe.o $(OUT)/test_logits.o $(OUT)/host.o $(filter-out $(OUT)/main.o,$(ENGINE_OBJECTS:%=$(OUT)/%.o))
	xcrun clang $(LDFLAGS) -o $@ $^

logits: $(OUT)/test_logits

smoke: $(OUT)/metal-hello
	python3 test_metal.py $(OUT)/metal-hello

test-kernels: $(OUT)/asm-llm-metal
	python3 test_kernels.py

parity: $(OUT)/asm-llm-metal
	cd ../../.. && python3 01-qwen3-inference/arm64/test_parity.py --smoke 01-qwen3-inference/arm64/metal/$(OUT)/asm-llm-metal

.PHONY: all smoke test-kernels parity clean
clean:
	rm -rf $(OUT)
