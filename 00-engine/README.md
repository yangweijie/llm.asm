<div align="center">

# `llm.asm`

### Zero-Linux, Zero-CUDA, Zero-C, Zero-`libc` Bare-Metal GPU LLM Inference Engine & Bootable OS

**Pure x86-64 NASM + Hand-Assembled GPU Machine Code (SM86 SASS)**  
Built strictly with `nasm` + `ld -static -nostdlib` — no C/C++, no `libc`, no `libcuda.so`, no `nvcc`/`ptxas`, and in bare-metal mode **no Linux kernel and no `nvidia.ko`**.

![llm.asm running Qwen3.5-35B-A3B bare-metal on RTX 3090 with live nvtop GPU HUD](../assets/llm-asm-baremetal-35b.png)

*Live `1280x800` UEFI GOP framebuffer capture of `llm.asm` booting `Qwen3.5-35B-A3B` (`Q4_K_M`, 20.5 GiB, 64K FP16 KV context) straight from UEFI on an RTX 3090 at **194–226 tok/s** with live hardware temperature (`64 °C`), `P0` state, PCIe Gen3 x16 link, GPU compute sparkline, and GDDR6X memory telemetry — zero operating system underneath.*

</div>

---

## Why `llm.asm`?

Modern LLM inference stacks pull in gigabytes of Python, PyTorch, CUDA runtime, `libc`, and an entire Linux kernel just to stream tokens off a GPU. `llm.asm` strips the stack down to the bare silicon:

- **Zero-Linux Bootable UEFI OS (`528 KB` `BOOTX64.EFI`):** Cold-boots an NVIDIA Ampere GPU straight from UEFI (`ExitBootServices` → private GDT/IDT/CR3 → VBIOS `FWSEC-FRTS` → SEC2 `BooterLoad` → R610 GSP-RM → Ampere GMMU v2 → `0xC7C0` Compute + `0xC7B5` DMA channels), streams `>4 GiB` GGUF weights via `EFI_BLOCK_IO_PROTOCOL`, launches a split-pane `1280x800` TUI + live `nvtop`-style GPU HUD, and serves a **pure-NASM bare-metal LAN OpenAI HTTP/1.1 SSE API + embedded dark-mode Web Chat UI** over Intel `e1000` (ARP, IPv4, ICMP, UDP/DHCPv4, TCPv4, HTTP/SSE on port `8080`).
- **Faster Than `llama.cpp` CUDA on RTX 3090:** Every GEMM, GEMV, IMMA/HMMA Tensor Core tile, DP4A quantized dot-product, Gated DeltaNet recurrence, and MoE router kernel is hand-assembled directly to 128-bit SM86 SASS machine code with verified scoreboard barriers (`0` hazards across 141 kernels / 29,958 instructions).
- **Also Runs Directly on Linux (Zero `libcuda.so`, Zero `libc`):** Single static binaries talking straight to `/dev/nvidia*` NVRM ioctls with an OpenAI-compatible `epoll` HTTP/1.1 + SSE server and unified `llm-asm` CLI.
- **Modular Hardware Target Architecture:** Clean separation between `baremetal/hal/gpu_ops.inc`, `baremetal/drivers/<vendor_arch>/`, `kernels/<isa>/`, and `targets/<target>.mk` so new GPUs (RTX 4090 SM89, RTX 5090 SM120, AMD RDNA3, Intel Arc) plug in without touching the boot loader, GGUF engine, or TUI/HUD.

---

## Verified Benchmarks (Single MSI RTX 3090 24 GB)

| Mode | Model | Quant | Context | Prefill | Decode | Stack |
|---|---|---|---:|---:|---:|---|
| **Bare-Metal UEFI ISO** | `Qwen3.5-35B-A3B` (256-MoE + DeltaNet) | `Q4_K_M` (20.5 GiB) | **65,536** (FP16 KV) | — | **194–226 tok/s** | **0% Linux, 0% `nvidia.ko`, 0% CUDA, 0% C** (`484 KB` EFI) |
| **Bare-Metal UEFI ISO** | `Qwen3-0.6B` (Dense) | `Q8_0` | 4,096 | — | **711.3 tok/s** | **0% Linux, 0% `nvidia.ko`, 0% CUDA, 0% C** (`168 KB` EFI) |
| **Linux Static ELF** | `Qwen3.5-35B-A3B` (256-MoE + DeltaNet) | `Q4_K_M` | **65,536** (FP16 KV) | **5,610 tok/s** (`pp512`) | **224.55 tok/s** (`tg64`) | Pure NASM + `/dev/nvidia*` (8/8 wins vs `llama.cpp` CUDA) |
| **Linux Static ELF** | `Qwen3` (`0.6B`–`32B` Dense) | `Q4_K_M` / `Q8_0` | 8,192+ | Tensor Core IMMA/HMMA | Beats CUDA | Pure NASM + `/dev/nvidia*` (20/20 wins vs `llama.cpp` CUDA) |
| **Linux Static ELF** | `Llama 3` / `Qwen2.5` / `Qwen3-30B-A3B` | `Q4_K_M` / `Q8_0` | 8,192+ | **4,575 tok/s** (`pp512`) | **209.0 tok/s** (`tg128`) | Pure NASM + `/dev/nvidia*` (67/67 kernels audited) |

---

## Quickstart

### Prerequisites (Build Host)

```sh
# Ubuntu / Debian build dependencies (no gcc/clang/cuda needed to build binaries!)
sudo apt-get install nasm binutils dosfstools mtools xorriso python3
```

### Option 1: Build & Boot the Zero-Linux UEFI ISO (Any Ampere RTX 30xx / A-Series)

```sh
cd 00-engine

# Build a single self-contained UEFI bootable ISO (supports >4 GiB GGUF via BlockIO!)
make iso MODEL=/path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf TARGET=nvidia-ga10x OUT=llm-asm-35b.iso

# Flash to USB or attach as UEFI CD-ROM in Proxmox / QEMU (OVMF + VFIO GPU passthrough):
#   - Machine: q35, BIOS: OVMF (UEFI), RAM: GGUF size + PLE shard size + ~0.5 GiB (32 GiB is fine for Qwen3.5-35B-A3B;
#     Qwen4-35B-A3B + PLE needs ~30.4 GiB usable, see "System RAM" in the top-level README)
#   - Display: standard VGA/GOP (1280x800) + optional COM1 serial console
#   - Context length auto-scales (64K -> 32K -> 16K -> 8K -> 4K) to your GPU's real free VRAM!
```

In-OS commands inside the `llm.asm` TUI (works simultaneously via PS/2 keyboard / noVNC and COM1 serial):  
`/clear` (reset KV + DeltaNet) · `/think` (toggle thinking mode) · `/stats` · `/net` (NIC/IP/packet stats) · `/help` · `/shell` · `/reboot` · `/shutdown`

With a supported NIC, `llm.asm` runs DHCPv4 (falling back to `192.168.1.250/24`) and exposes port `8080` directly from Ring 0. Intel `e1000`/`e1000e` (`8086:100E`, `10D3`, `100F`, `1004`) are supported. The Realtek PCIe driver targets only `10EC:8168` with MAC XID `0x541` (RTL8168H/RTL8111H); other revisions and USB RTL8156 are not supported by it.
- `GET /` — embedded Web Chat UI
- `GET /health` — liveness check
- `GET /v1/models` and `POST /v1/chat/completions` (JSON or SSE) — protected by the boot bearer token

The listener uses plaintext HTTP. See the [LAN console and API](baremetal/README.md#lan-console-and-api) for authentication and CORS settings.

The Realtek driver reuses platform PHY tuning; it does not load `rtl8168h-2.fw`. Cold-boot link and DHCP on RTL8168H need validation on the target hardware. `make -C baremetal test-net` checks the driver and NIC HAL on Linux/x86-64 using RAM-backed registers and rings, not a real PHY.

### Option 2: Build & Run Static Linux Binaries (Zero `libc`, Zero `libcuda.so`)

```sh
cd 00-engine
make                   # Builds all core static binaries into 00-engine/bin/
make verify-static     # Proves 0 dynamic libraries / 0 libc / non-executable RW stack
make test-cpu          # Runs HTTP server, CLI, and scheduler CPU test suites

# Inspect any GGUF & plan VRAM budget (CPU-only):
./bin/llm-asm inspect /path/to/model.gguf
./bin/llm-asm vram-plan /path/to/model.gguf --context 65536 --cards 24

# Launch OpenAI-compatible HTTP/1.1 + SSE server directly on GPU:
./bin/llm-asm serve /path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf -- --port 8080

# Query with standard curl or OpenAI SDK:
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen35","messages":[{"role":"user","content":"Hello from Ring 0!"}],"max_tokens":64,"stream":true}'
```

---

## Repository Architecture

```text
00-engine/
├── Makefile                    # Unified build: make, make iso MODEL=... TARGET=..., make test-cpu
├── PORTING_GPU.md              # 1-page contributor guide for adding RTX 4090 / 5090 / AMD / Intel Arc
├── targets/                    # Plug-and-play hardware target manifests
│   ├── nvidia-ga10x.mk         # Production: NVIDIA Ampere SM86 (RTX 3060–3090 Ti, A40, A4000–A6000)
│   ├── nvidia-ad10x.mk         # Contributor scaffold: NVIDIA Ada Lovelace SM89 (RTX 4070–4090, L40S)
│   ├── nvidia-gk210.mk         # In progress: NVIDIA Kepler SM37 (Tesla K80); kernel pack only (kernels/sm37/)
│   └── template.mk             # Blank manifest template for Blackwell / AMD RDNA3 / Intel Arc
├── baremetal/                  # Zero-Linux UEFI Bootable Inference OS (llm.asm)
│   ├── hal/
│   │   ├── gpu_ops.inc         # Stable 8-function bare-metal GPU driver HAL contract
│   │   └── net_ops.inc         # Stable PIC-safe bare-metal NIC driver HAL contract
│   ├── drivers/
│   │   ├── nvidia_ga10x/       # Ampere GA10x driver (PCI SKU table, FWSEC, R610 GSP, GMMU v2, C7C0/C7B5)
│   │   ├── net_e1000/          # Intel e1000/e1000e bare-metal polling NIC driver (64-bit DMA rings)
│   │   ├── net_rtl8168h/       # Realtek RTL8168H/RTL8111H polling NIC driver
│   │   └── template/           # Ready-to-fill contributor skeleton for new GPU families
│   ├── net/                    # Pure NASM TCP/IPv4 + OpenAI HTTP/1.1 SSE + Embedded Web Chat stack
│   │   ├── eth_arp.inc         # Ethernet II, ARP responder/cache, calibrated RDTSC clock & poller
│   │   ├── ipv4_icmp.inc       # IPv4 validation, RFC 1071 checksums, ICMP Echo responder (ping)
│   │   ├── udp_dhcp.inc        # UDP + DHCPv4 client (DISCOVER/OFFER/REQUEST/ACK + static fallback)
│   │   ├── tcp.inc             # 8-slot TCPv4 server (:8080), 24K RX reassembly, 16K sliding-window TX
│   │   ├── http_openai.inc     # HTTP/1.1, CORS, /health, /v1/models, /v1/chat/completions (SSE & JSON)
│   │   └── web_ui.inc          # Self-contained dark-mode llm.asm Web Chat UI served from Ring 0
│   ├── ui/tui_hud.inc          # 1280x800 split-pane TUI + live nvtop GPU HUD (vendor-agnostic)
│   ├── qwen35/                 # Bare-metal Qwen3.5 host, auto-VRAM context sizer & >4GB ISO packer
│   ├── boot-legacy/            # Legacy Linux PID-1 boot-iso & early boot-studio UI prototype
│   └── tests/                  # Offline Clang/R610 layout oracle + native NASM self-tests
├── kernels/                    # GPU ISA Kernel Packs (organized by target ISA)
│   └── sm86/                   # NVIDIA Ampere SM86 hand-assembled SASS backends
│       ├── dense/              # Dense Qwen3 (0.6B–32B) engine (`bin/asm-llm-gpu`, ~313 KB)
│       ├── qwen35-moe/         # Qwen3.5 MoE + Gated DeltaNet engine (`bin/qwen35`, ~411 KB)
│       ├── multi-arch/         # Llama 3 / Qwen2.5 / Qwen3 / Qwen3-30B-A3B (`bin/multi-arch`, ~309 KB)
│       ├── ops_pack.asm        # The op runtime's sm86 kernel pack (op x weight type -> kernel + arguments)
│       └── quant-lab/          # Q2_K/Q3_K/Q5_K/IQ4_NL/IQ4_XS microkernels & roofline lab
├── runtime/                    # Vendor-agnostic host runtime (pure NASM, 0 libc)
│   ├── cli/                    # Unified `llm-asm` CLI (`bin/llm-asm`, ~54 KB)
│   ├── http-server/            # Zero-libc epoll OpenAI HTTP/1.1 + SSE server (`bin/asm-llm-server`, ~49 KB)
│   ├── ops/                    # Op runtime: graph programs (Qwen3), kernel-pack rows, QMD encoder (`bin/asm-llm-ops`)
│   └── scheduler/              # Paged KV-cache, Radix Prefix-Cache, Continuous Batching, Speculative Decoding
├── tools/
│   └── sass-toolchain/         # Standalone SM86/SM89 SASS assembler, disassembler & scoreboard verifier
└── tests/                      # End-to-end integration tests
```

---

## Hardware Support Matrix & Contributing New GPUs

| Target (`TARGET=`) | GPU Family | ISA | Bare-Metal OS | Linux Static | Status |
|---|---|---|---|---|---|
| `nvidia-ga10x` | **RTX 3090 / 3090 Ti / 3080 Ti / 3080 / 3070 Ti / 3070 / 3060 Ti / 3060 / A40 / A4000–A6000** | `sm86` | Verified (RTX 3090) | Verified (RTX 3090) | **Production** |
| `nvidia-ad10x` | **RTX 4090 / 4080 / 4070 / L40S** | `sm89` | Verified (RTX 4090) | SM86 pack (binary-compatible) | **Bare-metal verified on RTX 4090; other SKUs help wanted** |
| `nvidia-gk210` | **Tesla K80** | `sm37` | — | — (kernel pack and host programs build; no driver path yet) | **In progress** ([`kernels/sm37/`](kernels/sm37/README.md)) |
| `nvidia-gb20x` | **RTX 5090 / 5090 Laptop / 5080** | `sm120` | Verified (RTX 5090: Qwen3.5-35B-A3B serving, [M5](PORTING_SM120.md)) | Verified (RTX 5090: `asm-llm-gpu`, `qwen35`; RTX 5090 Laptop: `qwen35` with Qwen3.5 and Qwen4) | **Verified on RTX 5090 and 5090 Laptop** ([`PORTING_SM120.md`](PORTING_SM120.md)); bare-metal on the Laptop GPU and the RTX 5080 untested |
| `amd-rdna3` | **RX 7900 XTX / XT (`gfx1100`)** | `rdna3` | — | Verified (RX 7900 XTX: dense Qwen3 and Qwen4-35B-A3B, [`kernels/gfx1100/`](kernels/gfx1100/README.md)) | **Bare-metal Help Wanted** |
| `intel-xe` | **Intel Arc (`Xe-HPG`)** | `xe` | — | — | **Help Wanted** |
| — (macOS user-space Metal, no `TARGET=`; [`01-qwen3-inference/arm64/metal/`](../01-qwen3-inference/arm64/metal/README.md)) | **Apple M4 (Apple Silicon, 10-core GPU)** | `arm64` + MSL | — (macOS user space, not bare metal) | Verified on Apple M4: Qwen3-0.6B Q8_0 / Q4_0 / Q4e / Q4_K decode ~67 / ~114 / ~120 / ~115 tok/s, 384-token prefill ~1.5–1.7 s | **Verified on Apple M4** ([README](../01-qwen3-inference/arm64/metal/README.md), [PORTING_APPLE_M4.md](../01-qwen3-inference/arm64/PORTING_APPLE_M4.md)) |

For **AMD Radeon AI PRO R9700** on Linux, build the standalone [`gfx1201` dense Qwen3 engine](kernels/gfx1201/README.md) with `make -C kernels/gfx1201` from this directory. It runs on one GPU through KFD.

Want to boot `llm.asm` on your RTX 4090, AMD RDNA3, or Intel Arc?  
Read **[`PORTING_GPU.md`](PORTING_GPU.md)** — adding a new GPU family only requires implementing 1 target manifest, 8 HAL functions in `baremetal/drivers/<vendor_arch>/`, and an ISA kernel pack under `kernels/<isa>/`. The entire UEFI boot loader, >4 GiB BlockIO GGUF streamer, auto-VRAM context sizer, and `1280x800` TUI + `nvtop` HUD work out of the box.
