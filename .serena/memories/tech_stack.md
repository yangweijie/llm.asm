# 技术栈

- 语言：x86-64 NASM（`00-engine`、`01-qwen3-inference/main.asm`）、手写 SM86 SASS、arm64 clang 汇编（`.S`，Apple 语法，`-x assembler`）、Metal Shading Language（`.msl`）、Python 3（numpy、regex）。
- 工具链：`xcrun clang`（只需 Xcode Command Line Tools；**无 `xcrun metal`**，MSL 一律在运行时用 `newLibraryWithSource:` 编译）。
- 主平台 macOS arm64（M4 / 16 GB）；Linux x86-64 走 NASM + `ld.lld`/`mold`。
- Python 测试依赖：`numpy`、`regex`（CI 先建 venv 再 pip install）。
- 不引入第三方推理运行时（llama.cpp / ggml / CUDA / MLX 均不作运行依赖）。
