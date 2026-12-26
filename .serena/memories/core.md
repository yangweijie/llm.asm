# llm.asm2 — 仓库地图与全局不变量

## 目录
- `00-engine/`：x86-64 NASM + 手写 SM86 SASS 裸机引擎（UEFI Ring-0，无 Linux/CUDA/libc）；`kernels/sm86/qwen35-moe/` 是 Qwen4-35B-A3B 的 SASS 内核。
- `01-qwen3-inference/`：推理主线。`arm64/` = arm64 clang 汇编引擎（`Makefile.macos` 为 macOS 构建；`q4exp_model.S` 是 Qwen4 的 CPU 参考实现），`arm64/metal/` = Apple M4 Metal 后端（`host.S` + `kernels.msl` + Python 宿主/测试）。
- `shared/arm64/`：共享 arm64 汇编（`transformer.S`、`main.S`、`math.S`、`matmul.S`、`attention.S`、`text.S`…），由 `arm64/Makefile` 以 `vpath` 引用。
- `scripts/`：Python 工具链（`qwen4_pack.py` 打包 q4idx、`qwen4_ref.py` numpy 参考、`verify_*.py` 验收）；`scripts/qwen35/` 存 qwen35 的 `ref_numpy.py` 与 `golden_2b.json`。
- `tools/bonsai-proto/`：Bonsai 三值格式（PQ2_0/PTQ1_0/PQ1_0）量化器与参考对拍。
- `models/`：本地权重（gitignore）。规划文档 `task_plan.md`、`findings.md`、`progress.md` 在仓库根，**必须保持 untracked**。
- `.auto/`：autoresearch 会话（`measure.sh` 冻结指标、`checks.sh` 正确性门、`log.jsonl` 台账）；**不得 gitignore、不得提交**。

## 不变量
- 许可证 `MITNC-1.0`：Anthropic 及其关联方、其爬虫/训练/评测系统为 Excluded Party，无任何授权。
- 运行时零依赖：Metal 后端只链接 `-framework Metal -lobjc -lSystem`，无 libc/Foundation。
- llama.cpp-PrismML（`/Volumes/data/git/c/llama.cpp-PrismML`）只作**外部规格/对照**，不是运行依赖。

## 深入
- Qwen4 Metal 推理路径、打包格式、oracle、指标：`mem:modules/qwen4/core`
- Qwen3 arm64 Metal 后端（`host.S`/`kernels.msl`）：`mem:modules/arm64-metal/core`
- 技术栈：`mem:tech_stack`；命令：`mem:suggested_commands`；约定：`mem:conventions`；验收：`mem:task_completion`
