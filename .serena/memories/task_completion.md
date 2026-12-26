# 任务完成门槛

按改动面选最小充分集，且必须实际跑过（不能只声称）：

- 内核/算子改动 → 对应单测：`test_kernels.py`（Qwen3）、`test_qwen4_ops.py`（Qwen4 算子，≤1.7e-6）、`test_qwen4_kernels.py`、`test_q4k_metal.py`、`test_qwen4_gemv2.py`
- 端到端 → `test_qwen4_host.py`（单 command buffer parity）、`test_qwen4_spec.py`（投机 32/70 token 与贪心逐 token 一致）、`QSA_TOPK=16` 稀疏 26 token
- 独立 oracle → `python3 oracle_three_way.py`（Metal == 手写 ARM64 汇编 == numpy 参考）
- 性能 → `python3 bench_qwen4.py verify`（scorecard + gate：p50 ≤ 30、p95 ≤ 40 ms/token、accept ≥ 0.85）
- 量化器 → `python3 tools/bonsai-proto/check_quantize.py`（与参考 C 字节一致）
- CI 对应 job（`.github/workflows/ci.yml`）：`macos-arm64`、`macos-metal`、`macos-qwen4`；本地可直接复用其中的 make/python 命令
- 计划文档 → `task_plan.md` 的 `check-complete.sh` 应输出 `ALL PHASES COMPLETE`
