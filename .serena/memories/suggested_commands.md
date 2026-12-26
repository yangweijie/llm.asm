# 常用命令

## Metal 后端（`01-qwen3-inference/arm64/metal`）
- 构建：`make` → `build/metal-hello` + `build/asm-llm-metal`
- 基础校验：`make smoke`、`make test-kernels`、`make parity`、`make logits`
- Qwen4：`python3 bench_qwen4.py verify`（checks + 三方 oracle + 噪声 + 延迟 scorecard）、`python3 bench_qwen4.py 70`、`test_qwen4_host.py`、`test_qwen4_ops.py`、`test_qwen4_kernels.py`、`test_qwen4_spec.py`、`test_qwen4_mtp.py`、`test_qwen4_gemv2.py`、`oracle_three_way.py`
- 文本/采样：`python3 test_qwen4_text.py`；`qwen4_host.py --prompt "..."`

## arm64 CPU 引擎（`01-qwen3-inference/arm64`）
- `make -f Makefile.macos all|smoke`；变体开关：`METAL=1`、`DOTPROD=1`、`Q4=1`、`PREFILL=1`、`TEXT=1`
- 测试：`test_q4.py --smoke <bin>`、`test_q4k.py`、`test_sample.py`、`test_prefill.py`、`test_text.py`、`test_threads.py`、`test_q4exp_model.py`、`test_q4exp_ops.py`

## 打包 / 量化
- `python3 scripts/qwen4_pack.py …`（q4idx 打包，含 MTP/nextn 张量）
- `python3 tools/bonsai-proto/check_quantize.py`（三种 Bonsai 量化器与参考 C 字节一致）

## autoresearch
- `.auto/measure.sh`（冻结的 16-token MTP `ms_per_token`）、`.auto/checks.sh`（正确性门）
- 斜杠命令：`/autoresearch:autoresearch`、`/autoresearch:export`、`/autoresearch:off`、`/autoresearch:clear`

## Darwin 差异
- `uname -m` = arm64；BSD `grep/sed`（无 `-P`）；`otool -L` 查链接依赖。
