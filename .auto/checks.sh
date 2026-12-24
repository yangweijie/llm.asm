#!/usr/bin/env bash
# Correctness gate: kernels bit-exact/near-exact, host greedy parity vs reference,
# MTP speculative decode identical to greedy.
set -euo pipefail
cd "$(dirname "$0")/.."
phase=01-qwen3-inference/arm64/metal
python3 "$phase/test_qwen4_kernels.py" | tail -1
python3 "$phase/test_qwen4_ops.py"     | tail -1
python3 "$phase/test_qwen4_gemv2.py"   | tail -1
python3 "$phase/test_qwen4_host.py"    | tail -1
python3 "$phase/test_qwen4_spec.py" 8  | tail -1
