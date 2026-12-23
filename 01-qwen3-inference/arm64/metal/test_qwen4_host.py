#!/usr/bin/env python3
"""End-to-end parity test for the single-command-buffer Metal host.

Requires the real Qwen4-35B-A3B UD-IQ1_S model in models/qwen4-35b-a3b/UD-IQ1_S/.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_host import Qwen4Metal  # noqa: E402


def main():
    host = Qwen4Metal()
    logits, n = host.forward(9707, 0)
    assert n == 4286, f"unexpected dispatch count: {n}"
    top = np.argsort(logits)[-2:]
    gap = float(logits[top[1]] - logits[top[0]])
    assert np.isfinite(logits).all(), "non-finite logits"
    assert int(top[1]) == 10417, f"top1={top[1]} want 10417"
    assert abs(gap - 1.7268) < 1e-3, f"gap={gap}"
    print(f"PASS q4_forward Metal single-command-buffer: dispatches={n} top1=10417 gap={gap:.6f}")


if __name__ == "__main__":
    main()
