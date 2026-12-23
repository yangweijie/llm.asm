#!/usr/bin/env python3
"""End-to-end parity test for the single-command-buffer Metal host.

Requires the real Qwen4-35B-A3B UD-IQ1_S model in models/qwen4-35b-a3b/UD-IQ1_S/.
Checks greedy tokens against scripts/qwen4_ref.py for prompt 9707.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_host import Qwen4Metal  # noqa: E402

# scripts/qwen4_ref.py 9707 6 -> "10417 313 198 220 2940 25"
REF_IDS = [10417, 313, 198, 220, 2940, 25]


def main():
    host = Qwen4Metal()
    tok, ids, dispatches = 9707, [], None
    for pos in range(len(REF_IDS)):
        logits, dispatches = host.forward(tok, pos)
        assert np.isfinite(logits).all(), f"non-finite logits at pos={pos}"
        tok = int(logits.argmax())
        ids.append(tok)
    assert ids == REF_IDS, f"greedy ids {ids} != ref {REF_IDS}"
    assert dispatches and dispatches > 4000, f"unexpected dispatch count: {dispatches}"
    print(f"PASS q4_forward Metal single-command-buffer: dispatches={dispatches} "
          f"ids={' '.join(map(str, ids))}")


if __name__ == "__main__":
    main()
