#!/usr/bin/env python3
"""End-to-end parity test for the single-command-buffer Metal host.

Requires the real Qwen4-35B-A3B UD-IQ1_S model in models/qwen4-35b-a3b/UD-IQ1_S/.
Checks greedy tokens against scripts/qwen4_ref.py for prompt 9707.
"""
import pathlib
import os
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_host import CTX, Qwen4Metal  # noqa: E402

# scripts/qwen4_ref.py 9707 6 -> "10417 313 198 220 2940 25"
# Q4_HOST_IDS overrides the window (e.g. a 70-token run past the old 64-pos caches).
REF_IDS = [int(x) for x in os.environ.get(
    "Q4_HOST_IDS", "10417 313 198 220 2940 25").split()]


def main():
    host = Qwen4Metal()
    try:
        host.forward(9707, CTX)
    except ValueError:
        pass
    else:
        raise AssertionError("pos >= CTX not rejected")
    tok, ids, dispatches = 9707, [], None
    for pos in range(len(REF_IDS)):
        logits, dispatches = host.forward(tok, pos)
        assert np.isfinite(logits).all(), f"non-finite logits at pos={pos}"
        tok = int(logits.argmax())
        ids.append(tok)
    assert ids == REF_IDS, f"greedy ids {ids} != ref {REF_IDS}"
    assert dispatches and dispatches > 1150, f"unexpected dispatch count: {dispatches}"
    print(f"PASS q4_forward Metal single-command-buffer: dispatches={dispatches} "
          f"ids={' '.join(map(str, ids))}")

    # reset() must clear the recurrent state: generate() from pos 0 reproduces it
    host.reset()
    ids2, _ = host.generate([9707], len(REF_IDS))
    assert ids2 == REF_IDS, f"generate() after reset {ids2} != ref {REF_IDS}"
    print(f"PASS q4_generate after reset: ids={' '.join(map(str, ids2))}")


if __name__ == "__main__":
    main()
