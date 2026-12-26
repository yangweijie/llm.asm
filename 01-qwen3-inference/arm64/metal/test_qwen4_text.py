#!/usr/bin/env python3
"""Round-trip and sampling checks for qwen4_text.py (tokenizer metadata only)."""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from qwen4_text import Tokenizer, sample  # noqa: E402

GGUF = (ROOT / "models/qwen4-35b-a3b/UD-IQ1_S/"
        "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf")

CASES = [
    "Hello",
    "Hello, world!",
    "The quick brown fox jumps over 13 lazy dogs.",
    "def main():\n    return 42\n",
    "  leading and trailing  ",
    "中文测试：四个字节的字符。",
    "Emoji: 🙂 — done.",
    "line1\n\nline3\ttabbed",
    "don't stop — it's 3.5x faster!",
]


def main():
    tok = Tokenizer.from_gguf(GGUF)
    assert len(tok.vocab) == 248320, len(tok.vocab)

    # the ids the parity tests use must decode to readable text
    print(f"ids 9707/10417/313/198/220 -> {tok.decode([9707, 10417, 313, 198, 220])!r}")

    for s in CASES:
        ids = tok.encode(s)
        back = tok.decode(ids)
        assert back == s, f"round-trip {s!r} -> {back!r} (ids {ids})"
        assert tok.encode(back) == ids, f"unstable re-encode for {s!r}"
        print(f"PASS round-trip {s!r:44} ids={len(ids)}")
    print(f"PASS tokenizer round-trip ({len(CASES)} cases)")

    # greedy / top-k=1 / temperature=0 all reduce to argmax
    logits = np.zeros(64, np.float32)
    logits[[3, 17, 40]] = [1.0, 5.0, 2.0]
    assert sample(logits) == 17
    assert sample(logits, temperature=0.7, top_k=1) == 17
    assert sample(logits, temperature=0.7, top_k=3) in (3, 17, 40)

    # top-p keeps the nucleus only
    assert sample(logits, temperature=1.0, top_p=1e-6) == 17

    # seeded sampling is reproducible and stays inside the nucleus
    a = [sample(logits, 0.8, 0, 0.9, np.random.default_rng(7)) for _ in range(50)]
    b = [sample(logits, 0.8, 0, 0.9, np.random.default_rng(7)) for _ in range(50)]
    assert a == b, "seeded sampling not reproducible"
    assert set(a) <= {3, 17, 40}, set(a)

    # a degenerate (all -inf) row falls back to argmax instead of NaN
    bad = np.full(8, -np.inf, np.float32)
    assert sample(bad, 1.0) in range(8)
    print("PASS sampling (greedy / top-k / top-p / seed / degenerate)")


if __name__ == "__main__":
    main()
