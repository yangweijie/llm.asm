#!/usr/bin/env python3
"""Qwen3.5 text tokenizer for Ternary-Bonsai-2-4B-PTQ1_0.

Reuses `qwen4_text.Tokenizer` (GGUF vocab/merges loading, GPT-2 byte->unicode
mapping, BPE and detokenizer) and only replaces the pre-tokenizer regex with the
qwen35 version from llama.cpp-PrismML `src/llama-vocab.cpp:400-405`. The word
branch uses `[\\p{L}\\p{M}]+` instead of qwen2's `\\p{L}+`, so combining marks
(e.g. Devanagari vowel signs) stay inside the word piece:

    tok = Tokenizer.from_gguf(DEFAULT_GGUF)
    tok.encode("नमस्ते दुनिया") -> [58069, 84237, 150104, 153348, 184642, 235886]

`clean_spaces = false` for this model (`src/llama-vocab.cpp:2545-2546`).
Special tokens are not split out here; chat templates must handle them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import regex

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from qwen4_text import (  # noqa: E402
    B2U,
    U2B,
    Detokenizer,
    Tokenizer as _Qwen4Tokenizer,
    byte_unicode,
    sample,
)

# qwen35 pre-tokenizer (llama.cpp-PrismML src/llama-vocab.cpp:400-405).
PAT = regex.compile(
    r"""(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"""
    r"""|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"""
    r"""|\s*[\r\n]+|\s+(?!\S)|\s+"""
)

CLEAN_SPACES = False
EOS_TOKEN_ID = 248046
BOS_TOKEN_ID = 248044
PADDING_TOKEN_ID = 248044
DEFAULT_GGUF = Path(
    "/Volumes/data/.lmstudio/models/prism-ml/Ternary-Bonsai-2-4B-gguf/"
    "Ternary-Bonsai-2-4B-PTQ1_0.gguf"
)

# 11 strings used for the tokenizer <-> llama_tokenize parity check.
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
    "नमस्ते दुनिया",
    "Qwen3.5 + Bonsai: 2+2=4 🙂\n",
]


class Tokenizer(_Qwen4Tokenizer):
    """qwen4_text.Tokenizer with the qwen35 pre-tokenizer regex."""

    def encode(self, text, unk=None):
        ids = []
        for m in PAT.finditer(text):        # group(0): the whole piece, not a group
            piece = m.group(0)
            word = "".join(B2U[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(word):
                i = self.index.get(tok, unk)
                if i is None:
                    raise KeyError(f"token {tok!r} not in vocab")
                ids.append(i)
        return ids


def main() -> int:
    gguf = sys.argv[sys.argv.index("--gguf") + 1] if "--gguf" in sys.argv else DEFAULT_GGUF
    tok = Tokenizer.from_gguf(gguf)
    assert len(tok.vocab) == 248320, len(tok.vocab)
    assert len(tok.ranks) == 247587, len(tok.ranks)
    for s in CASES:
        ids = tok.encode(s)
        print(f"{s!r}: {ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
