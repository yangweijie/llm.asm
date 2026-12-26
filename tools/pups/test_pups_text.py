#!/usr/bin/env python3
"""S6 gate: Pack-of-Pups tokenizer parity against the pack's own `tokenizer.json`.

Deliverable under test: `01-qwen3-inference/arm64/metal/qwen4_text.py`, whose
pre-tokenizer regex now carries the pack's own `pre_tokenizer` Split pattern
(`[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+` / ` ?[^\\s\\p{L}\\p{M}\\p{N}]+`, i.e. `\\p{M}`
inside both classes), plus the added-token map (`special=`) that the reference
applies *before* the pre-tokenizer.

The oracle is the HF `tokenizers` library on the pack's own `tokenizer.json` --
a third-party implementation, not this repository's code.  Checks, all run here:

  A  metadata: 248044 vocab entries, 247587 merges, 33 added tokens, ids 0..n-1.
  B  the sample strings: ids identical element by element, and the detokenizer
     round-trips the reference's ids back to the input.
  C  special tokens: every added token alone, and inside a chat-template string.
  D  the `\\p{M}` alignment is load-bearing: the pre-S6 regex splits combining
     marks differently (piece lists differ) while the new one reproduces the
     reference ids.
  E  fuzz: 300 deterministic random strings (ASCII + CJK + Devanagari + emoji +
     combining marks): ids identical.  Also the `ignore_merges: true` shortcut
     (whole piece already in vocab) -- the reference takes it, `_bpe` does not;
     the two must agree, which says the merge ranks reconstruct those pieces.

Usage:
    python3 -B tools/pups/test_pups_text.py              # full gate
    python3 -B tools/pups/test_pups_text.py --pack DIR   # another pack folder
"""
from __future__ import annotations

import json
import pathlib
import random
import sys

import regex

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METAL = ROOT / "01-qwen3-inference" / "arm64" / "metal"
sys.path.insert(0, str(METAL))
sys.path.insert(0, str(HERE))

from qwen4_text import B2U, PAT, Tokenizer  # noqa: E402

from pups_pack import DEFAULT  # noqa: E402

FAILS = []

# The pre-S6 regex, kept verbatim so check D can show what changed.
OLD_PAT = regex.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"""
    r"""|\s*[\r\n]+|\s+(?!\S)|\s+""")

# The pack's own Split pattern, byte for byte (`tokenizer.json` pre_tokenizer).
REF_PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
           r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

# The nine sample strings the q4idx tokenizer test uses (test_qwen4_text.py:16-26).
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

# `\p{M}` cases: a combining mark must stay inside its word piece.
MARK_CASES = [
    "नमस्ते दुनिया",              # Devanagari vowel signs (U+093F, U+0947, ...)
    "क्ष",                        # virama U+094D + SSA
    "e\u0301 cafe\u0301",         # Latin + combining acute
    "a\u0300\u0301\u0302b",       # three marks on one base letter
    "\u0301\u0301",               # marks with no base letter
]

CHAT = ("<|im_start|>user\nHello, world!<|im_end|>\n"
        "<|im_start|>assistant\n" + "".join(c for c in "नमस्ते") + "<|im_end|>\n")


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def encode_with_ignore_merges(tok, text):
    """`ignore_merges: true`: a piece that is already one vocab token skips BPE."""
    ids = []
    for m in PAT.finditer(text):
        word = "".join(B2U[b] for b in m.group(0).encode("utf-8"))
        if word in tok.index:
            ids.append(tok.index[word])
            continue
        ids.extend(tok.index[t] for t in tok._bpe(word))
    return ids


def main():
    args = sys.argv[1:]
    folder = pathlib.Path(args[args.index("--pack") + 1]) if "--pack" in args else DEFAULT
    tj = folder / "tokenizer.json"

    from tokenizers import Tokenizer as HTok
    ref = HTok.from_file(str(tj))
    tok = Tokenizer.from_tokenizer_json(tj)
    meta = json.loads(tj.read_text())

    # -- A: metadata ------------------------------------------------------
    n_added = len(meta["added_tokens"])
    check("A vocab / merges / added tokens",
          len(tok.vocab) == len(meta["model"]["vocab"]) == 248044
          and len(tok.ranks) == len(meta["model"]["merges"]) == 247587
          and len(tok.special) == n_added == 33,
          f"vocab={len(tok.vocab)} merges={len(tok.ranks)} added={len(tok.special)}")
    check("A pre-tokenizer regex is the pack's Split pattern",
          PAT.pattern == REF_PAT
          == meta["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
          f"len={len(PAT.pattern)}")

    # -- B: the sample strings -------------------------------------------
    bad = []
    for s in CASES:
        got, want = tok.encode(s), ref.encode(s).ids
        if got != want:
            bad.append((s, got, want))
        back = tok.decode(want)
        if back != s:
            bad.append((s, "decode", back))
    check(f"B {len(CASES)} sample strings: ids + decode identical", not bad,
          f"first mismatch={bad[:1]}" if bad else "ids and detokenizer agree")

    # -- C: added / special tokens ---------------------------------------
    bad = []
    for a in meta["added_tokens"]:
        t, i = a["content"], int(a["id"])
        if tok.encode(t) != [i] or ref.encode(t).ids != [i]:
            bad.append((t, tok.encode(t), ref.encode(t).ids))
        if tok.index.get(t) != i and t not in tok.special:
            bad.append((t, "not in vocab/special"))
    check(f"C {n_added} added tokens alone -> their own id", not bad,
          f"first mismatch={bad[:1]}" if bad else "all 33 match")
    got, want = tok.encode(CHAT), ref.encode(CHAT).ids
    check("C chat template: specials + text mixed", got == want,
          f"{len(got)} ids, first={got[:6]}")

    # -- D: the \p{M} change is load-bearing -----------------------------
    split_changed = []
    for s in MARK_CASES:
        old = [m.group(0) for m in OLD_PAT.finditer(s)]
        new = [m.group(0) for m in PAT.finditer(s)]
        if old != new:
            split_changed.append((s, old, new))
    ids_ok = all(tok.encode(s) == ref.encode(s).ids for s in MARK_CASES)
    check("D old regex splits combining marks differently", bool(split_changed),
          f"{len(split_changed)}/{len(MARK_CASES)} cases, e.g. "
          f"{split_changed[0][0]!r}: {split_changed[0][1]} -> {split_changed[0][2]}"
          if split_changed else "no case changed -- check D cannot prove the change")
    check("D combining-mark strings: ids identical to the reference", ids_ok,
          "; ".join(f"{s!r} -> {tok.encode(s)}" for s in MARK_CASES[:3]))
    # and the pre-S6 regex really produced different ids (the bug being fixed)
    old_ids = [i for m in OLD_PAT.finditer(MARK_CASES[0])
               for i in (tok.index[t] for t in tok._bpe(
                   "".join(B2U[b] for b in m.group(0).encode("utf-8"))))]
    check("D pre-S6 regex id count differs (regression pinned)",
          old_ids != tok.encode(MARK_CASES[0]),
          f"old={len(old_ids)} ids {old_ids[:6]} vs new={len(tok.encode(MARK_CASES[0]))}")

    # -- E: fuzz ----------------------------------------------------------
    rnd = random.Random(0)
    alpha = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
             ".,;:!?'\"()[]{}\n\t-—_/\\@#$%^&*+=<>|~`éüñ中文字漢字🙂नमस्तेक्ष\u0301\u094d")
    bad = bad_ign = 0
    first = None
    for _ in range(300):
        s = "".join(rnd.choice(alpha) for _ in range(rnd.randint(1, 40)))
        want = ref.encode(s).ids
        got = tok.encode(s)
        if got != want:
            bad += 1
            first = first or (s, got[:8], want[:8])
        if encode_with_ignore_merges(tok, s) != want:
            bad_ign += 1
    check("E 300 fuzz strings: ids identical", bad == 0,
          f"{bad} mismatches, first={first}" if bad else
          f"seed 0, alphabet {len(alpha)} chars")
    check("E ignore_merges shortcut agrees with _bpe", bad_ign == 0,
          f"{bad_ign} mismatches (the reference skips BPE for whole vocab tokens; "
          f"here that never changes the ids)")

    print()
    if FAILS:
        print("FAIL:", ", ".join(FAILS))
        return 1
    print(f"PASS S6 tokenizer: {len(tok.vocab)} vocab, {len(tok.special)} added tokens, "
          f"\\p{{M}} aligned with {tj}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
