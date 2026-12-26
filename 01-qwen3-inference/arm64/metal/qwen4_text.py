#!/usr/bin/env python3
"""Text side of the Qwen4 host: byte-level BPE, detokenizer and sampling.

The GGUF keeps GPT-2 byte-level BPE tokens in llama.cpp's unicode-mapped form
("Ġ" is a space, "Ċ" a newline). `Detokenizer` undoes that mapping; `Tokenizer`
re-applies Qwen's pre-tokenizer split and then the merges, so the ids match the
reference tokenizer. Sampling is plain NumPy: temperature, top-k and top-p.

Both only need the tokenizer metadata, never the weights:

    tok = Tokenizer.from_gguf("models/qwen4-35b-a3b/UD-IQ1_S/....gguf")
    tok.encode("Hello")  -> [9707, ...]
    tok.decode([10417, 313]) -> "..."
"""
import numpy as np
import regex

# Qwen's pre-tokenizer: contractions, optional single leading space + letters,
# single digits, punctuation runs, and whitespace runs (trailing spaces attach
# to the preceding word, as in the HF tokenizer).
# The two `\p{M}` classes are the pack's own `pre_tokenizer` Split regex
# (`tokenizer.json`, `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` / ` ?[^\s\p{L}\p{M}\p{N}]+`):
# without them a combining mark (Devanagari vowel sign, U+0301, ...) leaves the
# word piece, so e.g. "नमस्ते" splits 10 ids instead of the reference's 6.
PAT = regex.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"""
    r"""| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")


def byte_unicode():
    """GPT-2's byte -> printable-unicode table (bytes 33-126, 161-172, 174-255 keep
    their code point; the rest are remapped to 256+)."""
    keep = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1)))
    chars = keep[:]
    spare = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + spare)
            spare += 1
    return dict(zip(keep, map(chr, chars)))


B2U = byte_unicode()
U2B = {c: b for b, c in B2U.items()}


class Detokenizer:
    def __init__(self, vocab):
        self.vocab = vocab

    def decode_bytes(self, ids):
        out = bytearray()
        for i in ids:
            out.extend(U2B.get(c, 63) for c in self.vocab[i])   # '?' for unknown
        return bytes(out)

    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")


class Tokenizer(Detokenizer):
    def __init__(self, vocab, merges, special=None):
        """`special` maps an added token's text to its id, e.g. {"<|im_start|>": 248045}.

        The reference tokenizer matches added tokens before the pre-tokenizer, so
        `encode("<|im_start|>hi")` must yield that id and not a byte-BPE of the
        literal text.  Default `None` keeps the plain-text path unchanged.
        """
        super().__init__(vocab)
        self.index = {t: i for i, t in enumerate(vocab)}
        self.ranks = {tuple(m.split(" ")): r for r, m in enumerate(merges)}
        self.special = dict(special or {})
        self._special_re = (regex.compile(
            "|".join(regex.escape(t) for t in
                     sorted(self.special, key=len, reverse=True)))
            if self.special else None)

    @classmethod
    def from_tokenizer_json(cls, path):
        """Vocab, merges and added tokens from an HF `tokenizer.json` (no GGUF)."""
        import json
        import pathlib
        d = json.loads(pathlib.Path(path).read_text())
        raw = d["model"]["vocab"]
        if sorted(raw.values()) != list(range(len(raw))):
            raise ValueError("vocab ids are not 0..n-1; index by id is unsafe")
        vocab = [None] * len(raw)
        for t, i in raw.items():
            vocab[i] = t
        merges = [m if isinstance(m, str) else " ".join(m) for m in d["model"]["merges"]]
        special = {a["content"]: int(a["id"]) for a in d.get("added_tokens", [])}
        return cls(vocab, merges, special)

    @classmethod
    def from_gguf(cls, path):
        import sys
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(root / "scripts"))
        from export_gguf_qwen3 import GGUFReader  # noqa: E402
        with open(path, "rb") as f:
            kv = dict(GGUFReader(f).metadata)
        return cls(kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.merges"])

    def _bpe(self, piece):
        parts = list(piece)
        while len(parts) > 1:
            pairs = list(zip(parts, parts[1:]))
            best = min(pairs, key=lambda p: self.ranks.get(p, len(self.ranks)))
            if best not in self.ranks:
                break
            a, b = best
            merged, i = [], 0
            while i < len(parts):
                if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return parts

    def _encode_text(self, text, unk):
        ids = []
        for m in PAT.finditer(text):        # group(0): the whole piece, not the group
            piece = m.group(0)
            word = "".join(B2U[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(word):
                i = self.index.get(tok, unk)
                if i is None:
                    raise KeyError(f"token {tok!r} not in vocab")
                ids.append(i)
        return ids

    def encode(self, text, unk=None):
        if self._special_re is None:
            return self._encode_text(text, unk)
        ids, pos = [], 0
        for m in self._special_re.finditer(text):
            ids.extend(self._encode_text(text[pos:m.start()], unk))
            ids.append(self.special[m.group(0)])
            pos = m.end()
        ids.extend(self._encode_text(text[pos:], unk))
        return ids


def sample(logits, temperature=0.0, top_k=0, top_p=1.0, rng=None):
    """Greedy when temperature <= 0; otherwise temperature + top-k + top-p."""
    if temperature <= 0.0:
        return int(np.argmax(logits))
    rng = rng if rng is not None else np.random.default_rng(0)
    p = np.asarray(logits, np.float64) / temperature
    if not np.isfinite(p).all():
        return int(np.argmax(logits))
    p -= p.max()
    np.exp(p, out=p)
    if top_k > 0 and top_k < p.size:
        kth = np.partition(p, p.size - top_k)[p.size - top_k]
        p[p < kth] = 0.0
    if top_p < 1.0:
        order = np.argsort(-p, kind="stable")
        csum = np.cumsum(p[order])
        keep = order[:int(np.searchsorted(csum, top_p)) + 1]
        mask = np.zeros(p.size, bool)
        mask[keep] = True
        p[~mask] = 0.0
    total = p.sum()
    if not np.isfinite(total) or total <= 0.0:
        return int(np.argmax(logits))
    return int(rng.choice(p.size, p=p / total))
