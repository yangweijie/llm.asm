#!/usr/bin/env python3
"""Import dense Qwen3 GGUF weights (Q8_0, Q4_0, Q4_K, Q6_K, Bonsai Q1_0).

Q8_0, Q4_0 and Q1_0 are repacked without requantizing. Q4_K rows are
re-encoded losslessly into the asm row-split layout. Q6_K tensors (found in
llama.cpp's Q4_K_M / Q4_K_S mixes, including token_embd) are decoded and
requantized to the group's target type, because the engine has no Q6_K
kernel yet.
"""

import argparse
import math
import os
import struct
import sys
from dataclasses import dataclass
from itertools import groupby
from typing import Callable, Optional

import numpy as np

from export_weights import (
    ExportError, FLAG_FP16_SCALES, FLAG_Q4_EMBED, FLAG_Q4_LAYERS, FLAG_Q4K, FLAG_QK_NORM, FLAG_TIED_EMB,
    HEADER_SIZE, HT_MASK, MAGIC, MAX_K, MAX_LAYERS, TOK_THINK_END, VERSION_V2, VERSION_V4, asmbin_size,
    atomic_output, bytes_to_unicode, dequantize_q4k_rows, pack_tokenizer_blob, pad64,
    quantize_matrix_q4_0_row_split, quantize_matrix_q4k_row_split, quantize_matrix_q8_0_row_split,
    qwen3_projection_shapes,
)

GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_SCALARS = {i: struct.Struct("<" + fmt) for i, fmt in
                enumerate(("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d")) if fmt}
GGML_F32 = 0
GGML_Q4_0 = 2
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14
GGML_Q1_0 = 41  # Bonsai Q1_0 (HDR_FLAG_Q1)
# GGML block geometry: ggml_type -> (values per block, bytes per block)
GGML_BLOCKS = {GGML_F32: (1, 4), GGML_Q4_0: (32, 18), GGML_Q8_0: (32, 34),
               GGML_Q4_K: (256, 144), GGML_Q6_K: (256, 210), GGML_Q1_0: (128, 18)}
GGML_NAMES = {GGML_F32: "F32", GGML_Q4_0: "Q4_0", GGML_Q8_0: "Q8_0", GGML_Q4_K: "Q4_K",
              GGML_Q6_K: "Q6_K", GGML_Q1_0: "Q1_0"}
FLAG_Q1 = 64  # HDR_FLAG_Q1 in shared/constants.inc
READ_CHUNK = 8 << 20
REQUIRED_TOKENS = {
    198: "Ċ", 271: "ĊĊ", 872: "user", 77091: "assistant",
    151643: "<|endoftext|>", 151644: "<|im_start|>", 151645: "<|im_end|>",
    151667: "<think>", TOK_THINK_END: "</think>",
}
EOS_IDS = (151645, 151643)
PROJECTIONS = {
    "self_attn.q_proj.weight": "attn_q",
    "self_attn.k_proj.weight": "attn_k",
    "self_attn.v_proj.weight": "attn_v",
    "self_attn.o_proj.weight": "attn_output",
    "mlp.gate_proj.weight": "ffn_gate",
    "mlp.up_proj.weight": "ffn_up",
    "mlp.down_proj.weight": "ffn_down",
}


@dataclass(frozen=True)
class TensorInfo:
    dims: tuple  # GGML order: columns before rows
    ggml_type: int
    offset: int  # relative to the data section


class GGUFReader:
    """Read the GGUF index and metadata, leaving tensor payloads on disk."""

    def __init__(self, file):
        self.file = file
        self.size = os.fstat(file.fileno()).st_size
        magic, version, n_tensors, n_fields = self.unpack("4sIQQ")
        if (magic, version) != (b"GGUF", 3):
            raise ExportError("expected a little-endian GGUF v3 file")
        if 32 * n_tensors + 13 * n_fields > self.size - file.tell():
            raise ExportError("GGUF header counts exceed file size")

        self.metadata = {}
        for _ in range(n_fields):
            key = self.string(65535)
            if key in self.metadata:
                raise ExportError(f"duplicate GGUF metadata key {key!r}")
            self.metadata[key] = self.value(self.unpack("I")[0])

        self.alignment = self.field("general.alignment", int, 32)
        if self.alignment <= 0 or self.alignment % 8:
            raise ExportError("general.alignment must be a positive multiple of 8")
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string(64)
            if name in self.tensors:
                raise ExportError(f"duplicate GGUF tensor {name!r}")
            rank, = self.unpack("I")
            if not 1 <= rank <= 4:
                raise ExportError(f"{name}: invalid GGUF tensor rank {rank}")
            dims = self.unpack(f"{rank}Q")
            ggml_type, offset = self.unpack("IQ")
            if offset % self.alignment:
                raise ExportError(f"{name}: unaligned GGUF tensor offset {offset}")
            self.tensors[name] = TensorInfo(dims, ggml_type, offset)

        pos = file.tell()
        self.data_start = pos + (-pos % self.alignment)
        if self.data_start > self.size:
            raise ExportError("GGUF tensor data starts past end of file")

    def read(self, size):
        if size > self.size - self.file.tell():
            raise ExportError("truncated GGUF file")
        data = self.file.read(size)
        if len(data) != size:
            raise ExportError("truncated GGUF file")
        return data

    def unpack(self, fmt):
        spec = struct.Struct("<" + fmt)
        return spec.unpack(self.read(spec.size))

    def string(self, limit=None):
        size, = self.unpack("Q")
        if limit is not None and size > limit:
            raise ExportError(f"GGUF name exceeds {limit} bytes")
        return self.read(size).decode("utf-8")

    def value(self, kind):
        if kind == GGUF_STRING:
            return self.string()
        if kind == GGUF_ARRAY:
            elem, count = self.unpack("IQ")
            if elem == GGUF_STRING:
                if count * 8 > self.size - self.file.tell():
                    raise ExportError("GGUF string array extends past end of file")
                return [self.string() for _ in range(count)]
            if elem in GGUF_SCALARS:
                spec = GGUF_SCALARS[elem]
                return [item for item, in spec.iter_unpack(self.read(count * spec.size))]
            raise ExportError(f"unsupported GGUF array element type {elem}")
        if kind in GGUF_SCALARS:
            spec = GGUF_SCALARS[kind]
            return spec.unpack(self.read(spec.size))[0]
        raise ExportError(f"unsupported GGUF metadata type {kind}")

    def field(self, key, kind, default=None):
        value = self.metadata.get(key, default)
        if value is None:
            raise ExportError(f"missing GGUF metadata {key}")
        if type(value) is not kind:
            raise ExportError(f"{key}: expected {kind.__name__} metadata")
        return value


def uniform_head_count(gguf, key, layers, default=None):
    counts = gguf.metadata.get(key)
    if not isinstance(counts, list):
        return gguf.field(key, int, default)
    if (not counts or len(counts) != layers
            or any(type(count) is not int or count != counts[0] for count in counts)):
        raise ExportError(f"{key}: expected {layers} identical integer head counts")
    return counts[0]


def positive_float32(value, key):
    # GGUF also permits F64 metadata. Validate the value the F32 header
    # actually stores, including overflow and a positive value rounded to zero.
    try:
        value, = struct.unpack("<f", struct.pack("<f", value))
    except OverflowError:
        value = math.inf
    if not math.isfinite(value) or value <= 0:
        raise ExportError(f"{key} must be finite and positive in the .asmbin float32 header")
    return value


def qwen3_config(gguf, max_seq_len, *, unscaled_rope=False):
    field = gguf.field
    arch = field("general.architecture", str)
    if arch != "qwen3" or field("general.type", str, "model") != "model":
        raise ExportError(f"only dense Qwen3 model GGUF is supported (architecture: {arch!r})")
    if field("split.count", int, 1) != 1 or field("split.no", int, 0) != 0:
        raise ExportError("split GGUF files are unsupported")
    rope_scaling = "qwen3.rope.scaling."
    scaling = field(rope_scaling + "type", str, "none")
    has_scaling = scaling != "none" or any(
        k.startswith(rope_scaling) and k != rope_scaling + "type" for k in gguf.metadata)
    ignore_yarn = scaling == "yarn" and unscaled_rope
    linear = field("qwen3.rope.scale_linear", float, 1.0)
    if (has_scaling and not ignore_yarn) or linear != 1.0:
        raise ExportError("only unscaled RoPE is supported; Q1_0 YaRN files require --unscaled-rope")
    if field("qwen3.attention.sliding_window", int, 0) or field("qwen3.expert_count", int, 0):
        raise ExportError("only full attention and dense feed-forward layers are supported")
    if field("prism.hadamard", bool, False):
        raise ExportError("Hadamard transformed weights are unsupported")

    dim = field("qwen3.embedding_length", int)
    hidden = field("qwen3.feed_forward_length", int)
    layers = field("qwen3.block_count", int)
    heads = uniform_head_count(gguf, "qwen3.attention.head_count", layers)
    kv_heads = uniform_head_count(gguf, "qwen3.attention.head_count_kv", layers, heads)
    if min(dim, hidden, heads, kv_heads) <= 0 or not 1 <= layers <= MAX_LAYERS:
        raise ExportError("invalid Qwen3 dimensions or layer count")
    hd = field("qwen3.attention.key_length", int, dim // heads)
    if field("qwen3.attention.value_length", int, hd) != hd or field("qwen3.rope.dimension_count", int, hd) != hd:
        raise ExportError("Qwen3 requires equal K/V head lengths and full rotary dimensions")
    if hd <= 0 or dim % 32 or hidden % 32 or hd % 32 or heads % kv_heads:
        raise ExportError("Qwen3 dimensions must be multiples of 32 and heads a multiple of KV heads")
    if max(dim, hidden, heads * hd) > MAX_K:
        raise ExportError(f"a matrix row exceeds the engine limit of {MAX_K} values")

    context = field("qwen3.context_length", int)
    if ignore_yarn:
        original = field(rope_scaling + "original_context_length", int)
        if not 0 < original <= context:
            raise ExportError("invalid original context length for YaRN")
        context = original
    seq = min(context, 4096) if max_seq_len is None else max_seq_len
    if not 0 < seq <= min(context, 0xFFFFFFFF):
        raise ExportError(f"--max-seq-len must be positive and at most the supported context length ({context})")
    eps = positive_float32(field("qwen3.attention.layer_norm_rms_epsilon", float), "RMSNorm epsilon")
    theta = positive_float32(field("qwen3.rope.freq_base", float, 10_000.0), "RoPE base")

    vocab_size = len(field("tokenizer.ggml.tokens", list))
    if not TOK_THINK_END < vocab_size <= 0xFFFFFFFF:
        raise ExportError("vocabulary does not cover the Qwen3 special token IDs")
    return dict(dim=dim, hidden_dim=hidden, n_layers=layers, n_heads=heads, n_kv_heads=kv_heads,
                head_dim=hd, vocab_size=vocab_size, max_seq_len=seq, rms_norm_eps=eps,
                rope_theta=theta, tied="output.weight" not in gguf.tensors)


def qwen3_tokenizer(gguf):
    prefix = "tokenizer.ggml."
    if (gguf.field(prefix + "model", str) != "gpt2" or gguf.field(prefix + "pre", str) != "qwen2"
            or gguf.field(prefix + "add_bos_token", bool, False)
            or gguf.field(prefix + "add_eos_token", bool, False)
            or gguf.field(prefix + "eos_token_id", int) not in EOS_IDS):
        raise ExportError("expected stock Qwen3 (gpt2/qwen2) BPE and EOS IDs without automatic BOS/EOS")
    for suffix in ("eot_token_id", "eom_token_id"):
        key = prefix + suffix
        if key in gguf.metadata:
            tid = gguf.field(key, int)
            if tid not in EOS_IDS:
                raise ExportError(f"{key}: unsupported stop token ID {tid}; expected one of {EOS_IDS}")

    pieces = gguf.field(prefix + "tokens", list)
    types = gguf.field(prefix + "token_type", list)
    merges = gguf.field(prefix + "merges", list)
    if len(pieces) != len(types) or not all(isinstance(m, str) for m in merges):
        raise ExportError("invalid Qwen3 tokenizer token types or merge strings")
    for tid, piece in REQUIRED_TOKENS.items():
        kind = (1,) if tid < 151643 else (3, 4)
        if pieces[tid] != piece or types[tid] not in kind:
            raise ExportError(f"Qwen3 tokenizer: expected {piece!r} at ID {tid}")

    vocab, raw = {}, []
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    for tid, (piece, kind) in enumerate(zip(pieces, types)):
        if not isinstance(piece, str) or type(kind) is not int:
            raise ExportError(f"tokenizer: invalid piece or type at ID {tid}")
        if kind == 1:  # normal BPE piece, written using the GPT-2 byte alphabet
            if not piece or piece in vocab:
                raise ExportError(f"tokenizer: empty or duplicate BPE piece at ID {tid}")
            vocab[piece] = tid
            try:
                raw.append(bytes(u2b[ch] for ch in piece))
            except KeyError as e:
                raise ExportError(f"tokenizer: piece {tid} is outside the GPT-2 byte alphabet") from e
        elif kind in (3, 4):  # control or user-defined; literal UTF-8, not merge operands
            raw.append(piece.encode("utf-8"))
        elif kind == 5:  # unused vocabulary padding, as in the HF export
            raw.append(b"")
        else:
            raise ExportError(f"tokenizer: unsupported token type {kind} at ID {tid}")
    return pack_tokenizer_blob(vocab, merges, raw)


@dataclass(frozen=True)
class MatrixLayout:
    """Wire block shape and an optional repack that keeps the row size."""

    name: str
    ggml_type: int
    block_values: int
    block_bytes: int
    pack_rows: Optional[Callable[[bytes, int, int], bytes]] = None
    version: int = VERSION_V2
    header_flags: int = 0
    blocks_per_group: int = 1

    def row_bytes(self, cols):
        multiple = self.block_values * self.blocks_per_group
        if cols % multiple:
            raise ExportError(f"{self.name} requires rows divisible by {multiple}, got {cols}")
        return cols // self.block_values * self.block_bytes


def split_q8_rows(data, rows, cols):
    """[FP16 scale, 32 int8] blocks -> [all int8][all FP16 scales] per row."""
    blocks = cols // 32
    src = np.frombuffer(data, dtype=np.uint8).reshape(rows, blocks, 34)
    codes = src[:, :, 2:]
    if np.any(codes == 0x80):
        raise ExportError("Q8_0 weight code -128 is unsupported by the engine")
    dst = np.empty((rows, blocks * 34), dtype=np.uint8)
    dst[:, :cols].reshape(rows, blocks, 32)[:] = codes
    dst[:, cols:].reshape(rows, blocks, 2)[:] = src[:, :, :2]
    return dst.tobytes()


def split_q4_rows(data, rows, cols):
    """GGML pairs positions j and j+16; v4 pairs j and j+32 across two blocks."""
    pairs = cols // 64
    src = np.frombuffer(data, dtype=np.uint8).reshape(rows, pairs, 2, 18)
    a, b = src[:, :, 0, 2:], src[:, :, 1, 2:]
    dst = np.empty((rows, pairs * 36), dtype=np.uint8)
    packed = dst[:, :cols // 2].reshape(rows, pairs, 32)
    packed[:, :, :16] = (a & 0x0F) | (b << 4)
    packed[:, :, 16:] = (a >> 4) | (b & 0xF0)
    dst[:, cols // 2:].reshape(rows, pairs, 2, 2)[:] = src[:, :, :, :2]
    return dst.tobytes()


Q4_0 = MatrixLayout("Q4_0", 2, 32, 18, split_q4_rows, VERSION_V4, FLAG_Q4_EMBED, blocks_per_group=2)
Q8_0 = MatrixLayout("Q8_0", 8, 32, 34, split_q8_rows)
Q1_0 = MatrixLayout("Q1_0", 41, 128, 18, version=VERSION_V4, header_flags=FLAG_Q1)


def repack_q4k_rows(data, rows, cols):
    """GGML Q4_K blocks -> asm row-split Q4_K rows, values unchanged.

    GGML block (144 B): d(f16) dmin(f16) scales[12] qs[128]. The 12 scale bytes
    pack eight 6-bit scales and eight 6-bit minimums (get_scale_min_k4). The
    asm row keeps the 128 qs bytes as they are (the nibble pairing matches)
    and re-encodes each super-block header as
    [d 2B][dmin 2B][8 x (sc&15 | (mn&15)<<4)][4B high bits].
    """
    nsb = cols // 256
    src = np.frombuffer(data, dtype=np.uint8).reshape(rows, nsb, 144)
    q = src[:, :, 4:16]
    sc = np.empty((rows, nsb, 8), dtype=np.uint32)
    mn = np.empty_like(sc)
    for j in range(4):
        sc[:, :, j] = q[:, :, j] & 63
        mn[:, :, j] = q[:, :, j + 4] & 63
        sc[:, :, j + 4] = (q[:, :, j + 8] & 15) | ((q[:, :, j] >> 6) << 4)
        mn[:, :, j + 4] = (q[:, :, j + 8] >> 4) | ((q[:, :, j + 4] >> 6) << 4)
    hdr = np.zeros((rows, nsb, 16), dtype=np.uint8)
    hdr[:, :, 0:4] = src[:, :, 0:4]
    hdr[:, :, 4:12] = ((sc & 15) | ((mn & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hi = np.sum(((sc >> 4) & 3) << sh, axis=-1) + np.sum(((mn >> 4) & 3) << (sh + 16), axis=-1)
    hdr[:, :, 12:16] = hi.astype("<u4").view(np.uint8).reshape(rows, nsb, 4)
    dst = np.empty((rows, cols // 2 + nsb * 16), dtype=np.uint8)
    dst[:, : cols // 2].reshape(rows, nsb, 128)[:] = src[:, :, 16:]
    dst[:, cols // 2 :].reshape(rows, nsb, 16)[:] = hdr
    return dst.tobytes()


def dequant_q4k_rows(data, rows, cols):
    """Reference GGML Q4_K decoder (via the lossless repack + asm decoder)."""
    return dequantize_q4k_rows(repack_q4k_rows(data, rows, cols), rows, cols)


def dequant_q6k_rows(data, rows, cols):
    """Reference GGML Q6_K decoder -> float32 [rows, cols].

    GGML block (210 B): ql[128] qh[64] scales[16] d(f16). Each block is two
    128-value halves; a half uses ql[64], qh[32], scales[8] and yields 8
    consecutive sub-blocks of 16 values, q in [-32, 31], w = d * sc * q.
    """
    nsb = cols // 256
    blk = np.frombuffer(data, dtype=np.uint8).reshape(rows, nsb, 210)
    d = blk[:, :, 208:210].copy().view("<f2").astype(np.float32).reshape(rows, nsb)
    out = np.empty((rows, nsb, 2, 128), dtype=np.float32)
    isl = (np.arange(32) // 16).astype(np.intp)                      # l//16
    for half in range(2):
        ql = blk[:, :, half * 64:(half + 1) * 64]
        qh = blk[:, :, 128 + half * 32:128 + (half + 1) * 32]
        sc = blk[:, :, 192 + half * 8:192 + (half + 1) * 8].astype(np.int8).astype(np.float32)
        lo, hi = ql[:, :, :32].astype(np.uint16), ql[:, :, 32:].astype(np.uint16)
        h = qh.astype(np.uint16)
        q1 = ((lo & 15) | ((h & 3) << 4)).astype(np.float32) - 32
        q2 = ((hi & 15) | (((h >> 2) & 3) << 4)).astype(np.float32) - 32
        q3 = ((lo >> 4) | (((h >> 4) & 3) << 4)).astype(np.float32) - 32
        q4 = ((hi >> 4) | (((h >> 6) & 3) << 4)).astype(np.float32) - 32
        y = np.empty((rows, nsb, 128), dtype=np.float32)
        for g, v in enumerate((q1, q2, q3, q4)):
            y[:, :, g * 32:(g + 1) * 32] = v * sc[:, :, isl + 2 * g]
        out[:, :, half] = y * d[:, :, None]
    return out.reshape(rows, cols)


# Q4_K target layout: lossless repack of GGML Q4_K blocks into asm rows.
Q4_K = MatrixLayout("Q4_K", GGML_Q4_K, 256, 144, repack_q4k_rows, version=VERSION_V4, header_flags=FLAG_Q4K)
@dataclass(frozen=True)
class TensorSpec:
    name: str
    dims: tuple
    matrix: Optional[MatrixLayout] = None  # None for F32 norm vectors
    sources: tuple = ()                    # allowed GGML types; default (matrix.ggml_type,)

    def allowed(self):
        return self.sources or ((self.matrix.ggml_type,) if self.matrix else (GGML_F32,))


@dataclass(frozen=True)
class TensorPlan:
    embed: TensorSpec
    layers: tuple
    final_norm: TensorSpec
    lm_head: Optional[TensorSpec]
    q4_mask: int
    q4k: bool = False

    @property
    def version(self):
        return VERSION_V4 if self.q4_mask else self.embed.matrix.version

    def tensors(self):
        yield self.embed
        for groups in self.layers:
            for group in groups:
                yield from group
        yield self.final_norm
        if self.lm_head is not None:
            yield self.lm_head


def qwen3_layer(c, layer, layouts):
    prefix = f"blk.{layer}."
    norms = tuple(TensorSpec(prefix + name + ".weight", (size,)) for name, size in (
        ("attn_norm", c["dim"]), ("attn_q_norm", c["head_dim"]),
        ("attn_k_norm", c["head_dim"]), ("ffn_norm", c["dim"]),
    ))
    groups = tuple(
        tuple(TensorSpec(prefix + PROJECTIONS[name] + ".weight", (cols, rows), layouts[group],
                         Q4K_SOURCES if layouts[group] is Q4_K else ())
              for name, (rows, cols), _, _ in projections)
        for group, projections in groupby(qwen3_projection_shapes(c), key=lambda p: p[3])
    )
    return (norms, *groups)


Q4K_SOURCES = (GGML_Q4_K, GGML_Q6_K)
LM_HEAD_SOURCES = (GGML_Q8_0, GGML_Q4_K, GGML_Q6_K)


def qwen3_plan(gguf, c, layout, embed_sources=()):
    if layout is Q4_0 and not c["tied"]:
        raise ExportError("Q4_0 embedding requires a tied output; untied models need Q8_0 embedding and head")

    # One mask covers every layer. Q/K/V and gate/up each share a fused matmul.
    # A group has one target layout for the whole model: Q8_0, Q4_0 or Q4_K.
    # Q6_K tensors inside a K-quant group (llama.cpp Q4_K_M / Q4_K_S mixes)
    # are decoded and requantized to the group's target type.
    group_types = {}
    for layer in range(c["n_layers"]):
        for name, _, _, group in qwen3_projection_shapes(c):
            info = gguf.tensors.get(f"blk.{layer}.{PROJECTIONS[name]}.weight")
            if info is not None:
                group_types.setdefault(group, set()).add(info.ggml_type)
    layouts = {}
    q4_mask = 0
    q4k = False
    for name, _, bit, group in qwen3_projection_shapes(c):
        if group not in layouts:
            types = group_types.get(group, set())
            if layout is Q1_0:
                target = Q1_0
            elif types == {GGML_Q8_0}:
                target = Q8_0
            elif types == {GGML_Q4_0}:
                target = Q4_0
            elif types and types <= set(Q4K_SOURCES):
                target = Q4_K
            else:
                names = ", ".join(sorted(GGML_NAMES.get(t, str(t)) for t in types)) or "none"
                raise ExportError(f"blk.0.{PROJECTIONS[name]}.weight: unsupported or mixed GGML types ({names})")
            layouts[group] = target
        target = layouts[group]
        if target is Q4_0 or target is Q4_K:
            q4_mask |= 1 << bit
        if target is Q4_K:
            q4k = True
    dims = (c["dim"], c["vocab_size"])
    return TensorPlan(
        TensorSpec("token_embd.weight", dims, layout, embed_sources),
        tuple(qwen3_layer(c, layer, layouts) for layer in range(c["n_layers"])),
        TensorSpec("output_norm.weight", (c["dim"],)),
        None if c["tied"] else (TensorSpec("output.weight", dims, Q1_0) if layout is Q1_0
                                 else TensorSpec("output.weight", dims, Q8_0, LM_HEAD_SOURCES)),
        q4_mask,
        q4k,
    )


def validate_tensors(gguf, plan):
    ranges = []
    extra = gguf.tensors.keys() - {s.name for s in plan.tensors()}
    if extra:
        raise ExportError(f"unexpected GGUF tensor {min(extra)!r}")
    for spec in plan.tensors():
        info = gguf.tensors.get(spec.name)
        if info is None:
            raise ExportError(f"missing GGUF tensor {spec.name!r}")
        if info.dims != spec.dims:
            raise ExportError(f"{spec.name}: GGUF shape {info.dims}, expected {spec.dims} (GGML order)")
        allowed = spec.allowed()
        if info.ggml_type not in allowed:
            want = "/".join(GGML_NAMES.get(t, str(t)) for t in allowed)
            raise ExportError(f"{spec.name}: expected GGML {want}, got type {info.ggml_type}")
        matrix = spec.matrix
        if matrix is None:
            size = 4 * spec.dims[0]
        else:
            vals, bsz = GGML_BLOCKS[info.ggml_type]
            cols = spec.dims[0]
            if cols % vals:
                raise ExportError(f"{spec.name}: K={cols} is not a multiple of {vals} "
                                  f"({GGML_NAMES.get(info.ggml_type, info.ggml_type)} blocks)")
            matrix.row_bytes(cols)      # target layout must accept the row too
            size = cols // vals * bsz * spec.dims[1]
        end = info.offset + size
        if gguf.data_start + end > gguf.size:
            raise ExportError(f"{spec.name}: payload extends past end of GGUF")
        ranges.append((info.offset, end, spec.name))

    previous_end = 0
    for start, end, name in sorted(ranges):
        if start < previous_end:
            raise ExportError(f"{name}: overlapping GGUF tensor payloads")
        previous_end = end


# GGML reference decoders for requantized sources (Q6_K -> Q4_K or Q8_0).
# Q4_K targets use repack_q4k_rows (lossless), so only Q6_K needs a decoder.
GGML_DECODERS = {GGML_Q6_K: dequant_q6k_rows, GGML_Q4_K: dequant_q4k_rows}
# asm row-split quantizers for requant targets.
ASM_QUANTIZERS = {
    "Q4_K": quantize_matrix_q4k_row_split,
    "Q8_0": quantize_matrix_q8_0_row_split,
    "Q4_0": quantize_matrix_q4_0_row_split,
}


def write_tensor(out, gguf, spec, name=None):
    name = name or spec.name
    info = gguf.tensors[spec.name]
    gguf.file.seek(gguf.data_start + info.offset)
    if spec.matrix is None:
        data = gguf.read(4 * spec.dims[0])
        if not np.isfinite(np.frombuffer(data, dtype="<f4")).all():
            raise ExportError(f"{name}: non-finite F32 weight")
        out.write(data)
        return
    cols, rows = spec.dims
    layout = spec.matrix
    if info.ggml_type == layout.ggml_type:
        stride = layout.row_bytes(cols)
        chunk_rows = max(1, READ_CHUNK // stride)
        for start in range(0, rows, chunk_rows):
            n = min(rows - start, chunk_rows)
            data = gguf.read(n * stride)
            # All supported wire blocks start with a little-endian FP16
            # scale. A set exponent field (0x7c00) represents infinity or NaN.
            scales = np.frombuffer(data, dtype="<u2")[::layout.block_bytes // 2]
            if np.any((scales & 0x7C00) == 0x7C00):
                raise ExportError(f"{name}: non-finite {layout.name} scale")
            out.write(layout.pack_rows(data, n, cols) if layout.pack_rows else data)
        return
    # Requantize: decode the GGML rows to float32, then quantize to the
    # group's target layout (Q6_K -> Q4_K or Q8_0).
    decoder = GGML_DECODERS.get(info.ggml_type)
    quantizer = ASM_QUANTIZERS.get(layout.name)
    if decoder is None or quantizer is None:
        raise ExportError(f"{name}: requantizing {GGML_NAMES.get(info.ggml_type, info.ggml_type)} "
                          f"to {layout.name} is not supported")
    vals, bsz = GGML_BLOCKS[info.ggml_type]
    stride = cols // vals * bsz
    chunk_rows = max(1, READ_CHUNK // max(stride, layout.row_bytes(cols) * 4))
    for start in range(0, rows, chunk_rows):
        n = min(rows - start, chunk_rows)
        data = gguf.read(n * stride)
        w = decoder(data, n, cols)
        if not np.isfinite(w).all():
            raise ExportError(f"{name}: non-finite {layout.name} weight")
        out.write(quantizer(w))


def write_asmbin(out, gguf, c, tok_blob, plan):
    out.write(bytes(HEADER_SIZE))
    off_tok = pad64(out)
    out.write(tok_blob)
    off_embed = pad64(out)
    write_tensor(out, gguf, plan.embed)
    off_layers = pad64(out)
    for groups in plan.layers:
        for group in groups:
            pad64(out)
            for spec in group:  # no padding within Q/K/V or gate/up
                write_tensor(out, gguf, spec)
    off_norm = pad64(out)
    layer_stride = (off_norm - off_layers) // c["n_layers"]
    write_tensor(out, gguf, plan.final_norm)
    off_head = 0
    if plan.lm_head is not None:
        off_head = pad64(out)
        write_tensor(out, gguf, plan.lm_head)
    size = pad64(out)
    layout = plan.embed.matrix
    if layout is not Q1_0:
        expected = asmbin_size(c, len(tok_blob), q4_mask=plan.q4_mask, q4_embed=layout is Q4_0)
        if size != expected:
            raise ExportError(f".asmbin layout size mismatch: wrote {size}, expected {expected}")

    flags = layout.header_flags | FLAG_QK_NORM | FLAG_FP16_SCALES | (FLAG_TIED_EMB if c["tied"] else 0)
    if plan.q4_mask:
        flags |= FLAG_Q4_LAYERS
    if plan.q4k:
        flags |= FLAG_Q4K
    out.seek(0)
    out.write(struct.pack(
        "<4s9I2f4I7QI4x", MAGIC, plan.version, c["dim"], c["hidden_dim"], c["n_layers"],
        c["n_heads"], c["n_kv_heads"], c["head_dim"], c["vocab_size"], c["max_seq_len"],
        c["rms_norm_eps"], c["rope_theta"], *EOS_IDS, HT_MASK, flags, off_tok, off_embed,
        off_layers, layer_stride, off_norm, size, off_head, plan.q4_mask,
    ))
    return size


def import_model(gguf_path, out_path, max_seq_len=None, *, unscaled_rope=False):
    if os.path.exists(out_path) and os.path.samefile(gguf_path, out_path):
        raise ExportError("input GGUF and output .asmbin must be different files")
    with open(gguf_path, "rb") as src:
        gguf = GGUFReader(src)
        input_embed = gguf.tensors.get("token_embd.weight")
        if input_embed is None:
            raise ExportError("missing GGUF tensor 'token_embd.weight'")
        layout = {m.ggml_type: m for m in (Q8_0, Q4_0, Q1_0)}.get(input_embed.ggml_type)
        embed_sources = ()
        if layout is None and input_embed.ggml_type in (GGML_Q4_K, GGML_Q6_K):
            # No Q4_K / Q6_K embedding kernel: requantize token_embd to Q8_0.
            layout = Q8_0
            embed_sources = (GGML_Q8_0, GGML_Q4_K, GGML_Q6_K)
        if layout is None:
            raise ExportError("token_embd.weight: expected GGML Q8_0, Q4_0, Q4_K, Q6_K or Q1_0")
        if unscaled_rope and layout is not Q1_0:
            raise ExportError("--unscaled-rope is only supported for Q1_0 models")
        c = qwen3_config(gguf, max_seq_len, unscaled_rope=unscaled_rope)
        plan = qwen3_plan(gguf, c, layout, embed_sources)
        validate_tensors(gguf, plan)
        tok_blob = qwen3_tokenizer(gguf)

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with atomic_output(out_path) as out:
            size = write_asmbin(out, gguf, c, tok_blob, plan)
    if gguf.metadata.get("qwen3.rope.scaling.type") == "yarn":
        print("YaRN disabled by request; this file uses unscaled RoPE at the requested context")
    quant = layout.name
    if plan.q4_mask or layout is Q4_0:
        layers = "Q4_K" if plan.q4k else "Q4_0"
        quant = f"{layers} mask=0x{plan.q4_mask:02x}, embedding={layout.name}"
    print(f"Wrote {out_path}: .asmbin v{plan.version} {quant}, {size:,} bytes, "
          f"{c['n_layers']} layers, {c['vocab_size']} tokens, context {c['max_seq_len']}, "
          f"{'tied' if c['tied'] else 'untied'} output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, help="Local GGUF file")
    parser.add_argument("--out", required=True, help="Output .asmbin path")
    parser.add_argument("--max-seq-len", type=int, help="Context length (default: min(4096, GGUF context length))")
    parser.add_argument("--unscaled-rope", action="store_true",
                        help="Q1_0 only: disable YaRN and cap context at the original training length")
    args = parser.parse_args()
    try:
        import_model(args.gguf, args.out, args.max_seq_len, unscaled_rope=args.unscaled_rope)
    except (ExportError, OSError, UnicodeError, OverflowError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
