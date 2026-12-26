#!/usr/bin/env python3
"""S2: stage Pack-of-Pups dense tensors into the q4idx role layout.

The engine (`01-qwen3-inference/arm64/metal/qwen4_host.py` + `kernels_qwen4.msl`)
consumes weights through a role table (roles in `scripts/qwen4_pack.py:60-96`):
role 1 = token embedding, 2 = lm_head, 3..5 = output hyper-connection, 10/11 =
router, 15..17 = shared expert, 20..25 = per-layer hyper-connection, 30..36 = GDN,
40..45/50..51 = QSA, 60..65 = PLE.  Pack-of-Pups stores the same model as 426
`(q U8, s F16)` 8-bit pairs plus 468 native BF16/I64 tensors, with the row order of
a few tensors permuted relative to the engine's.

Two conversions, both already verified in this repo (`PUPS_PACKED_SPEC.md`):

1. 8-bit -> Q8_0 (spec §2.1; S2 ask fact ①).  Each 128 consecutive codes share one
   F16 scale; Q8_0 has one F16 scale per 32 codes, so the scale is copied 4x and
   the code becomes `int8(q - 127)` (all 426 `.q` max 254 -> no int8 overflow, all
   `.s` > 0).  The result is byte-for-byte the Q8_0 layout `q4_gemv_sg4`
   (kernels_qwen4.msl:1985) reads: `[u16 d][32 x int8]`, 34 B per 32 values.

2. v-head permutation.  The pack orders the 32 GDN value heads as
   `[0, 16, 1, 17, ..., 15, 31]`; the engine uses `[0..31]` with
   `v-head h <-> k-head h % 16` (`q4_gdn_rec`, kernels_qwen4.msl:863-869).
   `engine[h] <- pack[pos(h)]`, `pos(h) = 2h` for `h < 16` else `2(h-16)+1`, which
   is the pack's "even, odd" split:

   * `A_log` / `dt_bias` (32 elements): spec §3.2 gives
     `log(-role30) == concat(A_log[::2], A_log[1::2])` (layer 0 maxerr 2.4e-4) and
     `role33 == concat(dt[::2], dt[1::2])` (maxerr 0.0) -- engine = de-interleave.
   * `in_proj_b` / `in_proj_a` rows: spec §3.2 "even, odd" (layer 0 maxerr
     2.45e-3 / 3.83e-3 after the permutation, 0.613 without).
   * `in_proj_qkv` rows [4096:8192] (the v block, 32 x 128 rows): the identity read
     is wrong over exactly `[4224:8192]` (maxerr 1.0839, corr median 0.0018) and
     every row reaches corr >= 0.98999 after the permutation (spec §3.2).  4224 =
     4096 + 128 is v-head 0, which `pos(0) = 0` leaves in place -- the 128-row
     interleave starts at v-head 1.
   * everything else indexed by v-head has to follow the same order or the layer
     stops computing the pack's function: `in_proj_z` rows (32 x 128),
     `out_proj` K (32 x 128-value blocks; spec §3.2 notes "K 方向每 128 值块 ...
     存在 K 置换") and `conv1d` channels [4096:8192].  The S2 ask names the even/odd
     split and the qkv 128-row interleave; `in_proj_z` / `out_proj` / `conv1d` get
     the same rule because their consumer reads them in the same head order --
     `q4_gdn_rec`'s v is `co + 4096` (qwen4_host.py:714-715) and `q4_gdn_norm_gate`
     takes z per head -- so a different order would pair the wrong heads.
     `VHEAD_PERMUTE_CONV` turns the conv1d part of this off.

The staged dtype is the pack's, not the engine's own: the q4idx copies of these
roles are Q4_K / Q5_K / BF16 / F16 / Q8_0 (roles 21/24 and 4/5 are already Q8_0),
while the pack is Q8_128 or BF16.  A loader must bind the staged buffer with the
staged dtype (`q4_gemv_sg4` covers 8, `q4_gemv_sg4_bf16` 30, `q4_gemv_sg4_f32` 0),
which is what `test_pups_dense.py`'s G gate confirms against the engine weights.

Native tensors are not re-quantized: BF16/I64 bits pass through unchanged, except
for the roles whose consumer reads `device const float *` (`q4_hc_norm4_w`,
`q4_l2norm_qk`, `q4_gdn_conv_step`, `q4_gdn_norm_gate`, `q4_rmsnorm*_w`), where
BF16 is widened to F32 -- an exact conversion -- and role 30, whose value is
`-exp(A_log)` by definition of `ssm_a`.

No decoded checkpoint is ever written: every read is a slice of the mmap'd pack
files through `pups_pack.Pack`.
"""
from __future__ import annotations

import os

import numpy as np

import pups_q4k as pq

VHEADS = 32          # GDN value heads
KHEADS = 16          # GDN key/query heads (2 value heads per key head)
HEAD_DIM = 128       # head_k_dim == head_v_dim
QKV_ROWS = (KHEADS * HEAD_DIM, KHEADS * HEAD_DIM, VHEADS * HEAD_DIM)   # 2048, 2048, 4096
QKV_TOTAL = sum(QKV_ROWS)                                              # 8192
Q8_BLOCK = 34        # [u16 d][32 x int8]

# Roles whose consumer in kernels_qwen4.msl reads `device const float *w`.
#   3,20,23  q4_hc_norm4_w (3530)        30,33    q4_l2norm_qk (929)
#   32       q4_gdn_conv_step (817)      34       q4_gdn_norm_gate (986)
#   43,44    q4_rmsnorm_rope (1089)      52,53    q4_l2norm_rows (760)
#   62       q4_ple_conv (849)           63..65   q4_rmsnorm_shared_w (3602)
F32_ROLES = frozenset({3, 20, 23, 30, 32, 33, 34, 43, 44, 52, 53, 62, 63, 64, 65})

# The pack stores norm weights as `w`; the engine's norm kernels multiply by W
# and expect `1 + w` (the q4idx checkpoint stores 1+w).  Verified 2026-12-26 by
# comparing every staged role against the q4idx: exactly these roles differ by a
# mean of +1.0 with std and correlation unchanged, and no other role differs.
# Without the +1 the model writes degenerate text (findings M14.11/M14.12).
NORM_ROLES = frozenset({3, 20, 23, 43, 44, 52, 53, 63, 64, 65})

# Roles re-quantized from the pack's Q8_128 to Q4_K (dtype 12) after staging.
# The dense part is 1808 MiB of the 2.48 GiB per-token ledger, so 144 B/256 vs
# 34 B/32 halves it on paper; `pups_q4k` writes the ggml block layout that
# `q4_dot_block` case 12 decodes.  The shared expert (15/16/17) stays Q8_0: the
# engine reaches it through `q4_gemv2w_s`, which strides 256-value blocks the
# same way Q4_K does but reads a Q5_K nibble layout.  Set PUPS_DENSE_Q4=0 to
# stage the Q8_0 baseline (the A/B switch).
Q4_ROLES = frozenset({35, 36, 40, 45, 21, 22, 24, 25})


def q4_roles():
    """Q4_ROLES when PUPS_DENSE_Q4=1, else nothing.

    Default off: the interleaved end-to-end A/B measured 147.5 vs 159.6 ms/token
    (1.08x, 3/3 wins) for a ~9% weight error on every dense role and a diverging
    token stream (findings M14.24).  Kept as the A/B switch.
    """
    return Q4_ROLES if os.environ.get("PUPS_DENSE_Q4") == "1" else frozenset()

VHEAD_PERMUTE_CONV = True


# ---------------------------------------------------------------------------
# index maps
# ---------------------------------------------------------------------------
def vhead_perm() -> np.ndarray:
    """`engine v-head h <- pack v-head vhead_perm()[h]` (the pack's even/odd order)."""
    return np.array([2 * h if h < KHEADS else 2 * (h - KHEADS) + 1
                     for h in range(VHEADS)], dtype=np.int64)


def vhead_units(unit: int = 1, offset: int = 0) -> np.ndarray:
    """Index map of length `VHEADS * unit`: engine group h <- pack group pos(h)."""
    if unit < 1:
        raise ValueError(f"unit={unit}")
    p = vhead_perm()
    return np.concatenate([offset + np.arange(p[h] * unit, (p[h] + 1) * unit)
                           for h in range(VHEADS)])


def qkv_row_perm() -> np.ndarray:
    """`in_proj_qkv` rows: q and k identity, v block in engine head order."""
    qk = QKV_ROWS[0] + QKV_ROWS[1]
    return np.concatenate([np.arange(qk), vhead_units(HEAD_DIM, offset=qk)])


def conv_channel_perm() -> np.ndarray:
    """`conv1d` channels: q and k identity, v channels in engine head order."""
    qk = QKV_ROWS[0] + QKV_ROWS[1]
    if not VHEAD_PERMUTE_CONV:
        return np.arange(QKV_TOTAL)
    return np.concatenate([np.arange(qk), vhead_units(HEAD_DIM, offset=qk)])


# ---------------------------------------------------------------------------
# Q8_0 staging
# ---------------------------------------------------------------------------
def q8_0_bytes(q_u8, s_f16, rows: int, K: int,
               row_perm=None, col128_perm=None) -> np.ndarray:
    """Pack a Q8_128 pair into the engine's Q8_0 byte layout.

    q_u8  : U8 codes, row-major (rows * K); value = (q - 127) * s[(row*K + j)//128]
    s_f16 : F16 scales (rows * K // 128)
    Returns uint8 (rows, K // 32 * 34).  `row_perm[i]` is the pack row engine row
    `i` is built from; `col128_perm[b]` likewise for 128-value blocks (K // 128).
    """
    if K % 128:
        raise ValueError(f"K={K} is not a multiple of the 128-value scale group")
    q = np.ascontiguousarray(q_u8, dtype=np.uint8).reshape(rows, K)
    s = np.ascontiguousarray(s_f16, dtype=np.float16).reshape(rows, K // 128)
    if q.size and q.max() > 254:
        raise ValueError("code 255 would overflow int8 after -127")
    nb = K // 32
    out = np.empty((rows, nb, Q8_BLOCK), dtype=np.uint8)
    # one F16 scale per 128 values -> copied to the 4 Q8_0 blocks it covers
    out[:, :, 0:2] = np.repeat(s.view(np.uint8).reshape(rows, K // 128, 2), 4, axis=1)
    out[:, :, 2:] = (q.astype(np.int16) - 127).astype(np.int8).view(np.uint8) \
        .reshape(rows, nb, 32)
    if col128_perm is not None:
        perm = np.asarray(col128_perm, dtype=np.int64)
        if perm.size != K // 128:
            raise ValueError(f"col128_perm has {perm.size} blocks, K/128 = {K // 128}")
        out = out.reshape(rows, K // 128, 4, Q8_BLOCK)[:, perm].reshape(rows, nb, Q8_BLOCK)
    if row_perm is not None:
        perm = np.asarray(row_perm, dtype=np.int64)
        if perm.size != rows:
            raise ValueError(f"row_perm has {perm.size} rows, tensor has {rows}")
        out = out[perm]
    return np.ascontiguousarray(out).reshape(rows, nb * Q8_BLOCK)


def q8_0_from_f32(w) -> np.ndarray:
    """Quantize F32 rows to Q8_0 (only for rows the pack keeps in BF16 while the
    engine stores them inside a Q8_0 tensor: the 4 block_inject rows of 21/24)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, K = w.shape
    blocks = w.reshape(rows, K // 32, 32)
    amax = np.abs(blocks).max(axis=2)
    d = np.where(amax > 0, amax / np.float32(127.0), np.float32(0)).astype(np.float16)
    inv = np.where(d.astype(np.float32) > 0,
                   np.float32(1.0) / d.astype(np.float32), np.float32(0))
    qs = np.clip(np.rint(blocks * inv[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((rows, K // 32, Q8_BLOCK), dtype=np.uint8)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, K // 32, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.reshape(rows, K // 32 * Q8_BLOCK)


def decode_q8_0(staged) -> np.ndarray:
    """F32 view of staged Q8_0 rows, with the arithmetic the kernels do."""
    st = np.ascontiguousarray(staged, dtype=np.uint8)
    rows = st.shape[0]
    st = st.reshape(rows, -1, Q8_BLOCK)
    d = st[:, :, 0:2].copy().view(np.float16).reshape(rows, -1).astype(np.float32)
    qs = st[:, :, 2:].view(np.int8).astype(np.float32)
    return (qs * d[:, :, None]).reshape(rows, -1)


# ---------------------------------------------------------------------------
# pack reads
# ---------------------------------------------------------------------------
def read_q8(pack, key):
    """(codes U8, scales F16, rows, K) for an 8-bit pack tensor."""
    shape = tuple(pack.shapes[key])
    rows = int(np.prod(shape[:-1]))
    K = int(shape[-1])
    q = pack.read(key + ".q").numpy().reshape(-1)
    s = pack.read(key + ".s").numpy().reshape(-1)
    if q.size != rows * K or s.size != rows * K // 128:
        raise ValueError(f"{key}: {q.size}/{s.size} do not match {rows}x{K}")
    return q, s, rows, K


def read_native_bits(pack, key):
    """(bits, dtype) straight from the mmap: uint16 for BF16/F16, int64 for I64."""
    mm, off, dtype, shape = pack.raw(key)[0]
    n = int(np.prod(shape))
    if dtype == "BF16":
        return np.frombuffer(mm, np.uint16, n, offset=off).copy(), "BF16"
    if dtype == "I64":
        return np.frombuffer(mm, np.int64, n, offset=off).copy(), "I64"
    if dtype == "F16":
        return np.frombuffer(mm, np.float16, n, offset=off).copy(), "F16"
    raise ValueError(f"{key}: native dtype {dtype} not handled")


def bf16_to_f32(bits) -> np.ndarray:
    """Exact BF16 -> F32 (the low 16 mantissa bits are zero)."""
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def pack_ref_f32(pack, key) -> np.ndarray:
    """Reference decode of an 8-bit tensor in F32, no BF16 rounding.

    unpack.py:114-118: value = (q - 127) * max(s[(row*K + j) // 128], 1e-8), all
    float32.  The checkpoint's `decode_8bit` rounds the result to BF16; that
    rounding is deliberately not applied here (see test_pups_dense.py).
    """
    q, s, rows, K = read_q8(pack, key)
    w = (q.astype(np.float32) - 127.0) * np.repeat(s.astype(np.float32), 128)
    return w.reshape(rows, K)


# ---------------------------------------------------------------------------
# role table
# ---------------------------------------------------------------------------
class Part:
    """One source tensor inside a role buffer (parts concatenate along rows)."""

    __slots__ = ("key", "kind", "row_perm", "col128_perm", "row_slice")

    def __init__(self, key, kind, row_perm=None, col128_perm=None, row_slice=None):
        self.key = key
        self.kind = kind
        self.row_perm = row_perm
        self.col128_perm = col128_perm
        self.row_slice = row_slice


def _L(layer, rest):
    return f"model.language_model.layers.{layer}.{rest}"


def role_parts(role: int, layer: int):
    """Source tensors, in engine row order, for (role, layer)."""
    if role == 1:
        return [Part("model.language_model.embed_tokens.weight", "q8")]
    if role == 2:
        return [Part("lm_head.weight", "q8")]
    if role == 3:
        return [Part("model.language_model.hyper_connection_mixer.hc_norm.weight", "native")]
    if role == 4:
        return [Part("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "q8")]
    if role == 5:
        return [Part("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "q8")]
    if role == 10:
        return [Part(_L(layer, "mlp.gate.weight"), "native")]
    if role == 11:
        return [Part(_L(layer, "mlp.shared_expert_gate.weight"), "native")]
    if role == 15:
        return [Part(_L(layer, "mlp.shared_expert.gate_proj.weight"), "q8")]
    if role == 16:
        return [Part(_L(layer, "mlp.shared_expert.up_proj.weight"), "q8")]
    if role == 17:
        return [Part(_L(layer, "mlp.shared_expert.down_proj.weight"), "q8")]
    if role in (20, 23):
        hc = "attn_hyper_connection" if role == 20 else "mlp_hyper_connection"
        return [Part(_L(layer, f"{hc}.hc_norm.weight"), "native")]
    if role in (21, 24):
        hc = "attn_hyper_connection" if role == 21 else "mlp_hyper_connection"
        return [Part(_L(layer, f"{hc}.input_mix_weight_down.weight"), "q8"),
                Part(_L(layer, f"{hc}.block_inject_weight.weight"), "q8_bf16")]
    if role in (22, 25):
        hc = "attn_hyper_connection" if role == 22 else "mlp_hyper_connection"
        return [Part(_L(layer, f"{hc}.input_mix_weight_up.weight"), "q8")]
    if role == 30:
        return [Part(_L(layer, "linear_attn.A_log"), "ssm_a",
                     row_perm=vhead_units())]
    if role == 31:
        return [Part(_L(layer, "linear_attn.in_proj_b.weight"), "bf16_rows",
                     row_perm=vhead_units()),
                Part(_L(layer, "linear_attn.in_proj_a.weight"), "bf16_rows",
                     row_perm=vhead_units())]
    if role == 32:
        return [Part(_L(layer, "linear_attn.conv1d.weight"), "conv1d")]
    if role == 33:
        return [Part(_L(layer, "linear_attn.dt_bias"), "f32",
                     row_perm=vhead_units())]
    if role == 34:
        return [Part(_L(layer, "linear_attn.norm.weight"), "native")]
    if role == 35:
        return [Part(_L(layer, "linear_attn.in_proj_qkv.weight"), "q8",
                     row_perm=qkv_row_perm()),
                Part(_L(layer, "linear_attn.in_proj_z.weight"), "q8",
                     row_perm=vhead_units(HEAD_DIM))]
    if role == 36:
        return [Part(_L(layer, "linear_attn.out_proj.weight"), "q8",
                     col128_perm=vhead_units())]
    if role == 40:
        return [Part(_L(layer, "self_attn.q_proj.weight"), "q8")]
    if role == 41:
        return [Part(_L(layer, "self_attn.k_proj.weight"), "q8")]
    if role == 42:
        return [Part(_L(layer, "self_attn.v_proj.weight"), "q8")]
    if role == 43:
        return [Part(_L(layer, "self_attn.q_norm.weight"), "native")]
    if role == 44:
        return [Part(_L(layer, "self_attn.k_norm.weight"), "native")]
    if role == 45:
        return [Part(_L(layer, "self_attn.o_proj.weight"), "q8")]
    if role == 50:
        return [Part(_L(layer, "self_attn.indexer.index_qk_proj.weight"), "q8",
                     row_slice=(0, 512))]
    if role == 51:
        return [Part(_L(layer, "self_attn.indexer.index_qk_proj.weight"), "q8",
                     row_slice=(512, 640))]
    if role == 52:
        return [Part(_L(layer, "self_attn.indexer.q_layernorm.weight"), "native")]
    if role == 53:
        return [Part(_L(layer, "self_attn.indexer.k_layernorm.weight"), "native")]
    if role == 60:
        return [Part(_L(1, "ple.key_proj.weight"), "q8")]
    if role == 61:
        return [Part(_L(1, "ple.value_proj.weight"), "q8")]
    if role == 62:
        return [Part(_L(1, "ple.conv1d.weight"), "native")]
    if role == 63:
        return [Part(_L(1, "ple.norm_key.weight"), "native")]
    if role == 64:
        return [Part(_L(1, "ple.norm_query.weight"), "native")]
    if role == 65:
        return [Part(_L(1, "ple.norm_conv.weight"), "native")]
    raise KeyError(f"role {role} has no pack mapping")


GDN_ROLES = (30, 31, 32, 33, 34, 35, 36)
QSA_ROLES = (40, 41, 42, 43, 44, 45, 50, 51, 52, 53)
SHARED_ROLES = (10, 11, 15, 16, 17, 20, 21, 22, 23, 24, 25)
GLOBAL_ROLES = (1, 2, 3, 4, 5)
PLE_ROLES = (60, 61, 62, 63, 64, 65)
# expert roles 12/13/14 are S4 (ternary), role 6 (Engram) is S3, 70..75 are MTP.
# The Engram hash metadata is read by S3's row gather, not by a role buffer.
ENGRAM_META = frozenset({
    "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
})


class Staged:
    """One role buffer: `data` is what the engine binds, `as_f32()` its decode."""

    def __init__(self, role, layer, dtype, rows, K, data, parts):
        self.role = role
        self.layer = layer
        self.dtype = dtype
        self.rows = rows
        self.K = K
        self.data = data          # uint8 Q8_0 rows, or an F32 / BF16 / I64 array
        self.parts = parts        # [(Part, src_rows, K)]

    @property
    def nbytes(self):
        return int(np.asarray(self.data).nbytes)

    def as_f32(self):
        if self.dtype == "q8_0":
            return decode_q8_0(self.data)
        if self.dtype == "q4_k":
            return pq.decode(self.data, self.rows, self.K)
        if self.dtype == "f32":
            return np.asarray(self.data, dtype=np.float32)
        if self.dtype == "bf16":
            return bf16_to_f32(np.asarray(self.data, dtype=np.uint16))
        if self.dtype == "i64":
            return np.asarray(self.data, dtype=np.int64)
        raise ValueError(self.dtype)


def _native_f32(pack, key):
    bits, dtype = read_native_bits(pack, key)
    shape = tuple(pack.shapes[key])
    if dtype == "BF16":
        return bf16_to_f32(bits).reshape(shape), dtype
    if dtype == "F16":
        return bits.astype(np.float32).reshape(shape), dtype
    return bits.reshape(shape), dtype


def stage_part(pack, part: Part):
    """Stage one part -> (data, dtype, rows, K)."""
    key = part.key
    if part.kind == "q8":
        q, s, rows, K = read_q8(pack, key)
        if part.row_slice is not None:
            a, b = part.row_slice
            if b > rows:
                raise ValueError(f"{key}: row slice {part.row_slice} > {rows}")
            q = q.reshape(rows, K)[a:b].reshape(-1)
            s = s.reshape(rows, K // 128)[a:b].reshape(-1)
            rows = b - a
        data = q8_0_bytes(q, s, rows, K, part.row_perm, part.col128_perm)
        return data, "q8_0", rows, K
    if part.kind == "q8_bf16":
        bits, dtype = read_native_bits(pack, key)
        if dtype != "BF16":
            raise ValueError(f"{key}: expected BF16, got {dtype}")
        shape = tuple(pack.shapes[key])
        w = bf16_to_f32(bits).reshape(int(np.prod(shape[:-1])), shape[-1])
        return q8_0_from_f32(w), "q8_0", w.shape[0], w.shape[1]
    if part.kind == "ssm_a":
        w, _ = _native_f32(pack, key)
        v = -np.exp(np.asarray(w, dtype=np.float32).reshape(-1))
        if part.row_perm is not None:
            v = v[np.asarray(part.row_perm)]
        return v.astype(np.float32).reshape(-1, 1), "f32", v.size, 1
    if part.kind == "conv1d":
        w, _ = _native_f32(pack, key)                 # (C, 1, taps)
        w = np.ascontiguousarray(np.asarray(w, dtype=np.float32).reshape(w.shape[0], -1))
        perm = conv_channel_perm()
        if perm.size == w.shape[0]:
            w = w[perm]
        elif perm.size != w.shape[0]:
            raise ValueError(f"{key}: {w.shape[0]} channels, perm has {perm.size}")
        return np.ascontiguousarray(w), "f32", w.shape[0], w.shape[1]
    if part.kind == "bf16_rows":
        bits, dtype = read_native_bits(pack, key)
        if dtype != "BF16":
            raise ValueError(f"{key}: expected BF16, got {dtype}")
        shape = tuple(pack.shapes[key])
        w = bits.reshape(shape[0], int(np.prod(shape[1:])))
        return np.ascontiguousarray(w[np.asarray(part.row_perm)]), "bf16", w.shape[0], w.shape[1]
    if part.kind == "f32":
        w, _ = _native_f32(pack, key)
        w = np.asarray(w, dtype=np.float32)
        if w.ndim == 1:                      # per-head vector: one row of 1 value
            rows, K = w.shape[0], 1
        else:
            rows, K = int(np.prod(w.shape[:-1])), w.shape[-1]
        w = w.reshape(rows, K)
        if part.row_perm is not None:
            w = w[np.asarray(part.row_perm)]
        return np.ascontiguousarray(w), "f32", rows, K
    if part.kind == "native":
        if part.row_perm is not None or part.col128_perm is not None:
            raise ValueError(f"{key}: permutation on a native passthrough")
        bits, dtype = read_native_bits(pack, key)     # BF16 kept as bits
        shape = tuple(pack.shapes[key])
        if len(shape) == 1:
            rows, K = 1, shape[0]
        else:
            rows, K = shape[0], int(np.prod(shape[1:]))
        if dtype == "BF16":
            return bits.reshape(rows, K), "bf16", rows, K
        if dtype == "I64":
            return bits.reshape(rows, K), "i64", rows, K
        return bits.astype(np.float32).reshape(rows, K), "f32", rows, K
    raise ValueError(f"{part.key}: unknown kind {part.kind}")


def stage_role(pack, role: int, layer: int = 0) -> Staged:
    """Stage the engine buffer for (role, layer)."""
    want_f32 = role in F32_ROLES
    datas, dtypes, info = [], [], []
    for part in role_parts(role, layer):
        data, dtype, rows, K = stage_part(pack, part)
        if want_f32 and dtype == "bf16":
            data = bf16_to_f32(np.asarray(data, dtype=np.uint16))
            dtype = "f32"
        elif want_f32 and dtype not in ("f32",):
            raise ValueError(f"role {role}: part {part.key} staged as {dtype}, expected f32")
        elif not want_f32 and dtype == "f32":
            raise ValueError(f"role {role}: part {part.key} widened to f32, not wanted")
        datas.append(np.asarray(data).reshape(rows, -1))
        dtypes.append(dtype)
        info.append((part, rows, K))
    kinds = set(dtypes)
    if len(kinds) != 1:
        raise ValueError(f"role {role} mixes dtypes {sorted(kinds)}")
    dtype = dtypes[0]
    rows = sum(i[1] for i in info)
    K = info[0][2]
    if any(i[2] != K for i in info):
        raise ValueError(f"role {role} parts disagree on K: {[i[2] for i in info]}")
    data = np.concatenate(datas, axis=0)
    if role in NORM_ROLES:
        data = data + np.float32(1.0)
    if dtype == "q8_0" and role in q4_roles() and K % pq.QK_K == 0:
        data = pq.quantize(decode_q8_0(data), rows, K)
        dtype = "q4_k"
    return Staged(role, layer, dtype, rows, K, data, info)


def stage_rows(pack, key, row0: int, nrows: int):
    """Row gather from an 8-bit tensor (embedding lookup / lm_head rows)."""
    q, s, rows, K = read_q8(pack, key)
    if row0 < 0 or nrows < 1 or row0 + nrows > rows:
        raise ValueError(f"{key}: rows [{row0},{row0 + nrows}) outside [0,{rows})")
    sl = slice(row0, row0 + nrows)
    return q8_0_bytes(q.reshape(rows, K)[sl].reshape(-1),
                      s.reshape(rows, K // 128)[sl].reshape(-1), nrows, K)


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------
def engine_tensors():
    """(role, layer) pairs the pack can serve (S2 scope: no experts/Engram/MTP)."""
    out = [(r, 0) for r in GLOBAL_ROLES]
    for layer in range(40):
        out += [(r, layer) for r in SHARED_ROLES]
        out += [(r, layer) for r in (QSA_ROLES if layer % 4 == 3 else GDN_ROLES)]
    out += [(r, 1) for r in PLE_ROLES]
    return out


def coverage(pack):
    """Every staged role resolves, and every 8-bit/native pack tensor is used."""
    used, missing = set(), []
    for role, layer in engine_tensors():
        for part in role_parts(role, layer):
            if part.key not in pack.shapes:
                missing.append((role, layer, part.key))
            used.add(part.key)
    eight = {k for k in pack.shapes
             if k not in pack._where and k not in pack.lookup
             and k not in pack.expert_shapes}
    native = {k for k in pack.shapes if k in pack._where}
    unmapped = sorted((eight | native) - used)
    return {"roles": len(engine_tensors()), "missing": missing,
            "n_eight": len(eight), "n_native": len(native),
            "unmapped": [k for k in unmapped if k not in ENGRAM_META],
            "deferred": [k for k in unmapped if k in ENGRAM_META],
            "mapped_keys": len(used)}
