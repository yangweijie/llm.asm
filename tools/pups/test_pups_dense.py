#!/usr/bin/env python3
"""S2 gate: Pack-of-Pups dense staging (`pups_dense.py`) vs the pack's own decode.

Checks, all run here (no unpack.py, no decoded checkpoint written):

  A  bit-level staging: every role buffer of layer 0 (GDN), layer 3 (QSA) and the
     global roles equals `pups_pack`'s F32 decode of the same pack tensor under the
     declared row / 128-block permutation (float32 bit patterns equal).
  B  Metal GEMV: `q4_gemv_sg4` (kernels_qwen4.msl:1985, the engine's dtype-8
     kernel) over each staged Q8_0 role buffer vs a float64 dot of the same F32
     decode: max relative error <= 1e-6.
  C  row gather: embed_tokens and lm_head rows (incl. the last row) staged by
     `stage_rows` are bit-identical to the pack decode, and the kernel reads the
     requested window through `row_offset`.
  D  asymmetric provenance: for every permuted tensor, the staged engine row is
     bit-equal to the *declared* pack row and differs from the identity row (so a
     wrong index map cannot pass).
  E  native passthrough: BF16 bit patterns / I64 values are unchanged (only the
     exact BF16 -> F32 widening where the kernel reads float*).
  F  coverage: all 426 8-bit + 468 native tensors map to a role, and the engine
     byte length of every one of the 426 is what Q8_0 produces.
  G  cross-check against the engine's own weights (models/qwen4-35b-a3b/UD-IQ1_S:
     qwen4.q4idx + the two GGUF shards): every staged (role, layer) has the row
     count and row width the engine's index declares, and for the permuted
     tensors of layers 0/3 the engine row correlates with the *declared* pack row
     and not with the identity row.  Skipped (reported) if the q4idx is absent.

Usage: python3 -B tools/pups/test_pups_dense.py
"""
from ctypes import c_uint
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METAL = ROOT / "01-qwen3-inference" / "arm64" / "metal"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(METAL))
sys.path.insert(0, str(ROOT / "scripts"))

import pups_dense as pd  # noqa: E402
from pups_pack import Pack, DEFAULT  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def bits(a):
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def bit_equal(a, b):
    return a.shape == b.shape and bool((bits(a) == bits(b)).all())


def maxabs(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


# ---------------------------------------------------------------------------
# Metal
# ---------------------------------------------------------------------------
def gemv_source():
    """`q4_gemv_sg4` extracted verbatim from kernels_qwen4.msl (the whole file,
    with its 4 KB + 16 KB constant tables, takes ~3 min to compile; these three
    self-contained definitions are all the dtype-8 GEMV needs)."""
    text = (METAL / "kernels_qwen4.msl").read_text()
    chunks = []
    for start in ("static inline float q4_f16(", "static inline uint q4_u16(",
                  "kernel void q4_gemv_sg4("):
        i = text.index(start)
        j = text.index("\n}\n", i) + 3
        chunks.append(text[i:j])
    return "#include <metal_stdlib>\nusing namespace metal;\n" + "".join(chunks)


def metal_device():
    from test_kernels import Metal
    try:
        return Metal(gemv_source()), "q4_gemv_sg4 (extracted verbatim)"
    except Exception as exc:                       # pragma: no cover
        from test_qwen4_kernels import load_source
        return Metal(load_source()), f"full kernels_qwen4.msl (fallback: {exc})"


def gemv(gpu, rows_bytes, K, rows, x, row_offset=0):
    """Run the engine's dtype-8 GEMV over Q8_0 `rows_bytes` (rows, K/32*34)."""
    W = gpu.buffer(np.ascontiguousarray(rows_bytes, np.uint8).reshape(-1))
    xb = gpu.buffer(np.ascontiguousarray(x, np.float32))
    out = np.zeros(rows, np.float32)
    ob = gpu.buffer(out)
    gpu.run("q4_gemv_sg4", [W, xb, ob],
            [c_uint(rows), c_uint(K), c_uint(8), c_uint(row_offset)],
            ((rows + 3) // 4, 1, 1), (32, 1, 1))
    return np.frombuffer(gpu.read(ob, rows * 4), np.float32)


# ---------------------------------------------------------------------------
# A + B + E: role buffers
# ---------------------------------------------------------------------------
def reference_f32(pack, role, layer):
    """F32 reference for a role buffer, built independently of pups_dense."""
    out = []
    for part in pd.role_parts(role, layer):
        key = part.key
        if part.kind in ("q8", "q8_bf16"):
            if part.kind == "q8":
                w = pd.pack_ref_f32(pack, key)
                if part.row_slice is not None:
                    a, b = part.row_slice
                    w = w[a:b]
            else:
                bits_, dtype = pd.read_native_bits(pack, key)
                shape = tuple(pack.shapes[key])
                w = pd.bf16_to_f32(bits_).reshape(shape[0], shape[-1])
            if part.col128_perm is not None:
                blocks = w.reshape(w.shape[0], -1, 128)
                w = blocks[:, np.asarray(part.col128_perm)].reshape(w.shape)
            if part.row_perm is not None:
                w = w[np.asarray(part.row_perm)]
            out.append(w.astype(np.float32))
        elif part.kind == "ssm_a":
            w, _ = pd._native_f32(pack, key)
            w = (-np.exp(np.asarray(w, np.float32))).reshape(-1)
            out.append(w[np.asarray(part.row_perm)].reshape(-1, 1))
        elif part.kind == "conv1d":
            w, _ = pd._native_f32(pack, key)
            w = np.asarray(w, np.float32).reshape(w.shape[0], -1)
            out.append(w[pd.conv_channel_perm()])
        elif part.kind == "bf16_rows":
            bits, _ = pd.read_native_bits(pack, key)
            shape = tuple(pack.shapes[key])
            w = pd.bf16_to_f32(bits).reshape(shape[0], int(np.prod(shape[1:])))
            out.append(w[np.asarray(part.row_perm)])
        elif part.kind == "f32":
            w, _ = pd._native_f32(pack, key)
            w = np.asarray(w, np.float32)
            if w.ndim == 1:
                rows, K = w.shape[0], 1
            else:
                rows, K = int(np.prod(w.shape[:-1])), w.shape[-1]
            out.append(w.reshape(rows, K)[np.asarray(part.row_perm)])
        elif part.kind == "native":
            w, dtype = pd._native_f32(pack, key)
            shape = tuple(pack.shapes[key])
            rows, K = (1, shape[0]) if len(shape) == 1 else (shape[0], int(np.prod(shape[1:])))
            out.append(np.asarray(w, np.float32).reshape(rows, K))
        else:
            raise ValueError(part.kind)
    return np.concatenate([np.asarray(a).reshape(a.shape[0], -1) for a in out], axis=0)


Q8_GEMV_ROLES = (1, 2, 15, 16, 17, 21, 22, 24, 25, 35, 36,
                 40, 41, 42, 45, 50, 51, 60, 61)


def gate_roles(pack, gpu):
    x_of = {}
    for role, layer in [(r, 0) for r in pd.GLOBAL_ROLES] + \
                       [(r, 0) for r in pd.SHARED_ROLES + pd.GDN_ROLES] + \
                       [(r, 3) for r in pd.SHARED_ROLES + pd.QSA_ROLES] + \
                       [(r, 1) for r in pd.SHARED_ROLES + pd.GDN_ROLES + pd.PLE_ROLES]:
        st = pd.stage_role(pack, role, layer)
        ref = reference_f32(pack, role, layer)
        got = st.as_f32()
        if st.dtype == "i64":
            check(f"A role{role}L{layer} i64", bool((got == ref).all()), f"rows={st.rows}")
            continue
        if role in (21, 24):
            # rows 0..255 are the Q8 part; rows 256..259 are BF16 in the pack and
            # have to be quantized into the engine's single-dtype Q8_0 tensor.
            check(f"A role{role}L{layer} q8_0 {st.rows}x{st.K}",
                  bit_equal(got[:256], ref[:256]),
                  f"maxabs={maxabs(got[:256], ref[:256]):.3g}")
            enc = pd.decode_q8_0(pd.q8_0_from_f32(ref[256:]))
            check(f"A role{role}L{layer} inject rows 256:260 = q8_0(bf16)",
                  bit_equal(got[256:], enc),
                  f"bf16->q8_0 maxabs={maxabs(enc, ref[256:]):.3g} "
                  f"maxrel={float(np.abs(enc - ref[256:]).max() / np.abs(ref[256:]).max()):.3g}")
            rows, ref_rows = 256, ref[:256]
        else:
            check(f"A role{role}L{layer} {st.dtype} {st.rows}x{st.K}", bit_equal(got, ref),
                  f"maxabs={maxabs(got, ref):.3g}")
            rows, ref_rows = st.rows, ref
        if st.dtype != "q8_0" or role not in Q8_GEMV_ROLES:
            continue
        K = st.K
        x = x_of.get(K)
        if x is None:
            x = (np.sin(np.arange(K, dtype=np.float64) * 0.017) + 0.5).astype(np.float32)
            x_of[K] = x
        got_v = gemv(gpu, st.data, K, rows, x)
        want = ref_rows.astype(np.float64) @ x.astype(np.float64)
        rel = float(np.abs(got_v - want).max() / np.abs(want).max())
        check(f"B role{role}L{layer} gemv {rows}x{K}", rel <= 1e-6, f"relerr={rel:.3e}")


# ---------------------------------------------------------------------------
# C: embed_tokens / lm_head row gather
# ---------------------------------------------------------------------------
def ref_rows(pack, key, r0, n):
    """F32 decode of rows [r0, r0+n) only (no 2 GB allocation for the vocab)."""
    q, s, rows, K = pd.read_q8(pack, key)
    sl = slice(r0, r0 + n)
    w = (q.reshape(rows, K)[sl].astype(np.float32) - 127.0)
    return w * np.repeat(s.reshape(rows, K // 128)[sl].astype(np.float32), 128, axis=1)


def gate_rows(pack, gpu):
    x = (np.sin(np.arange(2048, dtype=np.float64) * 0.017) + 0.5).astype(np.float32)
    for key, picks in (("model.language_model.embed_tokens.weight", (0, 1, 12345, 248319)),
                       ("lm_head.weight", (0, 7, 131072, 248319))):
        for r in picks:
            got = pd.decode_q8_0(pd.stage_rows(pack, key, r, 1))
            want = ref_rows(pack, key, r, 1)[0]
            check(f"C gather {key.split('.')[-2]}[{r}]", bit_equal(got[0], want),
                  f"maxabs={maxabs(got[0], want):.3g}")
        # the kernel reads the window through row_offset
        for r0 in (0, 131072):
            win = pd.stage_rows(pack, key, r0, 4)
            got_v = gemv(gpu, win, 2048, 4, x)
            want = ref_rows(pack, key, r0, 4).astype(np.float64) @ x.astype(np.float64)
            rel = float(np.abs(got_v - want).max() / np.abs(want).max())
            check(f"C gemv window {key.split('.')[-2]}[{r0}:{r0 + 4}]", rel <= 1e-6,
                  f"relerr={rel:.3e}")


# ---------------------------------------------------------------------------
# D: asymmetric provenance
# ---------------------------------------------------------------------------
def gate_provenance(pack):
    """Each staged engine row must be the *declared* pack row, not the identity row."""
    # (name, role, layer, key, part_row_offset, engine_row, pack_row)
    cases = [
        ("A_log", 30, 0, pd._L(0, "linear_attn.A_log"), 0, 1, 2),
        ("dt_bias", 33, 0, pd._L(0, "linear_attn.dt_bias"), 0, 16, 1),
        ("in_proj_b", 31, 0, pd._L(0, "linear_attn.in_proj_b.weight"), 0, 3, 6),
        ("in_proj_a", 31, 0, pd._L(0, "linear_attn.in_proj_a.weight"), 32, 32 + 20, 9),
        ("in_proj_qkv.v", 35, 0, pd._L(0, "linear_attn.in_proj_qkv.weight"),
         0, 4096 + 128 + 7, 4096 + 256 + 7),
        ("in_proj_z", 35, 0, pd._L(0, "linear_attn.in_proj_z.weight"),
         8192, 8192 + 128 + 7, 256 + 7),
    ]
    for name, role, layer, key, off, eng, pk in cases:
        st = pd.stage_role(pack, role, layer)
        if role == 30:
            raw = (-np.exp(np.asarray(pd._native_f32(pack, key)[0], np.float32))).reshape(-1, 1)
        elif role in (31, 33):
            raw = np.asarray(pd._native_f32(pack, key)[0], np.float32).reshape(-1, st.K)
        else:
            raw = pd.pack_ref_f32(pack, key)
        got = st.as_f32()[eng]
        ok = bit_equal(got, raw[pk])
        ident = maxabs(got, raw[eng - off])
        check(f"D {name}: engine[{eng}] == pack[{pk}]", ok,
              f"identity read differs by {ident:.3g}")
    # out_proj: K block 1 <- pack block 2 (128-value blocks)
    st = pd.stage_role(pack, 36, 0)
    ref = pd.pack_ref_f32(pack, pd._L(0, "linear_attn.out_proj.weight"))
    got = st.as_f32()
    check("D out_proj K[128:256] == pack K[256:384]", bit_equal(got[:, 128:256], ref[:, 256:384]),
          f"identity read differs by {maxabs(got[:, 128:256], ref[:, 128:256]):.3g}")
    # conv1d: v channel 4096+128+7 <- pack channel 4096+256+7
    st = pd.stage_role(pack, 32, 0)
    ref = np.asarray(pd._native_f32(pack, pd._L(0, "linear_attn.conv1d.weight"))[0],
                     np.float32).reshape(8192, 4)
    got = st.as_f32()
    e, p = 4096 + 128 + 7, 4096 + 256 + 7
    check(f"D conv1d ch[{e}] == pack ch[{p}]", bit_equal(got[e], ref[p]),
          f"identity read differs by {maxabs(got[e], ref[e]):.3g}")
    # structural: the permutation is a bijection and reproduces the k-head pairing
    perm = pd.vhead_perm()
    check("D vhead_perm bijection", sorted(perm.tolist()) == list(range(32)),
          f"pos={perm.tolist()}")
    check("D vhead_perm pairing pos(h)//2 == h%16",
          all(perm[h] // 2 == h % 16 for h in range(32)))
    # the qkv map is the identity through the spec's boundary (4224 = q + k + v-head 0),
    # then a bijection over the v block that moves every 128-row head somewhere
    qp = pd.qkv_row_perm()
    moved = int(np.argmax(qp != np.arange(8192)))
    check("D qkv_row_perm: identity through 4224, bijection over 8192",
          bool((qp[:4224] == np.arange(4224)).all())
          and sorted(qp.tolist()) == list(range(8192)) and moved == 4224,
          f"first moved row={moved}")


# ---------------------------------------------------------------------------
# G: cross-check against the engine's own weights (q4idx + GGUF)
# ---------------------------------------------------------------------------
Q4IDX_DIR = ROOT / "models" / "qwen4-35b-a3b" / "UD-IQ1_S"


def q4idx():
    """((role, layer) -> (dtype, dims, file, offset), [file handles]) or (None, None)."""
    import struct
    path = Q4IDX_DIR / "qwen4.q4idx"
    if not path.exists():
        return None, None
    b = path.read_bytes()
    if b[:4] != b"Q4IX":
        return None, None
    n = struct.unpack_from("<I", b, 8)[0]
    tab = {}
    for i in range(n):
        role, layer, dt, _nd = struct.unpack_from("<IIII", b, 512 + i * 64)
        dims = struct.unpack_from("<4Q", b, 512 + i * 64 + 16)
        fid, = struct.unpack_from("<I", b, 512 + i * 64 + 48)
        off, = struct.unpack_from("<Q", b, 512 + i * 64 + 56)
        tab[(role, -1 if layer == 0xFFFFFFFF else layer)] = (dt, dims, fid, off)
    files = [open(Q4IDX_DIR / f"Qwen4-35B-A3B-UD-IQ1_S-0000{i}-of-00002.gguf", "rb")
             for i in (1, 2)]
    return tab, files


def engine_row(tab, files, role, layer, r):
    """One dequantized engine row.  The q4idx offsets are relative to each GGUF's
    tensor data, so add the same data_start the host uses (qwen4_host.py:505)."""
    import qwen4_quants as qq
    dt, dims, fid, off = tab[(role, layer)]
    K = int(dims[0])
    rb = K // qq.BLOCK_VALS[dt] * qq.BLOCK_BYTES[dt]
    base = 192 if fid else 11006560
    f = files[fid]
    f.seek(base + off + r * rb)
    return qq.dequant_rows(f.read(rb), dt, 1, K)


def engine_row_many(tab, files, role, layer, r0, nrows):
    import qwen4_quants as qq
    dt, dims, fid, off = tab[(role, layer)]
    K = int(dims[0])
    rb = K // qq.BLOCK_VALS[dt] * qq.BLOCK_BYTES[dt]
    base = 192 if fid else 11006560
    f = files[fid]
    f.seek(base + off + r0 * rb)
    return qq.dequant_rows(f.read(nrows * rb), dt, nrows, K).reshape(nrows, K)


def corr(a, b):
    a = np.asarray(a, np.float64) - np.mean(a)
    b = np.asarray(b, np.float64) - np.mean(b)
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def gate_engine_perm(pack, tab, files):
    """The declared pack row must be the *best* match among all candidates.

    For each permuted tensor this compares an engine block against every one of
    the 32 (or 8192, for conv1d) candidate pack blocks: the declared one has to
    win, and the runner-up has to be far behind.  Correlations of ~0.99 are the
    expected level -- the two checkpoints are different quantizations of the same
    weights (spec §3.2 reports the same 0.99..0.999 range).
    """
    if tab is None:
        print("SKIP G engine weights absent (no q4idx)")
        return

    def engine_block(role, layer, r0, nrows):
        return engine_row_many(tab, files, role, layer, r0, nrows).reshape(-1)

    def winner(label, er, cands, declared, kind="corr"):
        if kind == "corr":
            scores = [corr(er, c) for c in cands]
        else:                                  # nearest by L2 (tiny vectors)
            scores = [-float(np.sum((er - c) ** 2)) for c in cands]
        best = int(np.argmax(scores))
        wrong = max(v for j, v in enumerate(scores) if j != declared)
        if kind == "corr":
            ok = best == declared and scores[declared] - wrong > 0.5
        else:                                  # L2: declared must be 10x closer
            ok = best == declared and -scores[declared] * 10 < -wrong
        if kind == "corr":
            detail = f"same index={scores[declared]:.4f} runner-up={wrong:.4f} argmax={best}"
        else:
            detail = f"same index dist^2={-scores[declared]:.3g} runner-up={-wrong:.3g} argmax={best}"
        check(f"G {label}: staged entry {declared} is the unique match", ok, detail)

    # role 35 L0: qkv v block (32 heads x 128 rows) and z block
    st35 = pd.stage_role(pack, 35, 0).as_f32()
    for i in (1, 7, 16, 23, 31):
        er = engine_block(35, 0, 4096 + 128 * i, 128)
        cands = [st35[4096 + 128 * j:4096 + 128 * (j + 1)].reshape(-1) for j in range(32)]
        winner(f"role35L0 qkv v-head {i}", er, cands, i)
        er = engine_block(35, 0, 8192 + 128 * i, 128)
        cands = [st35[8192 + 128 * j:8192 + 128 * (j + 1)].reshape(-1) for j in range(32)]
        winner(f"role35L0 z head {i}", er, cands, i)

    # role 36 L0: out_proj K, 128-value blocks
    st36 = pd.stage_role(pack, 36, 0).as_f32()
    for r in (0, 1024):
        for b in (1, 5, 17, 31):
            er = engine_row(tab, files, 36, 0, r)[128 * b:128 * (b + 1)]
            cands = [st36[r, 128 * j:128 * (j + 1)] for j in range(32)]
            winner(f"role36L0 row{r} K-block {b}", er, cands, b)

    # role 31 L0: in_proj_b / in_proj_a rows (32 rows each)
    st31 = pd.stage_role(pack, 31, 0).as_f32()
    for h in (1, 7, 16, 23, 31):
        er = engine_row(tab, files, 31, 0, h)
        winner(f"role31L0 in_proj_b row {h}", er, [st31[j] for j in range(32)], h)
        er = engine_row(tab, files, 31, 0, 32 + h)
        winner(f"role31L0 in_proj_a row {h}", er, [st31[32 + j] for j in range(32)], h)

    # roles 30 / 33: 32 per-head values
    for role, key, xf in ((30, "linear_attn.A_log", lambda w: -np.exp(w)),
                          (33, "linear_attn.dt_bias", lambda w: w)):
        st = pd.stage_role(pack, role, 0).as_f32().reshape(-1)
        er = engine_row(tab, files, role, 0, 0)
        for i in (1, 16, 31):
            winner(f"role{role}L0 {key.split('.')[-1]}[{i}]",
                   np.array([er[i]]), [np.array([st[j]]) for j in range(32)],
                   i, kind="l2")
        d = float(np.abs(er - st).max())
        check(f"G role{role}L0 {key.split('.')[-1]} staged == engine", d < 1e-3,
              f"maxabs={d:.3g}")

    # role 32 L0: conv1d channels (4 taps each), 8192 candidates
    st32 = pd.stage_role(pack, 32, 0).as_f32()
    raw32 = np.asarray(pd._native_f32(
        pack, pd._L(0, "linear_attn.conv1d.weight"))[0], np.float32).reshape(8192, 4)
    for c in (4096 + 128 + 7, 4096 + 128 * 16 + 7, 4096 + 128 * 31 + 3, 4096 + 9, 7):
        er = engine_row(tab, files, 32, 0, c)
        scores = [float(np.sum((er - st32[j]) ** 2)) for j in range(8192)]
        best = int(np.argmin(scores))
        ident = float(np.sum((er - raw32[c]) ** 2))
        check(f"G role32L0 conv1d channel {c}", best == c,
              f"staged ch={c} dist^2={scores[c]:.3g} best ch={best} "
              f"identity dist^2={ident:.3g}")

    # what a wrong (identity) read of a permuted row would look like
    er = engine_block(35, 0, 4096 + 128, 128)
    raw_qkv = pd.pack_ref_f32(pack, pd._L(0, "linear_attn.in_proj_qkv.weight"))
    print(f"INFO role35L0 v-head 1: corr(engine, staged)="
          f"{corr(er, st35[4096 + 128:4096 + 256].reshape(-1)):.4f}  "
          f"corr(engine, pack identity)={corr(er, raw_qkv[4096 + 128:4096 + 256].reshape(-1)):.4f}")

    # unpermuted roles: the staged row must still track the engine's own weights
    for role, layer, key, rows in (
            (40, 3, "self_attn.q_proj.weight", (0, 4097, 8191)),
            (45, 3, "self_attn.o_proj.weight", (0, 1000)),
            (50, 3, "self_attn.indexer.index_qk_proj.weight", (0, 511)),
            (51, 3, "self_attn.indexer.index_qk_proj.weight", (0, 127)),
            (60, 1, "ple.key_proj.weight", (0, 8191)),
            (61, 1, "ple.value_proj.weight", (0, 2047))):
        st = pd.stage_role(pack, role, layer).as_f32()
        got = [corr(engine_row(tab, files, role, layer, r), st[r]) for r in rows]
        check(f"G role{role}L{layer} tracks the engine weights", min(got) > 0.95,
              f"corr min={min(got):.4f}")
    for role, key, rows in ((1, "model.language_model.embed_tokens.weight", (0, 1000, 248319)),
                            (2, "lm_head.weight", (0, 1000, 248319))):
        got = [corr(engine_row(tab, files, role, -1, r),
                    pd.decode_q8_0(pd.stage_rows(pack, key, r, 1))[0]) for r in rows]
        check(f"G role{role} tracks the engine weights", min(got) > 0.95,
              f"corr min={min(got):.4f}")


# ---------------------------------------------------------------------------
# F: coverage + engine byte lengths
# ---------------------------------------------------------------------------
def gate_coverage(pack):
    cov = pd.coverage(pack)
    check("F coverage", not cov["missing"] and not cov["unmapped"],
          f"roles={cov['roles']} 8bit={cov['n_eight']} native={cov['n_native']} "
          f"unmapped={len(cov['unmapped'])} deferred(Engram meta, S3)={len(cov['deferred'])}")
    if cov["unmapped"]:
        print("  unmapped:", cov["unmapped"][:8])
    bad = []
    qmax, smin, smax = 0, np.inf, 0.0
    for key in pack.shapes:
        if key in pack._where or key in pack.lookup or key in pack.expert_shapes:
            continue
        q, s, rows, K = pd.read_q8(pack, key)
        qmax = max(qmax, int(q.max()))
        smin, smax = min(smin, float(s.min())), max(smax, float(s.max()))
        if K % 128 or q.size != rows * K or s.size != rows * K // 128 or q.max() > 254:
            bad.append((key, rows, K))
    check("F all 426 8-bit tensors stage to rows*(K/32)*34 B", not bad,
          f"checked={cov['n_eight']} bad={len(bad)} qmax={qmax} "
          f"s_min={smin:.3g} s_max={smax:.4g}")
    # unpack.py:114-118 clamps the scale at 1e-8; with every scale above it the
    # F32 reference here is the checkpoint's decode and the clamp is a no-op.
    check("F every .s >= 1e-8 (checkpoint clamp_min is a no-op)", smin >= 1e-8,
          f"s_min={smin:.3g}")


def info_rounding(pack):
    """Not a gate: how far the checkpoint's own BF16 output sits from F32."""
    st = pd.stage_role(pack, 35, 0)
    key = pd._L(0, "linear_attn.in_proj_qkv.weight")
    w = pack.decode_8bit(key).float().numpy()[np.asarray(pd.qkv_row_perm())]
    got = st.as_f32()[:8192]
    rel = float(np.abs(got - w).max() / np.abs(w).max())
    print(f"INFO role35 L0 vs the checkpoint's bf16 decode: maxrel={rel:.3e} "
          f"(bf16 output rounding, not a staging error)")


def gate_all_layers(pack, tab=None):
    """Every role buffer of all 40 layers stages with the right geometry.

    The numerical A/B checks above cover layer 0 (GDN) and layer 3 (QSA), which is
    what S2 gates; this walks the remaining 38 layers through the same code path
    so a missing key, a wrong width or a non-bijective row map cannot hide there.
    """
    bad, n, dtypes = [], 0, {}
    for role, layer in pd.engine_tensors():
        if role in (1, 2):
            continue
        st = pd.stage_role(pack, role, layer)
        n += 1
        if st.dtype == "q8_0":
            want = st.rows * (st.K // 32) * pd.Q8_BLOCK
            if st.nbytes != want:
                bad.append((role, layer, st.nbytes, want))
        if tab is not None:
            lk = -1 if role in pd.GLOBAL_ROLES else layer
            dt, dims, _, _ = tab[(role, lk)]
            eng = (int(dims[0]), int(dims[1]))
            flat = eng[0] * eng[1] == st.K * st.rows and (st.rows == 1 or st.K == 1)
            if eng != (st.K, st.rows) and not flat:
                bad.append((role, layer, "engine dims", eng, (st.K, st.rows)))
            dtypes.setdefault(role, set()).add((dt, st.dtype))
        for part, rows, K in st.parts:
            if part.row_perm is not None:
                p = np.asarray(part.row_perm)
                if sorted(p.tolist()) != list(range(p.size)):
                    bad.append((role, layer, "row_perm not a bijection"))
    check(f"F2 {n} role buffers over 40 layers stage with Q8_0 geometry and the "
          f"engine's row count/width", not bad, f"bad={bad[:4]}")
    if dtypes:
        print("INFO (engine ggml dtype, staged dtype) per role: "
              + " ".join(f"{r}:{sorted(v)}" for r, v in sorted(dtypes.items())))


def main():
    pack = Pack()
    gpu, src = metal_device()
    print(f"pack={DEFAULT}  metal={src}")
    gate_coverage(pack)
    gate_roles(pack, gpu)
    gate_rows(pack, gpu)
    gate_provenance(pack)
    tab, files = q4idx()
    gate_all_layers(pack, tab)
    gate_engine_perm(pack, tab, files)
    info_rounding(pack)
    print(f"\n{'PASS' if not FAILS else 'FAIL'} S2 dense gate "
          f"({len(FAILS)} failure(s))")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
