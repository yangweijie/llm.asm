#!/usr/bin/env python3
"""Qwen3.5 / Ternary-Bonsai-2-4B-PTQ1_0 Hadamard rotation and tied embedding (S2).

Implements the executable contract of
``01-qwen3-inference/arm64/metal/QWEN35_BONSAI_SPEC.md`` §3 (order contract),
§2.1 (PERM_GDN before sign/FWHT), §2.3/§2.4 (tied output/embedding), §5.4 (F32):

    H[r, c] = (-1)**popcount(r & c) / sqrt(512)      # natural order, H = H^T, H*H = I
    W_f = W * D * H                                   # folded weight in the GGUF
    FWD(x, K) = H * (D * x)                           # sign FIRST, then 512-wide FWHT
    INV(e, K) = D * (H * e)                           # 512-wide FWHT FIRST, then sign

Forward feeds folded weights; inverse is only for `token_embd.weight` lookup rows
(tied_output=true, so the same rows are also the output head). The two orders are
NOT interchangeable because H and the diagonal sign D do not commute.

Sign values are read from the GGUF KV `prism.hadamard.sign_values` and split by
`prism.hadamard.sign_widths = [2560, 4096, 9216]` (width of the weight's ne0).
No qwen4 files are modified; this module is standalone (numpy only).
"""

from __future__ import annotations

import argparse
import math
import pathlib
import struct
import subprocess
import sys

import numpy as np

BLOCK = 512
SIGN_WIDTHS = (2560, 4096, 9216)
DEFAULT_GGUF = (
    "/Volumes/data/.lmstudio/models/prism-ml/Ternary-Bonsai-2-4B-gguf/"
    "Ternary-Bonsai-2-4B-PTQ1_0.gguf"
)
DEFAULT_C_REF = "/tmp/q35_fwht_ref/fwht_ref"
REF_C_SOURCE = pathlib.Path(__file__).resolve().parent / "fwht_ref.c"
GGML_ROOT = "/Volumes/data/git/c/llama.cpp-PrismML"

# GGUF scalar types (ggml/include/ggml.h)
_GTYPE_NP = {
    0: np.dtype("u1"),
    1: np.dtype("i1"),
    2: np.dtype("<u2"),
    3: np.dtype("<i2"),
    4: np.dtype("<u4"),
    5: np.dtype("<i4"),
    6: np.dtype("<f4"),
    7: np.dtype("u1"),
    10: np.dtype("<u8"),
    11: np.dtype("<i8"),
    12: np.dtype("<f8"),
}
_DTYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q8_0",
    143: "PTQ1_0",
}


# ---------------------------------------------------------------------------
# GGUF header (read-only): KV + tensor table + data_start
# ---------------------------------------------------------------------------

def read_gguf_header(path: str | pathlib.Path) -> dict:
    """Parse GGUF v3 header (KV + tensor records); no weight payload is loaded."""
    with open(path, "rb") as f:
        magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or version != 3:
            raise ValueError(f"expected GGUF v3, got {magic!r} v{version}")

        def get_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        def get_val(gtype: int):
            if gtype == 8:  # string
                return get_str()
            if gtype == 9:  # array
                etype, count = struct.unpack("<IQ", f.read(12))
                if etype == 8:
                    return [get_str() for _ in range(count)]
                dt = _GTYPE_NP.get(etype)
                if dt is None:
                    raise ValueError(f"unknown GGUF array element type {etype}")
                raw = f.read(count * dt.itemsize)
                return np.frombuffer(raw, dtype=dt).copy()
            dt = _GTYPE_NP.get(gtype)
            if dt is None:
                raise ValueError(f"unknown GGUF scalar type {gtype}")
            v = np.frombuffer(f.read(dt.itemsize), dtype=dt)[0]
            return bool(v) if gtype == 7 else v

        kv = {}
        for _ in range(kv_count):
            key = get_str()
            kv[key] = get_val(struct.unpack("<I", f.read(4))[0])

        tensors = []
        for _ in range(tensor_count):
            name = get_str()
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            dtype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({
                "name": name,
                "dims": dims,
                "dtype": int(dtype),
                "dtype_name": _DTYPE_NAMES.get(int(dtype), str(dtype)),
                "offset": int(offset),
            })
        pos = f.tell()
        file_size = f.seek(0, 2)
    return {
        "magic": magic,
        "version": version,
        "kv": kv,
        "tensors": tensors,
        "data_start": (pos + 31) & ~31,  # GGUF default 32-byte alignment
        "file_size": file_size,
    }


def split_signs(sign_values, sign_widths=SIGN_WIDTHS) -> dict[int, np.ndarray]:
    """Split the flat ±1 sign vector by weight input width (ne0)."""
    sv = np.asarray(sign_values)
    widths = tuple(int(w) for w in sign_widths)
    if sv.ndim != 1:
        raise ValueError("sign_values must be 1-D")
    if not np.all((sv == -1) | (sv == 1)):
        raise ValueError("sign_values must all be -1 or +1")
    off = 0
    signs = {}
    for w in widths:
        if w % BLOCK != 0:
            raise ValueError(f"sign width {w} is not a multiple of {BLOCK}")
        signs[w] = sv[off:off + w].astype(np.float32)
        off += w
    if off != sv.size:
        raise ValueError(f"sign_widths total {off} != len(sign_values) {sv.size}")
    return signs


def load_signs(gguf_path: str | pathlib.Path = DEFAULT_GGUF):
    """Return (signs_by_width, header) from a Bonsai PTQ1_0 GGUF."""
    hdr = read_gguf_header(gguf_path)
    kv = hdr["kv"]
    block = int(kv["prism.hadamard.block_size"])
    if block != BLOCK:
        raise ValueError(f"expected block_size {BLOCK}, got {block}")
    if str(kv["prism.hadamard.transform"]) != "normalized-sylvester-walsh-hadamard":
        raise ValueError("unexpected prism.hadamard.transform")
    widths = tuple(int(w) for w in kv["prism.hadamard.sign_widths"])
    if widths != SIGN_WIDTHS:
        raise ValueError(f"unexpected sign_widths {widths}")
    return split_signs(kv["prism.hadamard.sign_values"], widths), hdr


# ---------------------------------------------------------------------------
# 512x512 normalized Sylvester-Walsh H and in-place-style butterfly FWHT
# ---------------------------------------------------------------------------

def sylvester_h(block: int = BLOCK, dtype=np.float64) -> np.ndarray:
    """H[r, c] = (popcount(r & c) & 1 ? -1 : +1) / sqrt(block), natural order."""
    if block <= 0 or (block & (block - 1)) != 0:
        raise ValueError("block must be a power of two")
    r = np.arange(block, dtype=np.uint32)
    c = np.arange(block, dtype=np.uint32)
    bits = np.array([bin(int(a & b)).count("1") & 1 for a in r for b in c],
                    dtype=np.uint8).reshape(block, block)
    h = np.where(bits == 0, 1.0, -1.0).astype(dtype)
    return h * dtype(1.0 / math.sqrt(block))


def fwht512(x, dtype=np.float32) -> np.ndarray:
    """Normalized natural-order FWHT over the trailing 512 axis.

    Scale by 1/sqrt(512) first, then 9 butterfly stages (len = 1..256), all in
    `dtype` (F32 in production; F64 selectable for high-precision checks).
    Matches ggml/src/ggml-cpu/ops.cpp:12811-12862 and
    ggml/src/ggml-metal/kernels/misc.metal:559-606.
    """
    dt = np.dtype(dtype)
    a = np.array(x, dtype=dt, copy=True)
    if a.shape[-1] != BLOCK:
        raise ValueError(f"fwht512 expects trailing dim {BLOCK}, got {a.shape}")
    flat = a.reshape(-1, BLOCK)
    flat *= dt.type(1.0 / math.sqrt(BLOCK))
    length = 1
    while length < BLOCK:
        view = flat.reshape(-1, BLOCK // (2 * length), 2, length)
        u = view[:, :, 0, :]
        v = view[:, :, 1, :]
        s = u + v          # both sums computed before any write (views alias flat)
        d = u - v
        view[:, :, 0, :] = s
        view[:, :, 1, :] = d
        length <<= 1
    return a


def fwht_blocks(x, width: int, dtype=np.float32) -> np.ndarray:
    """Apply fwht512 to each consecutive 512-wide block of the trailing axis."""
    dt = np.dtype(dtype)
    a = np.array(x, dtype=dt, copy=True)
    if a.shape[-1] != width or width % BLOCK != 0:
        raise ValueError(f"trailing dim {a.shape[-1]} != width {width} or width % 512 != 0")
    nblk = width // BLOCK
    a = a.reshape(*a.shape[:-1], nblk, BLOCK)
    y = fwht512(a, dtype=dt)
    return y.reshape(*a.shape[:-2], width)


# ---------------------------------------------------------------------------
# Forward / inverse rotation, PERM_GDN, tied embedding
# ---------------------------------------------------------------------------

def FWD_K(x, width: int, signs: dict[int, np.ndarray], dtype=np.float32) -> np.ndarray:
    """FWD_K(v) = H * (D * v): sign first, then 512-wide FWHT blocks."""
    if width not in signs or signs[width].shape != (width,):
        raise ValueError(f"missing sign vector of width {width}")
    dt = np.dtype(dtype)
    y = np.array(x, dtype=dt, copy=True) * signs[width].astype(dt)
    return fwht_blocks(y, width, dtype=dt)


def INV_K(e, width: int, signs: dict[int, np.ndarray], dtype=np.float32) -> np.ndarray:
    """INV_K(e) = D * (H * e): 512-wide FWHT blocks first, then sign."""
    if width not in signs or signs[width].shape != (width,):
        raise ValueError(f"missing sign vector of width {width}")
    dt = np.dtype(dtype)
    y = fwht_blocks(e, width, dtype=dt)
    return y * signs[width].astype(dt)


def INV_2560(e, signs: dict[int, np.ndarray], dtype=np.float32) -> np.ndarray:
    """Tied embedding lookup: h = s_2560 ⊙ (H z), with z the dequantized row."""
    return INV_K(e, 2560, signs, dtype=dtype)


def FWD_2560(h, signs: dict[int, np.ndarray], dtype=np.float32) -> np.ndarray:
    """Tied output head: y = H (s_2560 ⊙ h), fed to token_embd.weight @ y."""
    return FWD_K(h, 2560, signs, dtype=dtype)


def PERM_GDN(u) -> np.ndarray:
    """ssm_out input head reorder for gdn_v_grouped=true (spec §3.4).

    Exactly: for hd in 0..127, grp in 0..15, rep in 0..1,
        g[hd + 128*(rep + 2*grp)] = u[hd + 128*(grp + 16*rep)]
    i.e. [hd=128, nk=16, rep=2] -> [hd=128, rep=2, nk=16] with hd fastest
    (GGML ne0 fastest). Must happen BEFORE sign and FWHT_4096.
    """
    a = np.asarray(u)
    if a.size != 4096:
        raise ValueError(f"PERM_GDN expects 4096 elements, got {a.size}")
    # C-order view (2,16,128) has index rep*2048 + grp*128 + hd;
    # transposing to (16,2,128) has index grp*256 + rep*128 + hd.
    return a.reshape(2, 16, 128).transpose(1, 0, 2).reshape(4096).copy()


def dequant_row_ptq1_0(raw: bytes, k: int) -> np.ndarray:
    """Decode one PTQ1_0 (dtype 143) row into k F32 values (spec §1.3)."""
    if k % 128 != 0 or len(raw) != (k // 128) * 28:
        raise ValueError(f"bad PTQ1_0 row: k={k}, bytes={len(raw)}")
    nblk = k // 128
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nblk, 28)
    d = b[:, 26:28].copy().view("<f2").astype(np.float32).reshape(nblk, 1)
    qs = b[:, 0:24].astype(np.uint16)
    qh = b[:, 24:26].astype(np.uint16)
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)

    def trit(vals, n):
        q = (vals * pow3[n]) & 0xFF                  # uint8 wrap, as in C
        return ((q * 3) >> 8).astype(np.float32)

    out = np.empty((nblk, 128), np.float32)
    for n in range(5):
        out[:, n * 16:(n + 1) * 16] = trit(qs[:, 0:16], n)
        out[:, 80 + n * 8:88 + n * 8] = trit(qs[:, 16:24], n)
    for n in range(4):
        out[:, 120 + n * 2:122 + n * 2] = trit(qh, n)
    return ((out - 1.0) * d).reshape(k)


class BonsaiHadamard:
    """Stateful holder of the GGUF sign table for one Bonsai PTQ1_0 model."""

    def __init__(self, gguf_path: str | pathlib.Path = DEFAULT_GGUF,
                 sign_values=None, dtype=np.float32):
        if sign_values is None:
            self.signs, self.header = load_signs(gguf_path)
        else:
            self.signs = split_signs(sign_values)
            self.header = None
        self.dtype = np.dtype(dtype)
        self.s2560 = self.signs[2560]

    def FWD(self, x, width: int) -> np.ndarray:
        return FWD_K(x, width, self.signs, dtype=self.dtype)

    def INV(self, x, width: int) -> np.ndarray:
        return INV_K(x, width, self.signs, dtype=self.dtype)

    def FWD_2560(self, h) -> np.ndarray:
        return FWD_2560(h, self.signs, dtype=self.dtype)

    def FWD_4096(self, h) -> np.ndarray:
        return FWD_K(h, 4096, self.signs, dtype=self.dtype)

    def FWD_9216(self, h) -> np.ndarray:
        return FWD_K(h, 9216, self.signs, dtype=self.dtype)

    def INV_2560(self, z) -> np.ndarray:
        return INV_2560(z, self.signs, dtype=self.dtype)

    def PERM_GDN(self, u) -> np.ndarray:
        return PERM_GDN(u)

    def embed_row(self, tok: int, gguf_path: str | pathlib.Path = DEFAULT_GGUF) -> np.ndarray:
        """Dequantize token_embd.weight[tok] to the latent row z [2560] f32."""
        hdr = self.header if (self.header is not None and gguf_path == DEFAULT_GGUF) else read_gguf_header(gguf_path)
        t = next(x for x in hdr["tensors"] if x["name"] == "token_embd.weight")
        if t["dtype"] != 143 or t["dims"][0] != 2560:
            raise ValueError("unexpected token_embd.weight dtype/shape")
        row_bytes = (2560 // 128) * 28   # 560, not necessarily 32-byte aligned
        with open(gguf_path, "rb") as f:
            f.seek(hdr["data_start"] + t["offset"] + tok * row_bytes)
            raw = f.read(row_bytes)
        return dequant_row_ptq1_0(raw, 2560)

    def embed_inverse(self, z) -> np.ndarray:
        """Lookup → primal residual: h = s ⊙ (H z)."""
        return self.INV_2560(z)

    def output_forward(self, h) -> np.ndarray:
        """Output head activation: y = H (s ⊙ h), tied with token_embd."""
        return self.FWD_2560(h)

    def tied_logits(self, h, w_f_embd=None, tok: int | None = None,
                    gguf_path: str | pathlib.Path = DEFAULT_GGUF) -> np.ndarray:
        """Full tied output projection W_f @ FWD_2560(h) (row-by-row streaming)."""
        if w_f_embd is None:
            if tok is None:
                raise ValueError("provide w_f_embd or tok")
            w_f_embd = self.embed_row(tok, gguf_path)
        return w_f_embd @ self.output_forward(h)


# ---------------------------------------------------------------------------
# Verification gate (S2)
# ---------------------------------------------------------------------------

def build_c_ref(out: str = DEFAULT_C_REF, ggml_root: str = GGML_ROOT) -> str:
    """Compile fwht_ref.c against the llama.cpp-PrismML ggml CPU backend."""
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "clang", "-O2", f"-I{ggml_root}/ggml/include", str(REF_C_SOURCE),
        f"-L{ggml_root}/build/bin", "-lggml", "-lggml-base", "-lggml-cpu",
        f"-Wl,-rpath,{ggml_root}/build/bin", "-o", str(out),
    ]
    print("C ref build: " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out


def self_test(c_ref: str = DEFAULT_C_REF, gguf: str = DEFAULT_GGUF) -> int:
    rng = np.random.default_rng(512)
    signs, hdr = load_signs(gguf)
    h = BonsaiHadamard(gguf)
    print(f"GGUF: {gguf}")
    print(f"  sign_values len={len(hdr['kv']['prism.hadamard.sign_values'])} "
          f"widths={[int(w) for w in hdr['kv']['prism.hadamard.sign_widths']]} "
          f"segments={[len(signs[w]) for w in SIGN_WIDTHS]} "
          f"all_pm1={all(bool(np.all((s == -1) | (s == 1))) for s in signs.values())}")

    # 1) FWHT vs reference C (ggml CPU backend via GGML_HINT_SRC0_IS_HADAMARD)
    nrows = 18  # largest block count (9216/512)
    x = rng.standard_normal((nrows, BLOCK)).astype(np.float32)
    y_py = fwht512(x, dtype=np.float32)
    h64 = sylvester_h(BLOCK, np.float64)
    y_mat = (x.astype(np.float64) @ h64).astype(np.float32)
    err_mat = float(np.max(np.abs(y_py - y_mat)))
    print(f"FWHT vs explicit H@x (F64 matrix): max_err={err_mat:.3e}")
    assert err_mat < 1e-5, err_mat
    if not pathlib.Path(c_ref).is_file():
        c_ref = build_c_ref(c_ref)
    fin, fout = "/tmp/q35_fwht_ref/in.f32", "/tmp/q35_fwht_ref/out.f32"
    x.tofile(fin)
    subprocess.run([c_ref, fin, fout, str(nrows)], check=True)
    y_c = np.fromfile(fout, dtype=np.float32).reshape(nrows, BLOCK)
    err_c = float(np.max(np.abs(y_py - y_c)))
    print(f"FWHT vs reference C ({c_ref}): max_err={err_c:.3e} < 1e-5")
    assert err_c < 1e-5, err_c

    # 2) H*H == I, and FWD(INV(e)) == e / INV(FWD(x)) == x
    err_hh = float(np.max(np.abs(h64 @ h64 - np.eye(BLOCK))))
    print(f"H@H - I: max_err={err_hh:.3e}")
    assert err_hh < 1e-12
    for dt in (np.float64, np.float32):
        tol = 1e-12 if dt == np.float64 else 1e-5
        for w in SIGN_WIDTHS:
            e = rng.standard_normal(w).astype(dt)
            v = rng.standard_normal(w).astype(dt)
            a = float(np.max(np.abs(FWD_K(INV_K(e, w, signs, dt), w, signs, dt) - e)))
            b = float(np.max(np.abs(INV_K(FWD_K(v, w, signs, dt), w, signs, dt) - v)))
            print(f"  dtype={dt.__name__:7s} K={w:5d} max|FWD(INV(e))-e|={a:.3e} "
                  f"max|INV(FWD(x))-x|={b:.3e}")
            assert a < tol and b < tol, (dt, w, a, b)

    # 3) W_f @ FWD(h) == W @ h, on a REAL tied embedding row (W = W_f @ H @ D)
    tok = 9419
    z = h.embed_row(tok, gguf)
    d2560 = signs[2560].astype(np.float64)
    w_f = z.astype(np.float64)                     # one row of token_embd.weight
    h2560 = np.kron(np.eye(2560 // BLOCK), h64)    # 5 blocks of H_512
    w = w_f @ h2560 @ np.diag(d2560)               # unfold W_f = W * D * H
    hv = rng.standard_normal(2560).astype(np.float64)
    lhs = float(w_f @ FWD_2560(hv, signs, np.float64))
    rhs = float(w @ hv)
    err_w_f64 = abs(lhs - rhs)
    wrong = float(w_f @ (d2560 * (h2560 @ hv)))    # D*H*h: wrong order
    print(f"W_f@FWD(h)={lhs:.9f}  W@h={rhs:.9f}  err={err_w_f64:.3e}  "
          f"wrong_order_err={abs(lhs - wrong):.3e}")
    assert err_w_f64 < 1e-13, err_w_f64
    hv32 = hv.astype(np.float32)
    err_w_f32 = abs(float(z @ FWD_2560(hv32, signs, np.float32)) - float((w @ hv32.astype(np.float64))))
    print(f"  F32 production path: err={err_w_f32:.3e}")
    assert err_w_f32 < 1e-5, err_w_f32

    # 4) PERM_GDN vs explicit elementwise loop and ggml-dim reshape/permute
    u = np.arange(4096, dtype=np.int32)
    g_loop = np.empty(4096, dtype=np.int32)
    for hd in range(128):
        for grp in range(16):
            for rep in range(2):
                g_loop[hd + 128 * (rep + 2 * grp)] = u[hd + 128 * (grp + 16 * rep)]
    g_perm = u.reshape(128, 16, 2, order="F").transpose(0, 2, 1).reshape(-1, order="F")
    g = PERM_GDN(u)
    print(f"PERM_GDN vs loop: exact_equal={np.array_equal(g, g_loop)} "
          f"vs reshape/permute: exact_equal={np.array_equal(g, g_perm)} "
          f"is_permutation={np.array_equal(np.sort(g), u)}")
    assert np.array_equal(g, g_loop) and np.array_equal(g, g_perm)

    # 5) Tied embedding forward/inverse with a real dequantized row
    emb = h.embed_inverse(z.astype(np.float32))
    y = h.output_forward(emb)
    logit = float(h.tied_logits(emb, w_f_embd=z))
    logit_ref = float(z @ z)
    print(f"tied embedding tok={tok}: |z|max={float(np.max(np.abs(z))):.6f} "
          f"|FWD_2560(embed_inverse(z))-z|max={float(np.max(np.abs(y - z))):.3e} "
          f"logit={logit:.6f} ref={logit_ref:.6f} diff={abs(logit - logit_ref):.3e}")
    assert np.max(np.abs(y - z)) < 1e-5
    assert abs(logit - logit_ref) < 1e-5
    print("S2 GATE: PASS")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="run the S2 verification gate")
    ap.add_argument("--c-ref", default=DEFAULT_C_REF, help="reference C FWHT executable")
    ap.add_argument("--gguf", default=DEFAULT_GGUF, help="Bonsai PTQ1_0 GGUF path")
    args = ap.parse_args()
    if args.self_test or len(sys.argv) == 1:
        sys.exit(self_test(args.c_ref, args.gguf))
