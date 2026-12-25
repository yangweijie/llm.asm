#!/usr/bin/env python3
"""Extract the Qwen4-35B-A3B MTP (nextn) head into the Pack-of-Pups folder.

The pack ships no MTP tensors (`config.json` declares `mtp_num_hidden_layers: 1`
but `pack.json` has no layer-40 keys), so a speculative decode has to borrow the
head from the base model.  The local UD-IQ1_S q4idx carries it as **layer 40**:
30 tensors (roles 10-17 router/shared/experts, 20-25 HC, 40-45 attention,
50-53 indexer, 70-75 norms/eh_proj/hc_down/hc_up).

This writes, next to the pack files (nothing existing is modified):

    mtp/mtp.bin          the 30 tensors, concatenated, in role order
    mtp/mtp_index.json   role, layer, dtype, dims, offset, nbytes, sha256
    mtp/README.md        provenance + how to verify

The extracted bytes are the q4idx bytes verbatim (IQ1_S for the expert
projections, F32/BF16 for norms) -- no decoding, no requantisation.  The draft
head only decides how many tokens a verify pass accepts, so a draft head that
differs in precision from the ternary trunk costs acceptance rate, never
correctness.

Usage:
    python3 -B tools/pups/extract_mtp.py [--src DIR] [--out DIR] [--verify]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import qwen4_quants as qq  # noqa: E402

DEFAULT_SRC = ROOT / "models" / "qwen4-35b-a3b" / "UD-IQ1_S"
DEFAULT_OUT = pathlib.Path("/Volumes/data/.lmstudio/models/LoyalAI/Pack-of-Pups/mtp")
LAYER = 40
SHARDS = ("Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
          "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf")


def gguf_data_start(path):
    """Byte offset of the tensor data in a GGUF file (header + KV + infos, aligned)."""
    with open(path, "rb") as f:
        buf = f.read(64 << 20)          # header + KV + tensor infos fit easily
    magic, ver, n_tensors, n_kv = struct.unpack_from("<IIQQ", buf, 0)
    if magic != 0x46554747:
        raise ValueError(f"{path}: not a GGUF file")
    pos = 24
    align = 32
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def rd_str(p):
        n = struct.unpack_from("<Q", buf, p)[0]
        return buf[p + 8:p + 8 + n].decode("utf-8", "replace"), p + 8 + n

    for _ in range(n_kv):
        key, pos = rd_str(pos)
        vt = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if vt == 8:
            n = struct.unpack_from("<Q", buf, pos)[0]
            pos += 8
            val = buf[pos:pos + n]
            pos += n
        elif vt == 9:
            et, cnt = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            for _ in range(cnt):
                if et == 8:
                    n = struct.unpack_from("<Q", buf, pos)[0]
                    pos += 8 + n
                elif et == 9:
                    raise ValueError("nested array in GGUF metadata")
                else:
                    pos += sizes[et]
        else:
            val = buf[pos:pos + sizes[vt]]
            pos += sizes[vt]
        if key == "general.alignment":
            align = struct.unpack_from("<I", val)[0]
    for _ in range(n_tensors):
        _name, pos = rd_str(pos)
        n_dims = struct.unpack_from("<I", buf, pos)[0]
        pos += 4 + 8 * n_dims + 4 + 8
    return (pos + align - 1) // align * align


def tensor_nbytes(dtype, dims):
    """Bytes of one q4idx tensor: prod(dims) / block_vals * block_bytes."""
    numel = 1
    for d in dims:
        if d:
            numel *= d
    if dtype in (0, 1, 30):
        return numel * {0: 4, 1: 2, 30: 2}[dtype]
    if dtype not in qq.BLOCK_VALS:
        raise ValueError(f"dtype {dtype} has no block size")
    return numel // qq.BLOCK_VALS[dtype] * qq.BLOCK_BYTES[dtype]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--verify", action="store_true", help="re-read and compare (default: on)")
    args = ap.parse_args()
    src, out = pathlib.Path(args.src), pathlib.Path(args.out)

    with open(src / "qwen4.q4idx", "rb") as f:
        idx = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        nt = struct.unpack_from("<I", idx, 8)[0]
        rows = []
        for i in range(nt):
            role, layer, dtype, ndims = struct.unpack_from("<IIII", idx, 512 + i * 64)
            dims = struct.unpack_from("<4Q", idx, 512 + i * 64 + 16)
            fid, _pad, off = struct.unpack_from("<IIQ", idx, 512 + i * 64 + 48)
            if layer == LAYER:
                rows.append((role, layer, dtype, dims, fid, off))
    rows.sort()
    print(f"{len(rows)} tensors at layer {LAYER} (MTP head)")

    shards, data_start = [], []
    for name in SHARDS:
        fh = open(src / name, "rb")
        shards.append(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))
        data_start.append(gguf_data_start(src / name))
        print(f"{name}: data_start {data_start[-1]}")

    out.mkdir(parents=True, exist_ok=True)
    index = {"format": "q4idx-mtp-v1", "layer": LAYER,
             "source": "Qwen4-35B-A3B-UD-IQ1_S (q4idx layer 40)",
             "shards": list(SHARDS), "tensors": []}
    off_out = 0
    total = 0
    h_all = hashlib.sha256()
    with open(out / "mtp.bin", "wb") as bin_f:
        for role, layer, dtype, dims, fid, off in rows:
            n = tensor_nbytes(dtype, dims)
            blob = shards[fid][data_start[fid] + off:data_start[fid] + off + n]
            if len(blob) != n:
                raise IOError(f"role {role}: short read {len(blob)} != {n}")
            bin_f.write(blob)
            h_all.update(blob)
            index["tensors"].append({
                "role": role, "layer": layer, "dtype": dtype,
                "dims": list(dims), "offset": off_out, "nbytes": n,
                "source": {"shard": SHARDS[fid], "offset": off,
                           "file_offset": data_start[fid] + off},
                "sha256": hashlib.sha256(blob).hexdigest(),
            })
            off_out += n
            total += n
    index["bytes"] = total
    index["tensors_sha256"] = h_all.hexdigest()
    (out / "mtp_index.json").write_text(json.dumps(index, indent=1) + "\n")

    # verify: re-read every tensor from mtp.bin and compare with the source
    ok = True
    with open(out / "mtp.bin", "rb") as f:
        got = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for t in index["tensors"]:
            a = got[t["offset"]:t["offset"] + t["nbytes"]]
            fo = t["source"]["file_offset"]
            b = shards[0 if t["source"]["shard"] == SHARDS[0] else 1][fo:fo + t["nbytes"]]
            if a != b:
                ok = False
                print(f"MISMATCH role {t['role']}")
    print(f"wrote {out/'mtp.bin'} ({total/2**20:.1f} MiB, {len(rows)} tensors) "
          f"sha256 {index['tensors_sha256'][:16]}...")
    print("verify:", "PASS" if ok else "FAIL")

    (out / "README.md").write_text(
        "# MTP head for Pack-of-Pups\n\n"
        "The pack ships no MTP (nextn) tensors, so a speculative decode borrows the\n"
        "head from the base model `Qwen4-35B-A3B` (UD-IQ1_S, layer 40).\n\n"
        f"- `mtp.bin` — {total/2**20:.1f} MiB, {len(rows)} tensors concatenated in role order\n"
        "- `mtp_index.json` — role, layer, dtype, dims, offset, nbytes, sha256 per tensor\n\n"
        "Bytes are the q4idx bytes verbatim: IQ1_S for the expert projections,\n"
        "F32/BF16 for norms. No decoding or requantisation was applied. The draft\n"
        "head only decides how many tokens a verify pass accepts, so a precision\n"
        "difference against the ternary trunk costs acceptance rate, never correctness.\n\n"
        f"`mtp.bin` sha256: `{index['tensors_sha256']}`\n")


if __name__ == "__main__":
    main()
