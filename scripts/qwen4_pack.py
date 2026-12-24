#!/usr/bin/env python3
"""qwen4_pack.py - write the q4idx sidecar index for Qwen4-35B-A3B (qwen4exp) GGUF.

The arm64/Metal qwen4exp engine mmaps the GGUF shards in place (no repack, no
requantization: the weights stay in their GGML layouts so the experts and the
PLE table can be paged in on demand) and reads this fixed-layout binary index
to find each tensor.

Usage:
  python3 scripts/qwen4_pack.py --main models/qwen4-35b-a3b/UD-IQ1_S/…-00001-of-00002.gguf

The PLE shard (…-00002-of-0000N.gguf) and the output path (q4idx next to the
main shard) are derived by default. The MTP block (blk.40) and its nextn.*
tensors are included with layer=40 and roles 70..75 (enabled by
qwen4exp.nextn_predict_layers); the first 882 entries are unchanged.

Index layout (little-endian):
  header 512 bytes
    0   magic "Q4IX"             16  file_sizes u64[4]
    4   version = 1              48  26 x u32 model config (see CFG_FIELDS)
    8   n_tensors                152 recurrent_mask u64 (bit l: layer l is DeltaNet)
    12  n_files                  160 ple_head_offsets u64[16]
                                 288 ple_head_vocab_sizes u64[16]
                                 416 ple_layer_multipliers u64[3]
                                 440 eps f32, 444 theta f32, 448..511 zero
  tensor table: n_tensors x 64 bytes
    0   u32 role (see GLOBAL/LAYER roles below)
    4   u32 layer (0..n_layers-1, or 0xFFFFFFFF for a global tensor)
    8   u32 ggml dtype
    12  u32 ndims
    16  u64 dims[4]  (GGML order: ne0 is the row length K)
    48  u32 file     (0 = main shard, 1 = PLE shard)
    52  u32 pad
    56  u64 offset   (absolute byte offset of the tensor data in its file)

GGML dtypes: 0 F32, 1 F16, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 16 IQ2_XXS,
17 IQ2_XS, 19 IQ1_S, 20 IQ4_NL, 23 IQ4_XS, 29 IQ1_M, 30 BF16.
"""
import argparse
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_gguf_qwen3 import GGUFReader, ExportError  # noqa: E402

MAGIC = b"Q4IX"
VERSION = 2
HEADER_BYTES = 512
ENTRY_BYTES = 64
GLOBAL = 0xFFFFFFFF

GLOBAL_ROLES = {
    "token_embd.weight": 1,
    "output.weight": 2,
    "output_hc_norm.weight": 3,
    "output_hc_down.weight": 4,
    "output_hc_up.weight": 5,
}
LAYER_ROLES = {
    "ffn_gate_inp.weight": 10,
    "ffn_gate_inp_shexp.weight": 11,
    "ffn_gate_exps.weight": 12,
    "ffn_up_exps.weight": 13,
    "ffn_down_exps.weight": 14,
    "ffn_gate_shexp.weight": 15,
    "ffn_up_shexp.weight": 16,
    "ffn_down_shexp.weight": 17,
    "hc_attn_norm.weight": 20,
    "hc_attn_down_inject.weight": 21,
    "hc_attn_up.weight": 22,
    "hc_ffn_norm.weight": 23,
    "hc_ffn_down_inject.weight": 24,
    "hc_ffn_up.weight": 25,
    "ssm_a": 30,
    "ssm_beta_alpha.weight": 31,
    "ssm_conv1d.weight": 32,
    "ssm_dt.bias": 33,
    "ssm_norm.weight": 34,
    "attn_qkv_gate.weight": 35,
    "ssm_out.weight": 36,
    "attn_q.weight": 40,
    "attn_k.weight": 41,
    "attn_v.weight": 42,
    "attn_q_norm.weight": 43,
    "attn_k_norm.weight": 44,
    "attn_output.weight": 45,
    "indexer.q_proj.weight": 50,
    "indexer.k_proj.weight": 51,
    "indexer.q_norm.weight": 52,
    "indexer.k_norm.weight": 53,
    "ple_key.weight": 60,
    "ple_value.weight": 61,
    "ple_conv1d.weight": 62,
    "ple_norm_key.weight": 63,
    "ple_norm_query.weight": 64,
    "ple_norm_conv.weight": 65,
}
# MTP / nextn draft head (blk.40.nextn.*, layer=40). Roles 70..75 fit in the
# existing q4_t_layer 70-slot stride of q4exp_model.S.
NEXTN_ROLES = {
    "nextn.enorm.weight": 70,
    "nextn.hnorm.weight": 71,
    "nextn.eh_proj.weight": 72,
    "nextn.hc_head_norm.weight": 73,
    "nextn.hc_head_down.weight": 74,
    "nextn.hc_head_up.weight": 75,
}
MTP_LAYER_ROLES = {**LAYER_ROLES, **NEXTN_ROLES}
PLE_TENSOR = "per_layer_token_embd.weight"
DTYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
               16: "IQ2_XXS", 17: "IQ2_XS", 19: "IQ1_S", 20: "IQ4_NL", 23: "IQ4_XS",
               29: "IQ1_M", 30: "BF16",
               142: "PQ2_0", 143: "PTQ1_0", 144: "PQ1_0"}
# (values per block, bytes per block) for the types the engine can load
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 16: (256, 66), 17: (256, 74), 19: (256, 50), 20: (32, 18),
         23: (256, 136), 29: (256, 56), 30: (1, 2),
         # Prism / Bonsai ternary family (ggml-common.h:190-246)
         142: (128, 34), 143: (128, 28), 144: (64, 10)}


def meta(gg, key, kind=None):
    if key not in gg.metadata:
        raise ExportError(f"missing metadata {key}")
    v = gg.metadata[key]
    if kind is not None and not isinstance(v, kind):
        raise ExportError(f"{key}: unexpected type {type(v).__name__}")
    return v


def tensor_nbytes(info):
    vals, blk = BLOCK[info.ggml_type]
    n = 1
    for d in info.dims:
        n *= d
    if n % vals:
        raise ExportError(f"dims {info.dims} not a multiple of {vals} for {DTYPE_NAMES.get(info.ggml_type)}")
    return n // vals * blk


def map_tensors(main, ple, n_layers, mtp_layers=1):
    entries = []
    skipped = []
    for file_id, gg in ((0, main), (1, ple)):
        for name, info in gg.tensors.items():
            if file_id == 1:
                if name != PLE_TENSOR:
                    raise ExportError(f"unexpected tensor {name!r} in the PLE shard")
                entries.append((6, GLOBAL, info, 1))
                continue
            if name == PLE_TENSOR:
                raise ExportError("per_layer_token_embd.weight must be in the PLE shard")
            parts = name.split(".")
            if parts[0] == "blk":
                layer = int(parts[1])
                suffix = ".".join(parts[2:])
                if layer < n_layers:
                    roles = LAYER_ROLES
                elif mtp_layers and layer == n_layers:
                    roles = MTP_LAYER_ROLES  # MTP draft block + nextn.* head
                else:
                    skipped.append(name)
                    continue
                if suffix not in roles:
                    raise ExportError(f"unknown layer tensor {name!r}")
                entries.append((roles[suffix], layer, info, 0))
            elif name.startswith("nextn."):
                if name not in NEXTN_ROLES or not mtp_layers:
                    skipped.append(name)
                else:
                    entries.append((NEXTN_ROLES[name], n_layers, info, 0))
            else:
                if name not in GLOBAL_ROLES:
                    raise ExportError(f"unknown global tensor {name!r}")
                entries.append((GLOBAL_ROLES[name], GLOBAL, info, 0))
    return entries, skipped


def pack(main_path, ple_path, out_path):
    with open(main_path, "rb") as fm, open(ple_path, "rb") as fp:
        main, ple = GGUFReader(fm), GGUFReader(fp)
        a = "qwen4exp"
        if meta(main, "general.architecture", str) != a:
            raise ExportError(f"expected architecture {a!r}")
        total_layers = meta(main, f"{a}.block_count", int)
        mtp_layers = meta(main, f"{a}.nextn_predict_layers", int)
        n_layers = total_layers - mtp_layers
        recurrent = meta(main, f"{a}.attention.recurrent_layers", list)
        if len(recurrent) != total_layers:
            raise ExportError("recurrent_layers length mismatch")
        rec_mask = 0
        for i, v in enumerate(recurrent[:n_layers]):
            if v:
                rec_mask |= 1 << i
        ple_layers = meta(main, f"{a}.ple.layers", list)
        ple_off = meta(main, f"{a}.ple.head_offsets", list)
        ple_voc = meta(main, f"{a}.ple.head_vocab_sizes", list)
        ple_mult = meta(main, f"{a}.ple.layer_multipliers", list)
        cfg = [
            meta(main, f"{a}.embedding_length", int),
            meta(main, f"{a}.hyper_connection.count", int),
            n_layers,
            meta(main, f"{a}.attention.head_count", int),
            meta(main, f"{a}.attention.head_count_kv", int),
            meta(main, f"{a}.attention.key_length", int),
            meta(main, f"{a}.rope.dimension_count", int),
            meta(main, f"{a}.expert_count", int),
            meta(main, f"{a}.expert_used_count", int),
            meta(main, f"{a}.expert_feed_forward_length", int),
            meta(main, f"{a}.expert_shared_feed_forward_length", int),
            meta(main, f"{a}.ssm.state_size", int),
            meta(main, f"{a}.ssm.group_count", int),
            meta(main, f"{a}.ssm.time_step_rank", int),
            meta(main, f"{a}.ssm.conv_kernel", int),
            ple_layers[0],
            meta(main, f"{a}.ple.ngram_size", int),
            meta(main, f"{a}.ple.heads_per_ngram", int),
            meta(main, f"{a}.ple.conv_kernel", int),
            meta(main, f"{a}.embedding_length_per_layer_input", int),
            meta(main, f"{a}.attention.indexer.top_k", int),
            meta(main, f"{a}.attention.indexer.head_count", int),
            meta(main, f"{a}.attention.indexer.key_length", int),
            len(meta(main, "tokenizer.ggml.tokens", list)),   # vocab_size
            meta(main, f"{a}.ple.eos_token_id", int),
            0,                                                 # pad
        ]
        entries, skipped = map_tensors(main, ple, n_layers, mtp_layers)
        eps = meta(main, f"{a}.attention.layer_norm_rms_epsilon", float)
        theta = meta(main, f"{a}.rope.freq_base", float)

        # every tensor payload must lie inside its file
        for role, layer, info, file_id in entries:
            size = os.path.getsize(ple_path if file_id else main_path)
            gg = ple if file_id else main
            end = info.offset + tensor_nbytes(info)
            if gg.data_start + end > size:
                raise ExportError(f"tensor role {role} layer {layer} extends past end of file")

        entries.sort(key=lambda e: (e[1] == GLOBAL, e[1], e[0]))
        head = struct.pack(
            "<4sIII4Q" + "26I" + "Q16Q16Q3Qff16I",
            MAGIC, VERSION, len(entries), 2,
            os.path.getsize(main_path), os.path.getsize(ple_path), 0, 0,
            *cfg,
            rec_mask, *ple_off, *ple_voc, *ple_mult, eps, theta,
            *([0] * 16),
        )
        assert len(head) == HEADER_BYTES, len(head)

        tmp = out_path + ".tmp"
        with open(tmp, "wb") as out:
            out.write(head)
            for role, layer, info, file_id in entries:
                dims = list(info.dims) + [1] * (4 - len(info.dims))
                out.write(struct.pack("<IIII4QIIQ", role, layer, info.ggml_type,
                                      len(info.dims), *dims, file_id, 0, info.offset))
        os.replace(tmp, out_path)
    return entries, skipped, cfg, rec_mask


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True, help="first GGUF shard")
    ap.add_argument("--ple", help="PLE GGUF shard (default: derived from --main)")
    ap.add_argument("--out", help="output q4idx (default: qwen4.q4idx next to --main)")
    args = ap.parse_args()
    main_path = os.path.abspath(args.main)
    ple_path = args.ple
    if ple_path is None:
        # …-00001-of-00002.gguf -> …-00002-of-00002.gguf
        base = main_path.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
        if base == main_path:
            print("error: cannot derive the PLE shard name; pass --ple", file=sys.stderr)
            return 2
        ple_path = base
    out_path = args.out or os.path.join(os.path.dirname(main_path), "qwen4.q4idx")
    try:
        entries, skipped, cfg, rec_mask = pack(main_path, ple_path, out_path)
    except (ExportError, OSError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    names = {"dim": cfg[0], "hc": cfg[1], "layers": cfg[2], "heads": cfg[3], "kv": cfg[4],
             "head_dim": cfg[5], "rope": cfg[6], "experts": cfg[7], "top_k": cfg[8],
             "ff": cfg[9], "shexp_ff": cfg[10], "vocab": cfg[23]}
    print(f"Wrote {out_path}: {len(entries)} tensors, {bin(rec_mask).count('1')} DeltaNet layers, "
          f"{len(skipped)} tensors skipped (MTP)")
    print("  " + " ".join(f"{k}={v}" for k, v in names.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
