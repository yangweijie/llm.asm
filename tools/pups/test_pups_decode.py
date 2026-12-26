#!/usr/bin/env python3
"""Bit-exact gate: our packed reader vs unpack.py's Pack.tensor(), no 112 GB output."""
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pups_pack import Pack, DEFAULT  # noqa: E402

spec = importlib.util.spec_from_file_location("unpack", DEFAULT / "unpack.py")
unpack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unpack)


def bits(t):
    return t.view(torch.uint16) if t.dtype == torch.bfloat16 else t


def main():
    ours, ref = Pack(), unpack.Pack(DEFAULT)

    # 1. 8-bit path: small projection (2048 x 512) and lm_head rows 0..1024
    k = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
    a, b = ours.tensor(k), ref.tensor(k)
    print(f"8bit {k.split('.')[-3]}: shape={tuple(a.shape)} maxabs={float((a.float()-b.float()).abs().max())} bits_equal={bool((bits(a)==bits(b)).all())}")
    assert (bits(a) == bits(b)).all()

    # 2. lookup path: one Engram shard
    k = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    a, b = ours.tensor(k), ref.tensor(k)
    print(f"lookup shard_0: shape={tuple(a.shape)} maxabs={float((a.float()-b.float()).abs().max())} bits_equal={bool((bits(a)==bits(b)).all())}")
    assert (bits(a) == bits(b)).all()

    # 3. expert path: one expert (rows 0..2048) of layer 0 down_proj, reference from
    #    unpack.py's own primitives applied to the same shards (sliced, memory-lean)
    key = "model.language_model.layers.0.mlp.experts.down_proj"
    n = ref.meta["expert_shapes"][key][-1]
    rows = 2048
    got = ours.tensor(key, 0, rows)
    parts = list(zip(ref.where[key + ".trits"], ref.where[key + ".ratio"]))
    o_part, _ = parts[0][0].get_tensor(key + ".shape").tolist()
    at = 0
    want = torch.empty((rows, n), dtype=torch.bfloat16)
    for (pt, pe) in parts:
        o, nn = pt.get_tensor(key + ".shape").tolist()
        trits = ref.ternary(pt.get_tensor(key + ".trits").to("cpu"), o * nn).view(-1, 4)
        scale = pt.get_tensor(key + ".scale").to("cpu").float().reshape(-1, 1)
        codes = pe.get_tensor(key + ".ratio").to("cpu").reshape(-1)
        codes = torch.stack([(codes >> (2 * i)) & 3 for i in range(4)], -1).flatten().long()
        used = (trits != 0).sum(1, dtype=torch.int32).float().clamp_min_(1).sqrt()
        steps = (1 + ref.levels[codes] / used).clamp_(0.125, 2.0)
        lo, hi = max(0 - at, 0), min(rows - at, o)
        if lo < hi:
            t = trits[lo * nn // 4:hi * nn // 4]
            w = t.float() * (scale * steps.view(-1, 64))[lo * nn // 256:hi * nn // 256].reshape(-1, 1)
            w = (w.view(-1, nn) * ref.signs[nn]).view(-1, 512) @ ref.rotation
            want[at + lo:at + hi] = w.view(-1, nn).bfloat16()
        at += o
    eq = bool((bits(got) == bits(want)).all())
    print(f"expert down_proj rows0..{rows}: maxabs={float((got.float()-want.float()).abs().max())} bits_equal={eq}")
    assert eq

    print("PASS packed decode bit-exact (8bit / lookup / expert)")


if __name__ == "__main__":
    main()

# extra coverage appended by the S1 gate
def extra():
    import numpy as np
    ours, ref = Pack(), unpack.Pack(DEFAULT)

    # gate_up_proj: the other expert width (n=2048 -> signs[2048])
    key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    got = ours.tensor(key, 0, 1024)
    full = ref.tensor(key).view(-1, 2048)
    eq = bool((bits(got) == bits(full[:1024])).all())
    print(f"expert gate_up_proj rows0..1024: bits_equal={eq}")
    assert eq

    # a row range inside part 2 (rows 200000..200064)
    key = "model.language_model.layers.0.mlp.experts.down_proj"
    got = ours.tensor(key, 200000, 64)
    full = ref.tensor(key).view(-1, 512)
    eq = bool((bits(got) == bits(full[200000:200064])).all())
    print(f"expert down_proj rows200000..200064: bits_equal={eq}")
    assert eq

    # native BF16 tensor passes through unchanged
    key = "model.language_model.layers.0.linear_attn.conv1d.weight"
    a, b = ours.tensor(key), ref.tensor(key)
    eq = bool((bits(a) == bits(b)).all())
    print(f"native conv1d: shape={tuple(a.shape)} bits_equal={eq}")
    assert eq


extra()
print("PASS extra coverage (gate_up / part-2 rows / native)")
