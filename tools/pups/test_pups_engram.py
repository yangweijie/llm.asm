#!/usr/bin/env python3
"""S3 gate: Engram row gather (`pups_engram.py`) and `pp_ple_emb_row`.

Everything below runs here against the real pack; no unpack.py, no decoded
checkpoint, no __pycache__ (`python3 -B`).

  A  geometry: `locate()` = (r//1250028, r%1250028) at every shard boundary and
     at the last row; the 128 `.tern` files on disk are each 34,500,773 B.
  B  the 16x128 layer-1 `ple_emb` rows of a token window decode bit-equal to
     `pups_pack.decode_lookup` (bf16 patterns; our float32 is the exact
     trit*f16 product that decode_lookup rounds).  Also for a 1-token window,
     which exercises the eos cut path of the hash.
  C  LRU: touching all 128 shards keeps at most 30 mapped and
     <= 30 * 34,504,704 B resident, and a row re-read after its shard was
     evicted is identical to the value checked in B.
  D  `.tern` boundary assertions on a 34,500,773 B shard: last-row code span
     ends before the scale region, the scale region starts at the odd byte
     32,000,717 and ends at the last byte, only 1 filler trit exists and is
     never read, and the scale read is NOT the page-aligned `half*` one.
  E  Metal: `kernels_pups_ple.msl:pp_ple_emb_row` over the real shard bytes
     reproduces the CPU row float32 bit for bit, for the 16 hash rows and for a
     contiguous 16-row run through `row_base`.
  F  metadata: the pack's ngram hash constants equal the engine's q4idx values
     (skipped, reported, if the engine model is absent).

Usage: python3 -B tools/pups/test_pups_engram.py
"""
from ctypes import c_uint
import gc
import mmap
import os
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METAL = ROOT / "01-qwen3-inference" / "arm64" / "metal"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(METAL))

import pups_engram as pe  # noqa: E402
from pups_pack import Pack, DEFAULT  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def bits(a):
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def maxabs(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def lookup_key(shard):
    return ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
            f".shard_{shard}.weight")


# ---------------------------------------------------------------------------
# A: geometry
# ---------------------------------------------------------------------------
def gate_geometry(pack):
    check("A constants", (pe.ROWS, pe.WIDTH, pe.SHARDS, pe.VOCAB) ==
          (1250028, 128, 128, 160003584) and pe.CODES_BYTES == 32000717 and
          pe.SCALE_BYTES == 2500056 and pe.TERN_BYTES == 34500773 and
          pe.PAD_TRITS == 1 and pe.BUF_LEN == 34504704,
          f"vocab={pe.VOCAB} codes={pe.CODES_BYTES} scale={pe.SCALE_BYTES} "
          f"tern={pe.TERN_BYTES} pad_trits={pe.PAD_TRITS} buf_len={pe.BUF_LEN}")
    check("A lookup_shape matches pack.json", tuple(pack.lookup_shape) == (pe.ROWS, pe.WIDTH),
          f"{pack.lookup_shape}")
    check("A scale offset is odd", pe.SCALE_OFF % 2 == 1 and pe.SCALE_OFF % pe.PAGE == 2765,
          f"scale_off={pe.SCALE_OFF} %2={pe.SCALE_OFF % 2} %16384={pe.SCALE_OFF % pe.PAGE}")

    bad = [(s, pe.locate(s * pe.ROWS), pe.locate(s * pe.ROWS + pe.ROWS - 1))
           for s in range(pe.SHARDS)
           if pe.locate(s * pe.ROWS) != (s, 0) or
           pe.locate(s * pe.ROWS + pe.ROWS - 1) != (s, pe.ROWS - 1)]
    check("A locate() at all 128 shard boundaries", not bad, f"bad={bad[:2]}")
    check("A locate() last global row", pe.locate(pe.VOCAB - 1) == (127, pe.ROWS - 1),
          f"{pe.locate(pe.VOCAB - 1)}")
    for r in (-1, pe.VOCAB):
        try:
            pe.locate(r)
            ok = False
        except ValueError:
            ok = True
        check(f"A locate() rejects {r}", ok)

    sizes = {s: os.path.getsize(pe.shard_path(s)) for s in range(pe.SHARDS)}
    check("A 128 .tern files are 34,500,773 B", set(sizes.values()) == {pe.TERN_BYTES},
          f"distinct sizes={sorted(set(sizes.values()))}")


# ---------------------------------------------------------------------------
# B: 16x128 ple_emb rows vs decode_lookup
# ---------------------------------------------------------------------------
def compare_window(table, hash_, tokens, tag):
    """Decode the window's 16 rows and compare with decode_lookup, shard by shard
    (one shard's bf16 table is ~305 MiB, so it is dropped after its rows)."""
    rows = hash_.rows(tokens)
    got = table.rows(rows)
    ok, worst, nround = True, 0.0, 0
    per_shard = {}
    for i, r in enumerate(rows):
        per_shard.setdefault(r // pe.ROWS, []).append((i, r % pe.ROWS))
    for shard, items in sorted(per_shard.items()):
        ref = Pack().decode_lookup(lookup_key(shard))
        for i, row_local in items:
            want = ref[row_local]
            want_bits = want.view(torch.uint16).numpy()
            eq = bool((pe.to_bf16_bits(got[i]) == want_bits).all())
            ok = ok and eq
            worst = max(worst, maxabs(got[i], want.float().numpy()))
            nround += int((bits(got[i]) != bits(want.float().numpy())).sum())
        del ref
        gc.collect()
    check(f"B {tag}: 16x128 ple_emb == decode_lookup (bf16 bits)", ok,
          f"rows={len(rows)} shards={len(per_shard)} maxabs(f32 vs bf16)={worst:.3g} "
          f"elements rounded to bf16={nround}/{len(rows) * pe.WIDTH}")
    return rows, got


def gate_rows(table, hash_):
    tokens = [9707, 220, 13]
    rows, got = compare_window(table, hash_, tokens, "window [9707,220,13]")
    check("B window spans many shards", len({r // pe.ROWS for r in rows}) >= 8,
          f"{len({r // pe.ROWS for r in rows})} distinct shards")
    # 1-token window: no predecessor, so both ngram orders are eos-padded
    rows1, got1 = compare_window(table, hash_, [9707], "window [9707] (eos cut)")
    check("B eos-padded window differs from the 3-token one",
          not np.array_equal(got1, got), f"rows[0] {rows[0]} vs {rows1[0]}")
    check("B flat() layout is 2048 floats",
          hash_.flat(tokens, table).shape == (pe.PLE_DIM,))
    return rows, got


# ---------------------------------------------------------------------------
# C: LRU budget
# ---------------------------------------------------------------------------
def gate_lru(table, rows_b, got_b):
    probe = pe.EngramTable(hot=pe.HOT_SHARDS)
    peak = 0
    for s in range(pe.SHARDS):
        probe.row(s * pe.ROWS + 1000)        # one row from every shard
        peak = max(peak, probe.resident_shards)
    check("C hot-shard cap 30 over 128 distinct shards", peak == pe.HOT_SHARDS,
          f"peak={peak} resident={probe.resident_shards}")
    check("C resident bytes <= 30 x 34,504,704",
          probe.resident_bytes <= pe.HOT_BYTES == 30 * 34504704,
          f"{probe.resident_bytes} <= {pe.HOT_BYTES} ({pe.HOT_BYTES / 1024 ** 3:.3f} GiB)")
    check("C evictions happened", probe.evictions == pe.SHARDS - pe.HOT_SHARDS,
          f"evictions={probe.evictions} misses={probe.misses}")
    probe.close()
    check("C close() releases every mapping", probe.resident_shards == 0)
    # a row whose shard was evicted re-reads to the value checked in B
    i = int(np.argmax([r // pe.ROWS for r in rows_b]))
    r = rows_b[i]
    fresh = pe.EngramTable(hot=1)          # shard guaranteed absent
    again = fresh.row(r)
    eq = bool((pe.to_bf16_bits(again) == pe.to_bf16_bits(got_b[i])).all())
    check("C re-read after eviction is identical", eq,
          f"row={r} shard={r // pe.ROWS} resident_after={fresh.resident_shards}")
    fresh.close()
    return peak


# ---------------------------------------------------------------------------
# D: .tern codes/scale boundary assertions
# ---------------------------------------------------------------------------
def gate_boundaries():
    fh = open(pe.shard_path(37), "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    last = pe.ROWS - 1
    b0, nb, skip = pe.row_code_span(last)
    check("D last row code span stays inside the code region",
          b0 + nb <= pe.CODES_BYTES, f"bytes [{b0},{b0 + nb}) <= {pe.CODES_BYTES}")
    b00, nb0, skip0 = pe.row_code_span(0)
    check("D first row starts at byte 0 digit 0", (b00, nb0, skip0) == (0, 26, 0),
          f"{(b00, nb0, skip0)}")
    spans = {pe.row_code_span(r)[1] for r in range(0, pe.ROWS, 9973)}
    check("D row code span is 26 or 27 B", spans <= {26, 27}, f"spans={sorted(spans)}")
    check("D filler trits = 1 and never read",
          pe.CODES_BYTES * 5 - pe.ROWS * pe.WIDTH == 1 and
          pe.row_code_span(last)[2] + pe.WIDTH <= 5 * nb,
          f"pad={pe.CODES_BYTES * 5 - pe.ROWS * pe.WIDTH} skip+width={skip + pe.WIDTH}")

    sbyte = pe.CODES_BYTES + 2 * last
    check("D scale region is [32,000,717, 34,500,773)",
          sbyte + 2 == pe.TERN_BYTES and pe.SCALE_OFF + 2 * last == sbyte,
          f"last scale at {sbyte}, file {os.path.getsize(pe.shard_path(37))}")
    # row 0's scale really is the odd-byte pair
    raw0 = mm[pe.SCALE_OFF:pe.SCALE_OFF + 2]
    s0 = pe.decode_scale_bytes(raw0)
    check("D row-0 scale = f16 at the odd byte", s0 == np.frombuffer(raw0, "<f2")[0],
          f"bytes={raw0.hex()} scale={float(s0):.6g}")
    # a page-aligned half* view would read different bytes: show it
    aligned = (pe.SCALE_OFF // 2) * 2
    diff = sum(mm[pe.SCALE_OFF + 2 * r:pe.SCALE_OFF + 2 * r + 2] !=
               mm[aligned + 2 * r:aligned + 2 * r + 2] for r in range(0, 1000))
    check("D a page-aligned half* view is not the scale array",
          pe.SCALE_OFF != aligned and diff > 0,
          f"aligned={aligned} differing rows in 1000={diff}")

    # every shard's codes stay in range (max code byte <= 242 per spec)
    probe = pe.EngramTable(hot=1)
    worst = 0
    for s in range(pe.SHARDS):
        mm2 = probe.shard_mmap(s)
        worst = max(worst, max(mm2[i] for i in range(0, pe.CODES_BYTES, 4096)))
    probe.close()
    check("D codes bytes <= 242 on every shard (sample every 4 KiB)", worst <= 242,
          f"max byte={worst}")
    mm.close()
    fh.close()


# ---------------------------------------------------------------------------
# E: Metal kernel
# ---------------------------------------------------------------------------
def metal_device():
    from test_kernels import Metal
    return Metal((METAL / "kernels_pups_ple.msl").read_text())


def kernel_rows(gpu, shard_bytes, rows):
    """One dispatch per shard-local row (`row_base` = that row)."""
    buf = gpu.buffer(np.frombuffer(shard_bytes, np.uint8))
    outs = []
    for row_local in rows:
        out = np.zeros(pe.WIDTH, np.float32)
        ob = gpu.buffer(out)
        gpu.run("pp_ple_emb_row", [buf, ob],
                [c_uint(pe.SCALE_OFF), c_uint(pe.WIDTH), c_uint(row_local)],
                (1, 1, 1), (32, 1, 1))
        outs.append(np.frombuffer(gpu.read(ob, out.nbytes), np.float32))
    return np.stack(outs)


def kernel_run(gpu, shard_bytes, row_base, n):
    """One dispatch for the contiguous run [row_base, row_base+n) of a shard."""
    buf = gpu.buffer(np.frombuffer(shard_bytes, np.uint8))
    out = np.zeros(n * pe.WIDTH, np.float32)
    ob = gpu.buffer(out)
    gpu.run("pp_ple_emb_row", [buf, ob],
            [c_uint(pe.SCALE_OFF), c_uint(pe.WIDTH), c_uint(row_base)],
            (n, 1, 1), (32, 1, 1))
    return np.frombuffer(gpu.read(ob, out.nbytes), np.float32).reshape(-1, pe.WIDTH)


def gate_metal(table, hash_, rows_b, got_b):
    try:
        gpu = metal_device()
    except Exception as exc:                      # pragma: no cover
        check("E Metal kernels_pups_ple.msl compiles", False, repr(exc))
        return
    check("E Metal kernels_pups_ple.msl compiles", True, "pp_ple_emb_row")

    ok, worst = True, 0.0
    for i, r in enumerate(rows_b):
        shard, row_local = pe.locate(r)
        got = kernel_rows(gpu, bytes(table.shard_mmap(shard)), [row_local])[0]
        eq = bool((bits(got) == bits(got_b[i])).all())
        ok = ok and eq
        worst = max(worst, maxabs(got, got_b[i]))
        gpu._keep.clear()                        # newBufferWithBytes copies
    check("E kernel == CPU row (f32 bits) for the 16 hash rows", ok,
          f"maxabs={worst:.3g}")

    run = kernel_run(gpu, bytes(table.shard_mmap(0)), 100000, 16)
    want = table.rows([100000 + k for k in range(16)])
    eq = bool((bits(run) == bits(want)).all())
    check("E kernel == CPU row (f32 bits) for a contiguous 16-row run", eq,
          f"maxabs={maxabs(run, want):.3g} rows 100000..100015 of shard 0")
    # and ground that run directly in decode_lookup, not only via the CPU decoder
    ref = Pack().decode_lookup(lookup_key(0))
    ok = all(bool((pe.to_bf16_bits(run[k]) ==
                   ref[100000 + k].view(torch.uint16).numpy()).all()) for k in range(16))
    del ref
    gc.collect()
    check("E that run == decode_lookup (bf16 bits)", ok, "rows 100000..100015, shard 0")


# ---------------------------------------------------------------------------
# F: hash metadata vs the engine's q4idx
# ---------------------------------------------------------------------------
def gate_engine_meta(hash_):
    idx = ROOT / "models" / "qwen4-35b-a3b" / "UD-IQ1_S" / "qwen4.q4idx"
    if not idx.exists():
        print(f"SKIP F engine q4idx absent ({idx})")
        return
    import struct
    with idx.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    off = list(struct.unpack_from("<16Q", mm, 160))
    voc = list(struct.unpack_from("<16Q", mm, 288))
    mult = list(struct.unpack_from("<3Q", mm, 416))
    eos = struct.unpack_from("<25I", mm, 48)[24]
    check("F pack hash metadata == engine q4idx", (off, voc, mult) ==
          (hash_.offsets, hash_.vocab, hash_.mult),
          "16 offsets + 16 vocab sizes + 3 multipliers")
    check("F eos id agrees", hash_.eos == eos, f"{hash_.eos} == {eos}")


def main():
    table = pe.EngramTable()
    hash_ = pe.EngramHash.from_pack()
    gate_geometry(Pack())
    rows_b, got_b = gate_rows(table, hash_)
    gate_lru(table, rows_b, got_b)
    gate_boundaries()
    gate_metal(table, hash_, rows_b, got_b)
    gate_engine_meta(hash_)
    table.close()

    if FAILS:
        print(f"FAIL {len(FAILS)} check(s): {FAILS}")
        sys.exit(1)
    print(f"PASS S3 Engram row gather ({len(rows_b)}x{pe.WIDTH} rows, LRU<={pe.HOT_SHARDS} shards, "
          f"kernel pp_ple_emb_row)")


if __name__ == "__main__":
    main()
