#!/usr/bin/env python3
"""M11 oracle: Metal vs the hand-written ARM64 assembly forward pass.

`VERIFICATION.md` C3 compares Metal against the numpy reference, which is a
different implementation but shares the same reading of the spec. The repo also
ships `q4exp_model.S`, an independent ARM64 assembly implementation of the same
forward pass over the same `q4idx` weights. Agreement between Metal and that
assembly is a much stronger statement: two completely different code paths,
different arithmetic, different memory layout, same tokens.

The two sides run in separate processes on purpose: this is a 16 GB machine and
holding two model hosts (plus the numpy reference) in one process thrashes the
page cache.

Usage:
  python3 oracle_three_way.py [N]        # greedy ids from both, compared
  python3 oracle_three_way.py --side asm [N]     # one side only (used internally)
  python3 oracle_three_way.py --side metal [N]
"""
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ASM_DIR = ROOT / "01-qwen3-inference" / "arm64"


def asm_greedy(n):
    """Greedy decode through q4exp_model.S (independent ARM64 assembly path)."""
    import ctypes
    import tempfile

    import numpy as np

    sys.path.insert(0, str(ASM_DIR))
    from test_q4exp_model import Lib, mmap_file

    # the assembly sources use paths relative to the arm64 directory
    cwd = os.getcwd()
    os.chdir(ASM_DIR)

    base = ROOT / "models" / "qwen4-35b-a3b" / "UD-IQ1_S"
    idx, _ = mmap_file(str(base / "qwen4.q4idx"))
    f0, _ = mmap_file(str(base / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"))
    f1, _ = mmap_file(str(base / "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"))
    idx_addr = np.frombuffer(idx, dtype=np.uint8).ctypes.data
    f0_addr = np.frombuffer(f0, dtype=np.uint8).ctypes.data
    f1_addr = np.frombuffer(f1, dtype=np.uint8).ctypes.data
    with tempfile.TemporaryDirectory(prefix="q4oracle-") as tmp:
        lib = Lib(pathlib.Path(tmp))
        assert lib.lib.t_init(idx_addr, f0_addr, f1_addr) == 0, "q4_init failed"
        logits = np.zeros(248320, np.float32)
        ids, tok, pos = [], 9707, 0
        for _ in range(n):
            assert lib.lib.t_forward(tok, pos, logits.ctypes.data) == 0, "q4_forward failed"
            tok = int(logits.argmax())
            ids.append(tok)
            pos += 1
    os.chdir(cwd)
    return ids


def metal_greedy(n):
    sys.path.insert(0, str(HERE))
    from qwen4_host import Qwen4Metal

    h = Qwen4Metal()
    ids, _ = h.generate([9707], n)
    return [int(t) for t in ids]


def main():
    argv = sys.argv[1:]
    side = None
    if "--side" in argv:
        i = argv.index("--side")
        side = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    n = int(argv[0]) if argv else 16
    if side is not None:
        print(json.dumps({"side": side, "ids": (asm_greedy if side == "asm" else metal_greedy)(n)}))
        return 0

    out = {}
    for side in ("asm", "metal"):
        p = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--side", side, str(n)],
                           capture_output=True, text=True, cwd=HERE)
        if p.returncode != 0:
            print(f"FAIL {side}: {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else p.returncode}")
            return 1
        out[side] = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith("{")][-1])["ids"]
        print(json.dumps({"mode": "three_way", "side": side, "tokens": len(out[side])}), flush=True)

    ok = out["asm"] == out["metal"]
    print(json.dumps({"mode": "three_way_result", "ok": ok, "tokens": n,
                      "asm": out["asm"], "metal": out["metal"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
