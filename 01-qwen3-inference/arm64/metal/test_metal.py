#!/usr/bin/env python3
"""Check the M1 Metal hello kernel: out[i] = i * 3 + 1 for i in 0..31.

The host binary writes the 32 floats as 128 raw little-endian bytes to stdout
and its device line to stderr.
"""
import struct
import subprocess
import sys


def main() -> int:
    exe = sys.argv[1]
    proc = subprocess.run([exe], capture_output=True)
    err = proc.stderr.decode(errors="replace").strip()
    if proc.returncode != 0:
        print(f"FAIL: exit {proc.returncode}: {err}")
        return 1
    if len(proc.stdout) != 128:
        print(f"FAIL: expected 128 bytes on stdout, got {len(proc.stdout)}: {err}")
        return 1
    got = struct.unpack("<32f", proc.stdout)
    want = tuple(float(i * 3 + 1) for i in range(32))
    bad = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if g != w]
    if bad:
        print(f"FAIL: {len(bad)} mismatches, first {bad[:4]}")
        return 1
    print(f"PASS: 32/32 outputs match (o[0]={got[0]:.0f}, o[31]={got[31]:.0f}); {err}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
