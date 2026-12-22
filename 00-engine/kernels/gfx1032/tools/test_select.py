#!/usr/bin/env python3
"""GPU-selection tests for kfd_init() using synthetic KFD topology trees.

Usage:
    python3 tools/test_select.py [--binary build/test_select]

The fixture tree mimics the sysfs layout under /sys/class/kfd/kfd/topology:
    <root>/<node>/gpu_id
    <root>/<node>/properties             (drm_render_minor, gfx_target_version,
                                          cwsr_size, ctl_stack_size, simd_count,
                                          simd_per_cu)
    <root>/<node>/mem_banks/0/properties (size_in_bytes)

RDNA2 contract: preferred = {100302}; compatible = {100300, 100301, 100304};
everything else (including 100303/100305/100306/100307) is unsupported.
kfd_init(edi = gpu index) picks the N-th supported GPU: preferred nodes in
ascending node order first, then compatible nodes in ascending node order.
The test binary points kfd_topo_root at the fixture root and prints
    SELECT gpu_id=<dec> gfx=<dec> minor=<dec> cus=<dec> vram=<dec> ret=<signed dec>
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
GFX1032_DIR = os.path.dirname(HERE)

SELECT_RE = re.compile(
    r"^SELECT gpu_id=(\d+) gfx=(\d+) minor=(\d+) cus=(\d+) vram=(\d+) ret=(-?\d+)$"
)
SELECT_KEYS = ("gpu_id", "gfx", "minor", "cus", "vram", "ret")

# Fixture node descriptors ----------------------------------------------------
CPU = {"gpu_id": 0}


def gpu(gpu_id, gfx, minor, simd_count, simd_per_cu, vram,
        cwsr=2097152, ctl=4096):
    return {
        "gpu_id": gpu_id,
        "gfx": gfx,
        "minor": minor,
        "simd_count": simd_count,
        "simd_per_cu": simd_per_cu,
        "cus": simd_count // simd_per_cu,
        "vram": vram,
        "cwsr": cwsr,
        "ctl": ctl,
    }


DGPU_100302 = gpu(41723, 100302, 128, 112, 4, 8589934592)   # 28 CUs, 8 GiB
IGPU_100305 = gpu(41724, 100305, 129, 32, 4, 536870912)     # 8 CUs, 512 MiB
IGPU_90012 = gpu(41725, 90012, 130, 16, 2, 268435456)       # 8 CUs, 256 MiB
DGPU_100300 = gpu(41726, 100300, 131, 256, 4, 4294967296)   # 64 CUs, 4 GiB
DGPU_100304 = gpu(41727, 100304, 132, 160, 4, 2147483648)   # 40 CUs, 2 GiB
UNSUP_100303 = gpu(41728, 100303, 133, 100, 4, 1073741824)  # 25 CUs, 1 GiB


# Fixture writer / runner -----------------------------------------------------
def write_node(root, index, node):
    nd = os.path.join(root, str(index))
    os.makedirs(nd, exist_ok=True)
    with open(os.path.join(nd, "gpu_id"), "w", encoding="ascii") as f:
        f.write(f"{node['gpu_id']}\n")
    if node is CPU:
        return
    props = (
        ("drm_render_minor", node["minor"]),
        ("gfx_target_version", node["gfx"]),
        ("cwsr_size", node["cwsr"]),
        ("ctl_stack_size", node["ctl"]),
        ("simd_count", node["simd_count"]),
        ("simd_per_cu", node["simd_per_cu"]),
    )
    with open(os.path.join(nd, "properties"), "w", encoding="ascii") as f:
        for key, value in props:
            f.write(f"{key} {value}\n")
    mb = os.path.join(nd, "mem_banks", "0")
    os.makedirs(mb, exist_ok=True)
    with open(os.path.join(mb, "properties"), "w", encoding="ascii") as f:
        f.write(f"size_in_bytes {node['vram']}\n")


def run_select(binary, nodes, index=None):
    with tempfile.TemporaryDirectory(prefix="kfd-topo-") as td:
        for i, node in enumerate(nodes):
            write_node(td, i, node)
        cmd = [binary, td + os.sep]
        if index is not None:
            cmd.append(str(index))
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise AssertionError(
            f"binary exited {r.returncode}; stdout={r.stdout!r} stderr={r.stderr!r}"
        )
    lines = [
        ln.strip()
        for ln in r.stdout.splitlines()
        if ln.strip().startswith("SELECT ")
    ]
    if len(lines) != 1:
        raise AssertionError(
            f"expected one SELECT line, got stdout={r.stdout!r} stderr={r.stderr!r}"
        )
    m = SELECT_RE.match(lines[0])
    if not m:
        raise AssertionError(f"malformed SELECT line: {lines[0]!r}")
    return {k: int(m.group(i + 1)) for i, k in enumerate(SELECT_KEYS)}


def expect_selected(res, node, label):
    ret = res["ret"]
    # Selection succeeded. kfd_init then opens /dev/kfd: CI runners have none,
    # so it stops at step 4 (ret == -4). A dev box with /dev/kfd gets further
    # (-5 render node, -19 amdgpu info ioctl, -6 ACQUIRE_VM, ...). Steps 1-3
    # mean selection itself failed, so exclude {-1, -2, -3} and require ret < 0.
    if not (ret < 0 and ret not in (-1, -2, -3)):
        raise AssertionError(
            f"{label}: expected selection success (ret < 0, not -1/-2/-3), "
            f"got ret={ret}; line={res}"
        )
    for key in ("gpu_id", "gfx", "minor", "cus", "vram"):
        if res[key] != node[key]:
            raise AssertionError(
                f"{label}: {key}={res[key]}, expected {node[key]}; line={res}"
            )


def expect_ret(res, expected, label):
    if res["ret"] != expected:
        raise AssertionError(
            f"{label}: ret={res['ret']}, expected {expected}; line={res}"
        )


# Test cases ------------------------------------------------------------------
def case_a(binary):
    res = run_select(binary, [CPU, DGPU_100302], 0)
    expect_selected(res, DGPU_100302, "a")


def case_b(binary):
    res = run_select(binary, [CPU, IGPU_100305, DGPU_100302], 0)
    expect_selected(res, DGPU_100302, "b")


def case_c(binary):
    res = run_select(binary, [CPU, IGPU_90012, DGPU_100302], 0)
    expect_selected(res, DGPU_100302, "c")


def case_d(binary):
    res = run_select(binary, [IGPU_100305], 0)
    expect_ret(res, -3, "d")
    if res["gpu_id"] != 0:
        raise AssertionError(f"d: gpu_id={res['gpu_id']}, expected 0; line={res}")


def case_e(binary):
    res = run_select(binary, [DGPU_100302], 1)
    expect_ret(res, -1, "e")


def case_f(binary):
    res = run_select(binary, [CPU], 0)
    expect_ret(res, -1, "f")


def case_g(binary):
    nodes = [CPU, DGPU_100300, DGPU_100302]
    expect_selected(run_select(binary, nodes, 0), DGPU_100302, "g index 0")
    expect_selected(run_select(binary, nodes, 1), DGPU_100300, "g index 1")


def case_h(binary):
    res = run_select(binary, [CPU, DGPU_100304], 0)
    expect_selected(res, DGPU_100304, "h")


def case_i(binary):
    res = run_select(binary, [CPU, UNSUP_100303], 0)
    expect_ret(res, -3, "i")
    if res["gpu_id"] != 0:
        raise AssertionError(f"i: gpu_id={res['gpu_id']}, expected 0; line={res}")


def case_default_index(binary):
    # argv[2] omitted -> index 0
    res = run_select(binary, [CPU, DGPU_100302])
    expect_selected(res, DGPU_100302, "default index")


def case_bad_index(binary):
    # Non-numeric argv[2] is treated as 64 -> no such GPU -> -1
    res = run_select(binary, [DGPU_100302], "abc")
    expect_ret(res, -1, "non-numeric index")


def case_out_of_range_index(binary):
    # Out-of-range argv[2] is clamped to 64 -> -1 (no wraparound)
    res = run_select(binary, [DGPU_100302], "99999999999999999999")
    expect_ret(res, -1, "out-of-range index")


CASES = [
    ("a: [CPU, dGPU 100302] index 0 -> dGPU 100302, fields match", case_a),
    ("b: [CPU, iGPU 100305, dGPU 100302] index 0 -> dGPU 100302", case_b),
    ("c: [CPU, iGPU 90012, dGPU 100302] index 0 -> dGPU 100302", case_c),
    ("d: [iGPU 100305] only -> ret == -3, gpu_id stays 0", case_d),
    ("e: single 100302 index 1 -> ret == -1", case_e),
    ("f: CPU node only -> ret == -1", case_f),
    ("g: [CPU, 100300, 100302] index 0 -> 100302, index 1 -> 100300", case_g),
    ("h: [CPU, 100304] index 0 -> 100304", case_h),
    ("i: [CPU, 100303] unsupported -> ret == -3", case_i),
    ("j: omitted index defaults to 0", case_default_index),
    ("k: non-numeric index treated as 64 -> ret == -1", case_bad_index),
    ("l: out-of-range index clamped to 64 -> ret == -1", case_out_of_range_index),
]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Test kfd_init GPU selection against synthetic KFD topology fixtures"
    )
    parser.add_argument(
        "--binary",
        default=None,
        help="path to test_select binary (default: build/test_select under the gfx1032 directory)",
    )
    args = parser.parse_args(argv)

    if args.binary is None:
        binary = os.path.join(GFX1032_DIR, "build", "test_select")
    elif os.path.isabs(args.binary):
        binary = args.binary
    else:
        cand = os.path.join(GFX1032_DIR, args.binary)
        binary = cand if os.path.exists(cand) else os.path.abspath(args.binary)
    if not os.path.isfile(binary):
        print(f"error: test_select binary not found: {binary}", file=sys.stderr)
        return 1

    failures = 0
    for name, fn in CASES:
        try:
            fn(binary)
        except Exception as exc:  # assertion or subprocess failure
            print(f"[FAIL] {name}: {exc}")
            failures += 1
        else:
            print(f"[PASS] {name}")

    total = len(CASES)
    if failures:
        print(f"{failures}/{total} test cases failed")
        return 1
    print(f"all {total} test cases passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
