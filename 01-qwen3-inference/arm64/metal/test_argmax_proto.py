#!/usr/bin/env python3
"""argmax_f32_v2 prototype: hierarchical parallel reduction vs argmax_f32.

Compiles kernels_argmax_proto.msl (argmax_f32_v2) and kernels.msl (argmax_f32)
through the ctypes Metal harness in test_kernels.py.

1. Bit-exactness: aux_buf[0] raw 4 bytes of argmax_f32_v2 must equal those of
   argmax_f32 for every case (n=1/2/32/128/1000/1024/1025/151936, ties, NaN at
   head/tail/middle, all NaN, all equal, all -inf, nonzero x_off).
2. Throughput: GPU kernel time from MTLCommandBuffer GPUStartTime/GPUEndTime,
   100 back-to-back dispatches inside one command buffer, baseline and v2
   interleaved in alternating pairs, median reported (n=151936).

Usage: python3 test_argmax_proto.py
"""
import sys
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness)

MSL_REF = HERE / "kernels.msl"
MSL_V2 = HERE / "kernels_argmax_proto.msl"
NAN = np.float32(np.nan)
NINF = np.float32(-np.inf)


def _run_argmax(m, name, x_buf, aux_buf, n, x_off=0):
    m.run(name, [x_buf, aux_buf],
          [c_uint64(x_off), c_uint(n)], (1, 1, 1), (1024, 1, 1))


def _cpu_argmax(x):
    """Reference matching kernels.msl argmax_f32 (strict >, NaN skipped)."""
    best = np.float32(x[0])
    idx = 0
    for i in range(1, len(x)):
        v = np.float32(x[i])
        if v > best:
            best = v
            idx = i
    return idx


def check_case(m_ref, m_v2, label, x, x_off=0):
    n = x.size
    if x_off:
        payload = bytes(x_off) + x.tobytes()
    else:
        payload = x.tobytes()
    ref_bits = None
    v2_bits = None
    for m, name in ((m_ref, "argmax_f32"), (m_v2, "argmax_f32_v2")):
        xb = m.buffer(payload)
        ab = m.buffer(bytes(8192))
        _run_argmax(m, name, xb, ab, n, x_off)
        bits = m.read(ab, 4)
        if name == "argmax_f32":
            ref_bits = bits
        else:
            v2_bits = bits
    ref_i = int(np.frombuffer(ref_bits, dtype=np.float32)[0])
    v2_i = int(np.frombuffer(v2_bits, dtype=np.float32)[0])
    if ref_bits != v2_bits:
        print(f"FAIL argmax_f32_v2 {label} n={n}: got index {v2_i} ({v2_bits.hex()}) "
              f"want {ref_i} ({ref_bits.hex()})")
        raise SystemExit(1)
    want_cpu = _cpu_argmax(x) if x.size <= 200000 else None
    if want_cpu is not None and ref_i != want_cpu:
        print(f"FAIL reference {label} n={n}: ref {ref_i} != CPU {want_cpu}")
        raise SystemExit(1)
    print(f"PASS argmax_f32_v2 bit-exact {label} (n={n}, idx={v2_i})")


def test_bit_exact(m_ref, m_v2, rng):
    def rnd(n, scale=3.0):
        return (rng.standard_normal(n) * scale).astype(np.float32)

    cases = []
    for n in (1, 2, 32, 128, 1000, 1024, 1025, 151936):
        cases.append((f"random", rnd(n)))
    # ties: equal max in several threads / simdgroups / last element
    x = rnd(151936)
    for p in (7, 1024 * 3 + 5, 1024 * 17 + 9, 151935):
        x[p] = np.float32(7.0)
    cases.append(("tie n=151936 max@7/3077/17417/151935", x))
    x = rnd(1024)
    x[500] = x[900] = np.float32(4.0)
    cases.append(("tie n=1024 max@500/900", x))
    x = rnd(1025)
    x[0] = x[1024] = np.float32(4.0)
    cases.append(("tie n=1025 max@0/1024", x))
    # NaN placements
    x = rnd(1000); x[0] = NAN
    cases.append(("leading NaN", x))
    x = rnd(1000); x[999] = NAN; x[500] = np.float32(9.0)
    cases.append(("trailing NaN", x))
    x = rnd(1000); x[500] = NAN
    cases.append(("middle NaN", x))
    x = rnd(1024); x[32] = NAN          # NaN at simdgroup-1 lane 0
    cases.append(("NaN at tid 32", x))
    x = rnd(151936); x[1024] = NAN      # NaN in thread 0's own stride
    cases.append(("NaN in thread 0 stride", x))
    x = rnd(1025); x[1024] = NAN
    cases.append(("NaN at n=1025 tail", x))
    x = rnd(1025); x[0] = NAN
    cases.append(("leading NaN n=1025", x))
    x = np.full(151936, NAN, dtype=np.float32)
    cases.append(("all NaN", x))
    x = np.full(1000, NAN, dtype=np.float32)
    cases.append(("all NaN n=1000", x))
    x = np.full(1, NAN, dtype=np.float32)
    cases.append(("single NaN", x))
    # all equal / all -inf
    x = np.ones(1000, dtype=np.float32)
    cases.append(("all equal n=1000", x))
    x = np.ones(1024, dtype=np.float32)
    cases.append(("all equal n=1024", x))
    x = np.full(151936, NINF, dtype=np.float32)
    cases.append(("all -inf n=151936", x))
    x = np.full(1000, NINF, dtype=np.float32)
    cases.append(("all -inf n=1000", x))
    # nonzero x_off (4-byte aligned)
    x = rnd(1000)
    cases.append(("x_off=16", x, 16))
    x = rnd(1024); x[0] = NAN
    cases.append(("x_off=4 leading NaN", x, 4))

    for c in cases:
        label, x = c[0], c[1]
        x_off = c[2] if len(c) > 2 else 0
        check_case(m_ref, m_v2, label, x, x_off)
    print(f"PASS all {len(cases)} argmax_f32_v2 bit-exact cases")


# ---------------------------------------------------------------------------
# Throughput: GPU kernel time via MTLCommandBuffer GPUStartTime/GPUEndTime
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, params, grid, threads, reps):
    """Encode `reps` back-to-back dispatches into ONE command buffer."""
    cb = tk._send(m.queue, "commandBuffer", tk.c_void_p, [])
    pso = m._pipeline(name)
    for _ in range(reps):
        enc = tk._send(cb, "computeCommandEncoder", tk.c_void_p, [])
        tk._send(enc, "setComputePipelineState:", None, [tk.c_void_p], pso)
        for index, buf in enumerate(buffers):
            tk._send(enc, "setBuffer:offset:atIndex:", None,
                     [tk.c_void_p, tk.c_uint64, tk.c_uint64], buf, 0, index)
        base = len(buffers)
        for j, value in enumerate(params):
            tk._send(enc, "setBytes:length:atIndex:", None,
                     [tk.c_void_p, tk.c_uint64, tk.c_uint64],
                     tk.cast(tk.byref(value), tk.c_void_p), tk.sizeof(value), base + j)
        tk._send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None,
                 [tk.MTLSize, tk.MTLSize], tk.MTLSize(*grid), tk.MTLSize(*threads))
        tk._send(enc, "memoryBarrierWithScope:", None, [tk.c_uint], 1)
        tk._send(enc, "endEncoding", None, [])
    tk._send(cb, "commit", None, [])
    tk._send(cb, "waitUntilCompleted", None, [])
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def bench(m_ref, m_v2, rng, n=151936, reps=100, pairs=31):
    x = (rng.standard_normal(n) * 3).astype(np.float32)
    params = [c_uint64(0), c_uint(n)]
    grid, threads = (1, 1, 1), (1024, 1, 1)

    xb_r = m_ref.buffer(x); ab_r = m_ref.buffer(bytes(8192))
    xb_v = m_v2.buffer(x); ab_v = m_v2.buffer(bytes(8192))

    # sanity: bit-exact at the benchmark shape too
    _run_argmax(m_ref, "argmax_f32", xb_r, ab_r, n)
    _run_argmax(m_v2, "argmax_f32_v2", xb_v, ab_v, n)
    ref_bits = m_ref.read(ab_r, 4)
    v2_bits = m_v2.read(ab_v, 4)
    if ref_bits != v2_bits:
        print(f"FAIL bench-shape bit-exact n={n}: got {v2_bits.hex()} want {ref_bits.hex()}")
        raise SystemExit(1)

    bufs_r = [xb_r, ab_r]
    bufs_v = [xb_v, ab_v]
    # warm up (build pipelines, prime caches)
    _encode_cb(m_ref, "argmax_f32", bufs_r, params, grid, threads, reps)
    _encode_cb(m_v2, "argmax_f32_v2", bufs_v, params, grid, threads, reps)

    s_ref, s_v2 = [], []
    for i in range(pairs):
        if i % 2 == 0:
            s_ref.append(_encode_cb(m_ref, "argmax_f32", bufs_r, params, grid, threads, reps))
            s_v2.append(_encode_cb(m_v2, "argmax_f32_v2", bufs_v, params, grid, threads, reps))
        else:
            s_v2.append(_encode_cb(m_v2, "argmax_f32_v2", bufs_v, params, grid, threads, reps))
            s_ref.append(_encode_cb(m_ref, "argmax_f32", bufs_r, params, grid, threads, reps))

    med_ref = float(np.median(s_ref))
    med_v2 = float(np.median(s_v2))
    ratio = float(np.median([a / b for a, b in zip(s_v2, s_ref)]))
    print(f"argmax n={n} reps={reps}/cb pairs={pairs} (GPUStartTime/GPUEndTime, median):")
    print(f"  argmax_f32    : {med_ref * 1e6:8.2f} us  "
          f"(min {min(s_ref) * 1e6:.2f} max {max(s_ref) * 1e6:.2f} us)")
    print(f"  argmax_f32_v2 : {med_v2 * 1e6:8.2f} us  "
          f"(min {min(s_v2) * 1e6:.2f} max {max(s_v2) * 1e6:.2f} us)")
    print(f"  v2 vs base    : median-of-ratios {ratio:.3f}x, ratio-of-medians "
          f"{med_ref / med_v2:.3f}x ({'v2 faster' if med_v2 < med_ref else 'base faster'})")
    return med_ref * 1e6, med_v2 * 1e6


def main() -> int:
    m_ref = tk.Metal(MSL_REF.read_text())
    m_v2 = tk.Metal(MSL_V2.read_text())
    rng = np.random.default_rng(20261223)

    test_bit_exact(m_ref, m_v2, rng)

    print("\nGPU kernel time:")
    bench(m_ref, m_v2, rng, n=151936)
    return 0


if __name__ == "__main__":
    sys.exit(main())
