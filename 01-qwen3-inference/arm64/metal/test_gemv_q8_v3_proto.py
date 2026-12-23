#!/usr/bin/env python3
"""gemv_q8_0 v3 prototypes: bit-exactness vs kernels.msl:gemv_q8_0 + GPU timing.

kernels_gemv_q8_v3_proto.msl adds (same parameter list as gemv_q8_0):
  gemv_q8_0_w8    8-byte weight loads, 16 lanes/row, 2 rows/simdgroup (8 rows/tg,
                  128 threads), 2 xor shuffles per 128-value group.
  gemv_q8_0_r2    2 rows/threadgroup (64 threads), otherwise identical arithmetic.
  gemv_q8_0_w8_r2 w8 arithmetic with 2 rows/threadgroup (32 threads).

Usage: python3 test_gemv_q8_v3_proto.py
"""
import sys
from ctypes import c_double, c_uint, c_uint64
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_kernels as tk  # noqa: E402  (reuse Metal harness + quant helpers)

REF = ("gemv_q8_0", 4, 128)          # rows_per_tg, threads (kernels.msl)
VARIANTS = [
    ("gemv_q8_0_r2", 2, 64),
    ("gemv_q8_0_w8", 8, 128),
    ("gemv_q8_0_w8_r2", 2, 32),
]


def _ceil_div(a, b):
    return (a + b - 1) // b


def _grid(rows, rpt):
    return min(_ceil_div(rows, rpt), 65535)


def _params(w_off, xq_off, y_off, k, rows, fp16):
    return [c_uint64(w_off), c_uint64(xq_off), c_uint64(y_off), c_uint(k), c_uint(rows),
            c_uint(1 if fp16 else 0)]


def _make_weights(rows, k, fp16, rng, chunk=4096):
    """Valid q8_0 weights (random int8 body + positive finite scales), chunked."""
    nb = k // 32
    sb = 2 if fp16 else 4
    stride = k + nb * sb
    raw = np.empty((rows, stride), dtype=np.uint8)
    sc_dtype = np.float16 if fp16 else np.float32
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        n = r1 - r0
        raw[r0:r1, :k] = rng.integers(-127, 128, size=(n, k), dtype=np.int32).astype(np.int8).view(np.uint8)
        sc = (rng.random((n, nb), dtype=np.float32) * 0.05 + 0.001).astype(sc_dtype)
        raw[r0:r1, k:] = sc.view(np.uint8).reshape(n, nb * sb)
    return raw.tobytes()


# ---------------------------------------------------------------------------
# Bit-exactness: variant output == gemv_q8_0 output, y padding untouched
# ---------------------------------------------------------------------------
def check_case(m_ref, m_v3, rng, rows, k, fp16, w_prefix=0, xq_prefix=0, y_prefix=0,
               ntg_force=None):
    x = rng.standard_normal(k).astype(np.float32)
    _, _, xq_bytes = tk.quantize_q8_0(x)
    w_bytes = _make_weights(rows, k, fp16, rng)
    y_total = y_prefix + rows * 4 + 16
    sentinel = np.full(y_total // 4, np.float32(12345.5), dtype=np.float32).view(np.uint8).copy()
    w_all = bytes(w_prefix) + w_bytes
    xq_all = bytes(xq_prefix) + xq_bytes

    def run_one(m, name, rpt, threads, ntg):
        wb = m.buffer(w_all)
        xqb = m.buffer(xq_all)
        yb = m.buffer(sentinel)
        m.run(name, [wb, xqb, yb],
              _params(w_prefix, xq_prefix, y_prefix, k, rows, fp16),
              (ntg, 1, 1), (threads, 1, 1))
        out = np.frombuffer(m.read(yb, y_total), dtype=np.uint8)
        pad_ok = (np.array_equal(out[:y_prefix], sentinel[:y_prefix]) and
                  np.array_equal(out[y_prefix + rows * 4:], sentinel[y_prefix + rows * 4:]))
        vals = np.frombuffer(out[y_prefix:y_prefix + rows * 4].tobytes(), dtype=np.float32).copy()
        return vals, pad_ok

    ref_ntg = _grid(rows, 4) if ntg_force is None else ntg_force
    ref, ref_pad = run_one(m_ref, "gemv_q8_0", 4, 128, ref_ntg)
    if not ref_pad:
        print(f"FAIL reference clobbered y padding rows={rows} K={k}")
        raise SystemExit(1)

    label = (f"rows={rows} K={k} {'fp16' if fp16 else 'fp32'} w_off={w_prefix} "
             f"xq_off={xq_prefix} y_off={y_prefix} ntg={ntg_force}")
    for name, rpt, threads in VARIANTS:
        ntg = _grid(rows, rpt) if ntg_force is None else ntg_force
        got, pad_ok = run_one(m_v3, name, rpt, threads, ntg)
        if not pad_ok:
            print(f"FAIL {name} clobbered y padding {label}")
            raise SystemExit(1)
        if not np.array_equal(got.view("u4"), ref.view("u4")):
            bad = np.flatnonzero(got.view("u4") != ref.view("u4"))
            print(f"FAIL {name} {label}: {bad.size} mismatches, first row {bad[0]} "
                  f"got {got[bad[0]]!r} want {ref[bad[0]]!r}")
            raise SystemExit(1)
    return True


def test_bit_exact(m_ref, m_v3, rng):
    w_prefixes = [0, 1, 2, 4, 7, 3]
    n = 0
    for k in (32, 64, 96, 128, 160, 1024):
        for fp16 in (True, False):
            for rows in range(4, 10):
                wp = w_prefixes[rows - 4]
                check_case(m_ref, m_v3, rng, rows=rows, k=k, fp16=fp16,
                           w_prefix=wp, xq_prefix=0 if wp % 8 == 0 else 4,
                           y_prefix=64 if (rows + k) % 2 == 0 else 0)
                n += 1
    # grid-stride: forced tiny grids (1 and 2 threadgroups) over all row counts
    for k in (96, 160, 1024):
        for fp16 in (True, False):
            for rows in (5, 9):
                for ntg in (1, 2):
                    check_case(m_ref, m_v3, rng, rows=rows, k=k, fp16=fp16,
                               w_prefix=3, xq_prefix=4, y_prefix=0, ntg_force=ntg)
                    n += 1
    # large-shape padding / unaligned w_off sanity
    check_case(m_ref, m_v3, rng, rows=1024, k=1024, fp16=True, w_prefix=2, xq_prefix=4,
               y_prefix=64)
    check_case(m_ref, m_v3, rng, rows=1024, k=2048, fp16=True, w_prefix=0)
    check_case(m_ref, m_v3, rng, rows=1024, k=3072, fp16=True, w_prefix=4)
    n += 3
    print(f"PASS bit-exact: {n} cases x {len(VARIANTS)} variants vs gemv_q8_0 "
          f"(K=32..1024, fp16/fp32, rows=4..9, unaligned w_off, xq_off, y_off, "
          f"grid-stride, y padding)")


# ---------------------------------------------------------------------------
# GPU timing (MTLCommandBuffer GPUStartTime/GPUEndTime, interleaved A/B pairs)
# ---------------------------------------------------------------------------
def _encode_cb(m, name, buffers, params, grid, threads, reps, commit):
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
    if commit:
        tk._send(cb, "commit", None, [])
        tk._send(cb, "waitUntilCompleted", None, [])
    return cb


def _gpu_one(m, name, buffers, params, grid, threads, reps):
    cb = _encode_cb(m, name, buffers, params, grid, threads, reps, commit=True)
    t0 = tk._send(cb, "GPUStartTime", c_double, [])
    t1 = tk._send(cb, "GPUEndTime", c_double, [])
    return (t1 - t0) / reps


def _pair_samples(m_a, name_a, b_a, p_a, grid_a, thr_a,
                  m_b, name_b, b_b, p_b, grid_b, thr_b, reps, pairs):
    m_a.run(name_a, b_a, p_a, grid_a, thr_a)
    m_b.run(name_b, b_b, p_b, grid_b, thr_b)
    _encode_cb(m_a, name_a, b_a, p_a, grid_a, thr_a, reps, commit=True)
    _encode_cb(m_b, name_b, b_b, p_b, grid_b, thr_b, reps, commit=True)
    ta, tb = [], []
    for i in range(pairs):
        if i % 2 == 0:
            ta.append(_gpu_one(m_a, name_a, b_a, p_a, grid_a, thr_a, reps))
            tb.append(_gpu_one(m_b, name_b, b_b, p_b, grid_b, thr_b, reps))
        else:
            tb.append(_gpu_one(m_b, name_b, b_b, p_b, grid_b, thr_b, reps))
            ta.append(_gpu_one(m_a, name_a, b_a, p_a, grid_a, thr_a, reps))
    return ta, tb


def bench(m_ref, m_v3, rng, shapes):
    results = []
    for rows, k in shapes:
        fp16 = True
        nb = k // 32
        row_stride = k + nb * (2 if fp16 else 4)
        w_bytes_total = rows * row_stride
        w_bytes = _make_weights(rows, k, fp16, rng)
        x = rng.standard_normal(k).astype(np.float32)
        _, _, xq_bytes = tk.quantize_q8_0(x)
        y_bytes = bytes(rows * 4)
        params = _params(0, 0, 0, k, rows, fp16)

        share = (m_ref.device == m_v3.device)
        wb = m_ref.buffer(w_bytes)
        xqb = m_ref.buffer(xq_bytes)
        yb = m_ref.buffer(y_bytes)
        wb3, xqb3, yb3 = (wb, xqb, yb) if share else (m_v3.buffer(w_bytes), m_v3.buffer(xq_bytes), m_v3.buffer(y_bytes))

        # bench-shape bit-exactness before timing
        ref_ntg = _grid(rows, 4)
        m_ref.run("gemv_q8_0", [wb, xqb, yb], params, (ref_ntg, 1, 1), (128, 1, 1))
        ref = np.frombuffer(m_ref.read(yb, rows * 4), dtype=np.float32).copy()

        reps = 10 if rows >= 100000 else 100
        pairs = 15 if rows >= 100000 else 21
        print()
        print(f"shape rows={rows} K={k} fp16, weight bytes={w_bytes_total / 1e6:.3f} MB, "
              f"reps/cb={reps}, pairs={pairs}")
        print(f"  {'kernel':<18} {'grid':>6} {'thr':>4} {'us med':>9} {'us min':>9} "
              f"{'GB/s':>8} {'vs ref':>8}")
        for name, rpt, threads in [REF] + VARIANTS:
            ntg = _grid(rows, rpt)
            m = m_ref if name == REF[0] else m_v3
            b = [wb, xqb, yb] if name == REF[0] else [wb3, xqb3, yb3]
            if name != REF[0]:
                m.run(name, b, params, (ntg, 1, 1), (threads, 1, 1))
                got = np.frombuffer(m.read(yb3, rows * 4), dtype=np.float32).copy()
                if not np.array_equal(got.view("u4"), ref.view("u4")):
                    print(f"FAIL bench-shape {name} rows={rows} K={k}")
                    raise SystemExit(1)
        # timing: ref vs each variant, interleaved A/B pairs; speedup is the
        # median of per-pair ratios (ref/variant) so host/GPU drift cancels.
        per_v = {}
        ref_pool = []
        for name, rpt, threads in VARIANTS:
            ntg = _grid(rows, rpt)
            sa, sb = _pair_samples(
                m_ref, "gemv_q8_0", [wb, xqb, yb], params, (_grid(rows, 4), 1, 1), (128, 1, 1),
                m_v3, name, [wb3, xqb3, yb3], params, (ntg, 1, 1), (threads, 1, 1),
                reps, pairs)
            sa = np.asarray(sa)
            sb = np.asarray(sb)
            ref_pool.extend(sa.tolist())
            per_v[name] = (float(np.median(sb)), float(np.min(sb)),
                           float(np.median(sa / sb)))
        base_s = float(np.median(ref_pool))
        base_min = float(np.min(ref_pool))
        print(f"  {'gemv_q8_0':<18} {_grid(rows, 4):>6} {128:>4} {base_s * 1e6:>9.1f} "
              f"{base_min * 1e6:>9.1f} {w_bytes_total / base_s / 1e9:>8.1f} {1.0:>7.2f}x")
        row_out = {"rows": rows, "K": k, "MB": w_bytes_total / 1e6,
                   "ref": (base_s, w_bytes_total / base_s / 1e9)}
        for name, rpt, threads in VARIANTS:
            ntg = _grid(rows, rpt)
            us_med, us_min, sp = per_v[name]
            print(f"  {name:<18} {ntg:>6} {threads:>4} {us_med * 1e6:>9.1f} "
                  f"{us_min * 1e6:>9.1f} {w_bytes_total / us_med / 1e9:>8.1f} {sp:>7.2f}x")
            row_out[name] = (us_med, w_bytes_total / us_med / 1e9, sp)
        results.append(row_out)
    return results


def main() -> int:
    m_ref = tk.Metal((HERE / "kernels.msl").read_text())
    m_v3 = tk.Metal((HERE / "kernels_gemv_q8_v3_proto.msl").read_text())
    rng = np.random.default_rng(20261223)
    test_bit_exact(m_ref, m_v3, rng)
    shapes = [(1024, 2048), (1024, 3072), (4096, 1024), (6144, 1024), (151936, 1024)]
    results = bench(m_ref, m_v3, rng, shapes)
    print()
    print("summary (speedup vs gemv_q8_0, GPU kernel time):")
    hdr = "  ".join(f"{n}" for n, _, _ in VARIANTS)
    print(f"  {'shape':<18} {hdr}")
    for r in results:
        cells = "  ".join(f"{r[n][2]:>8.2f}x" for n, _, _ in VARIANTS)
        shape = "%dx%d" % (r["rows"], r["K"])
        print(f"  {shape:<18} {cells}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
