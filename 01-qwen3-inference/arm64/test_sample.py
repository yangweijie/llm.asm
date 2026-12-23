"""ARM64 sample_token: greedy == argmax_f32, sampling == float32 reference."""
from pathlib import Path
import ctypes
import struct
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

SHIM = r"""
#include <stdint.h>
extern uint32_t sample_token(const float *logits, uint32_t vocab,
                             uint32_t temp_bits, uint32_t top_k,
                             uint32_t top_p_bits, uint64_t *state) __asm__("sample_token");
uint32_t call_sample(const float *logits, uint32_t vocab, uint32_t temp_bits,
                     uint32_t top_k, uint32_t top_p_bits, uint64_t *state) {
    return sample_token(logits, vocab, temp_bits, top_k, top_p_bits, state);
}
"""


def f32(x):
    return np.float32(x)


def fma32(a, b, c):
    return np.float32(np.float64(a) * np.float64(b) + np.float64(c))


def fast_expf(x):
    """Mirror shared/arm64/math.S fast_expf (float32, fma steps)."""
    x = f32(x)
    lo, hi = f32(-87.3365447504000), f32(88.3762626647949)
    if x != x:
        return f32(0.0)
    keep = x >= lo
    xc = f32(min(max(x, lo), hi))
    t = f32(xc * f32(1.4426950408889634))
    n = f32(np.rint(t))
    ni = int(n)
    r = fma32(-n, f32(0.693359375), xc)
    r = fma32(-n, f32(-0.000212194440), r)
    p = f32(0.0013888889225199819)
    p = fma32(p, r, f32(0.008333333767950535))
    p = fma32(p, r, f32(0.0416666679084301))
    p = fma32(p, r, f32(0.1666666716337204))
    p = fma32(p, r, f32(0.5))
    p = fma32(p, r, f32(1.0))
    p = fma32(p, r, f32(1.0))
    scale = np.uint32((ni + 127) << 23).view(np.float32)
    res = f32(p * scale)
    return res if keep else f32(0.0)


def ref_sample(logits, temp_bits, top_k, top_p_bits, state):
    """Reference for sample_token (mirrors sample.S)."""
    logits = np.asarray(logits, dtype=np.float32)
    vocab = logits.size
    temp = np.uint32(temp_bits).view(np.float32)
    top_p = np.uint32(top_p_bits).view(np.float32)
    if temp_bits == 0:
        best, bidx = logits[0], 0
        for i in range(1, vocab):
            v = logits[i]
            if v > best:  # strict >, NaN and <= never win
                best, bidx = v, i
        return bidx, state
    cand = []  # (value, index) descending, ties lower index
    for i in range(vocab):
        v = logits[i]
        if v != v:
            continue
        if len(cand) == 64 and not (v > cand[-1][0]):
            continue
        p = 0
        while p < len(cand) and not (v > cand[p][0]):
            p += 1
        cand.insert(p, (v, i))
        if len(cand) > 64:
            cand.pop()
    n = len(cand)
    if n == 0:
        return 0, state
    m = min(n, top_k) if top_k else n
    vals = [c[0] for c in cand[:m]]
    idxs = [c[1] for c in cand[:m]]
    inv_temp = f32(f32(1.0) / temp)
    mx = vals[0]
    weights = []
    total = f32(0.0)
    for v in vals:
        w = fast_expf(f32(f32(v - mx) * inv_temp))
        weights.append(w)
        total = f32(total + w)
    if not (total > 0):
        return idxs[0], state
    if top_p >= f32(1.0):
        keep, acc = m, total
    else:
        target = f32(top_p * total)
        acc = f32(0.0)
        keep = 1
        for i in range(m):
            acc = f32(acc + weights[i])
            if acc >= target:
                keep = i + 1
                break
            keep = i + 1
    state ^= (state >> 12) & 0xFFFFFFFFFFFFFFFF
    state ^= (state << 25) & 0xFFFFFFFFFFFFFFFF
    state ^= (state >> 27) & 0xFFFFFFFFFFFFFFFF
    state &= 0xFFFFFFFFFFFFFFFF
    r = (state * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
    u = f32(f32((r >> 40) & 0xFFFFFFFF) * f32(np.uint32(0x33800000).view(np.float32)))
    tgt = f32(u * acc)
    c = f32(0.0)
    for i in range(keep):
        c = f32(c + weights[i])
        if c > tgt:
            return idxs[i], state
    return idxs[keep - 1], state


def build_lib(tmp):
    shim = tmp / "shim.c"
    shim.write_text(SHIM)
    objs = []
    asm = ["xcrun", "clang", "-arch", "arm64", "-Wa,-defsym,DARWIN=1"]
    for src, cmd in ((HERE / "sample.S", [*asm, "-I" + str(HERE)]),
                     (ROOT / "shared/arm64/math.S", asm),
                     (shim, ["xcrun", "clang", "-arch", "arm64"])):
        obj = tmp / (src.stem + ".o")
        subprocess.run([*cmd, "-c", "-o", str(obj), str(src)], check=True)
        objs.append(obj)
    lib = tmp / "libsample.dylib"
    subprocess.run(["xcrun", "clang", "-arch", "arm64", "-dynamiclib",
                    "-o", str(lib), *map(str, objs)], check=True)
    return ctypes.CDLL(str(lib))


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def main():
    rng = np.random.default_rng(1234)
    with tempfile.TemporaryDirectory() as tmp:
        lib = build_lib(Path(tmp))
        call = lib.call_sample
        call.restype = ctypes.c_uint32
        call.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                         ctypes.c_uint32, ctypes.c_uint32,
                         ctypes.POINTER(ctypes.c_uint64)]

        def run(logits, temp, top_k, top_p, state):
            buf = np.ascontiguousarray(logits, dtype=np.float32)
            st = ctypes.c_uint64(state)
            tok = call(buf.ctypes.data_as(ctypes.c_void_p), buf.size,
                       bits(temp), top_k, bits(top_p), ctypes.byref(st))
            return int(tok), int(st.value)

        cases = []
        for vocab in (64, 1000, 151936):
            cases.append(("rand%d" % vocab, (rng.standard_normal(vocab) * 3).astype(np.float32)))
        base = (rng.standard_normal(1000) * 3).astype(np.float32)
        tie = base.copy(); tie[10] = tie[500] = 7.0; cases.append(("tie", tie))
        lead_nan = base.copy(); lead_nan[0] = np.nan; cases.append(("lead_nan", lead_nan))
        mid_nan = base.copy(); mid_nan[3] = np.nan; mid_nan[999] = np.nan; cases.append(("mid_nan", mid_nan))
        allnan = np.full(64, np.nan, dtype=np.float32); cases.append(("all_nan", allnan))
        equal = np.ones(256, dtype=np.float32); cases.append(("equal", equal))
        extreme = np.zeros(64, dtype=np.float32); extreme[7] = 1000.0; extreme[9] = -1000.0
        cases.append(("extreme", extreme))

        params = [(0.0, 0, 1.0), (0.7, 0, 1.0), (1.0, 0, 1.0), (0.7, 5, 1.0),
                  (0.7, 1, 1.0), (1.0, 0, 0.9), (1.0, 0, 0.5), (0.3, 40, 0.95),
                  (1e-6, 0, 1.0)]
        total = 0
        for name, logits in cases:
            for temp, top_k, top_p in params:
                state = 0x9E3779B97F4A7C15
                for step in range(3):
                    want, want_state = ref_sample(logits, bits(temp), top_k, bits(top_p), state)
                    got, got_state = run(logits, temp, top_k, top_p, state)
                    total += 1
                    if (got, got_state) != (want, want_state):
                        print(f"FAIL {name} temp={temp} top_k={top_k} top_p={top_p} "
                              f"step={step}: got {got} want {want}")
                        raise SystemExit(1)
                    state = got_state
                if temp == 0.0:
                    # greedy must equal the argmax reference exactly
                    want, _ = ref_sample(logits, 0, top_k, bits(top_p), 1)
                    got, _ = run(logits, 0.0, top_k, top_p, 1)
                    assert got == want
        print(f"PASS sample_token: {total} sampling draws match the float32 reference")
        # determinism and spread checks
        lg = (rng.standard_normal(1000)).astype(np.float32)
        a, s1 = run(lg, 1.0, 0, 1.0, 42)
        b, s2 = run(lg, 1.0, 0, 1.0, 42)
        assert (a, s1) == (b, s2), "determinism"
        seen = {run(lg, 1.0, 0, 1.0, seed)[0] for seed in range(1, 40)}
        assert len(seen) > 5, ("spread", seen)
        print("PASS sample_token: deterministic per seed and spreads over tokens")


if __name__ == "__main__":
    main()
