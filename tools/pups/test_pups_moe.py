#!/usr/bin/env python3
"""S4 gate: Pack-of-Pups ternary experts on Metal (PUPS_PACKED_SPEC.md ⑥ S4).

Deliverable under test: `kernels_pups_moe.msl` -- `pp_moe_gu8` / `pp_moe_down8`
consume the trits / ratio / scale of the four packed parts for the top-8 routed
experts and leave the per-row Hadamard on the activation side
(`q35_fwht_sign(inverse=1, perm=0)`), so no weight row is ever rotated.

Checks, all run here (no unpack.py, no decoded checkpoint written):

  1  one expert, one row: `pp_moe_down8` / `pp_moe_gu8` for each selected expert
     vs the pack's own float32 decode dotted with x.
  2  every row of one expert (down 2048, gate_up 1024) and the whole top-8 MoE
     (gate_up -> silu*up -> per-expert FWHT -> down -> weighted combine) vs the
     float32 reference: relative error <= 1e-6.
  3  activation equivalence |W x - w_pre (signs * H512 x / sqrt(512))| ~ 1e-6,
     the wrong FWHT order (inverse=0) is shown to differ, and the Metal FWHT
     output equals the numpy one.
  4  routing: `q4_moe_route` (kernels_qwen4.msl:1168) ids/weights vs numpy
     stable softmax + top-8.
  5  performance: `pp_moe_*` vs `pups_expert_dot` (kernels_pups.msl:8) on the
     same rows and the same bytes, plus the engine shape (one launch per routed
     expert -> one launch for all 8).

The float32 reference is `decode_expert_rows`' math with the final bf16 cast
removed (`decode_rows_f32`); check 2 also proves that bf16 of that reference is
bit-equal to `pups_pack.decode_expert_rows`, so the only difference from the
materialised bf16 tensor is the weight quantisation itself, which is measured
and reported but not gated (the packed path deliberately stays float32; the
spec's own gate, PUPS_PACKED_SPEC.md:317, uses the unrounded W).

Usage: python3 -B tools/pups/test_pups_moe.py [--reps N]   (N = A/B pairs, default 25)
"""
from ctypes import byref, c_double, c_uint, c_uint64, c_void_p, cast, sizeof
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METAL = ROOT / "01-qwen3-inference" / "arm64" / "metal"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(METAL))

from pups_pack import Pack  # noqa: E402

FAILS = []
SEL8 = [0, 64, 128, 192, 3, 67, 131, 195]          # two experts per packed part
W8 = [0.20, 0.16, 0.13, 0.11, 0.10, 0.10, 0.11, 0.09]
KD = "model.language_model.layers.0.mlp.experts.down_proj"
KG = "model.language_model.layers.0.mlp.experts.gate_up_proj"


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def relerr(got, want):
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


# ---------------------------------------------------------------------------
# Metal source: our file + the engine kernels it wires to, extracted verbatim
# ---------------------------------------------------------------------------
def _def(text, start):
    i = text.index(start)
    j = text.index("\n}\n", i) + 3
    return text[i:j]


def moe_source():
    moe = (METAL / "kernels_pups_moe.msl").read_text()
    k35 = (METAL / "kernels_qwen35.msl").read_text()
    k4 = (METAL / "kernels_qwen4.msl").read_text()
    old = (METAL / "kernels_pups.msl").read_text()
    parts = [
        _def(k35, "kernel void q35_fwht_sign("),          # activation-side FWHT
        _def(k4, "static inline float q4_fast_expf("),     # route / silu
        _def(k4, "static inline float q4_sigmoid("),
        _def(k4, "kernel void q4_silu_mul("),
        _def(k4, "kernel void q4_moe_route("),            # routing stays the engine's
        _def(k4, "kernel void q4_moe_combine8("),
        _def(old, "kernel void pups_expert_dot("),        # the kernel being replaced
    ]
    return ("#include <metal_stdlib>\nusing namespace metal;\n"
            "#pragma clang fp contract(off)\n" + "\n".join(parts) + "\n" + moe)


# ---------------------------------------------------------------------------
# float32 references
# ---------------------------------------------------------------------------
def decode_rows_f32(pack, key, row0=0, nrows=None, rotate=True):
    """`pups_pack.decode_expert_rows` in float32: no bf16 cast on the result.

    rotate=False returns w0 = trit*scale*step, i.e. the vector the kernel
    actually decodes (pups_pack.py:138 stops one line earlier, before the
    `* signs` and the 512-block Hadamard).  The identity is
    (w0 * signs) @ R = W  and  W x = w0 . (signs * (R x)), so w0 pairs with the
    rotated activation -- the signs belong to x_rot only (verified below:
    putting them in both places is off by 1e-1, not 1e-6).
    """
    import torch
    shape = pack.expert_shapes[key]
    o_total, n = int(np.prod(shape[:-1])), shape[-1]
    nrows = o_total - row0 if nrows is None else min(nrows, o_total - row0)
    out = torch.empty((nrows, n), dtype=torch.float32)
    at_total = 0
    for i, ((mm_t, off_t, _, _), (mm_r, off_r, _, _)) in enumerate(zip(
            pack.raw(key + ".trits"), pack.raw(key + ".ratio"))):
        o, nn = pack.read(key + ".shape").tolist()
        assert nn == n
        trits_all = pack.ternary(torch.from_numpy(
            np.frombuffer(mm_t, np.uint8, (o * n + 4) // 5, offset=off_t).copy()), o * n).view(-1, 4)
        scale = pack.read(key + ".scale", index=i).float().reshape(-1, 1)
        codes = torch.from_numpy(np.frombuffer(mm_r, np.uint8, o * n // 16, offset=off_r).copy())
        codes = torch.stack([(codes >> (2 * i)) & 3 for i in range(4)], -1).flatten().long()
        used = (trits_all != 0).sum(1, dtype=torch.int32).float().clamp_min_(1).sqrt()
        steps = (1 + pack.levels[codes] / used).clamp_(0.125, 2.0)
        lo = max(row0 - at_total, 0)
        hi = min(row0 + nrows - at_total, o)
        if lo < hi:
            t = trits_all[lo * n // 4:hi * n // 4]
            w = t.float() * (scale * steps.view(-1, 64))[lo * n // 256:hi * n // 256].reshape(-1, 1)
            w = w.view(-1, n)
            if rotate:
                w = (w * pack.signs[n]).view(-1, 512) @ pack.rotation
            out[at_total + lo - row0:at_total + hi - row0] = w.view(-1, n)
        at_total += o
    return out.numpy()


def steps_ref(levels):
    """steps[code*5 + nnz] = clamp(1 + levels[code]/sqrt(max(nnz,1)), .125, 2) in f32."""
    lv = np.asarray(levels, np.float32)
    t = np.zeros(20, np.float32)
    for c in range(4):
        for nz in range(5):
            used = np.float32(np.sqrt(np.float32(max(nz, 1))))
            v = np.float32(1.0) + lv[c] / used
            t[c * 5 + nz] = min(max(v, np.float32(0.125)), np.float32(2.0))
    return t


def fwht_ref(x, signs, inverse=1):
    """numpy twin of q35_fwht_sign(perm=0): inverse!=0 -> signs*(H512 x)/sqrt(512)."""
    x = np.asarray(x, np.float32).reshape(-1)
    h = np.ones((1, 1), np.float32)
    for _ in range(9):
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    h = (h * np.float32(0.044194173824159216)).astype(np.float32)
    s = np.asarray(signs, np.float32)
    if inverse:
        y = (x.reshape(-1, 512) @ h).reshape(-1) * s
    else:
        y = ((x * s).reshape(-1, 512) @ h).reshape(-1)
    return y.astype(np.float32)


def silu(x):
    x = np.asarray(x, np.float64)
    return x / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# GPU plumbing
# ---------------------------------------------------------------------------
class Run:
    """A prepared dispatch: buffers, params and geometry, ready to launch.

    Buffers are created once, as the engine keeps them resident.  `gpu_ms`
    reports the GPU-side duration of one dispatch (MTLCommandBuffer
    GPUStartTime/GPUEndTime); the ctypes harness's CPU side costs ~0.5 ms per
    launch (a 1-thread dispatch measures the same), which would swamp a 0.2 ms
    kernel and hide the decode cost being compared here.
    """

    def __init__(self, gpu, name, bufs, params, grid, threads=(64, 1, 1)):
        self.gpu, self.name, self.bufs, self.params = gpu, name, bufs, params
        self.grid, self.threads = grid, threads

    def wall(self):
        self.gpu.run(self.name, self.bufs, self.params, self.grid, self.threads)

    def gpu_ms(self):
        import test_kernels as tk
        gpu = self.gpu
        pso = gpu._pipeline(self.name)
        cb = tk._send(gpu.queue, "commandBuffer", c_void_p, [])
        enc = tk._send(cb, "computeCommandEncoder", c_void_p, [])
        tk._send(enc, "setComputePipelineState:", None, [c_void_p], pso)
        for i, b in enumerate(self.bufs):
            tk._send(enc, "setBuffer:offset:atIndex:", None,
                     [c_void_p, c_uint64, c_uint64], b, 0, i)
        base = len(self.bufs)
        for j, v in enumerate(self.params):
            tk._send(enc, "setBytes:length:atIndex:", None, [c_void_p, c_uint64, c_uint64],
                     cast(byref(v), c_void_p), sizeof(v), base + j)
        tk._send(enc, "dispatchThreadgroups:threadsPerThreadgroup:", None,
                 [tk.MTLSize, tk.MTLSize], tk.MTLSize(*self.grid), tk.MTLSize(*self.threads))
        tk._send(enc, "endEncoding", None, [])
        tk._send(cb, "commit", None, [])
        tk._send(cb, "waitUntilCompleted", None, [])
        return (tk._send(cb, "GPUEndTime", c_double, [])
                - tk._send(cb, "GPUStartTime", c_double, [])) * 1e3


class Moe:
    """The four packed parts of one expert tensor, resident on the GPU."""

    def __init__(self, gpu, pack, key):
        self.gpu = gpu
        self.key = key
        shape = pack.expert_shapes[key]
        self.K = shape[-1]
        self.rpe = int(np.prod(shape[:-1])) // 256      # rows per expert (per part / 64)
        self.tri, self.scl, self.rat = [], [], []
        for ext, lst, dt in (("trits", self.tri, np.uint8),
                             ("scale", self.scl, np.float16),
                             ("ratio", self.rat, np.uint8)):
            for mm, off, dtype, shp in pack.raw(key + "." + ext):
                n = int(np.prod(shp))
                raw = np.frombuffer(mm, np.uint16 if dt is np.float16 else np.uint8,
                                    n, offset=off).copy()
                lst.append(raw.view(np.float16) if dt is np.float16 else raw)
        assert len(self.tri) == len(self.scl) == len(self.rat) == 4
        self.nbytes = int(self.tri[0].size)
        self._bt = [gpu.buffer(t) for t in self.tri]
        self._bs = [gpu.buffer(s) for s in self.scl]
        self._br = [gpu.buffer(r) for r in self.rat]

    def _gu_spec(self, xhs, sel, topk, steps, rows, up_base):
        gpu = self.gpu
        n = topk * rows
        bgt, bup = gpu.buffer(np.zeros(n, np.float32)), gpu.buffer(np.zeros(n, np.float32))
        bufs = self._bt + self._bs + self._br + [
            gpu.buffer(np.ascontiguousarray(xhs, np.float32)), bgt, bup,
            gpu.buffer(np.asarray(sel, np.uint32)), gpu.buffer(steps)]
        params = [c_uint(self.K), c_uint(rows), c_uint(topk), c_uint(self.rpe),
                  c_uint(up_base), c_uint(self.nbytes)]
        return Run(gpu, "pp_moe_gu8", bufs, params, ((2 * n + 63) // 64, 1, 1)), bgt, bup, n

    def gu_spec(self, xhs, sel, topk, steps, rows, up_base):
        return self._gu_spec(xhs, sel, topk, steps, rows, up_base)[0]

    def gu8(self, xhs, sel, topk, steps, rows, up_base):
        spec, bgt, bup, n = self._gu_spec(xhs, sel, topk, steps, rows, up_base)
        spec.wall()
        gpu = self.gpu
        return (np.frombuffer(gpu.read(bgt, 4 * n), np.float32).copy(),
                np.frombuffer(gpu.read(bup, 4 * n), np.float32).copy())

    def _down_spec(self, gu, sel, topk, steps, rows):
        gpu = self.gpu
        n = topk * rows
        bd = gpu.buffer(np.zeros(n, np.float32))
        bufs = self._bt + self._bs + self._br + [
            gpu.buffer(np.ascontiguousarray(gu, np.float32)), bd,
            gpu.buffer(np.asarray(sel, np.uint32)), gpu.buffer(steps)]
        params = [c_uint(self.K), c_uint(rows), c_uint(topk), c_uint(self.rpe),
                  c_uint(self.nbytes)]
        return Run(gpu, "pp_moe_down8", bufs, params, ((n + 63) // 64, 1, 1)), bd, n

    def down_spec(self, gu, sel, topk, steps, rows):
        return self._down_spec(gu, sel, topk, steps, rows)[0]

    def down8(self, gu, sel, topk, steps, rows):
        spec, bd, n = self._down_spec(gu, sel, topk, steps, rows)
        spec.wall()
        return np.frombuffer(self.gpu.read(bd, 4 * n), np.float32).copy()

    # -- the engine kernel this replaces (1 thread per row, per part) ----------
    def _old_spec(self, part, xhs, rows, levels):
        gpu = self.gpu
        bo = gpu.buffer(np.zeros(rows, np.float32))
        bufs = [self._bt[part], self._bs[part], self._br[part],
                gpu.buffer(np.ascontiguousarray(xhs, np.float32)), bo, gpu.buffer(levels)]
        params = [c_uint(self.K), c_uint(rows)]
        return Run(gpu, "pups_expert_dot", bufs, params, ((rows + 63) // 64, 1, 1)), bo, rows

    def old_spec(self, part, xhs, rows, levels):
        return self._old_spec(part, xhs, rows, levels)[0]


def fwht_metal(gpu, x, signs, inverse=1):
    x = np.ascontiguousarray(x, np.float32).reshape(-1)
    n = x.size
    out = np.zeros(n, np.float32)
    bx, bs, bo = gpu.buffer(x), gpu.buffer(np.ascontiguousarray(signs, np.float32)), gpu.buffer(out)
    gpu.run("q35_fwht_sign", [bx, bs, bo], [c_uint(n), c_uint(inverse), c_uint(0)],
            (n // 512, 1, 1), (512, 1, 1))
    return np.frombuffer(gpu.read(bo, 4 * n), np.float32).copy()


# ---------------------------------------------------------------------------
def main():
    reps = 25
    if "--reps" in sys.argv:
        reps = int(sys.argv[sys.argv.index("--reps") + 1])
    from test_kernels import Metal
    gpu = Metal(moe_source())
    print(f"metal: kernels_pups_moe.msl + q35_fwht_sign/q4_silu_mul/q4_moe_route/"
          f"q4_moe_combine8/pups_expert_dot (extracted verbatim)")

    pack = Pack()
    steps = steps_ref(pack.levels)
    s512 = pack.signs[512].numpy()
    s2048 = pack.signs[2048].numpy()
    md = Moe(gpu, pack, KD)
    mg = Moe(gpu, pack, KG)
    I = mg.rpe // 2                                  # moe_intermediate_size = 512
    print(f"down_proj K={md.K} rows/expert={md.rpe} trits/part={md.nbytes}B | "
          f"gate_up K={mg.K} rows/expert={mg.rpe} (I={I}) trits/part={mg.nbytes}B")

    # float32 reference for the 8 selected experts, one packed part at a time
    ref = {}
    for key, m in ((KD, md), (KG, mg)):
        for p in range(4):
            part = decode_rows_f32(pack, key, p * 64 * m.rpe, 64 * m.rpe)
            for e in SEL8:
                if e >> 6 == p:
                    ref[(key, e)] = part[(e & 63) * m.rpe:(e & 63) * m.rpe + m.rpe].copy()
            del part

    # the float32 reference is the same object as decode_expert_rows, minus bf16
    import torch
    e0 = SEL8[0]
    for key, m in ((KD, md), (KG, mg)):
        want = pack.decode_expert_rows(key, e0 * m.rpe, m.rpe)
        got = torch.from_numpy(ref[(key, e0)]).bfloat16()
        check(f"reference is decode_expert_rows sans bf16 [{key.split('.')[-1]}]",
              bool((got.contiguous().view(torch.uint16)
                    == want.contiguous().view(torch.uint16)).all()),
              "bf16(f32 reference) == decode_expert_rows bitwise")

    rng = np.random.default_rng(20261225)
    x = rng.standard_normal(2048).astype(np.float32)       # MoE input (gate_up K=2048)
    xhs_in = fwht_metal(gpu, x, s2048)               # step A of the wiring
    xd_raw = rng.standard_normal(512).astype(np.float32)   # down_proj input (K=512)
    xhs_d = fwht_metal(gpu, xd_raw, s512)            # step D of the wiring

    # -- 3. activation equivalence ----------------------------------------
    wpre = decode_rows_f32(pack, KD, 0, 8, rotate=False)     # 8 rows of expert 0
    wrot = decode_rows_f32(pack, KD, 0, 8)
    xd = xhs_d.astype(np.float64)
    xs = xd_raw.astype(np.float64)
    d_inv1 = float(np.abs(wpre.astype(np.float64) @ xd - wrot.astype(np.float64) @ xs).max())
    bad = fwht_ref(xd_raw, s512, inverse=0)
    d_inv0 = float(np.abs(wpre.astype(np.float64) @ bad.astype(np.float64)
                          - wrot.astype(np.float64) @ xs).max())
    yref = fwht_ref(xd_raw, s512, inverse=1)
    d_metal = float(np.abs(xhs_d - yref).max())
    d_metal2 = float(np.abs(xhs_in - fwht_ref(x, s2048, inverse=1)).max())
    check("activation side: |W x - w_pre xhs| small", d_inv1 <= 5e-6,
          f"max|diff|={d_inv1:.2e} over 8 down_proj rows (f32, x~N(0,1))")
    check("activation side: inverse=0 order is rejected", d_inv0 > 1e-2,
          f"max|diff|={d_inv0:.2e} (so the gate discriminates)")
    check("activation side: Metal FWHT == numpy", max(d_metal, d_metal2) <= 1e-5,
          f"max|diff|={d_metal:.2e} (K=512) / {d_metal2:.2e} (K=2048)")

    # -- 1. one expert, one row -------------------------------------------
    # `floors` is the same quantity computed with a different f32 accumulation
    # order (numpy's dot) against the f64 value: a single 512/2048-term f32 dot
    # cannot be closer than this, so it is the resolution of this check.
    gots, wants, floors = [], [], []
    for e in SEL8:
        d = md.down8(xhs_d, [e], 1, steps, 1)[0]
        want = float(ref[(KD, e)][0].astype(np.float64) @ xs)
        gots.append(float(d))
        wants.append(want)
        floors.append(abs(float(np.dot(ref[(KD, e)][0], xd_raw)) - want) / max(abs(want), 1e-30))
        gt, up = mg.gu8(xhs_in, [e], 1, steps, 1, I)
        for r, gv in ((0, gt[0]), (I, up[0])):
            want = float(ref[(KG, e)][r].astype(np.float64) @ x.astype(np.float64))
            gots.append(float(gv))
            wants.append(want)
            floors.append(abs(float(np.dot(ref[(KG, e)][r], x)) - want) / max(abs(want), 1e-30))
    gots, wants = np.array(gots), np.array(wants)
    r_vec = float(np.linalg.norm(gots - wants) / np.linalg.norm(wants))
    r_ele = float(np.abs(gots - wants).max() / np.abs(wants).max())
    floor = float(max(floors))
    check("single expert, single row (down row 0, gate_up rows 0 and 512)", r_vec <= 1e-6,
          f"relerr(L2 of the 24 values)={r_vec:.2e} max|d|/max|y|={r_ele:.2e} | "
          f"f32-dot floor={floor:.2e} (numpy f32 vs f64, same rows)")

    # -- 2. all rows of one expert, then the whole top-8 MoE ---------------
    e1 = 131
    d = md.down8(xhs_d, [e1], 1, steps, md.rpe)
    r_down = relerr(d, ref[(KD, e1)] @ xs)
    gt, up = mg.gu8(xhs_in, [e1], 1, steps, I, I)
    r_gu = max(relerr(gt, ref[(KG, e1)][:I] @ x.astype(np.float64)),
               relerr(up, ref[(KG, e1)][I:] @ x.astype(np.float64)))
    check("one expert, all rows (down 2048 x 512, gate_up 2 x 512 x 2048)",
          max(r_down, r_gu) <= 1e-6, f"down relerr={r_down:.2e} gate_up relerr={r_gu:.2e}")

    # engine order: gu8 -> silu_mul -> per-expert FWHT -> down8 -> combine8
    gt, up = mg.gu8(xhs_in, SEL8, 8, steps, I, I)
    act = np.zeros(8 * I, np.float32)
    bgt, bup, bact = (gpu.buffer(np.ascontiguousarray(gt)), gpu.buffer(np.ascontiguousarray(up)),
                      gpu.buffer(act))
    gpu.run("q4_silu_mul", [bgt, bup, bact], [c_uint(8 * I)], (8 * I, 1, 1), (1, 1, 1))
    gu = np.frombuffer(gpu.read(bact, 4 * 8 * I), np.float32).copy()
    xhs_act = np.concatenate([fwht_metal(gpu, gu[k * I:(k + 1) * I], s512) for k in range(8)])
    down = md.down8(xhs_act, SEL8, 8, steps, md.rpe)
    out = np.zeros(2048, np.float32)
    bd, bw, bo = (gpu.buffer(np.ascontiguousarray(down)),
                  gpu.buffer(np.asarray(W8, np.float32)), gpu.buffer(out))
    gpu.run("q4_moe_combine8", [bo, bd, bw], [c_uint(2048), c_uint(8)], (2048, 1, 1), (1, 1, 1))
    out = np.frombuffer(gpu.read(bo, 4 * 2048), np.float32).copy()

    want = np.zeros(2048, np.float64)
    for k, e in enumerate(SEL8):
        wg = ref[(KG, e)][:I].astype(np.float64) @ x.astype(np.float64)
        wu = ref[(KG, e)][I:].astype(np.float64) @ x.astype(np.float64)
        want += W8[k] * (ref[(KD, e)].astype(np.float64) @ (silu(wg) * wu))
    r_moe = relerr(out, want)
    mx = float(np.abs(out - want).max() / np.abs(want).max())
    check("top-8 MoE output (8 experts, 2048 rows) vs float32 reference", r_moe <= 1e-6,
          f"relerr(L2)={r_moe:.2e} max|d|/max|y|={mx:.2e}")
    # and how far the materialised bf16 tensor is (quantisation, not a gate)
    bf16_w = np.zeros(2048, np.float64)
    for k, e in enumerate(SEL8):
        Wg = pack.decode_expert_rows(KG, e * mg.rpe, mg.rpe).float().numpy().astype(np.float64)
        Wd = pack.decode_expert_rows(KD, e * md.rpe, md.rpe).float().numpy().astype(np.float64)
        bf16_w += W8[k] * (Wd @ (silu(Wg[:I] @ x) * (Wg[I:] @ x)))
    print(f"     (for scale: the same sum on the bf16 decode_expert_rows tensor differs by "
          f"relerr={relerr(out, bf16_w):.2e} -- that is the bf16 weight rounding, "
          f"which the packed path does not apply)")

    # -- 4. routing --------------------------------------------------------
    lv = pack.levels
    cases = {
        "random": rng.standard_normal(256).astype(np.float32) * 3.0,
        "tie": np.zeros(256, np.float32),
        "near-tie": np.full(256, -1.0, np.float32) + np.float32(0.01) * rng.random(256).astype(np.float32),
    }
    sel_ok, w_err = True, 0.0
    for name, logits in cases.items():
        l32 = logits.astype(np.float32)
        sel = np.zeros(8, np.uint32)
        wv = np.zeros(8, np.float32)
        bl, bsel, bwc = gpu.buffer(l32), gpu.buffer(sel), gpu.buffer(wv)
        gpu.run("q4_moe_route", [bl, bsel, bwc], [c_uint(256), c_uint(8)], (1, 1, 1), (32, 1, 1))
        gsel = np.frombuffer(gpu.read(bsel, 32), np.uint32).copy()
        gw = np.frombuffer(gpu.read(bwc, 32), np.float32).copy()
        l64 = l32.astype(np.float64)
        p = np.exp(l64 - l64.max())
        p /= p.sum()
        order = np.argsort(-p, kind="stable")[:8]
        rw = p[order] / p[order].sum()
        sel_ok &= bool((gsel == order).all())
        w_err = max(w_err, float(np.abs(gw - rw).max() / rw.max()))
        print(f"     route[{name}] sel={list(map(int, gsel))} max|dw|/max w={float(np.abs(gw - rw).max() / rw.max()):.2e}")
    check("route: top-8 ids identical, weights agree", sel_ok and w_err <= 1e-4,
          f"max weight relerr={w_err:.2e} (q4_fast_expf is a polynomial expf)")

    # -- 5. performance ----------------------------------------------------
    # GPU-only A/B (same rows, same bytes): both sides read the same part, do
    # the same MACs, and are timed from the command buffer's own GPU
    # timestamps, so the harness's per-launch CPU cost cancels out entirely.
    lv = pack.levels.numpy()
    sel8p = list(range(8))
    zero_d = np.zeros(8 * 512, np.float32)
    zero_512 = np.zeros(512, np.float32)

    def med_wall(fn, n=15):
        fn()
        fn()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts))

    def ab_gpu(spec_old, spec_new, n=21):
        for _ in range(3):
            spec_old.gpu_ms()
            spec_new.gpu_ms()
        a = [spec_old.gpu_ms() for _ in range(n)]
        b = [spec_new.gpu_ms() for _ in range(n)]
        return (float(np.median(a)), float(np.median(b)),
                float(np.median(a) / np.median(b)), float(np.min(a) / np.min(b)))

    def ab_wall(fn_old, fn_new, pairs):
        fn_old()
        fn_new()
        fn_old()
        fn_new()
        r = []
        for _ in range(pairs):
            t0 = time.perf_counter()
            fn_old()
            a = time.perf_counter() - t0
            t0 = time.perf_counter()
            fn_new()
            b = time.perf_counter() - t0
            r.append(a / b)
        return float(np.median(r)), [round(x, 2) for x in r]

    floor = med_wall(md.down_spec(zero_512, [0], 1, steps, 1).wall)
    o_d = md.old_spec(0, np.zeros(512, np.float32), 16384, lv)
    n_d = md.down_spec(zero_d, sel8p, 8, steps, md.rpe)
    o_g = mg.old_spec(0, xhs_in, 8192, lv)
    n_g = mg.gu_spec(xhs_in, sel8p, 8, steps, I, I)
    d_o, d_n, sp_d, sp_d_min = ab_gpu(o_d, n_d)
    g_o, g_n, sp_g, sp_g_min = ab_gpu(o_g, n_g)
    # engine shape: the replaced path needs one launch per routed expert
    old8 = [md.old_spec(e >> 6, np.zeros(512, np.float32), md.rpe, lv) for e in SEL8]
    n_e = md.down_spec(zero_d, SEL8, 8, steps, md.rpe)

    def run_old8():
        for spec in old8:
            spec.wall()

    e_o, e_n = med_wall(run_old8), med_wall(n_e.wall)
    sp_e, re_ = ab_wall(run_old8, n_e.wall, reps)
    print(f"     harness CPU cost per launch: {floor:.3f} ms -> GPU timestamps are used")
    print(f"     down   K=512  same rows+bytes (GPU): {d_o:.4f} -> {d_n:.4f} ms  x{sp_d:.2f}")
    print(f"     gate_up K=2048 same rows+bytes (GPU): {g_o:.4f} -> {g_n:.4f} ms  x{sp_g:.2f}")
    print(f"     down top-8 engine shape (wall, 8 launches -> 1): {e_o:.3f} -> {e_n:.3f} ms  "
          f"x{sp_e:.2f} {re_}")
    check("performance: 4-value-group decode >= 2x per trit (same rows and bytes, GPU time)",
          min(sp_d, sp_g) >= 2.0,
          f"down x{sp_d:.2f} (best-sample x{sp_d_min:.2f}), gate_up x{sp_g:.2f} "
          f"(best-sample x{sp_g_min:.2f})")
    check("performance: engine-shaped top-8 replacement >= 2x", sp_e >= 2.0,
          f"down x{sp_e:.2f} (8 launches -> 1)")

    print()
    if FAILS:
        print("FAIL:", ", ".join(FAILS))
        return 1
    print("PASS S4 ternary experts: packed top-8 MoE + activation-side FWHT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
