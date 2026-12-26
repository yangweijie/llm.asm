#!/usr/bin/env python3
"""Storage-tier probes for the Pack-of-Pups decode (no unpack, read-only).

    python3 -B tools/pups/prof_storage.py curve        # device bs x QD read curve
    python3 -B tools/pups/prof_storage.py ledger       # per-token byte ledger by consumer
    python3 -B tools/pups/prof_storage.py reconcile    # device counter vs requested bytes
    python3 -B tools/pups/prof_storage.py phases       # flush / stage / encode split
    python3 -B tools/pups/prof_storage.py kernels      # isolated GB/s of the big consumers

Why these exist: the decode was once called dispatch-bound. It is not -- it is
storage-bound, and each of these probes is the measurement that decides it.

`curve` uses `F_NOCACHE` preadv on a shard region nobody has touched, so it
measures the device rather than the page cache. `reconcile` compares our own
requested bytes with `iostat -Id <disk>`, whose MB column is cumulative.
`phases` times `PupsMetal._flush` (the route->gather sync) against
`_stage_experts` (expert bytes) against the encode loop.
"""
from __future__ import annotations

import fcntl
import os
import pathlib
import re
import subprocess
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
METAL = ROOT / "01-qwen3-inference" / "arm64" / "metal"
sys.path.insert(0, str(METAL))
sys.path.insert(0, str(HERE))

F_NOCACHE = 48


def _host(**kw):
    import pups_host as ph
    return ph, ph.PupsMetal(verbose=False, **kw)


def _open(path, nocache=True):
    fd = os.open(path, os.O_RDONLY)
    if nocache:
        fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def _read_span(fd, off, total, bs):
    buf = np.empty(bs, np.uint8)
    got = 0
    while got < total:
        n = min(bs, total - got)
        r = os.preadv(fd, [buf[:n].data], off + got)
        if r <= 0:
            break
        got += r
    return got


def curve():
    """bs x queue-depth curve of the pack's volume, F_NOCACHE (device, not cache)."""
    from concurrent.futures import ThreadPoolExecutor
    import pups_pack
    folder = pathlib.Path(pups_pack.DEFAULT)
    shard = folder / "experts-00004-of-00004.safetensors"
    size = shard.stat().st_size
    base, span = 300 << 20, 64 << 20
    print(f"device curve on {shard.name} ({size/2**30:.2f} GiB), F_NOCACHE, cold offsets")
    print("== single thread, bs sweep (64 MiB each) ==")
    for bs in (4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20):
        fd = _open(shard)
        t0 = time.perf_counter()
        got = _read_span(fd, base, span, bs)
        dt = time.perf_counter() - t0
        os.close(fd)
        print(f"  bs {bs//1024:6d} KiB: {dt*1e3:8.1f} ms  {got/2**30/dt:5.2f} GiB/s")
    print("== queue depth (8 MiB per thread) ==")
    for bs in (256 << 10, 1 << 20):
        for qd in (1, 2, 4, 8, 16, 32):
            per = max(8 << 20, bs * 8)
            fds = [_open(shard) for _ in range(qd)]
            t0 = time.perf_counter()
            with ThreadPoolExecutor(qd) as pool:
                tot = sum(pool.map(
                    lambda i: _read_span(fds[i], base + span + i * per, per, bs), range(qd)))
            dt = time.perf_counter() - t0
            for fd in fds:
                os.close(fd)
            print(f"  bs {bs//1024:5d} KiB QD {qd:3d}: {dt*1e3:8.1f} ms  {tot/2**30/dt:5.2f} GiB/s")
    print("== the decode's real pattern: 566 KiB records, random stride ==")
    rec = 566 << 10
    for qd in (1, 2, 4, 8, 16):
        def run(seed, count):
            fd = _open(shard)
            rng = np.random.default_rng(seed)
            tot = 0
            for _ in range(count):
                off = int(rng.integers(0, (size - rec - base) // rec)) * rec + base
                tot += _read_span(fd, off, rec, rec)
            os.close(fd)
            return tot
        per = 32 // qd
        t0 = time.perf_counter()
        with ThreadPoolExecutor(qd) as pool:
            tot = sum(pool.map(lambda i: run(i, per), range(qd)))
        dt = time.perf_counter() - t0
        print(f"  QD {qd:3d}: {dt*1e3:8.1f} ms  {tot/2**30/dt:5.2f} GiB/s")


def ledger():
    """Per-token bytes by consumer, from the staged roles the host built."""
    _, h = _host()
    glob, per_layer = {}, {}
    for (role, layer), r in h.roles.items():
        (glob if layer == 0 else per_layer)[role] = \
            (glob if layer == 0 else per_layer).get(role, 0) + r.nbytes
    print(f"staged {len(h.roles)} role buffers, {h.staged_bytes/2**20:.1f} MiB")
    print("global (once per token):")
    for role, nb in sorted(glob.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  role {role:3d} {nb/2**20:9.1f} MiB")
    print("per-layer (summed over layers):")
    for role, nb in sorted(per_layer.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  role {role:3d} {nb/2**20:9.1f} MiB")
    per_exp = (h.gu.bytes + h.dn.bytes) / 8
    tot = sum(glob.values()) + sum(per_layer.values()) + 320 * per_exp
    print(f"per-token total = global {sum(glob.values())/2**20:.1f} + per-layer "
          f"{sum(per_layer.values())/2**20:.1f} + expert slots {320*per_exp/2**20:.1f} "
          f"= {tot/2**30:.2f} GiB")


def reconcile(n: int = 64, disk: str | None = None):
    """Device bytes from `iostat` vs our requested bytes, over n decode tokens."""
    if disk is None:
        mount = subprocess.run(["df", "/Volumes/data"], capture_output=True, text=True).stdout
        disk = re.search(r"/dev/(disk\d+)s\d+", mount).group(1)
    samples, stop = [], False

    def poll():
        p = subprocess.Popen(["iostat", "-Id", disk, "1"], stdout=subprocess.PIPE, text=True)
        hdr = 0
        while not stop:
            line = p.stdout.readline()
            if not line:
                break
            hdr += 1
            if hdr <= 3 or not line.strip() or line.startswith(disk):
                continue                      # header rows + the since-boot line
            f = line.split()
            if len(f) >= 3:
                samples.append(float(f[2]))
        p.terminate()

    _, h = _host()                            # staging happens before the window
    t = threading.Thread(target=poll, daemon=True)
    t.start()
    r = h.forward_pups(9707, 0)
    pos, logits = 1, r["logits"]
    for _ in range(n):
        r = h.forward_pups(int(np.argmax(logits)), pos)
        logits, pos = r["logits"], pos + 1
    stop = True
    time.sleep(1.2)
    dev = samples[-1] * 1e6 if samples else 0.0   # the MB column is cumulative
    print(f"device read {dev/2**20:.1f} MiB, requested {h.xread_bytes/2**20:.1f} MiB "
          f"({h.xcache_hit} hits, {h.xcache_miss} misses)")
    if h.xread_bytes:
        print(f"amplification {dev/h.xread_bytes:.2f}x; per token device "
              f"{dev/n/2**20:.1f} MiB vs requested {h.xread_bytes/n/2**20:.1f} MiB")


def phases(n: int = 4, warm: int = 16):
    """flush (route sync) / stage (expert bytes) / encode split, steady state."""
    ph, h = _host()
    tok, pos = 9707, 0
    for _ in range(warm):
        tok, pos = h.forward_pups(tok, pos)["argmax"], pos + 1
    real_flush, real_stage = ph.PupsMetal._flush, ph.PupsMetal._stage_experts
    acc = {"flush": 0.0, "stage": 0.0}

    def flush(self):
        t0 = time.perf_counter()
        n_ = real_flush(self)
        acc["flush"] += time.perf_counter() - t0
        return n_

    def stage(self, l, sel):
        t0 = time.perf_counter()
        out = real_stage(self, l, sel)
        acc["stage"] += time.perf_counter() - t0
        return out

    ph.PupsMetal._flush, ph.PupsMetal._stage_experts = flush, stage
    for _ in range(n):
        acc["flush"] = acc["stage"] = 0.0
        t0 = time.perf_counter()
        r = h.forward_pups(tok, pos)
        dt = time.perf_counter() - t0
        tok, pos = r["argmax"], pos + 1
        other = dt - acc["flush"] - acc["stage"]
        print(f"total {dt*1e3:7.1f} ms | flush(sync+gpu) {acc['flush']*1e3:6.1f} "
              f"| stage {acc['stage']*1e3:6.1f} | encode {other*1e3:5.1f} "
              f"| disp {r['dispatches']}")


def kernels(rep: int = 5):
    """Isolated GB/s of the biggest per-token weight consumers (diagnostic only:
    an isolated number may reject a kernel, not establish an in-chain win)."""
    _, h = _host()
    b = h.b
    cases = [("lm_head    role2", 2, -1, b["x"], b["logits"], 248320, 2048),
             ("qkvz       role35", 35, 0, b["x"], b["qkvz"], 12288, 2048),
             ("attn_qg    role40", 40, 3, b["x"], b["qg"], 8192, 2048),
             ("shexp_up   role16", 16, 0, b["x"], b["up"], 512, 2048),
             ("shexp_down role17", 17, 0, b["gu"], b["sh"], 2048, 512)]
    for name, role, layer, src, dst, rows, K in cases:
        nbytes = h.roles[(role, 0 if layer < 0 else layer)].nbytes
        h.gpu.begin()
        h._gemv(role, layer, src, dst, rows, K)      # warm the pipeline
        h._flush()
        h.gpu.begin()
        t0 = time.perf_counter()
        for _ in range(rep):
            h._gemv(role, layer, src, dst, rows, K)
        h._flush()
        per = (time.perf_counter() - t0) / rep
        print(f"{name}: {nbytes/2**20:7.1f} MiB in {per*1e3:7.3f} ms = "
              f"{nbytes/2**30/per:6.2f} GiB/s")


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "phases"
    if what == "curve":
        curve()
    elif what == "ledger":
        ledger()
    elif what == "reconcile":
        reconcile(int(sys.argv[2]) if len(sys.argv) > 2 else 64)
    elif what == "phases":
        phases()
    elif what == "kernels":
        kernels()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
