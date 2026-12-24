#!/usr/bin/env bash
# Benchmark: 16-token greedy MTP speculative decode on the Metal host.
# Prints METRIC ms_per_token=<best-of-3 ms per generated token>.
set -euo pipefail
cd "$(dirname "$0")/.."
cd 01-qwen3-inference/arm64/metal
python3 - <<'PY'
import sys, time
sys.path.insert(0, '.')
from qwen4_host import Qwen4Metal

WANT = [10417, 313, 198, 220, 2940, 25, 5584, 26, 198, 220, 5584, 31954, 25, 3145, 26, 198]
h = Qwen4Metal()
h.forward(9707, 0)          # warm lazy pipeline creation
best, acc = None, None
for _ in range(3):
    h.reset()
    t0 = time.perf_counter()
    ids, stats = h.generate_mtp([9707], 16)
    dt = time.perf_counter() - t0
    assert ids == WANT, f"decode diverged: {ids}"
    ms = dt / len(ids) * 1000.0
    best = ms if best is None else min(best, ms)
    acc = stats["accepted"] / stats["rounds"]
print(f"METRIC ms_per_token={best:.3f}")
print(f"METRIC accept={acc:.4f}")
PY
