#!/usr/bin/env python3
"""Parity test for the Qwen4 MTP (nextn) draft head: Metal vs NumPy reference.

The numpy reference and the Metal host must NOT be loaded in the same process
on a 16 GB machine (11 GB of Metal buffers + the reference's weight cache).
So the reference logits are dumped by one process and compared by another:

    python3 test_qwen4_mtp.py --ref /tmp/q4mtp_ref.npy   # numpy ref, ~1 min
    python3 test_qwen4_mtp.py                            # Metal vs /tmp/q4mtp_ref.npy
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ARM64 = HERE.parent
ROOT = ARM64.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

BASE = ROOT / "models/qwen4-35b-a3b/UD-IQ1_S"
MAIN = BASE / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
PLE = BASE / "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
IDS = [9707, 10417, 313, 198]
DEFAULT_REF = "/tmp/q4mtp_ref.npy"


def run_ref(out_path):
    from qwen4_ref import Qwen4
    ref = Qwen4(str(MAIN), str(PLE))
    logits = []
    for pos, tok in enumerate(IDS):
        if pos == 0:
            dl = ref.mtp_draft(np.zeros(8192), tok, pos)
        else:
            ref.step(IDS[pos - 1])
            dl = ref.mtp_draft(ref.last_res, tok, pos)
        logits.append(dl.astype(np.float32))
        print(f"ref pos={pos} top1={int(dl.argmax())}", flush=True)
    np.save(out_path, np.stack(logits))
    print(f"wrote {out_path}", flush=True)


def run_metal(ref_path):
    from qwen4_host import Qwen4Metal
    want_all = np.load(ref_path)
    host = Qwen4Metal()
    zbuf = host.gpu.buffer(np.zeros(8192, np.float32))
    res_buf = host.gpu.buffer(np.zeros(8192, np.float32))
    worst = 0.0
    for pos, tok in enumerate(IDS):
        if pos == 0:
            got, n = host._mtp_draft(zbuf, tok, pos, want_logits=True)
        else:
            prev_tok = IDS[pos - 1]
            _, _, res = host.forward(prev_tok, pos - 1, return_res=True)
            host.gpu.upload(res_buf, res)
            got, n = host._mtp_draft(res_buf, tok, pos, want_logits=True)
        want = want_all[pos]
        err = float(np.abs(got - want).max())
        worst = max(worst, err)
        assert np.isfinite(got).all(), f"non-finite draft logits at pos={pos}"
        assert int(got.argmax()) == int(want.argmax()), (
            f"pos={pos} draft top1 {int(got.argmax())} != ref {int(want.argmax())}")
        assert err < 1e-3, f"pos={pos} draft logits maxerr {err:.3e}"
        print(f"PASS MTP draft pos={pos} tok={tok} top1={int(got.argmax())} "
              f"maxerr={err:.3e} dispatches={n}", flush=True)
    print(f"PASS all {len(IDS)} MTP draft cases (worst maxerr={worst:.3e})")


def main():
    if "--ref" in sys.argv:
        run_ref(sys.argv[sys.argv.index("--ref") + 1])
        return
    run_metal(sys.argv[sys.argv.index("--ref-file") + 1] if "--ref-file" in sys.argv
              else DEFAULT_REF)


if __name__ == "__main__":
    main()
