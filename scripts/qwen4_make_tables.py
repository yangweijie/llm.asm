#!/usr/bin/env python3
"""Regenerate scripts/qwen4_tables.py from llama.cpp's ggml-common.h.

  python3 scripts/qwen4_make_tables.py path/to/ggml-common.h

Extracts the IQ lookup tables used by the qwen4exp reference decoders:
kmask_iq2xs, ksigns_iq2xs, iq2xxs_grid, iq2xs_grid, iq1s_grid, kvalues_iq4nl.
(ggml-common.h is MIT licensed; the tables are public constants.)
"""
import re
import sys
import base64
import textwrap

NAMES = ("kmask_iq2xs", "ksigns_iq2xs", "iq2xxs_grid", "iq2xs_grid", "iq1s_grid", "kvalues_iq4nl")


def main():
    src = open(sys.argv[1]).read()

    def table(name):
        m = re.search(r"GGML_TABLE_BEGIN\((\w+), " + name + r", [^)]+\)(.*?)GGML_TABLE_END\(\)", src, re.S)
        if not m:
            raise SystemExit(f"table {name} not found")
        typ, body = m.group(1), m.group(2)
        toks = [t.strip() for t in body.replace("\n", " ").split(",") if t.strip()]
        if typ == "uint64_t":
            vals = [int(t, 16) for t in toks]
            return f"uint64[{len(vals)}]", b"".join(v.to_bytes(8, "little") for v in vals)
        if typ in ("uint8_t", "int8_t"):
            return f"{typ}[{len(toks)}]", bytes(int(t, 0) & 0xFF for t in toks)
        raise SystemExit(f"unexpected table type {typ}")

    out = ["#!/usr/bin/env python3",
           '"""Generated IQ lookup tables (from llama.cpp ggml-common.h, MIT).',
           "",
           "Regenerate with:  python3 scripts/qwen4_make_tables.py <path-to-ggml-common.h>",
           '"""',
           "import base64",
           ""]
    for name in NAMES:
        desc, data = table(name)
        b64 = base64.b64encode(data).decode()
        out.append(f"{name.upper()}_DESC = {desc!r}")
        out.append(f"{name.upper()}_B64 = (")
        for line in textwrap.wrap(b64, 96):
            out.append(f"    {line!r}")
        out.append(")")
        out.append(f"{name} = base64.b64decode({name.upper()}_B64)")
        out.append("")
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    main()
