#!/usr/bin/env python3
"""GGUF v3 reader and PTQ1_0 weight access for Ternary-Bonsai-2-4B-PTQ1_0.

Reads the 50 KV pairs and the 426 tensor records without loading the payload,
recomputes every tensor byte offset from its shape/dtype and the GGUF alignment
(default 32; `general.alignment` is absent in this file), and dequantizes PTQ1_0
(ggml type 143) rows with the bit-exact numpy implementation in
`tools/bonsai-proto/dequant.py`.

Layout facts (verified against the target GGUF, see QWEN35_BONSAI_SPEC.md §1.1):
    magic=GGUF, version=3, n_tensors=426, n_kv=50
    tensor_infos_end=11037509, data_start=11037536 (32 B aligned)
    payload=938512384 B = file_size - data_start, 426/426 offsets match

Usage:
    python3 -I qwen35_gguf.py [--gguf PATH]
"""
from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"GGUF"
VERSION = 3
DEFAULT_ALIGNMENT = 32
GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_SCALARS = {
    i: struct.Struct("<" + fmt)
    for i, fmt in enumerate(("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d"))
    if fmt
}

GGML_F32 = 0
GGML_PQ2_0 = 142
GGML_PTQ1_0 = 143
GGML_PQ1_0 = 144
# ggml type -> (values per block, bytes per block); blocks are 32 B aligned
BLOCKS = {
    GGML_F32: (1, 4),
    GGML_PQ2_0: (128, 34),
    GGML_PTQ1_0: (128, 28),
    GGML_PQ1_0: (64, 10),
}

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GGUF = Path(
    "/Volumes/data/.lmstudio/models/prism-ml/Ternary-Bonsai-2-4B-gguf/"
    "Ternary-Bonsai-2-4B-PTQ1_0.gguf"
)


def align_up(n: int, alignment: int) -> int:
    return n + (-n % alignment)


def row_bytes(dtype: int, ne0: int) -> int:
    """Packed bytes of one GGML row of length ne0 (dim0 is fastest varying)."""
    if dtype not in BLOCKS:
        raise ValueError(f"unsupported ggml type {dtype}")
    vals_per_block, block_bytes = BLOCKS[dtype]
    if ne0 % vals_per_block:
        raise ValueError(f"ne0={ne0} is not a multiple of {vals_per_block} for dtype {dtype}")
    return ne0 // vals_per_block * block_bytes


def _dequant_module():
    sys.path.insert(0, str(ROOT / "tools" / "bonsai-proto"))
    import dequant  # noqa: E402

    return dequant


_DQ = {
    GGML_PQ2_0: "pq2_0",
    GGML_PTQ1_0: "ptq1_0",
    GGML_PQ1_0: "pq1_0",
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    dtype: int
    offset: int  # bytes relative to data_start
    packed_bytes: int  # exact bytes = row_bytes(dtype, dims[0]) * prod(dims[1:])
    padded_bytes: int  # aligned-up bytes used by the GGUF offset walk

    @property
    def shape(self) -> tuple[int, ...]:
        """Human-readable shape: dims[0] is the fastest-varying (input K) dimension."""
        return tuple(reversed(self.dims))

    @property
    def nbytes(self) -> int:
        return self.packed_bytes


class GGUFReader:
    """Read the GGUF header/KV/tensor table of a file, leaving tensor data on disk."""

    def __init__(self, path: str | os.PathLike | None = None, file=None):
        self._owns_file = file is None
        if path is None:
            path = DEFAULT_GGUF
        self.path = Path(path)
        self.file = open(self.path, "rb") if file is None else file
        try:
            self.size = os.fstat(self.file.fileno()).st_size
            self.magic, self.version, self.n_tensors, self.n_kv = self._unpack("4sIQQ")
            if (self.magic, self.version) != (MAGIC, VERSION):
                raise ValueError(f"expected GGUF v3, got {self.magic!r} v{self.version}")
            self.kv: dict[str, object] = {}
            for _ in range(self.n_kv):
                key = self._string()
                if key in self.kv:
                    raise ValueError(f"duplicate metadata key {key!r}")
                self.kv[key] = self._value(self._unpack("I")[0])
            self.alignment = int(self.kv.get("general.alignment", DEFAULT_ALIGNMENT))
            if self.alignment <= 0 or self.alignment % 8:
                raise ValueError(f"invalid alignment {self.alignment}")
            self.tensors: list[TensorInfo] = []
            self.by_name: dict[str, TensorInfo] = {}
            for _ in range(self.n_tensors):
                name = self._string(64)
                if name in self.by_name:
                    raise ValueError(f"duplicate tensor {name!r}")
                ndims, = self._unpack("I")
                if not 1 <= ndims <= 4:
                    raise ValueError(f"{name}: invalid rank {ndims}")
                dims = self._unpack(f"{ndims}Q")
                dtype, offset = self._unpack("IQ")
                packed = row_bytes(dtype, dims[0])
                for d in dims[1:]:
                    packed *= d
                info = TensorInfo(
                    name, dims, dtype, offset, packed, align_up(packed, self.alignment)
                )
                self.tensors.append(info)
                self.by_name[name] = info
            self.tensor_infos_end = self.file.tell()  # end of tensor info table
            self.data_start = align_up(self.tensor_infos_end, self.alignment)
            if self.data_start > self.size:
                raise ValueError("data section starts past end of file")
        except Exception:
            self.close()
            raise

    def close(self):
        if self._owns_file and not self.file.closed:
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read(self, size: int) -> bytes:
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF file")
        return data

    def _unpack(self, fmt: str):
        spec = struct.Struct("<" + fmt)
        return spec.unpack(self._read(spec.size))

    def _string(self, limit: int | None = None) -> str:
        (size,) = self._unpack("Q")
        if limit is not None and size > limit:
            raise ValueError(f"GGUF string exceeds {limit} bytes")
        return self._read(size).decode("utf-8")

    def _value(self, kind: int):
        if kind == GGUF_STRING:
            return self._string()
        if kind == GGUF_ARRAY:
            elem, count = self._unpack("IQ")
            if elem == GGUF_STRING:
                return [self._string() for _ in range(count)]
            if elem not in GGUF_SCALARS:
                raise ValueError(f"unsupported array element type {elem}")
            spec = GGUF_SCALARS[elem]
            return [item for item, in spec.iter_unpack(self._read(count * spec.size))]
        if kind not in GGUF_SCALARS:
            raise ValueError(f"unsupported metadata type {kind}")
        return GGUF_SCALARS[kind].unpack(self._read(GGUF_SCALARS[kind].size))[0]

    def verify_offsets(self) -> dict:
        """Recompute all 426 offsets from the tensor table; return exact audit numbers."""
        off = 0
        mismatches = []
        for info in self.tensors:
            if info.offset != off:
                mismatches.append((info.name, info.offset, off))
            off += info.padded_bytes
        payload = self.size - self.data_start
        return {
            "n_kv": self.n_kv,
            "n_tensors": self.n_tensors,
            "alignment": self.alignment,
            "tensor_infos_end": self.tensor_infos_end,
            "data_start": self.data_start,
            "payload_bytes": payload,
            "recomputed_payload_bytes": off,
            "offset_mismatches": len(mismatches),
            "mismatch_details": mismatches,
            "dtype_counts": {
                dt: sum(1 for t in self.tensors if t.dtype == dt)
                for dt in sorted({t.dtype for t in self.tensors})
            },
            "dtype_bytes": {
                dt: sum(t.padded_bytes for t in self.tensors if t.dtype == dt)
                for dt in sorted({t.dtype for t in self.tensors})
            },
        }

    def read_raw(self, info: TensorInfo | str) -> bytes:
        """Read the packed (unpadded) bytes of a tensor from the data section."""
        if isinstance(info, str):
            info = self.by_name[info]
        self.file.seek(self.data_start + info.offset)
        return self._read(info.packed_bytes)

    def dequantize(self, info: TensorInfo | str | None = None) -> np.ndarray:
        """Dequantize one tensor to float32 in GGUF element order (dims[0] fastest).

        `info` may be a tensor name, a TensorInfo, or None to dequantize all tensors
        into a dict (use sparingly: the payload is ~895 MiB).
        """
        if info is None:
            return {t.name: self.dequantize(t) for t in self.tensors}
        if isinstance(info, str):
            info = self.by_name[info]
        raw = self.read_raw(info)
        if info.dtype == GGML_F32:
            flat = np.frombuffer(raw, dtype="<f4").copy()
        elif info.dtype in _DQ:
            _, block_bytes = BLOCKS[info.dtype]
            nblocks = info.packed_bytes // block_bytes
            flat = _dequant_module().dequantize(_DQ[info.dtype], raw, nblocks).reshape(-1)
        else:
            raise ValueError(f"no dequantizer for ggml type {info.dtype} ({info.name})")
        # GGUF dims[0] is fastest varying; `.shape` is the reversed (row-major) tuple.
        return flat.reshape(tuple(reversed(info.dims)))


def main() -> int:
    gguf = sys.argv[sys.argv.index("--gguf") + 1] if "--gguf" in sys.argv else DEFAULT_GGUF
    with GGUFReader(gguf) as r:
        a = r.verify_offsets()
        print(f"file          : {r.path}")
        print(f"version       : {r.version}  n_kv={a['n_kv']}  n_tensors={a['n_tensors']}")
        print(f"alignment     : {a['alignment']}  tensor_infos_end={a['tensor_infos_end']}")
        print(f"data_start    : {a['data_start']}  (mod {a['alignment']} = {a['data_start'] % a['alignment']})")
        print(f"payload_bytes : {a['payload_bytes']}  recomputed={a['recomputed_payload_bytes']}")
        print(f"offset_errors : {a['offset_mismatches']}")
        print(f"dtype_counts  : {a['dtype_counts']}")
        print(f"dtype_bytes   : {a['dtype_bytes']}")
        ok = (
            a["n_kv"] == 50
            and a["n_tensors"] == 426
            and a["alignment"] == 32
            and a["data_start"] == 11037536
            and a["payload_bytes"] == 938512384
            and a["recomputed_payload_bytes"] == a["payload_bytes"]
            and a["offset_mismatches"] == 0
        )
        print("RESULT: " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
