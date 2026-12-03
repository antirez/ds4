#!/usr/bin/env python3
"""Pack a public R5-A adapter for the two-pass ds4 Metal decoder."""

import argparse
import array
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile


TARGETS = (
    ("attn.linears.wq_a", 5120, 1280, 1),
    ("attn.linears.wkv", 5120, 512, 1),
    ("attn.linears.wq_b", 1280, 32768, 1),
    ("attn.linears.wo_a", 4096, 1024, 8),
    ("attn.linears.wo_b", 8192, 5120, 1),
    ("ffn.shared_experts.w1", 5120, 2304, 1),
    ("ffn.shared_experts.w2", 2304, 5120, 1),
    ("ffn.shared_experts.w3", 5120, 2304, 1),
)


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


class Tensors:
    def __init__(self, path, checksum):
        payload = path.read_bytes()
        if len(payload) < 8 or hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError(f"checksum mismatch for {path}")
        header_bytes, = struct.unpack_from("<Q", payload)
        if header_bytes > min(len(payload) - 8, 1024 * 1024):
            raise ValueError(f"invalid safetensors header in {path}")
        self.index = json.loads(payload[8:8 + header_bytes], object_pairs_hook=unique_keys)
        self.data = memoryview(payload)[8 + header_bytes:]
        if not isinstance(self.index, dict):
            raise ValueError(f"invalid tensor index in {path}")
        spans = []
        for name, info in self.index.items():
            if name == "__metadata__":
                continue
            offsets = info.get("data_offsets") if isinstance(info, dict) else None
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(offset) is not int for offset in offsets)):
                raise ValueError(f"invalid tensor offsets for {name} in {path}")
            low, high = offsets
            if not 0 <= low <= high <= len(self.data):
                raise ValueError(f"tensor offsets out of bounds for {name} in {path}")
            spans.append((low, high))
        cursor = 0
        for low, high in sorted(spans):
            if low != cursor:
                raise ValueError(f"overlapping or noncontiguous tensor data in {path}")
            cursor = high
        if cursor != len(self.data):
            raise ValueError(f"unindexed tensor data in {path}")

    def read(self, name, shape):
        info = self.index[name]
        low, high = info["data_offsets"]
        if (info["dtype"] != "F32" or info["shape"] != list(shape)
                or high - low != shape[0] * shape[1] * 4):
            raise ValueError(f"invalid F32 tensor {name}")
        return self.data[low:high]


def transpose(data, rows, cols):
    floats = array.array("f")
    floats.frombytes(data)
    return array.array("f", (floats[row * cols + col] for col in range(cols)
                            for row in range(rows))).tobytes()


def pack(source, output, identity):
    manifest = json.loads((source / "loop.json").read_bytes(), object_pairs_hook=unique_keys)
    geometry = {
        "format": "sushi-dsv41-loop-v1", "core": [24, 36], "coda": [36, 37, 38, 39],
        "entry_rank": 128, "hidden": 5120, "hc_mult": 4,
        "lora_rank": 16, "lora_scale": 2.0, "lora_round": "trainer", "control": False,
    }
    if any(manifest[key] != value for key, value in geometry.items()) or manifest["passes"] < 2:
        raise ValueError("unsupported loop adapter geometry or rounding")
    entry = Tensors(source / "entry.safetensors", manifest["entry_sha256"])
    output.write(b"DS41LP1" + bytes([identity]))

    def write(data):
        output.write(bytes(len(data)) if identity else data)

    for gate in ("gs", "gm"):
        write(entry.read(f"entry.p1.{gate}", (4, 5120)))
    write(transpose(entry.read("entry.p1.a", (10240, 128)), 10240, 128))
    write(entry.read("entry.p1.b", (128, 5120)))
    for part, layers in (("core", range(24, 36)), ("coda", range(36, 40))):
        spec = manifest["adapters"][part]
        if spec["layers"] != list(layers):
            raise ValueError(f"unexpected {part} adapter layers")
        tensors = Tensors(source / part / "adapter.safetensors", spec["adapter_sha256"])
        for layer in layers:
            for site, width, outputs, groups in TARGETS:
                for group in range(groups):
                    suffix = f".g{group}" if groups > 1 else ""
                    name = f"blocks.{layer}.{site}{suffix}.lora_"
                    write(transpose(tensors.read(name + "a", (width, 16)), width, 16))
                    write(tensors.read(name + "b", (16, outputs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--identity", action="store_true", help="write a zero adapter for parity testing")
    args = parser.parse_args()
    if sys.byteorder != "little" or array.array("f").itemsize != 4:
        parser.error("packing requires a little-endian host with four-byte floats")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as output:
            temporary = Path(output.name)
            pack(args.source, output, args.identity)
        temporary.replace(args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"pack-v41-loop: {exc}\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
