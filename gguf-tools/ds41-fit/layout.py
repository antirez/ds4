"""Locate the 40 x 3 routed tensors in the two V4.1 Flash releases."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glm53_quantize import (align, read_u32, read_u64, read_gguf_string,
                            skip_gguf_value)
from glm53_validate_gguf import read_selected_metadata

PARTS = ("gate", "up", "down")
E, D, H = 384, 5120, 2304


def layout(path, mx):
    with open(path, "rb") as f:
        if f.read(8) != b"GGUF\x03\0\0\0":
            raise ValueError("expected GGUF v3")
        nt = read_u64(f, "tensors")
        meta = {}
        for _ in range(read_u64(f, "metadata")):
            key = read_gguf_string(f, "key")
            kind = read_u32(f, "kind")
            if key in ("general.alignment", "general.architecture", "general.source.revision"):
                meta[key] = read_selected_metadata(f, kind)
            else:
                skip_gguf_value(f, kind)
        if meta["general.architecture"] != "deepseek41":
            raise ValueError("expected deepseek41")
        tensors = {}
        for _ in range(nt):
            key = read_gguf_string(f, "name")
            dims = tuple(read_u64(f, "dim") for i in range(read_u32(f, "ndim")))
            kind = read_u32(f, "type")
            offset = read_u64(f, "offset")
            tensors[key] = (dims, kind, offset)
        base = align(f.tell(), meta["general.alignment"])
    blocks = {}
    for layer in range(40):
        for j, part in enumerate(PARTS):
            key = f"blk.{layer}.ffn_{part}_exps.weight"
            dims, kind, offset = tensors[key]
            if dims != ((H, D, E) if j == 2 else (D, H, E)) or kind != (39 if mx else (10 if j == 2 else 16)):
                raise ValueError(f"{key} has unexpected type or shape")
            length = H * D // 256 * {39: 136, 16: 66, 10: 84}[kind]
            blocks[layer, j] = (base + offset, kind, length)
    return meta["general.source.revision"], blocks
