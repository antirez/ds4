"""Adapt the sushi/kforge trainer fixture to the ds4 Metal test geometry."""
import array
import json
from pathlib import Path
import struct
import sys

source = Path(sys.argv[1]).read_bytes()
header_size = struct.unpack_from("<Q", source)[0]
index = json.loads(source[8:8 + header_size])
data = memoryview(source)[8 + header_size:]

def values(key):
    t = index[key]
    lo, hi = t["data_offsets"]
    if t["dtype"] == "F32":
        return array.array("f", data[lo:hi].tobytes())
    assert t["dtype"] == "BF16"
    return array.array("f", (
        struct.unpack("<f", struct.pack("<I", i << 16))[0]
        for (i,) in struct.iter_unpack("<H", data[lo:hi])
    ))

def tiled(key):
    values_ = values(key)
    return array.array("f", (q for stream in range(4)
                             for _ in range(80)
                             for q in values_[stream * 64:(stream + 1) * 64]))

with Path(sys.argv[2]).open("wb") as f:
    for key in ("entry.w1.anchor", "entry.w1.s", "entry.gs", "entry.gm"):
        tiled(key).tofile(f)
    a, b = values("entry.a"), values("entry.b")
    for r in range(128):
        col = array.array("f", [0]) * 10240
        if r < 8:
            for lane in range(64):
                col[lane] = a[lane * 8 + r]
                col[5120 + lane] = a[(64 + lane) * 8 + r]
        col.tofile(f)
    for r in range(128):
        row = b[r * 64:(r + 1) * 64] if r < 8 else array.array("f", [0]) * 64
        (row * 80).tofile(f)
    tiled("entry.w1.out").tofile(f)
    for key in ("lora_g.w1.x", "lora_g.w1.base"):
        values(key).tofile(f)
    a, b, scale = values("lora_g.a"), values("lora_g.b"), values("lora.scale")[0]
    assert scale == 2.0, scale
    for group in range(2):
        array.array("f", (a[group * 512 + i * 8 + r] for r in range(8) for i in range(64))).tofile(f)
        b[group * 256:(group + 1) * 256].tofile(f)
    values("lora_g.w1.trainer").tofile(f)
