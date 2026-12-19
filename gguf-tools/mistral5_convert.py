#!/usr/bin/env python3
"""Convert Mistral 5 (Nano / Flash) checkpoints to ds4 GGUF, or build a
synthetic MISTRAL5_MINI GGUF + independent reference logits for parity tests.

Supports:
  1. Real Mistral consolidated checkpoints (params.json + *.safetensors + tekken.json)
     for Mistral 5 Nano (dim=3072, 44 fused blocks) and Flash (dim=5632, 56 blocks).
  2. Synthetic Mini (--synthetic-mini) with deterministic weights covering every
     Mistral 5 block type (M, -, *E, ME), wide residual (3 streams), Gated
     DeltaProduct (n_h=3, conv_k=4, Mamba2 gated RMSNorm), NoPE MQA + optional
     DSA indexer, Latent Shortcut MoE (normalized sigmoid, score/logit bias
     space), clamped Squared ReLU, and Tekken tokenizer.
"""

from __future__ import annotations

import argparse
import array
import base64
import ctypes
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_UINT32 = 4
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_UINT64 = 10

QTYPE_F32 = 0
QTYPE_F16 = 1
QTYPE_Q8_0 = 8
QTYPE_Q2_K = 10
QTYPE_Q4_K = 12
QTYPE_IQ2_XXS = 16
QTYPE_BF16 = 30
QTYPE_MXFP4 = 39

QTYPE_BY_NAME = {
    "f32": QTYPE_F32,
    "f16": QTYPE_F16,
    "bf16": QTYPE_BF16,
    "q8_0": QTYPE_Q8_0,
    "mxfp4": QTYPE_MXFP4,
    "q4_k": QTYPE_Q4_K,
    "q2_k": QTYPE_Q2_K,
    "iq2_xxs": QTYPE_IQ2_XXS,
}

QTYPE_LAYOUT = {
    QTYPE_F32: (1, 4),
    QTYPE_F16: (1, 2),
    QTYPE_BF16: (1, 2),
    QTYPE_Q8_0: (32, 34),
    QTYPE_MXFP4: (32, 17),
    QTYPE_Q4_K: (256, 144),
    QTYPE_Q2_K: (256, 84),
    QTYPE_IQ2_XXS: (256, 66),
}

NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
FLASH_PATTERN = (
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
)
MINI_PATTERN = "M-M*EMEM-"


def fail(msg: str) -> None:
    raise ValueError(msg)


def align_up(val: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return (val + alignment - 1) // alignment * alignment


def prod(vals) -> int:
    r = 1
    for v in vals:
        r *= v
    return r


def qtype_nbytes(qtype: int, shape: tuple[int, ...]) -> int:
    blk, blk_bytes = QTYPE_LAYOUT[qtype]
    if not shape or shape[0] % blk != 0:
        fail(f"shape {shape} incompatible with qtype {qtype} (block={blk})")
    return (shape[0] // blk) * blk_bytes * prod(shape[1:])


# --- GPT-2 byte-to-unicode table (matches ds4.c byte_encode / byte_decode) ---

def build_gpt2_byte_encoder() -> list[str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    out = [""] * 256
    for b, c in zip(bs, cs):
        out[b] = chr(c)
    return out


GPT2_BYTE_ENC = build_gpt2_byte_encoder()


def gpt2_encode_bytes(raw: bytes) -> str:
    return "".join(GPT2_BYTE_ENC[b] for b in raw)


# --- GGUF binary encoding helpers ---

def pack_str(s: str | bytes) -> bytes:
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b


def kv_str(key: str, val: str) -> bytes:
    return pack_str(key) + struct.pack("<I", GGUF_STRING) + pack_str(val)


def kv_u32(key: str, val: int) -> bytes:
    return pack_str(key) + struct.pack("<II", GGUF_UINT32, int(val))


def kv_f32(key: str, val: float) -> bytes:
    return pack_str(key) + struct.pack("<If", GGUF_FLOAT32, float(val))


def kv_str_array(key: str, vals: list[str]) -> bytes:
    parts = [pack_str(key), struct.pack("<IIQ", GGUF_ARRAY, GGUF_STRING, len(vals))]
    parts.extend(pack_str(v) for v in vals)
    return b"".join(parts)


# --- Hybrid layer pattern parser (matches ml5_private/config.py) ---

def parse_hybrid_pattern(pattern: str) -> list[dict]:
    """Parse Megatron sublayer string into fused blocks with checkpoint layer_ids.

    Adjacent mixer ('M' or '*') + 'E' fuse into one block at layer_id = pos,
    leaving a gap at pos + 1. Standalone 'M', '*', or '-' form a single block.
    """
    blocks = []
    pos = 0
    n = len(pattern)
    while pos < n:
        ch = pattern[pos]
        if ch in ("M", "*"):
            if pos + 1 < n and pattern[pos + 1] == "E":
                blocks.append({
                    "blk": len(blocks),
                    "layer_id": pos,
                    "mixer": ch,
                    "ffn": "E",
                })
                pos += 2
            else:
                blocks.append({
                    "blk": len(blocks),
                    "layer_id": pos,
                    "mixer": ch,
                    "ffn": None,
                })
                pos += 1
        elif ch == "-":
            blocks.append({
                "blk": len(blocks),
                "layer_id": pos,
                "mixer": None,
                "ffn": "-",
            })
            pos += 1
        else:
            fail(f"invalid hybrid_layer_pattern char {ch!r} at pos {pos}")
    return blocks


# --- Quantizer wrapper (optional libds4quants + pure-Python F32/BF16/F16) ---

def f32_to_bf16_bytes(vals) -> bytes:
    if isinstance(vals, array.array):
        raw = vals.tobytes()
    else:
        raw = struct.pack(f"<{len(vals)}f", *vals)
    u32 = array.array("I")
    u32.frombytes(raw)
    out = array.array("H")
    for bits in u32:
        # round-to-nearest-even BF16
        lsb = (bits >> 16) & 1
        rounded = (bits + 0x7FFF + lsb) >> 16
        out.append(rounded & 0xFFFF)
    return out.tobytes()


def f32_to_f16_bytes(vals) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


_MXFP4_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MXFP4_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _mxfp4_nibble(v: float) -> int:
    sign = 8 if v < 0.0 else 0
    a = -v if v < 0.0 else v
    idx = 0
    for mid in _MXFP4_MIDS:
        if a >= mid:
            idx += 1
        else:
            break
    return sign | idx


def f32_to_mxfp4_bytes(arr: array.array) -> bytes:
    """Encode FP32 array (length multiple of 32) into GGML/ds4 MXFP4 blocks (17B / 32 floats)."""
    n = len(arr)
    if n % 32 != 0:
        fail(f"MXFP4 requires multiple of 32 elements, got {n}")
    out = bytearray((n // 32) * 17)
    o = 0
    for b in range(0, n, 32):
        amax = 0.0
        for i in range(b, b + 32):
            v = abs(arr[i])
            if v > amax:
                amax = v
        if amax == 0.0:
            e = 0
            inv_d = 0.0
        else:
            exp = math.ceil(math.log2(amax / 6.0))
            e = max(0, min(254, 127 + exp))
            d = math.ldexp(1.0, e - 127) if e > 0 else math.ldexp(1.0, -127)
            inv_d = 1.0 / d
        out[o] = e
        o += 1
        for j in range(16):
            lo = _mxfp4_nibble(arr[b + j] * inv_d)
            hi = _mxfp4_nibble(arr[b + 16 + j] * inv_d)
            out[o + j] = lo | (hi << 4)
        o += 16
    return bytes(out)


class QuantsLib:
    def __init__(self, lib_path: str | None = None):
        if lib_path is None:
            here = os.path.dirname(os.path.abspath(__file__))
            ext = "dylib" if sys.platform == "darwin" else "so"
            lib_path = os.path.join(here, f"libds4quants.{ext}")
        self.lib_path = lib_path
        self._lib = None

    def _ensure_lib(self):
        if self._lib is not None:
            return self._lib
        if not os.path.exists(self.lib_path):
            fail(
                f"Quantizer shared library not found at {self.lib_path}. "
                f"Run `make -C gguf-tools quants-shared` first."
            )
        lib = ctypes.CDLL(self.lib_path)
        lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
        lib.ds4q_quantize_init.restype = None
        lib.ds4q_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ds4q_quantize_chunk.restype = ctypes.c_size_t
        lib.ds4q_quantize_raw_mt.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.ds4q_quantize_raw_mt.restype = ctypes.c_size_t
        lib.ds4q_repack_mxfp4_raw_mt.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.ds4q_repack_mxfp4_raw_mt.restype = ctypes.c_size_t
        lib.ds4q_iq2_expert.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
        lib.ds4q_iq2_expert.restype = ctypes.c_size_t
        lib.ds4q_mistral5_refine.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.ds4q_mistral5_refine.restype = ctypes.c_bool
        self._lib = lib
        return lib

    def iq2_expert(self, values: bytes, shape: tuple[int, ...]) -> bytes:
        ncols, nrows = shape
        if len(values) != nrows * ncols * 4:
            fail("Incorrect FP32 expert size")
        nbytes = qtype_nbytes(QTYPE_IQ2_XXS, shape)
        out = ctypes.create_string_buffer(nbytes)
        if self._ensure_lib().ds4q_iq2_expert(values, out, nrows, ncols) != nbytes:
            fail("IQ2 expert quantization failed")
        return out.raw

    def refine_expert(self, values: bytes, shape: tuple[int, int], qtype: int,
                      encoded: bytes, pc: bytes) -> bytes:
        cols, rows = shape
        if (len(pc) != 4 * cols * 4 or len(values) != rows * cols * 4 or
                len(encoded) != qtype_nbytes(qtype, shape)):
            fail("Invalid calibration input dimensions")
        out = ctypes.create_string_buffer(encoded, len(encoded))
        if not self._ensure_lib().ds4q_mistral5_refine(qtype, values, out, rows, cols, pc):
            fail("Mistral 5 expert calibration failed")
        return out.raw

    def repack_mxfp4_raw_mt(
        self,
        codes: bytes,
        scales: bytes,
        shape: tuple[int, ...],
        qtype: int,
        n_threads: int = 16,
    ) -> bytes:
        size = prod(shape)
        if len(codes) != size // 2 or len(scales) != size // 32:
            fail("Incorrect packed MXFP4 payload size")
        out = ctypes.create_string_buffer(qtype_nbytes(qtype, shape))
        self._repack_mxfp4_into(codes, scales, out, shape, qtype, n_threads)
        return out.raw

    def _repack_mxfp4_into(self, codes, scales, out, shape, qtype, n_threads) -> int:
        ncols, nrows = shape[0], prod(shape[1:])
        nbytes = qtype_nbytes(qtype, shape)
        blocks = nrows * (ncols // 32)
        if (ncols % 32 or memoryview(codes).nbytes < blocks * 16 or
                memoryview(scales).nbytes < blocks or len(out) < nbytes):
            fail(f"Invalid MXFP4 buffers for shape {shape}")
        written = self._ensure_lib().ds4q_repack_mxfp4_raw_mt(
            qtype, codes, scales, out, nrows, ncols, n_threads,
        )
        if written != nbytes:
            fail(f"ds4q_repack_mxfp4_raw_mt wrote {written} bytes, expected {nbytes}")
        return written

    def encode_raw_mt(self, raw: bytes, src_dtype: str, shape: tuple[int, ...], qtype: int, n_threads: int = 16) -> bytes:
        fmt_map = {"F32": 0, "F16": 1, "BF16": 2}
        if src_dtype not in fmt_map:
            fail(f"Unsupported safetensors dtype {src_dtype}")
        src_fmt = fmt_map[src_dtype]
        if len(raw) != prod(shape) * (4 if src_fmt == 0 else 2):
            fail("Incorrect dense tensor payload size")
        if (src_fmt == 0 and qtype == QTYPE_F32) or (src_fmt == 1 and qtype == QTYPE_F16) or (src_fmt == 2 and qtype == QTYPE_BF16):
            return raw
        lib = self._ensure_lib()
        ncols = shape[0]
        nrows = prod(shape[1:]) if len(shape) > 1 else 1
        nbytes = qtype_nbytes(qtype, shape)
        out = bytearray(nbytes)
        out_buf = (ctypes.c_char * nbytes).from_buffer(out)
        written = lib.ds4q_quantize_raw_mt(
            qtype,
            src_fmt,
            ctypes.c_char_p(raw),
            ctypes.cast(out_buf, ctypes.c_void_p),
            nrows,
            ncols,
            n_threads,
        )
        if written != nbytes:
            fail(f"ds4q_quantize_raw_mt wrote {written} bytes, expected {nbytes}")
        return bytes(out)

    def encode_f32_array(self, arr: array.array, shape: tuple[int, ...], qtype: int) -> bytes:
        if qtype == QTYPE_F32:
            return arr.tobytes()
        if qtype == QTYPE_BF16:
            return f32_to_bf16_bytes(arr)
        if qtype == QTYPE_F16:
            return f32_to_f16_bytes(arr)
        if qtype == QTYPE_MXFP4:
            return f32_to_mxfp4_bytes(arr)
        if qtype == QTYPE_IQ2_XXS:
            stride = shape[0] * shape[1]
            return b"".join(self.iq2_expert(arr[i:i+stride].tobytes(), shape[:2])
                            for i in range(0, len(arr), stride))
        lib = self._ensure_lib()
        n_per_row = shape[0]
        nrows = prod(shape[1:]) if len(shape) > 1 else 1
        nbytes = qtype_nbytes(qtype, shape)
        buf = (ctypes.c_uint8 * nbytes)()
        addr, _ = arr.buffer_info()
        src_ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))
        written = lib.ds4q_quantize_chunk(
            qtype, src_ptr, ctypes.cast(buf, ctypes.c_void_p), 0, nrows, n_per_row, None
        )
        if written != nbytes:
            fail(f"ds4q_quantize_chunk wrote {written} bytes, expected {nbytes}")
        return bytes(buf)


# --- GGUF writer ---

class GGUFWriter:
    def __init__(self):
        self.kvs: list[bytes] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_str(self, key: str, val: str) -> None:
        self.kvs.append(kv_str(key, val))

    def add_u32(self, key: str, val: int) -> None:
        self.kvs.append(kv_u32(key, val))

    def add_f32(self, key: str, val: float) -> None:
        self.kvs.append(kv_f32(key, val))

    def add_str_array(self, key: str, vals: list[str]) -> None:
        self.kvs.append(kv_str_array(key, vals))

    def add_tensor(self, name: str, shape: tuple[int, ...], qtype: int, payload: bytes) -> None:
        expected = qtype_nbytes(qtype, shape)
        if len(payload) != expected:
            fail(f"tensor {name} payload size {len(payload)} != expected {expected} for shape {shape} qtype {qtype}")
        self.tensors.append((name, shape, qtype, payload))

    def write(self, path: str) -> None:
        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs))
        for kv in self.kvs:
            header += kv
        offset = 0
        offsets = []
        for name, shape, qtype, payload in self.tensors:
            offset = align_up(offset, GGUF_ALIGNMENT)
            offsets.append(offset)
            header += pack_str(name)
            header += struct.pack("<I", len(shape))
            for d in shape:
                header += struct.pack("<Q", d)
            header += struct.pack("<IQ", qtype, offset)
            offset += len(payload)

        data_start = align_up(len(header), GGUF_ALIGNMENT)
        with open(path, "wb") as fp:
            fp.write(header)
            if data_start > len(header):
                fp.write(b"\x00" * (data_start - len(header)))
            cur = 0
            for (_, _, _, payload), off in zip(self.tensors, offsets):
                if off > cur:
                    fp.write(b"\x00" * (off - cur))
                    cur = off
                fp.write(payload)
                cur += len(payload)


# --- Safetensors reader (pure Python stdlib, supports sharded checkpoints) ---

class SafetensorsStore:
    def __init__(self, src_dir: str):
        self.src_dir = src_dir
        self.index: dict[str, tuple[str, dict, int]] = {}
        self._fps: dict[str, object] = {}
        files = sorted(glob.glob(os.path.join(src_dir, "*.safetensors")))
        if not files:
            fail(f"No .safetensors files found in {src_dir}")
        for path in files:
            fp = open(path, "rb")
            self._fps[path] = fp
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
            base = 8 + hdr_len
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (path, v, base)

    def close(self) -> None:
        for fp in self._fps.values():
            fp.close()
        self._fps.clear()

    def has(self, key: str) -> bool:
        return key in self.index

    def info(self, key: str) -> dict:
        if key not in self.index:
            fail(f"Missing tensor in safetensors: {key}")
        return self.index[key][1]

    def read_raw(self, key: str) -> tuple[bytes, str, list[int]]:
        path, info, base = self.index[key]
        dtype = info["dtype"]
        shape = list(info["shape"])
        start, end = info["data_offsets"]
        fp = self._fps[path]
        fp.seek(base + start)
        raw = fp.read(end - start)
        if len(raw) != end - start:
            fail(f"{key}: short read from {path}")
        return raw, dtype, shape

    def read_packed_into(self, key: str, shape: list[int], dtypes: tuple[str, ...], dst) -> None:
        info = self.info(key)
        if info["dtype"] not in dtypes or info["shape"] != shape:
            fail(f"{key}: expected {'/'.join(dtypes)} {shape}, got {info['dtype']} {info['shape']}")
        path, _, base = self.index[key]
        start, end = info["data_offsets"]
        if start < 0 or end - start != len(dst):
            fail(f"{key}: invalid data offsets {start}:{end} for {len(dst)} bytes")
        fp = self._fps[path]
        fp.seek(base + start)
        if fp.readinto(dst) != len(dst):
            fail(f"{key}: short read from {path}")

    def read_f32(self, key: str) -> tuple[array.array, list[int]]:
        raw, dtype, shape = self.read_raw(key)
        if dtype == "F32":
            arr = array.array("f")
            arr.frombytes(raw)
            return arr, shape
        if dtype == "BF16":
            u16 = array.array("H")
            u16.frombytes(raw)
            u32 = array.array("I", ((v << 16) for v in u16))
            arr = array.array("f")
            arr.frombytes(u32.tobytes())
            return arr, shape
        if dtype == "F16":
            n = len(raw) // 2
            vals = struct.unpack(f"<{n}e", raw)
            return array.array("f", vals), shape
        fail(f"Unsupported safetensors dtype {dtype} for {key}")


# --- Tekken tokenizer loader ---

def load_tekken_tokens(path: str, vocab_size: int) -> tuple[list[str], int]:
    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    cfg = data.get("config", {})
    num_special = int(cfg.get("default_num_special_tokens", 1000))
    tokens = [f"<SPECIAL_{i}>" for i in range(vocab_size)]
    for st in data.get("special_tokens", []):
        rank = int(st["rank"])
        if 0 <= rank < vocab_size:
            tokens[rank] = st["token_str"]
    for entry in data.get("vocab", []):
        rank = int(entry["rank"]) + num_special
        if rank >= vocab_size:
            continue
        tb = entry.get("token_bytes")
        if tb is not None:
            raw = base64.b64decode(tb)
            tokens[rank] = gpt2_encode_bytes(raw)
        elif entry.get("token_str") is not None:
            tokens[rank] = gpt2_encode_bytes(entry["token_str"].encode("utf-8"))
    return tokens, num_special


def build_synthetic_tekken_tokens(vocab_size: int = 1024, num_special: int = 64) -> tuple[list[str], int]:
    """Build a valid Tekken-style byte-level BPE vocabulary for MISTRAL5_MINI.

    Ranks [0..num_special-1] are special tokens (matching real Tekken special IDs
    where applicable: 0=<unk>, 1=<s>, 2=</s>, 3=[INST], 4=[/INST], 10=[IMG],
    11=<pad>, 12=[IMG_BREAK], 13=[IMG_END], 17=[SYSTEM_PROMPT], 18=[/SYSTEM_PROMPT],
    34=[THINK], 35=[/THINK]).
    Ranks [num_special..num_special+255] are the 256 single bytes.
    Remaining ranks are common multi-byte ASCII words/subwords for BPE merges.
    """
    tokens = [f"<SPECIAL_{i}>" for i in range(vocab_size)]
    specials = {
        0: "<unk>",
        1: "<s>",
        2: "</s>",
        3: "[INST]",
        4: "[/INST]",
        5: "[AVAILABLE_TOOLS]",
        6: "[/AVAILABLE_TOOLS]",
        7: "[TOOL_RESULTS]",
        8: "[/TOOL_RESULTS]",
        9: "[TOOL_CALLS]",
        10: "[IMG]",
        11: "<pad>",
        12: "[IMG_BREAK]",
        13: "[IMG_END]",
        17: "[SYSTEM_PROMPT]",
        18: "[/SYSTEM_PROMPT]",
        32: "[ARGS]",
        34: "[THINK]",
        35: "[/THINK]",
        36: "[MODEL_SETTINGS]",
        37: "[/MODEL_SETTINGS]",
    }
    for idx, tok in specials.items():
        if idx < num_special:
            tokens[idx] = tok
    for b in range(256):
        tokens[num_special + b] = gpt2_encode_bytes(bytes([b]))
    extra_pieces = [
        b"th", b"he", b"in", b"er", b"an", b"re", b"on", b"at", b"en", b"nd",
        b"ti", b"es", b"or", b"te", b"of", b"ed", b"is", b"it", b"al", b"ar",
        b"st", b"to", b"nt", b"ng", b"se", b"ha", b"as", b"ou", b"io", b"le",
        b"the", b"and", b"ing", b"ion", b"tio", b"ent", b"for", b"her", b"ter",
        b"Hello", b" world", b"Mistral", b" the", b" is", b" a", b" to", b" of",
        b" in", b" and", b" that", b" for", b" it", b" on", b" with", b" you",
    ]
    next_id = num_special + 256
    used = set(tokens[:next_id])
    for piece in extra_pieces:
        if next_id >= vocab_size:
            break
        enc = gpt2_encode_bytes(piece)
        if enc not in used:
            tokens[next_id] = enc
            used.add(enc)
            next_id += 1
    while next_id < vocab_size:
        tokens[next_id] = gpt2_encode_bytes(f"tok{next_id}".encode("ascii"))
        next_id += 1
    return tokens, num_special


# --- Common metadata writer ---

def write_mistral5_metadata(
    w: GGUFWriter,
    cfg: dict,
    tokens: list[str],
    num_special: int,
) -> None:
    blocks = parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    w.add_str("general.architecture", "mistral5")
    w.add_str("general.name", cfg["name"])
    w.add_str("mistral5.variant", cfg["variant"])
    w.add_str("mistral5.hybrid_layer_pattern", cfg["hybrid_layer_pattern"])
    w.add_u32("mistral5.block_count", len(blocks))
    w.add_u32("mistral5.embedding_length", cfg["dim"])
    w.add_u32("mistral5.feed_forward_length", cfg["hidden_dim"])
    w.add_u32("mistral5.context_length", cfg["context_length"])
    w.add_u32("mistral5.attention.head_count", cfg["n_heads"])
    w.add_u32("mistral5.attention.head_count_kv", cfg["n_kv_heads"])
    w.add_u32("mistral5.attention.key_length", cfg["head_dim"])
    w.add_u32("mistral5.attention.value_length", cfg["head_dim"])
    w.add_f32("mistral5.attention.layer_norm_rms_epsilon", cfg["norm_eps"])
    w.add_u32("mistral5.wide_residual.count", cfg["wide_residual_count"])
    w.add_f32("mistral5.wide_residual.max_forget", cfg["wide_residual_max_forget"])
    w.add_u32("mistral5.gdp.qk_head_count", cfg["gdp_qk_heads"])
    w.add_u32("mistral5.gdp.v_head_count", cfg["gdp_v_heads"])
    w.add_u32("mistral5.gdp.qk_head_dim", cfg["gdp_qk_head_dim"])
    w.add_u32("mistral5.gdp.v_head_dim", cfg["gdp_v_head_dim"])
    w.add_u32("mistral5.gdp.conv_kernel", cfg["gdp_conv_kernel"])
    w.add_u32("mistral5.gdp.num_householder", cfg["gdp_num_householder"])
    w.add_f32("mistral5.gdp.decay_lower_bound", cfg["gdp_decay_lower_bound"])
    w.add_u32("mistral5.expert_count", cfg["n_experts"])
    w.add_u32("mistral5.expert_used_count", cfg["top_k"])
    w.add_u32("mistral5.expert_shared_count", cfg["n_shared_experts"])
    w.add_u32("mistral5.expert_latent_dim", cfg["expert_latent_dim"])
    w.add_u32("mistral5.expert_feed_forward_length", cfg["expert_hidden_dim"])
    w.add_f32("mistral5.expert_weight_scale", cfg["routed_scale"])
    w.add_str("mistral5.router_bias_space", cfg["router_bias_space"])
    w.add_f32("mistral5.squared_relu_tanh_clamp_scale", cfg["sqrelu_clamp"])
    w.add_u32("mistral5.dsa.head_count", cfg.get("dsa_n_heads", 0))
    w.add_u32("mistral5.dsa.head_dim", cfg.get("dsa_head_dim", 0))
    w.add_u32("mistral5.dsa.top_k", cfg.get("dsa_top_k", 0))
    w.add_u32("mistral5.nextn_predict_layers", cfg.get("n_nextn_predict", 0))

    # Tokenizer metadata (Tekken)
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str("tokenizer.ggml.pre", "tekken")
    w.add_u32("tokenizer.ggml.tekken_special_count", num_special)
    w.add_u32("tokenizer.ggml.bos_token_id", 1)
    w.add_u32("tokenizer.ggml.eos_token_id", 2)
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_str_array("tokenizer.ggml.merges", [])


# --- Real checkpoint converter ---

def parse_checkpoint_config(src_dir: str) -> dict:
    params_path = os.path.join(src_dir, "params.json")
    if not os.path.exists(params_path):
        fail(f"params.json not found in {src_dir}")
    with open(params_path, "r", encoding="utf-8") as fp:
        p = json.load(fp)
    dim = int(p["dim"])
    if dim == 3072:
        variant = "nano"
        name = "Mistral 5 Nano"
        default_pattern = NANO_PATTERN
    elif dim == 5632:
        variant = "flash"
        name = "Mistral 5 Flash"
        default_pattern = FLASH_PATTERN
    elif dim == 128:
        variant = "mini"
        name = "Mistral 5 Mini"
        default_pattern = MINI_PATTERN
    else:
        fail(f"Unsupported Mistral 5 dim={dim} (expected 3072 for Nano, 5632 for Flash, or 128 for Mini)")

    gdp = p.get("gdp") or p.get("gated_delta_product") or p.get("linear_attention") or {}
    moe = p.get("moe") or {}
    res_cfg = p.get("residual") or {}
    wr = res_cfg.get("wide_residual") or p.get("wide_residual") or {}
    wr_ret = wr.get("retention") or {}
    wr_max_forget = wr_ret.get("max_forget", wr.get("max_forget", 0.1))
    dsa = p.get("dsa") or {}
    idx = dsa.get("indexer") or dsa
    decay_cfg = gdp.get("decay") or {}
    lb = decay_cfg.get("lower_bound", None) if "lower_bound" in decay_cfg else -20.0

    dsa_n_heads = int(idx.get("n_heads", 0)) if idx else 0
    dsa_head_dim = int(idx.get("head_dim", 0)) if dsa_n_heads > 0 else 0
    dsa_top_k = int(dsa.get("topk", dsa.get("top_k", 0))) if dsa_n_heads > 0 else 0

    return {
        "name": name,
        "variant": variant,
        "mtp": p.get("mtp") or {},
        "dim": dim,
        "vocab_size": int(p.get("vocab_size", 262144)),
        "hidden_dim": int(p["hidden_dim"]),
        "context_length": int(p.get("max_seq_len") or p.get("max_position_embeddings") or 262144),
        "hybrid_layer_pattern": p.get("hybrid_layer_pattern", default_pattern),
        "n_heads": int(p["n_heads"]),
        "n_kv_heads": int(p.get("n_kv_heads", 1)),
        "head_dim": int(p.get("head_dim", 256)),
        "norm_eps": float(p.get("norm_eps", 1e-5)),
        "wide_residual_count": int(wr.get("num_residuals", 3)),
        "wide_residual_max_forget": float(wr_max_forget),
        "gdp_qk_heads": int(gdp.get("n_qk_heads", 24 if dim == 3072 else 40)),
        "gdp_v_heads": int(gdp.get("n_v_heads", 24 if dim == 3072 else 40)),
        "gdp_qk_head_dim": int(gdp.get("qk_head_dim", 128)),
        "gdp_v_head_dim": int(gdp.get("v_head_dim", 64)),
        "gdp_conv_kernel": int(gdp.get("conv_kernel_size", 4)),
        "gdp_num_householder": int(gdp.get("num_householder", 3)),
        "gdp_decay_lower_bound": 0.0 if lb is None else float(lb),
        "n_experts": int(moe.get("num_experts", 512)),
        "top_k": int(moe.get("num_experts_per_tok", 10)),
        "n_shared_experts": int(moe.get("num_shared_experts", 1)),
        "expert_latent_dim": int(moe.get("expert_latent_dim", 768 if dim == 3072 else 1536)),
        "expert_hidden_dim": int(moe.get("expert_hidden_dim", 4096 if dim == 3072 else 7168)),
        "routed_scale": float(moe.get("routed_scale", 3.16)),
        "router_bias_space": str(moe.get("router_bias_space", "score" if dim == 3072 else "logit")),
        "sqrelu_clamp": float(p.get("squared_relu_tanh_clamp_scale", 16.0) or 0.0),
        "dsa_n_heads": dsa_n_heads,
        "dsa_head_dim": dsa_head_dim,
        "dsa_top_k": dsa_top_k,
    }


def transpose_3d_in_out(arr: array.array, n_exp: int, in_dim: int, out_dim: int) -> array.array:
    """Transpose [n_exp, in_dim, out_dim] -> [n_exp, out_dim, in_dim]."""
    out = array.array("f", [0.0]) * (n_exp * out_dim * in_dim)
    for e in range(n_exp):
        eb_in = e * in_dim * out_dim
        eb_out = e * out_dim * in_dim
        for i in range(in_dim):
            row_in = eb_in + i * out_dim
            for o in range(out_dim):
                out[eb_out + o * in_dim + i] = arr[row_in + o]
    return out


class StreamingGGUFWriter:
    """Two-pass streaming GGUF writer: writes header first, then streams each
    tensor's bytes directly to disk without buffering multi-GB checkpoints in RAM."""

    def __init__(self):
        self.kvs: list[bytes] = []
        self.plan: list[tuple[str, tuple[int, ...], int, int, object]] = []

    def add_str(self, key: str, val: str) -> None:
        self.kvs.append(kv_str(key, val))

    def add_u32(self, key: str, val: int) -> None:
        self.kvs.append(kv_u32(key, val))

    def add_f32(self, key: str, val: float) -> None:
        self.kvs.append(kv_f32(key, val))

    def add_str_array(self, key: str, vals: list[str]) -> None:
        self.kvs.append(kv_str_array(key, vals))

    def plan_tensor(self, name: str, shape: tuple[int, ...], qtype: int, writer_fn) -> None:
        nbytes = qtype_nbytes(qtype, shape)
        self.plan.append((name, shape, qtype, nbytes, writer_fn))

    def write(self, path: str) -> int:
        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self.plan), len(self.kvs))
        for kv in self.kvs:
            header += kv
        offset = 0
        offsets = []
        for name, shape, qtype, nbytes, _ in self.plan:
            offset = align_up(offset, GGUF_ALIGNMENT)
            offsets.append(offset)
            header += pack_str(name)
            header += struct.pack("<I", len(shape))
            for d in shape:
                header += struct.pack("<Q", d)
            header += struct.pack("<IQ", qtype, offset)
            offset += nbytes

        data_start = align_up(len(header), GGUF_ALIGNMENT)
        total_bytes = data_start + offset
        print(
            f"Streaming {len(self.plan)} tensors -> {path} "
            f"(header={data_start / (1 << 20):.1f} MiB, total={total_bytes / (1 << 30):.2f} GiB)",
            flush=True,
        )
        with open(path, "wb", buffering=16 * 1024 * 1024) as fp:
            fp.write(header)
            if data_start > len(header):
                fp.write(b"\x00" * (data_start - len(header)))
            cur = 0
            for idx, (name, _, _, expected_nbytes, writer_fn) in enumerate(self.plan):
                off = offsets[idx]
                if off > cur:
                    fp.write(b"\x00" * (off - cur))
                    cur = off
                written = writer_fn(fp)
                if written != expected_nbytes:
                    fail(f"tensor {name} streamed {written} bytes, expected {expected_nbytes}")
                cur += written
        return total_bytes


def latent_components(path: str, width: int) -> bytes:
    """Approximate the second moment by four directions and a spherical remainder."""
    import numpy as np
    raw = np.fromfile(path, dtype="<f4")
    if (os.path.getsize(path) != raw.nbytes or len(raw) % width or
            len(raw) < 5 * width or not np.isfinite(raw).all()):
        fail(f"{path}: expected at least five complete, finite latent rows")
    x = raw.reshape(-1, width).astype("float64")
    h = x.T @ x / len(x)
    s, v = np.linalg.eigh(h)
    # A small isotropic penalty protects directions missing from a short trace.
    noise = s[:-4].sum() + 0.06 * h.trace()
    if not noise > 0:
        fail(f"{path}: empty calibration signal")
    gain = np.sqrt(np.maximum(s[-4:], 0) * width / noise)
    return (v[:, -4:] * gain).T.astype("float32").tobytes()


def expert_format(up: int, down: int | None, is_down: bool) -> int:
    if not is_down:
        return up
    if down is not None:
        return down
    return QTYPE_Q2_K if up == QTYPE_IQ2_XXS else up


def _write_packed_experts(fp, store, ql, lp, wname, shape, qtype, n_threads, pc=None) -> int:
    cols, rows, experts = shape
    per_expert = qtype == QTYPE_IQ2_XXS or pc is not None
    # Eight Flash experts use about 45 MiB each for packed input and MXFP4 output.
    batch = min(experts, min(n_threads, 64) if per_expert else 8)
    code_shape = [rows, cols // 2]
    scale_shape = [rows, cols // 32]
    codes = (ctypes.c_uint8 * prod(code_shape) * batch)()
    scales = (ctypes.c_uint8 * prod(scale_shape) * batch)()
    if not per_expert:
        out = ctypes.create_string_buffer(qtype_nbytes(qtype, (cols, rows, batch)))

    def encode_packed(i):
        dims = (cols, rows)
        values = ql.repack_mxfp4_raw_mt(codes[i], scales[i], dims, QTYPE_F32, 1)
        encoded = (ql.iq2_expert(values, dims) if qtype == QTYPE_IQ2_XXS else
                   ql.encode_raw_mt(values, "F32", dims, qtype, 1))
        if pc is not None:
            encoded = ql.refine_expert(values, dims, qtype, encoded, pc)
        return encoded

    written = 0
    for start in range(0, experts, batch):
        count = min(batch, experts - start)
        for i in range(count):
            key = f"{lp}.experts.{start + i}.{wname}.weight"
            store.read_packed_into(key, code_shape, ("U8", "I8"), codes[i])
            store.read_packed_into(key + "_scale", scale_shape, ("U8",), scales[i])
        if per_expert:
            with ThreadPoolExecutor(max_workers=batch) as pool:
                for encoded in pool.map(encode_packed, range(count)):
                    written += fp.write(encoded)
        else:
            size = ql._repack_mxfp4_into(codes, scales, out, (cols, rows, count), qtype, n_threads)
            written += fp.write(memoryview(out)[:size])
    return written


def convert_checkpoint(
    src_dir: str,
    out_path: str,
    dense_qtype: int,
    expert_qtype: int,
    lib_path: str | None,
    tokenizer_path: str | None = None,
    n_threads: int = 16,
    down_qtype: int | None = None,
    calibration_dir: str | None = None,
) -> None:
    cfg = parse_checkpoint_config(src_dir)
    store = SafetensorsStore(src_dir)
    ql = QuantsLib(lib_path)

    tekken_path = tokenizer_path if tokenizer_path else os.path.join(src_dir, "tekken.json")
    if not os.path.exists(tekken_path):
        fail(f"tekken.json not found at {tekken_path} (pass --tokenizer <path>)")
    tokens, num_special = load_tekken_tokens(tekken_path, cfg["vocab_size"])

    blocks = parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    # A missing shard must not silently turn a release with a predictor
    # into a valid-looking GGUF without it. Older exports may have the
    # tensors but no MTP entry in params.json, so keep detecting them.
    mtp = cfg["mtp"]
    layers = int(mtp.get("n_layers", 0))
    if layers not in (0, 1):
        fail(f"Unsupported Mistral MTP layer count {layers}")
    has_real_mtp = store.has("mtp_linear.weight") and store.has("mtp_layers.0.ffn_norm.weight")
    if layers and not has_real_mtp:
        fail("params.json declares MTP but the predictor weights are missing or incomplete")
    has_synth_mtp = store.has("mtp.eh_proj.weight")
    if has_real_mtp or has_synth_mtp:
        cfg["n_nextn_predict"] = 1
    w = StreamingGGUFWriter()
    write_mistral5_metadata(w, cfg, tokens, num_special)

    pcs = {}
    if calibration_dir:
        if expert_qtype not in (QTYPE_IQ2_XXS, QTYPE_Q2_K):
            fail("Calibration needs an IQ2_XXS or Q2_K up projection")
        # Validate all traces before starting a large conversion. The MTP
        # predictor is absent from ordinary prefill and has no trace.
        for b in blocks:
            if b["ffn"] == "E":
                idx = b["blk"]
                path = os.path.join(calibration_dir, f"{idx}.act")
                pcs[f"blk.{idx}.ffn_up_exps.weight"] = latent_components(path, cfg["expert_latent_dim"])
        w.add_str("mistral5.calibration", "four latent principal components")
    elif expert_qtype == QTYPE_IQ2_XXS:
        w.add_str("mistral5.calibration", "per-expert weight energy")

    def pick_key(*candidates: str) -> str:
        for k in candidates:
            if store.has(k):
                return k
        fail(f"None of candidate keys found: {candidates}")

    def plan_dense(gguf_name: str, src_key: str, qtype: int, expect_shape_gguf: tuple[int, ...]) -> None:
        info = store.info(src_key)
        gguf_shape = tuple(reversed(info["shape"]))
        if gguf_shape != expect_shape_gguf:
            fail(f"{src_key} -> {gguf_name}: got GGUF shape {gguf_shape}, expected {expect_shape_gguf}")

        def _write(fp, _key=src_key, _shape=gguf_shape, _qt=qtype) -> int:
            raw, dtype, _ = store.read_raw(_key)
            payload = ql.encode_raw_mt(raw, dtype, _shape, _qt, n_threads=n_threads)
            fp.write(payload)
            return len(payload)

        w.plan_tensor(gguf_name, gguf_shape, qtype, _write)

    E = cfg["dim"]
    V = cfg["vocab_size"]
    WR = cfg["wide_residual_count"]
    H = cfg["n_heads"]
    HD = cfg["head_dim"]
    QK_DIM = cfg["gdp_qk_heads"] * cfg["gdp_qk_head_dim"]
    V_DIM = cfg["gdp_v_heads"] * cfg["gdp_v_head_dim"]
    NH = cfg["gdp_num_householder"]
    CK = cfg["gdp_conv_kernel"]
    NE = cfg["n_experts"]
    LD = cfg["expert_latent_dim"]
    FE = cfg["expert_hidden_dim"]
    FD = cfg["hidden_dim"]

    # Emit ALL resident/dense tensors FIRST so --ssd-streaming keeps them in a
    # compact prefix of the GGUF, and all streamed routed experts LAST.
    deferred_experts: list[tuple[int, str, str, str, int, int]] = []

    tok_key = pick_key("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight")
    plan_dense("token_embd.weight", tok_key, dense_qtype, (E, V))
    plan_dense("output_wide_read.weight", "wide_residual_readout.read_logit", QTYPE_F32, (WR,))
    plan_dense("output_norm.weight", "norm.weight", QTYPE_F32, (E,))
    plan_dense("output.weight", "output.weight", dense_qtype, (E, V))

    for b in blocks:
        il = b["blk"]
        lid = b["layer_id"]
        lp = f"layers.{lid}"
        if b["mixer"] is not None:
            plan_dense(f"blk.{il}.attn_read.weight", f"{lp}.attention_connection.reader.read_logit", QTYPE_F32, (WR,))
            plan_dense(f"blk.{il}.attn_write.weight", f"{lp}.attention_connection.writer.write_logit", QTYPE_F32, (WR,))
            plan_dense(
                f"blk.{il}.attn_retain.weight",
                f"{lp}.attention_connection.writer.discount.retention_logit",
                QTYPE_F32,
                (WR,),
            )
            plan_dense(f"blk.{il}.attn_norm.weight", f"{lp}.attention_norm.weight", QTYPE_F32, (E,))
            if b["mixer"] == "*":
                plan_dense(f"blk.{il}.attn_q.weight", f"{lp}.attention.wq.weight", dense_qtype, (E, H * HD))
                plan_dense(f"blk.{il}.attn_k.weight", f"{lp}.attention.wk.weight", dense_qtype, (E, cfg["n_kv_heads"] * HD))
                plan_dense(f"blk.{il}.attn_v.weight", f"{lp}.attention.wv.weight", dense_qtype, (E, cfg["n_kv_heads"] * HD))
                plan_dense(f"blk.{il}.attn_output.weight", f"{lp}.attention.wo.weight", dense_qtype, (H * HD, E))
                if cfg["dsa_n_heads"] > 0:
                    ih = cfg["dsa_n_heads"]
                    idim = cfg["dsa_head_dim"]
                    plan_dense(f"blk.{il}.idx_q_norm.weight", f"{lp}.attention.indexer.q_input_norm.weight", QTYPE_F32, (E,))
                    plan_dense(f"blk.{il}.idx_q_norm.bias", f"{lp}.attention.indexer.q_input_norm.bias", QTYPE_F32, (E,))
                    plan_dense(f"blk.{il}.idx_wq_b.weight", f"{lp}.attention.indexer.wq_b.weight", dense_qtype, (E, ih * idim))
                    plan_dense(f"blk.{il}.idx_wk.weight", f"{lp}.attention.indexer.wk.weight", dense_qtype, (E, idim))
                    plan_dense(f"blk.{il}.idx_k_norm.weight", f"{lp}.attention.indexer.k_norm.weight", QTYPE_F32, (idim,))
                    plan_dense(f"blk.{il}.idx_k_norm.bias", f"{lp}.attention.indexer.k_norm.bias", QTYPE_F32, (idim,))
                    plan_dense(f"blk.{il}.idx_weights.weight", f"{lp}.attention.indexer.weights_proj.weight", dense_qtype, (E, ih))
            elif b["mixer"] == "M":
                plan_dense(f"blk.{il}.gdp_q.weight", f"{lp}.attention.wq.weight", dense_qtype, (E, QK_DIM))
                plan_dense(f"blk.{il}.gdp_k.weight", f"{lp}.attention.wk.weight", dense_qtype, (E, NH * QK_DIM))
                plan_dense(f"blk.{il}.gdp_v.weight", f"{lp}.attention.wv.weight", dense_qtype, (E, NH * V_DIM))
                plan_dense(f"blk.{il}.gdp_decay.weight", f"{lp}.attention.w_decay.weight", dense_qtype, (E, cfg["gdp_v_heads"]))
                plan_dense(f"blk.{il}.gdp_beta.weight", f"{lp}.attention.w_beta.weight", dense_qtype, (E, NH * cfg["gdp_v_heads"]))
                plan_dense(f"blk.{il}.gdp_gate.weight", f"{lp}.attention.wo_gate.weight", dense_qtype, (E, V_DIM))
                plan_dense(f"blk.{il}.gdp_out.weight", f"{lp}.attention.wo.weight", dense_qtype, (V_DIM, E))
                plan_dense(f"blk.{il}.gdp_q_conv.weight", f"{lp}.attention.q_conv1d.weight", QTYPE_F32, (CK, QK_DIM))
                plan_dense(f"blk.{il}.gdp_k_conv.weight", f"{lp}.attention.k_conv1d.weight", QTYPE_F32, (CK, NH * QK_DIM))
                plan_dense(f"blk.{il}.gdp_v_conv.weight", f"{lp}.attention.v_conv1d.weight", QTYPE_F32, (CK, NH * V_DIM))
                plan_dense(f"blk.{il}.gdp_a_log.weight", f"{lp}.attention.decay.A_log", QTYPE_F32, (cfg["gdp_v_heads"],))
                plan_dense(f"blk.{il}.gdp_dt_bias.weight", f"{lp}.attention.decay.dt_bias", QTYPE_F32, (cfg["gdp_v_heads"],))
                plan_dense(f"blk.{il}.gdp_o_norm.weight", f"{lp}.attention.o_norm.weight", QTYPE_F32, (V_DIM,))

        if b["ffn"] is not None:
            plan_dense(f"blk.{il}.ffn_read.weight", f"{lp}.ffn_connection.reader.read_logit", QTYPE_F32, (WR,))
            plan_dense(f"blk.{il}.ffn_write.weight", f"{lp}.ffn_connection.writer.write_logit", QTYPE_F32, (WR,))
            plan_dense(
                f"blk.{il}.ffn_retain.weight",
                f"{lp}.ffn_connection.writer.discount.retention_logit",
                QTYPE_F32,
                (WR,),
            )
            plan_dense(f"blk.{il}.ffn_norm.weight", f"{lp}.ffn_norm.weight", QTYPE_F32, (E,))
            if b["ffn"] == "-":
                w1k = pick_key(f"{lp}.ffn.ffn.w1.weight", f"{lp}.ffn.w1.weight")
                w2k = pick_key(f"{lp}.ffn.ffn.w2.weight", f"{lp}.ffn.w2.weight")
                plan_dense(f"blk.{il}.ffn_up.weight", w1k, dense_qtype, (E, FD))
                plan_dense(f"blk.{il}.ffn_down.weight", w2k, dense_qtype, (FD, E))
            elif b["ffn"] == "E":
                sc_rk = pick_key(
                    f"{lp}.shortcut_moe_reader.read_logit",
                    f"{lp}.shortcut_moe_connection.reader.read_logit",
                )
                plan_dense(f"blk.{il}.moe_sc_read.weight", sc_rk, QTYPE_F32, (WR,))
                plan_dense(f"blk.{il}.moe_sc_norm.weight", f"{lp}.shortcut_moe_pre_norm.weight", QTYPE_F32, (E,))
                plan_dense(f"blk.{il}.ffn_gate_inp.weight", f"{lp}.gate.weight", QTYPE_F32, (E, NE))
                plan_dense(f"blk.{il}.ffn_exp_probs_b", f"{lp}.router_biases", QTYPE_F32, (NE,))
                plan_dense(f"blk.{il}.moe_down_proj.weight", f"{lp}.routed_expert_down_proj.weight", dense_qtype, (E, LD))
                plan_dense(f"blk.{il}.moe_up_norm.weight", f"{lp}.routed_expert_norm.weight", QTYPE_F32, (LD,))
                plan_dense(f"blk.{il}.moe_up_proj.weight", f"{lp}.routed_expert_up_proj.weight", dense_qtype, (LD, E))
                plan_dense(f"blk.{il}.ffn_up_shexp.weight", f"{lp}.shared_experts.w1.weight", dense_qtype, (E, FE))
                plan_dense(f"blk.{il}.ffn_down_shexp.weight", f"{lp}.shared_experts.w2.weight", dense_qtype, (FE, E))
                deferred_experts.append((f"blk.{il}.ffn_up_exps.weight", lp, "w1", LD, FE))
                deferred_experts.append((f"blk.{il}.ffn_down_exps.weight", lp, "w2", FE, LD))

    if has_real_mtp:
        mlp = "mtp_layers.0"
        plan_dense("mtp.enorm.weight", "mtp_norm_e.weight", QTYPE_F32, (E,))
        plan_dense("mtp.hnorm.weight", "mtp_norm_h.weight", QTYPE_F32, (E,))
        plan_dense("mtp.eh_proj.weight", "mtp_linear.weight", dense_qtype, (2 * E, E))
        plan_dense("mtp.shared_head_norm.weight", "mtp_norm.weight", QTYPE_F32, (E,))
        if mtp.get("dsa") or store.has(f"{mlp}.attention.wq.weight"):
            plan_dense("mtp.attn_norm.weight", f"{mlp}.attention_norm.weight", QTYPE_F32, (E,))
            plan_dense("mtp.attn_q.weight", f"{mlp}.attention.wq.weight", dense_qtype, (E, H * HD))
            plan_dense("mtp.attn_k.weight", f"{mlp}.attention.wk.weight", dense_qtype, (E, cfg["n_kv_heads"] * HD))
            plan_dense("mtp.attn_v.weight", f"{mlp}.attention.wv.weight", dense_qtype, (E, cfg["n_kv_heads"] * HD))
            plan_dense("mtp.attn_output.weight", f"{mlp}.attention.wo.weight", dense_qtype, (H * HD, E))
            if cfg["dsa_n_heads"] > 0 and (mtp.get("dsa") or store.has(f"{mlp}.attention.indexer.wq_b.weight")):
                ih = cfg["dsa_n_heads"]
                idim = cfg["dsa_head_dim"]
                plan_dense("mtp.idx_q_norm.weight", f"{mlp}.attention.indexer.q_input_norm.weight", QTYPE_F32, (E,))
                plan_dense("mtp.idx_q_norm.bias", f"{mlp}.attention.indexer.q_input_norm.bias", QTYPE_F32, (E,))
                plan_dense("mtp.idx_wq_b.weight", f"{mlp}.attention.indexer.wq_b.weight", dense_qtype, (E, ih * idim))
                plan_dense("mtp.idx_wk.weight", f"{mlp}.attention.indexer.wk.weight", dense_qtype, (E, idim))
                plan_dense("mtp.idx_k_norm.weight", f"{mlp}.attention.indexer.k_norm.weight", QTYPE_F32, (idim,))
                plan_dense("mtp.idx_k_norm.bias", f"{mlp}.attention.indexer.k_norm.bias", QTYPE_F32, (idim,))
                plan_dense("mtp.idx_weights.weight", f"{mlp}.attention.indexer.weights_proj.weight", dense_qtype, (E, ih))
        plan_dense("mtp.ffn_norm.weight", f"{mlp}.ffn_norm.weight", QTYPE_F32, (E,))
        if mtp.get("shortcut_moe") or store.has(f"{mlp}.shortcut_moe_pre_norm.weight"):
            plan_dense("mtp.moe_sc_norm.weight", f"{mlp}.shortcut_moe_pre_norm.weight", QTYPE_F32, (E,))
        if mtp.get("is_moe") or store.has(f"{mlp}.gate.weight"):
            plan_dense("mtp.ffn_gate_inp.weight", f"{mlp}.gate.weight", QTYPE_F32, (E, NE))
            plan_dense("mtp.ffn_exp_probs_b", f"{mlp}.router_biases", QTYPE_F32, (NE,))
            plan_dense("mtp.moe_down_proj.weight", f"{mlp}.routed_expert_down_proj.weight", dense_qtype, (E, LD))
            plan_dense("mtp.moe_up_norm.weight", f"{mlp}.routed_expert_norm.weight", QTYPE_F32, (LD,))
            plan_dense("mtp.moe_up_proj.weight", f"{mlp}.routed_expert_up_proj.weight", dense_qtype, (LD, E))
            plan_dense("mtp.ffn_up_shexp.weight", f"{mlp}.shared_experts.w1.weight", dense_qtype, (E, FE))
            plan_dense("mtp.ffn_down_shexp.weight", f"{mlp}.shared_experts.w2.weight", dense_qtype, (FE, E))
            deferred_experts.append(("mtp.ffn_up_exps.weight", mlp, "w1", LD, FE))
            deferred_experts.append(("mtp.ffn_down_exps.weight", mlp, "w2", FE, LD))
        else:
            w1k = pick_key(f"{mlp}.feed_forward.w1.weight", f"{mlp}.ffn.ffn.w1.weight", f"{mlp}.ffn.w1.weight")
            w2k = pick_key(f"{mlp}.feed_forward.w2.weight", f"{mlp}.ffn.ffn.w2.weight", f"{mlp}.ffn.w2.weight")
            plan_dense("mtp.ffn_up.weight", w1k, dense_qtype, (E, FD))
            plan_dense("mtp.ffn_down.weight", w2k, dense_qtype, (FD, E))
    elif has_synth_mtp:
        plan_dense("mtp.enorm.weight", "mtp.enorm.weight", QTYPE_F32, (E,))
        plan_dense("mtp.hnorm.weight", "mtp.hnorm.weight", QTYPE_F32, (E,))
        plan_dense("mtp.eh_proj.weight", "mtp.eh_proj.weight", dense_qtype, (2 * E, E))
        plan_dense("mtp.ffn_norm.weight", "mtp.ffn_norm.weight", QTYPE_F32, (E,))
        plan_dense("mtp.ffn_up.weight", "mtp.ffn_up.weight", dense_qtype, (E, FD))
        plan_dense("mtp.ffn_down.weight", "mtp.ffn_down.weight", dense_qtype, (FD, E))
        plan_dense("mtp.shared_head_norm.weight", "mtp.shared_head_norm.weight", QTYPE_F32, (E,))

    # Stream all routed expert stacks at the tail of the GGUF.
    for exp_idx, (gguf_name, lp, wname, in_d, out_d) in enumerate(deferred_experts):
        stacked_key = f"{lp}.experts.{wname}"
        packed_mxfp4 = False
        if store.has(stacked_key):
            info = store.info(stacked_key)
            if info["shape"] != [NE, in_d, out_d]:
                fail(f"{stacked_key}: expected {[NE, in_d, out_d]}, got {info['shape']}")
        else:
            w0_key = f"{lp}.experts.0.{wname}.weight"
            s0_key = f"{lp}.experts.0.{wname}.weight_scale"
            info = store.info(w0_key)
            if store.has(s0_key) and info["dtype"] in ("U8", "I8") and info["shape"] == [out_d, in_d // 2]:
                sinfo = store.info(s0_key)
                if sinfo["dtype"] != "U8" or sinfo["shape"] != [out_d, in_d // 32]:
                    fail(f"{s0_key}: expected U8 {[out_d, in_d // 32]}, got {sinfo['dtype']} {sinfo['shape']}")
                packed_mxfp4 = True
            elif info["shape"] != [out_d, in_d]:
                fail(f"{w0_key}: expected {[out_d, in_d]} (or packed MXFP4 {[out_d, in_d // 2]}), got {info['dtype']} {info['shape']}")

        gguf_shape = (in_d, out_d, NE)
        # Match the DeepSeek two-bit recipe, including the embedded MTP layer.
        # Squared ReLU experts have just two matrices, up (w1) and down (w2).
        qt = expert_format(expert_qtype, down_qtype, wname == "w2")

        if gguf_name in pcs and not packed_mxfp4:
            fail(f"{gguf_name}: calibration expects the packed MXFP4 checkpoint")
        def _write_exps(
            fp,
            _gname=gguf_name,
            _lp=lp,
            _wn=wname,
            _in=in_d,
            _out=out_d,
            _idx=exp_idx,
            _tot=len(deferred_experts),
            _packed=packed_mxfp4,
            _qt=qt,
        ) -> int:
            skey = f"{_lp}.experts.{_wn}"
            if store.has(skey):
                arr, _ = store.read_f32(skey)
                arr = transpose_3d_in_out(arr, NE, _in, _out)
                payload = ql.encode_f32_array(arr, (_in, _out, NE), _qt)
                fp.write(payload)
                return len(payload)
            if _qt == QTYPE_IQ2_XXS:
                # Build the shared lookup table before starting the expert workers.
                ql._ensure_lib().ds4q_quantize_init(_qt)
            if _packed:
                written = _write_packed_experts(fp, store, ql, _lp, _wn, (_in, _out, NE),
                                                _qt, n_threads, pcs.get(_gname))
            else:
                written = 0
                batch_e = min(n_threads, 64) if _qt == QTYPE_IQ2_XXS else 16
                for e0 in range(0, NE, batch_e):
                    e1 = min(NE, e0 + batch_e)
                    chunks = []
                    dtype0 = None
                    for e in range(e0, e1):
                        raw, dt, sh = store.read_raw(f"{_lp}.experts.{e}.{_wn}.weight")
                        if sh != [_out, _in]:
                            fail(f"{_lp}.experts.{e}.{_wn}.weight: expected {[_out, _in]}, got {sh}")
                        if dtype0 is None:
                            dtype0 = dt
                        elif dt != dtype0:
                            fail(f"mixed dtypes in {_lp}.experts.*.{_wn}")
                        chunks.append(raw)
                    if _qt == QTYPE_IQ2_XXS:
                        def iq2_raw(chunk):
                            values = ql.encode_raw_mt(chunk, dtype0, (_in, _out), QTYPE_F32, 1)
                            return ql.iq2_expert(values, (_in, _out))
                        with ThreadPoolExecutor(max_workers=batch_e) as pool:
                            payload = b"".join(pool.map(iq2_raw, chunks))
                    else:
                        payload = ql.encode_raw_mt(b"".join(chunks), dtype0, (_in, _out, e1 - e0), _qt, n_threads=n_threads)
                    fp.write(payload)
                    written += len(payload)
            print(f"  [{_idx + 1:2d}/{_tot}] {_gname} ({written / (1 << 20):.1f} MiB)", flush=True)
            return written

        w.plan_tensor(gguf_name, gguf_shape, qt, _write_exps)

    try:
        total_bytes = w.write(out_path)
    finally:
        store.close()
    print(
        f"Wrote {out_path} ({len(w.plan)} tensors, {len(blocks)} blocks, "
        f"variant={cfg['variant']}, size={total_bytes / (1 << 30):.2f} GiB)",
        flush=True,
    )


# --- Synthetic MISTRAL5_MINI generator + exact independent Python reference ---

def mini_config(
    bias_space: str = "score",
    with_dsa: bool = False,
    decay_lb: float = -20.0,
    with_mtp: bool = False,
    with_moe_mtp: bool = False,
) -> dict:
    return {
        "name": "Mistral 5 Mini (Synthetic)",
        "variant": "mini",
        "dim": 128,
        "vocab_size": 1024,
        "hidden_dim": 256,
        "context_length": 4096,
        "hybrid_layer_pattern": MINI_PATTERN,
        "n_heads": 4,
        "n_kv_heads": 1,
        "head_dim": 64,
        "norm_eps": 1e-5,
        "wide_residual_count": 3,
        "wide_residual_max_forget": 0.1,
        "gdp_qk_heads": 4,
        "gdp_v_heads": 4,
        "gdp_qk_head_dim": 32,
        "gdp_v_head_dim": 32,
        "gdp_conv_kernel": 4,
        "gdp_num_householder": 3,
        "gdp_decay_lower_bound": decay_lb,
        "n_experts": 16,
        "top_k": 4,
        "n_shared_experts": 1,
        "expert_latent_dim": 64,
        "expert_hidden_dim": 128,
        "routed_scale": 3.16,
        "router_bias_space": bias_space,
        "sqrelu_clamp": 16.0,
        "dsa_n_heads": 2 if with_dsa else 0,
        "dsa_head_dim": 32 if with_dsa else 0,
        "dsa_top_k": 4 if with_dsa else 0,
        "n_nextn_predict": 1 if (with_mtp or with_moe_mtp) else 0,
        "mtp_is_moe": bool(with_moe_mtp),
    }


def make_synthetic_weights(cfg: dict, seed: int = 42) -> dict[str, tuple[tuple[int, ...], array.array, bool]]:
    """Generate deterministic FP32 weights (GGUF shape, flat f32 array, quantizable)."""
    rng = random.Random(seed)

    def rand_arr(n: int, scale: float) -> array.array:
        return array.array("f", (rng.gauss(0.0, scale) for _ in range(n)))

    def const_arr(n: int, val: float, jitter: float = 0.0) -> array.array:
        return array.array("f", (val + (rng.gauss(0.0, jitter) if jitter else 0.0) for _ in range(n)))

    tensors: dict[str, tuple[tuple[int, ...], array.array, bool]] = {}

    def put(name: str, shape: tuple[int, ...], arr: array.array, quantizable: bool) -> None:
        assert len(arr) == prod(shape), (name, len(arr), shape)
        tensors[name] = (shape, arr, quantizable)

    E = cfg["dim"]
    V = cfg["vocab_size"]
    WR = cfg["wide_residual_count"]
    H = cfg["n_heads"]
    HD = cfg["head_dim"]
    QK_DIM = cfg["gdp_qk_heads"] * cfg["gdp_qk_head_dim"]
    V_DIM = cfg["gdp_v_heads"] * cfg["gdp_v_head_dim"]
    NH = cfg["gdp_num_householder"]
    CK = cfg["gdp_conv_kernel"]
    NE = cfg["n_experts"]
    LD = cfg["expert_latent_dim"]
    FE = cfg["expert_hidden_dim"]
    FD = cfg["hidden_dim"]

    put("token_embd.weight", (E, V), rand_arr(E * V, 0.2), True)
    put("output_wide_read.weight", (WR,), const_arr(WR, 0.0, 0.3), False)
    put("output_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
    put("output.weight", (E, V), rand_arr(E * V, 0.15), True)

    blocks = parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    for b in blocks:
        il = b["blk"]
        if b["mixer"] is not None:
            put(f"blk.{il}.attn_read.weight", (WR,), const_arr(WR, -0.5, 0.4), False)
            put(f"blk.{il}.attn_write.weight", (WR,), const_arr(WR, -0.8, 0.4), False)
            put(f"blk.{il}.attn_retain.weight", (WR,), const_arr(WR, 0.5, 0.4), False)
            put(f"blk.{il}.attn_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
            if b["mixer"] == "*":
                put(f"blk.{il}.attn_q.weight", (E, H * HD), rand_arr(E * H * HD, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.attn_k.weight", (E, HD), rand_arr(E * HD, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.attn_v.weight", (E, HD), rand_arr(E * HD, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.attn_output.weight", (H * HD, E), rand_arr(H * HD * E, 1.0 / math.sqrt(H * HD)), True)
                if cfg["dsa_n_heads"] > 0:
                    ih = cfg["dsa_n_heads"]
                    idim = cfg["dsa_head_dim"]
                    put(f"blk.{il}.idx_q_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
                    put(f"blk.{il}.idx_q_norm.bias", (E,), const_arr(E, 0.0, 0.05), False)
                    put(f"blk.{il}.idx_wq_b.weight", (E, ih * idim), rand_arr(E * ih * idim, 1.0 / math.sqrt(E)), True)
                    put(f"blk.{il}.idx_wk.weight", (E, idim), rand_arr(E * idim, 1.0 / math.sqrt(E)), True)
                    put(f"blk.{il}.idx_k_norm.weight", (idim,), const_arr(idim, 1.0, 0.05), False)
                    put(f"blk.{il}.idx_k_norm.bias", (idim,), const_arr(idim, 0.0, 0.05), False)
                    put(f"blk.{il}.idx_weights.weight", (E, ih), rand_arr(E * ih, 1.0 / math.sqrt(E)), True)
            elif b["mixer"] == "M":
                put(f"blk.{il}.gdp_q.weight", (E, QK_DIM), rand_arr(E * QK_DIM, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.gdp_k.weight", (E, NH * QK_DIM), rand_arr(E * NH * QK_DIM, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.gdp_v.weight", (E, NH * V_DIM), rand_arr(E * NH * V_DIM, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.gdp_decay.weight", (E, cfg["gdp_v_heads"]), rand_arr(E * cfg["gdp_v_heads"], 0.2), True)
                put(
                    f"blk.{il}.gdp_beta.weight",
                    (E, NH * cfg["gdp_v_heads"]),
                    rand_arr(E * NH * cfg["gdp_v_heads"], 0.2),
                    True,
                )
                put(f"blk.{il}.gdp_gate.weight", (E, V_DIM), rand_arr(E * V_DIM, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.gdp_out.weight", (V_DIM, E), rand_arr(V_DIM * E, 1.0 / math.sqrt(V_DIM)), True)
                put(f"blk.{il}.gdp_q_conv.weight", (CK, QK_DIM), rand_arr(CK * QK_DIM, 0.3), False)
                put(f"blk.{il}.gdp_k_conv.weight", (CK, NH * QK_DIM), rand_arr(CK * NH * QK_DIM, 0.3), False)
                put(f"blk.{il}.gdp_v_conv.weight", (CK, NH * V_DIM), rand_arr(CK * NH * V_DIM, 0.3), False)
                put(f"blk.{il}.gdp_a_log.weight", (cfg["gdp_v_heads"],), const_arr(cfg["gdp_v_heads"], -0.5, 0.3), False)
                put(f"blk.{il}.gdp_dt_bias.weight", (cfg["gdp_v_heads"],), const_arr(cfg["gdp_v_heads"], -0.2, 0.2), False)
                put(f"blk.{il}.gdp_o_norm.weight", (V_DIM,), const_arr(V_DIM, 1.0, 0.05), False)

        if b["ffn"] is not None:
            put(f"blk.{il}.ffn_read.weight", (WR,), const_arr(WR, -0.5, 0.4), False)
            put(f"blk.{il}.ffn_write.weight", (WR,), const_arr(WR, -0.8, 0.4), False)
            put(f"blk.{il}.ffn_retain.weight", (WR,), const_arr(WR, 0.5, 0.4), False)
            put(f"blk.{il}.ffn_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
            if b["ffn"] == "-":
                put(f"blk.{il}.ffn_up.weight", (E, FD), rand_arr(E * FD, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.ffn_down.weight", (FD, E), rand_arr(FD * E, 1.0 / math.sqrt(FD)), True)
            elif b["ffn"] == "E":
                put(f"blk.{il}.moe_sc_read.weight", (WR,), const_arr(WR, -0.3, 0.4), False)
                put(f"blk.{il}.moe_sc_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
                put(f"blk.{il}.ffn_gate_inp.weight", (E, NE), rand_arr(E * NE, 1.0 / math.sqrt(E)), False)
                put(f"blk.{il}.ffn_exp_probs_b", (NE,), rand_arr(NE, 0.25), False)
                put(f"blk.{il}.moe_down_proj.weight", (E, LD), rand_arr(E * LD, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.moe_up_norm.weight", (LD,), const_arr(LD, 1.0, 0.05), False)
                put(f"blk.{il}.moe_up_proj.weight", (LD, E), rand_arr(LD * E, 1.0 / math.sqrt(LD)), True)
                put(f"blk.{il}.ffn_up_exps.weight", (LD, FE, NE), rand_arr(LD * FE * NE, 1.0 / math.sqrt(LD)), True)
                put(f"blk.{il}.ffn_down_exps.weight", (FE, LD, NE), rand_arr(FE * LD * NE, 1.0 / math.sqrt(FE)), True)
                put(f"blk.{il}.ffn_up_shexp.weight", (E, FE), rand_arr(E * FE, 1.0 / math.sqrt(E)), True)
                put(f"blk.{il}.ffn_down_shexp.weight", (FE, E), rand_arr(FE * E, 1.0 / math.sqrt(FE)), True)

    if cfg.get("n_nextn_predict", 0) > 0:
        put("mtp.enorm.weight", (E,), const_arr(E, 1.0, 0.05), False)
        put("mtp.hnorm.weight", (E,), const_arr(E, 1.0, 0.05), False)
        put("mtp.eh_proj.weight", (2 * E, E), rand_arr(2 * E * E, 1.0 / math.sqrt(2 * E)), True)
        put("mtp.ffn_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
        put("mtp.shared_head_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
        if cfg.get("mtp_is_moe", False):
            put("mtp.attn_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
            put("mtp.attn_q.weight", (E, H * HD), rand_arr(E * H * HD, 1.0 / math.sqrt(E)), True)
            put("mtp.attn_k.weight", (E, cfg["n_kv_heads"] * HD), rand_arr(E * cfg["n_kv_heads"] * HD, 1.0 / math.sqrt(E)), True)
            put("mtp.attn_v.weight", (E, cfg["n_kv_heads"] * HD), rand_arr(E * cfg["n_kv_heads"] * HD, 1.0 / math.sqrt(E)), True)
            put("mtp.attn_output.weight", (H * HD, E), rand_arr(H * HD * E, 1.0 / math.sqrt(H * HD)), True)
            if cfg["dsa_n_heads"] > 0:
                ih = cfg["dsa_n_heads"]
                idim = cfg["dsa_head_dim"]
                put("mtp.idx_q_norm.weight", (E,), const_arr(E, 1.0, 0.05), False)
                put("mtp.idx_q_norm.bias", (E,), rand_arr(E, 0.05), False)
                put("mtp.idx_wq_b.weight", (E, ih * idim), rand_arr(E * ih * idim, 1.0 / math.sqrt(E)), True)
                put("mtp.idx_wk.weight", (E, idim), rand_arr(E * idim, 1.0 / math.sqrt(E)), True)
                put("mtp.idx_k_norm.weight", (idim,), const_arr(idim, 1.0, 0.05), False)
                put("mtp.idx_k_norm.bias", (idim,), rand_arr(idim, 0.05), False)
                put("mtp.idx_weights.weight", (E, ih), rand_arr(E * ih, 1.0 / math.sqrt(E)), True)
            put("mtp.ffn_gate_inp.weight", (E, NE), rand_arr(E * NE, 1.0 / math.sqrt(E)), False)
            put("mtp.ffn_exp_probs_b", (NE,), rand_arr(NE, 0.25), False)
            put("mtp.moe_down_proj.weight", (E, LD), rand_arr(E * LD, 1.0 / math.sqrt(E)), True)
            put("mtp.moe_up_norm.weight", (LD,), const_arr(LD, 1.0, 0.05), False)
            put("mtp.moe_up_proj.weight", (LD, E), rand_arr(LD * E, 1.0 / math.sqrt(LD)), True)
            put("mtp.ffn_up_shexp.weight", (E, FE), rand_arr(E * FE, 1.0 / math.sqrt(E)), True)
            put("mtp.ffn_down_shexp.weight", (FE, E), rand_arr(FE * E, 1.0 / math.sqrt(FE)), True)
            put("mtp.ffn_up_exps.weight", (LD, FE, NE), rand_arr(LD * FE * NE, 1.0 / math.sqrt(LD)), True)
            put("mtp.ffn_down_exps.weight", (FE, LD, NE), rand_arr(FE * LD * NE, 1.0 / math.sqrt(FE)), True)
        else:
            put("mtp.ffn_up.weight", (E, FD), rand_arr(E * FD, 1.0 / math.sqrt(E)), True)
            put("mtp.ffn_down.weight", (FD, E), rand_arr(FD * E, 1.0 / math.sqrt(FD)), True)

    return tensors


# --- Independent textbook Python reference implementation of Mistral 5 ---

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _softplus(x: float) -> float:
    return x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))


def _logsigmoid(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x >= 0.0 else x - math.log1p(math.exp(x))


def _rmsnorm(x: list[float], g: array.array | list[float], eps: float) -> list[float]:
    n = len(x)
    ms = sum(v * v for v in x) / n
    inv = 1.0 / math.sqrt(ms + eps)
    return [x[i] * inv * g[i] for i in range(n)]


def _layernorm(x: list[float], g: array.array, b: array.array, eps: float) -> list[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) * (v - mean) for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(x[i] - mean) * inv * g[i] + b[i] for i in range(n)]


def _matvec(w: array.array, in_d: int, out_d: int, x: list[float], row_offset: int = 0) -> list[float]:
    out = [0.0] * out_d
    base = row_offset * in_d
    for r in range(out_d):
        rb = base + r * in_d
        s = 0.0
        for c in range(in_d):
            s += w[rb + c] * x[c]
        out[r] = s
    return out


def _sqrelu(x: list[float], clamp_scale: float) -> list[float]:
    out = []
    for v in x:
        if clamp_scale > 0.0:
            v = clamp_scale * math.tanh(v / clamp_scale)
        out.append(v * v if v > 0.0 else 0.0)
    return out


def _wr_read(R: list[list[float]], logits: array.array) -> list[float]:
    E = len(R[0])
    ws = [_sigmoid(logits[k]) for k in range(len(R))]
    return [sum(ws[k] * R[k][d] for k in range(len(R))) for d in range(E)]


def _wr_write(R: list[list[float]], u: list[float], write_l: array.array, retain_l: array.array, max_forget: float) -> list[list[float]]:
    E = len(u)
    out = []
    for k in range(len(R)):
        gamma = 1.0 - max_forget * _sigmoid(-retain_l[k])
        wr = 2.0 * _sigmoid(write_l[k])
        out.append([gamma * R[k][d] + wr * u[d] for d in range(E)])
    return out


def reference_forward(cfg: dict, tensors: dict, token_ids: list[int]) -> list[list[float]]:
    """Run exact sequential Mistral 5 forward pass in Python, returning [T][V] logits."""
    def T(name: str) -> array.array:
        return tensors[name][1]

    blocks = parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    E = cfg["dim"]
    V = cfg["vocab_size"]
    WR = cfg["wide_residual_count"]
    MAX_F = cfg["wide_residual_max_forget"]
    EPS = cfg["norm_eps"]
    H = cfg["n_heads"]
    HD = cfg["head_dim"]
    QK_H = cfg["gdp_qk_heads"]
    V_H = cfg["gdp_v_heads"]
    QK_D = cfg["gdp_qk_head_dim"]
    V_D = cfg["gdp_v_head_dim"]
    QK_DIM = QK_H * QK_D
    V_DIM = V_H * V_D
    NH = cfg["gdp_num_householder"]
    CK = cfg["gdp_conv_kernel"]
    LB = cfg["gdp_decay_lower_bound"]
    NE = cfg["n_experts"]
    TOPK = cfg["top_k"]
    LD = cfg["expert_latent_dim"]
    FE = cfg["expert_hidden_dim"]
    FD = cfg["hidden_dim"]
    CLAMP = cfg["sqrelu_clamp"]
    SCALE = cfg["routed_scale"]
    BIAS_LOGIT = cfg["router_bias_space"] == "logit"
    DSA_H = cfg.get("dsa_n_heads", 0)
    DSA_D = cfg.get("dsa_head_dim", 0)
    DSA_K = cfg.get("dsa_top_k", 0)

    # Per-block caches
    kv_k: dict[int, list[list[float]]] = {}
    kv_v: dict[int, list[list[float]]] = {}
    idx_k_cache: dict[int, list[list[float]]] = {}
    gdp_S: dict[int, list[list[float]]] = {}
    gdp_q_hist: dict[int, list[list[float]]] = {}
    gdp_k_hist: dict[int, list[list[float]]] = {}
    gdp_v_hist: dict[int, list[list[float]]] = {}

    for b in blocks:
        il = b["blk"]
        if b["mixer"] == "*":
            kv_k[il] = []
            kv_v[il] = []
            idx_k_cache[il] = []
        elif b["mixer"] == "M":
            gdp_S[il] = [[0.0] * (QK_D * V_D) for _ in range(V_H)]
            gdp_q_hist[il] = [[0.0] * QK_DIM for _ in range(CK - 1)]
            gdp_k_hist[il] = [[0.0] * (NH * QK_DIM) for _ in range(CK - 1)]
            gdp_v_hist[il] = [[0.0] * (NH * V_DIM) for _ in range(CK - 1)]

    def conv_step(hist: list[list[float]], x: list[float], cw: array.array) -> list[float]:
        # cw has GGUF shape (CK, C) -> row c has CK taps [oldest..newest]
        C = len(x)
        seq = hist + [x]
        out = [0.0] * C
        for c in range(C):
            cb = c * CK
            s = 0.0
            for t in range(CK):
                s += cw[cb + t] * seq[t][c]
            out[c] = _silu(s)
        hist[:] = seq[1:]
        return out

    all_logits: list[list[float]] = []
    emb = T("token_embd.weight")

    for pos, tok in enumerate(token_ids):
        e0 = [emb[tok * E + d] for d in range(E)]
        R = [list(e0) for _ in range(WR)]

        for b in blocks:
            il = b["blk"]
            R_block_in = [list(s) for s in R]

            # 1. Mixer
            if b["mixer"] is not None:
                x = _rmsnorm(_wr_read(R, T(f"blk.{il}.attn_read.weight")), T(f"blk.{il}.attn_norm.weight"), EPS)
                if b["mixer"] == "*":
                    q = _matvec(T(f"blk.{il}.attn_q.weight"), E, H * HD, x)
                    k = _matvec(T(f"blk.{il}.attn_k.weight"), E, HD, x)
                    v = _matvec(T(f"blk.{il}.attn_v.weight"), E, HD, x)
                    kv_k[il].append(k)
                    kv_v[il].append(v)

                    # Optional DSA indexer selection
                    if DSA_H > 0:
                        qin = _layernorm(x, T(f"blk.{il}.idx_q_norm.weight"), T(f"blk.{il}.idx_q_norm.bias"), 1e-6)
                        qi = _matvec(T(f"blk.{il}.idx_wq_b.weight"), E, DSA_H * DSA_D, qin)
                        ki_raw = _matvec(T(f"blk.{il}.idx_wk.weight"), E, DSA_D, x)
                        ki = _layernorm(ki_raw, T(f"blk.{il}.idx_k_norm.weight"), T(f"blk.{il}.idx_k_norm.bias"), 1e-6)
                        idx_k_cache[il].append(ki)
                        wi_raw = _matvec(T(f"blk.{il}.idx_weights.weight"), E, DSA_H, x)
                        w_scale = 1.0 / math.sqrt(DSA_D * DSA_H)
                        wi = [v_w * w_scale for v_w in wi_raw]
                        n_keys = pos + 1
                        if n_keys > DSA_K:
                            scored = []
                            for j in range(n_keys):
                                kj = idx_k_cache[il][j]
                                sc = 0.0
                                for h in range(DSA_H):
                                    dot = sum(qi[h * DSA_D + d] * kj[d] for d in range(DSA_D))
                                    if dot > 0.0:
                                        sc += wi[h] * dot
                                scored.append((sc, j))
                            scored.sort(key=lambda t: (-t[0], t[1]))
                            sel_pos = [j for _, j in scored[:DSA_K]]
                        else:
                            sel_pos = list(range(n_keys))
                    else:
                        sel_pos = list(range(pos + 1))

                    inv_sqrt_hd = 1.0 / math.sqrt(HD)
                    attn_o = [0.0] * (H * HD)
                    for h in range(H):
                        qh = q[h * HD : (h + 1) * HD]
                        scores = [
                            sum(qh[d] * kv_k[il][j][d] for d in range(HD)) * inv_sqrt_hd
                            for j in sel_pos
                        ]
                        m = max(scores)
                        exps = [math.exp(s - m) for s in scores]
                        denom = sum(exps)
                        for idx_j, j in enumerate(sel_pos):
                            p = exps[idx_j] / denom
                            vj = kv_v[il][j]
                            for d in range(HD):
                                attn_o[h * HD + d] += p * vj[d]
                    u = _matvec(T(f"blk.{il}.attn_output.weight"), H * HD, E, attn_o)

                elif b["mixer"] == "M":
                    q_raw = _matvec(T(f"blk.{il}.gdp_q.weight"), E, QK_DIM, x)
                    k_raw = _matvec(T(f"blk.{il}.gdp_k.weight"), E, NH * QK_DIM, x)
                    v_raw = _matvec(T(f"blk.{il}.gdp_v.weight"), E, NH * V_DIM, x)
                    dec_raw = _matvec(T(f"blk.{il}.gdp_decay.weight"), E, V_H, x)
                    beta_raw = _matvec(T(f"blk.{il}.gdp_beta.weight"), E, NH * V_H, x)
                    gate_raw = _matvec(T(f"blk.{il}.gdp_gate.weight"), E, V_DIM, x)

                    q = conv_step(gdp_q_hist[il], q_raw, T(f"blk.{il}.gdp_q_conv.weight"))
                    k = conv_step(gdp_k_hist[il], k_raw, T(f"blk.{il}.gdp_k_conv.weight"))
                    v = conv_step(gdp_v_hist[il], v_raw, T(f"blk.{il}.gdp_v_conv.weight"))

                    a_log = T(f"blk.{il}.gdp_a_log.weight")
                    dt_b = T(f"blk.{il}.gdp_dt_bias.weight")
                    q_scale = 1.0 / math.sqrt(QK_D)
                    group_rep = V_H // QK_H

                    # L2 norm q and each k[h, u] with eps=1e-6, scale q
                    for h in range(QK_H):
                        qb = h * QK_D
                        inv = 1.0 / math.sqrt(sum(q[qb + d] ** 2 for d in range(QK_D)) + 1e-6)
                        for d in range(QK_D):
                            q[qb + d] = q[qb + d] * inv * q_scale
                        for u_i in range(NH):
                            kb = (h * NH + u_i) * QK_D
                            invk = 1.0 / math.sqrt(sum(k[kb + d] ** 2 for d in range(QK_D)) + 1e-6)
                            for d in range(QK_D):
                                k[kb + d] *= invk

                    o = [0.0] * V_DIM
                    for h in range(V_H):
                        qkh = h // group_rep
                        ld = -math.exp(a_log[h]) * _softplus(dec_raw[h] + dt_b[h])
                        if LB < 0.0 and ld < LB:
                            ld = LB
                        g_decay = math.exp(ld)
                        S = gdp_S[il][h]
                        # Decay ONLY before first Householder step (u = 0)
                        for idx_s in range(QK_D * V_D):
                            S[idx_s] *= g_decay
                        for u_i in range(NH):
                            beta = _sigmoid(beta_raw[h * NH + u_i])
                            kb = (qkh * NH + u_i) * QK_D
                            vb = (h * NH + u_i) * V_D
                            # v_pred[j] = sum_i S[i, j] * k[i]
                            for j in range(V_D):
                                v_pred = 0.0
                                for i in range(QK_D):
                                    v_pred += S[i * V_D + j] * k[kb + i]
                                diff = (v[vb + j] - v_pred) * beta
                                for i in range(QK_D):
                                    S[i * V_D + j] += k[kb + i] * diff
                        # Readout after last update: o[h, j] = sum_i S[i, j] * q[qkh, i]
                        qb = qkh * QK_D
                        ob = h * V_D
                        for j in range(V_D):
                            s_val = 0.0
                            for i in range(QK_D):
                                s_val += S[i * V_D + j] * q[qb + i]
                            o[ob + j] = s_val

                    # Mamba2 gated RMSNorm: g = o * silu(gate), RMSNorm per group of (V_DIM / QK_H)
                    o_norm_w = T(f"blk.{il}.gdp_o_norm.weight")
                    g_gated = [o[i] * _silu(gate_raw[i]) for i in range(V_DIM)]
                    grp_sz = V_DIM // QK_H
                    normed_o = [0.0] * V_DIM
                    for g_i in range(QK_H):
                        gb = g_i * grp_sz
                        ms = sum(g_gated[gb + j] ** 2 for j in range(grp_sz)) / grp_sz
                        inv = 1.0 / math.sqrt(ms + EPS)
                        for j in range(grp_sz):
                            normed_o[gb + j] = g_gated[gb + j] * inv * o_norm_w[gb + j]
                    u = _matvec(T(f"blk.{il}.gdp_out.weight"), V_DIM, E, normed_o)

                R = _wr_write(
                    R,
                    u,
                    T(f"blk.{il}.attn_write.weight"),
                    T(f"blk.{il}.attn_retain.weight"),
                    MAX_F,
                )

            # 2. FFN
            if b["ffn"] == "-":
                fx = _rmsnorm(_wr_read(R, T(f"blk.{il}.ffn_read.weight")), T(f"blk.{il}.ffn_norm.weight"), EPS)
                h1 = _sqrelu(_matvec(T(f"blk.{il}.ffn_up.weight"), E, FD, fx), CLAMP)
                fu = _matvec(T(f"blk.{il}.ffn_down.weight"), FD, E, h1)
                R = _wr_write(R, fu, T(f"blk.{il}.ffn_write.weight"), T(f"blk.{il}.ffn_retain.weight"), MAX_F)
            elif b["ffn"] == "E":
                # Routed input comes from block_input (BEFORE mixer)!
                rx = _rmsnorm(_wr_read(R_block_in, T(f"blk.{il}.moe_sc_read.weight")), T(f"blk.{il}.moe_sc_norm.weight"), EPS)
                sx = _rmsnorm(_wr_read(R, T(f"blk.{il}.ffn_read.weight")), T(f"blk.{il}.ffn_norm.weight"), EPS)

                logits = _matvec(T(f"blk.{il}.ffn_gate_inp.weight"), E, NE, rx)
                biases = T(f"blk.{il}.ffn_exp_probs_b")
                sel_scores = [
                    (logits[e] if BIAS_LOGIT else _sigmoid(logits[e])) + biases[e]
                    for e in range(NE)
                ]
                ranked = sorted(range(NE), key=lambda e: (-sel_scores[e], e))[:TOPK]
                lsigs = [_logsigmoid(logits[e]) for e in ranked]
                m_ls = max(lsigs)
                exps = [math.exp(v - m_ls) for v in lsigs]
                denom = sum(exps)
                weights = [SCALE * exps[i] / denom for i in range(TOPK)]

                latent = _matvec(T(f"blk.{il}.moe_down_proj.weight"), E, LD, rx)
                routed_acc = [0.0] * LD
                w_up_exps = T(f"blk.{il}.ffn_up_exps.weight")
                w_dn_exps = T(f"blk.{il}.ffn_down_exps.weight")
                for idx_k, e in enumerate(ranked):
                    h_e = _sqrelu(_matvec(w_up_exps, LD, FE, latent, row_offset=e * FE), CLAMP)
                    y_e = _matvec(w_dn_exps, FE, LD, h_e, row_offset=e * LD)
                    wk = weights[idx_k]
                    for d in range(LD):
                        routed_acc[d] += wk * y_e[d]
                routed_norm = _rmsnorm(routed_acc, T(f"blk.{il}.moe_up_norm.weight"), EPS)
                routed_out = _matvec(T(f"blk.{il}.moe_up_proj.weight"), LD, E, routed_norm)

                sh_h = _sqrelu(_matvec(T(f"blk.{il}.ffn_up_shexp.weight"), E, FE, sx), CLAMP)
                sh_out = _matvec(T(f"blk.{il}.ffn_down_shexp.weight"), FE, E, sh_h)

                fu = [routed_out[d] + sh_out[d] for d in range(E)]
                R = _wr_write(R, fu, T(f"blk.{il}.ffn_write.weight"), T(f"blk.{il}.ffn_retain.weight"), MAX_F)

        # Final readout -> RMSNorm -> output logits
        final_x = _rmsnorm(_wr_read(R, T("output_wide_read.weight")), T("output_norm.weight"), EPS)
        tok_logits = _matvec(T("output.weight"), E, V, final_x)
        all_logits.append(tok_logits)

    return all_logits


def build_synthetic_mini(
    out_path: str,
    dense_qtype: int,
    expert_qtype: int,
    bias_space: str,
    with_dsa: bool,
    with_mtp: bool,
    seed: int,
    ref_out: str | None,
    tokens_csv: str | None,
    lib_path: str | None,
    with_moe_mtp: bool = False,
    down_qtype: int | None = None,
) -> None:
    cfg = mini_config(bias_space=bias_space, with_dsa=with_dsa, with_mtp=with_mtp, with_moe_mtp=with_moe_mtp)
    if expert_qtype in (QTYPE_IQ2_XXS, QTYPE_Q2_K) or down_qtype == QTYPE_Q2_K:
        cfg.update(head_dim=256, expert_latent_dim=256, expert_hidden_dim=256)
        # Keep the original MXFP4 up / Q2_K down fixture for the CUDA
        # activation rounding test. Exercise both production head shapes
        # in the IQ2 and Q2_K fixtures.
        if expert_qtype in (QTYPE_IQ2_XXS, QTYPE_Q2_K):
            cfg.update(gdp_qk_heads=2, gdp_v_heads=2, gdp_qk_head_dim=128, gdp_v_head_dim=64)
            if with_dsa:
                cfg.update(dsa_n_heads=4 if bias_space == "score" else 8, dsa_head_dim=128)
                # The 97-row test also crosses the GPU radix selector boundary.
                if expert_qtype == QTYPE_IQ2_XXS:
                    # The MTP test crosses both 256 keys and the DSA cutoff.
                    cfg.update(dsa_top_k=265 if with_moe_mtp else 65)
    tokens, num_special = build_synthetic_tekken_tokens(cfg["vocab_size"], 64)
    tensors = make_synthetic_weights(cfg, seed=seed)
    ql = QuantsLib(lib_path)

    w = GGUFWriter()
    write_mistral5_metadata(w, cfg, tokens, num_special)
    for name, (shape, arr, quantizable) in tensors.items():
        if not quantizable:
            qt = QTYPE_F32
        elif name.endswith("_exps.weight"):
            qt = expert_format(expert_qtype, down_qtype, name.endswith("down_exps.weight"))
        else:
            qt = dense_qtype
        payload = ql.encode_f32_array(arr, shape, qt)
        w.add_tensor(name, shape, qt, payload)
    w.write(out_path)
    print(f"Wrote synthetic Mini GGUF: {out_path} ({len(w.tensors)} tensors, bias_space={bias_space}, dsa={with_dsa}, mtp={with_mtp})")

    if ref_out:
        seq = [int(x) for x in tokens_csv.split(",") if x.strip()] if tokens_csv else [1, 65, 66, 67, 68]
        logits = reference_forward(cfg, tensors, seq)
        flat = array.array("f")
        for row in logits:
            flat.extend(row)
        with open(ref_out, "wb") as fp:
            fp.write(flat.tobytes())
        top = [max(range(len(r)), key=lambda i: r[i]) for r in logits]
        print(f"Wrote reference logits: {ref_out} (tokens={seq}, argmax={top})")


def append_vision(model_path: str, vision_path: str) -> None:
    """Append the encoder to a freshly written language GGUF, without requantizing it."""
    with open(vision_path, "rb") as src, open(model_path, "ab") as dst:
        if os.path.samestat(os.fstat(src.fileno()), os.fstat(dst.fileno())):
            fail("language and vision files must be different")
        start = dst.tell()
        try:
            # Keep the second GGUF independently mappable on 4, 16 and 64 KiB hosts.
            dst.write(bytes(align_up(start, 65536) - start))
            shutil.copyfileobj(src, dst, 16 << 20)
            dst.flush()
        except BaseException:
            dst.truncate(start)
            raise


def convert_vision_checkpoint(
    src_dir: str,
    out_path: str,
    qtype: int,
    lib_path: str | None,
    n_threads: int = 16,
) -> None:
    """Extract Mistral 5 Vision Encoder (Pixtral-style ViT + PatchMerger + MLP projector)
    from a real consolidated Mistral 5 safetensors checkpoint into a standalone GGUF."""
    params_path = os.path.join(src_dir, "params.json")
    if not os.path.exists(params_path):
        fail(f"params.json not found in {src_dir}")
    with open(params_path, "r", encoding="utf-8") as fp:
        p = json.load(fp)
    mm = p.get("multimodal") or {}
    va = p.get("vision_encoder") or mm.get("vision_encoder_args") or {}
    if not va:
        fail(f"No vision_encoder or multimodal.vision_encoder_args found in {params_path}")

    V_D = int(va["hidden_size"])
    V_L = int(va["num_hidden_layers"])
    V_H = int(va["num_attention_heads"])
    V_FF = int(va["intermediate_size"])
    P = int(va["patch_size"])
    S = int(va.get("spatial_merge_size", mm.get("spatial_merge_size", 2)))
    MAX_IMG = int(va.get("image_size") or va.get("max_image_size") or 1540)
    THETA = float(va.get("rope_theta", 10000.0))
    EPS = float(va.get("norm_eps", 1e-5))
    E = int(p["dim"])
    GELU_TANH = 1 if (va.get("projector_gelu_tanh_approximate") or mm.get("projector_gelu_tanh_approximate", False)) else 0
    img_break = va.get("image_break_token_id", mm.get("image_newline_id", -1))
    img_end = va.get("image_end_token_id", mm.get("image_end_id", -1))
    USE_IMG_BREAKS = 1 if (int(img_break) >= 0 and int(img_end) >= 0) else 0

    store = SafetensorsStore(src_dir)
    ql = QuantsLib(lib_path)

    # Detect key prefix (mm_embeddings.vision_encoder.* or vision_encoder.*)
    if store.has("mm_embeddings.vision_encoder.patch_conv.weight"):
        vp = "mm_embeddings.vision_encoder"
        mp = "mm_embeddings"
    elif store.has("vision_encoder.patch_conv.weight"):
        vp = "vision_encoder"
        mp = ""
    else:
        fail("No Mistral 5 vision_encoder.patch_conv.weight tensor found in safetensors")

    def mkey(sub: str) -> str:
        return f"{mp}.{sub}" if mp else sub

    w = StreamingGGUFWriter()
    w.add_str("general.architecture", "mistral5-vision")
    w.add_str("general.name", "Mistral 5 Vision Encoder")
    w.add_u32("mistral5.vision.embedding_length", V_D)
    w.add_u32("mistral5.vision.feed_forward_length", V_FF)
    w.add_u32("mistral5.vision.block_count", V_L)
    w.add_u32("mistral5.vision.attention.head_count", V_H)
    w.add_u32("mistral5.vision.patch_size", P)
    w.add_u32("mistral5.vision.spatial_merge_size", S)
    w.add_u32("mistral5.vision.image_size", MAX_IMG)
    w.add_u32("mistral5.vision.projection_dim", E)
    w.add_f32("mistral5.vision.rope_theta", THETA)
    w.add_f32("mistral5.vision.norm_eps", EPS)
    w.add_u32("mistral5.vision.gelu_tanh", GELU_TANH)
    w.add_u32("mistral5.vision.use_img_breaks", USE_IMG_BREAKS)
    w.add_f32("mistral5.vision.image_mean_r", 0.48145466)
    w.add_f32("mistral5.vision.image_mean_g", 0.45782750)
    w.add_f32("mistral5.vision.image_mean_b", 0.40821073)
    w.add_f32("mistral5.vision.image_std_r", 0.26862954)
    w.add_f32("mistral5.vision.image_std_g", 0.26130258)
    w.add_f32("mistral5.vision.image_std_b", 0.27577711)

    def plan_v(gguf_name: str, src_key: str, qt: int, shape_gguf: tuple[int, ...]) -> None:
        def _write(fp, _key=src_key, _shape=shape_gguf, _qt=qt) -> int:
            raw, dtype, _ = store.read_raw(_key)
            payload = ql.encode_raw_mt(raw, dtype, _shape, _qt, n_threads=n_threads)
            fp.write(payload)
            return len(payload)
        w.plan_tensor(gguf_name, shape_gguf, qt, _write)

    # Patch conv [V_D, 3, P, P] -> flat GGUF (3*P*P, V_D)
    plan_v("v.patch_conv.weight", f"{vp}.patch_conv.weight", QTYPE_F32, (3 * P * P, V_D))
    if store.has(f"{vp}.ln_pre.weight"):
        plan_v("v.ln_pre.weight", f"{vp}.ln_pre.weight", QTYPE_F32, (V_D,))

    for il in range(V_L):
        lp = f"{vp}.transformer.layers.{il}"
        plan_v(f"v.blk.{il}.attn_norm.weight", f"{lp}.attention_norm.weight", QTYPE_F32, (V_D,))
        plan_v(f"v.blk.{il}.attn_q.weight", f"{lp}.attention.wq.weight", qtype, (V_D, V_D))
        plan_v(f"v.blk.{il}.attn_k.weight", f"{lp}.attention.wk.weight", qtype, (V_D, V_D))
        plan_v(f"v.blk.{il}.attn_v.weight", f"{lp}.attention.wv.weight", qtype, (V_D, V_D))
        plan_v(f"v.blk.{il}.attn_out.weight", f"{lp}.attention.wo.weight", qtype, (V_D, V_D))
        plan_v(f"v.blk.{il}.ffn_norm.weight", f"{lp}.ffn_norm.weight", QTYPE_F32, (V_D,))
        plan_v(f"v.blk.{il}.ffn_gate.weight", f"{lp}.feed_forward.w1.weight", qtype, (V_D, V_FF))
        plan_v(f"v.blk.{il}.ffn_down.weight", f"{lp}.feed_forward.w2.weight", qtype, (V_FF, V_D))
        plan_v(f"v.blk.{il}.ffn_up.weight", f"{lp}.feed_forward.w3.weight", qtype, (V_D, V_FF))

    def pick_vkey(*candidates: str) -> str:
        for k in candidates:
            if store.has(k):
                return k
        fail(f"None of candidate vision keys found: {candidates}")

    if store.has(mkey("pre_mm_projector_norm.weight")):
        plan_v("v.pre_proj_norm.weight", mkey("pre_mm_projector_norm.weight"), QTYPE_F32, (V_D,))
    plan_v("v.patch_merger.weight", mkey("patch_merger.merging_layer.weight"), qtype, (V_D * S * S, V_D))
    p0_w = pick_vkey(mkey("vision_language_adapter.w_in.weight"), mkey("vision_language_projection.0.weight"))
    p2_w = pick_vkey(mkey("vision_language_adapter.w_out.weight"), mkey("vision_language_projection.2.weight"))
    plan_v("v.proj.0.weight", p0_w, qtype, (V_D, E))
    for p0_b in (mkey("vision_language_adapter.w_in.bias"), mkey("vision_language_projection.0.bias")):
        if store.has(p0_b):
            plan_v("v.proj.0.bias", p0_b, QTYPE_F32, (E,))
            break
    plan_v("v.proj.2.weight", p2_w, qtype, (E, E))
    for p2_b in (mkey("vision_language_adapter.w_out.bias"), mkey("vision_language_projection.2.bias")):
        if store.has(p2_b):
            plan_v("v.proj.2.bias", p2_b, QTYPE_F32, (E,))
            break

    try:
        total_bytes = w.write(out_path)
    finally:
        store.close()
    print(
        f"Wrote Mistral 5 Vision GGUF: {out_path} ({len(w.plan)} tensors, "
        f"{V_L} layers, dim={V_D}->{E}, patch={P}, merge={S}, size={total_bytes / (1 << 20):.1f} MiB)",
        flush=True,
    )


def build_synthetic_vision(
    out_path: str,
    proj_dim: int = 128,
    qtype: int = QTYPE_F32,
    seed: int = 1337,
    lib_path: str | None = None,
) -> None:
    """Build a small synthetic mistral5-vision GGUF matching MISTRAL5_MINI (dim=128)."""
    rng = random.Random(seed)
    V_D, V_FF, V_L, V_H, P, S, MAX_IMG = 64, 128, 2, 4, 8, 2, 64
    # Exercise the production GPU attention shape in the BF16 fixture.
    if qtype == QTYPE_BF16:
        V_D, V_FF, V_H = 128, 256, 1
    E = proj_dim

    def rarr(n: int, scale: float) -> array.array:
        return array.array("f", (rng.gauss(0.0, scale) for _ in range(n)))

    def carr(n: int, base: float, jitter: float) -> array.array:
        return array.array("f", (base + rng.uniform(-jitter, jitter) for _ in range(n)))

    ql = QuantsLib(lib_path)
    w = GGUFWriter()
    w.add_str("general.architecture", "mistral5-vision")
    w.add_str("general.name", "Mistral 5 Vision Mini (Synthetic)")
    w.add_u32("mistral5.vision.embedding_length", V_D)
    w.add_u32("mistral5.vision.feed_forward_length", V_FF)
    w.add_u32("mistral5.vision.block_count", V_L)
    w.add_u32("mistral5.vision.attention.head_count", V_H)
    w.add_u32("mistral5.vision.patch_size", P)
    w.add_u32("mistral5.vision.spatial_merge_size", S)
    w.add_u32("mistral5.vision.image_size", MAX_IMG)
    w.add_u32("mistral5.vision.projection_dim", E)
    w.add_f32("mistral5.vision.rope_theta", 10000.0)
    w.add_f32("mistral5.vision.norm_eps", 1e-5)
    w.add_u32("mistral5.vision.gelu_tanh", 0)
    w.add_u32("mistral5.vision.use_img_breaks", 1)
    w.add_f32("mistral5.vision.image_mean_r", 0.48145466)
    w.add_f32("mistral5.vision.image_mean_g", 0.45782750)
    w.add_f32("mistral5.vision.image_mean_b", 0.40821073)
    w.add_f32("mistral5.vision.image_std_r", 0.26862954)
    w.add_f32("mistral5.vision.image_std_g", 0.26130258)
    w.add_f32("mistral5.vision.image_std_b", 0.27577711)

    def put(name: str, shape: tuple[int, ...], arr: array.array, quant: bool) -> None:
        qt = qtype if quant else QTYPE_F32
        w.add_tensor(name, shape, qt, ql.encode_f32_array(arr, shape, qt))

    put("v.patch_conv.weight", (3 * P * P, V_D), rarr(3 * P * P * V_D, 1.0 / math.sqrt(3 * P * P)), False)
    put("v.ln_pre.weight", (V_D,), carr(V_D, 1.0, 0.05), False)
    for il in range(V_L):
        put(f"v.blk.{il}.attn_norm.weight", (V_D,), carr(V_D, 1.0, 0.05), False)
        put(f"v.blk.{il}.attn_q.weight", (V_D, V_D), rarr(V_D * V_D, 1.0 / math.sqrt(V_D)), True)
        put(f"v.blk.{il}.attn_k.weight", (V_D, V_D), rarr(V_D * V_D, 1.0 / math.sqrt(V_D)), True)
        put(f"v.blk.{il}.attn_v.weight", (V_D, V_D), rarr(V_D * V_D, 1.0 / math.sqrt(V_D)), True)
        put(f"v.blk.{il}.attn_out.weight", (V_D, V_D), rarr(V_D * V_D, 1.0 / math.sqrt(V_D)), True)
        put(f"v.blk.{il}.ffn_norm.weight", (V_D,), carr(V_D, 1.0, 0.05), False)
        put(f"v.blk.{il}.ffn_gate.weight", (V_D, V_FF), rarr(V_D * V_FF, 1.0 / math.sqrt(V_D)), True)
        put(f"v.blk.{il}.ffn_down.weight", (V_FF, V_D), rarr(V_FF * V_D, 1.0 / math.sqrt(V_FF)), True)
        put(f"v.blk.{il}.ffn_up.weight", (V_D, V_FF), rarr(V_D * V_FF, 1.0 / math.sqrt(V_D)), True)
    put("v.pre_proj_norm.weight", (V_D,), carr(V_D, 1.0, 0.05), False)
    put("v.patch_merger.weight", (V_D * S * S, V_D), rarr(V_D * S * S * V_D, 1.0 / math.sqrt(V_D * S * S)), True)
    put("v.proj.0.weight", (V_D, E), rarr(V_D * E, 1.0 / math.sqrt(V_D)), True)
    put("v.proj.2.weight", (E, E), rarr(E * E, 1.0 / math.sqrt(E)), True)
    w.write(out_path)
    print(f"Wrote synthetic Mistral 5 Vision GGUF: {out_path} ({len(w.tensors)} tensors, dim={V_D}->{E})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Mistral 5 checkpoints or generate synthetic Mini GGUF.")
    ap.add_argument("--src", help="Mistral checkpoint directory (params.json + *.safetensors + tekken.json)")
    ap.add_argument("--synthetic-mini", action="store_true", help="Generate synthetic MISTRAL5_MINI GGUF")
    ap.add_argument("--synthetic-vision", action="store_true", help="Generate synthetic Mistral 5 Vision GGUF")
    ap.add_argument("--vision-only", action="store_true", help="Convert only the vision encoder from --src to --out")
    ap.add_argument("--vision-out", default=None, help="Also emit vision encoder GGUF from --src to this path")
    ap.add_argument("--embed-vision", action="store_true", help="Include the BF16 image encoder in the language GGUF")
    ap.add_argument("--out", default=None, help="Output GGUF file path")
    ap.add_argument("--quant", default="f32", choices=sorted(QTYPE_BY_NAME.keys()), help="Quantization for dense projections")
    ap.add_argument("--expert-quant", choices=sorted([*QTYPE_BY_NAME, "mxfp4-q2_k"]),
                    help="Routed experts. iq2_xxs and mxfp4-q2_k use Q2_K down. Defaults to --quant.")
    ap.add_argument("--calibration-dir", help="Latent traces from DS4_M5_CALIBRATE_DIR for the two-bit up projection")
    ap.add_argument("--bias-space", default="score", choices=["score", "logit"], help="Router bias space for --synthetic-mini")
    ap.add_argument("--with-dsa", action="store_true", help="Include DSA indexer tensors in --synthetic-mini")
    ap.add_argument("--with-mtp", action="store_true", help="Include embedded dense-FFN MTP predictor tensors in --synthetic-mini")
    ap.add_argument("--with-moe-mtp", action="store_true", help="Include real Attention+MoE MTP predictor tensors in --synthetic-mini")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for --synthetic-mini")
    ap.add_argument("--ref-out", help="Write FP32 reference logits [T][V] for --synthetic-mini")
    ap.add_argument("--tokens", default="1,65,66,67,68", help="Comma-separated token IDs for --ref-out")
    ap.add_argument("--quants-lib", default=None, help="Path to libds4quants.{dylib,so}")
    ap.add_argument("--tokenizer", default=None, help="Path to tekken.json (default: <src>/tekken.json)")
    ap.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 8), help="Quantization worker threads")
    args = ap.parse_args()

    if args.embed_vision and (not args.src or not args.out or args.vision_only or args.vision_out
                              or args.synthetic_mini or args.synthetic_vision):
        ap.error("--embed-vision requires --src and --out without a separate vision output")
    if args.threads < 1:
        ap.error("--threads must be positive")
    if args.quant in ("iq2_xxs", "q2_k"):
        ap.error("Two-bit quantization is supported for --expert-quant only")
    dense_qtype = QTYPE_BY_NAME[args.quant]
    # The up projection feeds squared ReLU and is more sensitive to error.
    # Keep it in the source format in the intermediate-size recipe.
    down_qtype = None
    if args.expert_quant == "mxfp4-q2_k":
        expert_qtype, down_qtype = QTYPE_MXFP4, QTYPE_Q2_K
    else:
        expert_qtype = QTYPE_BY_NAME[args.expert_quant] if args.expert_quant else dense_qtype

    if args.calibration_dir and (not args.src or not args.out or args.vision_only or
                                 expert_qtype not in (QTYPE_IQ2_XXS, QTYPE_Q2_K)):
        ap.error("--calibration-dir requires --src, --out and --expert-quant iq2_xxs or q2_k")
    if args.synthetic_vision:
        if not args.out:
            ap.error("--out is required for --synthetic-vision")
        build_synthetic_vision(args.out, proj_dim=128, qtype=dense_qtype, seed=args.seed, lib_path=args.quants_lib)
    elif args.synthetic_mini:
        if not args.out:
            ap.error("--out is required for --synthetic-mini")
        build_synthetic_mini(
            args.out,
            dense_qtype,
            expert_qtype,
            args.bias_space,
            args.with_dsa,
            args.with_mtp,
            args.seed,
            args.ref_out,
            args.tokens,
            args.quants_lib,
            with_moe_mtp=args.with_moe_mtp,
            down_qtype=down_qtype,
        )
    elif args.src and args.vision_only:
        out_path = args.out or args.vision_out
        if not out_path:
            ap.error("--out or --vision-out is required for --vision-only")
        convert_vision_checkpoint(args.src, out_path, dense_qtype, args.quants_lib, n_threads=args.threads)
    elif args.src:
        if not args.out and not args.vision_out:
            ap.error("Specify --out and/or --vision-out with --src")
        if args.out:
            convert_checkpoint(
                args.src,
                args.out,
                dense_qtype,
                expert_qtype,
                args.quants_lib,
                tokenizer_path=args.tokenizer,
                down_qtype=down_qtype,
                calibration_dir=args.calibration_dir,
                n_threads=args.threads,
            )
        if args.embed_vision:
            with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(args.out))) as tmp:
                encoder = os.path.join(tmp, "vision.gguf")
                convert_vision_checkpoint(args.src, encoder, QTYPE_BF16, args.quants_lib, n_threads=args.threads)
                append_vision(args.out, encoder)
        elif args.vision_out:
            convert_vision_checkpoint(args.src, args.vision_out, QTYPE_BF16, args.quants_lib, n_threads=args.threads)
    else:
        ap.error("Specify --src <checkpoint_dir>, --synthetic-mini, or --synthetic-vision")


if __name__ == "__main__":
    main()
