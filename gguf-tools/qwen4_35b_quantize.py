#!/usr/bin/env python3
"""Build a routed-expert Q4 GGUF from an original-precision Qwen4-35B GGUF.

The input comes from qwen4_35b_bf16.py on Qwen's official safetensors.
Copy the n-grams, vision encoder and all other non-routed weights verbatim.
"""

import argparse
import ctypes
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import re
import shutil
import struct

import numpy as np

from qwen4_pack import bf16_to_f32, weight_energy_weights
from qwen4_pack_to_qwen4exp import Reader, kv_bytes, tnbytes, w_str

SOURCE = "Qwen/Qwen4-35B-A3B"
NGRAM = "per_layer_token_embd.weight"
ROUTED = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
BF16, Q4_K, MXFP4 = 30, 12, 39


def align(n, step):
    return (n + step - 1) // step * step


def load_importance(reader, name, width, experts):
    def array(suffix, dims):
        kind, shape, offset = reader.tensors[name + suffix]
        if kind != 0 or shape != dims:
            raise ValueError(f"{name}{suffix} has unexpected type or dimensions")
        reader.f.seek(reader.data_start + offset)
        a = np.fromfile(reader.f, dtype="<f4", count=math.prod(dims)).reshape(dims[::-1])
        if not np.isfinite(a).all() or a.min() < 0:
            raise ValueError(f"invalid calibration values in {name}{suffix}")
        return a

    sums = array(".in_sum2", [width, experts])
    counts = array(".counts", [1, experts]).ravel()
    return sums, counts


def quantize(args):
    lib = ctypes.CDLL(str(args.library.resolve()))
    pack = lib.ggml_quantize_chunk
    pack.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                     ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    pack.restype = ctypes.c_size_t
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    for kind in (Q4_K, MXFP4):
        lib.ggml_quantize_init(kind)

    model, imatrix = Reader(str(args.input)), Reader(str(args.imatrix))
    if (model.kv.get("general.architecture"), model.kv.get("qwen4exp.embedding_length"),
        model.kv.get("qwen4exp.expert_count")) != ("qwen4exp", 2048, 256):
        raise ValueError("expected Qwen4-35B-A3B")
    if any(v[0] not in (0, BF16) for v in model.tensors.values()):
        raise ValueError("expected original-precision BF16/F32 input")
    if imatrix.kv.get("general.type") != "imatrix":
        raise ValueError("expected a GGUF importance matrix")
    meta = {k: (model.kv_types[k], v) for k, v in model.kv.items()}
    meta.update({"general.alignment": (4, 16384), "general.file_type": (4, 15),
                 "general.quantization_version": (4, 2)})
    if args.source_revision:
        for key, value in (("ds4.qwen4.source_repository", SOURCE),
                           ("ds4.qwen4.source_revision", args.source_revision)):
            if key in model.kv and model.kv[key] != value:
                raise ValueError(f"{key} conflicts with the input GGUF")
            meta[key] = (8, value)
    meta["ds4.qwen4.routed_down_type"] = (8, args.down)
    names = [name for name in model.tensors if name != NGRAM] + [NGRAM]
    table_type, table_dims, table_offset = model.tensors[NGRAM]
    if table_type != BF16 or table_dims != [128, 160003584]:
        raise ValueError("unexpected n-gram table")
    vision_offset = model.data_start + table_offset + tnbytes(BF16, math.prod(table_dims))
    model.f.seek(vision_offset)
    if model.f.read(4) != b"GGUF":
        raise ValueError("missing vision encoder, convert the checkpoint with qwen4_35b_bf16.py")
    layers = model.kv["qwen4exp.block_count"]
    if layers != 41 or model.kv.get("qwen4exp.nextn_predict_layers") != 1:
        raise ValueError("expected the 40 trunk layers and the embedded MTP layer")
    for layer in range(layers):
        for part in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{part}_exps.weight"
            kind, dims, _ = model.tensors[name]
            if kind != BF16 or dims != ([512, 2048, 256] if part == "down" else [2048, 512, 256]):
                raise ValueError("unexpected routed tensor " + name)
    plan = []
    pos = 0
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(names), len(meta)))
    for k, (t, v) in meta.items():
        header.extend(kv_bytes(k, t, v))
    for name in names:
        original, dims, offset = model.tensors[name]
        match = ROUTED.fullmatch(name)
        kind = original
        if match:
            kind = MXFP4 if match[2] == "down" and args.down == "mxfp4" else Q4_K
        pos = align(pos, 16384)
        count = tnbytes(kind, math.prod(dims))
        plan.append((name, original, kind, dims, model.data_start + offset, pos, count))
        header.extend(w_str(name) + struct.pack("<I", len(dims)) +
                      struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", kind, pos))
        pos += count
    start = align(len(header), 16384)
    dest = args.output
    pending = dest.with_name(dest.name + ".incomplete")
    if dest.exists() or pending.exists():
        raise FileExistsError(dest if dest.exists() else pending)
    total_hits = total_rows = 0
    with pending.open("xb") as out, ThreadPoolExecutor(args.threads) as workers:
        out.write(header)
        for name, original, kind, dims, offset, pos, count in plan:
            out.seek(start + pos)
            if original == kind:
                model.f.seek(offset)
                left = count
                while left:
                    data = model.f.read(min(left, 16 << 20))
                    if not data:
                        raise EOFError(name)
                    out.write(data)
                    left -= len(data)
                continue
            width, rows, experts = dims
            stride = width * rows * 2
            sums = counts = None
            if kind == Q4_K:
                candidates = [name]
                if match := ROUTED.fullmatch(name):
                    if match[2] in ("gate", "up"):
                        # Both projections consume the same rows and expert IDs.
                        # A fused llama.cpp gate/up records that input just once.
                        candidates.append(f"blk.{match[1]}.ffn_gate_up_exps.weight")
                        other = "up" if match[2] == "gate" else "gate"
                        candidates.append(f"blk.{match[1]}.ffn_{other}_exps.weight")
                calibration = next((key for key in candidates if key + ".in_sum2" in imatrix.tensors), None)
                if calibration is None:
                    raise ValueError("missing calibration for " + name + "; collect with --nextn")
                sums, counts = load_importance(imatrix, calibration, width, experts)
                total_hits += int(np.count_nonzero(counts))
                total_rows += experts

            def encode(e):
                raw = os.pread(model.f.fileno(), stride, offset + e * stride)
                if len(raw) != stride:
                    raise EOFError(name)
                bf16 = np.frombuffer(raw, dtype="<u2").reshape(rows, width)
                values = bf16_to_f32(bf16)
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite values in {name}, expert {e}")
                importance = None
                if kind == Q4_K:
                    importance = (sums[e] / counts[e] if counts[e] > 0
                                  else weight_energy_weights(bf16))
                    importance = np.ascontiguousarray(importance, dtype="<f4")
                data = np.empty(count // experts, dtype=np.uint8)
                size = pack(kind, values.ctypes.data, data.ctypes.data, 0, rows, width,
                            importance.ctypes.data if importance is not None else None)
                if size != data.size:
                    raise ValueError("quantized size mismatch: " + name)
                return data

            # Bound buffered results even on Python versions without map(buffersize).
            for first in range(0, experts, args.threads):
                for data in workers.map(encode, range(first, min(experts, first + args.threads))):
                    out.write(data)
            print(name, "MXFP4" if kind == MXFP4 else "Q4_K", flush=True)
        if out.tell() != start + pos + count:
            raise ValueError("wrong GGUF size")
        # The table is the final language tensor. Its new end is still page aligned.
        model.f.seek(vision_offset)
        shutil.copyfileobj(model.f, out, 16 << 20)
        out.flush()
        os.fsync(out.fileno())
    model.f.close()
    imatrix.f.close()
    # Publish without replacing a target another process might have installed.
    os.link(pending, dest)
    pending.unlink()
    print(f"{dest}: {dest.stat().st_size} bytes, calibrated {total_hits}/{total_rows} Q4_K expert projections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="BF16 GGUF converted from the official checkpoint")
    parser.add_argument("--imatrix", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, help="llama.cpp libggml-base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--down", choices=["mxfp4", "q4_k"], default="q4_k")
    parser.add_argument("--source-revision", help="record the official Qwen checkpoint commit used to build the input GGUF")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.source_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
        parser.error("--source-revision must be a full lowercase Git commit hash")
    quantize(args)
