#!/usr/bin/env python3
"""Build a routed-expert Q4 or Q2 GGUF from an original-precision Qwen4-35B GGUF.

The input comes from qwen4_35b_bf16.py on Qwen's official safetensors.
Copy non-routed weights verbatim unless --q8-projections is specified.
The Q2 recipe matches the DeepSeek V4 Flash one: calibrated IQ2_XXS gate/up
and Q2_K down projections for every routed expert.
With --q8-projections and no --imatrix, reuse an existing routed GGUF
whose expert types match --gate-up and --down.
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
from qwen4_pack_to_qwen4exp import Reader, T_Q8_0, kv_bytes, tnbytes, w_str

SOURCE = "Qwen/Qwen4-35B-A3B"
NGRAM = "per_layer_token_embd.weight"
ROUTED = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
PROJECTIONS = ("attn_qkv_gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output")
DENSE = re.compile(r"blk\.\d+\.(?:" + "|".join(PROJECTIONS) + r")\.weight")
BF16, Q2_K, Q4_K, IQ2_XXS, MXFP4 = 30, 10, 12, 16, 39
KINDS = {"q2_k": Q2_K, "q4_k": Q4_K, "iq2_xxs": IQ2_XXS, "mxfp4": MXFP4}
NAMES = {kind: name.upper() for name, kind in KINDS.items()}
NAMES[T_Q8_0] = "Q8_0"
# Packers that take per-column importance from the imatrix.
CALIBRATED = (Q2_K, Q4_K, IQ2_XXS)
FTYPE_Q4_K_M, FTYPE_IQ2_XXS = 15, 19


def nbytes(kind, n):
    if kind in (Q2_K, IQ2_XXS):
        if n % 256:
            raise ValueError("K-quant and IQ2 weights must fill 256-value blocks")
        return n // 256 * (84 if kind == Q2_K else 66)
    return tnbytes(kind, n)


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
    gate_up, down = KINDS[args.gate_up], KINDS[args.down]
    # IQ2 lookup tables are built here, before any worker thread starts.
    reuse = args.imatrix is None
    kinds = set() if reuse else {gate_up, down}
    if args.q8_projections:
        kinds.add(T_Q8_0)
    for kind in kinds:
        lib.ggml_quantize_init(kind)

    model = Reader(str(args.input))
    imatrix = None if reuse else Reader(str(args.imatrix))
    if (model.kv.get("general.architecture"), model.kv.get("qwen4exp.embedding_length"),
        model.kv.get("qwen4exp.expert_count")) != ("qwen4exp", 2048, 256):
        raise ValueError("expected Qwen4-35B-A3B")
    if any(v[0] not in (0, BF16) for name, v in model.tensors.items()
           if not (reuse and ROUTED.fullmatch(name))):
        raise ValueError("expected BF16/F32 input outside the selected routed experts")
    if imatrix is not None and imatrix.kv.get("general.type") != "imatrix":
        raise ValueError("expected a GGUF importance matrix")
    meta = {k: (model.kv_types[k], v) for k, v in model.kv.items()}
    ftype = FTYPE_IQ2_XXS if gate_up == IQ2_XXS else FTYPE_Q4_K_M
    meta.update({"general.alignment": (4, 16384), "general.file_type": (4, ftype),
                 "general.quantization_version": (4, 2)})
    if args.source_revision:
        for key, value in (("ds4.qwen4.source_repository", SOURCE),
                           ("ds4.qwen4.source_revision", args.source_revision)):
            if key in model.kv and model.kv[key] != value:
                raise ValueError(f"{key} conflicts with the input GGUF")
            meta[key] = (8, value)
    meta["ds4.qwen4.routed_gate_up_type"] = (8, args.gate_up)
    meta["ds4.qwen4.routed_down_type"] = (8, args.down)
    if args.q8_projections:
        meta["ds4.qwen4.q8_projections"] = (8, ",".join((*PROJECTIONS, "output")))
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
            expected = (down if part == "down" else gate_up) if reuse else BF16
            if kind != expected or dims != ([512, 2048, 256] if part == "down" else [2048, 512, 256]):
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
        if match and not reuse:
            kind = down if match[2] == "down" else gate_up
        elif args.q8_projections and (name == "output.weight" or DENSE.fullmatch(name)):
            if original != BF16 or len(dims) != 2 or dims[0] % 32:
                raise ValueError("unexpected projection " + name)
            kind = T_Q8_0
        pos = align(pos, 16384)
        count = nbytes(kind, math.prod(dims))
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
            if kind == T_Q8_0:
                # Bound scratch memory for the vocabulary matrix. Each batch
                # contains complete, independently quantized rows.
                width, height = dims
                rows = math.gcd(height, 1024)
                batches = height // rows
            else:
                width, rows, batches = dims
            stride = width * rows * 2
            sums = counts = None
            if kind in CALIBRATED:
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
                sums, counts = load_importance(imatrix, calibration, width, batches)
                total_hits += int(np.count_nonzero(counts))
                total_rows += batches

            def encode(e):
                raw = os.pread(model.f.fileno(), stride, offset + e * stride)
                if len(raw) != stride:
                    raise EOFError(name)
                bf16 = np.frombuffer(raw, dtype="<u2").reshape(rows, width)
                values = bf16_to_f32(bf16)
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite values in {name}, batch {e}")
                importance = None
                if kind in CALIBRATED:
                    importance = (sums[e] / counts[e] if counts[e] > 0
                                  else weight_energy_weights(bf16))
                    importance = np.ascontiguousarray(importance, dtype="<f4")
                data = np.empty(count // batches, dtype=np.uint8)
                size = pack(kind, values.ctypes.data, data.ctypes.data, 0, rows, width,
                            importance.ctypes.data if importance is not None else None)
                if size != data.size:
                    raise ValueError("quantized size mismatch: " + name)
                return data

            # Bound buffered results even on Python versions without map(buffersize).
            for first in range(0, batches, args.threads):
                for data in workers.map(encode, range(first, min(batches, first + args.threads))):
                    out.write(data)
            print(name, NAMES[kind], flush=True)
        if out.tell() != start + pos + count:
            raise ValueError("wrong GGUF size")
        # The table is the final language tensor. Its new end is still page aligned.
        model.f.seek(vision_offset)
        shutil.copyfileobj(model.f, out, 16 << 20)
        out.flush()
        os.fsync(out.fileno())
    model.f.close()
    if imatrix is not None:
        imatrix.f.close()
    # Publish without replacing a target another process might have installed.
    os.link(pending, dest)
    pending.unlink()
    calibration = "reused routed experts" if reuse else f"calibrated {total_hits}/{total_rows} expert projections"
    print(f"{dest}: {dest.stat().st_size} bytes, {calibration}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="official BF16 conversion or matching routed GGUF")
    parser.add_argument("--imatrix", type=Path, help="required when quantizing the routed experts")
    parser.add_argument("--library", type=Path, required=True, help="llama.cpp libggml-base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate-up", choices=["q4_k", "iq2_xxs"], default="q4_k")
    parser.add_argument("--down", choices=["mxfp4", "q4_k", "q2_k"], default="q4_k")
    parser.add_argument("--q8-projections", action="store_true",
                        help="also quantize attention, recurrent and vocabulary projections to Q8_0")
    parser.add_argument("--source-revision", help="record the official Qwen checkpoint commit used to build the input GGUF")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.imatrix is None and not args.q8_projections:
        parser.error("--imatrix is required unless adding Q8 projections to a routed GGUF")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.source_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
        parser.error("--source-revision must be a full lowercase Git commit hash")
    quantize(args)
