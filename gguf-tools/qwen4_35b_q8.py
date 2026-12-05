#!/usr/bin/env python3
"""Build the DS4 Qwen4-35B-A3B Q8 GGUF from the official BF16 checkpoint."""

import argparse
from functools import partial
import logging
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

from qwen4_native_ngrams import repack
from qwen4_pack import SourceDB, GGMLQuantizer, bf16_to_f32, default_quantizer_library
from qwen4_pack_to_qwen4exp import Reader


REPOSITORY = "Qwen/Qwen4-35B-A3B"
LAYERS, EXPERTS, HIDDEN, FF = 40, 256, 2048, 512


def tensor_type(name, rank):
    if name == "token_embd.weight":
        return "BF16"
    if rank == 1 or name.endswith(("_norm.weight", "conv1d.weight", "ffn_gate_inp.weight",
                                    "ffn_gate_inp_shexp.weight", "ssm_alpha.weight", "ssm_beta.weight")):
        return "F32"
    if name.startswith("output_hc_") or any(key in name for key in (".hc_attn_", ".hc_ffn_", ".nextn.hc_head_")):
        return "F16"
    if name.startswith(f"blk.{LAYERS}.ffn_") and name.endswith("_exps.weight"):
        return "MXFP4" if name.endswith("down_exps.weight") else "Q4_K"
    return "Q8_0"


def expert_chunk(info, expert, row_start, rows, kind, quantizer):
    _, source_rows, width = info["shape"]
    offset = info["offset"] + 2 * (expert * source_rows + row_start) * width
    raw = np.fromfile(info["path"], dtype="<u2", count=rows * width, offset=offset)
    if raw.size != rows * width:
        raise ValueError(f"Short BF16 expert {expert} in {info['path']}")
    values = raw.reshape(rows, width)
    if kind == "MXFP4":
        import gguf
        return gguf.quants.quantize(bf16_to_f32(values), gguf.GGMLQuantizationType.MXFP4)
    return np.frombuffer(quantizer.encode(values, kind), dtype=np.uint8)


def convert(args):
    sys.path[:0] = [str(args.llama_cpp / "gguf-py"), str(args.llama_cpp)]
    import gguf
    from conversion.qwen4exp import Qwen4ExpTextModel

    db = SourceDB(args.source)
    hp = db.config["text_config"]
    if (db.config.get("model_type"), hp["num_hidden_layers"], hp["num_experts"], hp["hidden_size"],
        hp["moe_intermediate_size"], hp["mtp_num_hidden_layers"]) != (
            "qwen4_moe", LAYERS, EXPERTS, HIDDEN, FF, 1):
        raise ValueError(f"Expected the official {REPOSITORY} checkpoint")
    if any(t["dtype"] not in ("BF16", "I64") for t in db.tensors.values()):
        raise ValueError("Expected BF16 source weights and integer n-gram constants")
    quantizer = GGMLQuantizer(args.library)
    Q = gguf.GGMLQuantizationType

    class DS4Qwen4Q8(Qwen4ExpTextModel):
        model_arch = gguf.MODEL_ARCH.QWEN4EXP
        # DS4 consumes separate HC down/inject, GDN QKV/gate and beta/alpha tensors.
        _SHARED_INPUT_MERGES = ()

        def modify_tensors(self, data_torch, name, bid):
            if ".mlp.experts." in name:
                # Read one original expert slice at a time. This also keeps each half
                # of the HF gate/up tensor paired with the right expert on disk.
                prefix = "mtp.layers.0" if bid == LAYERS else f"model.language_model.layers.{bid}"
                projection = name.split(".mlp.experts.")[1]
                info = db.tensors[f"{prefix}.mlp.experts.{projection}"]
                if projection == "gate_up_proj" and info["shape"] == (EXPERTS, FF * 2, HIDDEN):
                    parts = [("gate", 0, FF), ("up", FF, FF)]
                elif projection == "down_proj" and info["shape"] == (EXPERTS, HIDDEN, FF):
                    parts = [("down", 0, HIDDEN)]
                else:
                    raise ValueError(f"Invalid expert projection {name}: {info['shape']}")
                for part, start, rows in parts:
                    target = f"blk.{bid}.ffn_{part}_exps.weight"
                    kind = tensor_type(target, 3)
                    qtype = Q[kind]
                    shape = (EXPERTS, rows, info["shape"][-1])
                    chunks = [partial(expert_chunk, info, i, start, rows, kind, quantizer)
                              for i in range(EXPERTS)]
                    packed = gguf.LazyChunkedTensor(chunks, gguf.quant_shape_to_byte_shape(shape, qtype), np.uint8)
                    self.gguf_writer.add_tensor(target, packed, raw_dtype=qtype)
                return
            if name.endswith(".mlp.shared_expert_gate.weight"):
                data_torch = data_torch.reshape(-1)
            yield from super().modify_tensors(data_torch, name, bid)

        def tensor_force_quant(self, name, new_name, bid, n_dims):
            return Q[tensor_type(new_name, n_dims)]

        def prepare_tensors(self):
            super().prepare_tensors()
            tensors, = self.gguf_writer.tensors
            for name, info in tensors.items():
                if info.dtype != Q[tensor_type(name, len(info.shape))]:
                    raise ValueError(f"Unexpected output type for {name}: {info.dtype.name}")
            required = {"token_embd.weight", "output.weight", "blk.1.ple_key.weight"}
            for name in ("eh_proj", "enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up"):
                required.add(f"blk.{LAYERS}.nextn.{name}.weight")
            for i in range(LAYERS + 1):
                for part in ("gate", "up", "down"):
                    required.add(f"blk.{i}.ffn_{part}_exps.weight")
            if missing := required - tensors.keys():
                raise ValueError(f"Missing output tensors: {sorted(missing)}")
            resident = sum(t.nbytes for t in tensors.values())
            ngrams = sum(t["nbytes"] for name, t in db.tensors.items() if ".ngram_embedding.shard_" in name)
            logging.info("Weight payloads: %.2f GiB resident, %.2f GiB disk-only n-grams",
                         resident / 2**30, ngrams / 2**30)

    out = args.output
    if out.exists() or Path(str(out) + ".incomplete").exists():
        raise ValueError(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qwen4-q8-", dir=out.parent) as tmp:
        main_file = Path(tmp) / "main.gguf"
        model = DS4Qwen4Q8(args.source, gguf.LlamaFileType.MOSTLY_Q8_0, main_file,
                           hparams=db.config, model_name="Qwen4-35B-A3B DS4 Q8",
                           no_ple=True, dry_run=args.dry_run)
        model.write()
        if not args.dry_run:
            header = Reader(str(main_file))
            with header.f:
                for key, value in {
                    "tokenizer.ggml.pre": "qwen4",
                    "qwen4exp.block_count": LAYERS + 1,
                    "qwen4exp.nextn_predict_layers": 1,
                    "qwen4exp.embedding_length_per_layer_input": 128,
                }.items():
                    if header.kv.get(key) != value:
                        raise ValueError(f"Incorrect GGUF metadata for {key}: expected {value}")
            repack(main_file, args.source, out, args.source_revision, REPOSITORY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-revision", required=True, help="immutable BF16 checkpoint commit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--llama-cpp", type=Path, required=True, help="llama.cpp checkout with Qwen4 MoE support")
    parser.add_argument("--library", type=Path, default=default_quantizer_library())
    parser.add_argument("--dry-run", action="store_true", help="plan the output without encoding weights")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.source_revision):
        parser.error("--source-revision requires a full checkpoint commit SHA")
    logging.basicConfig(level=logging.INFO)
    convert(args)


if __name__ == "__main__":
    main()
