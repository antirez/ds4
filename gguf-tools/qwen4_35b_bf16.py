#!/usr/bin/env python3
"""Convert Qwen's Qwen4-35B-A3B checkpoint with llama.cpp's native tensor transforms."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile


def convert(checkpoint, upstream, output):
    sys.path[:0] = [str(upstream), str(upstream / "gguf-py")]
    import gguf
    import torch
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class

    config = json.loads((checkpoint / "config.json").read_text())
    text = config["text_config"]
    if config["architectures"] != ["Qwen4MoeForConditionalGeneration"] or text["hidden_size"] != 2048:
        raise ValueError("expected Qwen4-35B-A3B")
    compat = checkpoint / "tokenizer-compat"
    if not (compat / "tokenizer.json").is_file():
        raise ValueError("the official tokenizer-compat directory is required")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    if any(Path(name).name != name or not (checkpoint / name).is_file() for name in shards):
        raise ValueError("the official checkpoint is incomplete")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, torch.inference_mode():
        directory = Path(tmp) / "Qwen4-35B-A3B"
        directory.mkdir()
        for name in shards + ["config.json", "model.safetensors.index.json", "generation_config.json",
                              "preprocessor_config.json", "processor_config.json"]:
            (directory / name).symlink_to(checkpoint / name)
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json"]:
            (directory / name).symlink_to(compat / name)
        architecture = get_model_architecture(ModelBase.load_hparams(directory, False), ModelType.TEXT)
        cls = get_model_class(architecture, mmproj=False)
        pending = Path(tmp) / "model.gguf"
        model = cls(directory, gguf.LlamaFileType.MOSTLY_BF16, pending, model_name="Qwen4-35B-A3B")
        model.prepare_tensors()
        model.prepare_metadata(vocab_only=False)
        writer = model.gguf_writer
        writer.add_custom_alignment(16384)
        tensors, = writer.tensors
        ngram = "per_layer_token_embd.weight"
        tensors[ngram] = tensors.pop(ngram)
        # llama.cpp's compatibility tokenizer pads unused IDs with [PADnnn].
        # Keep the canonical strings published by Qwen's original tokenizer.
        tokens = writer.kv_data[0][gguf.Keys.Tokenizer.LIST].value
        for i in range(len(tokens) - 276, len(tokens)):
            if tokens[i] in (f"[PAD{i}]", f"[PAD{i}]".encode()):
                tokens[i] = f"<|reserved_token_{i}|>".encode()
        writer.write_header_to_file(path=pending)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        writer.close()

        # llama-imatrix checks the exact set of language tensors. Keep its
        # GGUF intact and append the ordinary Qwen vision GGUF after the
        # page-aligned n-gram table. DwarfStar maps the two independently.
        arch = get_model_architecture(ModelBase.load_hparams(directory, False), ModelType.MMPROJ)
        encoder = Path(tmp) / "vision.gguf"
        vision = get_model_class(arch, mmproj=True)
        vision(directory, gguf.LlamaFileType.MOSTLY_BF16, encoder, model_name="Qwen4-35B-A3B").write()
        if pending.stat().st_size % 16384:
            raise ValueError("the vision encoder must start on a 16 KiB boundary")
        with encoder.open("rb") as src, pending.open("ab") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
        output.hardlink_to(pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.checkpoint.resolve(), args.llama_cpp.resolve(), args.output.resolve())
