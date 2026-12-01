#!/usr/bin/env python3
"""Compare the complete Vulkan encoder with HF using identical GGUF weights.

Requires torch, transformers with qwen4_exp, gguf, numpy and pillow. This only
needs the mmproj GGUF, not the original language-model safetensors checkpoint.
"""
import argparse
import json
import pathlib
import tempfile

import torch
from gguf import GGUFReader
from PIL import Image, ImageDraw
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

from qwen4_vision_ref import compare, ds4_embeddings, gguf_state, hf_embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mmproj")
    parser.add_argument("--binary", default="tests/test_qwen4_vision")
    parser.add_argument("--out-dir")
    args = parser.parse_args()
    torch.set_num_threads(4)
    reader = GGUFReader(args.mmproj)
    cfg = Qwen4ExpVisionConfig(
        hidden_size=int(reader.fields["clip.vision.embedding_length"].contents()),
        intermediate_size=int(reader.fields["clip.vision.feed_forward_length"].contents()),
        out_hidden_size=int(reader.fields["clip.vision.projection_dim"].contents()),
    )
    cfg._attn_implementation = "eager"
    model = Qwen4ExpVisionModel(cfg).float().eval()
    model.load_state_dict(gguf_state(model, args.mmproj), strict=True)
    directory = pathlib.Path(args.out_dir or tempfile.mkdtemp(prefix="ds4-vk-vision-"))
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Artifacts: {directory}", flush=True)
    results = []
    for name, size in [("landscape", (352, 160)), ("portrait", (128, 256)), ("resized", (384, 192))]:
        image = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((16, 16, size[0]//2, size[1]-16), fill="red")
        draw.ellipse((size[0]//2, 24, size[0]-8, size[1]-24), fill="blue")
        draw.text((size[0]//2, 8), "BLUE 42", fill="black")
        path = directory / f"{name}.png"
        image.save(path)
        actual, grid = ds4_embeddings(args.binary, args.mmproj, str(path), str(directory / f"{name}.bin"), 16, 64)
        reference, ref_grid = hf_embeddings(None, str(path), 16, 64, model)
        result = compare(actual, reference, grid, ref_grid, 0.99)
        results.append({"image": name, "grid": grid, **result})
        print(json.dumps(results[-1]), flush=True)
        if not result["pass"]:
            raise AssertionError("Vulkan vision differs from the HF reference")
    (directory / "report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
