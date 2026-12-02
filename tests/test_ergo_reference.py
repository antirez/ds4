#!/usr/bin/env python3
"""Build a small four-layer Ergo and evaluate its GGUF with the HF Ergo model.

This tests the real converter plus rotary/local attention, global attention,
expert normalization, residual gates, byte fallback, and cached decoding
without a production checkpoint. The independent oracle uses gguf-py's
dequantizer and Transformers' eager model.
"""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "gguf-tools"
sys.path.insert(0, str(TOOLS))
from ergo_quantize import layout


def fixture(root):
    from tokenizers import Tokenizer, AddedToken, models, normalizers, decoders

    root.mkdir(parents=True, exist_ok=True)
    specials = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "<ctrl0>",
        "<ctrl1>",
        "<ctrl2>",
        "<ctrl3>",
        "<ctrl4>",
        "<ctrl100>",
    ]
    tokens = (
        specials
        + [f"<0x{i:02X}>" for i in range(256)]
        + list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789▁.,!?")
        + ["ab", "▁ab"]
    )
    tok = Tokenizer(
        models.BPE(
            vocab=dict(zip(tokens, range(len(tokens)))),
            merges=[("a", "b"), ("▁", "ab")],
            unk_token="<unk>",
            byte_fallback=True,
        )
    )
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    tok.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in specials])
    tok.save(str(root / "tokenizer.json"))
    (root / "chat_template.jinja").write_text("{{ messages }}")
    c = dict(
        model_type="ergo",
        architectures=["ErgoForCausalLM"],
        hidden_size=256,
        head_dim=32,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_hidden_layers=4,
        num_dense_blocks=1,
        num_experts=6,
        num_experts_per_tok=2,
        first_dense_intermediate_size=512,
        intermediate_size=256,
        moe_intermediate_size=256,
        shared_intermediate_size=512,
        moe_latent_size=0,
        moe_expert_output_rms_norm=True,
        moe_routing_method="sigmoid_topk",
        global_attention_scale=None,
        global_attention_every_n_layers=4,
        local_attention_window=4,
        moe_routed_scaling_factor=2.82842712474619,
        max_position_embeddings=512,
        rope_theta=1000000.0,
        rms_norm_eps=1e-12,
        vocab_size=len(tokens),
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=False,
        quantization_config={"quant_method": "mxfp4"},
    )
    (root / "config.json").write_text(json.dumps(c))
    groups = {}
    rng = np.random.default_rng(20261201)
    for t in layout(c):
        name = t.source
        shard = int(name.split(".")[1]) + 2 if name.startswith("layers.") else 1
        g = groups.setdefault(shard, {})
        if t.is_expert:
            width, rows, n = t.shape
            g[name] = ("U8", rng.integers(0, 256, (n, rows, width // 2), dtype=np.uint8))
            g[name + "_scale"] = (
                "U8",
                rng.integers(120, 124, (n, rows, width // 32), dtype=np.uint8),
            )
        else:
            shape = t.shape if t.transform else tuple(reversed(t.shape))
            a = rng.standard_normal(shape, dtype=np.float32)
            if "norm" in name:
                a = 1 + 0.1 * a
            elif "residual" not in name:
                a *= 0.04
            if t.qtype == 30:
                bits = a.view(np.uint32)
                a = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
            g[name] = ("BF16" if t.qtype == 30 else "F32", a)
    index = {}
    for i, group in groups.items():
        name = f"model-{i:05d}-of-00005.safetensors"
        offset = 0
        hdr = {}
        for k, (dtype, a) in group.items():
            hdr[k] = dict(
                dtype=dtype, shape=list(a.shape), data_offsets=[offset, offset + a.nbytes]
            )
            offset += a.nbytes
            index[k] = name
        h = json.dumps(hdr).encode()
        h += b" " * ((-len(h)) % 8)
        with (root / name).open("wb") as f:
            f.write(struct.pack("<Q", len(h)))
            f.write(h)
            for _, a in group.values():
                f.write(a.tobytes())
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (root / "corpus.txt").write_text(
        "ab test data for the experts! More words, more routes. abcdefghijklmnopqrstuvwxyz."
    )
    with (root / "prompt.txt").open("w") as f:
        f.write("ab ab xyz!?")
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "ergo_calibrate.py"),
            str(root),
            str(root / "corpus.txt"),
            str(root / "cal"),
            "--device",
            "cpu",
            "--tokens",
            "64",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "ergo_quantize.py"),
            str(root),
            str(root / "cal"),
            str(root / "model.gguf"),
            "--threads",
            "2",
        ],
        check=True,
    )


def oracle(
    root, model_path=None, prompt=None, output=None, stream=False, native=None, device="cpu"
):
    """Use the unmodified HF blocks. In streaming mode furnish one expert per
    call to ErgoExperts so the released full-width model also fits in RAM."""
    from contextlib import nullcontext
    import gguf
    import torch
    from transformers import ErgoConfig, ErgoForCausalLM
    from tokenizers import Tokenizer

    from transformers.models.ergo.modeling_ergo import ErgoRotaryEmbedding
    from glm53_manifest import load_index, load_safetensors_header
    from ergo_quantize import source_array

    # All checkpoint weights are immutable. Linux can reject a private
    # writable mapping of the full 343 GiB model at commit-accounting time.
    weights = {t.name: t for t in gguf.GGUFReader(model_path or root / "model.gguf").tensors}
    cfg = json.loads((root / "config.json").read_text())
    cfg["num_hidden_layers"] = sum(k.endswith(".attn_qkv.weight") for k in weights)
    del cfg["quantization_config"]
    cfg = ErgoConfig(**cfg)
    cfg._attn_implementation = "eager"
    with torch.device("meta") if stream else nullcontext():
        model = ErgoForCausalLM(cfg)
    if stream:

        class HostRotary(ErgoRotaryEmbedding):
            # The official RoPE computes phases in F64, including on machines
            # whose GPU has no F64. Only the small sine/cosine tables move.
            def forward(self, x, position_ids, layer_type):
                dummy = torch.empty(0, dtype=x.dtype)
                cos, sin = super().forward(dummy, position_ids.cpu(), layer_type)
                return cos.to(x.device), sin.to(x.device)

        model.model.rotary_emb = (
            HostRotary(cfg) if device == "mps" else ErgoRotaryEmbedding(cfg).to(device)
        )
        torch.set_num_threads(3)
    # The release keeps the residual stream/embedding/norms F32 and projects
    # branches in BF16. Match the parameter dtypes of the original checkpoint.
    official = model.state_dict()

    def assign(key, name, transpose=False):
        t = weights[name]
        if stream and t.tensor_type in (
            gguf.GGMLQuantizationType.F32,
            gguf.GGMLQuantizationType.BF16,
        ):
            # Use file-backed tensors for CPU weights and as the GPU copy source.
            if t.tensor_type == gguf.GGMLQuantizationType.BF16:
                v = torch.from_numpy(t.data.view("<u2")).view(torch.bfloat16)
            else:
                v = torch.from_numpy(t.data)
        else:
            a = gguf.quants.dequantize(t.data, t.tensor_type)
            v = torch.from_numpy(np.array(a, dtype=np.float32, copy=True))
        if transpose:
            v = v.transpose(-1, -2)
        assert v.shape == official[key].shape, (key, v.shape, official[key].shape)
        target = (
            torch.bfloat16
            if t.tensor_type
            in (
                gguf.GGMLQuantizationType.BF16,
                gguf.GGMLQuantizationType.IQ2_XXS,
                gguf.GGMLQuantizationType.Q2_K,
            )
            else torch.float32
        )
        if key.endswith("gate.linear.weight"):
            target = torch.float32
        location = "cpu" if key in ("model.embed_tokens.weight", "lm_head.weight") else device
        official[key] = v.to(device=location, dtype=target)

    assign("model.embed_tokens.weight", "token_embd.weight")
    assign("lm_head.weight", "output.weight")
    assign("model.norm.weight", "output_norm.weight")
    for i in range(cfg.num_hidden_layers):

        def layer(dest, src, transpose=False):
            assign(f"model.layers.{i}.{dest}", f"blk.{i}.{src}.weight", transpose)

        for dest, src in (
            ("input_layernorm.weight", "attn_norm"),
            ("post_attention_layernorm.weight", "post_attn_norm"),
            ("attention_residual_gate.weight", "attn_residual"),
            ("pre_feedforward_layernorm.weight", "ffn_norm"),
            ("post_feedforward_layernorm.weight", "post_ffn_norm"),
            ("feedforward_residual_gate.weight", "ffn_residual"),
            ("self_attn.qkv_proj.weight", "attn_qkv"),
            ("self_attn.o_proj.weight", "attn_output"),
            ("self_attn.q_norm.weight", "attn_q_norm"),
            ("self_attn.k_norm.weight", "attn_k_norm"),
        ):
            layer(dest, src)
        if i == 0:
            layer("mlp.up_proj.weight", "ffn_up")
            layer("mlp.down_proj.weight", "ffn_down")
        else:
            for dest, src in (
                ("mlp.gate.linear.weight", "ffn_gate_inp"),
                ("mlp.gate.e_score_correction_bias", "exp_probs_b"),
                ("mlp.experts.post_expert_norm.weight", "ffn_exp_norm"),
                ("mlp.shared_experts.norm.weight", "ffn_shexp_norm"),
                ("mlp.shared_experts.up_proj.weight", "ffn_up_shexp"),
                ("mlp.shared_experts.down_proj.weight", "ffn_down_shexp"),
            ):
                layer(dest, src)
            for part in () if stream else ("up", "down"):
                layer(f"mlp.experts.{part}_proj", f"ffn_{part}_exps", True)
    model.load_state_dict(official, assign=True)
    if stream:
        native_index = load_index(native / "model.safetensors.index.json")[1] if native else {}

        class StreamedExperts(torch.nn.Module):
            def __init__(self, layer, inner):
                super().__init__()
                self.layer = layer
                self.inner = inner
                self.norms = inner.post_expert_norm.weight

            def weight(self, part, expert):
                if native:
                    key = f"layers.{self.layer}.feed_forward.{part}_proj"
                    path = native / native_index[key]
                    header = load_safetensors_header(path)
                    arrays = [
                        source_array(path, header, k, header[k]["shape"], "U8", np)[expert]
                        for k in (key, key + "_scale")
                    ]
                    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

                    codes, scales = [torch.from_numpy(a.copy()).to(device) for a in arrays]
                    # Transformers expects an expert axis and 16 bytes per
                    # MXFP4 block, and returns [expert, input, output].
                    blocks = codes.reshape(1, *scales.shape, 16)
                    w = convert_moe_packed_tensors(blocks, scales.unsqueeze(0))
                else:
                    t = weights[f"blk.{self.layer}.ffn_{part}_exps.weight"]
                    values = gguf.quants.dequantize(t.data[expert], t.tensor_type)
                    w = (
                        torch.from_numpy(values)
                        .to(device=device, dtype=torch.bfloat16)
                        .T.unsqueeze(0)
                    )
                return torch.nn.Parameter(w, requires_grad=False)

            def forward(self, x, ids, prob):
                # Apply the released projection and normalization independently
                # for each route, then sum in the router's original slot order.
                routes = x.new_empty((*ids.shape, x.shape[-1]))
                self.inner.num_experts = 1
                for expert in ids.unique().tolist():
                    rows, slots = torch.where(ids == expert)
                    self.inner.up_proj = self.weight("up", expert)
                    self.inner.down_proj = self.weight("down", expert)
                    self.inner.post_expert_norm.weight = torch.nn.Parameter(
                        self.norms[expert : expert + 1], requires_grad=False
                    )
                    indices = ids.new_zeros((len(rows), 1))
                    unit = prob.new_ones((len(rows), 1))
                    routes[rows, slots] = self.inner(x[rows], indices, unit)
                    self.inner.up_proj = self.inner.down_proj = None
                return (routes.float() * prob[..., None]).sum(1).to(x.dtype)

        for i, block in enumerate(model.model.layers):
            if hasattr(block.mlp, "experts"):
                block.mlp.experts = StreamedExperts(i, block.mlp.experts)
    model.eval()
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = tok.encode((prompt or root / "prompt.txt").read_text()).ids
    with torch.inference_mode():
        token_ids = torch.tensor([ids])
        if device == "cpu":
            logits = model(token_ids, use_cache=False).logits[0].float().numpy()
        else:
            embeds = model.model.embed_tokens(token_ids).to(device)
            hidden = model.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
            # Keep the 8 GiB embedding and 4 GiB vocabulary head file-backed.
            # The official projection still controls its rounding boundaries.
            head = model.lm_head
            head_weights = head.weight
            logits = np.empty((len(ids), cfg.vocab_size), dtype=np.float32)
            for start in range(0, cfg.vocab_size, 4096):
                end = min(start + 4096, cfg.vocab_size)
                head.weight = torch.nn.Parameter(
                    head_weights[start:end].to(device), requires_grad=False
                )
                logits[:, start:end] = head(hidden)[0].float().cpu().numpy()
    out = output or root
    out.mkdir(exist_ok=True, parents=True)
    np.save(out / "expected-logits.npy", logits)
    logits.astype("<f4").tofile(out / "expected-logits.f32")
    (out / "expected-ids.json").write_text(json.dumps(ids))
    print("HF token IDs", ids, "top tokens", logits.argmax(-1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fixture", "oracle"])
    p.add_argument("root", type=Path)
    p.add_argument("--gguf", type=Path)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--prompt", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--stream-experts", action="store_true")
    p.add_argument(
        "--native-experts", type=Path, help="read original MXFP4 experts for a quality comparison"
    )
    args = p.parse_args()
    if args.mode == "fixture":
        fixture(args.root)
    else:
        oracle(
            args.root,
            args.gguf,
            args.prompt,
            args.output,
            args.stream_experts or bool(args.native_experts) or args.device != "cpu",
            args.native_experts,
            args.device,
        )
