#!/usr/bin/env python3
"""Usage: python clef_2_bf16.py CHECKPOINT [OUTPUT.gguf]
Omit OUTPUT to check the Clef-2 backbone without reading weight matrices.
"""

import base64
import json
import struct
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO, Final

import numpy as np

from qwen4_native_ngrams import NGRAM, SOURCE_PREFIX
from qwen4_pack import SourceDB, TensorSpec, align, bf16_to_f32, fail, tensor_header
from qwen4_pack_to_qwen4exp import Arr, kv_bytes

PAGE: Final = 16384
LANG: Final = "model.language_model."
Chunk = Callable[[], np.ndarray]
Plan = list[tuple[TensorSpec, tuple[Chunk, ...]]]


def tokenizer(root: Path) -> list[bytes]:
    # Match gpt2_byte_to_codepoint in ds4.c.
    extra = iter(range(256, 512))
    alphabet = [chr(b if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174 else next(extra))
                for b in range(256)]
    tokens: list[str] = []
    ranks: dict[bytes, int] = {}
    merges = []
    with (root / "tiktoken.model").open("rb") as f:
        for line in f:
            encoded, rank = line.split()
            raw = base64.b64decode(encoded, validate=True)
            if int(rank) != len(tokens) or raw in ranks or not raw:
                fail(f"invalid tiktoken rank {rank!r}")
            ranks[raw] = len(tokens)
            tokens.append("".join(alphabet[b] for b in raw))
    # Qwen4 ranks whole pieces directly. Some have no pair or precede one
    # of their parts. List all valid pairs in result-rank order for GGUF.
    for raw in ranks:
        pairs = [(ranks[raw[:i]], ranks[raw[i:]]) for i in range(1, len(raw))
                 if raw[:i] in ranks and raw[i:] in ranks]
        merges.extend(f"{tokens[a]} {tokens[b]}" for a, b in sorted(pairs))
    added = json.loads((root / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    if len(tokens) != 248044 or any(bytes([b]) not in ranks for b in range(256)):
        fail("expected Clef-2's 248044 mergeable ranks")
    tokens.extend(added[str(i)]["content"] if str(i) in added else f"<|reserved_token_{i}|>"
                  for i in range(248044, 248320))
    if tokens[248044:248047] != ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
        fail("unexpected Qwen4 special token IDs")
    return records("tokenizer.ggml.", {
        "model": "gpt2", "pre": "qwen4", "tokens": Arr(8, tokens), "merges": Arr(8, merges),
        "token_type": Arr(5, [1] * 248044 + [3] * 276), "add_bos_token": False,
        "eos_token_id": 248046, "padding_token_id": 248044,
    })


def records(prefix: str, fields: dict[str, str | int | float | Arr]) -> list[bytes]:
    kinds = {int: 4, float: 6, bool: 7, str: 8, Arr: 9}
    return [kv_bytes(prefix + key, kinds[type(value)], value) for key, value in fields.items()]


def metadata(db: SourceDB) -> tuple[list[bytes], list[bytes]]:
    t, v = db.config["text_config"], db.config["vision_config"]
    layers = t["layer_types"] + t["mtp"]["layer_types"]
    if (db.config["architectures"] != ["Qwen4MoeForConditionalGeneration"]
            or (t["hidden_size"], t["vocab_size"], t["num_hidden_layers"], t["mtp_num_hidden_layers"],
                t["num_experts"], t["num_experts_per_tok"], t["split_ngram_parts"], t["ple_layer_ids"])
            != (2048, 248320, 40, 1, 256, 8, 128, [2])
            or layers != (["linear_attention"] * 3 + ["full_attention"]) * 10 + ["full_attention"]):
        fail("expected the Clef-2 Qwen4 MoE checkpoint with MTP")
    hashes = {}
    for source, key, count in [("layer_multipliers", "layer_multipliers", 3),
                               ("ngram_heads_offsets", "head_offsets", 16),
                               ("ngram_heads_vocab_sizes", "head_vocab_sizes", 16)]:
        info = db.tensors[SOURCE_PREFIX + source]
        if info["dtype"] != "I64" or info["shape"] != (count,):
            fail(f"invalid PLE buffer: {source}")
        hashes["ple." + key] = Arr(10, db.read(SOURCE_PREFIX + source).tolist())
    for offset, size in zip(hashes["ple.head_offsets"].values, hashes["ple.head_vocab_sizes"].values):
        if offset < 0 or size <= 0 or offset + size > 160003584:
            fail("PLE hash range outside native table")
    common = records("general.", {"name": "Cloudflare/clef-2", "alignment": PAGE, "file_type": 32})
    text = common + records("general.", {"architecture": "qwen4exp", "type": "model"})
    text += records("qwen4exp.", {
        "embedding_length": t["hidden_size"], "vocab_size": t["vocab_size"],
        "block_count": len(layers), "nextn_predict_layers": 1, "context_length": t["max_position_embeddings"],
        "attention.head_count": t["num_attention_heads"], "attention.head_count_kv": t["num_key_value_heads"],
        "attention.key_length": t["head_dim"], "attention.value_length": t["head_dim"],
        "attention.layer_norm_rms_epsilon": t["rms_norm_eps"],
        "attention.indexer.head_count": t["indexer_n_heads"], "attention.indexer.key_length": t["indexer_head_dim"],
        "attention.indexer.top_k": t["indexer_budget"], "full_attention_interval": t["full_attention_interval"],
        "attention.compress_ratios": Arr(10, [0 if l == "linear_attention" else t["indexer_compress_ratio"] for l in layers]),
        "rope.freq_base": float(t["rope_parameters"]["rope_theta"]),
        "rope.dimension_count": int(t["head_dim"] * t["partial_rotary_factor"]),
        "expert_count": t["num_experts"], "expert_used_count": t["num_experts_per_tok"],
        "expert_feed_forward_length": t["moe_intermediate_size"],
        "expert_shared_feed_forward_length": t["shared_expert_intermediate_size"],
        "hyper_connection.count": t["hc_count"], "hyper_connection.low_rank": t["hc_lowrank"],
        "ssm.conv_kernel": t["linear_conv_kernel_dim"], "ssm.state_size": t["linear_key_head_dim"],
        "ssm.group_count": t["linear_num_key_heads"], "ssm.time_step_rank": t["linear_num_value_heads"],
        "ssm.inner_size": t["linear_num_value_heads"] * t["linear_value_head_dim"],
        "ple.layers": Arr(10, [1]), "ple.ngram_size": t["ngram_size"], "ple.heads_per_ngram": t["heads_per_ngram"],
        "ple.conv_kernel": t["ple_conv_kernel_size"], "ple.eos_token_id": t["eos_token_id"],
        "embedding_length_per_layer_input": 128, **hashes,
    })
    vision = common + records("", {"general.architecture": "clip", "clip.projector_type": "qwen3vl_merger"})
    vision += records("clip.vision.", {
        "embedding_length": v["hidden_size"], "feed_forward_length": v["intermediate_size"],
        "attention.head_count": v["num_heads"], "block_count": v["depth"], "patch_size": v["patch_size"],
        "spatial_merge_size": v["spatial_merge_size"], "projection_dim": v["out_hidden_size"],
    })
    return text + tokenizer(db.root), vision


def plan(db: SourceDB) -> tuple[Plan, Plan]:
    # Validate shapes up front. Only read a payload when the writer calls its chunk.
    text: Plan = []
    vision: Plan = []
    used = {SOURCE_PREFIX + k for k in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")}
    for name, info in db.tensors.items():
        shard = db.shards[info["filename"]]
        if not shard["data_offset"] <= info["offset"] <= shard["size"] - info["nbytes"]:
            fail(f"invalid source extent: {name}")

    def part(name: str, shape: tuple[int, ...], transform: Callable[[np.ndarray], np.ndarray] = np.asarray) -> Chunk:
        info = db.tensors[name]
        if info["dtype"] != "BF16" or info["shape"] != shape:
            fail(f"expected BF16 {shape}: {name}")
        used.add(name)
        return lambda: transform(db.read(name))

    def add(name: str, shape: tuple[int, ...], *parts: Chunk, f32: bool = False) -> None:
        spec = TensorSpec(name, "F32" if f32 else "BF16", shape, "clef", name)
        (vision if name.startswith(("v.", "mm.")) else text).append((spec, parts))

    def norm(dst: str, src: str, width: int) -> None:
        add(dst + ".weight", (width,), part(src + ".weight", (width,), lambda x: bf16_to_f32(x) + 1), f32=True)

    def matrix(dst: str, src: str, shape: tuple[int, ...]) -> None:
        add(dst + ".weight", shape, part(src + ".weight", shape))

    matrix("token_embd", LANG + "embed_tokens", (248320, 2048))
    matrix("output", "lm_head", (248320, 2048))
    for dst, src in [("output_hc", LANG), ("blk.40.nextn.hc_head", "mtp.")]:
        mixer = src + "hyper_connection_mixer."
        norm(dst + "_norm", mixer + "hc_norm", 8192)
        matrix(dst + "_down", mixer + "input_mix_weight_down", (256, 8192))
        matrix(dst + "_up", mixer + "input_mix_weight_up", (8192, 256))
    norm("blk.40.nextn.enorm", "mtp.pre_fc_norm_embedding", 2048)
    norm("blk.40.nextn.hnorm", "mtp.pre_fc_norm_hidden", 8192)
    emb, hidden = [part(f"mtp.fc_{key}.weight", (2048, 2048)) for key in ("embedding", "hidden")]
    add("blk.40.nextn.eh_proj.weight", (2048, 4096), lambda: np.concatenate((emb(), hidden()), axis=1))

    # HF groups two V heads under each K; DS4 tiles K heads twice.
    heads = np.arange(32).reshape(16, 2).T.flatten()
    rows = np.arange(4096).reshape(32, 128)[heads].flatten()
    qkv = np.concatenate((np.arange(4096), 4096 + rows))
    for i in range(41):
        p = LANG + f"layers.{i}." if i < 40 else "mtp.layers.0."
        b = f"blk.{i}."
        for kind, module in [("attn", "attn"), ("ffn", "mlp")]:
            hc, src = b + "hc_" + kind, p + module + "_hyper_connection."
            norm(hc + "_norm", src + "hc_norm", 8192)
            matrix(hc + "_up", src + "input_mix_weight_up", (8192, 256))
            add(hc + "_down_inject.weight", (260, 8192), part(src + "input_mix_weight_down.weight", (256, 8192)),
                part(src + "block_inject_weight.weight", (4, 8192)))
        if i < 40 and (i + 1) % 4:
            a = p + "linear_attn."
            add(b + "attn_qkv_gate.weight", (12288, 2048),
                part(a + "in_proj_qkv.weight", (8192, 2048), lambda x: x[qkv]),
                part(a + "in_proj_z.weight", (4096, 2048), lambda x: x[rows]))
            add(b + "ssm_out.weight", (2048, 4096), part(a + "out_proj.weight", (2048, 4096), lambda x: x[:, rows]))
            add(b + "ssm_beta_alpha.weight", (64, 2048),
                *(part(a + f"in_proj_{k}.weight", (32, 2048), lambda x: x[heads]) for k in "ba"))
            add(b + "ssm_conv1d.weight", (8192, 4),
                part(a + "conv1d.weight", (8192, 1, 4), lambda x: bf16_to_f32(x[qkv, 0])), f32=True)
            add(b + "ssm_a", (32,), part(a + "A_log", (32,), lambda x: -np.exp(bf16_to_f32(x[heads]))), f32=True)
            add(b + "ssm_dt.bias", (32,), part(a + "dt_bias", (32,), lambda x: bf16_to_f32(x[heads])), f32=True)
            add(b + "ssm_norm.weight", (128,), part(a + "norm.weight", (128,), bf16_to_f32), f32=True)
        else:
            a = p + "self_attn."
            for key, width in [("q", 8192), ("k", 512), ("v", 512)]:
                matrix(b + "attn_" + key, a + key + "_proj", (width, 2048))
            matrix(b + "attn_output", a + "o_proj", (2048, 4096))
            for key, span in [("q", slice(0, 512)), ("k", slice(512, 640))]:
                norm(b + "attn_" + key + "_norm", a + key + "_norm", 256)
                norm(b + "indexer." + key + "_norm", a + "indexer." + key + "_layernorm", 128)
                add(b + f"indexer.{key}_proj.weight", (span.stop - span.start, 2048),
                    part(a + "indexer.index_qk_proj.weight", (640, 2048), lambda x, s=span: x[s]))
        m = p + "mlp."
        add(b + "ffn_gate_inp.weight", (256, 2048), part(m + "gate.weight", (256, 2048), bf16_to_f32), f32=True)
        add(b + "ffn_gate_inp_shexp.weight", (2048,), part(m + "shared_expert_gate.weight", (1, 2048), bf16_to_f32), f32=True)
        for k, key in enumerate(("gate", "up")):
            add(b + f"ffn_{key}_exps.weight", (256, 512, 2048),
                part(m + "experts.gate_up_proj", (256, 1024, 2048), lambda x, j=k: x[:, j*512:(j+1)*512]))
            matrix(b + f"ffn_{key}_shexp", m + f"shared_expert.{key}_proj", (512, 2048))
        add(b + "ffn_down_exps.weight", (256, 2048, 512), part(m + "experts.down_proj", (256, 2048, 512)))
        matrix(b + "ffn_down_shexp", m + "shared_expert.down_proj", (2048, 512))

    ple = LANG + "layers.1.ple."
    for key in ("key", "query", "conv"):
        norm("blk.1.ple_norm_" + key, ple + "norm_" + key, 8192)
    matrix("blk.1.ple_key", ple + "key_proj", (8192, 2048))
    matrix("blk.1.ple_value", ple + "value_proj", (2048, 2048))
    add("blk.1.ple_conv1d.weight", (8192, 4), part(ple + "conv1d.weight", (8192, 1, 4), bf16_to_f32), f32=True)
    add(NGRAM, (160003584, 128), *(part(SOURCE_PREFIX + f"ngram_embedding.shard_{j}.weight", (1250028, 128))
                                  for j in range(128)))

    v = "model.visual."
    for j, suffix in enumerate(("", ".1")):
        add("v.patch_embd.weight" + suffix, (1152, 3, 16, 16),
            part(v + "patch_embed.proj.weight", (1152, 3, 2, 16, 16), lambda x, t=j: x[:, :, t]))
    add("v.position_embd.weight", (2304, 1152), part(v + "pos_embed.weight", (2304, 1152), bf16_to_f32), f32=True)
    add("v.patch_embd.bias", (1152,), part(v + "patch_embed.proj.bias", (1152,), bf16_to_f32), f32=True)

    def affine(dst: str, src: str, shape: tuple[int, ...]) -> None:
        for suffix, dims in [(".weight", shape), (".bias", shape[:1])]:
            wide = len(dims) == 1
            add(dst + suffix, dims, part(src + suffix, dims, bf16_to_f32 if wide else np.asarray), f32=wide)

    affine("v.post_ln", v + "merger.norm", (1152,))
    affine("mm.0", v + "merger.linear_fc1", (4608, 4608))
    affine("mm.2", v + "merger.linear_fc2", (2048, 4608))
    for i in range(27):
        b, p = f"v.blk.{i}.", v + f"blocks.{i}."
        for dst, src, dims in [("ln1", "norm1", (1152,)), ("ln2", "norm2", (1152,)),
                               ("attn_qkv", "attn.qkv", (3456, 1152)), ("attn_out", "attn.proj", (1152, 1152)),
                               ("ffn_up", "mlp.linear_fc1", (4304, 1152)), ("ffn_down", "mlp.linear_fc2", (1152, 4304))]:
            affine(b + dst, p + src, dims)
    if used != set(db.tensors):
        fail(f"unexpected checkpoint tensors: {sorted(set(db.tensors) ^ used)}")
    return text, vision


def directory(tensors: Plan, fields: list[bytes]) -> bytes:
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(fields)))
    header.extend(b"".join(fields))
    offset = 0
    for spec, _ in tensors:
        spec.offset = offset
        header.extend(tensor_header(spec))
        offset += align(spec.nbytes, PAGE)
    return bytes(header) + bytes(-len(header) % PAGE)


def write(out: IO[bytes], tensors: Plan, header: bytes) -> None:
    out.write(header)
    start = out.tell()
    for spec, chunks in tensors:
        out.seek(start + spec.offset)
        for load in chunks:
            out.write(np.ascontiguousarray(load()))
        if out.tell() != start + spec.offset + spec.nbytes:
            fail(f"wrong payload size: {spec.name}")
    out.write(bytes(-out.tell() % PAGE))


def convert(root: Path, output: Path | None) -> None:
    db = SourceDB(root)
    plans = plan(db)
    headers = [directory(tensors, fields) for tensors, fields in zip(plans, metadata(db), strict=True)]
    print(f"{len(db.shards)} shards, {len(plans[0])} language tensors, {len(plans[1])} vision tensors", flush=True)
    if output is None:
        return
    if output.exists():
        raise FileExistsError(output)
    with tempfile.NamedTemporaryFile(dir=output.parent) as out:
        for tensors, header in zip(plans, headers, strict=True):
            write(out.file, tensors, header)
        out.flush()
        output.hardlink_to(out.name)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    convert(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else None)
