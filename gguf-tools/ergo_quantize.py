#!/usr/bin/env python3
"""Convert Amazon Ergo's released MXFP4 experts to calibrated IQ2_XXS / Q2_K.

All other weights retain their original scalar type. Keep those tensors together
at the front so a GPU can map/copy the dense range without paging in any experts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

from deepseek41_metadata import array_record
from glm53_manifest import load_index, load_safetensors_header
from glm53_quantize import (
    GGUF_STRING,
    QTYPE_BF16,
    QTYPE_F32,
    QTYPE_IQ2_XXS,
    QTYPE_Q2_K,
    Quantizer,
    TensorPlan,
    align,
    kv_bool,
    kv_f32,
    kv_string,
    kv_u32,
    qtype_nbytes,
    tensor_header,
)

ALIGNMENT = 16384
REVISION = "5700ec7df58ec686f71aff5705e640c03aa530f9"


def layout(c):
    if (
        c["model_type"] != "ergo"
        or c["quantization_config"]["quant_method"] != "mxfp4"
        or c["moe_latent_size"]
        or not c["moe_expert_output_rms_norm"]
        or c["moe_routing_method"] != "sigmoid_topk"
        or c["global_attention_scale"] is not None
    ):
        raise ValueError("unsupported Ergo architecture or expert format")
    dim, head, vocab = c["hidden_size"], c["head_dim"], c["vocab_size"]
    nq, nkv = c["num_attention_heads"], c["num_key_value_heads"]
    dense, shared = c["first_dense_intermediate_size"], c["shared_intermediate_size"]
    exp, mid = c["num_experts"], c["moe_intermediate_size"]
    resident, routed = [], []

    def add(src, dst, shape, dtype, transpose=False):
        resident.append(
            TensorPlan(
                dst,
                tuple(reversed(shape)),
                dtype,
                "dense",
                source=src,
                transform="transpose" if transpose else None,
            )
        )

    add("tok_embeddings.weight", "token_embd.weight", (vocab, dim), QTYPE_F32)
    add("norm.weight", "output_norm.weight", (dim,), QTYPE_F32)
    add("output.weight", "output.weight", (vocab, dim), QTYPE_BF16)
    for i in range(c["num_hidden_layers"]):

        def layer(src, dst, shape, dtype, transpose=False):
            add(f"layers.{i}.{src}", f"blk.{i}.{dst}.weight", shape, dtype, transpose)

        for src, dst in (
            ("attention_norm.weight", "attn_norm"),
            ("post_attention_norm.weight", "post_attn_norm"),
            ("post_attention_residual.scale", "attn_residual"),
            ("ffn_norm.weight", "ffn_norm"),
            ("post_ffn_norm.weight", "post_ffn_norm"),
            ("post_ffn_residual.scale", "ffn_residual"),
        ):
            layer(src, dst, (dim,), QTYPE_F32)
        layer("attention.wqkv.weight", "attn_qkv", ((nq + 2 * nkv) * head, dim), QTYPE_BF16)
        layer("attention.wo.weight", "attn_output", (dim, nq * head), QTYPE_BF16)
        for part in ("q", "k"):
            layer(f"attention.{part}_norm.weight", f"attn_{part}_norm", (head,), QTYPE_F32)
        if i < c["num_dense_blocks"]:
            layer("feed_forward.up.weight", "ffn_up", (dense, dim), QTYPE_BF16)
            layer("feed_forward.down.weight", "ffn_down", (dim, dense), QTYPE_BF16)
            continue
        layer("feed_forward.gate_kernel", "ffn_gate_inp", (exp, dim), QTYPE_BF16, True)
        layer("feed_forward.router_bias", "exp_probs_b", (exp,), QTYPE_F32)
        layer("feed_forward.expert_output_norm.scale", "ffn_exp_norm", (exp, dim), QTYPE_F32)
        layer("feed_forward.shared_expert_output_norm.scale", "ffn_shexp_norm", (dim,), QTYPE_F32)
        for part, shape, common, qt in (
            ("up", (dim, mid, exp), (shared, dim), QTYPE_IQ2_XXS),
            ("down", (mid, dim, exp), (dim, shared), QTYPE_Q2_K),
        ):
            layer(f"feed_forward.shared_{part}_proj", f"ffn_{part}_shexp", common, QTYPE_BF16, True)
            routed.append(
                TensorPlan(
                    f"blk.{i}.ffn_{part}_exps.weight",
                    shape,
                    qt,
                    "experts",
                    source=f"layers.{i}.feed_forward.{part}_proj",
                    expert_layer=i,
                    expert_part=part,
                    expert_count=exp,
                )
            )
    offset = 0
    for t in resident + routed:
        t.offset, t.nbytes = offset, qtype_nbytes(t.qtype, t.shape)
        offset += align(t.nbytes, ALIGNMENT)
    return resident + routed


def metadata(root, c, calibration_id):
    j = json.loads((root / "tokenizer.json").read_bytes())
    vocab = j["model"]["vocab"]
    tokens = sorted(vocab, key=vocab.get)
    if len(tokens) != c["vocab_size"] or any(vocab[s] != i for i, s in enumerate(tokens)):
        raise ValueError("token IDs must cover the entire vocabulary")
    merges = [" ".join(pair) for pair in j["model"]["merges"]]
    records = [
        kv_string("general.architecture", "ergo"),
        kv_string("general.name", "Amazon Ergo"),
        kv_u32("general.alignment", ALIGNMENT),
        kv_u32("general.quantization_version", 2),
        kv_string("general.source.url", f"https://huggingface.co/Amazon-FMR/Ergo/tree/{REVISION}"),
        kv_string("ergo.calibration.sha256", calibration_id),
    ]
    for key, src in (
        ("block_count", "num_hidden_layers"),
        ("context_length", "max_position_embeddings"),
        ("embedding_length", "hidden_size"),
        ("feed_forward_length", "first_dense_intermediate_size"),
        ("leading_dense_block_count", "num_dense_blocks"),
        ("expert_count", "num_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_feed_forward_length", "shared_intermediate_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
        ("attention.key_length", "head_dim"),
        ("attention.sliding_window", "local_attention_window"),
        ("attention.global_period", "global_attention_every_n_layers"),
    ):
        records.append(kv_u32("ergo." + key, c[src]))
    records += [
        kv_f32("ergo.rope.freq_base", c["rope_theta"]),
        kv_f32("ergo.attention.layer_norm_rms_epsilon", c["rms_norm_eps"]),
        kv_f32("ergo.expert_weights_scale", c["moe_routed_scaling_factor"]),
        kv_string("tokenizer.ggml.model", "bpe"),
        kv_string("tokenizer.ggml.pre", "ergo"),
        array_record("tokenizer.ggml.tokens", GGUF_STRING, tokens),
        array_record("tokenizer.ggml.merges", GGUF_STRING, merges),
        kv_u32("tokenizer.ggml.bos_token_id", vocab["<bos>"]),
        kv_u32("tokenizer.ggml.eos_token_id", vocab["<ctrl100>"]),
        kv_u32("tokenizer.ggml.eot_token_id", vocab["<ctrl100>"]),
        kv_u32("tokenizer.ggml.padding_token_id", vocab["<pad>"]),
        kv_u32("tokenizer.ggml.unknown_token_id", vocab["<unk>"]),
        kv_bool("tokenizer.ggml.add_bos_token", False),
        kv_string("tokenizer.chat_template", (root / "chat_template.jinja").read_text()),
    ]
    token_types = [1] * len(tokens)
    for s, i in vocab.items():
        if len(s) == 6 and s.startswith("<0x") and s[-1] == ">":
            token_types[i] = 6
    for item in j["added_tokens"]:
        if vocab[item["content"]] != item["id"]:
            raise ValueError("added token ID mismatch")
        token_types[item["id"]] = 3 if item["special"] else 4
    records.append(array_record("tokenizer.ggml.token_type", 5, token_types))
    return records


def unpack(codes, scales, np):
    """Ergo stores each output row in input order, low nibble first."""
    if np.any(scales == 255):
        raise ValueError("nonfinite E8M0 scale")
    lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    values = np.empty((codes.shape[0], codes.shape[1] * 2), np.float32)
    values[:, 0::2] = lut[codes & 15]
    values[:, 1::2] = lut[codes >> 4]
    blocks = values.reshape(*scales.shape, 32)
    np.ldexp(blocks, scales.astype(np.int16)[:, :, None] - 127, out=blocks)
    return values


def source_array(path, infos, key, shape, dtype, np):
    info = infos[key]
    if tuple(info["shape"]) != tuple(shape) or info["dtype"] != dtype:
        raise ValueError(f"{key}: expected {shape} {dtype}, got {info}")
    return np.memmap(
        path,
        mode="r",
        offset=info["offset"],
        shape=shape,
        dtype={"F32": "<f4", "BF16": "<u2", "U8": "u1"}[dtype],
    )


def write_tensor(fp, t, source, infos, quant, calibration, threads):
    np = quant.np
    if not t.is_expert:
        shape = t.shape if t.transform else tuple(reversed(t.shape))
        a = source_array(
            source, infos, t.source, shape, "F32" if t.qtype == QTYPE_F32 else "BF16", np
        )
        if t.transform:
            a = a.T
        # The F32 embedding alone is 8 GiB. Never allocate a full second copy.
        for start in range(0, len(a), 128):
            fp.write(np.ascontiguousarray(a[start : start + 128]).data)
        return
    width, rows, n = t.shape
    codes = source_array(source, infos, t.source, (n, rows, width // 2), "U8", np)
    scales = source_array(source, infos, t.source + "_scale", (n, rows, width // 32), "U8", np)
    importance = calibration[t.expert_part]
    counts = calibration["count"]
    if (
        importance.shape != (n, width)
        or counts.shape != (n,)
        or not np.isfinite(importance).all()
        or np.any(importance < 0)
        or not np.any(counts > 0)
    ):
        raise ValueError(f"{t.name}: invalid calibration")

    def encode(i):
        w = importance[i] if counts[i] and np.any(importance[i]) else None
        return quant.encode(unpack(codes[i], scales[i], np), t.qtype, w)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        # Keep bounded results even when a low-index worker stalls.
        for first in range(0, n, threads):
            for data in pool.map(encode, range(first, min(first + threads, n))):
                fp.write(data)


def build_header(plan, records):
    return (
        struct.pack("<4sIQQ", b"GGUF", 3, len(plan), len(records))
        + b"".join(records)
        + b"".join(tensor_header(t) for t in plan)
    )


def expert_preload_order(cal, config, calibration_id, limit):
    import numpy as np

    n = config["num_experts"]
    counts = []
    for layer in range(config["num_dense_blocks"], config["num_hidden_layers"]):
        with np.load(cal / f"layer-{layer:03d}.npz", allow_pickle=False) as data:
            if str(data["manifest"]) != calibration_id or data["count"].shape != (n,):
                raise ValueError(f"invalid calibration counts at layer {layer}")
            counts.extend(
                (int(count), layer * n + expert)
                for expert, count in enumerate(data["count"])
                if count > 0
            )
    counts.sort(key=lambda item: (-item[0], item[1]))
    return [key for _, key in counts[:limit]]


def convert(args):
    import numpy as np

    root, cal, output = args.source, args.calibration, args.output
    config = json.loads((root / "config.json").read_bytes())
    _, index = load_index(root / "model.safetensors.index.json")
    plan = layout(config)
    expected = {t.source for t in plan} | {t.source + "_scale" for t in plan if t.is_expert}
    if expected != set(index):
        raise ValueError("source index does not match the Ergo tensor layout")
    cal_id = hashlib.sha256((cal / "manifest.json").read_bytes()).hexdigest()
    records = metadata(root, config, cal_id)
    header = build_header(plan, records)
    # Reserve the record without waiting for later calibration layers. Finalize
    # it only after every shard has been durably written to the single GGUF.
    preload_key = "ergo.expert_preload_order"
    capacity = min(
        2048, config["num_experts"] * (config["num_hidden_layers"] - config["num_dense_blocks"])
    )
    reserve = len(array_record(preload_key, 4, [0] * capacity))
    base = align(len(header) + reserve, ALIGNMENT)
    shards = set(index.values())
    size = base + plan[-1].offset + plan[-1].nbytes
    print(
        f"{len(plan)} tensors, {size} bytes, dense extent {base + next(t.offset for t in plan if t.is_expert)}",
        flush=True,
    )
    if args.plan:
        return
    if args.threads < 1:
        raise ValueError("positive --threads required")
    partial = Path(str(output) + ".partial")
    journal = Path(str(output) + ".progress")
    signature = hashlib.sha256(header).hexdigest()
    quant = Quantizer(args.library)
    if output.exists():
        raise FileExistsError(output)
    with open(partial, "r+b" if partial.exists() else "x+b") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if journal.exists():
            lines = journal.read_text().splitlines()
            done = set(lines[1:])
            if (
                lines[:1] != [signature]
                or not done.issubset(shards)
                or fp.seek(0, 2) != size
                or (done != shards and os.pread(fp.fileno(), len(header), 0) != header)
            ):
                raise ValueError("partial GGUF does not match the current build")
        else:
            fp.seek(0)
            fp.write(header)
            fp.truncate(size)
            fp.flush()
            os.fsync(fp.fileno())
            journal.write_text(signature + "\n")
            done = set()
        for shard in sorted(shards):
            items = [t for t in plan if index[t.source] == shard]
            if shard in done:
                continue
            path = root / shard
            while args.wait and not path.is_file():
                time.sleep(10)
            infos = load_safetensors_header(path)
            if set(infos) != {k for k, v in index.items() if v == shard}:
                raise ValueError(f"unindexed weights in {shard}")
            layercal = None
            current_layer = None
            try:
                for t in items:
                    if t.is_expert and t.expert_layer != current_layer:
                        if layercal is not None:
                            layercal.close()
                        current_layer = t.expert_layer
                        calfile = cal / f"layer-{t.expert_layer:03d}.npz"
                        while args.wait and not calfile.is_file():
                            time.sleep(10)
                        layercal = np.load(calfile, allow_pickle=False)
                        if str(layercal["manifest"]) != cal_id:
                            raise ValueError("calibration manifest mismatch")
                    fp.seek(base + t.offset)
                    write_tensor(fp, t, path, infos, quant, layercal, args.threads)
                    if fp.tell() != base + t.offset + t.nbytes:
                        raise ValueError(f"{t.name} wrote incorrect length")
            finally:
                if layercal is not None:
                    layercal.close()
            fp.flush()
            os.fsync(fp.fileno())
            with journal.open("a") as out:
                out.write(shard + "\n")
                out.flush()
                os.fsync(out.fileno())
            print(f"completed {shard}", flush=True)
        order = expert_preload_order(cal, config, cal_id, capacity)
        # Pad to the reserved record length so a build with very few observed
        # experts cannot move tensor_data_pos across an alignment boundary.
        order += [0xFFFFFFFF] * (capacity - len(order))
        final_header = build_header(plan, [*records, array_record(preload_key, 4, order)])
        if align(len(final_header), ALIGNMENT) != base:
            raise ValueError("final GGUF tensor alignment changed")
        fp.seek(0)
        fp.write(final_header)
        fp.flush()
        os.fsync(fp.fileno())
        os.link(partial, output)
        partial.unlink()
        journal.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--library",
        default=str(
            Path(__file__).with_name(
                "libds4quants." + ("dylib" if sys.platform == "darwin" else "so")
            )
        ),
    )
    p.add_argument("--plan", action="store_true")
    p.add_argument(
        "--wait", action="store_true", help="wait for completed source and calibration shards"
    )
    convert(p.parse_args())
