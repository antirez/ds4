#!/usr/bin/env python3
"""Losslessly convert Amazon-FMR/Ergo-dspark safetensors checkpoints to GGUF v3.

Streams tensors in bounded chunks using NumPy only (no PyTorch dependency).
Supports both single-file model.safetensors and sharded model.safetensors.index.json,
as well as BF16 and F32 source tensors.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import sys
import time

import numpy as np

from glm53_manifest import load_index, load_safetensors_header
from glm53_quantize import (
    QTYPE_BF16,
    QTYPE_F32,
    align,
    kv_bool,
    kv_f32,
    kv_string,
    kv_u32,
    kv_u32_array,
    print_plan,
    qtype_nbytes,
    read_exact,
    tensor_header,
)

ALIGNMENT = 16384
CHUNK_BYTES = 16 << 20  # 16 MiB streaming chunks
SOURCE_URL = "https://huggingface.co/Amazon-FMR/Ergo-dspark"
VALID_ARCHITECTURES = ("DSparkDraftModel", "Qwen3DSparkModel")
SKIP_PREFIXES = ("rotary_emb.", "embed_tokens.", "lm_head.")
SKIP_EXACT = ("mask_embedding", "mask_embedding.weight")


def fail(message: str) -> None:
    raise ValueError(message)


def bf16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Losslessly widen IEEE-754 BF16 (uint16) to float32."""
    return (np.ascontiguousarray(arr_u16, dtype="<u2").astype(np.uint32) << 16).view("<f4")


def f32_to_bf16(arr_f32: np.ndarray) -> np.ndarray:
    """Convert float32 to BF16 (uint16) using round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr_f32, dtype="<f4")
    u32 = f32.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + bias) >> np.uint32(16)).astype("<u2")
    is_nan = np.isnan(f32)
    if np.any(is_nan):
        rounded = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2"), rounded)
    return rounded


def convert_chunk(raw: bytes, src_dtype: str, dst_qtype: int) -> bytes:
    """Convert a raw byte chunk from src_dtype ('BF16'/'F32') to dst_qtype."""
    if src_dtype == "BF16":
        if dst_qtype == QTYPE_BF16:
            return raw
        if dst_qtype == QTYPE_F32:
            return bf16_to_f32(np.frombuffer(raw, dtype="<u2")).tobytes()
    elif src_dtype == "F32":
        if dst_qtype == QTYPE_F32:
            return raw
        if dst_qtype == QTYPE_BF16:
            return f32_to_bf16(np.frombuffer(raw, dtype="<f4")).tobytes()
    fail(f"unsupported conversion {src_dtype} -> qtype {dst_qtype}")


@dataclasses.dataclass
class DSparkTensorPlan:
    name: str
    shape: tuple[int, ...]
    qtype: int
    role: str
    sources: tuple[str, ...] = ()
    zero_f32: bool = False
    offset: int = 0
    nbytes: int = 0


class SafetensorsSource:
    """Read-only view over single or sharded safetensors with optional 'model.' prefix."""

    def __init__(self, hf_dir: str):
        self.hf_dir = hf_dir
        self.tensors: dict[str, dict] = {}
        self._normalized: dict[str, str] = {}

        index_path = os.path.join(hf_dir, "model.safetensors.index.json")
        single_path = os.path.join(hf_dir, "model.safetensors")

        if os.path.isfile(index_path):
            _, weight_map = load_index(index_path)
            for shard in sorted(set(weight_map.values())):
                shard_path = os.path.join(hf_dir, shard)
                if not os.path.isfile(shard_path):
                    fail(f"missing source shard {shard_path}")
                for name, info in load_safetensors_header(shard_path).items():
                    if weight_map.get(name) != shard:
                        fail(f"index assigns {name} to {weight_map.get(name)!r}, not {shard}")
                    if name in self.tensors:
                        fail(f"duplicate source tensor {name}")
                    self._register(name, dict(info, shard=shard))
            if set(self.tensors) != set(weight_map):
                missing = sorted(set(weight_map) - set(self.tensors))
                fail(f"source headers incomplete; first missing tensor is {missing[0]}")
        elif os.path.isfile(single_path):
            for name, info in load_safetensors_header(single_path).items():
                self._register(name, dict(info, shard="model.safetensors"))
        else:
            fail(f"neither model.safetensors nor model.safetensors.index.json found in {hf_dir}")

    def _register(self, raw_name: str, info: dict) -> None:
        self.tensors[raw_name] = info
        norm = raw_name[6:] if raw_name.startswith("model.") else raw_name
        if norm in self._normalized:
            fail(f"ambiguous tensor name {norm} ({self._normalized[norm]} and {raw_name})")
        self._normalized[norm] = raw_name

    def resolve(self, norm_name: str) -> str:
        if norm_name not in self._normalized:
            fail(f"missing required source tensor {norm_name}")
        return self._normalized[norm_name]

    def has(self, norm_name: str) -> bool:
        return norm_name in self._normalized

    def info(self, raw_name: str) -> dict:
        return self.tensors[raw_name]

    def iter_converted_chunks(self, item: DSparkTensorPlan, chunk_bytes: int = CHUNK_BYTES):
        """Yield converted bytes for `item` in bounded memory chunks."""
        if item.zero_f32:
            yield b"\x00\x00\x00\x00"
            return
        for raw_name in item.sources:
            info = self.tensors[raw_name]
            src_dtype = info["dtype"]
            elem_bytes = 2 if src_dtype == "BF16" else 4
            aligned_chunk = max(elem_bytes, (chunk_bytes // elem_bytes) * elem_bytes)
            shard_path = os.path.join(self.hf_dir, info["shard"])
            remaining = info["nbytes"]
            pos = info["offset"]
            with open(shard_path, "rb") as fp:
                fp.seek(pos)
                while remaining > 0:
                    take = min(remaining, aligned_chunk)
                    raw = read_exact(fp, take, raw_name)
                    remaining -= take
                    yield convert_chunk(raw, src_dtype, item.qtype)


def _cfg_get(config: dict, dflash: dict, key: str, default=None):
    if key in dflash and dflash[key] is not None:
        return dflash[key]
    if key in config and config[key] is not None:
        return config[key]
    return default


def resolve_is_causal(config: dict, dflash: dict) -> bool:
    if config.get("is_causal") is not None:
        return bool(config["is_causal"])
    if dflash.get("causal") is not None:
        return bool(dflash["causal"])
    layer_types = config.get("layer_types")
    if layer_types:
        unique = set(layer_types)
        if len(unique) > 1:
            fail(f"mixed causal/non-causal layer_types are not supported: {layer_types}")
        return unique == {"sliding_attention"}
    return False


def parse_target_layer_ids(raw: str | None, config: dict, dflash: dict) -> tuple[list[int], int]:
    if raw is not None:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            fail("--target-layer-ids must not be empty")
        try:
            ids = [int(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"invalid --target-layer-ids {raw!r}") from exc
    else:
        ids = _cfg_get(config, dflash, "target_layer_ids")
        if not isinstance(ids, list) or not ids:
            fail("missing or empty target_layer_ids in config")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in ids):
            fail(f"target_layer_ids must be integers: {ids!r}")

    if any(x < 0 for x in ids):
        fail(f"target_layer_ids must be non-negative: {ids!r}")
    if any(a >= b for a, b in zip(ids, ids[1:])):
        fail(f"target_layer_ids must be strictly increasing: {ids!r}")

    num_target_layers = config.get("num_target_layers")
    if num_target_layers is None:
        num_target_layers = max(ids) + 1
    elif raw is not None and max(ids) + 1 > num_target_layers:
        num_target_layers = max(ids) + 1
    elif max(ids) >= num_target_layers:
        fail(f"target_layer_ids {ids} exceeds num_target_layers={num_target_layers}")

    return ids, int(num_target_layers)


def validate_config(config: dict, target_layer_ids_override: str | None) -> dict:
    archs = config.get("architectures") or []
    if not any(a in VALID_ARCHITECTURES for a in archs):
        fail(f"unsupported architectures {archs!r}; expected one of {VALID_ARCHITECTURES}")
    if config.get("model_type") != "qwen3":
        fail(f"unsupported model_type {config.get('model_type')!r}; expected 'qwen3'")

    dflash = config.get("dflash_config") or {}
    target_layer_ids, num_target_layers = parse_target_layer_ids(target_layer_ids_override, config, dflash)

    block_size = _cfg_get(config, dflash, "block_size")
    markov_rank = _cfg_get(config, dflash, "markov_rank")
    mask_token_id = _cfg_get(config, dflash, "mask_token_id")
    if block_size is None or markov_rank is None or mask_token_id is None:
        fail("config must specify block_size, markov_rank, and mask_token_id")

    enable_conf = bool(_cfg_get(config, dflash, "enable_confidence_head", False))
    conf_with_markov = bool(_cfg_get(config, dflash, "confidence_head_with_markov", False))
    sliding_window = config.get("sliding_window")
    if sliding_window is None:
        sliding_window = 0

    return {
        "num_hidden_layers": int(config["num_hidden_layers"]),
        "hidden_size": int(config["hidden_size"]),
        "intermediate_size": int(config["intermediate_size"]),
        "num_attention_heads": int(config["num_attention_heads"]),
        "num_key_value_heads": int(config["num_key_value_heads"]),
        "head_dim": int(config["head_dim"]),
        "vocab_size": int(config["vocab_size"]),
        "rms_norm_eps": float(config["rms_norm_eps"]),
        "rope_theta": float(config["rope_theta"]),
        "sliding_window": int(sliding_window),
        "is_causal": resolve_is_causal(config, dflash),
        "block_size": int(block_size),
        "markov_rank": int(markov_rank),
        "mask_token_id": int(mask_token_id),
        "target_layer_ids": target_layer_ids,
        "num_target_layers": num_target_layers,
        "enable_confidence_head": enable_conf,
        "confidence_head_with_markov": conf_with_markov,
    }


def build_plan(db: SafetensorsSource, cfg: dict) -> list[DSparkTensorPlan]:
    dim = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    nq = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    vocab = cfg["vocab_size"]
    rank = cfg["markov_rank"]
    n_targets = len(cfg["target_layer_ids"])

    plan: list[DSparkTensorPlan] = []
    consumed: set[str] = set()

    def claim(norm_name: str, expected_shape: tuple[int, ...]) -> str:
        raw_name = db.resolve(norm_name)
        info = db.info(raw_name)
        if info["dtype"] not in ("BF16", "F32"):
            fail(f"{raw_name}: unsupported dtype {info['dtype']!r}; expected BF16 or F32")
        if tuple(info["shape"]) != expected_shape:
            fail(f"{raw_name}: expected shape {list(expected_shape)}, got {info['shape']}")
        consumed.add(raw_name)
        return raw_name

    def add(dst: str, norm_src: str, pt_shape: tuple[int, ...], qtype: int, role: str) -> None:
        raw_src = claim(norm_src, pt_shape)
        plan.append(
            DSparkTensorPlan(
                name=dst,
                shape=tuple(reversed(pt_shape)),
                qtype=qtype,
                role=role,
                sources=(raw_src,),
            )
        )

    # Validate fc.weight input block count matches len(target_layer_ids)
    fc_raw = db.resolve("fc.weight")
    fc_shape = db.info(fc_raw)["shape"]
    if len(fc_shape) != 2 or fc_shape[0] != dim or fc_shape[1] % dim != 0:
        fail(f"{fc_raw}: invalid fc.weight shape {fc_shape} for hidden_size={dim}")
    fc_blocks = fc_shape[1] // dim
    if fc_blocks != n_targets:
        fail(
            f"target_layer_ids count ({n_targets}) does not match fc.weight input blocks "
            f"({fc_shape[1]} // {dim} = {fc_blocks})"
        )

    add("dspark.fc.weight", "fc.weight", (dim, n_targets * dim), QTYPE_BF16, "projection")
    add("dspark.hidden_norm.weight", "hidden_norm.weight", (dim,), QTYPE_F32, "norm")
    add("dspark.norm.weight", "norm.weight", (dim,), QTYPE_F32, "norm")

    for l in range(cfg["num_hidden_layers"]):
        p_src = f"layers.{l}"
        p_dst = f"dspark.blk.{l}"
        add(f"{p_dst}.attn_norm.weight", f"{p_src}.input_layernorm.weight", (dim,), QTYPE_F32, "norm")
        add(f"{p_dst}.ffn_norm.weight", f"{p_src}.post_attention_layernorm.weight", (dim,), QTYPE_F32, "norm")
        add(f"{p_dst}.attn_q_norm.weight", f"{p_src}.self_attn.q_norm.weight", (hd,), QTYPE_F32, "norm")
        add(f"{p_dst}.attn_k_norm.weight", f"{p_src}.self_attn.k_norm.weight", (hd,), QTYPE_F32, "norm")

        q_raw = claim(f"{p_src}.self_attn.q_proj.weight", (nq * hd, dim))
        k_raw = claim(f"{p_src}.self_attn.k_proj.weight", (nkv * hd, dim))
        v_raw = claim(f"{p_src}.self_attn.v_proj.weight", (nkv * hd, dim))
        plan.append(
            DSparkTensorPlan(
                name=f"{p_dst}.attn_qkv.weight",
                shape=(dim, (nq + 2 * nkv) * hd),
                qtype=QTYPE_BF16,
                role="projection",
                sources=(q_raw, k_raw, v_raw),
            )
        )

        add(f"{p_dst}.attn_output.weight", f"{p_src}.self_attn.o_proj.weight", (dim, nq * hd), QTYPE_BF16, "projection")
        add(f"{p_dst}.ffn_gate.weight", f"{p_src}.mlp.gate_proj.weight", (inter, dim), QTYPE_BF16, "projection")
        add(f"{p_dst}.ffn_up.weight", f"{p_src}.mlp.up_proj.weight", (inter, dim), QTYPE_BF16, "projection")
        add(f"{p_dst}.ffn_down.weight", f"{p_src}.mlp.down_proj.weight", (dim, inter), QTYPE_BF16, "projection")

    add("dspark.markov_w1.weight", "markov_head.markov_w1.weight", (vocab, rank), QTYPE_BF16, "markov")
    add("dspark.markov_w2.weight", "markov_head.markov_w2.weight", (vocab, rank), QTYPE_BF16, "markov")

    if cfg["enable_confidence_head"]:
        conf_in = dim + (rank if cfg["confidence_head_with_markov"] else 0)
        conf_raw = claim("confidence_head.proj.weight", (1, conf_in))
        plan.append(
            DSparkTensorPlan(
                name="dspark.confidence_head.weight",
                shape=(conf_in,),
                qtype=QTYPE_F32,
                role="confidence",
                sources=(conf_raw,),
            )
        )
        if db.has("confidence_head.proj.bias"):
            add("dspark.confidence_head.bias", "confidence_head.proj.bias", (1,), QTYPE_F32, "confidence")
        else:
            plan.append(
                DSparkTensorPlan(
                    name="dspark.confidence_head.bias",
                    shape=(1,),
                    qtype=QTYPE_F32,
                    role="confidence",
                    zero_f32=True,
                )
            )

    # Check for unexpected unclaimed tensors
    unclaimed = []
    for raw_name in sorted(db.tensors):
        if raw_name in consumed:
            continue
        norm = raw_name[6:] if raw_name.startswith("model.") else raw_name
        if norm.startswith(SKIP_PREFIXES) or norm in SKIP_EXACT:
            continue
        unclaimed.append(raw_name)
    if unclaimed:
        fail(f"unexpected unclaimed tensors: {unclaimed[:10]}")

    offset = 0
    for item in plan:
        item.offset = offset
        item.nbytes = qtype_nbytes(item.qtype, item.shape)
        offset += align(item.nbytes, ALIGNMENT)
    return plan


def build_metadata(cfg: dict, source_revision: str | None) -> list[bytes]:
    records = [
        kv_string("general.architecture", "ergo-dspark"),
        kv_string("general.name", "Amazon Ergo DSpark"),
        kv_u32("general.alignment", ALIGNMENT),
        kv_string("general.source.url", SOURCE_URL),
    ]
    if source_revision:
        records.append(kv_string("general.source.revision", source_revision))
    records.extend([
        kv_string("dspark.target_architecture", "ergo"),
        kv_u32("dspark.block_size", cfg["block_size"]),
        kv_u32("dspark.markov_rank", cfg["markov_rank"]),
        kv_u32("dspark.mask_token_id", cfg["mask_token_id"]),
        kv_u32("dspark.noise_token_id", cfg["mask_token_id"]),
        kv_u32_array("dspark.target_layer_ids", cfg["target_layer_ids"]),
        kv_u32("dspark.num_target_layers", cfg["num_target_layers"]),
        kv_u32("dspark.block_count", cfg["num_hidden_layers"]),
        kv_u32("dspark.embedding_length", cfg["hidden_size"]),
        kv_u32("dspark.feed_forward_length", cfg["intermediate_size"]),
        kv_u32("dspark.vocab_size", cfg["vocab_size"]),
        kv_u32("dspark.attention.head_count", cfg["num_attention_heads"]),
        kv_u32("dspark.attention.head_count_kv", cfg["num_key_value_heads"]),
        kv_u32("dspark.attention.key_length", cfg["head_dim"]),
        kv_u32("dspark.attention.sliding_window", cfg["sliding_window"]),
        kv_bool("dspark.attention.is_causal", cfg["is_causal"]),
        kv_f32("dspark.rope.freq_base", cfg["rope_theta"]),
        kv_f32("dspark.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"]),
        kv_bool("dspark.enable_confidence_head", cfg["enable_confidence_head"]),
        kv_bool("dspark.confidence_head_with_markov", cfg["confidence_head_with_markov"]),
    ])
    return records


def write_gguf(out_path: str, db: SafetensorsSource, plan: list[DSparkTensorPlan], records: list[bytes], overwrite: bool) -> None:
    if os.path.exists(out_path) and not overwrite:
        fail(f"refusing to overwrite existing {out_path} (pass --overwrite)")

    data_start, _ = print_plan(plan, records, [], ALIGNMENT)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(records))
    header += b"".join(records) + b"".join(tensor_header(item) for item in plan)
    header += bytes(data_start - len(header))

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    partial = out_path + ".partial"
    try:
        with open(partial, "wb") as fp:
            fp.write(header)
            for idx, item in enumerate(plan):
                t0 = time.monotonic()
                if fp.tell() != data_start + item.offset:
                    fail(f"incorrect offset for {item.name}: {fp.tell()} != {data_start + item.offset}")
                written = 0
                for chunk in db.iter_converted_chunks(item):
                    fp.write(chunk)
                    written += len(chunk)
                if written != item.nbytes:
                    fail(f"incorrect payload size for {item.name}: {written} != {item.nbytes}")
                pad = align(item.nbytes, ALIGNMENT) - item.nbytes
                if pad:
                    fp.write(bytes(pad))
                print(f"[{idx + 1}/{len(plan)}] {item.name} ({item.nbytes} B): {time.monotonic() - t0:.2f}s", flush=True)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(partial, out_path)
    except Exception:
        if os.path.exists(partial):
            os.unlink(partial)
        raise


def verify_gguf(out_path: str, db: SafetensorsSource, plan: list[DSparkTensorPlan], records: list[bytes]) -> None:
    with open(out_path, "rb") as fp:
        expected_magic = b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(records))
        if read_exact(fp, 24, "header") != expected_magic:
            fail("GGUF header differs from source plan")
        encoded = b"".join(records) + b"".join(tensor_header(t) for t in plan)
        if read_exact(fp, len(encoded), "metadata and tensor headers") != encoded:
            fail("GGUF metadata or tensor layout differs from source plan")
        data_start = align(fp.tell(), ALIGNMENT)
        expected_size = data_start + plan[-1].offset + align(plan[-1].nbytes, ALIGNMENT)
        actual_size = os.fstat(fp.fileno()).st_size
        if actual_size != expected_size:
            fail(f"incorrect GGUF file size: {actual_size} != {expected_size}")
        for item in plan:
            fp.seek(data_start + item.offset)
            for chunk in db.iter_converted_chunks(item):
                actual = read_exact(fp, len(chunk), item.name)
                if actual != chunk:
                    fail(f"{item.name}: payload differs from source")
        print(f"PASS: all {len(plan)} tensor layouts and payloads match the source", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True, help="Path to HuggingFace checkpoint directory")
    parser.add_argument("--out", help="Output GGUF file path")
    parser.add_argument("--source-revision", default=None, help="Optional source revision string for general.source.revision")
    parser.add_argument("--target-layer-ids", default=None, help="Optional comma-separated target layer IDs override")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without writing output")
    parser.add_argument("--verify", action="store_true", help="Audit an existing --out file against source")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing --out file")
    args = parser.parse_args()

    if not args.dry_run and not args.out:
        parser.error("--out is required unless --dry-run is set")

    with open(os.path.join(args.hf, "config.json"), "rb") as fp:
        raw_config = json.load(fp)

    cfg = validate_config(raw_config, args.target_layer_ids)
    db = SafetensorsSource(args.hf)
    plan = build_plan(db, cfg)
    records = build_metadata(cfg, args.source_revision)

    if args.verify:
        verify_gguf(args.out, db, plan, records)
    elif args.dry_run:
        print_plan(plan, records, [], ALIGNMENT)
    else:
        write_gguf(args.out, db, plan, records, args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
