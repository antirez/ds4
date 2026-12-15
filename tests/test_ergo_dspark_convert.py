#!/usr/bin/env python3
"""Unit tests for gguf-tools/ergo_dspark_convert.py."""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GGUF_TOOLS = os.path.join(REPO_ROOT, "gguf-tools")
CONVERTER = os.path.join(GGUF_TOOLS, "ergo_dspark_convert.py")
sys.path.insert(0, GGUF_TOOLS)

import ergo_dspark_convert as conv  # noqa: E402


def write_safetensors(path: str, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    """Write a safetensors file from {name: (ndarray, dtype_str)}."""
    header = {}
    chunks = []
    offset = 0
    for name, (arr, dtype_str) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        for chunk in chunks:
            fp.write(chunk)


def parse_gguf(path: str) -> dict:
    """Independent GGUF v3 parser for verification."""
    with open(path, "rb") as fp:
        data = fp.read()

    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        out = data[pos : pos + n]
        if len(out) != n:
            raise AssertionError(f"short read at {pos}")
        pos += n
        return out

    def u32() -> int:
        return struct.unpack("<I", take(4))[0]

    def u64() -> int:
        return struct.unpack("<Q", take(8))[0]

    def f32() -> float:
        return struct.unpack("<f", take(4))[0]

    def gstr() -> str:
        n = u64()
        return take(n).decode("utf-8")

    magic = take(4)
    assert magic == b"GGUF", f"bad magic {magic!r}"
    version = u32()
    assert version == 3, f"bad version {version}"
    n_tensors = u64()
    n_kv = u64()

    kvs = {}
    for _ in range(n_kv):
        key = gstr()
        vtype = u32()
        if vtype == 4:  # UINT32
            kvs[key] = u32()
        elif vtype == 6:  # FLOAT32
            kvs[key] = f32()
        elif vtype == 7:  # BOOL
            kvs[key] = bool(take(1)[0])
        elif vtype == 8:  # STRING
            kvs[key] = gstr()
        elif vtype == 9:  # ARRAY
            elem_type = u32()
            count = u64()
            assert elem_type == 4, f"unexpected array elem type {elem_type}"
            kvs[key] = [u32() for _ in range(count)]
        else:
            raise AssertionError(f"unsupported GGUF KV type {vtype} for {key}")

    tensors = {}
    for _ in range(n_tensors):
        name = gstr()
        ndims = u32()
        dims = tuple(u64() for _ in range(ndims))
        qtype = u32()
        offset = u64()
        tensors[name] = {"dims": dims, "qtype": qtype, "offset": offset}

    alignment = kvs["general.alignment"]
    data_start = (pos + alignment - 1) // alignment * alignment
    assert all(t["offset"] % alignment == 0 for t in tensors.values())

    return {
        "kvs": kvs,
        "tensors": tensors,
        "data_start": data_start,
        "raw": data,
    }


def make_synthetic_checkpoint(
    root: str,
    *,
    sharded: bool = False,
    src_dtype: str = "BF16",
    layer_type: str = "sliding_attention",
    with_prefix: bool = False,
    include_bias: bool = True,
    architecture: str = "DSparkDraftModel",
    extra_skipped: bool = False,
):
    rng = np.random.default_rng(42)
    dim = 32
    inter = 64
    nq = 4
    nkv = 2
    hd = 8
    vocab = 48
    rank = 16
    n_layers = 2
    target_ids = [1, 4, 7]
    conf_in = dim + rank

    config = {
        "architectures": [architecture],
        "model_type": "qwen3",
        "block_size": 8,
        "num_hidden_layers": n_layers,
        "hidden_size": dim,
        "intermediate_size": inter,
        "num_attention_heads": nq,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000,
        "sliding_window": 32768 if layer_type == "sliding_attention" else None,
        "layer_types": [layer_type] * n_layers,
        "vocab_size": vocab,
        "num_target_layers": 16,
        "markov_rank": rank,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "dflash_config": {
            "target_layer_ids": target_ids,
            "mask_token_id": 4,
            "markov_rank": rank,
            "markov_head_type": "vanilla",
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
            "projector_type": "dspark",
        },
    }
    with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as fp:
        json.dump(config, fp)

    def make_arr(shape):
        f32 = rng.standard_normal(shape).astype("<f4") * 0.25
        if src_dtype == "BF16":
            return conv.f32_to_bf16(f32), "BF16"
        return f32, "F32"

    raw_tensors = {}
    p = "model." if with_prefix else ""

    def put(name, shape):
        raw_tensors[p + name] = make_arr(shape)

    put("fc.weight", (dim, len(target_ids) * dim))
    put("hidden_norm.weight", (dim,))
    put("norm.weight", (dim,))
    for l in range(n_layers):
        put(f"layers.{l}.input_layernorm.weight", (dim,))
        put(f"layers.{l}.post_attention_layernorm.weight", (dim,))
        put(f"layers.{l}.self_attn.q_norm.weight", (hd,))
        put(f"layers.{l}.self_attn.k_norm.weight", (hd,))
        put(f"layers.{l}.self_attn.q_proj.weight", (nq * hd, dim))
        put(f"layers.{l}.self_attn.k_proj.weight", (nkv * hd, dim))
        put(f"layers.{l}.self_attn.v_proj.weight", (nkv * hd, dim))
        put(f"layers.{l}.self_attn.o_proj.weight", (dim, nq * hd))
        put(f"layers.{l}.mlp.gate_proj.weight", (inter, dim))
        put(f"layers.{l}.mlp.up_proj.weight", (inter, dim))
        put(f"layers.{l}.mlp.down_proj.weight", (dim, inter))
    put("markov_head.markov_w1.weight", (vocab, rank))
    put("markov_head.markov_w2.weight", (vocab, rank))
    put("confidence_head.proj.weight", (1, conf_in))
    if include_bias:
        put("confidence_head.proj.bias", (1,))

    if extra_skipped:
        raw_tensors[p + "rotary_emb.inv_freq"] = make_arr((hd // 2,))
        raw_tensors["embed_tokens.weight"] = make_arr((vocab, dim))
        raw_tensors["lm_head.weight"] = make_arr((vocab, dim))
        raw_tensors["mask_embedding"] = make_arr((dim,))

    if not sharded:
        write_safetensors(os.path.join(root, "model.safetensors"), raw_tensors)
    else:
        keys = sorted(raw_tensors)
        mid = len(keys) // 2
        shard1 = {k: raw_tensors[k] for k in keys[:mid]}
        shard2 = {k: raw_tensors[k] for k in keys[mid:]}
        write_safetensors(os.path.join(root, "model-00001-of-00002.safetensors"), shard1)
        write_safetensors(os.path.join(root, "model-00002-of-00002.safetensors"), shard2)
        weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
        weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
        with open(os.path.join(root, "model.safetensors.index.json"), "w", encoding="utf-8") as fp:
            json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map}, fp)

    return config, raw_tensors


class TestErgoDSparkConvert(unittest.TestCase):
    def test_single_file_bf16_sliding_causal(self):
        with tempfile.TemporaryDirectory() as tmp:
            hf_dir = os.path.join(tmp, "hf")
            os.makedirs(hf_dir)
            out_gguf = os.path.join(tmp, "out.gguf")
            _, raw_tensors = make_synthetic_checkpoint(
                hf_dir,
                sharded=False,
                src_dtype="BF16",
                layer_type="sliding_attention",
                with_prefix=True,
                include_bias=True,
                extra_skipped=True,
            )

            # Dry-run should succeed without creating out_gguf
            res = subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--dry-run"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("tensors:", res.stdout)
            self.assertFalse(os.path.exists(out_gguf))

            # Convert
            subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--out", out_gguf, "--source-revision", "rev123"],
                capture_output=True, text=True, check=True,
            )
            # Verify CLI
            ver = subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--out", out_gguf, "--source-revision", "rev123", "--verify"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("PASS:", ver.stdout)

            gguf = parse_gguf(out_gguf)
            kvs = gguf["kvs"]
            self.assertEqual(kvs["general.architecture"], "ergo-dspark")
            self.assertEqual(kvs["general.name"], "Amazon Ergo DSpark")
            self.assertEqual(kvs["general.alignment"], 16384)
            self.assertEqual(kvs["general.source.url"], "https://huggingface.co/Amazon-FMR/Ergo-dspark")
            self.assertEqual(kvs["general.source.revision"], "rev123")
            self.assertEqual(kvs["dspark.target_architecture"], "ergo")
            self.assertEqual(kvs["dspark.block_size"], 8)
            self.assertEqual(kvs["dspark.markov_rank"], 16)
            self.assertEqual(kvs["dspark.mask_token_id"], 4)
            self.assertEqual(kvs["dspark.noise_token_id"], 4)
            self.assertEqual(kvs["dspark.target_layer_ids"], [1, 4, 7])
            self.assertEqual(kvs["dspark.num_target_layers"], 16)
            self.assertEqual(kvs["dspark.block_count"], 2)
            self.assertEqual(kvs["dspark.embedding_length"], 32)
            self.assertEqual(kvs["dspark.feed_forward_length"], 64)
            self.assertEqual(kvs["dspark.vocab_size"], 48)
            self.assertEqual(kvs["dspark.attention.head_count"], 4)
            self.assertEqual(kvs["dspark.attention.head_count_kv"], 2)
            self.assertEqual(kvs["dspark.attention.key_length"], 8)
            self.assertEqual(kvs["dspark.attention.sliding_window"], 32768)
            self.assertIs(kvs["dspark.attention.is_causal"], True)
            self.assertAlmostEqual(kvs["dspark.rope.freq_base"], 1000000.0)
            self.assertAlmostEqual(kvs["dspark.attention.layer_norm_rms_epsilon"], 1e-12, places=15)
            self.assertIs(kvs["dspark.enable_confidence_head"], True)
            self.assertIs(kvs["dspark.confidence_head_with_markov"], True)

            # Check fused attn_qkv exact slices
            t = gguf["tensors"]["dspark.blk.0.attn_qkv.weight"]
            self.assertEqual(t["dims"], (32, (4 + 2 * 2) * 8))
            self.assertEqual(t["qtype"], 30)  # BF16
            base = gguf["data_start"] + t["offset"]
            q_bytes = raw_tensors["model.layers.0.self_attn.q_proj.weight"][0].tobytes()
            k_bytes = raw_tensors["model.layers.0.self_attn.k_proj.weight"][0].tobytes()
            v_bytes = raw_tensors["model.layers.0.self_attn.v_proj.weight"][0].tobytes()
            kv_offset = 4 * 8 * 32 * 2  # nq * head_dim * dim * 2
            self.assertEqual(len(q_bytes), kv_offset)
            self.assertEqual(gguf["raw"][base : base + kv_offset], q_bytes)
            self.assertEqual(gguf["raw"][base + kv_offset : base + kv_offset + len(k_bytes) + len(v_bytes)], k_bytes + v_bytes)

            # Check BF16 -> F32 lossless widening on norm
            hn = gguf["tensors"]["dspark.hidden_norm.weight"]
            self.assertEqual(hn["dims"], (32,))
            self.assertEqual(hn["qtype"], 0)  # F32
            hn_start = gguf["data_start"] + hn["offset"]
            got_hn = np.frombuffer(gguf["raw"][hn_start : hn_start + 32 * 4], dtype="<f4")
            expected_hn = conv.bf16_to_f32(raw_tensors["model.hidden_norm.weight"][0])
            np.testing.assert_array_equal(got_hn, expected_hn)

    def test_sharded_f32_full_attention_override_no_bias(self):
        with tempfile.TemporaryDirectory() as tmp:
            hf_dir = os.path.join(tmp, "hf")
            os.makedirs(hf_dir)
            out_gguf = os.path.join(tmp, "out.gguf")
            _, raw_tensors = make_synthetic_checkpoint(
                hf_dir,
                sharded=True,
                src_dtype="F32",
                layer_type="full_attention",
                with_prefix=False,
                include_bias=False,
                architecture="Qwen3DSparkModel",
            )
            subprocess.run(
                [
                    sys.executable, CONVERTER,
                    "--hf", hf_dir,
                    "--out", out_gguf,
                    "--target-layer-ids", "0,5,20",
                ],
                capture_output=True, text=True, check=True,
            )
            subprocess.run(
                [
                    sys.executable, CONVERTER,
                    "--hf", hf_dir,
                    "--out", out_gguf,
                    "--target-layer-ids", "0,5,20",
                    "--verify",
                ],
                capture_output=True, text=True, check=True,
            )
            gguf = parse_gguf(out_gguf)
            kvs = gguf["kvs"]
            self.assertIs(kvs["dspark.attention.is_causal"], False)
            self.assertEqual(kvs["dspark.attention.sliding_window"], 0)
            self.assertEqual(kvs["dspark.target_layer_ids"], [0, 5, 20])
            self.assertEqual(kvs["dspark.num_target_layers"], 21)
            self.assertNotIn("general.source.revision", kvs)

            # Check bias defaulted to 0.0f
            bias_t = gguf["tensors"]["dspark.confidence_head.bias"]
            b_start = gguf["data_start"] + bias_t["offset"]
            self.assertEqual(struct.unpack("<f", gguf["raw"][b_start : b_start + 4])[0], 0.0)

            # Check F32 -> BF16 round-to-nearest-even on markov_w1
            mw1_t = gguf["tensors"]["dspark.markov_w1.weight"]
            self.assertEqual(mw1_t["dims"], (16, 48))
            m_start = gguf["data_start"] + mw1_t["offset"]
            got_u16 = np.frombuffer(gguf["raw"][m_start : m_start + 48 * 16 * 2], dtype="<u2")
            exp_u16 = conv.f32_to_bf16(raw_tensors["markov_head.markov_w1.weight"][0]).reshape(-1)
            np.testing.assert_array_equal(got_u16, exp_u16)

    def test_negative_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            hf_dir = os.path.join(tmp, "hf")
            os.makedirs(hf_dir)
            out_gguf = os.path.join(tmp, "out.gguf")
            _, raw_tensors = make_synthetic_checkpoint(hf_dir)

            # 1. Bad target-layer-ids count
            res = subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--out", out_gguf, "--target-layer-ids", "0,1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)

            # 2. Non-increasing target-layer-ids
            res = subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--out", out_gguf, "--target-layer-ids", "0,5,5"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)

            # 3. Corrupted GGUF fails --verify
            subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--out", out_gguf],
                capture_output=True, text=True, check=True,
            )
            gguf = parse_gguf(out_gguf)
            norm_t = gguf["tensors"]["dspark.norm.weight"]
            with open(out_gguf, "r+b") as fp:
                fp.seek(gguf["data_start"] + norm_t["offset"])
                fp.write(b"\xff" * 16)
            res = subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--out", out_gguf, "--verify"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)

            # 4. Unexpected unclaimed tensor
            bad_tensors = dict(raw_tensors)
            bad_tensors["unexpected.weight"] = (np.zeros((4,), dtype="<u2"), "BF16")
            write_safetensors(os.path.join(hf_dir, "model.safetensors"), bad_tensors)
            res = subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--out", out_gguf, "--overwrite"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)

            # 5. Missing required tensor
            missing_tensors = dict(raw_tensors)
            del missing_tensors["norm.weight"]
            write_safetensors(os.path.join(hf_dir, "model.safetensors"), missing_tensors)
            res = subprocess.run(
                [sys.executable, CONVERTER, "--hf", hf_dir, "--out", out_gguf, "--overwrite"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
