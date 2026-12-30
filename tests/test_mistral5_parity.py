#!/usr/bin/env python3
"""End-to-end Wave 1 parity & integration tests for Mistral 5 in ds4.

Covers:
  1. F32 exact parity (score bias space, dense NoPE MQA, 8 tokens)
  2. F32 exact parity (logit bias space, DSA indexer top_k=4 over 8 tokens)
  3. Quantized GGUF paths (BF16, Q8_0, and Q8_0 + MXFP4 experts)
  4. Real checkpoint converter (--src params.json + safetensors + tekken.json)
  5. Tekken tokenizer & Mistral chat template ([SYSTEM_PROMPT], [INST], [THINK])
  6. Live --cpu autoregressive generation via ds4_session
"""

from __future__ import annotations

import array
import base64
import json
import math
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "gguf-tools"))
import mistral5_convert as m5c  # noqa: E402

DS4_BIN = os.path.join(REPO_ROOT, "ds4")
DS4_SERVER_BIN = os.path.join(REPO_ROOT, "ds4-server")
CONVERTER = os.path.join(REPO_ROOT, "gguf-tools", "mistral5_convert.py")


def run(cmd: list[str], env: dict[str, str] | None = None, binary: bool = False) -> subprocess.CompletedProcess:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    proc = subprocess.run(cmd, env=full_env, capture_output=True, text=not binary)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def load_f32(path: str) -> array.array:
    arr = array.array("f")
    with open(path, "rb") as fp:
        arr.frombytes(fp.read())
    return arr


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def run_parity_case(
    tmp: str,
    label: str,
    quant: str,
    expert_quant: str | None,
    bias_space: str,
    with_dsa: bool,
    tokens: list[int],
    max_abs_tol: float | None,
    min_cosine: float,
    require_exact_argmax: bool,
) -> None:
    gguf_path = os.path.join(tmp, f"{label}.gguf")
    ref_path = os.path.join(tmp, f"{label}_ref.bin")
    c_path = os.path.join(tmp, f"{label}_c.bin")
    tok_csv = ",".join(str(t) for t in tokens)

    conv_cmd = [
        sys.executable, CONVERTER,
        "--synthetic-mini",
        "--out", gguf_path,
        "--quant", quant,
        "--bias-space", bias_space,
        "--ref-out", ref_path,
        "--tokens", tok_csv,
    ]
    if expert_quant:
        conv_cmd += ["--expert-quant", expert_quant]
    if with_dsa:
        conv_cmd += ["--with-dsa"]
    run(conv_cmd)

    run(
        [DS4_BIN, "--cpu", "-m", gguf_path, "--first-token-test", "-p", "Hello"],
        env={
            "DS4_M5_FT_TOKENS": tok_csv,
            "DS4_M5_FT_OUT": c_path,
            "DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock"),
        },
    )

    ref = load_f32(ref_path)
    got = load_f32(c_path)
    V = 1024
    T = len(tokens)
    assert len(ref) == T * V and len(got) == T * V, (len(ref), len(got))

    worst_mad = 0.0
    worst_cos = 1.0
    argmax_matches = 0
    for t in range(T):
        r = ref[t * V : (t + 1) * V]
        g = got[t * V : (t + 1) * V]
        mad = max(abs(a - b) for a, b in zip(r, g))
        cos = cosine(r, g)
        worst_mad = max(worst_mad, mad)
        worst_cos = min(worst_cos, cos)
        ra = max(range(V), key=lambda i: r[i])
        ga = max(range(V), key=lambda i: g[i])
        if ra == ga:
            argmax_matches += 1
        elif require_exact_argmax:
            raise AssertionError(f"{label} pos={t}: argmax mismatch ref={ra} got={ga} mad={mad:.3e}")

    if max_abs_tol is not None:
        assert worst_mad <= max_abs_tol, f"{label}: worst_mad={worst_mad:.3e} > {max_abs_tol:.3e}"
    assert worst_cos >= min_cosine, f"{label}: worst_cos={worst_cos:.6f} < {min_cosine:.6f}"
    print(
        f"[PASS] {label}: T={T} worst_mad={worst_mad:.3e} worst_cos={worst_cos:.6f} "
        f"argmax={argmax_matches}/{T}"
    )


def write_safetensors(path: str, tensors: dict[str, tuple[list[int], array.array]]) -> None:
    hdr = {}
    chunks = []
    off = 0
    for name, item in tensors.items():
        if len(item) == 3:
            dtype, shape, data = item
            raw = data if isinstance(data, (bytes, bytearray)) else data.tobytes()
        else:
            shape, arr = item
            dtype = "F32"
            raw = arr.tobytes()
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for c in chunks:
            fp.write(c)


def test_calibrated_codes() -> None:
    # Each group is already rounded to its nearest representable value.
    # A correlated input across two blocks makes rounding one group up
    # better than rounding both down. Check the actual GGML bit positions.
    lib = m5c.QuantsLib()
    for qt in (m5c.QTYPE_IQ2_XXS, m5c.QTYPE_Q2_K):
        iq = qt == m5c.QTYPE_IQ2_XXS
        if iq:
            # Grid 0 is all eights, no sign bits. With d=1/2, each 32
            # weights decode to 0.5 + the high nibble of the last byte.
            block = struct.pack("<e", 0.5) + bytes(64)
            group, base, mask = 32, 0.5, 0x10
            offsets = (9, len(block) + 65)
        else:
            # Scale one, minimum zero. The last code uses bits 6 and 7.
            block = bytes([1] * 16) + bytes(64) + struct.pack("<ee", 1, 0)
            group, base, mask = 1, 0.0, 0x40
            offsets = (16, len(block) + 79)
        row = block * 2
        x = array.array("f", [base] * 512)
        pc = array.array("f", [0.0] * (4 * 512))
        for i in range(group):
            x[i] = x[511 - i] = base + 0.4
            pc[i] = pc[511 - i] = 2.0
        fit = lib.refine_expert(x.tobytes(), (512, 1), qt, row, pc.tobytes())
        changed = [(i, a ^ b) for i, (a, b) in enumerate(zip(row, fit)) if a != b]
        assert changed in ([(offsets[0], 0x10 if iq else 1)], [(offsets[1], mask)]), changed
        assert lib.refine_expert(x.tobytes(), (512, 1), qt, row, bytes(len(pc) * 4)) == row
    print("[PASS] calibration corrects correlated rounding across GGML blocks")


def test_real_checkpoint_converter(tmp: str) -> None:
    """Build a Mistral consolidated checkpoint (params.json + safetensors + tekken.json),
    convert it via --src, and verify F32 exact parity against Python reference."""
    src_dir = os.path.join(tmp, "ckpt_mini")
    os.makedirs(src_dir, exist_ok=True)

    cfg = m5c.mini_config(bias_space="logit", with_dsa=True)
    # Use one complete GGML superblock in both routed directions.
    cfg.update(expert_latent_dim=256, expert_hidden_dim=256)
    syn = m5c.make_synthetic_weights(cfg, seed=77)
    blocks = m5c.parse_hybrid_pattern(cfg["hybrid_layer_pattern"])

    # params.json matching Mistral ML5 consolidated format
    params = {
        "dim": cfg["dim"],
        "vocab_size": cfg["vocab_size"],
        "hidden_dim": cfg["hidden_dim"],
        "max_seq_len": cfg["context_length"],
        "hybrid_layer_pattern": cfg["hybrid_layer_pattern"],
        "n_heads": cfg["n_heads"],
        "n_kv_heads": cfg["n_kv_heads"],
        "head_dim": cfg["head_dim"],
        "norm_eps": cfg["norm_eps"],
        "squared_relu_tanh_clamp_scale": cfg["sqrelu_clamp"],
        "wide_residual": {
            "num_residuals": cfg["wide_residual_count"],
            "max_forget": cfg["wide_residual_max_forget"],
        },
        "gated_delta_product": {
            "n_qk_heads": cfg["gdp_qk_heads"],
            "n_v_heads": cfg["gdp_v_heads"],
            "qk_head_dim": cfg["gdp_qk_head_dim"],
            "v_head_dim": cfg["gdp_v_head_dim"],
            "conv_kernel_size": cfg["gdp_conv_kernel"],
            "num_householder": cfg["gdp_num_householder"],
            "decay": {"lower_bound": cfg["gdp_decay_lower_bound"]},
        },
        "moe": {
            "num_experts": cfg["n_experts"],
            "num_experts_per_tok": cfg["top_k"],
            "num_shared_experts": cfg["n_shared_experts"],
            "expert_latent_dim": cfg["expert_latent_dim"],
            "expert_hidden_dim": cfg["expert_hidden_dim"],
            "routed_scale": cfg["routed_scale"],
            "router_bias_space": cfg["router_bias_space"],
        },
        "dsa": {
            "top_k": cfg["dsa_top_k"],
            "indexer": {"n_heads": cfg["dsa_n_heads"], "head_dim": cfg["dsa_head_dim"]},
        },
    }
    with open(os.path.join(src_dir, "params.json"), "w", encoding="utf-8") as fp:
        json.dump(params, fp)

    # tekken.json
    specials = [
        {"rank": 0, "token_str": "<unk>"},
        {"rank": 1, "token_str": "<s>"},
        {"rank": 2, "token_str": "</s>"},
        {"rank": 3, "token_str": "[INST]"},
        {"rank": 4, "token_str": "[/INST]"},
        {"rank": 10, "token_str": "[IMG]"},
        {"rank": 12, "token_str": "[IMG_BREAK]"},
        {"rank": 13, "token_str": "[IMG_END]"},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]"},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]"},
        {"rank": 34, "token_str": "[THINK]"},
        {"rank": 35, "token_str": "[/THINK]"},
    ]
    num_special = 64
    vocab_entries = []
    for b in range(256):
        vocab_entries.append({"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii")})
    for r in range(256, cfg["vocab_size"] - num_special):
        vocab_entries.append({"rank": r, "token_bytes": base64.b64encode(f"w{r}".encode("ascii")).decode("ascii")})
    with open(os.path.join(src_dir, "tekken.json"), "w", encoding="utf-8") as fp:
        json.dump({"config": {"default_num_special_tokens": num_special}, "special_tokens": specials, "vocab": vocab_entries}, fp)

    # Map GGUF tensors back to real Mistral safetensors keys (with per-expert w1/w2 keys!)
    st: dict[str, tuple[list[int], array.array]] = {}

    def put_pt(pt_key: str, gguf_key: str) -> None:
        shape_gguf, arr, _ = syn[gguf_key]
        st[pt_key] = (list(reversed(shape_gguf)), arr)

    put_pt("tok_embeddings.weight", "token_embd.weight")
    put_pt("wide_residual_readout.read_logit", "output_wide_read.weight")
    put_pt("norm.weight", "output_norm.weight")
    put_pt("output.weight", "output.weight")

    NE = cfg["n_experts"]
    LD = cfg["expert_latent_dim"]
    FE = cfg["expert_hidden_dim"]

    for b in blocks:
        il = b["blk"]
        lid = b["layer_id"]
        lp = f"layers.{lid}"
        if b["mixer"] is not None:
            put_pt(f"{lp}.attention_connection.reader.read_logit", f"blk.{il}.attn_read.weight")
            put_pt(f"{lp}.attention_connection.writer.write_logit", f"blk.{il}.attn_write.weight")
            put_pt(f"{lp}.attention_connection.writer.discount.retention_logit", f"blk.{il}.attn_retain.weight")
            put_pt(f"{lp}.attention_norm.weight", f"blk.{il}.attn_norm.weight")
            if b["mixer"] == "*":
                put_pt(f"{lp}.attention.wq.weight", f"blk.{il}.attn_q.weight")
                put_pt(f"{lp}.attention.wk.weight", f"blk.{il}.attn_k.weight")
                put_pt(f"{lp}.attention.wv.weight", f"blk.{il}.attn_v.weight")
                put_pt(f"{lp}.attention.wo.weight", f"blk.{il}.attn_output.weight")
                put_pt(f"{lp}.attention.indexer.q_input_norm.weight", f"blk.{il}.idx_q_norm.weight")
                put_pt(f"{lp}.attention.indexer.q_input_norm.bias", f"blk.{il}.idx_q_norm.bias")
                put_pt(f"{lp}.attention.indexer.wq_b.weight", f"blk.{il}.idx_wq_b.weight")
                put_pt(f"{lp}.attention.indexer.wk.weight", f"blk.{il}.idx_wk.weight")
                put_pt(f"{lp}.attention.indexer.k_norm.weight", f"blk.{il}.idx_k_norm.weight")
                put_pt(f"{lp}.attention.indexer.k_norm.bias", f"blk.{il}.idx_k_norm.bias")
                put_pt(f"{lp}.attention.indexer.weights_proj.weight", f"blk.{il}.idx_weights.weight")
            elif b["mixer"] == "M":
                put_pt(f"{lp}.attention.wq.weight", f"blk.{il}.gdp_q.weight")
                put_pt(f"{lp}.attention.wk.weight", f"blk.{il}.gdp_k.weight")
                put_pt(f"{lp}.attention.wv.weight", f"blk.{il}.gdp_v.weight")
                put_pt(f"{lp}.attention.w_decay.weight", f"blk.{il}.gdp_decay.weight")
                put_pt(f"{lp}.attention.w_beta.weight", f"blk.{il}.gdp_beta.weight")
                put_pt(f"{lp}.attention.wo_gate.weight", f"blk.{il}.gdp_gate.weight")
                put_pt(f"{lp}.attention.wo.weight", f"blk.{il}.gdp_out.weight")
                put_pt(f"{lp}.attention.q_conv1d.weight", f"blk.{il}.gdp_q_conv.weight")
                put_pt(f"{lp}.attention.k_conv1d.weight", f"blk.{il}.gdp_k_conv.weight")
                put_pt(f"{lp}.attention.v_conv1d.weight", f"blk.{il}.gdp_v_conv.weight")
                put_pt(f"{lp}.attention.decay.A_log", f"blk.{il}.gdp_a_log.weight")
                put_pt(f"{lp}.attention.decay.dt_bias", f"blk.{il}.gdp_dt_bias.weight")
                put_pt(f"{lp}.attention.o_norm.weight", f"blk.{il}.gdp_o_norm.weight")
        if b["ffn"] is not None:
            put_pt(f"{lp}.ffn_connection.reader.read_logit", f"blk.{il}.ffn_read.weight")
            put_pt(f"{lp}.ffn_connection.writer.write_logit", f"blk.{il}.ffn_write.weight")
            put_pt(f"{lp}.ffn_connection.writer.discount.retention_logit", f"blk.{il}.ffn_retain.weight")
            put_pt(f"{lp}.ffn_norm.weight", f"blk.{il}.ffn_norm.weight")
            if b["ffn"] == "-":
                put_pt(f"{lp}.ffn.ffn.w1.weight", f"blk.{il}.ffn_up.weight")
                put_pt(f"{lp}.ffn.ffn.w2.weight", f"blk.{il}.ffn_down.weight")
            elif b["ffn"] == "E":
                put_pt(f"{lp}.shortcut_moe_reader.read_logit", f"blk.{il}.moe_sc_read.weight")
                put_pt(f"{lp}.shortcut_moe_pre_norm.weight", f"blk.{il}.moe_sc_norm.weight")
                put_pt(f"{lp}.gate.weight", f"blk.{il}.ffn_gate_inp.weight")
                put_pt(f"{lp}.router_biases", f"blk.{il}.ffn_exp_probs_b")
                put_pt(f"{lp}.routed_expert_down_proj.weight", f"blk.{il}.moe_down_proj.weight")
                put_pt(f"{lp}.routed_expert_norm.weight", f"blk.{il}.moe_up_norm.weight")
                put_pt(f"{lp}.routed_expert_up_proj.weight", f"blk.{il}.moe_up_proj.weight")
                put_pt(f"{lp}.shared_experts.w1.weight", f"blk.{il}.ffn_up_shexp.weight")
                put_pt(f"{lp}.shared_experts.w2.weight", f"blk.{il}.ffn_down_shexp.weight")
                _, up_arr, _ = syn[f"blk.{il}.ffn_up_exps.weight"]
                _, dn_arr, _ = syn[f"blk.{il}.ffn_down_exps.weight"]
                for e in range(NE):
                    st[f"{lp}.experts.{e}.w1.weight"] = ([FE, LD], up_arr[e * FE * LD : (e + 1) * FE * LD])
                    st[f"{lp}.experts.{e}.w2.weight"] = ([LD, FE], dn_arr[e * LD * FE : (e + 1) * LD * FE])

    write_safetensors(os.path.join(src_dir, "consolidated.safetensors"), st)

    out_gguf = os.path.join(tmp, "from_ckpt.gguf")
    # The released Nano checkpoint announces MTP in params.json. Forgetting
    # the predictor shard must fail before the first byte of GGUF is written.
    params_path = os.path.join(src_dir, "params.json")
    with open(params_path, "w", encoding="utf-8") as fp:
        json.dump(dict(params, mtp={"n_layers": 1, "is_moe": True}), fp)
    missing = subprocess.run([sys.executable, CONVERTER, "--src", src_dir, "--out", out_gguf,
                              "--quant", "f32"], capture_output=True, text=True)
    assert missing.returncode and "predictor weights are missing" in missing.stderr, missing.stderr
    assert not os.path.exists(out_gguf)
    with open(params_path, "w", encoding="utf-8") as fp:
        json.dump(params, fp)
    run([sys.executable, CONVERTER, "--src", src_dir, "--out", out_gguf, "--quant", "f32"])

    seq = [1, 70, 71, 72, 73, 74, 75]
    ref_logits = m5c.reference_forward(cfg, syn, seq)
    c_path = os.path.join(tmp, "from_ckpt_c.bin")
    run(
        [DS4_BIN, "--cpu", "-m", out_gguf, "--first-token-test", "-p", "Hi"],
        env={
            "DS4_M5_FT_TOKENS": ",".join(str(x) for x in seq),
            "DS4_M5_FT_OUT": c_path,
            "DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock"),
        },
    )
    got = load_f32(c_path)
    V = cfg["vocab_size"]
    worst_mad = 0.0
    for t, r in enumerate(ref_logits):
        g = got[t * V : (t + 1) * V]
        worst_mad = max(worst_mad, max(abs(a - b) for a, b in zip(r, g)))
        assert max(range(V), key=lambda i: r[i]) == max(range(V), key=lambda i: g[i])
    assert worst_mad < 1e-5, worst_mad
    print(f"[PASS] real_checkpoint_converter (--src safetensors -> GGUF -> ds4): worst_mad={worst_mad:.3e}")

    # Also test packed OCP MXFP4 routed experts (U8 weight + U8 weight_scale) and
    # real Nano/Flash params.json vision_encoder + vision_language_adapter layout.
    packed_dir = os.path.join(tmp, "ckpt_packed_mxfp4")
    os.makedirs(packed_dir, exist_ok=True)
    params_packed = dict(params)
    params_packed["vision_encoder"] = {
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "spatial_merge_size": 2,
        "hidden_size": 64,
        "image_size": 64,
        "patch_size": 8,
        "rope_theta": 10000.0,
        "projector_gelu_tanh_approximate": True,
    }
    params_packed["converted"] = {"PackMxfp4RoutedExperts": True}
    with open(os.path.join(packed_dir, "params.json"), "w", encoding="utf-8") as fp:
        json.dump(params_packed, fp)
    with open(os.path.join(packed_dir, "tekken.json"), "w", encoding="utf-8") as fp:
        json.dump({"config": {"default_num_special_tokens": num_special}, "special_tokens": specials, "vocab": vocab_entries}, fp)

    def pack_ocp_mxfp4(arr: array.array, rows: int, cols: int) -> tuple[bytes, bytes]:
        ggml = m5c.f32_to_mxfp4_bytes(arr)
        nb = cols // 32
        codes = bytearray(rows * nb * 16)
        scales = bytearray(rows * nb)
        for r in range(rows):
            for b in range(nb):
                gb = ggml[(r * nb + b) * 17 : (r * nb + b + 1) * 17]
                scales[r * nb + b] = gb[0]
                vals = [0] * 32
                for j in range(16):
                    vals[j] = gb[1 + j] & 0x0F
                    vals[16 + j] = gb[1 + j] >> 4
                cb_off = (r * nb + b) * 16
                for k in range(16):
                    codes[cb_off + k] = vals[2 * k] | (vals[2 * k + 1] << 4)
        return bytes(codes), bytes(scales)

    st_packed: dict = {}
    for k, v in st.items():
        if ".experts." not in k:
            st_packed[k] = v
    for b in blocks:
        if b["ffn"] != "E":
            continue
        il = b["blk"]
        lp = f"layers.{b['layer_id']}"
        _, up_arr, _ = syn[f"blk.{il}.ffn_up_exps.weight"]
        _, dn_arr, _ = syn[f"blk.{il}.ffn_down_exps.weight"]
        for e in range(NE):
            uc, us = pack_ocp_mxfp4(up_arr[e * FE * LD : (e + 1) * FE * LD], FE, LD)
            dc, ds = pack_ocp_mxfp4(dn_arr[e * LD * FE : (e + 1) * LD * FE], LD, FE)
            st_packed[f"{lp}.experts.{e}.w1.weight"] = ("U8", [FE, LD // 2], uc)
            st_packed[f"{lp}.experts.{e}.w1.weight_scale"] = ("U8", [FE, LD // 32], us)
            st_packed[f"{lp}.experts.{e}.w2.weight"] = ("U8", [LD, FE // 2], dc)
            st_packed[f"{lp}.experts.{e}.w2.weight_scale"] = ("U8", [LD, FE // 32], ds)

    # Add Nano/Flash-style vision_encoder + vision_language_adapter weights
    VD, VFF, VL, P, S, E = 64, 128, 2, 8, 2, cfg["dim"]
    ones = lambda n: array.array("f", [1.0] * n)
    small = lambda n: array.array("f", [0.01 * ((i % 7) - 3) for i in range(n)])
    st_packed["vision_encoder.patch_conv.weight"] = ([VD, 3, P, P], small(VD * 3 * P * P))
    st_packed["vision_encoder.ln_pre.weight"] = ([VD], ones(VD))
    for vl in range(VL):
        vp = f"vision_encoder.transformer.layers.{vl}"
        st_packed[f"{vp}.attention_norm.weight"] = ([VD], ones(VD))
        st_packed[f"{vp}.attention.wq.weight"] = ([VD, VD], small(VD * VD))
        st_packed[f"{vp}.attention.wk.weight"] = ([VD, VD], small(VD * VD))
        st_packed[f"{vp}.attention.wv.weight"] = ([VD, VD], small(VD * VD))
        st_packed[f"{vp}.attention.wo.weight"] = ([VD, VD], small(VD * VD))
        st_packed[f"{vp}.ffn_norm.weight"] = ([VD], ones(VD))
        st_packed[f"{vp}.feed_forward.w1.weight"] = ([VFF, VD], small(VFF * VD))
        st_packed[f"{vp}.feed_forward.w2.weight"] = ([VD, VFF], small(VD * VFF))
        st_packed[f"{vp}.feed_forward.w3.weight"] = ([VFF, VD], small(VFF * VD))
    st_packed["pre_mm_projector_norm.weight"] = ([VD], ones(VD))
    st_packed["patch_merger.merging_layer.weight"] = ([VD, VD * S * S], small(VD * VD * S * S))
    st_packed["vision_language_adapter.w_in.weight"] = ([E, VD], small(E * VD))
    st_packed["vision_language_adapter.w_out.weight"] = ([E, E], small(E * E))

    write_safetensors(os.path.join(packed_dir, "consolidated.safetensors"), st_packed)

    out_ref_mxfp4 = os.path.join(tmp, "from_ckpt_ref_mxfp4.gguf")
    out_packed_mxfp4 = os.path.join(tmp, "from_ckpt_packed_mxfp4.gguf")
    out_packed_vis = os.path.join(tmp, "from_ckpt_packed_vis.gguf")
    run([sys.executable, CONVERTER, "--src", src_dir, "--out", out_ref_mxfp4, "--quant", "f32", "--expert-quant", "mxfp4"])
    run([sys.executable, CONVERTER, "--src", packed_dir, "--out", out_packed_mxfp4, "--quant", "f32", "--expert-quant", "mxfp4"])
    run([sys.executable, CONVERTER, "--src", packed_dir, "--vision-out", out_packed_vis])

    c_ref_mxfp4 = os.path.join(tmp, "from_ckpt_ref_mxfp4.bin")
    c_packed_mxfp4 = os.path.join(tmp, "from_ckpt_packed_mxfp4.bin")
    for gguf_in, bin_out in ((out_ref_mxfp4, c_ref_mxfp4), (out_packed_mxfp4, c_packed_mxfp4)):
        run(
            [DS4_BIN, "--cpu", "-m", gguf_in, "--first-token-test", "-p", "Hi"],
            env={
                "DS4_M5_FT_TOKENS": ",".join(str(x) for x in seq),
                "DS4_M5_FT_OUT": bin_out,
                "DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock"),
            },
        )
    a_ref = load_f32(c_ref_mxfp4)
    a_got = load_f32(c_packed_mxfp4)
    packed_mad = max(abs(x - y) for x, y in zip(a_ref, a_got))
    assert packed_mad == 0.0, f"packed OCP MXFP4 repack mismatch: mad={packed_mad:.3e}"

    # No external checkpoint or network needed for the calibration round trip.
    gpu = detect_gpu_flag()
    if gpu:
        trace = os.path.join(tmp, "latent")
        os.mkdir(trace)
        env = {"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock"),
               "DS4_M5_CALIBRATE_DIR": trace, "DS4_M5_FT_CHUNK": "4",
               "DS4_M5_FT_TOKENS": "1,67,81,69,101,80,73,71"}
        for _ in range(2):
            run([DS4_BIN, gpu, "-m", out_packed_mxfp4, "--first-token-test", "-p", "Hi"], env=env)
            for block in blocks:
                if block["ffn"] == "E":
                    path = os.path.join(trace, f"{block['blk']}.act")
                    assert os.path.getsize(path) == 8 * LD * 4
        try:
            import numpy  # noqa: F401
        except ImportError:
            print("[SKIP] fitting calibration traces requires NumPy")
        else:
            for quant in ("iq2_xxs", "q2_k"):
                calibrated = os.path.join(tmp, f"fit-{quant}.gguf")
                run([sys.executable, CONVERTER, "--src", packed_dir, "--out", calibrated,
                     "--quant", "f32", "--expert-quant", quant, "--calibration-dir", trace])
                run([DS4_BIN, gpu, "-m", calibrated, "--first-token-test", "-p", "Hi"],
                    env={"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")})
            print("[PASS] capture, reset, calibrate and reload IQ2_XXS and Q2_K")

    # Just over two merged patches by one. Rounding to the nearest
    # multiple of 16 would silently lose a column and a row.
    img_test = os.path.join(tmp, "packed_vis_33x17.png")
    _write_rgb_png(img_test, 33, 17, "gradient")
    p_vtok = run(
        [DS4_BIN, "--cpu", "-m", out_packed_mxfp4, "--vision", out_packed_vis,
         "--image", img_test, "--dump-tokens", "-p", "Hi", "--nothink"],
        env={"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")},
    )
    mv = re.search(r"\[([0-9,\s]+)\]", p_vtok.stdout)
    assert mv, f"Missing vision token dump:\n{p_vtok.stdout}"
    vids = [int(x.strip()) for x in mv.group(1).split(",") if x.strip()]
    expected_vgrid = [10, 10, 10, 12, 10, 10, 10, 13]
    assert any(vids[i : i + len(expected_vgrid)] == expected_vgrid for i in range(len(vids))), vids
    # The language quantization must not leak into the built-in encoder.
    # Compare against a separately converted BF16 GGUF, including its directory.
    combined = os.path.join(tmp, "packed-with-vision.gguf")
    run([sys.executable, CONVERTER, "--src", packed_dir, "--out", combined,
         "--quant", "q8_0", "--expert-quant", "mxfp4", "--embed-vision"])
    with open(combined, "rb") as file, open(out_packed_vis, "rb") as encoder:
        offset = os.path.getsize(combined) - os.path.getsize(out_packed_vis)
        assert offset > 0 and offset % 65536 == 0
        file.seek(offset)
        assert file.read() == encoder.read()
    built_in = run(
        [DS4_BIN, "--cpu", "-m", combined, "--image", img_test,
         "--dump-tokens", "-p", "Hi", "--nothink"],
        env={"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")},
    )
    assert built_in.stdout == p_vtok.stdout
    print("[PASS] built-in BF16 encoder with Q8_0 language projections")
    print("[PASS] packed_mxfp4_and_vision_converter: lossless MXFP4 repack (mad=0.0) + vision_encoder/adapter grid=3x2")


def test_tekken_pieces(tmp: str) -> None:
    # Offer BPE whole words spanning the boundaries too. Correct splitting
    # must keep those larger tokens out of the result.
    vocab, special = m5c.build_synthetic_tekken_tokens()
    pieces = ["Hello", "World", "HelloWorld", "234", "567", "1234567",
              "π", "Γεια", "πΓεια", "Ａbc", "ＡbcWorld"]
    for i, piece in enumerate(pieces):
        vocab[600+i] = m5c.gpt2_encode_bytes(piece.encode())
    w = m5c.GGUFWriter()
    m5c.write_mistral5_metadata(w, m5c.mini_config(), vocab, special)
    w.add_tensor("dummy", (1,), m5c.QTYPE_F32, bytes(4))
    path = os.path.join(tmp, "tekken.gguf")
    w.write(path)
    p = run([DS4_BIN, "--cpu", "-m", path, "--raw", "--dump-tokens",
             "-p", "HelloWorld1234567πΓειαＡbcWorld"])
    ids = json.loads(re.search(r"\[[0-9,\s]+\]", p.stdout).group(0))
    assert ids == [600, 601, special + ord("1"), 603, 604, 606, 607, 609, 601], ids
    print("[PASS] Tekken case transitions and right-aligned number groups")


def test_agent_prompt(tmp: str, gguf_path: str) -> None:
    # Reuse the same KV file with different settings. Only the system
    # rules are stable. The clock belongs before the tools on both runs.
    agent = os.path.join(REPO_ROOT, "ds4-agent")
    for mode in ("--think", "--nothink"):
        trace = os.path.join(tmp, "agent" + mode + ".trace")
        run([agent, "--cpu", "--non-interactive", "-m", gguf_path, "--ctx", "32768",
             mode, "-p", "Hello", "--tokens", "1", "--seed", "42", "--trace", trace],
            env={"HOME": tmp, "DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")}, binary=True)
        # One generated token may be a partial UTF-8 character.
        with open(trace, "rb") as fp:
            prompt = fp.read().split(b"prefill sync done tool_round=0")[0].decode()
        if mode == "--nothink":
            assert "sysprompt kv hit" in prompt
        ids = [int(x) for x in re.findall(r"token index=\d+ id=(\d+)", prompt)]
        control = [i for i in ids if i < 64]
        expected = [1, 17, 18, 17, 18, 5, 6]
        if mode == "--think":
            expected += [36, 37]
        expected += [3, 4]  # The model generates the first assistant token.
        assert control == expected, control
    print("[PASS] Mistral agent system messages, tools and settings on cold and cached starts")


def test_tokenizer_and_generation(tmp: str) -> None:
    gguf_path = os.path.join(tmp, "gen_mini.gguf")
    run([sys.executable, CONVERTER, "--synthetic-mini", "--out", gguf_path, "--quant", "f32"])
    lock_env = {"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")}

    test_agent_prompt(tmp, gguf_path)

    # 1. Tekken chat template with system + think
    p_think = run(
        [DS4_BIN, "--cpu", "-m", gguf_path, "--dump-tokens", "--system", "Be concise.", "-p", "Hello world", "--think"],
        env=lock_env,
    )
    m = re.search(r"\[([0-9,\s]+)\]", p_think.stdout)
    assert m, f"Missing token list in stdout:\n{p_think.stdout}"
    ids_think = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
    assert ids_think[0] == 1, f"Expected BOS=1, got {ids_think}"
    assert ids_think[1] == 17, f"Expected [SYSTEM_PROMPT]=17, got {ids_think}"
    assert 18 in ids_think and 3 in ids_think and 4 in ids_think, ids_think
    assert ids_think[-1] == 34, f"Expected trailing [THINK]=34, got {ids_think}"

    # 2. Tekken chat template with --nothink
    p_nothink = run(
        [DS4_BIN, "--cpu", "-m", gguf_path, "--dump-tokens", "--system", "Be concise.", "-p", "Hello world", "--nothink"],
        env=lock_env,
    )
    m2 = re.search(r"\[([0-9,\s]+)\]", p_nothink.stdout)
    assert m2
    ids_nothink = [int(x.strip()) for x in m2.group(1).split(",") if x.strip()]
    assert ids_nothink[-1] == 4, f"Expected trailing [/INST]=4 for --nothink, got {ids_nothink}"
    start, end = ids_think.index(36), ids_think.index(37)
    assert ids_think[start - 1] == 18 and ids_think[end + 1] == 3
    assert ids_nothink == ids_think[:start] + ids_think[end+1:-1], (ids_nothink, ids_think)
    print(f"[PASS] tekken_chat_template: think_len={len(ids_think)} nothink_len={len(ids_nothink)}")

    # 3. Live --cpu autoregressive generation via ds4_session (greedy --temp 0)
    p_gen = run(
        [DS4_BIN, "--cpu", "-m", gguf_path, "-p", "Hello world", "--nothink", "-n", "6", "--temp", "0", "--ctx", "64"],
        env=lock_env,
        binary=True,
    )
    assert p_gen.returncode == 0
    print(f"[PASS] live_cpu_generation: produced {len(p_gen.stdout.strip())} bytes cleanly")


def test_mistral5_stream_tool_retry(tmp: str) -> None:
    """A streamed chat request retries an invalid tool call like a plain one."""
    if not os.path.exists(DS4_SERVER_BIN):
        print("[SKIP] mistral5_stream_tool_retry (ds4-server not built)")
        return

    # [THINK] -> P -> [/THINK] -> [TOOL_CALLS] -> A -> [ARGS] -> { -> } -> EOS,
    # and with the same weight { -> EOS, which leaves the JSON open.
    gguf = os.path.join(tmp, "retry.gguf")
    cfg = m5c.mini_config()
    tensors = m5c.make_synthetic_weights(cfg)
    dim = cfg["dim"]
    for _, arr, _ in tensors.values():
        arr[:] = array.array("f", [0.0]) * len(arr)
    tensors["output_norm.weight"][1][:] = array.array("f", [1.0]) * dim
    chain = ((34, 144), (144, 35), (35, 9), (9, 129), (129, 32), (32, 187), (187, 189), (187, 2), (189, 2))
    for i, src in enumerate(sorted({a for a, _ in chain})):
        tensors["token_embd.weight"][1][src * dim + i] = 1.0
        for a, dst in chain:
            if a == src:
                tensors["output.weight"][1][dst * dim + i] = 2.0
    w = m5c.GGUFWriter()
    m5c.write_mistral5_metadata(w, cfg, *m5c.build_synthetic_tekken_tokens(cfg["vocab_size"]))
    for name, (shape, arr, _) in tensors.items():
        w.add_tensor(name, shape, m5c.QTYPE_F32, arr.tobytes())
    w.write(gguf)

    port = _free_port()
    base = f"http://127.0.0.1:{port}/v1"
    cmd = [DS4_SERVER_BIN, "--cpu", "-m", gguf, "--ctx", "2048", "--host", "127.0.0.1", "--port", str(port)]
    env = dict(os.environ, DS4_LOCK_FILE=os.path.join(tmp, "retry.lock"))
    body = {"model": "mistral-5-mini", "messages": [{"role": "user", "content": "Q"}], "think": True,
            "reasoning_effort": "low", "temperature": 1.0, "max_tokens": 64,
            "tools": [{"type": "function", "function": {"name": "A", "parameters": {"type": "object"}}}]}

    def streamed(seed: int) -> tuple[str, str, str, list]:
        data = json.dumps(dict(body, seed=seed, stream=True)).encode("utf-8")
        req = urllib.request.Request(base + "/chat/completions", data=data,
                                     headers={"Content-Type": "application/json"})
        finish, reasoning, content, calls = "", "", "", []
        with urllib.request.urlopen(req, timeout=30) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                for choice in json.loads(line[6:]).get("choices", []):
                    delta = choice.get("delta", {})
                    reasoning += delta.get("reasoning_content") or ""
                    content += delta.get("content") or ""
                    calls += [(c["function"].get("name"), c["function"].get("arguments"))
                              for c in delta.get("tool_calls") or []]
                    finish = choice.get("finish_reason") or finish
        return finish, reasoning, content, calls

    retried = 0
    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read())
                try:
                    _http_json(base + "/models")
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("ds4-server did not become ready")
            # The seed decides whether { is closed. Each seed runs plain and
            # streamed; both sample the same tokens and must end the same way.
            for seed in range(1, 33):
                r = _http_json(base + "/chat/completions", dict(body, seed=seed))
                plain = r["choices"][0]
                want = [(c["function"]["name"], c["function"]["arguments"])
                        for c in plain["message"].get("tool_calls") or []]
                finish, reasoning, content, calls = streamed(seed)
                assert (finish, calls) == (plain["finish_reason"], want), (seed, finish, calls, plain)
                assert content == "" and "[" not in reasoning, (seed, content, reasoning)
                if finish == "tool_calls":
                    assert calls == [("A", "{}")], (seed, calls)
                    # Two think blocks reached the client: the first answer was withheld.
                    retried += reasoning == "PP"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    assert retried, "no seed closed the JSON only on the second answer"
    print(f"[PASS] mistral5_stream_tool_retry ({retried} of 32 seeds retried)")


def detect_gpu_flag() -> str | None:
    if sys.platform == "darwin":
        return "--metal"
    if os.environ.get("DS4_TEST_CUDA") == "1" or os.path.exists("/dev/nvidia0"):
        return "--cuda"
    if os.path.exists("/dev/kfd"):
        return "--rocm"
    return None


def make_trellis_fixture(src: str, dst: str) -> None:
    """Mix new and legacy blocks in the same tiny model, without a Metal encoder."""
    import shutil
    import random
    sys.path.insert(0, os.path.join(REPO_ROOT, "gguf-tools", "ds41-fit"))
    from pack import ROUTED, TQ2, TQ2_5, scan

    shutil.copyfile(src, dst)
    rng = random.Random(123)
    seen = set()
    with open(dst, "r+b") as f:
        for name, (dims, kind, pos, start) in scan(dst)[2].items():
            if not ROUTED.fullmatch(name):
                continue
            down = name.endswith(".ffn_down_exps.weight")
            assert kind == (m5c.QTYPE_Q2_K if down else m5c.QTYPE_IQ2_XXS)
            seen.add(kind)
            f.seek(pos)
            f.write(struct.pack("<I", TQ2_5 if down else TQ2))
            # Leave every third block alone. The code bits needn't model
            # any particular distribution, but cover the full 32/40 bits.
            for i in range(math.prod(dims) // 256):
                if i % 3:
                    f.seek(start + i * (84 if down else 66))
                    bits = rng.getrandbits(640 if down else 512)
                    if down:
                        f.write(bits.to_bytes(80, "little") + struct.pack("<ee", -0.02, -0.03))
                    else:
                        f.write(struct.pack("<e", -0.02) + bits.to_bytes(64, "little"))
    assert len(seen) == 2


def test_metal_vs_cpu_parity(tmp: str) -> None:
    """Verify exact GPU (Metal/CUDA/ROCm)-vs-CPU parity across F32, BF16, Q8_0,
    Q8_0+MXFP4, dense + DSA, score + logit bias spaces, batched/chunked/1-by-1
    prefill, and byte-identical greedy autoregressive generation."""
    gpu_flag = detect_gpu_flag()
    if gpu_flag is None:
        print("[SKIP] gpu_vs_cpu_parity (no GPU detected)")
        return
    gpu_name = "Metal" if gpu_flag == "--metal" else "CUDA/ROCm"

    seq8 = [1, 65, 66, 67, 68, 69, 70, 71]
    tok_csv = ",".join(str(t) for t in seq8)
    lock_env = {"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")}

    f32_tol = 5e-5 if gpu_flag == "--metal" else 3e-4
    cases = [
        ("m5_metal_f32_score_dense", "f32", None, "score", False, f32_tol, f32_tol),
        ("m5_metal_f32_logit_dsa", "f32", None, "logit", True, f32_tol, f32_tol),
        ("m5_f32_mixed_exps", "f32", "mxfp4-q2_k", "score", True, f32_tol, f32_tol),
        ("m5_f32_q2k_exps", "f32", "q2_k", "score", True, f32_tol, f32_tol),
        ("m5_f32_iq2_exps", "f32", "iq2_xxs", "logit", True, f32_tol, f32_tol),
        ("m5_metal_f32_mxfp4_exps", "f32", "mxfp4", "score", False, f32_tol, f32_tol),
        ("m5_metal_bf16_score", "bf16", None, "score", False, f32_tol, f32_tol),
        ("m5_metal_q8_logit_dsa", "q8_0", None, "logit", True, f32_tol, 1e-2),
        ("m5_metal_q8_mxfp4_exps", "q8_0", "mxfp4", "score", False, f32_tol, 1e-2),
    ]

    for label, quant, exp_quant, bias_space, with_dsa, tol_decode, tol_prefill in cases:
        gguf = os.path.join(tmp, f"{label}.gguf")
        cpu_bin = os.path.join(tmp, f"{label}_cpu.bin")
        conv_cmd = [
            sys.executable, CONVERTER,
            "--synthetic-mini", "--out", gguf,
            "--quant", quant, "--bias-space", bias_space,
        ]
        if exp_quant:
            conv_cmd += ["--expert-quant", exp_quant]
        if with_dsa:
            conv_cmd += ["--with-dsa"]
        run(conv_cmd)

        run(
            [DS4_BIN, "--cpu", "-m", gguf, "--first-token-test", "-p", "Hi"],
            env={**lock_env, "DS4_M5_FT_TOKENS": tok_csv, "DS4_M5_FT_OUT": cpu_bin},
        )
        cpu = load_f32(cpu_bin)
        V = 1024
        T = len(seq8)

        chunks = ("8", "3", "1") if quant == "f32" else ("8", "1")
        # The 256-column MXFP4 up kernel rounds activations to Q8 on CUDA.
        # Test both production MMQ and the unrounded FP32 path against CPU.
        mixed_cuda = gpu_flag == "--cuda" and exp_quant == "mxfp4-q2_k"
        if mixed_cuda:
            chunks += ("8-mmq", "1-mmq")
        if gpu_flag == "--cuda" and quant == "q8_0":
            chunks += ("8-quality", "1-quality")
        mads = {}
        for ch in chunks:
            m_bin = os.path.join(tmp, f"{label}_m{ch}.bin")
            run(
                [DS4_BIN, gpu_flag, "-m", gguf, "--first-token-test", "-p", "Hi",
                 *(["--quality"] if ch.endswith("-quality") or (mixed_cuda and "-" not in ch) else [])],
                env={
                    **lock_env,
                    "DS4_M5_FT_TOKENS": tok_csv,
                    "DS4_M5_FT_OUT": m_bin,
                    "DS4_M5_FT_CHUNK": ch.split("-")[0],
                    **({"NVIDIA_TF32_OVERRIDE": "0"} if gpu_flag == "--cuda" else {}),
                },
            )
            got = load_f32(m_bin)
            assert len(got) == len(cpu)
            mad = max(abs(a - b) for a, b in zip(cpu, got))
            coses = [cosine(cpu[t * V : (t + 1) * V], got[t * V : (t + 1) * V]) for t in range(T)]
            mean_cos = sum(coses) / len(coses)
            arg_ok = sum(
                max(range(V), key=lambda i: cpu[t * V + i]) == max(range(V), key=lambda i: got[t * V + i])
                for t in range(T)
            )
            if ch.endswith("-quality"):
                assert mad <= f32_tol and arg_ok == T, (label, ch, mad, arg_ok)
                mads[ch] = mad
            elif ch.endswith("-mmq"):
                assert min(coses) > 0.999, (label, ch, min(coses))
                assert arg_ok == T, (label, ch, arg_ok)
                mads[ch] = mad
            elif gpu_flag == "--cuda" and quant == "q8_0":
                # CUDA ds4_gpu_matmul_q8_0_tensor uses fast dp4a/MMQ with Q8_1 activation quantization
                # (vs FP32 activations on CPU); MXFP4 exactness is verified separately by m5_metal_f32_mxfp4_exps.
                assert mean_cos >= 0.95, f"{label} chunk={ch}: mean_cos={mean_cos:.6f} < 0.95 (mad={mad:.3e})"
                mads[ch] = mad
            else:
                tol = tol_decode if ch == "1" else tol_prefill
                assert mad <= tol, f"{label} chunk={ch}: mad={mad:.3e} > {tol:.3e}"
                assert arg_ok == T, f"{label} chunk={ch}: argmax {arg_ok}/{T}"
                mads[ch] = mad
        summary = ", ".join(f"ch{k}={v:.2e}" for k, v in mads.items())
        print(f"[PASS] {label} ({gpu_name} vs CPU): {summary} argmax={arg_ok}/{T}")

    # A full expert tile, partial tiles, and a final decode-sized tail.
    # The cache holds only one layer plus three experts. Physical slots can
    # differ from the router IDs on every pass through the same layer.
    make_trellis_fixture(os.path.join(tmp, "m5_f32_iq2_exps.gguf"),
                          os.path.join(tmp, "m5_f32_trellis.gguf"))
    for label in ("m5_f32_iq2_exps", "m5_f32_q2k_exps", "m5_f32_mixed_exps", "m5_f32_trellis"):
        gguf = os.path.join(tmp, label + ".gguf")
        ids = [1] + [65 + i % 23 for i in range(195)]

        def rows(backend, *opts, chunk=97):
            out = os.path.join(tmp, "expert-rows.bin")
            run([DS4_BIN, backend, "-m", gguf, "--first-token-test", "-p", "Hi", *opts],
                env={**lock_env, "DS4_M5_FT_TOKENS": ",".join(map(str, ids)),
                     "DS4_M5_FT_OUT": out, "DS4_M5_FT_CHUNK": str(chunk), "NVIDIA_TF32_OVERRIDE": "0"})
            return load_f32(out)

        ssd = ["--ssd-streaming", "--ssd-streaming-cache-experts", "19"]
        cpu = rows("--cpu", "--quality")
        resident = rows(gpu_flag, "--quality")
        streamed = rows(gpu_flag, "--quality", *ssd)
        assert len(cpu) == len(resident) == 1024 * len(ids)
        assert len(streamed) == len(cpu)
        error = max(abs(a - b) for a, b in zip(cpu, resident))
        ssd_error = max(abs(a - b) for a, b in zip(cpu, streamed))
        delta = max(abs(a - b) for a, b in zip(resident, streamed))
        assert max(error, ssd_error) <= f32_tol, (label, error, ssd_error)
        # HIP may fuse products differently across lanes in a route tile.
        assert delta <= (1e-5 if gpu_flag == "--rocm" else 0), (label, delta)
        if label == "m5_f32_trellis":
            # Exercise the default grouped kernel and the single-token
            # path. Check real routing, including physical cache slots.
            for chunk in (1, 97):
                fast = rows(gpu_flag, chunk=chunk)
                disk = rows(gpu_flag, *ssd, chunk=chunk)
                assert len(fast) == len(disk) == len(cpu)
                assert max(abs(a - b) for a, b in zip(fast, disk)) <= 1e-5
                for i in range(0, len(cpu), 1024):
                    assert cosine(cpu[i:i+1024], fast[i:i+1024]) > 0.99999, (label, i // 1024)
        if gpu_flag == "--rocm" and label == "m5_f32_mixed_exps":
            # The fast MXFP4 product splits activations into three BF16
            # terms. Compare it to the same full-precision CPU reference.
            fast = rows(gpu_flag)
            assert len(fast) == len(cpu)
            assert max(abs(a - b) for a, b in zip(cpu, fast)) <= f32_tol
        if gpu_flag == "--cuda" and label == "m5_f32_mixed_exps":
            # The packed up product takes physical slot IDs, while the
            # grouped down product uses the original expert lists.
            fast = rows(gpu_flag)
            assert len(fast) == len(cpu)
            assert fast == rows(gpu_flag, *ssd)
            # Compare with the ungrouped path using the same Q8 activation
            # rounding. A different chunk size also moves the short tail.
            ungrouped = rows(gpu_flag, chunk=95)
            assert len(ungrouped) == len(cpu)
            for i in range(0, len(cpu), 1024):
                assert cosine(ungrouped[i:i+1024], fast[i:i+1024]) > 0.99999, (label, i // 1024)
        print(f"[PASS] grouped experts {label}: CPU max errors {error:.2e}/{ssd_error:.2e}, SSD delta {delta:.2e}")

    # Byte-identical greedy generation (--cpu vs GPU) on F32 (and Q8_0 on Metal where activations stay FP32)
    gen_labels = ("m5_metal_f32_logit_dsa", "m5_metal_q8_mxfp4_exps") if gpu_flag == "--metal" else ("m5_metal_f32_logit_dsa",)
    for label in gen_labels:
        gguf = os.path.join(tmp, f"{label}.gguf")
        p_cpu = run(
            [DS4_BIN, "--cpu", "-m", gguf, "-p", "Hello world", "--nothink", "-n", "10", "--temp", "0", "--ctx", "64"],
            env=lock_env,
            binary=True,
        )
        p_gpu = run(
            [DS4_BIN, gpu_flag, "-m", gguf, "-p", "Hello world", "--nothink", "-n", "10", "--temp", "0", "--ctx", "64"],
            env=lock_env,
            binary=True,
        )
        assert p_cpu.stdout == p_gpu.stdout, f"{label} greedy generation mismatch:\nCPU: {p_cpu.stdout!r}\nGPU: {p_gpu.stdout!r}"
        print(f"[PASS] live_generation_parity ({label}): CPU == {gpu_name} ({len(p_gpu.stdout.strip())} bytes)")


def test_metal_ssd_streaming_parity(tmp: str) -> None:
    """Verify GPU SSD expert streaming under aggressive LRU eviction (8 slots for 48 total experts)
    matches resident GPU bit-for-bit on F32+DSA and Q8_0+MXFP4, plus byte-identical generation."""
    gpu_flag = detect_gpu_flag()
    if gpu_flag is None:
        print("[SKIP] gpu_ssd_streaming_parity (no GPU detected)")
        return
    gpu_name = "Metal" if gpu_flag == "--metal" else "CUDA/ROCm"

    seq8 = [1, 65, 66, 67, 68, 69, 70, 71]
    tok_csv = ",".join(str(t) for t in seq8)
    lock_env = {"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")}
    V = 1024
    T = len(seq8)

    for label in ("m5_metal_f32_logit_dsa", "m5_metal_q8_mxfp4_exps", "m5_f32_iq2_exps", "m5_f32_mixed_exps"):
        gguf = os.path.join(tmp, f"{label}.gguf")
        res_bin = os.path.join(tmp, f"{label}_res_ch2.bin")
        ssd_bin = os.path.join(tmp, f"{label}_ssd_ch2.bin")
        run(
            [DS4_BIN, gpu_flag, "-m", gguf, "--first-token-test", "-p", "Hi"],
            env={**lock_env, "DS4_M5_FT_TOKENS": tok_csv, "DS4_M5_FT_OUT": res_bin, "DS4_M5_FT_CHUNK": "2"},
        )
        p_ssd = run(
            [DS4_BIN, gpu_flag, "--ssd-streaming", "--ssd-streaming-cache-experts", "8",
             "-m", gguf, "--first-token-test", "-p", "Hi"],
            env={**lock_env, "DS4_M5_FT_TOKENS": tok_csv, "DS4_M5_FT_OUT": ssd_bin, "DS4_M5_FT_CHUNK": "2"},
        )
        assert "SSD streaming stats:" in p_ssd.stderr, f"missing SSD stats in stderr:\n{p_ssd.stderr}"
        res = load_f32(res_bin)
        ssd = load_f32(ssd_bin)
        mad = max(abs(a - b) for a, b in zip(res, ssd))
        arg_ok = sum(
            max(range(V), key=lambda i: res[t * V + i]) == max(range(V), key=lambda i: ssd[t * V + i])
            for t in range(T)
        )
        assert mad <= 1e-6, f"{label} SSD vs resident {gpu_name} mad={mad:.3e}"
        assert arg_ok == T, f"{label} SSD argmax {arg_ok}/{T}"

        # Sixteen slots hold a whole layer. The same expert can serve many
        # tokens, so eight tokens selecting four experts each still fit.
        if label == "m5_f32_iq2_exps":
            outputs = []
            for flags in ([], ["--ssd-streaming", "--ssd-streaming-cache-experts", "16"]):
                trial = run(
                    [DS4_BIN, gpu_flag, *flags, "-m", gguf, "--first-token-test", "-p", "Hi"],
                    env={**lock_env, "DS4_M5_FT_TOKENS": tok_csv, "DS4_M5_FT_OUT": ssd_bin,
                         "DS4_M5_FT_CHUNK": "8"},
                )
                if flags:
                    assert "chunk=8" in trial.stderr, trial.stderr
                outputs.append(load_f32(ssd_bin))
            assert max(abs(a - b) for a, b in zip(*outputs)) <= 1e-6

        if label == "m5_f32_mixed_exps" and gpu_flag == "--cuda":
            # Cross the >8 token MMQ dispatch threshold. The resident and
            # SSD schedules use different bounds for the same routed rows.
            ids = ",".join(str(65 + i % 23) for i in range(96))
            outputs = []
            for flags in ([], ["--ssd-streaming", "--ssd-streaming-cache-experts", "27"]):
                run([DS4_BIN, gpu_flag, *flags, "-m", gguf, "--first-token-test", "-p", "Hi"],
                    env={**lock_env, "DS4_M5_FT_TOKENS": ids, "DS4_M5_FT_OUT": ssd_bin})
                outputs.append(load_f32(ssd_bin))
            assert max(abs(a - b) for a, b in zip(*outputs)) <= 1e-6

        # Eight slots force a two-token prefill. For MXFP4 on CUDA this
        # selects the vector kernel instead of the matrix kernel. Compare
        # like batch sizes to isolate the cache, then check the other path.
        mixed_cuda = label == "m5_f32_mixed_exps" and gpu_flag == "--cuda"
        p_res_gen = run(
            [DS4_BIN, gpu_flag, *(["--prefill-chunk", "2"] if mixed_cuda else []),
             "-m", gguf, "-p", "Hello world", "--nothink", "-n", "10", "--temp", "0", "--ctx", "64"],
            env=lock_env,
            binary=True,
        )
        p_ssd_gen = run(
            [DS4_BIN, gpu_flag, "--ssd-streaming", "--ssd-streaming-cache-experts", "8",
             "-m", gguf, "-p", "Hello world", "--nothink", "-n", "10", "--temp", "0", "--ctx", "64"],
            env=lock_env,
            binary=True,
        )
        assert p_res_gen.stdout == p_ssd_gen.stdout, f"{label} SSD greedy generation mismatch"
        if mixed_cuda:
            args = ["-m", gguf, "-p", "Hello world", "--nothink", "-n", "10",
                    "--temp", "0", "--ctx", "64"]
            resident = run([DS4_BIN, gpu_flag, *args], env=lock_env, binary=True)
            streamed = run([DS4_BIN, gpu_flag, "--ssd-streaming",
                            "--ssd-streaming-cache-experts", "27", *args], env=lock_env, binary=True)
            assert resident.stdout == streamed.stdout
        print(f"[PASS] gpu_ssd_streaming ({gpu_name}, {label}, 8-slot LRU): mad={mad:.2e} argmax={T}/{T} gen_eq=True")


def test_ssd_read_ahead(tmp: str) -> None:
    gpu = detect_gpu_flag()
    if not gpu:
        return

    # Four MoE layers, including a gap between them. The 33-slot cache
    # fits two layers, so predictions must reuse victims by the third.
    cfg = m5c.mini_config()
    cfg["hybrid_layer_pattern"] = "ME-ME*EMEM-"
    w = m5c.GGUFWriter()
    m5c.write_mistral5_metadata(w, cfg, *m5c.build_synthetic_tekken_tokens())
    for name, (shape, data, _) in m5c.make_synthetic_weights(cfg).items():
        w.add_tensor(name, shape, m5c.QTYPE_F32, data.tobytes())
    path = os.path.join(tmp, "ssd-ahead.gguf")
    w.write(path)

    # Revisit the same layers with a full cache, then finish with a
    # single token. Check every logit against the same resident batches.
    ids = [1] + [65 + (i * 13 + i // 7) % 97 for i in range(3 * 97)]
    out = os.path.join(tmp, "ahead.bin")
    env = {"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock"),
           "DS4_M5_PROFILE": "1", "DS4_M5_FT_TOKENS": ",".join(map(str, ids)),
           "DS4_M5_FT_OUT": out, "DS4_M5_FT_CHUNK": "97"}
    args = [DS4_BIN, gpu, "-m", path, "--first-token-test", "-p", "Hi"]
    run(args, env=env)
    resident = load_f32(out)
    assert len(resident) == len(ids) * cfg["vocab_size"]
    for slots in (32, 33):
        p = run([*args, "--ssd-streaming", "--ssd-streaming-cache-experts", str(slots)], env=env)
        assert "chunk=97" in p.stderr, p.stderr
        profile = re.search(r"hits=(\d+) misses=(\d+).*prefetched=(\d+) useful=(\d+)", p.stderr)
        assert profile, p.stderr
        hits, misses, issued, useful = map(int, profile.groups())
        assert hits + misses == len(ids) * 4 * cfg["top_k"]
        assert useful <= min(issued, hits)
        streamed = load_f32(out)
        assert len(streamed) == len(resident)
        assert max(abs(a - b) for a, b in zip(resident, streamed)) <= 1e-6
    print(f"[PASS] SSD read-ahead ({gpu}, 4 MoE layers, 32/33 slots, decode tail)")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _http_json(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def test_server_and_snapshot_roundtrip(tmp: str) -> None:
    """Verify ds4-server /v1/models, /v1/chat/completions, and KV snapshot save/restore
    across server restarts for Mistral 5 Mini."""
    if not os.path.exists(DS4_SERVER_BIN):
        print("[SKIP] server_and_snapshot_roundtrip (ds4-server not built)")
        return

    gguf = os.path.join(tmp, "m5_metal_f32_logit_dsa.gguf")
    if not os.path.exists(gguf):
        run([sys.executable, CONVERTER, "--synthetic-mini", "--out", gguf, "--quant", "f32", "--bias-space", "logit", "--with-dsa"])

    kv_dir = os.path.join(tmp, "kv_cache")
    os.makedirs(kv_dir, exist_ok=True)
    gpu_flag = detect_gpu_flag()
    backend_flag = gpu_flag if gpu_flag else "--cpu"

    def run_server_once(extra_flags: list[str]) -> tuple[dict, str, str]:
        port = _free_port()
        cmd = [
            DS4_SERVER_BIN, backend_flag, "-m", gguf,
            "--host", "127.0.0.1", "--port", str(port),
            "--ctx", "128", "--kv-disk-dir", kv_dir,
            "--kv-cache-min-tokens", "1",
            "--kv-cache-continued-interval-tokens", "1",
            "--kv-cache-boundary-trim-tokens", "0",
            "--kv-cache-boundary-align-tokens", "1",
            *extra_flags,
        ]
        env = os.environ.copy()
        env["DS4_LOCK_FILE"] = os.path.join(tmp, f"ds4_srv_{port}.lock")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)
        try:
            base = f"http://127.0.0.1:{port}"
            models = None
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError(f"ds4-server exited early ({proc.returncode}):\n{proc.stderr.read()}")
                try:
                    models = _http_json(f"{base}/v1/models")
                    break
                except Exception:
                    time.sleep(0.1)
            assert models is not None, "ds4-server did not become ready"
            r1 = _http_json(f"{base}/v1/chat/completions", {
                "model": "mistral-5-mini-chat",
                "messages": [{"role": "user", "content": "Hello Mistral"}],
                "max_tokens": 8,
                "temperature": 0.0,
            })
            c1 = r1["choices"][0]["message"]["content"]
            r2 = _http_json(f"{base}/v1/chat/completions", {
                "model": "mistral-5-mini-chat",
                "messages": [
                    {"role": "user", "content": "Hello Mistral"},
                    {"role": "assistant", "content": c1},
                    {"role": "user", "content": "Continue"},
                ],
                "max_tokens": 8,
                "temperature": 0.0,
            })
            c2 = r2["choices"][0]["message"]["content"]
            return models, c1, c2
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    models, c1_a, c2_a = run_server_once([])
    ids = [m["id"] for m in models["data"]]
    assert "mistral-5-mini" in ids and "mistral-5-mini-chat" in ids and "mistral-5-mini-reasoner" in ids, f"unexpected models: {ids}"
    kv_files = [f for f in os.listdir(kv_dir) if f.endswith(".ds4kv") or f.endswith(".kv") or not f.startswith(".")]
    assert len(kv_files) > 0, f"expected saved KV snapshot in {kv_dir}"

    # Restart server pointing at the same --kv-disk-dir (with --ssd-streaming when on GPU!)
    extra = ["--ssd-streaming", "--ssd-streaming-cache-experts", "8"] if gpu_flag else []
    _, c1_b, c2_b = run_server_once(extra)
    assert c1_a == c1_b and c2_a == c2_b, f"snapshot roundtrip mismatch: ({c1_a!r}, {c2_a!r}) != ({c1_b!r}, {c2_b!r})"
    print(f"[PASS] server_and_snapshot_roundtrip ({backend_flag}): models={ids}, snapshots={len(kv_files)}, exact_restore=True")


def test_mtp_speculative_parity(tmp: str) -> None:
    """Verify embedded Mistral 5 MTP speculative decoding (--mtp / --mtp-timing)
    is byte-for-byte identical to plain greedy decoding across CPU, GPU (Metal/CUDA/ROCm),
    and GPU SSD streaming, including a quantized MoE predictor."""
    lock_env = {"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")}
    gpu_flag = detect_gpu_flag()

    for label, quant, exp_quant, mtp_flag in (
        ("m5_mtp_f32_dsa", "f32", None, "--with-mtp"),
        ("m5_mtp_q8_mxfp4", "q8_0", "mxfp4", "--with-mtp"),
        ("m5_moe_mtp_f32_dsa", "f32", None, "--with-moe-mtp"),
        ("m5_moe_mtp_iq2", "q8_0", "iq2_xxs", "--with-moe-mtp"),
        ("m5_moe_mtp_tq2", "q8_0", "tq2", "--with-moe-mtp"),
        ("m5_moe_mtp_q8_mxfp4", "q8_0", "mxfp4", "--with-moe-mtp"),
    ):
        gguf = os.path.join(tmp, f"{label}.gguf")
        conv = [
            sys.executable, CONVERTER,
            "--synthetic-mini", "--out", gguf,
            "--quant", quant, "--bias-space", "logit",
            "--with-dsa", mtp_flag,
        ]
        if exp_quant == "tq2":
            make_trellis_fixture(os.path.join(tmp, "m5_moe_mtp_iq2.gguf"), gguf)
        else:
            if exp_quant:
                conv += ["--expert-quant", exp_quant]
            run(conv)

        base_args = ["-m", gguf, "-p", "Hello world", "--nothink", "-n", "12", "--temp", "0", "--ctx", "64"]
        p_cpu = run([DS4_BIN, "--cpu", *base_args], env=lock_env, binary=True)
        p_cpu_mtp = run([DS4_BIN, "--cpu", "--mtp-timing", *base_args], env=lock_env, binary=True)
        assert p_cpu.stdout == p_cpu_mtp.stdout, f"{label} CPU MTP mismatch"
        assert b"Mistral 5 MTP stats: cycles=" in p_cpu_mtp.stderr, f"missing CPU MTP stats:\n{p_cpu_mtp.stderr!r}"

        if gpu_flag:
            p_gpu = run([DS4_BIN, gpu_flag, *base_args], env=lock_env, binary=True)
            p_gpu_mtp = run([DS4_BIN, gpu_flag, "--mtp-timing", *base_args], env=lock_env, binary=True)
            p_ssd = run(
                [DS4_BIN, gpu_flag, "--ssd-streaming", "--ssd-streaming-cache-experts", "8", *base_args],
                env=lock_env,
                binary=True,
            )
            p_ssd_mtp = run(
                [DS4_BIN, gpu_flag, "--ssd-streaming", "--ssd-streaming-cache-experts", "8",
                 "--mtp-timing", *base_args],
                env=lock_env,
                binary=True,
            )
            assert p_gpu.stdout == p_gpu_mtp.stdout, f"{label} GPU MTP mismatch:\n{p_gpu.stdout!r}\n{p_gpu_mtp.stdout!r}"
            assert p_ssd.stdout == p_ssd_mtp.stdout, f"{label} SSD MTP mismatch:\n{p_ssd.stdout!r}\n{p_ssd_mtp.stdout!r}"
            if quant == "f32":
                assert p_cpu.stdout == p_gpu.stdout == p_ssd.stdout, f"{label} F32 cross-backend mismatch"
            assert b"Mistral 5 MTP stats: cycles=" in p_gpu_mtp.stderr
            assert b"Mistral 5 MTP stats: cycles=" in p_ssd_mtp.stderr
            if exp_quant == "iq2_xxs":
                # Single-byte tokens in this fixture. Cross 256 keys, then
                # switch from dense attention to 265 selected keys. Both
                # rows of an MTP verification need the right history.
                args = [DS4_BIN, gpu_flag, "-m", gguf, "--raw", "-p", "a" * 253,
                        "--ctx", "512", "--temp", "0", "-n", "32"]
                plain = run(args, env=lock_env, binary=True)
                mtp = run([*args, "--mtp-timing"], env=lock_env, binary=True)
                assert plain.stdout == mtp.stdout, f"{label} split attention MTP mismatch"
                assert b"Mistral 5 MTP stats: cycles=" in mtp.stderr
        print(f"[PASS] mtp_speculative_parity ({label}): CPU==CPU+MTP, GPU==GPU+MTP, SSD==SSD+MTP ({len(p_cpu.stdout.strip())} bytes)")


def _write_rgb_png(path: str, width: int, height: int, pattern: str) -> None:
    """Write a minimal valid 8-bit RGB PNG using only Python stdlib (zlib + struct)."""
    import zlib

    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type None
        for x in range(width):
            if pattern == "gradient":
                r = (x * 255) // max(1, width - 1)
                g = (y * 255) // max(1, height - 1)
                b = ((x + y) * 127) // max(1, width + height - 2)
            else:
                v = 240 if ((x // 4 + y // 4) % 2 == 0) else 15
                r, g, b = v, 255 - v, (v * 3) & 255
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    with open(path, "wb") as fp:
        fp.write(png)


def test_vision_multimodal_parity(tmp: str) -> None:
    """Verify Mistral 5 Pixtral-style Vision Encoder + PatchMerger + multimodal prompt
    formatting across CPU, GPU (Metal/CUDA/ROCm), and GPU SSD streaming."""
    lock_env = {"DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")}
    gpu_flag = detect_gpu_flag()

    img1 = os.path.join(tmp, "img_48x32_grad.png")
    img2 = os.path.join(tmp, "img_48x32_check.png")
    _write_rgb_png(img1, 48, 32, "gradient")  # 6x4 patches -> 3x2 merged = 6 [IMG] tokens
    _write_rgb_png(img2, 48, 32, "checker")

    for label, llm_quant, exp_quant, vis_quant in (
        ("m5_vis_f32", "f32", None, "f32"),
        ("m5_vis_q8_bf16", "q8_0", "mxfp4", "bf16"),
    ):
        llm_gguf = os.path.join(tmp, f"{label}_llm.gguf")
        vis_gguf = os.path.join(tmp, f"{label}_vis.gguf")
        conv_llm = [
            sys.executable, CONVERTER,
            "--synthetic-mini", "--out", llm_gguf,
            "--quant", llm_quant, "--bias-space", "logit", "--with-dsa",
        ]
        if exp_quant:
            conv_llm += ["--expert-quant", exp_quant]
        run(conv_llm)
        run([
            sys.executable, CONVERTER,
            "--synthetic-vision", "--out", vis_gguf,
            "--quant", vis_quant,
        ])

        # 1. Verify --dump-tokens emits exact Pixtral 2D grid: [IMG]*3 [IMG_BREAK] [IMG]*3 [IMG_END]
        p_tok = run(
            [DS4_BIN, "--cpu", "-m", llm_gguf, "--vision", vis_gguf, "--image", img1,
             "--dump-tokens", "-p", "Hi", "--nothink"],
            env=lock_env,
        )
        m = re.search(r"\[([0-9,\s]+)\]", p_tok.stdout)
        assert m, f"Missing token list in multimodal dump:\n{p_tok.stdout}"
        ids = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
        # 48x32 with patch=8, merge=2 => grid 3x2: [10, 10, 10, 12, 10, 10, 10, 13]
        expected_grid = [10, 10, 10, 12, 10, 10, 10, 13]
        found_grid = any(ids[i : i + len(expected_grid)] == expected_grid for i in range(len(ids)))
        assert found_grid, f"Expected Pixtral grid {expected_grid} in tokens {ids}"

        # 2. Verify multimodal generation CPU vs GPU vs GPU SSD streaming
        prompt = ["--image", img1, "-p", "Describe", "--nothink", "-n", "10",
                  "--temp", "0", "--ctx", "64"]
        base = ["-m", llm_gguf, "--vision", vis_gguf, *prompt]
        # The F32 oracle compares exact greedy tokens. Use full-precision
        # cuBLAS on both paths, as in the logit comparison above.
        if gpu_flag == "--cuda" and llm_quant == "f32":
            lock_env["NVIDIA_TF32_OVERRIDE"] = "0"
        else:
            lock_env.pop("NVIDIA_TF32_OVERRIDE", None)
        p_cpu = run([DS4_BIN, "--cpu", *base], env=lock_env, binary=True)
        p_cpu_img2 = run(
            [DS4_BIN, "--cpu", "-m", llm_gguf, "--vision", vis_gguf, "--image", img2,
             "-p", "Describe", "--nothink", "-n", "10", "--temp", "0", "--ctx", "64"],
            env=lock_env,
            binary=True,
        )
        p_cpu_text = run(
            [DS4_BIN, "--cpu", "-m", llm_gguf, "-p", "Describe",
             "--nothink", "-n", "10", "--temp", "0", "--ctx", "64"],
            env=lock_env,
            binary=True,
        )
        assert p_cpu.stdout != p_cpu_text.stdout, f"{label}: image had no effect vs text-only"
        assert p_cpu.stdout != p_cpu_img2.stdout, f"{label}: distinct images produced identical output"

        if gpu_flag:
            p_gpu = run([DS4_BIN, gpu_flag, *base], env=lock_env, binary=True)
            p_ssd = run(
                [DS4_BIN, gpu_flag, "--ssd-streaming", "--ssd-streaming-cache-experts", "8", *base],
                env=lock_env,
                binary=True,
            )
            if llm_quant == "f32" or gpu_flag == "--metal":
                assert p_cpu.stdout == p_gpu.stdout, f"{label}: CPU vs GPU multimodal mismatch"
                assert p_gpu.stdout == p_ssd.stdout, f"{label}: GPU vs SSD multimodal mismatch"
            else:
                # On CUDA Q8_0, resident prefills in one T>8 batch (MMQ) while 8-slot SSD
                # chunks at T=2 (mmvq); verify both paths produce image-sensitive output.
                p_gpu_text = run(
                    [DS4_BIN, gpu_flag, "-m", llm_gguf, "-p", "Describe",
                     "--nothink", "-n", "10", "--temp", "0", "--ctx", "64"],
                    env=lock_env,
                    binary=True,
                )
                assert p_gpu.stdout and p_ssd.stdout, f"{label}: empty CUDA multimodal output"
                assert p_gpu.stdout != p_gpu_text.stdout, f"{label}: CUDA GPU image had no effect"
                assert p_ssd.stdout != p_gpu_text.stdout, f"{label}: CUDA SSD image had no effect"

        # Embed the same encoder. Compare like-for-like on each backend
        # and batch size, including a separate --vision override.
        m5c.append_vision(llm_gguf, vis_gguf)
        embedded = ["-m", llm_gguf, *prompt]
        assert run([DS4_BIN, "--cpu", *embedded], env=lock_env, binary=True).stdout == p_cpu.stdout
        assert run([DS4_BIN, "--cpu", *base], env=lock_env, binary=True).stdout == p_cpu.stdout
        if gpu_flag:
            assert run([DS4_BIN, gpu_flag, *embedded], env=lock_env, binary=True).stdout == p_gpu.stdout
            streamed = run([DS4_BIN, gpu_flag, "--ssd-streaming", "--ssd-streaming-cache-experts",
                            "8", *embedded], env=lock_env, binary=True)
            assert streamed.stdout == p_ssd.stdout
        print(f"[PASS] vision_multimodal_parity ({label}): grid=3x2, img1!=img2!=text, built-in == sidecar")


def test_invalid_vision_outputs(tmp: str) -> None:
    """A bad image or an unusable output head must fail before sampling."""
    img = os.path.join(tmp, "bad-vision-input.png")
    _write_rgb_png(img, 48, 32, "gradient")
    vis = os.path.join(tmp, "bad-vision.gguf")
    llm = os.path.join(tmp, "bad-head.gguf")
    m5c.build_synthetic_vision(vis)
    cfg = m5c.mini_config()
    w = m5c.GGUFWriter()
    m5c.write_mistral5_metadata(w, cfg, *m5c.build_synthetic_tekken_tokens())
    for name, (shape, data, _) in m5c.make_synthetic_weights(cfg).items():
        if name == "output.weight":
            data = array.array("f", [math.nan]) * len(data)
        w.add_tensor(name, shape, m5c.QTYPE_F32, data.tobytes())
    w.write(llm)

    def rejected(expected: bytes) -> None:
        cmd = [DS4_BIN, "--cpu", "-m", llm, "--vision", vis, "--image", img,
               "-p", "Describe", "--nothink", "-n", "8", "--temp", "0", "--ctx", "64"]
        p = subprocess.run(cmd, capture_output=True,
                           env={**os.environ, "DS4_LOCK_FILE": os.path.join(tmp, "ds4.lock")})
        assert p.returncode > 0 and expected in p.stderr, p.stderr
        assert b"<unk>" not in p.stdout, p.stdout

    rejected(b"no finite logits")
    # The synthetic encoder ends with the F32 projection into the language model.
    with open(vis, "r+b") as fp:
        fp.seek(-4, os.SEEK_END)
        fp.write(struct.pack("<f", math.nan))
    rejected(b"vision encoder produced a non-finite value")
    print("[PASS] invalid Mistral image embeddings and logits stop generation")


def test_tensor_parallel_parity(tmp: str) -> None:
    """Verify 2-rank Tensor Parallel (--tensor-parallel --role coordinator/worker)
    over loopback TCP produces byte-for-byte identical output to single-GPU on
    both F32+DSA and Q8_0+MXFP4 checkpoints, while sharding routed experts 50/50."""
    gpu_flag = detect_gpu_flag()
    if not gpu_flag:
        print("[SKIP] tensor_parallel_parity: no GPU backend available")
        return

    if gpu_flag == "--rocm":
        print("[SKIP] network tensor parallelism is unavailable on ROCm")
        return

    for label, quant, exp_quant in (
        ("m5_tp_f32_dsa", "f32", None),
        ("m5_tp_q8_mxfp4", "q8_0", "mxfp4"),
    ):
        gguf = os.path.join(tmp, f"{label}.gguf")
        conv = [
            sys.executable, CONVERTER,
            "--synthetic-mini", "--out", gguf,
            "--quant", quant, "--bias-space", "logit", "--with-dsa",
        ]
        if exp_quant:
            conv += ["--expert-quant", exp_quant]
        run(conv)

        base_gen = ["-m", gguf, "-p", "Hello world from Mistral 5 TP",
                    "--nothink", "-n", "12", "--temp", "0", "--ctx", "64"]
        env_single = dict(os.environ, DS4_LOCK_FILE=os.path.join(tmp, f"{label}_single.lock"))
        p_single = run([DS4_BIN, gpu_flag, *base_gen], env=env_single, binary=True)

        port = _free_port()
        env_leader = dict(os.environ, DS4_LOCK_FILE=os.path.join(tmp, f"{label}_r0.lock"))
        env_worker = dict(os.environ, DS4_LOCK_FILE=os.path.join(tmp, f"{label}_r1.lock"))

        leader_cmd = [
            DS4_BIN, gpu_flag, "--tensor-parallel", "--role", "coordinator",
            "--listen", "127.0.0.1", str(port), "--transport", "tcp",
            *base_gen,
        ]
        worker_cmd = [
            DS4_BIN, gpu_flag, "--tensor-parallel", "--role", "worker",
            "--coordinator", "127.0.0.1", str(port), "--transport", "tcp",
            "-m", gguf, "--ctx", "64",
        ]

        leader = subprocess.Popen(leader_cmd, env=env_leader, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(0.3)
        worker = subprocess.Popen(worker_cmd, env=env_worker, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            l_out, l_err = leader.communicate(timeout=30)
            w_out, w_err = worker.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            leader.kill()
            worker.kill()
            l_out, l_err = leader.communicate()
            w_out, w_err = worker.communicate()
            raise RuntimeError(
                f"{label} TP timed out!\nLEADER STDERR:\n{l_err.decode(errors='replace')}\n"
                f"WORKER STDERR:\n{w_err.decode(errors='replace')}"
            )

        assert leader.returncode == 0, f"{label} leader rc={leader.returncode}:\n{l_err.decode(errors='replace')}"
        assert worker.returncode == 0, f"{label} worker rc={worker.returncode}:\n{w_err.decode(errors='replace')}"
        assert b"TP expert shard (rank 0)" in l_err, f"missing rank 0 shard log:\n{l_err.decode(errors='replace')}"
        assert b"TP expert shard (rank 1)" in w_err, f"missing rank 1 shard log:\n{w_err.decode(errors='replace')}"
        assert l_out == p_single.stdout, (
            f"{label} TP vs single-GPU mismatch:\n"
            f"single={p_single.stdout!r}\ntp    ={l_out!r}"
        )
        print(f"[PASS] tensor_parallel_parity ({gpu_flag}, {label}): 2-rank TCP TP == single-GPU ({len(l_out.strip())} bytes)")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ds4_m5_test_") as tmp:
        seq8 = [1, 65, 66, 67, 68, 69, 70, 71]
        run_parity_case(tmp, "f32_score_dense", "f32", None, "score", False, seq8, 1e-5, 0.999999, True)
        run_parity_case(tmp, "f32_logit_dsa", "f32", None, "logit", True, seq8, 1e-5, 0.999999, True)
        run_parity_case(tmp, "bf16_score", "bf16", None, "score", False, seq8, None, 0.995, False)
        run_parity_case(tmp, "q8_0_logit_dsa", "q8_0", None, "logit", True, seq8, None, 0.92, False)
        run_parity_case(tmp, "q8_0_mxfp4_exps", "q8_0", "mxfp4", "score", False, seq8, None, 0.90, False)
        test_calibrated_codes()
        test_real_checkpoint_converter(tmp)
        test_tekken_pieces(tmp)
        test_tokenizer_and_generation(tmp)
        test_mistral5_stream_tool_retry(tmp)
        test_metal_vs_cpu_parity(tmp)
        test_metal_ssd_streaming_parity(tmp)
        test_ssd_read_ahead(tmp)
        test_server_and_snapshot_roundtrip(tmp)
        test_mtp_speculative_parity(tmp)
        test_vision_multimodal_parity(tmp)
        test_invalid_vision_outputs(tmp)
        test_tensor_parallel_parity(tmp)
    print("ALL MISTRAL 5 PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
