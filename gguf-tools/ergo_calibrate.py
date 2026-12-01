#!/usr/bin/env python3
"""Collect per-expert input second moments using the original Amazon Ergo weights.

Runs layer-major. Each prompt attends only to its own prefix. At most one
native routed expert is expanded at once, including for a full 8192-token run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from ergo_quantize import REVISION, source_array, unpack
from glm53_manifest import load_index, load_safetensors_header


def prompts(path, tokenizer, budget, context):
    text = path.read_text()
    # The published DwarfStar corpus includes DeepSeek's chat delimiters.
    # Preserve the prompt content, rendering its turns with Ergo control tokens.
    parts = re.split(r"^===== DS4_IMATRIX_PROMPT [^\n]+\n", text, flags=re.M)
    docs = []
    remaining = budget
    for part in filter(str.strip, parts):
        part = part.strip().replace("<｜begin▁of▁sentence｜>", "")
        first = True

        def role(m):
            nonlocal first
            prefix = "" if first else "<ctrl100>\n"
            first = False
            name = m.group(1)
            return prefix + name + "<ctrl0>" + ("<ctrl1>" if name == "Assistant" else "")

        part = re.sub(r"<｜(System|User|Assistant)｜>", role, part)
        part = (
            part.replace("<｜end▁of▁sentence｜>", "<ctrl100>")
            .replace("<think>", "")
            .replace("</think>", "<ctrl2>")
        )
        part = part.replace("<ctrl100><ctrl100>", "<ctrl100>")
        ids = tokenizer.encode(part, add_special_tokens=False).ids[: min(context, remaining)]
        if ids:
            docs.append(ids)
            remaining -= len(ids)
        if not remaining:
            break
    if not docs:
        raise ValueError("empty calibration corpus")
    return docs


def rms(x, weight, eps):
    v = x.float()
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def mix(branch, residual, gate):
    g = gate.sigmoid()
    return branch * g + residual * (torch.sqrt(1 + g) * torch.exp(-0.5 * F.softplus(gate)))


class Source:
    def __init__(self, path, device):
        self.path = path
        self.infos = load_safetensors_header(path)
        self.device = device

    def raw(self, name):
        i = self.infos[name]
        return source_array(self.path, self.infos, name, tuple(i["shape"]), i["dtype"], np)

    def tensor(self, name, ids=None):
        a = self.raw(name)
        if ids is not None:
            a = a[ids]
        v = torch.from_numpy(np.array(a, copy=True))
        if self.infos[name]["dtype"] == "BF16":
            v = v.view(torch.bfloat16)
        return v.to(self.device)

    def expert(self, name, i):
        values = unpack(self.raw(name)[i], self.raw(name + "_scale")[i], np)
        return torch.from_numpy(values).to(self.device, dtype=torch.bfloat16)


def attention(x, get, c, lengths, layer):
    nheads, kv, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    eps = c["rms_norm_eps"]
    q, k, v = (
        F.linear(x, get("attention.wqkv.weight"))
        .view(len(x), -1, dim)
        .split((nheads, kv, kv), dim=1)
    )
    q = rms(q, get("attention.q_norm.weight"), eps)
    k = rms(k, get("attention.k_norm.weight"), eps)
    local = (layer + 1) % c["global_attention_every_n_layers"] != 0
    if local:
        # The release rotates adjacent coordinates. Form angles in F64 on CPU
        # (Metal lacks F64) before moving the F32 sine and cosine to the GPU.
        pos = torch.cat([torch.arange(n, dtype=torch.float64) for n in lengths])
        theta = 1 / (c["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        phase = pos[:, None] * theta.double()
        co = phase.cos().float().to(x.device)[:, None, :]
        si = phase.sin().float().to(x.device)[:, None, :]

        def rope(t):
            a, b = t.float()[..., 0::2], t.float()[..., 1::2]
            return torch.stack((a * co - b * si, b * co + a * si), dim=-1).flatten(-2).to(t.dtype)

        q, k = rope(q), rope(k)
    output = []
    off = 0
    for n in lengths:
        qh, kh, vh = (t[off : off + n].transpose(0, 1) for t in (q, k, v))
        # Grouped heads avoid physically repeating a prompt's KV cache.
        qh = qh.reshape(kv, nheads // kv, n, dim)
        kh = kh[:, None]
        vh = vh[:, None]
        pos = torch.arange(n, device=x.device)
        mask = pos[None, :] <= pos[:, None]
        if local:
            mask &= pos[None, :] > pos[:, None] - c["local_attention_window"]
        # Bound attention scratch for long calibration documents.
        chunks = []
        for start in range(0, n, 128):
            score = (qh[:, :, start : start + 128].float() @ kh.float().transpose(-1, -2)) * (
                dim**-0.5
            )
            prob = (
                score.masked_fill(~mask[start : start + 128], float("-inf"))
                .softmax(-1)
                .to(vh.dtype)
            )
            chunks.append((prob @ vh).reshape(nheads, -1, dim))
        output.append(torch.cat(chunks, dim=1).transpose(0, 1).reshape(n, -1))
        off += n
    return F.linear(torch.cat(output), get("attention.wo.weight"))


def forward_layer(state, lengths, src, c, layer):
    prefix = f"layers.{layer}."

    def get(s):
        return src.tensor(prefix + s)

    eps = c["rms_norm_eps"]
    x = rms(state, get("attention_norm.weight"), eps).bfloat16()
    a = attention(x, get, c, lengths, layer)
    state = mix(
        rms(a.float(), get("post_attention_norm.weight"), eps),
        state,
        get("post_attention_residual.scale"),
    )
    x = rms(state, get("ffn_norm.weight"), eps).bfloat16()
    moments = {}
    if layer < c["num_dense_blocks"]:
        mid = F.linear(x, get("feed_forward.up.weight")).relu().square()
        branch = F.linear(mid, get("feed_forward.down.weight"))
    else:
        rates = (x.float() @ get("feed_forward.gate_kernel").float()).sigmoid()
        selected = (
            (rates + get("feed_forward.router_bias"))
            .topk(c["num_experts_per_tok"], sorted=False)
            .indices
        )
        weights = rates.gather(1, selected)
        weights = (
            (weights / (weights.sum(1, keepdim=True) + 1e-20) * c["moe_routed_scaling_factor"])
            .bfloat16()
            .float()
        )
        mid = (x @ get("feed_forward.shared_up_proj")).relu().square()
        shared = rms(
            mid @ get("feed_forward.shared_down_proj"),
            get("feed_forward.shared_expert_output_norm.scale"),
            eps,
        )
        ids = selected.cpu().numpy()
        norms = get("feed_forward.expert_output_norm.scale")
        # Store each route separately for reduction in router order, as in the released model.
        out = torch.empty((len(x), ids.shape[1], x.shape[1]), device=x.device, dtype=torch.float32)
        n = c["num_experts"]
        moments["count"] = np.bincount(ids.ravel(), minlength=n)
        moments["up"] = np.zeros((n, c["hidden_size"]), np.float32)
        moments["down"] = np.zeros((n, c["moe_intermediate_size"]), np.float32)
        for i in np.flatnonzero(moments["count"]):
            rows, slots = np.where(ids == i)
            row = torch.as_tensor(rows, device=x.device)
            slot = torch.as_tensor(slots, device=x.device)
            routes = x[row]
            up = src.expert(prefix + "feed_forward.up_proj", i)
            mid = F.linear(routes, up).relu().square()
            del up
            moments["up"][i] = routes.float().square().mean(0).cpu().numpy()
            moments["down"][i] = mid.float().square().mean(0).cpu().numpy()
            down = src.expert(prefix + "feed_forward.down_proj", i)
            y = rms(F.linear(mid, down), norms[i], eps)
            out[row, slot] = y.float() * weights[row, slot, None]
            del down
        branch = out.sum(1).bfloat16() + shared
    return mix(
        rms(branch.float(), get("post_ffn_norm.weight"), eps), state, get("post_ffn_residual.scale")
    ), moments


def run(args):
    torch.set_num_threads(1)
    root, out = args.source, args.output
    c = json.loads((root / "config.json").read_bytes())
    _, index = load_index(root / "model.safetensors.index.json")
    docs = prompts(
        args.corpus, Tokenizer.from_file(str(root / "tokenizer.json")), args.tokens, args.context
    )
    ids = np.array([i for doc in docs for i in doc], dtype="<i4")
    lengths = list(map(len, docs))
    manifest = json.dumps(
        dict(
            revision=REVISION,
            algorithm=2,
            lengths=lengths,
            source="native-mxfp4",
            token_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
            corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        ),
        sort_keys=True,
        indent=2,
    ).encode()
    cal_id = hashlib.sha256(manifest).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    m = out / "manifest.json"
    if m.exists() and m.read_bytes() != manifest:
        raise ValueError("incompatible calibration directory")
    m.write_bytes(manifest)

    def source(name):
        p = root / index[name]
        while not p.is_file() and args.wait:
            time.sleep(10)
        return Source(p, args.device)

    checkpoint = out / "activations.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as s:
            if str(s["manifest"]) != cal_id:
                raise ValueError("stale activation checkpoint")
            start = int(s["next_layer"])
            state = torch.from_numpy(s["hidden"]).to(args.device)
    else:
        start = 0
        state = source("tok_embeddings.weight").tensor("tok_embeddings.weight", ids).float()
    print(f"{len(ids)} tokens, {len(docs)} independent prompts, starting layer {start}", flush=True)
    for i in range(start, min(c["num_hidden_layers"], args.layers)):
        s = source(f"layers.{i}.attention_norm.weight")
        state, moments = forward_layer(state, lengths, s, c, i)
        cpu = state.cpu().numpy()
        if not np.isfinite(cpu).all():
            raise ValueError(f"nonfinite residual at layer {i}")
        for k in ("up", "down"):
            if k in moments and not np.isfinite(moments[k]).all():
                raise ValueError(f"nonfinite {k} moments")
        if moments:
            tmp = out / "layer.tmp.npz"
            np.savez(tmp, manifest=cal_id, **moments)
            tmp.replace(out / f"layer-{i:03d}.npz")
        tmp = out / "activations.tmp.npz"
        np.savez(tmp, hidden=cpu, next_layer=i + 1, manifest=cal_id)
        tmp.replace(checkpoint)
        print(
            f"completed layer {i}, {np.count_nonzero(moments.get('count', []))} experts", flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--device", default="mps")
    p.add_argument("--layers", type=int, default=64)
    p.add_argument(
        "--wait", action="store_true", help="wait for atomically downloaded source shards"
    )
    with torch.inference_mode():
        run(p.parse_args())
