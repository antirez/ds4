# SPDX-License-Identifier: Apache-2.0
"""Joint decision head for Cloudflare/clef-2 (Apache-2.0).

Adapted from joint_schema_model.py to gather only the lexical rows used by a record.

Copyright 2026 the YASAKANI authors. Adapted from python/yasakani/clef.py
in YASAKANI and runtime/clef/head.py in Splash (Apache License 2.0).
This port uses a DS4 Metal prefill and the converted lexical rows.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


def _render(value):
    return (
        value
        if isinstance(value, str)
        else json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
    )


def _encode(tok, body, specs, engine, images, spans):
    limit = engine.max_ctx
    ids = []
    questions, options, labels = [], [], []

    def append(text):
        start = len(ids)
        ids.extend(tok.tokenize_segment(text, allow_special=True))
        if len(ids) > limit:
            raise ValueError(f"Clef input exceeds {limit} tokens")
        return slice(start, len(ids))

    append(
        "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. "
        "Each answer must be exactly one of that field's allowed options.<|im_end|>\n"
        "<|im_start|>user\nSTATE:\n"
    )
    append(_render(body["state"]))
    for index, data in enumerate(images):
        engine.append_image(ids, spans, index, data)
    append("\n\nSCHEMA FIELDS:\n")
    for index, (qid, spec) in enumerate(specs, 1):
        append(f"\nFIELD {index}\nID: {qid}\nTYPE: {spec.kind}\nINSTRUCTION: ")
        questions.append(append(_render(spec.instructions)))
        append("\nALLOWED OPTIONS:\n")
        pairs = list(zip(spec.labels, spec.descriptions))
        if spec.kind == "choice":
            pairs.sort()
        elif spec.kind == "noul":
            criteria = body["questions"][qid].get("criteria") or {}
            pairs = [
                (
                    "true",
                    criteria.get(
                        "true", "The proposition is true or the answer is yes."
                    ),
                ),
                (
                    "false",
                    criteria.get(
                        "false", "The proposition is false or the answer is no."
                    ),
                ),
            ]
        labels.append([key for key, _ in pairs])
        for number, (key, description) in enumerate(pairs, 1):
            append(f"OPTION {number}: ")
            item = {"option_id": key}
            if description is not None:
                item["description"] = description
            options.append(append(_render(item)))
            append("\n")
        append("END FIELD\n")
    append(
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
    )
    return ids, questions, options, labels


class _Evidence(nn.Module):
    def __init__(self, width, heads, feedforward):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward),
            nn.GELU(),
            nn.Dropout(),
            nn.Linear(feedforward, width),
        )

    def forward(self, queries, memory):
        normalized = self.memory_norm(memory)
        queries = (
            queries
            + self.attention(
                self.query_norm(queries), normalized, normalized, need_weights=False
            )[0]
        )
        return queries + self.feedforward(self.feedforward_norm(queries))


class ClefHead(nn.Module):
    """CPU decision head. No checkpoint Python or tokenizer code is imported."""

    def __init__(self, path):
        super().__init__()
        directory = Path(path)
        config = json.loads(
            (directory / "joint_head_config.json").read_text(encoding="utf-8")
        )
        expected = dict(
            hidden_size=2048,
            width=1024,
            heads=16,
            feedforward=4096,
            routing_layers=2,
            layers=4,
        )
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError("expected Cloudflare/clef-2 joint_head_config.json")
        width = config["width"]
        self.hidden_norm = nn.LayerNorm(config["hidden_size"])
        hidden = config["hidden_size"]
        self.memory_projection = nn.Linear(hidden, width, bias=False)
        self.question_projection = nn.Linear(hidden, width, bias=False)
        self.option_question_projection = nn.Linear(hidden, width, bias=False)
        self.global_projection = nn.Linear(hidden, width, bias=False)
        self.option_context_projection = nn.Linear(hidden, width, bias=False)
        self.option_lexical_projection = nn.Linear(hidden, width, bias=False)
        self.type_embedding = nn.Embedding(3, width)
        self.evidence_layers = nn.ModuleList(
            _Evidence(width, config["heads"], config["feedforward"])
            for _ in range(config["routing_layers"])
        )
        self.option_summary_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(
                width,
                config["heads"],
                config["feedforward"],
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config["layers"])
        )
        self.field_norm = nn.LayerNorm(width)
        self.option_norm = nn.LayerNorm(width)
        self.residual_scorer = nn.Sequential(
            nn.Linear(4 * width, width), nn.GELU(), nn.Dropout(), nn.Linear(width, 1)
        )
        self.prior_logit_scale = nn.Parameter(torch.zeros(()))
        self.joint_logit_scale = nn.Parameter(torch.zeros(()))
        self.residual_gate = nn.Parameter(torch.zeros(()))
        self.load_state_dict(
            load_file(directory / "joint_head.safetensors"), strict=True
        )
        self.eval().requires_grad_(False)

    def forward(self, hidden, lexical, questions, options, counts, types):
        sequence = self.hidden_norm(hidden)
        memory = self.memory_projection(sequence)
        q = torch.stack([sequence[span].mean(0) for span in questions])
        context = torch.stack([sequence[span].mean(0) for span in options])
        rows = lexical.split([span.stop - span.start for span in options])
        words = torch.stack([row.mean(0) for row in rows])
        queries = (
            self.option_context_projection(context)
            + self.option_lexical_projection(words)
            + self.option_question_projection(q).repeat_interleave(
                torch.tensor(counts), dim=0
            )
        )
        for layer in self.evidence_layers:
            queries = layer(queries, memory)
        groups = queries.split(counts)
        base = self.question_projection(q)
        summaries = []
        for group, field in zip(groups, base):
            weights = (group @ field / math.sqrt(group.shape[-1])).softmax(0)
            summaries.append((group * weights[:, None]).sum(0))
        fields = (
            base
            + self.option_summary_norm(torch.stack(summaries))
            + self.global_projection(sequence[-1])
            + self.type_embedding(types)
        )
        for layer in self.layers:
            fields = layer(fields, memory)
        prior_scale = self.prior_logit_scale.clamp(max=math.log(100)).exp()
        joint_scale = self.joint_logit_scale.clamp(max=math.log(100)).exp()
        logits = []
        for field, question, word, group in zip(
            self.field_norm(fields), q, words.split(counts), groups
        ):
            prior = prior_scale * (
                F.normalize(word, dim=-1) @ F.normalize(question + sequence[-1], dim=-1)
            )
            option = self.option_norm(group)
            f = field.expand_as(option)
            features = torch.cat((f, option, f * option, (f - option).abs()), dim=-1)
            joint = joint_scale * F.cosine_similarity(f, option) + self.residual_scorer(
                features
            ).squeeze(-1)
            logits.append(prior + self.residual_gate.sigmoid() * joint)
        return logits

    @torch.inference_mode()
    def score(self, engine, tok, body, specs, images):
        with engine.images(images) as spans:
            ids, questions, options, labels = _encode(tok, body, specs, engine, images, spans)
            hidden, lexical = engine.clef_features(
                ids, [token for span in options for token in ids[span]], spans, len(images)
            )
        types = torch.tensor(
            [("noul", "choice", "score").index(spec.kind) for _, spec in specs]
        )
        logits = self(
            torch.from_numpy(hidden),
            torch.from_numpy(lexical),
            questions,
            options,
            [len(group) for group in labels],
            types,
        )
        probabilities = {}
        for (qid, spec), keys, scores in zip(specs, labels, logits):
            if not torch.isfinite(scores).all():
                raise RuntimeError("non-finite Clef scores")
            by_key = dict(zip(keys, scores.softmax(-1).tolist()))
            probabilities[qid] = [by_key[key] for key in spec.labels]
        return probabilities, len(ids)
