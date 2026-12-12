#!/usr/bin/env python3
"""Compare static and adaptive Qwen4 Q4_K against fixed local BF16 tokens."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

from validate_scores import aggregate, compare, load_scores, require, MANIFEST_HEADER

HERE = Path(__file__).resolve().parent
DATA = HERE / "qwen4-local-bf16"


def prepare(out):
    rows = []
    topics = {}
    with (DATA / "prompts.jsonl").open() as prompts, (DATA / "reference.jsonl").open() as refs:
        for prompt, reference in zip(prompts, refs, strict=True):
            case, ref = json.loads(prompt), json.loads(reference)
            name = case["id"]
            require(name == ref["id"] and name not in topics, f"{name}: mismatched fixture")
            topics[name] = case["topic"]
            content = [dict(step[0], top_logprobs=step) for step in ref["steps"]]
            source, target, response = (out / (name + suffix) for suffix in (".prompt", ".target", ".json"))
            source.write_text(case["prompt"], encoding="utf-8")
            target.write_bytes(b"".join(bytes(t["bytes"]) for t in content))
            response.write_text(json.dumps({
                "source": "local ds4 BF16 Vulkan", "model": "Qwen4-35B-A3B-BF16.gguf",
                "choices": [{"logprobs": {"content": content}}],
            }))
            rows.append(f"{name}\t{source}\t{target}\t{response}\n")
    for filename, order in [("manifest.tsv", rows), ("reverse-manifest.tsv", rows[::-1])]:
        (out / filename).write_text(MANIFEST_HEADER + "\n" + "".join(order))
    return topics


def run(out, model, bf16):
    for name in ("baseline", "forward", "reverse"):
        manifest = "reverse-manifest.tsv" if name == "reverse" else "manifest.tsv"
        args = [HERE / "score_official", model, out / manifest, out / f"{name}.tsv",
                "2048", "--reference-tokens"]
        if name != "baseline":
            args.extend(["--qwen-refit", bf16])
        with (out / f"{name}.log").open("w") as log:
            subprocess.run(args, stderr=log, env=dict(os.environ, DS4_QWEN_REFIT_TRACE="1"), check=True)


def reductions(events):
    if not events:
        return 0., 0.
    before, after = zip(*events)
    mean = statistics.mean(100 * (1 - b / a) for a, b in events)
    return mean, 100 * (1 - sum(after) / sum(before))


def trace(path, ids):
    # The scorer logs each case after evaluating its final token. Count a
    # publication in the case it reaches, even if queued in a previous one.
    events, pending, distinct, summary = {}, [], set(), None
    first, repeats = [], []
    blocks = 0
    for line in path.read_text().splitlines():
        if line.startswith("ds4: Qwen refit "):
            fields = dict(item.split("=", 1) for item in line.split() if "=" in item)
            if "published" in fields:
                summary = fields
            elif "layer" in fields:
                before, after = float(fields["before"]), float(fields["after"])
                require(0 <= after < before and int(fields["blocks"]) > 0, f"{path}: invalid update")
                pending.append((before, after))
                blocks += int(fields["blocks"])
                key = (fields["layer"], fields["expert"])
                (repeats if key in distinct else first).append((before, after))
                distinct.add(key)
        elif " cases=" in line and line.split()[0] in ids:
            events[line.split()[0]] = pending
            pending = []
    require(tuple(events) == ids and not pending and summary, f"{path}: incomplete trace")
    updates = [pair for case in events.values() for pair in case]
    require(len(updates) == int(summary["published"]) and len(distinct) == int(summary["distinct"]),
            f"{path}: update count mismatch")
    mean, pooled = reductions(updates)
    for field, measured in (("mean_reduction", mean), ("pooled_reduction", pooled)):
        require(math.isclose(float(summary[field].rstrip("%")), measured, abs_tol=0.000051),
                f"{path}: {field} mismatch")
    counts = (len(updates), len(first), len(repeats), blocks, summary["stale"], summary["unchanged"],
              f"{mean:.3f}%", f"{pooled:.3f}%")
    return events, counts, first, repeats


def report(out, topics):
    lines = ["# Qwen4 Q4_K against local BF16", "",
             "Each pass scores the same greedy tokens with the BF16 prefix supplied at each step.", ""]

    def row(*cells):
        lines.append("| " + " | ".join(map(str, cells)) + " |")

    def header(*cells):
        row(*cells)
        row("---", *(["---:"] * (len(cells) - 1)))

    ids = tuple(topics)
    static = out / "baseline.tsv"
    scores = {"baseline": load_scores(static, ids)[0]}
    updates = {}
    first, repeats = [], []
    header("Order", "Updates", "Distinct experts", "Repeats", "Changed blocks",
           "Stale", "Unchanged", "Mean reduction", "Pooled reduction")
    for run, order in (("forward", ids), ("reverse", ids[::-1])):
        path = out / f"{run}.tsv"
        compare(out / "manifest.tsv", static, path)
        scores[run] = load_scores(path, ids)[0]
        updates[run], counts, initial, repeated = trace(out / f"{run}.log", order)
        first.extend(initial)
        repeats.extend(repeated)
        row(run, *counts)
    lines += ["", "Each update changes at least one Q4_K block in a layer’s routed expert. "
              "Mean reduction weights updates equally. Pooled reduction weights them by "
              "the activation-weighted squared error before the fit.", "",
              "First updates and repeats are counted separately within each pass.", ""]
    header("Update type", "Updates", "Mean reduction", "Pooled reduction")
    for label, events in (("First", first), ("Repeat", repeats), ("All", first + repeats)):
        mean, pooled = reductions(events)
        row(label, len(events), f"{mean:.3f}%" if events else "—", f"{pooled:.3f}%" if events else "—")
    lines.append("")
    header("Pass", "Tokens", "NLL per token", "Target logprob MAE", "Top-1 matches", "Top-1 rate")
    for name, results in scores.items():
        stats = aggregate(results, ids)
        counts = stats["counts"]
        require(counts["target_tokens"] == counts["api_top1_count"], "missing top-1 comparisons")
        row(name, counts["target_tokens"], f'{stats["avg_nll"]:.6f}', f'{stats["api_target_mae"]:.6f}',
            counts["api_top1_match"], f'{stats["api_top1_rate"]:.3%}')
    lines += ["", "Updates are counted when applied. Work can carry over from earlier prompts "
              "in the same pass. Topic reductions combine both orders. Positive NLL reduction "
              "means the adaptive model assigned the reference tokens higher probability on average.", ""]
    header("Topic", "Forward", "Reverse", "Updates", "Mean error reduction", "Pooled reduction",
           "Static NLL", "Adaptive NLL", "NLL reduction")
    groups = defaultdict(list)
    for name, topic in topics.items():
        groups[topic].append(name)
    groups["All"] = ids
    for topic, cases in groups.items():
        events = [[e for case in cases for e in run[case]] for run in updates.values()]
        combined = events[0] + events[1]
        mean, pooled = reductions(combined)
        base, forward, reverse = [aggregate(results, cases)["avg_nll"] for results in scores.values()]
        adaptive = (forward + reverse) / 2
        row(topic, len(events[0]), len(events[1]), len(combined),
            f"{mean:.3f}%" if combined else "—", f"{pooled:.3f}%" if combined else "—",
            f"{base:.6f}", f"{adaptive:.6f}", f"{1 - adaptive / base:+.3%}" if base else "—")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", default="gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf")
    parser.add_argument("--bf16", default="gguf/Qwen4-35B-A3B-BF16.gguf")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    topics = prepare(args.out)
    run(args.out, args.model, args.bf16)
    result = report(args.out, topics)
    (args.out / "report.md").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
