#!/usr/bin/env python3
"""Compare static and adaptive Qwen4 Q4_K against fixed local BF16 tokens."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
from typing import NamedTuple

from validate_scores import aggregate, compare, load_scores, require, MANIFEST_HEADER

HERE = Path(__file__).resolve().parent
DATA = HERE / "qwen4-local-bf16"


class Reference(NamedTuple):
    prompt: int
    target: int
    nll: float


def long_prompts():
    # Reuse the tracked inputs only. The continuations come from local Qwen4.
    prompts = HERE / "data/qwen38-flash-alibaba-long/prompts"
    text = (HERE.parents[1] / "speed-bench/promessi_sposi.txt").read_text(encoding="utf-8")

    def read(index):
        return (prompts / f"case_{index:03}.txt").read_text(encoding="utf-8")

    yield "archive-2k", "Archive", read(1)
    yield "code-4k", "Code", read(8)
    yield "prose-short", "Prose", (text[:12500].rsplit("\n", 1)[0] +
        "\n\nCompare the narrator's attitude to the manuscript with the way he describes "
        "the landscape. Use examples from both sections.")
    yield "archive-8k", "Archive", read(3)
    yield "prose-long", "Prose", (text[14500:39500].split("\n", 1)[1].rsplit("\n", 1)[0] +
        "\n\nRiassumi il dialogo tra don Abbondio e i bravi e spiega come il narratore "
        "usa l'ironia. Cita due dettagli specifici del brano.")
    yield "code-16k", "Code", read(10)


def short_prompts():
    for line in (DATA / "prompts.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        yield case["id"], case["topic"], case["prompt"]


def prepare(out, long=False):
    rows = []
    topics = {}
    expected = {}
    prompts = long_prompts() if long else short_prompts()
    with (DATA / ("long-reference.jsonl" if long else "reference.jsonl")).open() as refs:
        for (name, topic, prompt), reference in zip(prompts, refs, strict=True):
            ref = json.loads(reference)
            require(name == ref["id"] and name not in topics, f"{name}: mismatched fixture")
            if long:
                require(hashlib.sha256(prompt.encode()).hexdigest() == ref["prompt_sha256"],
                        f"{name}: prompt differs from BF16 input")
            topics[name] = topic
            require(ref["steps"], f"{name}: empty BF16 continuation")
            for step in ref["steps"]:
                probs = [t["logprob"] for t in step]
                require(len(step) == len({bytes(t["bytes"]) for t in step}) == 5 and
                        all(math.isfinite(p) and p <= 0 for p in probs) and
                        probs == sorted(probs, reverse=True), f"{name}: invalid BF16 top five")
            expected[name] = Reference(ref["prompt_tokens"], len(ref["steps"]),
                                       -statistics.mean(step[0]["logprob"] for step in ref["steps"]))
            content = [dict(step[0], top_logprobs=step) for step in ref["steps"]]
            source, target, response = (out / (name + suffix) for suffix in (".prompt", ".target", ".json"))
            source.write_text(prompt, encoding="utf-8")
            target.write_bytes(b"".join(bytes(t["bytes"]) for t in content))
            response.write_text(json.dumps({
                "source": "local ds4 BF16 Vulkan", "model": "Qwen4-35B-A3B-BF16.gguf",
                "choices": [{"logprobs": {"content": content}}],
            }))
            rows.append(f"{name}\t{source}\t{target}\t{response}\n")
    for filename, order in [("manifest.tsv", rows), ("reverse-manifest.tsv", rows[::-1])]:
        (out / filename).write_text(MANIFEST_HEADER + "\n" + "".join(order))
    return topics, expected


def validate_coverage(scores, expected):
    for name, (prompt, target, nll) in expected.items():
        row = scores[name]
        require((row["prompt_tokens"], row["target_tokens"]) == (prompt, target),
                f"{name}: token counts differ from BF16")
        require(row["api_top1_count"] == target and
                row["api_top_items"] == row["api_top_mapped"] == 5 * target,
                f"{name}: incomplete BF16 coverage")
        # Signed delta is local logprob minus reference logprob. The two
        # printed operands can each round by half a unit in the ninth place.
        implied = float(row["avg_nll"] + row["api_target_mean_delta"])
        require(abs(implied - nll) <= 1.001e-9, f"{name}: wrong BF16 log probabilities")


def run(out, model, bf16, ctx):
    for name in ("baseline", "forward", "reverse"):
        manifest = "reverse-manifest.tsv" if name == "reverse" else "manifest.tsv"
        args = [HERE / "score_official", model, out / manifest, out / f"{name}.tsv",
                str(ctx), "--reference-tokens"]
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
        require("Qwen refit failed" not in line, f"{path}: worker failure")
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
    require(updates, f"{path}: no adaptive updates applied")
    require(len(updates) == int(summary["published"]) and len(distinct) == int(summary["distinct"]),
            f"{path}: update count mismatch")
    mean, pooled = reductions(updates)
    for field, measured in (("mean_reduction", mean), ("pooled_reduction", pooled)):
        require(math.isclose(float(summary[field].rstrip("%")), measured, abs_tol=0.000051),
                f"{path}: {field} mismatch")
    counts = (len(updates), len(first), len(repeats), blocks, summary["stale"], summary["unchanged"],
              f"{mean:.3f}%", f"{pooled:.3f}%")
    return events, counts, first, repeats


def report(out, topics, expected):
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
    validate_coverage(scores["baseline"], expected)
    updates = {}
    first, repeats = [], []
    header("Order", "Updates", "Distinct experts", "Repeats", "Changed blocks",
           "Stale", "Unchanged", "Mean reduction", "Pooled reduction")
    for run, order in (("forward", ids), ("reverse", ids[::-1])):
        path = out / f"{run}.tsv"
        compare(out / "manifest.tsv", static, path)
        scores[run] = load_scores(path, ids)[0]
        validate_coverage(scores[run], expected)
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
    header("Pass", "Tokens", "NLL per token", "Target logprob MAE", "Top-1 matches", "Top-1 rate",
           "Top-5 recall", "Top-5 logprob MAE", "Mean exact prefix")
    for name, results in scores.items():
        stats = aggregate(results, ids)
        counts = stats["counts"]
        row(name, counts["target_tokens"], f'{stats["avg_nll"]:.6f}', f'{stats["api_target_mae"]:.6f}',
            counts["api_top1_match"], f'{stats["api_top1_rate"]:.3%}',
            f'{stats["api_topn_recall"]:.3%}', f'{stats["api_top_mae"]:.6f}',
            f'{counts["greedy_lcp"] / len(ids):.2f}')
    lines += ["", "Top-1 matches and target logprob MAE by prompt, with both adaptive orders shown separately.", ""]
    header("Case", "Prompt tokens", "Target tokens", "Static hits", "Forward hits", "Reverse hits",
           "Static MAE", "Forward MAE", "Reverse MAE")
    for case in ids:
        results = [run[case] for run in scores.values()]
        row(case, expected[case].prompt, expected[case].target, *(r["api_top1_match"] for r in results),
            *(f'{r["api_target_mae"]:.6f}' for r in results))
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
    parser.add_argument("--long", action="store_true", help="use long archive, code and prose prompts")
    parser.add_argument("--model", default="gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf")
    parser.add_argument("--bf16", default="gguf/Qwen4-35B-A3B-BF16.gguf")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    topics, expected = prepare(args.out, args.long)
    run(args.out, args.model, args.bf16, 20480 if args.long else 2048)
    result = report(args.out, topics, expected)
    (args.out / "report.md").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
