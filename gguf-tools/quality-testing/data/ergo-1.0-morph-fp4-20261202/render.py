#!/usr/bin/env python3
"""Regenerate the offline Ergo scorer inputs from the archived OpenRouter replies."""
import argparse
import gzip
import json
from pathlib import Path

from tokenizers import Tokenizer


FIXTURE = Path(__file__).resolve().parent
REPO = FIXTURE.parents[3]
PROMPTS = REPO / "gguf-tools/quality-testing/deepseek-v4.1-flash-20260919-router/prompts"


def token_prefix(tokenizer, text, limit):
    encoded = tokenizer.encode(text)
    for count in range(min(limit, len(encoded.ids)), 0, -1):
        prefix = text[:encoded.offsets[count - 1][1]]
        if tokenizer.encode(prefix).ids == encoded.ids[:count]:
            return prefix
    raise ValueError("no complete UTF-8 token prefix")


def answer_positions(choice, target, tokenizer):
    positions = (choice.get("logprobs") or {}).get("content") or []
    marker = next((i for i, pos in enumerate(positions)
                   if bytes(pos["bytes"]) == b"<ctrl2>"), -1)
    # Some replies include the last few reasoning tokens, the separator or EOS.
    positions = positions[marker + 1:]
    if positions and bytes(positions[-1]["bytes"]) == b"<ctrl100>":
        positions = positions[:-1]
    count = len(tokenizer.encode(target).ids)
    items = positions[:count]
    if len(items) == count and b"".join(bytes(pos["bytes"]) for pos in items) == target.encode():
        return items
    return []


def write_input(path, text):
    path = FIXTURE / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return path.relative_to(REPO).as_posix()


def render_case(record, metadata, tokenizer):
    case = record["case"]
    prompt = (PROMPTS / (case + ".txt")).read_bytes().decode()
    base = ("System<ctrl0>" + metadata["system"] + "<ctrl100>\nUser<ctrl0>"
            + prompt + "<ctrl100>\nAssistant<ctrl0><ctrl1>")
    rows = []
    for kind in ("reasoning", "answer"):
        response = record["initial"]
        if kind == "answer":
            response = record.get("longer", record.get("extended", response))
        if response["model"] != metadata["model"] or response["provider"] != metadata["provider"]:
            raise ValueError(f"{case}: unexpected model or provider")
        if len(tokenizer.encode(base).ids) != response["usage"]["prompt_tokens"]:
            raise ValueError(f"{case}: hosted prompt token count differs")
        choice = response["choices"][0]
        message = choice["message"]
        reasoning = message["reasoning"]
        if kind == "answer":
            if not message["content"]:
                continue
            count = response["usage"]["completion_tokens_details"]["reasoning_tokens"]
            if len(tokenizer.encode(reasoning).ids) != count:
                continue
            prefix = base + reasoning + "<ctrl2>"
            text = message["content"]
        else:
            prefix = base
            text = reasoning
        target = token_prefix(tokenizer, text, metadata["scored_tokens_per_slice"])
        name = f"{case}-{kind}"
        row = [name, write_input(f"prefixes/{name}.txt", prefix),
               write_input(f"continuations/{name}.txt", target)]
        if kind == "answer":
            items = answer_positions(choice, target, tokenizer)
            if items:
                data = {"choices": [{"logprobs": {"content": items}}]}
                row.append(write_input(f"logprobs/{name}.json",
                                       json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path, help="Amazon Ergo tokenizer.json")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    metadata = json.loads((FIXTURE / "collection.json").read_text())
    rows = []
    with gzip.open(FIXTURE / "responses.jsonl.gz", "rt", encoding="utf-8") as source:
        for line in source:
            rows.extend(render_case(json.loads(line), metadata, tokenizer))
    for name, selected in (("manifest", rows),
                           ("manifest-short", [r for r in rows if int(r[0][5:8]) < 100]),
                           ("manifest-long", [r for r in rows if int(r[0][5:8]) >= 100])):
        write_input(name + ".tsv", "".join("\t".join(r) + "\n" for r in selected))


if __name__ == "__main__":
    main()
