#!/usr/bin/env python3
"""Render a balanced sample of the DS4 calibration conversations with Qwen's encoder."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True, help="official Qwen4 checkpoint directory")
parser.add_argument("--dataset", type=Path, default=Path(__file__).parent / "dataset/prompts.jsonl")
parser.add_argument("--per-category", type=int, default=48)
args = parser.parse_args()
if args.per_category < 1:
    parser.error("--per-category must be positive")

sys.path.insert(0, str(args.checkpoint.resolve()))
from encoding_qwen4 import Qwen4ChatEncoder

# String rendering needs no vocabulary or model weights.
encoder = Qwen4ChatEncoder(None)
groups = defaultdict(list)
with args.dataset.open() as dataset:
    for line in dataset:
        row = json.loads(line)
        groups[row["category"]].append(row)
rng = random.Random(35)
for rows in groups.values():
    rng.shuffle(rows)
for i in range(args.per_category):
    for category in sorted(groups):
        rows = groups[category]
        if i >= len(rows):
            continue
        row = rows[i]
        messages = []
        for original in row["messages"]:
            message = dict(original)
            if "reasoning" in message:
                message["reasoning_content"] = message.pop("reasoning")
            messages.append(message)
        effort = "off" if row["mode"] == "nothink" else "high"
        print(encoder.render_string(messages, reasoning_effort=effort))
