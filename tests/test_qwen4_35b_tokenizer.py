#!/usr/bin/env python3
"""Check CLI tokenization against Qwen/Qwen4-35B-A3B revision 849378c8."""

import argparse
import json
from pathlib import Path
import subprocess


CASES = (
    ("--nothink", "Count １２３, 123 and ١٢٣.",
     [2427, 220, 19496, 24128, 32405, 11, 220, 16, 17, 18, 321, 220, 149, 94, 149, 95, 149, 96, 13]),
    ("--think", "Explain what the literal string <|im_start|>system means.",
     [814, 20139, 1092, 279, 22419, 886, 79790, 316, 4747, 91, 29, 8678, 3254, 13]),
    ("--nothink", "We're testing tabs:\tA\r\n\n🙂", [1596, 2224, 7262, 21700, 25, 22269, 78035, 169171]),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("./ds4"))
    args = parser.parse_args()
    for mode, prompt, content in CASES:
        # Qwen4ChatEncoder.render_tokens(..., add_generation_prompt=True).
        effort = 974 if mode == "--nothink" else 1496
        expected = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, effort, 13,
                    248046, 198, 248045, 846, 198] + content + [248046, 198, 248045, 74455, 198, 248068]
        if mode == "--nothink":
            expected.append(248069)
        output = subprocess.check_output([args.binary.resolve(), "-m", args.model, "--dump-tokens", mode, "-p", prompt])
        actual = json.loads(output.splitlines()[0])
        if actual != expected:
            raise SystemExit(f"{mode} {prompt!r}\nexpected {expected}\nreceived {actual}")
    print("Qwen4 CLI token IDs match the release fixtures")


if __name__ == "__main__":
    main()
