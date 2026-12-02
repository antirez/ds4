#!/usr/bin/env python3
"""Compare the stock Ergo CLI with the tokenizer and template from Amazon's checkpoint."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from jinja2 import Environment
from tokenizers import Tokenizer


def check(cli, model, source, flags, expected, label):
    result = subprocess.run([cli, "-m", model, "--dump-tokens", "--prompt-file", source, *flags],
                            stdout=subprocess.PIPE, check=True)
    actual = json.loads(result.stdout.partition(b"\n")[0])
    if actual != expected:
        first = next((i for i, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1]),
                     min(len(actual), len(expected)))
        raise ValueError(f"{label} diverged at token {first}: "
                         f"GGUF {actual[first:first+4]}, Amazon {expected[first:first+4]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="production Ergo GGUF")
    parser.add_argument("checkpoint", type=Path, help="directory with tokenizer.json and chat_template.jinja")
    parser.add_argument("--cli", type=Path, default=Path("./ds4"))
    args = parser.parse_args()
    cli = args.cli.resolve()
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    env = Environment(extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda value, ensure_ascii=False, **opts: json.dumps(
        value, ensure_ascii=ensure_ascii, **opts)
    template = env.from_string((args.checkpoint / "chat_template.jinja").read_text())
    vocabulary = sorted(tokenizer.get_vocab().items(), key=lambda item: item[1])
    controls = "<think></think> [gMASK] <|assistant|> <ctrl77> <0xFF>"
    examples = ["Hello", "[gMASK] is literal", "<|assistant|> is literal", controls,
                "  é e\u0301\r\n\t  العربية 漢字 🫠\u200d🍃", ""]
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "prompt.txt"
        # An actual added token between entries preserves boundaries and avoids
        # opening a large GGUF once per individual vocabulary item.
        for start in range(0, len(vocabulary), 8192):
            text = "<ctrl0>".join(word for word, _ in vocabulary[start:start+8192])
            source.write_bytes(text.encode())
            check(cli, args.model, source, ["--raw"], tokenizer.encode(text).ids, f"vocabulary[{start}:]")
        chat_cases = 0
        for thinking in (True, False):
            for system in (None, "", "Use a custom system."):
                for prompt in examples:
                    messages = [] if system is None else [{"role": "system", "content": system}]
                    messages.append({"role": "user", "content": prompt})
                    rendered = template.render(messages=messages, tools=[], add_generation_prompt=True,
                                               enable_thinking=thinking)
                    expected = tokenizer.encode(rendered).ids
                    flags = [] if thinking else ["--nothink"]
                    if system is not None:
                        flags += ["--system", system]
                    source.write_bytes(prompt.encode())
                    check(cli, args.model, source, flags, expected, f"chat {chat_cases}")
                    source.write_bytes(rendered.encode())
                    check(cli, args.model, source, [], expected, f"rendered chat {chat_cases}")
                    chat_cases += 1
    print(f"Matched {len(vocabulary)} vocabulary entries and {2 * chat_cases} CLI chat token sequences.")


if __name__ == "__main__":
    main()
