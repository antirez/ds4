#!/usr/bin/env python3
"""Steady-state copy-with-edit benchmark for ds4-server speculation.

Agents spend much of their output reproducing text already in the context.
This sends N concurrent greedy requests asking the model to rewrite a source
file with one rename (speed-bench/copy_edit_prompt.txt), which is where draft
sources such as DSpark and prompt lookup pay off, and reports the wall time of
each batch.

One untimed warmup batch runs first, then --reps measured batches against the
same server, so model load, drafter preload and allocator warmup stay out of
the numbers.  Every request starts with a "[run R request I]" tag: no batch
can reuse another's KV prefix, and the same tags are sent on every run, so the
answers of two server configurations can be compared request by request.

Compare speculation on and off:

  ./ds4-server -m MODEL --dspark --mtp-model DSPARK --ssd-streaming \\
      --ctx 16384 --batched-session 2 &
  python3 speed-bench/copy_edit_bench.py --sessions 2 --save off.json
  (restart the server with DS4_MTP_SPEC_DISABLE=1 for "off" and without it
   for "on")
  python3 speed-bench/copy_edit_bench.py --sessions 2 --compare off.json

--compare exits non-zero when any answer differs from the saved run.  Greedy
speculation must not change the text.  Only the standard library is used.
"""

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request


def post(url, payload, timeout):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    return body["choices"][0]["message"]["content"]


def run_batch(args, url, prompt, tag):
    """Send args.sessions requests at once; return (seconds, answers)."""
    answers = [None] * args.sessions
    errors = []

    def worker(i):
        payload = {
            "model": args.model,
            "messages": [{"role": "user",
                          "content": f"[run {tag} request {i + 1}]\n{prompt}"}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "think": False,
        }
        try:
            answers[i] = post(url, payload, args.timeout)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            errors.append(f"request {i + 1}: {exc}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.sessions)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - start
    if errors:
        raise RuntimeError("; ".join(errors))
    return elapsed, answers


def compare(saved_path, answers):
    """Return the keys whose answer differs from the saved run."""
    with open(saved_path, encoding="utf-8") as fp:
        saved = json.load(fp)["answers"]
    return [key for key, text in answers.items() if saved.get(key) != text]


def main():
    parser = argparse.ArgumentParser(
        description="Copy-with-edit benchmark for ds4-server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--prompt-file", default="speed-bench/copy_edit_prompt.txt")
    parser.add_argument("--sessions", type=int, default=2,
                        help="concurrent requests per batch (match --batched-session)")
    parser.add_argument("--reps", type=int, default=3, help="measured batches")
    parser.add_argument("--max-tokens", type=int, default=600)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--save", help="write times and answers to this JSON file")
    parser.add_argument("--compare", help="fail if any answer differs from this saved run")
    args = parser.parse_args()
    if min(args.sessions, args.reps, args.max_tokens) <= 0:
        parser.error("sessions, reps and max-tokens must be positive")

    with open(args.prompt_file, encoding="utf-8") as fp:
        prompt = fp.read()
    url = args.base_url.rstrip("/") + "/v1/chat/completions"

    answers = {}
    times = []
    try:
        for rep in ["warmup"] + [str(r + 1) for r in range(args.reps)]:
            elapsed, batch = run_batch(args, url, prompt, rep)
            for i, text in enumerate(batch):
                answers[f"{rep}/{i + 1}"] = text
            note = " (not counted)" if rep == "warmup" else ""
            print(f"batch {rep}: {elapsed:.1f} s{note}", flush=True)
            if rep != "warmup":
                times.append(elapsed)
    except RuntimeError as exc:
        print(f"copy-edit-bench: {exc}", file=sys.stderr)
        return 1

    mean = statistics.mean(times)
    sd = statistics.pstdev(times)
    print(f"sessions={args.sessions} reps={args.reps} mean={mean:.1f} s sd={sd:.1f} s")
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fp:
            json.dump({"sessions": args.sessions, "times": times,
                       "answers": answers}, fp, indent=1)
    if args.compare:
        diff = compare(args.compare, answers)
        if diff:
            print("answers differ from " + args.compare + ": " + ", ".join(diff))
            return 1
        print("answers identical to " + args.compare)
    return 0


if __name__ == "__main__":
    sys.exit(main())
