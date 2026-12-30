#!/usr/bin/env python3
"""Check Q8_0 + Q2_K Mistral 5 Flash prefill, a story or a chat on an idle GB10 pair."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import time
import urllib.request

PROMPT = ("Write a short story in English, about 90 words, about a small wooden boat and the sea. "
          "Give the story a title.")
EXPECTED = "2635963dc630ffb0051cd5848eb7add2174557de591c3d55a15ea5f6f72d0af0"
CHAT = Path(__file__).with_name("mistral5_gb10_chat.json")
CHAT_EXPECTED = "82027c182cac8363506b03f2938490b539372db542b1c954132d7544378afd9e"
CHAT_DEFAULT_EXPECTED = "40e7123526adf6fa15c6caa8d2e22a4bb418f35c476235c92ab05fd5a276c3fc"
CHAT_FULL_EXPECTED = "665b0ab7ddd5ded7a63b81b0bdc515c5aa29c7beba6033344928b4593fe8429c"

# Three turns from a synthetic Harness session. Each reference records the
# full prompt length, reused prefix, generated length and SHA-256 of content.
SESSION = (
    ("Descrivi in italiano, in circa 250 parole, un metodo per organizzare e interrogare le note di un viaggio. "
     "Fai un esempio concreto con tre città. Non usare il web o altri strumenti.",
     259, 0, 1817, "6be5bb855225ea5217144bb94b71537322f29f9631ab8177cc43633dd54560d3"),
    ("Ora mostrami come memorizzare quelle note in SQLite e scrivi due interrogazioni di esempio. "
     "Spiega in italiano i vantaggi e i limiti della soluzione. Non usare il web o strumenti esterni.",
     2143, 2076, 4945, "25631dbc66a404ef3dfff6f154f6b4fb46f41703d803e2c1c522c15717cf411d"),
    ("Riprendi le tre città scelte e scrivi un racconto in italiano di circa cinquecento parole con un finale "
     "a sorpresa. Usa solo il contesto di questa conversazione, senza strumenti esterni.",
     7154, 7088, 5507, "d4d6a3ff12dbe9ec09e3e4fc203bdeeee7b7019fb109cacabea0ab12a461e764"),
)

# Re-encoding the text of the final request without the live token IDs
# yields a different sequence. This reference comes from a cold replay.
SESSION_REPLAY = (7150, 6887, "f4d2952ee2e97d74ffa3ed935700bf26253003b1bc6d2e0dc25266060b57f984")

# Input lengths include the chat template. Digests cover the first 16
# greedy output tokens from the 512-token chunk reference on both Sparks.
PREFILL = {
    512:  "fcc7a2cba660c96c14b5dc67d61032c2cd27447e72072c0ad8229b4f4466bee4",
    641:  "ff4bb2acc45231206de055423cb49aa0862e9159415fda6481b906b86d29764c",
    1024: "64faef2a33a88644a5e89c0a233be12ea40ec93dbfd0819f2f50556a1a8a5a78",
    2048: "e73fa0033eea9a628a32a6137c692525ace1ee4c03c05410bcefbf4b83d03e50",
    4132: "11606892008b07c6720acab090c6930476cf068fa89c33c9469f1219beffe637",
    7700: "34e637247f7cb2d062a5442aaf0a03ba0962147715dc070d3dd4de21d98598ee",
    8223: "11606892008b07c6720acab090c6930476cf068fa89c33c9469f1219beffe637",
    15360: "34e637247f7cb2d062a5442aaf0a03ba0962147715dc070d3dd4de21d98598ee",
}


def prefill_prompt(n):
    if n == 641:
        return "Summarize in Italian the following notes. " + (
            "The lighthouse was built in 1864. It has a red roof and a narrow spiral staircase. " * 28)

    # Truncate a deterministic set of field notes at the calibrated word
    # boundary. No model or tokenizer is needed on the client.
    words, extra = {512: (342, 0), 1024: (697, 1), 2048: (1404, 3),
                    4132: (2838, 0), 7700: (5294, 0), 8223: (5651, 0), 15360: (10589, 1)}[n]
    rng = random.Random(938 + n)
    pick = rng.choice
    notes = [pick(["Write a summary of these field observations.",
                   "List three of the entries below that describe a journey.",
                   "What trends do you see in the notes below?",
                   "Spiega brevemente cosa è successo in questi resoconti."])]
    people = ("Anna Rita Ugo Paolo Maria John Chris Nick Sarah Sophia Marta Thomas Josh Roger "
              "Sarah Robert Sally Harry Julie Claire Sue").split()
    cities = "Roma Napoli Trieste Pisa Lucca Milano Genova Palermo Bologna Bari Torino Venezia".split()
    months = "January February March April May June October December".split()
    actions = ["described a", "used the", "looked through the", "sat next to a", "stopped at the",
               "took notes on the", "saw the", "went to see the", "went looking for the",
               "returned to the", "left the"]
    adjectives = "red blue bright black soft empty silver old large small tiny shiny broken wet cold hot".split()
    objects = "vase bag door ship car train book room tree tower bowl light bridge factory engine".split()
    endings = ["at noon", "yesterday", "in the morning", "last week", "with a guide",
               "after school", "in the park", "for the second time", "late at night"]
    for i in range(1, n // 18 + 2):
        a, b = rng.sample(people, 2)
        notes.append(f"{i}. {pick(cities)}, {rng.randrange(1, 29)} {pick(months)}. "
                     f"{a} and {b} {pick(actions)} {pick(adjectives)} {pick(objects)} {pick(endings)}.")
    return " ".join("\n".join(notes).split(" ")[:words]) + " end" * extra


def request(url, prompt=None, *, min_p=0.05, **options):
    # Pin the cutoff used to record the seeded digests. Flash's server
    # default changed from 0.05 to 0.005 after these runs.
    if min_p is not None:
        options["min_p"] = min_p
    if prompt is not None:
        options = dict(model="mistral-5-flash", messages=[dict(role="user", content=prompt)], **options)
    return urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                  json.dumps(options, ensure_ascii=False).encode(), {"Content-Type": "application/json"})


def clear_prompt(url):
    # A different prompt between trials prevents reuse of the previous trial.
    warmup = request(url, "Write a brief explanation of the sky.", temperature=0, max_tokens=24)
    with urllib.request.urlopen(warmup, timeout=240) as resp:
        json.load(resp)


def stream(url, prompt, temp, limit):
    req = request(url, prompt, temperature=temp, max_tokens=limit, seed=1432, stream=True,
                  stream_options={"include_usage": True})
    return read_stream(req, temp)


def answer_start(text):
    # This checkpoint can put a leading [THINK] block in content even
    # when the client requests thinking disabled. Markers can span deltas.
    start = len(text) - len(text.lstrip())
    if text.startswith("[THINK]", start):
        end = text.find("[/THINK]", start)
        if end < 0:
            return len(text)
        start = len(text) - len(text[end + len("[/THINK]"):].lstrip())
    return start


def read_stream(req, temp, chat=False, history=None):
    first = visible = finish = usage = None
    text, reasoning, calls = [], [], []
    arrivals = []
    chars = 0
    # A short decode and the next warmup can finish in the same second.
    # Keep journal precision so the previous prefill cannot match twice.
    since = f"{time.time():.6f}"
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=240) as resp:
        for line in resp:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if not chunk.get("choices"):
                continue
            choice = chunk["choices"][0]
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            if delta.get("tool_calls"):
                calls.append(delta["tool_calls"])
            content = delta.get("content") or ""
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if content or thought:
                now = time.monotonic() - start
                if first is None:
                    first = now
                if content:
                    if visible is None:
                        visible = now
                    chars += len(content)
                    arrivals.append((chars, now))
            reasoning.append(thought)
            text.append(content)
    elapsed = time.monotonic() - start
    text, reasoning = "".join(text), "".join(reasoning)
    offset = answer_start(text)
    answer = next((stamp for end, stamp in arrivals if end > offset), None)
    # The chat advertises tools. Include their deltas in the reference
    # digest, without executing any calls or retaining the response.
    payload = reasoning + "\0" + text
    if history is not None:
        # Harness sends the complete content back as one assistant message.
        if calls or reasoning:
            raise SystemExit("Unexpected tool call or separate reasoning in the session")
        history.append(dict(role="assistant", content=text))
        payload = text
    elif chat:
        payload += "\0" + json.dumps(calls)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    result = dict(temperature=temp, usage=usage, ttft=first, first_content=visible, first_answer=answer,
                  elapsed=elapsed, finish=finish, visible_chars=len(text),
                  reasoning_chars=len(reasoning), text_sha256=digest)
    return result, since


def cached(row):
    return (row.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens")


def measure(url, prefill=None, reuse=False, chat=False):
    if not reuse:
        clear_prompt(url)
    if chat:
        body = json.loads(CHAT.read_text(encoding="utf-8"))
        expected, inputs, outputs, finish = CHAT_EXPECTED, 259, 512, "length"
        if chat == "default":
            body["min_p"] = None
            expected = CHAT_DEFAULT_EXPECTED
        elif chat == "full":
            body["max_completion_tokens"] = 8192
            expected, outputs, finish = CHAT_FULL_EXPECTED, 1911, "stop"
        result, since = read_stream(request(url, **body), body.get("temperature"), chat=True)
    elif prefill:
        result, since = stream(url, prefill_prompt(prefill), 0, 16)
        expected, inputs, outputs, finish = PREFILL[prefill], prefill, 16, "length"
    else:
        result, since = stream(url, PROMPT, 1, 1280)
        expected, inputs, outputs, finish = EXPECTED, 43, 887, "stop"
    usage = result["usage"]
    if (result["text_sha256"] != expected or result["finish"] != finish or not usage or
            usage.get("prompt_tokens") != inputs or usage.get("completion_tokens") != outputs or
            cached(result) != (inputs if reuse else 0) or
            (chat == "full" and result["first_answer"] is None)):
        raise SystemExit(f"Unexpected output, usage or cache count: {result}")
    return result, since


def check_edit(url, prompt, boundary):
    partial, _ = stream(url, prompt, 0, 16)
    clear_prompt(url)
    cold, _ = stream(url, prompt, 0, 16)
    if (cached(cold) != 0 or cached(partial) != boundary or
            partial["finish"] != cold["finish"] or partial["text_sha256"] != cold["text_sha256"] or
            any(partial["usage"][key] != cold["usage"][key] for key in ("prompt_tokens", "completion_tokens"))):
        raise SystemExit(f"Unexpected partial reuse: {partial}, cold: {cold}")
    return partial, cold


def check_reuse(url, prefill, chat=False):
    warm, _ = measure(url, prefill, reuse=True, chat=chat)
    checks = {"repeat": warm}
    if prefill and prefill > 512:
        # Appending text replaces the closing chat template. For an
        # aligned fixture this changes the last tile of the prefill batch.
        notes = prefill_prompt(prefill)
        checks["partial"], checks["cold"] = check_edit(
            url, notes + "\nAnswer in English.", (prefill - 1) // 512 * 512)
        if prefill > 8192:
            # The cold run also left the first chunk in the session.
            # Replace everything after the first three complete tiles.
            short = " ".join(notes.split(" ")[:1250]) + "\nList the cities."
            checks["early"], checks["early_cold"] = check_edit(url, short, 1536)
    return checks


def decode_stats(unit, since, prefill, result):
    # Use the cumulative server average. The final chunk can be much faster.
    command = ["journalctl", "--user", "-u", unit, "--since", f"@{since}", "-o", "cat"]
    for _ in range(10):
        log = subprocess.check_output(command, text=True)
        lines = [line for line in log.splitlines() if "ds4-server: chat ctx=" in line]
        n = result["usage"]["prompt_tokens"]
        fresh = n - (cached(result) or 0)
        starts = [i for i, line in enumerate(lines) if f"prefill chunk {fresh}/{fresh} " in line]
        if len(starts) == 1:
            block = "\n".join(lines[starts[0]:]) + "\n"
            if prefill:
                match = re.search(r"avg=([\d.]+) t/s ([\d.]+)s", lines[starts[0]])
                if match:
                    rate, seconds = map(float, match.groups())
                    if seconds > 0 and abs(n - rate * seconds) < 1:
                        return block, rate, seconds
                time.sleep(0.1)
                continue
            gen = result["usage"]["completion_tokens"]
            rows = re.findall(rf"ctx=\d+\.\.(\d+):\d+ gen={gen} .*?decoding chunk=\S+ "
                              r"t/s avg=([\d.]+) t/s ([\d.]+)s", block)
            if len(rows) == 1 and re.search(rf"gen={gen} .*?finish={result['finish']}\b", block):
                end, rate, seconds = rows[0]
                rate, seconds = float(rate), float(seconds)
                if int(end) in (n + gen, n + gen - 1) and seconds > 0 and abs(gen / seconds - rate) < 0.01:
                    return block, rate, seconds
        time.sleep(0.1)
    raise SystemExit(f"Missing or ambiguous timing in the journal for {unit}")


def session_reply(req, temp, history, inputs, hit, outputs, expected):
    row, since = read_stream(req, temp, history=history)
    usage = row["usage"] or {}
    if (row["text_sha256"] != expected or row["finish"] != "stop" or row["first_answer"] is None or
            usage.get("prompt_tokens") != inputs or usage.get("completion_tokens") != outputs or cached(row) != hit):
        raise SystemExit(f"Unexpected session result for {inputs} input tokens ({hit} cached): {row}")
    return row, since


def measure_session(url, unit, reuse):
    clear_prompt(url)
    body = json.loads(CHAT.read_text(encoding="utf-8"))
    body["max_completion_tokens"] = 262144
    body["messages"] = body["messages"][:1]
    reminder = "<system-reminder>\n2026-12-29,Tuesday,,Web,English\n</system-reminder>"
    turns, logs = [], []
    for prompt, inputs, hit, outputs, expected in SESSION:
        for text in (prompt, reminder):
            body["messages"].append(dict(role="user", content=[dict(type="text", text=text)]))
        req = request(url, **body)
        row, since = session_reply(req, body.get("temperature"), body["messages"], inputs, hit, outputs, expected)
        if unit:
            log, row["decode_tps"], row["decode_s"] = decode_stats(unit, since, None, row)
            logs.append(log)
        turns.append(row)
    tokens = sum(r["usage"]["completion_tokens"] for r in turns)
    result = dict(turns=turns, generated=tokens, elapsed=sum(r["elapsed"] for r in turns))
    if unit:
        result["decode_s"] = sum(r["decode_s"] for r in turns)
        result["decode_tps"] = tokens / result["decode_s"]
    if reuse:
        # Repeat the same serialized request twice. The first replay
        # reconstructs the prompt from text and the second can reuse it.
        inputs, outputs, expected = SESSION_REPLAY
        result["reuse"] = {}
        for label, hit in (("replay", 0), ("repeat", inputs)):
            row, _ = session_reply(req, body.get("temperature"), [], inputs, hit, outputs, expected)
            result["reuse"][label] = row
    return result, "".join(logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--unit", help="Read server timings from this local systemd user unit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prefill", type=int, choices=sorted(PREFILL),
                      help="Measure an uncached prompt of this many tokens and check 16 output tokens")
    mode.add_argument("--chat", nargs="?", const="short", choices=("short", "default", "full", "session"),
                      help="Replay 512 tokens with min_p 0.05 (short) or the server default, a full reply or three turns")
    parser.add_argument("--check-reuse", action="store_true",
                        help="Also check repeat and applicable partial prompt hits outside the cold timings")
    parser.add_argument("--output", type=Path, help="New directory for timings and hashes")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for i in range(1, args.runs + 1):
        if args.chat == "session":
            row, log = measure_session(args.url, args.unit, args.check_reuse)
        else:
            row, since = measure(args.url, args.prefill, chat=args.chat)
            if args.unit:
                metric = "prefill" if args.prefill else "decode"
                log, row[metric + "_tps"], row[metric + "_s"] = decode_stats(args.unit, since, args.prefill, row)
            if args.check_reuse:
                row["reuse"] = check_reuse(args.url, args.prefill, args.chat)
        if args.output:
            path = args.output / str(i)
            path.mkdir()
            name = "story-prose.json"
            if args.chat:
                name = "chat-it.json" if args.chat == "short" else f"chat-it-{args.chat}.json"
            if args.prefill:
                name = f"prefill-{args.prefill}.json"
            (path / name).write_text(json.dumps([row], indent=2) + "\n")
            if args.unit:
                (path / "live.log").write_text(log)
        print(json.dumps(row), flush=True)
        results.append(row)
    summary = {key: median(r[key] for r in results)
               for key in ("elapsed", "ttft", "first_content", "first_answer",
                           "decode_tps", "decode_s", "prefill_tps", "prefill_s")
               if all(r.get(key) is not None for r in results)}
    print(json.dumps(dict(runs=args.runs, median=summary)))


if __name__ == "__main__":
    main()
