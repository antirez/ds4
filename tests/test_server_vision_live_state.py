#!/usr/bin/env python3
"""Live vision-server checks for decoding, slot routing and tool continuation.

Requires an idle, image-capable server: a vision model plus its encoder, with
at least four resident sessions for the eviction section:

    ./ds4-server -m <vision-model>.gguf --vision <encoder>.gguf \
        --batched-session 4 --trace /tmp/ds4-live-state-trace.log \
        > /tmp/ds4-live-state.log 2>&1

    python3 tests/test_server_vision_live_state.py --url http://127.0.0.1:8080 \
        --model deepseek-v4-flash --section eviction --log /tmp/ds4-live-state.log

Sections:
  growing-images  Run first on a freshly started resident Nano MXFP4 CUDA
            server with default graph reuse. Grow the expert workspace after
            capturing a short decode, then change the image order.
  responses-replay  On a single V4.1 slot, check the length of a Responses
            continuation against a full replay with the same images.
  image-prefix  On V4.1, reuse an image across turns, append a new one
            and replace a historical image with another of the same size.
            Supply --log to check that no historical rows were encoded.
  eviction  Conversations that own a checkpoint keep their slots: a request
            that reuses nothing takes an empty slot while one exists, and once
            every slot is occupied the shortest fresh checkpoint is evicted
            (reported in the server log) -- never the long image-conditioned
            conversation, and neither by an unrelated request nor by a new
            image conversation.
  tool-409  A tool-result-only continuation has no replayable history, so when
            its live frontier cannot be rebuilt the server must answer 409
            instead of generating from a context-free prompt.

These checks exercise server state with real weights. They do not grade OCR.
"""

import argparse
import base64
import json
from pathlib import Path
import re
import urllib.error
import urllib.request

FIXTURES = Path(__file__).resolve().parent / "vision-fixtures/glm53"


def image_part(name, api):
    data = base64.b64encode((FIXTURES / name).read_bytes()).decode()
    if api == "anthropic":
        return {"type": "image", "source": {"type": "base64",
                "media_type": "image/png", "data": data}}
    if api == "responses":
        return {"type": "input_image", "image_url": "data:image/png;base64," + data}
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def post(url, path, body, timeout=300):
    """POST JSON, returning (status, parsed_body_or_raw_text)."""
    request = urllib.request.Request(
        url.rstrip("/") + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"raw": raw}


def words(count, prefix="word"):
    return " ".join("%s%d" % (prefix, i) for i in range(count))


def archive(lines):
    return "\n".join("Archive record %d: the build passed with no warnings." % i
                     for i in range(lines))


def chat(args, messages, label, max_tokens=16):
    """Run one chat turn and print its cache accounting."""
    status, reply = post(args.url, "/v1/chat/completions", {
        "model": args.model, "messages": messages, "temperature": 0,
        "reasoning_effort": "none", "max_tokens": max_tokens})
    assert status == 200, (label, status, reply)
    # Decode errors can arrive in an otherwise successful HTTP response.
    assert reply["choices"][0]["finish_reason"] != "error", (label, reply)
    usage = reply["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    print("  %-24s prompt=%-6d cached=%-6d" % (
        label, usage["prompt_tokens"], cached), flush=True)
    return reply["choices"][0]["message"], cached, usage


def growing_images_section(args):
    # The first decode captures pointers into scratch storage. A larger
    # prefill can replace that storage before the next decode.
    fixtures = FIXTURES.parent / "qwen38"
    one = image_part(fixtures / "maple.png", "chat")
    two = image_part(fixtures / "orbit.png", "chat")
    prompt = {"type": "text", "text": "Read the words and numbers in order."}
    for label, content in [("warmup", "Count from one to ten."),
                           ("grow past 136 tokens", "cat " * 140 + "Count the words."),
                           ("one image", [one, prompt]),
                           ("two images", [one, two, prompt]),
                           ("reversed", [two, one, prompt])]:
        answer, _, usage = chat(args, [{"role": "user", "content": content}], label)
        assert usage["completion_tokens"] > 0, (label, usage)
        assert "<unk>" not in json.dumps(answer), (label, answer)
    print("PASS: decoding survived increasing image counts and reordering")


def continue_chat(args, messages, answer, label, prompt, frontier):
    """Append an assistant turn plus a user turn; require the previous live
    frontier to remain fully reusable."""
    messages = messages + [answer, {"role": "user", "content": prompt}]
    answer, cached, usage = chat(args, messages, label)
    assert cached >= frontier, \
        "%s: lost part of the live prefix (cached=%d, frontier=%d)" % (
            label, cached, frontier)
    return answer, cached, usage


def image_prefix_section(args):
    fixtures = FIXTURES.parent / "qwen38"
    one, two = [image_part(fixtures / name, "chat") for name in ("maple.png", "orbit.png")]
    question = {"type": "text", "text": "Transcribe the image. Only give the text."}
    first = {"role": "user", "content": [one, question]}
    answer, _, usage = chat(args, [first], "initial image")
    offset = args.log.stat().st_size if args.log else None
    follow = {"role": "user", "content": "Repeat that answer."}
    history = [first, answer, follow]
    repeat, cached, usage2 = chat(args, history, "same image and text suffix")
    assert cached >= usage["prompt_tokens"]
    if args.log:
        with args.log.open() as f:
            f.seek(offset)
            log = f.read()
        assert "reused 1/1 images from live KV" in log
        assert "vision embedding encoded" not in log and "vision embedding cache hit" not in log
    history += [repeat, {"role": "user", "content": [two, question]}]
    last, cached, usage3 = chat(args, history, "append an image")
    assert cached >= usage2["prompt_tokens"]
    # Preserve the token prefix and image dimensions. Only the pixels differ.
    history[0] = {"role": "user", "content": [two, question]}
    _, cached, _ = chat(args, history + [last, follow], "replace a past image")
    assert cached == 0, (cached, usage3)
    print("PASS: verified the image prefix and rejected different pixels")


def responses_replay_section(args):
    """Compare the live Responses prompt to a full replay without reasoning."""
    def turn(history):
        status, reply = post(args.url, "/v1/responses", {
            "model": args.model, "input": history, "temperature": 0,
            "reasoning": {"effort": "none"}, "max_output_tokens": 32})
        assert status == 200 and reply["status"] == "completed", (status, reply)
        text = "".join(c["text"] for item in reply["output"] if item["type"] == "message"
                       for c in item["content"] if c["type"] == "output_text")
        usage = reply["usage"]
        cached = usage["input_tokens_details"]["cached_tokens"]
        print("  input=%d cached=%d" % (usage["input_tokens"], cached), flush=True)
        return {"role": "assistant", "content": text}, usage["input_tokens"], cached

    fixtures = FIXTURES.parent / "qwen38"
    one, two = [image_part(fixtures / name, "responses") for name in ("maple.png", "orbit.png")]
    question = {"type": "input_text", "text": "Transcribe the last image. Only give the text."}
    history = [{"role": "user", "content": [one, question]}]
    first, n1, _ = turn(history)
    history += [first, {"role": "user", "content": "Repeat exactly."}]
    second, n2, cached = turn(history)
    assert cached >= n1
    history += [second, {"role": "user", "content": [two, question]}]
    _, live, cached = turn(history)
    assert cached >= n2
    # Evict the live conversation on a single-slot server. Image prompts
    # cannot hit the text-only disk cache.
    turn([{"role": "user", "content": "Reply with X."}])
    _, cold, cached = turn(history)
    assert cached == 0 and live == cold, (live, cold, cached)
    print("PASS: live and replayed Responses prompts include both turn boundaries")


def logged_evictions(path):
    """Token counts of checkpoints the router logged as evicted."""
    if not path:
        return []
    log = Path(path).read_text(errors="replace")
    return [int(m.group(1)) for m in re.finditer(
        r"reuses nothing; evicting checkpoint \((\d+) tokens", log)]


def eviction_section(args):
    """Image/text conversations must keep their resident checkpoints."""
    # A: long image conversation -- the expensive checkpoint that must survive.
    history = [{"role": "system", "content": "Answer briefly."},
               {"role": "user", "content": [
                   {"type": "text", "text": archive(600) + "\nReply with exactly READY."},
                   image_part("text.png", "chat")]}]
    a1, cached, usage = chat(args, history, "A1-image")
    assert cached == 0, "A1: a fresh image conversation cannot reuse a checkpoint"
    a2, cached, usage = continue_chat(args, history, a1, "A2-image",
                                      "Reply with exactly AGAIN.",
                                      usage["total_tokens"])
    a2_frontier = usage["total_tokens"]
    a2_messages = history + [a1, {"role": "user", "content": "Reply with exactly AGAIN."}]

    # One unrelated conversation while three slots are still empty: it must take
    # an empty slot instead of evicting the image conversation.
    alien = [{"role": "user", "content": "Reply with exactly ALIEN."}]
    alien1, cached, usage = chat(args, alien, "alien1")
    assert cached == 0, "alien1: an unrelated request reused a checkpoint"
    assert not logged_evictions(args.log), \
        "an unrelated request evicted a checkpoint while empty slots existed"
    _, _, alien_usage = continue_chat(
        args, alien, alien1, "alien1-again", "Reply with exactly ALIEN.",
        usage["total_tokens"])

    a3, cached, usage = continue_chat(args, a2_messages, a2, "A3-image",
                                      "Reply with exactly STILL.", a2_frontier)
    a_frontier = usage["total_tokens"]
    a3_messages = a2_messages + [a2, {"role": "user", "content": "Reply with exactly STILL."}]

    # Include every competing resident: the alien conversation can be smaller
    # than short0, depending on the model's tokenizer and generated answer.
    short_frontiers = [alien_usage["total_tokens"]]
    for label, count in (("short0", 8), ("short1", 512)):
        messages = [{"role": "user",
                     "content": words(count) + " Reply with exactly OK."}]
        answer, cached, usage = chat(args, messages, label)
        assert cached == 0, "%s: a fresh conversation cannot reuse a checkpoint" % label
        _, cached, usage = continue_chat(args, messages, answer, label + "-again",
                                        "Reply with exactly OK.", usage["total_tokens"])
        short_frontiers.append(usage["total_tokens"])
    shortest = min(short_frontiers)

    # Every slot is occupied now: the next unrelated request must evict the
    # shortest fresh checkpoint, and the log must say so.
    before = len(logged_evictions(args.log))
    _, cached, _ = chat(args, [{"role": "user", "content": "Reply with exactly ALIEN2."}],
                        "alien2")
    assert cached == 0, "alien2: an unrelated request reused a checkpoint"
    evictions = logged_evictions(args.log)
    if args.log:
        print("  eviction victims: %s (shortest fresh=%d, image=%d)" % (
            evictions, shortest, a_frontier), flush=True)
        assert len(evictions) > before, "no eviction was logged with every slot occupied"
        assert evictions[-1] == shortest, \
            "the forced eviction picked %d tokens, not the shortest fresh checkpoint %d" % (
                evictions[-1], shortest)
        assert all(count < a_frontier for count in evictions), \
            "the image conversation was chosen as an eviction victim"

    # A new image conversation must not displace the resident image one either.
    other = [{"role": "user", "content": [
        {"type": "text", "text": words(32, "other") + " Reply with exactly OTHER."},
        image_part("spatial.png", "chat")]}]
    _, cached, _ = chat(args, other, "other-image")
    assert cached == 0, "other-image: a different image reused an incompatible prefix"
    continue_chat(args, a3_messages, a3, "A4-image",
                  "Reply with exactly FINAL.", a_frontier)
    if args.log:
        evictions = logged_evictions(args.log)
        assert all(count < a_frontier for count in evictions), \
            "a new image conversation evicted the resident image conversation"
    print("PASS: live-state routing kept image and text checkpoints resident", flush=True)


def tool_409_section(args):
    """Tool-result-only continuations must 409 when the frontier cannot rebuild."""
    tools = [{"name": "echo", "description": "Echo a note back to the caller.",
              "input_schema": {"type": "object", "properties": {
                  "note": {"type": "string"}}, "required": ["note"]}}]
    image = image_part("text.png", "anthropic")
    system = "Call the echo tool whenever asked; never answer in text."

    # 1. A tool call produced while the live checkpoint is image-conditioned.
    status, reply = post(args.url, "/v1/messages", {
        "model": args.model, "max_tokens": 256, "temperature": 0,
        "thinking": {"type": "disabled"}, "tools": tools, "system": system,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Call the echo tool with note=seen."},
            image]}]})
    assert status == 200, (status, reply)
    calls = [c for c in reply.get("content", []) if c.get("type") == "tool_use"]
    assert calls, "model did not emit a tool_use block: %s" % reply
    call_id = calls[0]["id"]
    print("  tool call %s on an image-conditioned checkpoint" % call_id, flush=True)

    # 2. Tool-result-only continuation carrying the same image.  The call id and
    #    frontier match, but the historical image now sits inside the tool-result
    #    tail, so the live prefix cannot be rebuilt: the request must be rejected
    #    instead of answered from the tool output alone.  Without that contract
    #    the server returns 200 and generates from a context-free prompt.
    status, reply = post(args.url, "/v1/messages", {
        "model": args.model, "max_tokens": 64, "temperature": 0,
        "thinking": {"type": "disabled"}, "tools": tools,
        "messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id,
             "content": [{"type": "text", "text": "echo: seen"}, image]}]}]})
    print("  tool-result-only with image -> HTTP %d" % status, flush=True)
    assert status == 409, (
        "expected 409 for an unreconstructable tool-output continuation, got %d: %s"
        % (status, json.dumps(reply)[:400]))
    assert "continuation state is not available" in json.dumps(reply), reply

    # 3. Positive control: the same shape with a text-only tool result must still
    #    continue from the live frontier (the normal local agent fast path).
    status, reply = post(args.url, "/v1/messages", {
        "model": args.model, "max_tokens": 256, "temperature": 0,
        "thinking": {"type": "disabled"}, "tools": tools, "system": system,
        "messages": [{"role": "user",
                      "content": "Call the echo tool with note=plain."}]})
    assert status == 200, (status, reply)
    calls = [c for c in reply.get("content", []) if c.get("type") == "tool_use"]
    assert calls, "model did not emit a tool_use block: %s" % reply
    status, reply = post(args.url, "/v1/messages", {
        "model": args.model, "max_tokens": 64, "temperature": 0,
        "thinking": {"type": "disabled"}, "tools": tools,
        "messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": calls[0]["id"],
             "content": "echo: plain"}]}]})
    assert status == 200, (status, reply)
    cached = reply["usage"].get("cache_read_input_tokens", 0)
    print("  text-only tool-result continuation cached=%d" % cached, flush=True)
    assert cached > 0, "text-only tool-result continuation lost the live frontier"
    print("PASS: tool-result-only continuations 409 when the frontier is "
          "unreconstructable and reuse it otherwise", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--section", choices=["growing-images", "image-prefix", "responses-replay", "eviction", "tool-409"], required=True)
    parser.add_argument("--log", type=Path,
                        help="server stderr log, for the eviction assertions")
    args = parser.parse_args()
    if args.section == "growing-images":
        growing_images_section(args)
    elif args.section == "image-prefix":
        image_prefix_section(args)
    elif args.section == "responses-replay":
        responses_replay_section(args)
    elif args.section == "eviction":
        eviction_section(args)
    else:
        tool_409_section(args)


if __name__ == "__main__":
    main()
