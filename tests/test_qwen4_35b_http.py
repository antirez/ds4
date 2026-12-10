#!/usr/bin/env python3
"""Check Qwen4 model discovery, chat aliases and streamed output on a running server."""
import argparse
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="server URL, for example http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base.rstrip("/") + "/v1"
    model = "qwen4-35b-a3b"
    variants = [model, model + "-chat", model + "-reasoner"]
    with urllib.request.urlopen(base + "/models", timeout=30) as reply:
        assert [m["id"] for m in json.load(reply)["data"]] == variants
    for variant in variants:
        with urllib.request.urlopen(base + "/models/" + variant, timeout=30) as reply:
            assert json.load(reply)["id"] == variant
    messages = [{"role": "user", "content": "What is 17 times 19? Answer with the number only."}]
    for stream in (False, True):
        body = {"model": variants[1], "messages": messages, "stream": stream,
                "temperature": 0, "max_tokens": 32}
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as reply:
            if stream:
                parts = []
                done = False
                for line in reply:
                    if not line.startswith(b"data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == b"[DONE]":
                        done = True
                        break
                    delta = json.loads(payload)["choices"][0]["delta"]
                    assert not delta.get("reasoning_content")
                    parts.append(delta.get("content") or "")
                assert done
                answer = "".join(parts)
            else:
                message = json.load(reply)["choices"][0]["message"]
                assert not message.get("reasoning_content")
                answer = message["content"]
            assert answer.strip() == "323", answer
    print("Qwen4 model list, model lookup, chat alias and streamed answer passed")


if __name__ == "__main__":
    main()
