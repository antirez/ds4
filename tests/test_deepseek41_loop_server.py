"""Exercise Metal loop KV reuse and cold disk restore through the chat API."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def request(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    with urlopen(Request(url, data, {"Content-Type": "application/json"}), timeout=180) as response:
        return json.load(response)


@contextmanager
def serve(args, root, stage, omega):
    trace = root / f"{stage}.trace"
    log = root / f"{stage}.log"
    env = dict(os.environ, DS4_V41_LOOP_ADAPTER=str(args.adapter.resolve()), DS4_V41_LOOP_OMEGA=omega)
    env.pop("DS4_V41_LOOP_BATCH_PREFILL", None)
    url = f"http://127.0.0.1:{args.port}"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [str(args.server.resolve()), "--metal", "-m", str(args.model.resolve()),
             "--host", "127.0.0.1", "--port", str(args.port), "--ctx", "1024",
             "--kv-disk-dir", str(root / "cache"), "--kv-disk-space-mb", "256",
             "--kv-cache-min-tokens", "64", "--kv-cache-boundary-trim-tokens", "0",
             "--kv-cache-boundary-align-tokens", "1", "--trace", str(trace)],
            env=env, stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    models = request(url + "/v1/models")
                except (OSError, URLError):
                    time.sleep(1)
                else:
                    yield url, models["data"][0]["id"], trace
                    return
            raise RuntimeError(f"server startup failed\n{log.read_text()}")
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def chat(url, model, messages):
    return request(url + "/v1/chat/completions", {
        "model": model, "messages": messages, "temperature": 0,
        "max_tokens": 16, "reasoning_effort": "none",
    })


def cached(response):
    return response["usage"]["prompt_tokens_details"]["cached_tokens"]


def sources(trace):
    return re.findall(r"^cache_source: (.+)$", trace.read_text(), re.MULTILINE)


def check(args, root):
    system = (
        "Read these labels and obey the last user's instruction.\n" +
        "\n".join(f"Record {n}: apples, pears, cherries." for n in range(30))
    )
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": "Reply with the single word SEQUOIA."}]
    with serve(args, root, "live", "0.3") as (url, model, trace):
        first = chat(url, model, messages)
        assert cached(first) == 0
        answer = first["choices"][0]["message"]["content"]
        assert answer, first
        messages += [{"role": "assistant", "content": answer},
                     {"role": "user", "content": "Now reply with the single word BIRCH."}]
        live = chat(url, model, messages)
        assert cached(live) >= 128, live["usage"]
        assert sources(trace)[-1].startswith("memory"), sources(trace)

    with serve(args, root, "restored", "0.3") as (url, model, trace):
        restored = chat(url, model, messages)
        assert cached(restored) >= 128, restored["usage"]
        assert sources(trace)[-1] == "disk-text", sources(trace)
        assert restored["choices"] == live["choices"], (restored["choices"], live["choices"])

    # Restart with the same GGUF and weights but a different LoopCD setting.
    with serve(args, root, "different-omega", "0.0") as (url, model, trace):
        incompatible = chat(url, model, messages)
        assert cached(incompatible) == 0, incompatible["usage"]
        assert sources(trace)[-1] == "none", sources(trace)

    print(f"PASS: live reuse {cached(live)} tokens, cold disk reuse {cached(restored)} tokens, matching completion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--server", type=Path, default=Path("./ds4-server"))
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", args.port))
        args.port = listener.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="ds4-loop-http-") as directory:
        root = Path(directory)
        try:
            check(args, root)
        except Exception:
            for log in sorted(root.glob("*.log")):
                print(f"--- {log.name} ---\n{log.read_text()}", flush=True)
            raise


if __name__ == "__main__":
    main()
