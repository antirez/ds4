#!/usr/bin/env python3
"""Exercise the real HTTP server with a tiny synthetic GGUF and an isolated lock."""

import argparse
import concurrent.futures
import fcntl
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def run_case(tmp, backend, flags, *, eager=False, immediate=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    lock = tmp / "model.lock"
    log = tmp / "server.log"
    cmd = [str(ROOT / "ds4-server"), backend, "-m", str(tmp / "mini.gguf"),
           "--ctx", "128", "--port", str(port), "--kv-disk-dir", str(tmp / str(port)),
           "--kv-cache-min-tokens", "1", "--kv-cache-boundary-trim-tokens", "0",
           "--kv-cache-boundary-align-tokens", "1", *flags]
    with log.open("w") as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=out,
                                env=dict(os.environ, DS4_LOCK_FILE=str(lock)))

    def wait_log(message, count=1):
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline and proc.poll() is None:
            if log.read_text().count(message) >= count:
                return
            time.sleep(0.03)
        raise AssertionError(f"waiting for {message!r} (x{count})")

    def request(path, body=None, status=200, method=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            conn.request(method or ("GET" if body is None else "POST"), path,
                         None if body is None else json.dumps(body),
                         {"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            assert resp.status == status, (resp.status, data)
            if resp.getheader("Content-Type", "").startswith("text/event-stream"):
                assert b"data: [DONE]" in data and b'"error"' not in data, data
                return data
            return json.loads(data) if data else None
        finally:
            conn.close()

    def chat(_=None):
        choice = request("/v1/chat/completions", {
            "model": "mistral-5-mini-chat", "max_tokens": 4, "temperature": 0,
            "messages": [{"role": "user", "content": "Hello Mistral"}],
        })["choices"][0]
        assert choice["finish_reason"] in ("stop", "length"), choice
        return choice["message"]["content"]

    try:
        wait_log("listening on")
        models = request("/v1/models")["data"]
        model = models[0]
        assert model["id"] == "mistral-5-mini"
        request("/v1/chat/completions", status=204, method="OPTIONS")
        request("/bad", {}, status=404)
        if eager:
            wait_log("model unloaded")
        else:
            assert "context buffers" not in log.read_text()
        with lock.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            request("/v1/completions", {"prompt": "hi"}, status=503)
        gguf = tmp / "mini.gguf"
        moved = gguf.rename(tmp / "offline.gguf")
        try:
            request("/v1/completions", {"prompt": "hi"}, status=503)
        finally:
            moved.rename(gguf)
        # A bad header, shape, tensor table or tokenizer must only fail the request.
        original = gguf.read_bytes()
        # Select Nano before validation fails on Mini's layer count. Even a
        # partially parsed replacement must not change the advertised model.
        wrong_shape = bytearray(original)
        key = b"mistral5.embedding_length"
        offset = original.index(key) + len(key) + 4  # Skip the GGUF value type.
        assert struct.unpack_from("<I", original, offset)[0] == 128
        struct.pack_into("<I", wrong_shape, offset, 3072)
        for broken in (wrong_shape, b"\0" * 4096, original[:len(original) // 2],
                       original.replace(b"token_embd.weight", b"token_embd.weighz"),
                       original.replace(b"tokenizer.ggml.merges", b"tokenizer.ggml.mergez")):
            assert broken != original
            moved = gguf.rename(tmp / "offline.gguf")
            try:
                gguf.write_bytes(broken)
                request("/v1/completions", {"prompt": "hi"}, status=503)
                assert proc.poll() is None
                assert request("/v1/models")["data"] == models
            finally:
                moved.replace(gguf)
        assert request("/v1/models/mistral-5-mini") == model
        before = log.read_text().count("loading model on demand")
        # Exercise concurrent slots on CPU. The native Metal batch path
        # assumes a DeepSeek KV layout, unlike this Mistral fixture.
        clients = 1 if immediate or (eager and backend == "--metal") else 3
        with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
            results = list(pool.map(chat, range(clients)))
        assert len(set(results)) == 1
        if not immediate:
            time.sleep(0.6)
            assert chat() == results[0]
            time.sleep(0.55)
            assert log.read_text().count("model unloaded") == int(eager)
        assert log.read_text().count("loading model on demand") == before + 1
        wait_log("model unloaded", 1 + int(eager))
        assert "persisting resident KV cache" in log.read_text()
        with lock.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert request("/v1/models")["data"][0] == model
        previous_hits = log.read_text().count("kv cache hit text")
        assert chat() == results[0]
        assert log.read_text().count("kv cache hit text") > previous_hits
        wait_log("model unloaded", 2 + int(eager))
        assert log.read_text().count("loading model on demand") == before + 2
        if immediate:
            data = request("/v1/chat/completions", {
                "model": "mistral-5-mini-chat", "stream": True, "max_tokens": 8,
                "messages": [{"role": "user", "content": "Hello again"}],
            })
            assert isinstance(data, bytes)
            wait_log("model unloaded", 3)
            request("/v1/chat/completions", {}, status=400)
            wait_log("model unloaded", 4)
        assert proc.poll() is None
        print("OK", backend, *flags, flush=True)
    except Exception:
        print(log.read_text(), file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    assert proc.returncode == 0, log.read_text()


def check_startup(tmp, backend):
    # An on-demand load must not hide options that can never work.
    missing = str(tmp / "missing.gguf")
    model = str(tmp / "mini.gguf")
    cases = [(["--vision", missing], "cannot open or map model"),
             (["--vision", model], "expected a Mistral 5 vision encoder"),
             (["--dspark"], "--dspark requires --mtp-model"),
             (["--mtp-model", missing], "Mistral 5 supports"),
             (["--dir-steering-file", missing], missing),
             (["--dir-steering-file", model], "has size")]
    if backend == "--cpu":
        cases.append((["--ssd-streaming"], "Mistral 5 supports"))
    for flags, message in cases:
        proc = subprocess.run(
            [str(ROOT / "ds4-server"), backend, "-m", model, "--port", "1", "--lazy-load", *flags],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
            env=dict(os.environ, DS4_LOCK_FILE=str(tmp / "model.lock")))
        assert proc.returncode == 1 and message in proc.stdout, (flags, proc.stdout)
        assert "listening on" not in proc.stdout and "lazy loading enabled" not in proc.stdout
    print("OK", backend, "rejects bad options at startup", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        subprocess.run([sys.executable, str(ROOT / "gguf-tools/mistral5_convert.py"),
                        "--synthetic-mini", "--out", str(tmp / "mini.gguf"),
                        "--quant", "f32", "--bias-space", "logit", "--with-dsa"], check=True)
        backend = "--metal" if args.metal else "--cpu"
        check_startup(tmp, backend)
        run_case(tmp, backend, ["--lazy-load", "--keep-alive", "1"])
        run_case(tmp, backend, ["--keep-alive", "1", "--batched-session", "2"], eager=True)
        run_case(tmp, backend, ["--lazy-load", "--keep-alive", "0"], immediate=True)


if __name__ == "__main__":
    main()
