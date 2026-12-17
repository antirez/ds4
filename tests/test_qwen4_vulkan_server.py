#!/usr/bin/env python3
"""Live Vulkan Qwen regression: SSD experts, vision, SSE, MTP and disk KV reuse.
Run against the standard ds4-server executable; starts one model at a time.
"""
import argparse
import base64
import concurrent.futures
import json
import os
import pathlib
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
import zlib


def color_image(rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    pixels = (b"\0" + bytes(rgb) * 256) * 256
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 256, 256, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("vision")
    parser.add_argument("--binary", default="./ds4-server")
    parser.add_argument("--out-dir")
    args = parser.parse_args()
    art = pathlib.Path(args.out_dir or tempfile.mkdtemp(prefix="ds4-vk-server-")).resolve()
    art.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [str(pathlib.Path(args.binary).resolve()), "-m", str(pathlib.Path(args.model).resolve()),
               "--vision", str(pathlib.Path(args.vision).resolve()), "--power", "90",
               "--ssd-streaming", "--ssd-streaming-cache-experts", "2GB", "--ssd-streaming-preload-experts", "4",
               "--ctx", "512", "--prefill-chunk", "128", "--port", str(port), "--batched-session", "2",
               "--mtp", "--mtp-exact-sampling", "--kv-disk-dir", str(art / "kv"), "--kv-disk-space-mb", "1024",
               "--kv-cache-min-tokens", "1", "--kv-cache-cold-max-tokens", "512",
               "--kv-cache-boundary-align-tokens", "1", "--kv-cache-boundary-trim-tokens", "0"]
    env = {**os.environ, "DS4_QWEN4_IMAGE_MAX_TOKENS": "64"}
    log = (art / "server.log").open("w")
    proc = None

    def stop():
        nonlocal proc
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def start():
        nonlocal proc
        proc = subprocess.Popen(command, cwd=art, env=env, stdout=log, stderr=log)
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}; see {art}")
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=1) as response:
                    assert json.load(response)["data"]
                    return
            except (OSError, TimeoutError):
                time.sleep(1)
        raise TimeoutError("server startup")

    def query(question, stream=False, rgb=None):
        content = question if rgb is None else [{"type": "text", "text": question}, color_image(rgb)]
        body = {"model": "qwen3.8-flash-next-chat", "messages": [{"role": "user", "content": content}],
                "reasoning_effort": "none", "temperature": 0, "max_tokens": 16, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            raw = response.read()
        if not stream:
            result = json.loads(raw)
            assert result["choices"][0]["finish_reason"] == "stop", result
            return result["choices"][0]["message"]["content"].strip(), result["usage"]
        content, usage, finish = "", None, None
        for line in raw.decode().splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                content += choice.get("delta", {}).get("content") or ""
                finish = choice.get("finish_reason") or finish
        assert finish == "stop" and usage, (finish, usage, raw)
        return content.strip(), usage

    print(f"Artifacts: {art}", flush=True)
    try:
        start()
        question = "What is 2 + 2? Reply with just the digit."
        result = query(question, True)
        assert result[0] == "4", result
        print("text SSE", result, flush=True)
        for rgb, color, stream in [((255, 0, 0), "red", True), ((0, 0, 255), "blue", False)]:
            result = query("Name the color of this image. Reply with one word.", stream, rgb)
            assert color in result[0].lower(), result
            print("vision", color, result, flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(query, ["What is 3+3? Reply with just the digit.",
                                            "What is 5+5? Reply with just the number."]))
        assert [r[0] for r in results] == ["6", "10"], results
        print("concurrent MTP", results, flush=True)
        stop()
        start()
        replay = query(question)
        assert replay[0] == "4" and replay[1]["prompt_tokens_details"]["cached_tokens"] > 0, replay
        print("disk KV after restart", replay, flush=True)
    finally:
        stop()
        log.close()
    print("Vulkan SSD/vision server regression passed", flush=True)


if __name__ == "__main__":
    main()
