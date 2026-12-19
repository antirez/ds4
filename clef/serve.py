"""Loopback-only Clef-2 decisions and literal extraction using DS4 on Metal."""
import argparse
import base64
import json
import math
import re
import sys
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

from .decision import ClefHead
from .native import Engine
from .pointer import ClefPointer
from .tokenizer import Tokenizer

MODEL = "Cloudflare/clef-2"
MAX_BYTES = 16 * 1024 * 1024


def decode_images(items):
    if not isinstance(items, list) or len(items) > 4:
        raise ValueError("expected up to four image data URLs")
    result = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError("expected an image data URL")
        prefix, sep, encoded = item.partition(",")
        if not sep or not re.fullmatch(r"data:image/(png|jpeg|webp);base64", prefix):
            raise ValueError("expected a PNG, JPEG or WebP data URL")
        data = base64.b64decode(encoded, validate=True)
        if not data:
            raise ValueError("empty image")
        result.append(data)
    return result


def questions(schema):
    if not isinstance(schema, dict) or not 1 <= len(schema) <= 32:
        raise ValueError("expected 1 to 32 named questions")
    specs = []
    for name, item in schema.items():
        if not isinstance(item, dict) or not name.strip() or set(item) - {"type", "criteria", "instructions"}:
            raise ValueError("invalid question")
        kind = item.get("type")
        prompt = item.get("instructions", name)
        if prompt is None or prompt == "":
            prompt = name
        if not isinstance(prompt, (str, dict, list)):
            raise ValueError("expected text or structured instructions")
        criteria = item.get("criteria")
        if kind == "noul":
            if criteria is None:
                criteria = {}
            if not isinstance(criteria, dict) or set(criteria) - {"true", "false"}:
                raise ValueError("noul criteria must use true and false")
            labels = ["true", "false"]
            descriptions = [criteria.get(k) for k in labels]
        elif kind == "choice" and isinstance(criteria, dict) and 2 <= len(criteria) <= 255:
            labels = list(criteria)
            descriptions = list(criteria.values())
        elif kind == "score" and isinstance(criteria, list) and 2 <= len(criteria) <= 10:
            labels = [str(i) for i in range(len(criteria))]
            descriptions = criteria
        else:
            raise ValueError("expected noul, choice with 2..255 options or score with 2..10 levels")
        if not all(isinstance(d, (str, list, dict)) or (d is None and kind == "choice")
                   or (kind == "noul" and label not in criteria)
                   for label, d in zip(labels, descriptions, strict=True)):
            raise ValueError("invalid option description")
        specs.append((name, SimpleNamespace(kind=kind, instructions=prompt,
                                           labels=labels, descriptions=descriptions)))
    return specs


def decision(spec, row):
    if spec.kind == "noul":
        return {"type": "noul", "noul": row[0]}
    probabilities = dict(zip(spec.labels, row, strict=True))
    entropy = -sum(p * math.log(p) for p in row if p > 0)
    result = {"type": spec.kind, "probabilities": probabilities,
              "confidence": max(0., 1 - entropy / math.log(len(row)))}
    if spec.kind == "choice":
        result["choice"] = spec.labels[row.index(max(row))]
    else:
        result["score"] = sum(i * p for i, p in enumerate(row))
        result["legend"] = dict(zip(spec.labels, spec.descriptions, strict=True))
    return result


class Clef:
    def __init__(self, engine, tokenizer, head, pointer: ClefPointer | None):
        self.engine, self.tokenizer = engine, tokenizer
        self.head, self.pointer = head, pointer

    def models(self):
        entry = {"id": MODEL, "object": "model", "owned_by": "local", "vision": self.engine.vision,
                 "context_length": self.engine.max_ctx}
        if self.pointer:
            entry["extraction"] = self.pointer.capabilities
        return {"object": "list", "data": [entry]}

    def infer(self, path, body):
        if not isinstance(body, dict) or "state" not in body:
            raise ValueError("expected an object with state")
        keys = set(body) - {"state", "model", "images"}
        if path == "/v1/systemone":
            if keys - {"questions", "debias"} or body.get("debias", "none") != "none":
                raise ValueError("expected questions and debias=none")
            if body.get("model", MODEL) != MODEL:
                raise ValueError("expected Cloudflare/clef-2")
            specs = questions(body.get("questions"))
            images = decode_images(body.get("images", []))
            rows, n = self.head.score(self.engine, self.tokenizer, body, specs, images)
            answers = {name: decision(spec, rows[name]) for name, spec in specs}
            return {"model": MODEL, "answers": answers,
                    "usage": {"input_tokens": n, "output_tokens": 0}}
        if path not in ("/v1/clairic", "/v1/extract") or not self.pointer:
            raise LookupError("unknown endpoint")
        if body.get("images", []) != []:
            raise ValueError("only literal text extraction is supported")
        if body.get("model", MODEL) not in (MODEL, "clairic"):
            raise ValueError("expected Cloudflare/clef-2 or clairic")
        state = body["state"]
        if keys - {"fields", "options"} or not isinstance(state, str) or len(state) > 131072:
            raise ValueError("expected a text source and literal fields")
        opts = body.get("options", {})
        if (not isinstance(opts, dict) or set(opts) - {"return_state_text"} or
                not isinstance(opts.get("return_state_text", False), bool)):
            raise ValueError("only return_state_text is supported")
        values, n = self.pointer.extract(self.engine, self.tokenizer, state, body.get("fields"))
        result = {"model": MODEL, "head": self.pointer.name, "answers": values,
                  "usage": {"input_tokens": n, "output_tokens": 0, "passes": 1}}
        if opts.get("return_state_text"):
            result["state_text"] = state
        return result


class Server(HTTPServer):
    def __init__(self, port, clef):
        self.clef = clef
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    def __init__(self, request, client_address, server: Server):
        self.app = server.clef
        super().__init__(request, client_address, server)

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, data):
        encoded = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply(200, self.app.models())
        elif self.path == "/health":
            self.reply(200, {"status": "ok", "loaded": True, "model": MODEL})
        else:
            self.reply(404, {"error": {"message": "unknown endpoint"}})

    def do_POST(self):
        app = self.app
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": {"message": "expected application/json"}})
            return
        if self.path != "/v1/systemone" and not (
            app.pointer and self.path in ("/v1/clairic", "/v1/extract")
        ):
            self.reply(404, {"error": {"message": "unknown endpoint"}})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1 or
                not re.fullmatch("[0-9]{1,10}", lengths[0])):
            self.reply(400, {"error": {"message": "expected one content length"}})
            return
        size = int(lengths[0])
        if size > MAX_BYTES:
            self.reply(413, {"error": {"message": "request exceeds 16 MiB"}})
            return
        try:
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("incomplete request")
            body = json.loads(data)
            # Reject non-JSON NaN/Infinity and unpaired Unicode surrogates
            # before passing the request to the tokenizer or image decoder.
            json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            result = app.infer(self.path, body)
        except (ValueError, OverflowError, RecursionError) as exc:
            self.reply(400, {"error": {"message": str(exc)}})
        except RuntimeError as exc:
            print(f"Clef prefill: {exc}", file=sys.stderr)
            self.reply(500, {"error": {"message": "Clef inference failed"}})
        else:
            self.reply(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="converted Clef-2 BF16 GGUF")
    parser.add_argument("--checkpoint", type=Path, required=True, help="original tokenizer and decision head")
    parser.add_argument("--pointer-head", type=Path, help="optional pointer-v2 NPZ")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--ctx", type=int, default=16384)
    args = parser.parse_args()
    if not 1 <= args.ctx <= 16384 or not 1 <= args.port <= 65535:
        parser.error("invalid context or port")
    tokenizer = Tokenizer(args.checkpoint)
    head = ClefHead(args.checkpoint)
    pointer = ClefPointer(args.pointer_head) if args.pointer_head else None
    # A single HTTPServer serializes calls to the one mutable Metal timeline.
    with closing(Engine(args.model, args.ctx)) as engine:
        with Server(args.port, Clef(engine, tokenizer, head, pointer)) as server:
            print(f"Clef-2 ready on 127.0.0.1:{args.port}", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
