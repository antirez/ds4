"""Compare Mistral 5 tool prompts with mistral-common 2.0.0rc1.

Build ds4 and ds4-server, then pass the v15 tekken.json next to params.json.
Only the tokenizer needs the real vocabulary. The CPU server uses synthetic weights.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from test_mistral5_parity import CONVERTER, DS4_BIN, DS4_SERVER_BIN, _free_port, _http_json, m5c, run


def cases():
    user = dict(role="user", content="Check the weather.")
    system = dict(role="system", content="Use tools.")
    tool = dict(type="function", function=dict(parameters={"type": "object"}, strict=True, name="weather"))
    yield "strict and missing description", dict(messages=[user], tools=[tool])
    yield "no thinking", dict(messages=[user], tools=[tool], model="mistral-5-mini-chat")
    yield "system turns", dict(messages=[system, dict(system, content="Be brief."), user, system, user])
    yield "literal foreign markers", dict(messages=[dict(user, content="Print <think>, <tool_call> and [gMASK].")])

    first = dict(id="abcdefghi", type="function", function=dict(name="weather", arguments='{"city":"París"}'))
    second = dict(first, id="jklmnopqr", function=dict(name="weather", arguments='{"city":"東京"}'))
    calls = dict(role="assistant", tool_calls=[first, second])
    result = dict(role="tool", tool_call_id=first["id"], content="sunny")
    other = dict(result, tool_call_id=second["id"], content="rainy")
    yield "parallel calls in reverse result order", dict(messages=[user, calls, other, result], tools=[tool])

    escapes = '雪\b\f\n\r\t\x00\x01\\"/'
    schema = dict(type="object", properties={"p": {"enum": [escapes, "é", None]}}, required=["p"])
    extra = dict(type="function", function=dict(description=escapes, name="echo", parameters=schema))
    args = json.dumps(dict(p=escapes, n=[1, True, None]), separators=(",", ":"))
    for label, value in [("nested escapes", args), ("invalid historical arguments", "broken {")]:
        call = dict(first, function=dict(name="echo", arguments=value))
        turn = dict(role="assistant", content="checking", tool_calls=[call])
        yield label, dict(messages=[system, user, turn, result], tools=[tool, extra], reasoning_effort="low")


@contextmanager
def chat_server(tmp, model, trace):
    port = _free_port()
    base = f"http://127.0.0.1:{port}/v1"
    cmd = [DS4_SERVER_BIN, "--cpu", "-m", model, "--ctx", "1024", "--trace", trace,
           "--host", "127.0.0.1", "--port", str(port)]
    env = dict(os.environ, DS4_LOCK_FILE=os.path.join(tmp, "chat.lock"))
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, env=env, stderr=log) as proc:
        try:
            for _ in range(100):
                try:
                    _http_json(base + "/models")
                    break
                except OSError:
                    if proc.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read().decode(errors="replace"))
                    time.sleep(0.1)
            else:
                raise TimeoutError("ds4-server did not become ready")
            yield base
        finally:
            proc.terminate()


def main(tekken):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(tekken)
    codec = tok.instruct_tokenizer.tokenizer
    assert codec.version == "v15", codec.version
    with tempfile.TemporaryDirectory() as tmp:
        model, trace, vocab = (Path(tmp) / name for name in ("mini.gguf", "trace", "vocab.gguf"))
        cfg = m5c.parse_checkpoint_config(str(Path(tekken).parent))
        writer = m5c.GGUFWriter()
        m5c.write_mistral5_metadata(writer, cfg, *m5c.load_tekken_tokens(tekken, cfg["vocab_size"]))
        writer.write(str(vocab))
        run([sys.executable, CONVERTER, "--synthetic-mini", "--out", str(model), "--quant", "f32"])
        with chat_server(tmp, model, trace) as base:
            for n, (label, body) in enumerate(cases(), 1):
                model_id = body.pop("model", "mistral-5-mini")
                ids = tok.encode_chat_completion(ChatCompletionRequest(**body)).tokens
                if model_id.endswith("-chat"):
                    # ds4 omits both effort settings and the thinking prefix in no-think mode.
                    start = ids.index(codec.get_special_token("[MODEL_SETTINGS]"))
                    end = ids.index(codec.get_special_token("[/MODEL_SETTINGS]"))
                    del ids[start:end + 1]
                else:
                    ids.append(codec.get_special_token("[THINK]"))
                expected = codec.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
                request = dict(body, model=model_id, max_tokens=1, temperature=0)
                _http_json(base + "/chat/completions", request)
                prompts = trace.read_bytes().split(b"\n--- rendered prompt ---\n")
                assert len(prompts) == n + 1, label
                actual = prompts[-1].split(b"\n\n--- generated text ---\n", 1)[0]
                assert actual == expected.encode(), (label, actual, expected)
                dump = run([DS4_BIN, "--cpu", "-m", str(vocab), "--raw", "--dump-tokens", "-p", actual.decode()],
                           env={"DS4_LOCK_FILE": os.path.join(tmp, "dump.lock")})
                got = json.loads(dump.stdout.splitlines()[0])
                assert got == ids, (label, got, ids)
                print(f"[PASS] {label}: {len(ids)} tokens")


if __name__ == "__main__":
    main(sys.argv[1])
