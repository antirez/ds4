"""Compare server prompts and CLI IDs with mistral-common 2.0.0rc1.

Build ds4 and ds4-server, then run this script with a v15 tekken.json next to
params.json. The CPU server uses synthetic weights and a byte-only vocabulary.
"""

from contextlib import contextmanager
from itertools import groupby
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError

from test_mistral5_parity import DS4_BIN, DS4_SERVER_BIN, _free_port, _http_json, m5c, run


# One merged patch and one end marker in both encoders.
PNG = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe"
       "AAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC")


def cases():
    user = dict(role="user", content="Check the weather.")
    system = dict(role="system", content="Use tools.")
    tool = dict(type="function", function=dict(parameters={"type": "object"}, strict=True, name="weather"))
    yield "strict and missing description", dict(messages=[user], tools=[tool])
    yield "no thinking", dict(messages=[user], tools=[tool], model="mistral-5-mini-chat")
    yield "system turns", dict(messages=[system, dict(system, content="Be brief."), user, system, user])
    yield "literal foreign markers", dict(messages=[dict(user, content="Print <think>, <tool_call> and [gMASK].")])
    quote = "The marker [TOOL_CALLS] starts a call and [ARGS] starts its arguments."
    yield "literal Tekken markers", dict(messages=[dict(user, content=quote)], tools=[tool], reasoning_effort="low")
    yield "plain text format", dict(messages=[user], response_format=dict(type="text"))
    yield "JSON mode", dict(messages=[user], response_format=dict(type="json_object"), reasoning_effort="low")
    record = dict(type="object", properties={"city": dict(type="string", description="París " + quote)},
                  required=["city"], additionalProperties=False)
    for strict in (False, True):
        fmt = dict(type="json_schema", json_schema=dict(name="location", schema=record, strict=strict))
        yield f"JSON schema strict={strict}", dict(messages=[user], tools=[tool], response_format=fmt)

    image = dict(type="image_url", image_url=dict(url=PNG))
    a, b = (dict(type="text", text=s) for s in ("a", "b"))
    for label, parts in [("trailing image", [a, image]), ("leading image", [image, a]),
                         ("interleaved image", [a, image, b]), ("two images", [a, image, image]),
                         ("literal before image", [dict(a, text=quote), image])]:
        yield label, dict(messages=[dict(user, content=parts)])
    yield "joined user turns", dict(messages=[user, dict(user, content="Next")])
    yield "joined text then image", dict(messages=[user, dict(user, content=[a, b, image])])
    yield "joined image then text", dict(messages=[user, dict(user, content=[image, b])])

    first = dict(id="abcdefghi", type="function", function=dict(name="weather", arguments='{"city":"París"}'))
    second = dict(first, id="jklmnopqr", function=dict(name="weather", arguments='{"city":"東京"}'))
    calls = dict(role="assistant", tool_calls=[first, second])
    result = dict(role="tool", tool_call_id=first["id"], content="sunny")
    other = dict(result, tool_call_id=second["id"], content="rainy")
    yield "parallel calls in reverse result order", dict(messages=[user, calls, other, result], tools=[tool])
    screenshot = dict(result, content=[a, image])
    yield "parallel tool images", dict(messages=[
        user, calls, dict(other, content=[b, image]), screenshot], tools=[tool])
    caption = dict(a, text="Literal [THINK] and [TOOL_CALLS]")
    yield "interleaved tool image", dict(messages=[
        user, calls, dict(result, content=[caption, image, b]), other], tools=[tool])
    thought = dict(type="thinking", thinking=quote)
    phrase = dict(type="text", text="Answer:  ")
    yield "thinking before tools", dict(messages=[user, dict(calls, content=[thought, phrase]), result, other], tools=[tool])
    yield "thinking between texts", dict(messages=[user, dict(role="assistant", content=[a, thought, b]), user])
    for label, content in [("plain prefix", "Answer:  "), ("quoted prefix", quote),
                           ("closed prefix", [thought, phrase]), ("open prefix", [dict(thought, closed=False)])]:
        yield label, dict(messages=[user, dict(role="assistant", content=content, prefix=True)])
    one = dict(calls, content=quote, tool_calls=[first])
    two = dict(calls, content="Next", tool_calls=[second])
    yield "split assistant calls", dict(messages=[user, one, two, other, result], tools=[tool])
    yield "call after assistant text", dict(messages=[user, dict(role="assistant", content=quote),
                                                       calls, other, result], tools=[tool])
    yield "consecutive assistant text", dict(messages=[user, dict(role="assistant", content="First"),
                                                       dict(role="assistant", content=quote), user])
    values = dict(city="007", amount="123", missing="null", flag="false", nested=[False, 123, None])
    typed = dict(first, function=dict(name="weather", arguments=json.dumps(values)))
    yield "quoted tool values", dict(messages=[user, dict(calls, tool_calls=[typed]), result], tools=[tool])

    escapes = '雪\b\f\n\r\t\x01\\"/\\b\\f\b'
    schema = dict(type="object", properties={"p": {"enum": [escapes, "é", None]}}, required=["p"])
    extra = dict(type="function", function=dict(description=escapes, name="echo", parameters=schema))
    args = json.dumps(dict(p=escapes, n=[1, True, None]), separators=(",", ":"))
    for label, value in [("nested escapes", args), ("invalid historical arguments", "broken {")]:
        call = dict(first, function=dict(name="echo", arguments=value))
        turn = dict(role="assistant", content="checking", tool_calls=[call])
        yield label, dict(messages=[system, user, turn, result], tools=[tool, extra], reasoning_effort="low")

    call = dict(first, function=dict(name="echo", arguments=json.dumps(dict(p=quote))))
    turn = dict(role="assistant", content=quote, tool_calls=[call])
    extra["function"]["description"] = quote
    yield "literal markers alongside real calls", dict(messages=[dict(system, content=quote), user, turn,
                                                               dict(result, content=quote)], tools=[extra])


@contextmanager
def chat_server(tmp, trace):
    model = tmp / "mini.gguf"
    cfg = m5c.mini_config()
    vocab, special = m5c.build_synthetic_tekken_tokens()
    # Without merges, one ordinary byte costs one token, even inside literal markers.
    for i in range(special + 256, len(vocab)):
        vocab[i] = f"unused{i}"
    writer = m5c.GGUFWriter()
    m5c.write_mistral5_metadata(writer, cfg, vocab, special)
    for name, (shape, data, _) in m5c.make_synthetic_weights(cfg).items():
        writer.add_tensor(name, shape, m5c.QTYPE_F32, data.tobytes())
    writer.write(str(model))
    vision = tmp / "vision.gguf"
    m5c.build_synthetic_vision(str(vision))
    port = _free_port()
    base = f"http://127.0.0.1:{port}/v1"
    cmd = [DS4_SERVER_BIN, "--cpu", "-m", model, "--vision", vision, "--ctx", "2048", "--trace", trace,
           "--host", "127.0.0.1", "--port", str(port)]
    env = dict(os.environ, DS4_LOCK_FILE=str(tmp / "chat.lock"))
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


def dump_ids(tmp, vocab, text, control):
    args = ["--raw"] if control else ["--nothink", "--system", ""]
    dump = run([DS4_BIN, "--cpu", "-m", str(vocab), "--dump-tokens", *args, "-p", text],
               env={"DS4_LOCK_FILE": str(tmp / "dump.lock")})
    ids = json.loads(dump.stdout.splitlines()[0])
    return ids if control else ids[2:-1]  # Remove <s>[INST] and [/INST].


def main(tekken):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(tekken)
    codec = tok.instruct_tokenizer.tokenizer
    assert codec.version == "v15", codec.version
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        trace, vocab = tmp / "trace", tmp / "vocab.gguf"
        cfg = m5c.parse_checkpoint_config(str(Path(tekken).parent))
        tokens, special = m5c.load_tekken_tokens(tekken, cfg["vocab_size"])
        writer = m5c.GGUFWriter()
        m5c.write_mistral5_metadata(writer, cfg, tokens, special)
        writer.write(str(vocab))
        with chat_server(tmp, trace) as base:
            for n, (label, body) in enumerate(cases(), 1):
                model_id = body.pop("model", "mistral-5-mini")
                ids = tok.encode_chat_completion(ChatCompletionRequest(**body)).tokens
                if model_id.endswith("-chat"):
                    start = ids.index(codec.get_special_token("[MODEL_SETTINGS]"))
                    end = ids.index(codec.get_special_token("[/MODEL_SETTINGS]"))
                    del ids[start:end + 1]
                elif not body["messages"][-1].get("prefix"):
                    ids.append(codec.get_special_token("[THINK]"))
                expected = codec.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP).encode()
                request = dict(body, model=model_id, max_tokens=1, temperature=0)
                reply = _http_json(base + "/chat/completions", request)
                prompts = trace.read_bytes().split(b"\n--- rendered prompt ---\n")
                assert len(prompts) == n + 1, label
                actual = prompts[-1].split(b"\n\n--- generated text ---\n", 1)[0]
                actual = re.sub(rb"\x1eDS4_IMAGE_[0-9a-f]{24}\x1f", b"[IMG][IMG_END]", actual)
                assert actual == expected, (label, actual, expected)
                count = len(expected) - sum(len(tokens[i]) - 1 for i in ids if i < special)
                assert reply["usage"]["prompt_tokens"] == count, (label, reply["usage"], count)
                # A raw CLI prompt treats every special spelling as control. Use chat
                # tokenization for data fields that quote those same spellings.
                if expected.count(b"[TOOL_CALLS]") > ids.count(codec.get_special_token("[TOOL_CALLS]")):
                    got = []
                    for control, group in groupby(ids, key=lambda i: i < special):
                        text = codec.decode(list(group), special_token_policy=SpecialTokenPolicy.KEEP)
                        got.extend(dump_ids(tmp, vocab, text, control))
                else:
                    got = dump_ids(tmp, vocab, actual.decode(), True)
                assert got == ids, (label, got, ids)
                print(f"[PASS] {label}: {len(ids)} tokens")

            # Responses accepts image tool results. Render them in call order even when they arrive reversed.
            calls = [dict(type="function_call", name="read", arguments="{}", call_id=key)
                     for key in ("abcdefghi", "jklmnopqr")]
            results = [dict(type="function_call_output", call_id=call["call_id"],
                            output=[dict(type="input_text", text=call["call_id"]),
                                    dict(type="input_image", image_url=PNG)]) for call in reversed(calls)]
            _http_json(base + "/responses", dict(model="mistral-5-mini", max_output_tokens=1, temperature=0,
                       input=[dict(role="user", content="Read both"), *calls, *results]))
            prompt = trace.read_bytes().rsplit(b"\n--- rendered prompt ---\n", 1)[1]
            prompt = re.sub(rb"\x1eDS4_IMAGE_[0-9a-f]{24}\x1f", b"[IMG][IMG_END]", prompt)
            assert (b"[TOOL_RESULTS][IMG][IMG_END]abcdefghi[/TOOL_RESULTS]"
                    b"[TOOL_RESULTS][IMG][IMG_END]jklmnopqr[/TOOL_RESULTS]") in prompt, prompt[:512]
            print("[PASS] reversed image tool results")

            schema = dict(type="object", properties={"n": dict(type="integer")})
            fmt = dict(type="json_schema", name="count", schema=schema)
            msg = dict(role="user", content="Count")
            for endpoint, data in [
                ("responses", dict(input="Count", text=dict(format=fmt))),
                ("messages", dict(messages=[msg], output_config=dict(effort="low", format=fmt))),
                ("messages", dict(messages=[msg], output_format=fmt)),
                ("chat/completions", dict(messages=[msg], response_format=dict(type="json_schema", json_schema=fmt))),
            ]:
                body = dict(model="mistral-5-mini-chat", max_tokens=1, temperature=0, **data)
                _http_json(base + "/" + endpoint, body)
                prompt = trace.read_bytes().rsplit(b"\n--- rendered prompt ---\n", 1)[1]
                want = json.dumps(dict(json_schema=schema)).encode()
                assert b"[MODEL_SETTINGS]" + want + b"[/MODEL_SETTINGS]" in prompt, (endpoint, prompt[:480])
                print(f"[PASS] {endpoint} schema without thinking")
            for invalid in [None, 3, "{}", []]:
                bad = dict(type="json_schema", json_schema=dict(name="bad", schema=invalid))
                try:
                    _http_json(base + "/chat/completions", dict(model="mistral-5-mini", messages=[msg],
                                                               max_tokens=1, response_format=bad))
                except HTTPError as err:
                    assert err.code == 400, err
                else:
                    raise AssertionError(f"accepted invalid schema {invalid!r}")
            print("[PASS] malformed schema envelopes")

            user = dict(role="user", content="Hello")
            thought = dict(type="thinking", thinking="plan")
            prefix = dict(role="assistant", content="Answer:", prefix=True)
            for history in ([user, prefix, user], [user, dict(prefix, content="   ")],
                            [dict(user, content=[thought])],
                            [user, dict(prefix, content=[thought], reasoning_content="other")]):
                try:
                    _http_json(base + "/chat/completions", dict(model="mistral-5-mini", messages=history, max_tokens=1))
                except HTTPError as err:
                    assert err.code == 400, err
                else:
                    raise AssertionError("accepted invalid assistant prefix or thinking chunks")
            print("[PASS] invalid assistant prefixes and thinking chunks")

            for role, key in [("tool", ""), ("assistant", "abcdefghi"), ("system", "abcdefghi")]:
                msg = dict(role=role, tool_call_id=key, content=[dict(type="image_url", image_url=dict(url=PNG))])
                try:
                    _http_json(base + "/chat/completions", dict(model="mistral-5-mini", messages=[user, msg], max_tokens=1))
                except HTTPError as err:
                    assert err.code == 400, err
                else:
                    raise AssertionError(f"accepted image in {role} with call ID {key!r}")
            print("[PASS] invalid tool image roles and missing call ID")


if __name__ == "__main__":
    main(sys.argv[1])
