#!/usr/bin/env python3
"""Check the two-Spark benchmark's stream and journal metrics offline."""

import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed-bench"))
import mistral5_gb10 as bench


def stream(deltas, chat=True, history=None):
    events = [json.dumps({"choices": [{"delta": d}]}) for d in deltas]
    data = "".join(f"data: {event}\n\n" for event in events + ["[DONE]"])
    with patch.object(bench.urllib.request, "urlopen", return_value=io.BytesIO(data.encode())), \
            patch.object(bench.time, "monotonic", side_effect=range(len(deltas) + 2)):
        return bench.read_stream(None, None, chat, history)[0]


class BenchTest(unittest.TestCase):
    def test_seeded_cutoff(self):
        url = "http://localhost"
        chat = json.loads(bench.CHAT.read_text(encoding="utf-8"))
        for req in (bench.request(url, **chat), bench.request(url, bench.PROMPT, seed=1432)):
            self.assertEqual(json.loads(req.data)["min_p"], 0.05)
        req = bench.request(url, bench.PROMPT, min_p=0)
        self.assertEqual(json.loads(req.data)["min_p"], 0)

    @patch.object(bench, "clear_prompt")
    @patch.object(bench, "read_stream")
    def test_chat_server_default(self, read, clear):
        usage = dict(prompt_tokens=259, completion_tokens=512, prompt_tokens_details=dict(cached_tokens=0))
        result = dict(text_sha256=bench.CHAT_DEFAULT_EXPECTED, finish="length", usage=usage)
        read.return_value = (result, "0")
        bench.measure("http://localhost", chat="default")
        self.assertNotIn("min_p", json.loads(read.call_args.args[0].data))
        with self.assertRaises(SystemExit):
            bench.measure("http://localhost", chat="short")
        self.assertEqual(json.loads(read.call_args.args[0].data)["min_p"], 0.05)

    def test_answer(self):
        prefix = " [THINK]testo[/THINK]\n "
        text = prefix + "Città"
        for i in range(len(text) + 1):
            row = stream([{"reasoning_content": "r"}, {"content": text[:i]}, {"content": text[i:]}])
            self.assertEqual(row["ttft"], 1)
            self.assertEqual(row["first_content"], 2)
            self.assertEqual(row["first_answer"], 3 if 0 < i <= len(prefix) else 2)
            digest = hashlib.sha256(("r\0" + text + "\0[]").encode()).hexdigest()
            self.assertEqual(row["text_sha256"], digest)
        for incomplete in ("", " ", "[THINK]", "[THINK]testo", prefix):
            self.assertIsNone(stream([{"content": incomplete}])["first_answer"])

    def test_tools(self):
        calls = [{"index": 0, "function": {"name": "example"}}]
        row = stream([{"content": "Ok", "tool_calls": calls}])
        payload = "\0Ok\0" + json.dumps([calls])
        self.assertEqual(row["text_sha256"], hashlib.sha256(payload.encode()).hexdigest())
        self.assertEqual(row["first_answer"], 1)
        story = stream([{"content": "Ok"}], chat=False)
        self.assertEqual(story["text_sha256"], hashlib.sha256(b"\0Ok").hexdigest())
        for delta in ({"tool_calls": calls}, {"reasoning_content": "extra"}):
            with self.assertRaises(SystemExit):
                stream([delta], history=[])

    @patch.object(bench, "clear_prompt")
    @patch.object(bench, "decode_stats")
    @patch.object(bench.urllib.request, "urlopen")
    def test_session(self, urlopen, stats, clear):
        requests = []
        replies = ["[THINK]uno[/THINK]Città", "Due", "Tre"]
        refs = [(q, n, k, g, hashlib.sha256(reply.encode()).hexdigest())
                for (q, n, k, g, _), reply in zip(bench.SESSION, replies)]

        replay = (7150, 20, hashlib.sha256(b"Tre bis").hexdigest())

        def respond(req, timeout):
            i = len(requests)
            requests.append(json.loads(req.data))
            if i < 3:
                _, n, hit, g, _ = refs[i]
                text = replies[i]
            else:
                n, g, _ = replay
                hit = 0 if i == 3 else n
                text = "Tre bis"
            usage = dict(prompt_tokens=n, completion_tokens=g,
                         prompt_tokens_details=dict(cached_tokens=hit))
            choice = dict(delta=dict(content=text), finish_reason="stop")
            return io.BytesIO(("data: " + json.dumps(dict(choices=[choice], usage=usage)) + "\n").encode())

        stats.side_effect = [("a", 30, 60), ("b", 40, 120), ("c", 30, 180)]
        urlopen.side_effect = respond
        with patch.object(bench, "SESSION", refs), patch.object(bench, "SESSION_REPLAY", replay):
            result, log = bench.measure_session("http://localhost", "unit", True)
        clear.assert_called_once()
        self.assertEqual(log, "abc")
        self.assertEqual([r["min_p"] for r in requests], [0.05] * 5)
        self.assertEqual([len(r["messages"]) for r in requests], [3, 6, 9, 9, 9])
        self.assertEqual(requests[2:], [requests[2]] * 3)
        self.assertEqual(requests[1]["messages"][3], dict(role="assistant", content=replies[0]))
        self.assertEqual(requests[2]["messages"][:6], requests[1]["messages"])
        self.assertNotIn("THINK", json.dumps(result))
        self.assertEqual(result["decode_tps"], 12269 / 360)
        self.assertEqual(bench.cached(result["reuse"]["replay"]), 0)
        self.assertEqual(bench.cached(result["reuse"]["repeat"]), 7150)
        requests.clear()
        with patch.object(bench, "SESSION", refs), patch.object(bench, "SESSION_REPLAY", (7150, 20, refs[-1][-1])):
            with self.assertRaises(SystemExit):
                bench.measure_session("http://localhost", None, True)

    @patch.object(bench.time, "sleep")
    @patch.object(bench.subprocess, "check_output")
    def test_journal(self, journal, sleep):
        row = dict(usage=dict(prompt_tokens=259, completion_tokens=512), finish="length")
        log = ("ds4-server: chat ctx=0..259:259 TOOLS prefill chunk 259/259 avg=518.00 t/s 0.500s\n"
               "ds4-server: chat ctx=761..771:10 gen=512 TOOLS THINKING decoding "
               "chunk=50.00 t/s avg=32.00 t/s 16.000s\n"
               "ds4-server: chat ctx=0..259:259 gen=512 TOOLS finish=length\n")
        journal.return_value = log
        self.assertEqual(bench.decode_stats("test", "1.5", None, row)[1:], (32, 16))
        for bad in (log + log, log.replace("..771", "..800"), log.replace("length", "stop")):
            journal.return_value = bad
            with self.assertRaises(SystemExit):
                bench.decode_stats("test", "1.5", None, row)
        row["usage"]["prompt_tokens_details"] = {"cached_tokens": 193}
        journal.return_value = log.replace("0..259:259", "193..259:66").replace("259/259", "66/66")
        self.assertEqual(bench.decode_stats("test", "1.5", None, row)[1:], (32, 16))


if __name__ == "__main__":
    unittest.main()
