"""Model-free tests for the optional Clef HTTP worker."""
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np

from .pointer import ClefPointer
from .serve import Clef, Server, decode_images


class ReadoutTests(unittest.TestCase):
    def __init__(self, methodName="runTest"):
        super().__init__(methodName)
        self.engine = Mock(vision=True, max_ctx=16384)
        self.tok = Mock()
        self.tok.tokenize_segment.side_effect = lambda text, **_: list(text.encode())
        self.head = Mock()
        self.app = Clef(self.engine, self.tok, self.head, None)
        self.port = 0

    def setUp(self):
        httpd = Server(0, self.app)
        self.port = httpd.server_port
        self.addCleanup(httpd.server_close)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(httpd.shutdown)

    def call(self, endpoint, body=None, status=200):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        try:
            conn.request("GET" if body is None else "POST", "/v1/" + endpoint,
                         None if body is None else json.dumps(body),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
            self.assertEqual(response.status, status, data)
            return data
        finally:
            conn.close()

    def enable(self):
        params: dict[str, Any] = {name: np.zeros(shape, dtype="f") for name, shape in ClefPointer._SHAPES.items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.npz"
            np.savez(path, **params, version=2, temperature=1.0)
            self.app.pointer = ClefPointer(path)
            params["length"][0, 0] = np.inf
            np.savez(path, **params, version=2, temperature=1.0)
            with self.assertRaises(ValueError):
                ClefPointer(path)

    def test_literal_interval_and_independent_calls(self):
        field: dict[str, str | float] = {"type": "number"}
        body = {"state": "支付 NT$1,800", "fields": {"cost": field}}
        self.assertNotIn("extraction", self.call("models")["data"][0])
        self.call("clairic", body, 404)
        self.enable()
        self.assertEqual(self.call("models")["data"][0]["extraction"]["head"], "pointer-v2")

        def scores(ids, spans):
            self.assertEqual(len(spans), 2)
            start, stop = spans[0]
            self.assertLessEqual(stop, spans[1][0])
            self.assertEqual(spans[1][1] - spans[1][0], 4)
            return np.zeros((160, 1, 4, stop - start), dtype="f")

        self.engine.clef_pointer_scores.side_effect = scores
        answer = self.call("clairic", body)
        self.assertEqual(answer["usage"]["passes"], 1)
        self.assertEqual(answer["answers"]["cost"]["value"], 1800)
        self.assertEqual(answer["answers"]["cost"]["source_span"], [3, 11])
        field["null_threshold"] = 0.01
        self.assertIsNone(self.call("extract", body)["answers"]["cost"]["value"])
        self.assertEqual(self.engine.clef_pointer_scores.call_count, 2)

    def test_invalid_schemas_do_not_prefill(self):
        self.enable()
        text = {"type": "text"}
        for fields in ({}, {"?": text}, {"x": {"type": "duration"}},
                       {"x": dict(text, null_threshold=2)},
                       {f"a{i}": text for i in range(33)}):
            self.call("clairic", {"state": "Test", "fields": fields}, 400)
        self.call("clairic", {"state": "Test", "fields": {"x": text}, "images": ["x"]}, 400)
        self.call("chat/completions", {}, 404)
        self.call("systemone", {"state": "x", "questions": {"x": {"type": "score"}}}, 400)
        self.engine.clef_pointer_scores.assert_not_called()
        self.head.score.assert_not_called()

    def test_joint_decision_order_and_probabilities(self):
        self.head.score.return_value = ({"a": [.8, .2], "b": [.3, .7], "c": [.1, .2, .7]}, 100)
        body = {"state": {"name": "river"}, "questions": {
            "a": {"type": "noul"},
            "b": {"type": "choice", "criteria": {"z": "rock", "a": "water"}},
            "c": {"type": "score", "criteria": ["low", "mid", "high"]},
        }}
        answers = self.call("systemone", body)["answers"]
        self.assertEqual(answers["a"]["noul"], .8)
        self.assertEqual(answers["b"]["choice"], "a")
        self.assertAlmostEqual(answers["c"]["score"], 1.6)
        self.head.score.assert_called_once()

    def test_images_are_bounded_and_local(self):
        sample = "data:image/png;base64,dGVzdA=="
        self.assertEqual(decode_images([sample]), [b"test"])
        for invalid in (["https://example.org/photo"], ["data:image/png;base64,!"], [sample] * 5):
            with self.assertRaises(ValueError):
                decode_images(invalid)
