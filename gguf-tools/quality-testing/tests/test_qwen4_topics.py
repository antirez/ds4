"""Check the local BF16 benchmark inputs and failure handling without a model."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qwen4_topics as topics
from validate_scores import manifest_ids, ValidationError
sys.path.pop(0)


class TopicTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def test_long_inputs(self):
        cases, expected = topics.prepare(self.out, long=True)
        self.assertEqual(len(cases), 6)
        self.assertEqual(manifest_ids(self.out / "manifest.tsv")[0], tuple(cases))
        self.assertEqual(manifest_ids(self.out / "reverse-manifest.tsv")[0], tuple(reversed(cases)))
        self.assertEqual(expected["code-16k"].prompt, 16360)
        for name, (prompt, target, _) in expected.items():
            self.assertTrue(2048 <= prompt < 20480 - target - 1)
            ref = json.loads((self.out / f"{name}.json").read_text())
            tokens = ref["choices"][0]["logprobs"]["content"]
            self.assertEqual(len(tokens), target)
            self.assertEqual((self.out / f"{name}.target").read_bytes(),
                             b"".join(bytes(t["bytes"]) for t in tokens))

    def test_changed_prompt(self):
        prompts = list(topics.long_prompts())
        name, topic, text = prompts[0]
        prompts[0] = name, topic, text.replace("0000", "9999")
        with patch.object(topics, "long_prompts", return_value=prompts):
            with self.assertRaisesRegex(ValidationError, "prompt differs"):
                topics.prepare(self.out, long=True)

    def test_invalid_greedy_reference(self):
        source = (topics.DATA / "reference.jsonl").read_text().splitlines()[0]
        prompt = (topics.DATA / "prompts.jsonl").read_text().splitlines()[0]
        (self.out / "prompts.jsonl").write_text(prompt)
        for fault in ("duplicate", "unsorted", "nonfinite"):
            ref = json.loads(source)
            step = ref["steps"][0]
            if fault == "duplicate":
                step[-1] = step[0]
            elif fault == "unsorted":
                step.reverse()
            else:
                step[0]["logprob"] = float("nan")
            (self.out / "reference.jsonl").write_text(json.dumps(ref))
            with self.subTest(fault=fault), patch.object(topics, "DATA", self.out):
                with self.assertRaisesRegex(ValidationError, "invalid BF16 top five"):
                    topics.prepare(self.out)

    def test_reference_coverage(self):
        row = dict(prompt_tokens=2107, target_tokens=67, api_top1_count=67,
                   api_top_items=335, api_top_mapped=335, avg_nll=0.25, api_target_mean_delta=-0.05)
        expected = {"test": topics.Reference(2107, 67, 0.2)}
        topics.validate_coverage({"test": row}, expected)
        for field in row:
            with self.subTest(field=field), self.assertRaises(ValidationError):
                topics.validate_coverage({"test": {**row, field: row[field] - 1}}, expected)

    def test_inactive_or_failed_worker(self):
        log = self.out / "trace.log"
        log.write_text("test cases=1\nds4: Qwen refit published=0 distinct=0 stale=0 unchanged=0 "
                       "mean_reduction=0% pooled_reduction=0%\n")
        with self.assertRaisesRegex(ValidationError, "no adaptive updates"):
            topics.trace(log, ("test",))
        log.write_text("ds4: Qwen refit failed on layer 0 expert 1, disabling further refits\n")
        with self.assertRaisesRegex(ValidationError, "worker failure"):
            topics.trace(log, ("test",))
