#!/usr/bin/env python3
"""Model-free tests for the V4.1 recurrent-depth adapter packer."""

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepseek41_loop import Tensors, transpose


def tensor_info(start, end):
    return {"dtype": "F32", "shape": [1, 1], "data_offsets": [start, end]}


class LoopAdapterPacking(unittest.TestCase):
    def load(self, header, data):
        if isinstance(header, dict):
            header = json.dumps(header).encode()
        payload = struct.pack("<Q", len(header)) + header + data
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.safetensors"
            path.write_bytes(payload)
            return Tensors(path, hashlib.sha256(payload).hexdigest())

    def test_reads_tensor_payload_and_transposes_input_factor(self):
        data = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
        index = {"factor": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, len(data)]}}
        factor = self.load(index, data).read("factor", (2, 3))
        self.assertEqual(struct.unpack("<6f", transpose(factor, 2, 3)), (1, 4, 2, 5, 3, 6))

    def test_rejects_duplicate_tensor_names(self):
        entry = json.dumps(tensor_info(0, 4))
        header = ('{"factor":' + entry + ',"factor":' + entry + '}').encode()
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.load(header, b"\0" * 4)

    def test_rejects_overlapping_spans(self):
        index = {"first": tensor_info(0, 4), "second": tensor_info(0, 4)}
        with self.assertRaisesRegex(ValueError, "overlapping or noncontiguous"):
            self.load(index, b"\0" * 4)

    def test_rejects_non_integer_offsets(self):
        index = {"factor": tensor_info(0.0, 4)}
        with self.assertRaisesRegex(ValueError, "invalid tensor offsets"):
            self.load(index, b"\0" * 4)

    def test_rejects_unindexed_payload_suffix(self):
        with self.assertRaisesRegex(ValueError, "unindexed tensor data"):
            self.load({"factor": tensor_info(0, 4)}, b"\0" * 8)


if __name__ == "__main__":
    unittest.main()
