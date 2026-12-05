import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_35b_q8 import expert_chunk, tensor_type
from qwen4_pack import GGMLQuantizer, default_quantizer_library, f32_to_bf16


class Qwen4Q8(unittest.TestCase):
    def test_release_types(self):
        for layer in (0, 39, 40):
            for part in ("gate", "up", "down"):
                name = f"blk.{layer}.ffn_{part}_exps.weight"
                expected = "Q8_0" if layer < 40 else ("MXFP4" if part == "down" else "Q4_K")
                self.assertEqual(tensor_type(name, 3), expected)
        for name, dims, expected in (
            ("token_embd.weight", 2, "BF16"), ("output.weight", 2, "Q8_0"),
            ("blk.3.indexer.k_proj.weight", 2, "Q8_0"), ("blk.40.nextn.eh_proj.weight", 2, "Q8_0"),
            ("blk.3.ffn_down_shexp.weight", 2, "Q8_0"), ("blk.0.ssm_beta.weight", 2, "F32"),
            ("blk.0.ffn_gate_inp.weight", 2, "F32"), ("blk.1.ple_conv1d.weight", 2, "F32"),
            ("blk.40.nextn.hc_head_up.weight", 2, "F16"), ("blk.40.nextn.hc_head_norm.weight", 1, "F32"),
        ):
            self.assertEqual(tensor_type(name, dims), expected, name)

    def test_fused_source_expert_offsets(self):
        values = f32_to_bf16(np.random.default_rng(42).standard_normal((3, 10, 256)).astype(np.float32))
        quant = GGMLQuantizer(default_quantizer_library())
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "shard"
            path.write_bytes(b"header!!" + values.tobytes())
            info = dict(path=path, offset=8, shape=values.shape)
            for kind in ("Q8_0", "Q4_K"):
                for i in range(3):
                    for start in (0, 5):
                        packed = expert_chunk(info, i, start, 5, kind, quant)
                        self.assertEqual(packed.tobytes(), quant.encode(values[i, start:start+5], kind))
            path.write_bytes(path.read_bytes()[:-2])
            with self.assertRaisesRegex(ValueError, "Short BF16"):
                expert_chunk(info, 2, 5, 5, "Q8_0", quant)
