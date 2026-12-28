"""Live test of V4.1 prompt capture, FFN steering, reply injection and fade."""

import argparse
import array
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    command = [str(root / "ds4"), "-m", str(args.model.resolve()),
               "--ssd-streaming", "--ctx", "2048", "--temp", "0", "--nothink"]
    prompt = ["-p", "Explain the seasons to a student in one paragraph."]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        def run(extra, *, capture=False, error=None):
            env = os.environ.copy()
            if capture:
                env.update(DS4_METAL_GRAPH_DUMP_PREFIX=str(work / "dump"),
                           DS4_METAL_GRAPH_DUMP_NAME="ffn_out",
                           DS4_ROCM_GRAPH_DUMP_NONINVASIVE="1")
            p = subprocess.run(command + extra, cwd=root, env=env, capture_output=True,
                               text=True, timeout=300)
            if error is not None:
                assert p.returncode and error in p.stderr, p.stderr
            else:
                assert p.returncode == 0, p.stderr
            return p.stdout

        def scores(extra, capture=False):
            path = work / "scores.json"
            run(prompt + extra + ["-n", "4", "--dump-logprobs", str(path)], capture=capture)
            return json.loads(path.read_text())["steps"]

        # Build a test direction from the prompt itself, independent of any
        # trained artifact. A single active layer also exercises the zero rows.
        baseline = scores([], capture=True)
        directions = array.array("f", [0.0]) * (40 * 5120)
        for layer in range(40):
            row = array.array("f")
            row.frombytes((work / f"dump_ffn_out-{layer}_pos0.bin").read_bytes())
            assert len(row) == 5120 and all(map(math.isfinite, row))
            norm = math.sqrt(sum(x * x for x in row))
            assert norm > 0
            if layer == 25:
                directions[25*5120:26*5120] = array.array("f", (x/norm for x in row))
        path = work / "direction.f32"
        path.write_bytes(directions.tobytes())
        vector = ["--dir-steering-file", str(path)]
        assert scores(vector + ["--dir-steering-ffn", "0"]) == baseline
        constant = scores(vector)
        faded = scores(vector + ["--dir-steering-fade", "1"])
        assert constant[0] != baseline[0] and faded[0] == constant[0]
        assert len(faded) > 1 and faded[1] != constant[1]
        prefix = work / "turns"
        prefix.write_text("USER: What is 2 + 2?\nASSISTANT: Four.\n")
        opening = "The seasons change because"
        text = run(prompt + vector + ["--dir-steering-fade", "2", "--prefix-file",
                    str(prefix), "--inject", opening, "-n", "3"])
        assert text.startswith(opening) and text.count(opening) == 1, text
        run(prompt + vector + ["--dir-steering-attn", "1"], error="FFN steering")
        path.write_bytes(directions.tobytes()[:-4])
        run(prompt + vector, error="expected 819200 bytes")
        print("V4.1 steering and assistant prefix checks passed")


if __name__ == "__main__":
    main()
