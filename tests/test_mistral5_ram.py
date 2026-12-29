"""Opt-in CUDA regression with a real Nano Balanced GGUF."""
import filecmp
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check(model, tmp):
    # Repeat a short turn with a small GPU pool to force evictions and
    # re-reads. End both schedules with a single-token prompt chunk.
    ids = [1, 3, 83906, 67951, 1320, 44580, 1046, 4] * 4 + [1]
    exe = Path(__file__).resolve().parents[1] / "ds4"
    cmd = [exe, "--cuda", "-m", model, "--ssd-streaming",
           "--ssd-streaming-cache-experts", "512", "--first-token-test", "-p", "Hi"]
    base = {k: v for k, v in os.environ.items() if not k.startswith("DS4_SSD_RAM_")}
    for chunk in (1, 16):
        baseline = tmp / f"chunk-{chunk}-0.f32"
        for case, size, mode in (("0", 0, "all"), ("8", 8, "all"),
                                 ("12", 12, "all"), ("decode", 8, "decode")):
            out = tmp / f"chunk-{chunk}-{case}.f32"
            env = dict(base, DS4_M5_PROFILE="1", DS4_SSD_RAM_CACHE_GB=str(size),
                       DS4_SSD_RAM_CACHE_MODE=mode, DS4_M5_FT_TOKENS=",".join(map(str, ids)),
                       DS4_M5_FT_CHUNK=str(chunk), DS4_M5_FT_OUT=str(out))
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
            assert out.stat().st_size == len(ids) * 262144 * 4
            if case in ("8", "12"):
                assert re.search(r"ram_hits=[1-9]\d* ram_misses=[1-9]", p.stderr), p.stderr
            elif mode == "decode":
                # Even a one-token prefill is still part of the prompt.
                assert "prefill_fills=0 decode_fills=0" in p.stderr, p.stderr
            else:
                assert "ram_hits=" not in p.stderr, p.stderr
            assert filecmp.cmp(baseline, out, shallow=False), (chunk, case)
        print(f"[PASS] Nano Balanced RAM cache, chunk {chunk}, 0/8/12 GiB")


def check_mtp(exe, model):
    # A two-row verification is generation even if the single-token
    # evaluator is never called. Keep the prompt and the GPU pool fixed.
    cmd = [exe, "--cuda", "-m", model, "--ssd-streaming",
           "--ssd-streaming-cache-experts", "512", "--ctx", "512",
           "--mtp", "--mtp-timing", "--raw", "-p", "One, two, three,", "--seed", "42"]
    env = dict(os.environ, DS4_SSD_RAM_CACHE_MODE="decode", DS4_SSD_RAM_PROFILE="1")

    def run(n, temp, budget):
        p = subprocess.run(cmd + ["-n", str(n), "--temp", temp],
                           env=dict(env, DS4_SSD_RAM_CACHE_GB=budget), capture_output=True)
        err = p.stderr.decode()
        assert p.returncode == 0, err
        if n > 1:
            assert re.search(r"MTP stats: cycles=[1-9]", err), err
        if budget == "0":
            return p.stdout, None
        stats = {k: int(v) for k, v in re.findall(
            r"(ram_misses|prefill_fills|decode_fills)=(\d+)", err)}
        assert stats["prefill_fills"] == 0, err
        # With room for a full layer, every decode miss reserves a slot.
        return p.stdout, stats["ram_misses"] - stats["decode_fills"]

    _, prompt_misses = run(1, "0", "8")
    for temp in ("0", "0.5"):
        expected, _ = run(8, temp, "0")
        actual, misses = run(8, temp, "8")
        assert actual == expected
        assert misses == prompt_misses, (temp, misses, prompt_misses)
        print(f"[PASS] Nano Balanced decode-only MTP, temp {temp}, {misses} prompt misses")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} NANO_BALANCED.gguf")
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1], Path(tmp))
    check_mtp(Path(__file__).resolve().parents[1] / "ds4", sys.argv[1])
