"""Compare streamed CUDA logits on a fixed continuation of a real GGUF."""
from array import array
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check(model, prompt, flash=False):
    # A tight VRAM pool forces reuse even on a short continuation.
    start, steps = 8, 24
    base = {k: v for k, v in os.environ.items()
            if not k.startswith("DS4_SSD_RAM_")}
    # Automatic Q8 expansion depends on free VRAM and can change the
    # arithmetic between runs, even with an identical expert budget.
    base.update(DS4_CUDA_NO_Q8_F16_CACHE="1", DS4_CUDA_NO_Q8_F32_CACHE="1")
    tokens = subprocess.check_output(
        [ROOT / "ds4", "-m", model, "--raw", "--dump-tokens", "--prompt-file", prompt],
        env=base, text=True)
    targets = json.loads(tokens.splitlines()[0])[start:start + steps]
    assert len(targets) == steps, "prompt needs at least 32 tokens"
    reference = None
    for mode in ("off", "all", "decode", "second"):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            env = dict(base, DS4_SSD_RAM_CACHE_GB="0" if mode == "off" else "12",
                       DS4_SSD_RAM_CACHE_MODE="all" if mode == "off" else mode,
                       DS4_SSD_RAM_PROFILE="1", DS4_BENCH_DECODE_LOGITS_HASH="1",
                       DS4_BENCH_DECODE_LOGITS_DUMP=str(out / "decode.f32"))
            if mode == "off":
                # Keep the reference independent of any requested reader.
                env["DS4_SSD_URING"] = "0"
            cmd = [ROOT / "ds4-bench", "-m", model, "--cuda", "--ssd-streaming",
                   "--ssd-streaming-cache-experts", "128" if flash else "512",
                   "--ctx-alloc", "64" if flash else "512", "--prefill-chunk", "64", "--ctx-start", str(start),
                   "--ctx-max", str(start), "--gen-tokens", str(steps), "--teacher-forced-decode",
                   "--prompt-file", prompt, "--dump-frontier-logits-dir", out]
            if not flash:
                cmd.append("--ssd-streaming-cold")
            p = subprocess.run(cmd, env=env, text=True, stderr=subprocess.PIPE)
            assert p.returncode == 0, p.stderr
            reuse = ""
            if mode == "off":
                assert "ram_hits=" not in p.stderr, p.stderr
            else:
                if flash:
                    assert "Mistral 5 Flash RAM cache:" in p.stderr, p.stderr
                if int(env.get("DS4_SSD_URING", "0")) and "Mistral 5" in p.stderr:
                    assert re.search(r"io_uring groups=\d+ reads=[1-9]\d* .* retries=0", p.stderr), p.stderr
                if mode == "second" and int(env.get("DS4_CUDA_SSD_RAM_PIN_MB", "0")):
                    assert re.search(r"ram_direct_bytes=[1-9]", p.stderr), p.stderr
                stats = {k: int(v) for k, v in re.findall(
                    r"(ram_hits|ram_misses|prefill_fills|decode_fills)=(\d+)", p.stderr)}
                assert len(stats) == 4, p.stderr
                assert stats["ram_hits"] > 0 and stats["decode_fills"] > 0, stats
                if mode == "second":
                    assert "fill=second" in p.stderr, p.stderr
                    assert stats["prefill_fills"] + stats["decode_fills"] < stats["ram_misses"], stats
                else:
                    assert (stats["prefill_fills"] == 0) == (mode == "decode"), stats
                lookups = stats["ram_hits"] + stats["ram_misses"]
                reuse = f"  RAM hits {stats['ram_hits']}/{lookups}"
            first = json.loads((out / f"frontier_{start:06d}.logits.json").read_text())
            logits = array("f", first["logits"])
            logits.frombytes((out / "decode.f32").read_bytes())
            width = first["vocab"]
            assert len(logits) == (steps + 1) * width and all(map(math.isfinite, logits))
            raw = logits.tobytes()
            if reference is None:
                reference = raw
            assert raw == reference, f"{mode} changed the logits"

            # The last prompt row predicts the first forced token. The last
            # decode row is compared above but has no corresponding target.
            loss = 0.0
            for i, token in enumerate(targets):
                row = logits[i * width:(i + 1) * width]
                peak = max(row)
                loss += peak + math.log(math.fsum(math.exp(v - peak) for v in row)) - row[token]
            print(f"[PASS] {mode}  {len(logits)} logits  mean NLL {loss / steps:.9f}{reuse}", flush=True)


if __name__ == "__main__":
    flash = len(sys.argv) == 4 and sys.argv[3] == "--flash"
    if not flash and len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} MODEL.gguf PROMPT.txt [--flash]")
    check(sys.argv[1], sys.argv[2], flash)
