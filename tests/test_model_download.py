#!/usr/bin/env python3
"""Offline downloader checks with small, genuinely hashed artifact fixtures."""
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
Q2 = "DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf"
Q4 = "DeepSeek-V4.1-Flash-Q4.gguf"
MX_BASE = "DeepSeek-V4.1-Flash-1214-MXFP4-experts"
MX = MX_BASE + ".gguf"
MX_SHARDS = [f"{MX_BASE}-{i:05d}-of-00009.gguf" for i in range(1, 10)]
PART1, PART2 = Q4 + ".part1", Q4 + ".part2"
VISION = "DeepSeek-V4.1-Flash-1214-Vision.gguf"
VISION_1017 = "DeepSeek-V4.1-Flash-1017-Vision.gguf"
VISION_ORIGINAL = "DeepSeek-V4.1-Flash-Vision.gguf"
VISION_TARGETS = {
    "ds41f-vision": VISION,
    "ds41f-vision-1017": VISION_1017,
    "ds41f-vision-original": VISION_ORIGINAL,
}
QWEN_Q2 = "Qwen3.8-Flash-Next-Q2.gguf"
QWEN_Q4 = "Qwen3.8-Flash-Next-Q4.gguf"
QWEN4_35B_Q4 = "Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
QWEN4_35B_BF16 = "Qwen4-35B-A3B-BF16.gguf"
QWEN_TARGETS = {
    "qwen38-q2": QWEN_Q2,
    "qwen38-q4k": QWEN_Q4,
    "qwen4-35b-q4k": QWEN4_35B_Q4,
    "qwen4-35b-bf16": QWEN4_35B_BF16,
}
MISTRAL5_TARGETS = {
    "mistral5-nano-best": "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf",
    "mistral5-nano-balanced": "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf",
    "mistral5-nano-compact": "NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf",
    "mistral5-nano-smallest": "NemoChonk-Nano-95B-A7B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf",
    "mistral5-flash-best": "NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf",
    "mistral5-flash-balanced": "NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf",
    "mistral5-flash-smallest": "NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf",
}
ARTIFACTS = {
    MISTRAL5_TARGETS["mistral5-nano-best"]: (58510837120, "e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b"),
    MISTRAL5_TARGETS["mistral5-nano-balanced"]: (49023321472, "e935991be58f1984d767266063a83bf953249ddfc07d1a5d473ca23afb7dd42a"),
    MISTRAL5_TARGETS["mistral5-nano-compact"]: (39535805824, "24db6b0a66070b27be69cdd73a6a8604e86de53a7bc2af3f26129d45223ba2b2"),
    MISTRAL5_TARGETS["mistral5-nano-smallest"]: (36251665792, "9c5a7cecf1d1e9fa289a086d7d9408991cb4bfe457b981a2d6983582dfe2d6cb"),
    MISTRAL5_TARGETS["mistral5-flash-best"]: (243008308608, "2014790432c82d61df1ee5089be0dfc91ac8685097d6c4e8cdfa54726241b519"),
    MISTRAL5_TARGETS["mistral5-flash-balanced"]: (158274979200, "83381daff64de58265787abe2f41cb5ce6aac0e5bd5daba342931fcb008ea470"),
    MISTRAL5_TARGETS["mistral5-flash-smallest"]: (143609595264, "82751e3a9b1fb5b5f7520e633ebb6ec414adb2e40539d7017aecdfc0e2b7e5f6"),
    MX: (501609136128, "07a977bdf3306897096716567312682c7fa89a4592b65e292c78a4dce2b08a0e"),
    MX_SHARDS[0]: (49353784352, "1eefdc99f71994d1b45ac300e8e882aa026fb01bf74d0964ff4e5c0248d258e1"),
    MX_SHARDS[1]: (49412635712, "e10d4e1e250d4f23f07b4b6d36b487221fcc7409aa7d3a41b270574b305484f3"),
    MX_SHARDS[2]: (49582960352, "e29843ae187d056d4e179b0d9eb8c6dfb6a5727c3e4d7d99adb15d61a5954dd1"),
    MX_SHARDS[3]: (49418206432, "33e779414347972c43cd6cc898e3394ff983d9453ade279cd0281a4c6783a64b"),
    MX_SHARDS[4]: (49412829632, "322d2b98d3a46cf022bcff4da4e54bfec751d7ccd51e6366504020aeedacbeba"),
    MX_SHARDS[5]: (49257603776, "e9085d165311df587d975c5494cf1fd8c03259a80ffefd8b4d068babc0563f29"),
    MX_SHARDS[6]: (2406482112, "3b31c3b5537efcb02e5f54d3bd509a8adef25f2fad9e17ae6d4c57a7aca4cc06"),
    MX_SHARDS[7]: (101377628544, "e239ba18b632586f592f41509d9e0ae2714481d08b54a9192fb64857dc72f622"),
    MX_SHARDS[8]: (101380404256, "80f47e952b96c8e62f8c7baeac35f292fc1c506a4775d259c82ec2e6b43c03c5"),
    QWEN_Q2: (147207127040, "b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9"),
    QWEN_Q4: (177280286720, "680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a"),
    QWEN4_35B_Q4: (66253568128, "9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956"),
    QWEN4_35B_BF16: (113716312192, "deff0ff86733e9eb9e30b289eb2a499733318d1aed88dd5a696f495584d7ded6"),
    Q2: (365713686528, "72090daaef7e4337a7a2800cb9cc5a4293feadac97215a7bae8746ee4bc474c9"),
    Q4: (518596067328, "a5e2e2c3ada4b2e98d9f9e4b50f6d9c2a12c2c96f5da165c07e13aff9264984e"),
    PART1: (480000000000, "6442b1f9224079662c02003c0ef9ef6be6e2aff509510f681dab9e6cc41df246"),
    PART2: (38596067328, "7c3e10646c918eeaffbc39305a75ec96117450262c61454ff194cef00d7617f0"),
    VISION: (970555552, "3e31d657b6c4a45ecabc46a836abaaa32b8ef0700e6d467f3f5de04ffe968ee8"),
    VISION_1017: (970555552, "861f1097e8686111fa23dc4a6bf139fd0c4cc114db2f1b4090a267f7683c0dbf"),
    VISION_ORIGINAL: (970555552, "cc283f032b3e8b8d78aeb5fccaa14e97b859b0c53aae3cd6bffa690ddf0e9e15"),
}


def gguf_string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def mx_fixtures():
    """Independent GGUF writer: small mixed-type tensors, nontrivial padding."""
    def kv(key, kind, value):
        return gguf_string(key) + struct.pack("<I", kind) + value

    def metadata(alignment):
        return [kv("general.architecture", 8, gguf_string("deepseek41")),
                kv("general.alignment", 4, struct.pack("<I", alignment)),
                kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) +
                   gguf_string("hello") + gguf_string("world"))]

    def write(kvs, tensors, alignment):
        header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
        data = b""
        for name, shape, kind, payload in tensors:
            header += gguf_string(name) + struct.pack("<I", len(shape))
            header += struct.pack("<" + "Q" * len(shape), *shape)
            header += struct.pack("<IQ", kind, len(data))
            data += payload + bytes(-len(payload) % alignment)
        return header + bytes(-len(header) % alignment) + data

    specs = [(0, [3], 12), (1, [5], 10), (8, [32, 3], 102), (39, [32, 2], 34),
             (24, [7], 7), (0, [9], 36), (1, [4], 8), (24, [264, 2], 528),
             (24, [264, 3], 792)]
    tensors = [(f"tensor.{i}.weight", shape, kind, bytes([i + 1]) * size)
               for i, (kind, shape, size) in enumerate(specs)]
    result = {MX: write(metadata(16384), tensors, 16384)}
    for i, name in enumerate(MX_SHARDS):
        kvs = metadata(32) if i == 0 else []
        kvs += [kv("split.no", 2, struct.pack("<H", i)),
                kv("split.tensors.count", 5, struct.pack("<i", len(tensors))),
                kv("split.count", 2, struct.pack("<H", len(MX_SHARDS)))]
        result[name] = write(kvs, [tensors[i]], 32)
    return result


MX_PAYLOADS = mx_fixtures()
QWEN_TEXT = {
    QWEN4_35B_Q4: (65350746112, "53075caab1fd45822600dddcfe3ffcf9ba4de7b10ebcafacf9b69a1e47bb64b3"),
    QWEN4_35B_BF16: (112813490176, "7a56f6d18788f3a02e300ad8ab256e0f3823c139ce8b9acffb407cfdef0fcac7"),
}
ENCODER = b"GGUF vision encoder"


def payload(name):
    if name in QWEN_TEXT:
        return name.encode() + ENCODER
    if name in MX_PAYLOADS:
        return MX_PAYLOADS[name]
    if name == Q4:
        return payload(PART1) + payload(PART2)
    return (name + "\n").encode()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / "source tree"
        self.root.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.out = self.root / "gguf files"
        self.script = self.root / "download_model.sh"
        text = (ROOT / "download_model.sh").read_text()
        for name, (size, sha) in ARTIFACTS.items():
            data = payload(name)
            # The three vision files have the same size but different contents.
            identity = f"expected_bytes={size}\n            expected_sha={sha}"
            fixture = f"expected_bytes={len(data)}\n            expected_sha={hashlib.sha256(data).hexdigest()}"
            self.assertIn(identity, text)
            text = text.replace(identity, fixture)
        for name, (size, sha) in QWEN_TEXT.items():
            self.assertIn("text_bytes=" + str(size), text)
            self.assertIn("text_sha=" + sha, text)
            text = text.replace("text_bytes=" + str(size), "text_bytes=" + str(len(name)))
            text = text.replace("text_sha=" + sha, "text_sha=" + hashlib.sha256(name.encode()).hexdigest())
        self.script.write_text(text)
        (self.root / "gguf-tools").mkdir()
        shutil.copy2(ROOT / "gguf-tools/merge_deepseek41_shards.py",
                     self.root / "gguf-tools/merge_deepseek41_shards.py")
        hf = self.bin / "hf"
        hf.write_text("""#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args = sys.argv[1:]
assert args[0] == 'download'
if args[2].startswith('Qwen4-'):
    assert args[1] == 'antirez/qwen4-35b-a3b-gguf'
elif args[2].startswith('NemoChonk-Nano-'):
    assert args[1] == 'antirez/mistral-5-nano-gguf'
elif args[2].startswith('NemoChonk-Flash-'):
    assert args[1] == 'antirez/mistral-5-flash-gguf'
elif args[2].startswith('Qwen3.8-'):
    assert args[1] == 'antirez/qwen3.8-flash-next-gguf'
else:
    assert args[1] == 'antirez/deepseek-v4.1-flash-gguf'
if os.environ.get('FAIL_DOWNLOAD') or os.environ.get('FAIL_FILE') == args[2]:
    sys.exit(7)
out = Path(args[args.index('--local-dir') + 1])
out.mkdir(parents=True, exist_ok=True)
payloads = PAYLOADS
(out / args[2]).write_bytes(payloads[args[2]])
""".replace("PAYLOADS", repr({name: payload(name) for name in ARTIFACTS})))
        hf.chmod(0o755)
        curl = self.bin / "curl"
        curl.write_text("""#!/usr/bin/env python3
import os
import sys
args = sys.argv[1:]
base = 'https://huggingface.co/antirez/qwen4-35b-a3b-gguf/resolve/main/'
assert args[-1].startswith(base)
length = len(args[-1][len(base):])
encoder = ENCODER
assert args[args.index('--range') + 1] == f'{length}-{length + len(encoder) - 1}'
assert args[args.index('--max-filesize') + 1] == str(len(encoder))
if os.environ.get('TEST_AUTH'):
    assert 'test-token' not in repr(args) and '-H' in args and '@-' in args
    assert sys.stdin.read().strip() == 'Authorization: Bearer test-token'
if os.environ.get('FAIL_DOWNLOAD'):
    sys.exit(22)
sys.stdout.buffer.write(b'x' * len(encoder) if os.environ.get('BAD_RANGE') else encoder)
""".replace("ENCODER", repr(ENCODER)))
        curl.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.root / "home"), HF_TOKEN="",
                        PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        DS4_GGUF_DIR=str(self.out))

    def run_download(self, target, ok=True):
        result = subprocess.run(["sh", str(self.script), target], env=self.env,
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_quants_vision_and_existing(self):
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-q2"))
        link = self.root / "ds4flash.gguf"
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertIn("Already downloaded", self.run_download("ds41f-q2"))
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-q4"))
        self.assertEqual(link.resolve(), self.out / Q4)
        self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))
        for name in (PART1, PART2, Q4 + ".assembling"):
            self.assertFalse((self.out / name).exists())
        self.assertIn("Already downloaded", self.run_download("ds41f-q4"))
        for target, name in VISION_TARGETS.items():
            with self.subTest(target=target):
                self.assertIn("Verifying SHA-256", self.run_download(target))
                self.assertEqual((self.out / name).read_bytes(), payload(name))
                self.assertEqual(link.resolve(), self.out / Q4)

    def test_truncated_and_corrupt_artifacts(self):
        self.out.mkdir()
        for target, name in (("ds41f-q2", Q2), ("ds41f-q4", Q4), ("ds41f-mxfp4", MX),
                             *VISION_TARGETS.items(), *QWEN_TARGETS.items(), *MISTRAL5_TARGETS.items()):
            with self.subTest(target=target):
                path = self.out / name
                path.write_bytes(b"short")
                self.assertIn("Incorrect file size", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())
                path.write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_mistral5_guide_and_downloads(self):
        guide = self.run_download("mistral5")
        self.assertIn(guide.strip(), self.run_download("--help"))
        self.assertIn("64 GB", guide)
        self.assertIn("--ssd-streaming", guide)
        self.assertIn("Unknown model", self.run_download("mistral5-flash-compact", ok=False))
        self.assertFalse(self.out.exists())
        link = self.root / "ds4flash.gguf"
        for target, name in MISTRAL5_TARGETS.items():
            with self.subTest(target=target):
                size, _ = ARTIFACTS[name]
                self.assertIn("./download_model.sh " + target, guide)
                self.assertIn(f"{size / (1 << 30):.2f} GiB", guide)
                text = self.run_download(target)
                advice, download = text.split("Downloading ", 1)
                self.assertIn(advice.strip(), guide)
                self.assertIn(target, advice)
                self.assertIn("Verifying SHA-256", download)
                self.assertIn("--ssd-streaming" if "-flash-" in target else "--mtp", download)
                self.assertEqual(link.resolve(), self.out / name)
                self.assertEqual(link.read_bytes(), payload(name))
                self.assertIn("Already downloaded", self.run_download(target))
        self.assertEqual({p.name for p in self.out.iterdir()}, set(MISTRAL5_TARGETS.values()))

    def test_qwen_is_one_verified_file(self):
        help_text = self.run_download("--help")
        for target, name in QWEN_TARGETS.items():
            self.assertIn("./download_model.sh " + target, help_text)
            self.assertIn("Verifying SHA-256", self.run_download(target))
            self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / name)
            self.assertEqual((self.out / name).read_bytes(), payload(name))
        self.assertEqual({p.name for p in self.out.iterdir()}, set(QWEN_TARGETS.values()))
        self.assertIn("Already downloaded", self.run_download("qwen38-iq2"))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / QWEN_Q2)
        self.assertNotIn("--ple", help_text)

    def test_qwen4_upgrade_only_fetches_encoder(self):
        self.out.mkdir()
        for target, name in QWEN_TARGETS.items():
            if name not in QWEN_TEXT:
                continue
            model = self.out / name
            for existing in (b"", ENCODER[:7]):
                model.write_bytes(name.encode() + existing)
                self.assertIn("Updated Qwen4", self.run_download(target))
                self.assertEqual(model.read_bytes(), payload(name))
                self.assertEqual((self.root / "ds4flash.gguf").resolve(), model)
                self.assertIn("Already downloaded", self.run_download(target))

    def test_qwen4_upgrade_keeps_shared_files_intact(self):
        self.out.mkdir()
        name = QWEN4_35B_Q4
        path, other = self.out / name, self.out / "shared"
        other.write_bytes(name.encode())
        for link in (os.link, os.symlink):
            link(other, path)
            self.assertIn("linked model", self.run_download("qwen4-35b-q4k", ok=False))
            self.assertTrue(path.samefile(other))
            self.assertEqual(other.read_bytes(), name.encode())
            path.unlink()
        shutil.copyfile(other, path)
        self.env.update(TEST_AUTH="1", HF_TOKEN="test-token")
        self.assertIn("Updated Qwen4", self.run_download("qwen4-35b-q4k"))
        self.assertEqual(path.read_bytes(), payload(name))
        self.assertEqual(other.read_bytes(), name.encode())

    def test_qwen4_upgrade_preserves_model_on_failure(self):
        self.run_download("ds41f-q2")
        name = QWEN4_35B_Q4
        path = self.out / name
        for data, error in [(name.encode(), "FAIL_DOWNLOAD"), (name.encode(), "BAD_RANGE"),
                            (b"x" * len(name), None), (name.encode() + b"bad", None)]:
            with self.subTest(data=data, error=error):
                path.write_bytes(data)
                if error:
                    self.env[error] = "1"
                self.run_download("qwen4-35b-q4k", ok=False)
                self.env.pop(error, None)
                self.assertEqual(path.read_bytes(), data)
                self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)

    def test_failure_does_not_replace_link(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_DOWNLOAD"] = "1"
        self.run_download("ds41f-q4", ok=False)
        self.run_download("ds41f-vision", ok=False)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)

    def test_partial_requires_explicit_cleanup(self):
        self.out.mkdir()
        (self.out / (Q2 + ".part")).write_bytes(b"partial")
        self.assertIn("cannot resume", self.run_download("ds41f-q2", ok=False))
        self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_q4_resumes_interrupted_assembly(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_DOWNLOAD"] = "1"
        pending = self.out / (Q4 + ".assembling")
        for tail in (b"", payload(PART2)[:7], payload(PART2)):
            with self.subTest(tail=len(tail)):
                pending.write_bytes(payload(PART1) + tail)
                (self.out / PART2).write_bytes(payload(PART2))
                self.run_download("ds41f-q4")
                self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))
                self.assertFalse(pending.exists())
                self.assertFalse((self.out / PART2).exists())
                (self.out / Q4).unlink()

    def test_q4_rejects_corrupt_parts_and_assembly(self):
        self.run_download("ds41f-q2")
        link = self.root / "ds4flash.gguf"
        for name in (PART1, PART2):
            with self.subTest(part=name):
                for other in (PART1, PART2):
                    (self.out / other).write_bytes(payload(other))
                (self.out / name).write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download("ds41f-q4", ok=False))
                self.assertEqual(link.resolve(), self.out / Q2)
                self.assertFalse((self.out / Q4).exists())
        (self.out / PART1).unlink()
        (self.out / PART2).write_bytes(payload(PART2))
        pending = self.out / (Q4 + ".assembling")
        pending.write_bytes(b"x" * len(payload(PART1)))
        self.env["FAIL_DOWNLOAD"] = "1"
        self.assertIn("Checksum mismatch", self.run_download("ds41f-q4", ok=False))
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertFalse((self.out / Q4).exists())
        self.assertTrue(pending.exists())

    def test_q4_no_space_preserves_resumable_parts(self):
        self.run_download("ds41f-q2")
        for name in (PART1, PART2):
            (self.out / name).write_bytes(payload(name))
        (self.bin / "sitecustomize.py").write_text(
            "import shutil\nfrom collections import namedtuple\n"
            "shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')(1, 1, 0)\n")
        self.env["PYTHONPATH"] = str(self.bin)
        self.assertIn("Not enough disk space", self.run_download("ds41f-q4", ok=False))
        self.assertEqual((self.out / (Q4 + ".assembling")).read_bytes(), payload(PART1))
        self.assertEqual((self.out / PART2).read_bytes(), payload(PART2))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)
        del self.env["PYTHONPATH"]
        self.env["FAIL_DOWNLOAD"] = "1"
        self.run_download("ds41f-q4")
        self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))

    def test_help_and_invalid_target(self):
        help_text = self.run_download("--help")
        self.assertIn("ds41f-q2", help_text)
        self.assertIn("ds41f-q4", help_text)
        self.assertIn("ds41f-mxfp4", help_text)
        for target in VISION_TARGETS:
            self.assertIn(target, help_text)
        self.assertIn("Unknown model", self.run_download("nonexistent", ok=False))
        self.assertFalse(self.out.exists())

    def test_mxfp4_merges_and_verifies_all_shards(self):
        text = self.run_download("ds41f-mxfp4")
        self.assertEqual(text.count("Verifying SHA-256"), 10)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / MX)
        self.assertEqual((self.out / MX).read_bytes(), payload(MX))
        for name in MX_SHARDS:
            self.assertEqual((self.out / name).read_bytes(), payload(name))
        self.assertFalse((self.out / (MX + ".assembling")).exists())
        self.env["FAIL_DOWNLOAD"] = "1"
        self.assertIn("Already downloaded", self.run_download("ds41f-mxfp4"))

    def test_mxfp4_resumes_download_without_changing_default(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_FILE"] = MX_SHARDS[4]
        self.run_download("ds41f-mxfp4", ok=False)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)
        self.assertFalse((self.out / MX).exists())
        for name in MX_SHARDS[:4]:
            self.assertEqual((self.out / name).read_bytes(), payload(name))
        del self.env["FAIL_FILE"]
        self.assertEqual(self.run_download("ds41f-mxfp4").count("Already downloaded"), 4)
        self.assertEqual((self.out / MX).read_bytes(), payload(MX))

    def test_mxfp4_rejects_corrupt_shard_and_keeps_default(self):
        self.run_download("ds41f-q2")
        for data, error in [(b"short", "Incorrect file size"),
                            (b"x" * len(payload(MX_SHARDS[4])), "Checksum mismatch")]:
            (self.out / MX_SHARDS[4]).write_bytes(data)
            self.assertIn(error, self.run_download("ds41f-mxfp4", ok=False))
            self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)
            self.assertFalse((self.out / MX).exists())
            self.assertEqual((self.out / MX_SHARDS[4]).read_bytes(), data)

    def test_mxfp4_resumes_merge_and_rejects_corrupt_prefix(self):
        self.run_download("ds41f-q2")
        for name in MX_SHARDS:
            (self.out / name).write_bytes(payload(name))
        self.env["FAIL_DOWNLOAD"] = "1"
        pending = self.out / (MX + ".assembling")
        pending.write_bytes(b"wrong prefix")
        self.assertIn("Partial assembly differs", self.run_download("ds41f-mxfp4", ok=False))
        self.assertEqual(pending.read_bytes(), b"wrong prefix")
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)
        for boundary in [0, 17, 16390, len(payload(MX)) - 5, len(payload(MX))]:
            with self.subTest(boundary=boundary):
                pending.write_bytes(payload(MX)[:boundary])
                self.run_download("ds41f-mxfp4")
                self.assertEqual((self.out / MX).read_bytes(), payload(MX))
                self.assertFalse(pending.exists())
                (self.out / MX).unlink()

    def test_mxfp4_checks_space_before_downloading(self):
        self.run_download("ds41f-q2")
        (self.bin / "sitecustomize.py").write_text(
            "import shutil\nfrom collections import namedtuple\n"
            "shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')(1, 1, 0)\n")
        self.env["PYTHONPATH"] = str(self.bin)
        text = self.run_download("ds41f-mxfp4", ok=False)
        self.assertIn("Not enough disk space", text)
        self.assertNotIn("Downloading", text)
        self.assertFalse(any((self.out / n).exists() for n in MX_SHARDS))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)

    def test_mxfp4_rejects_bad_final_checksum(self):
        self.run_download("ds41f-q2")
        self.script.write_text(self.script.read_text().replace(
            hashlib.sha256(payload(MX)).hexdigest(), "0" * 64))
        self.assertIn("Checksum mismatch", self.run_download("ds41f-mxfp4", ok=False))
        self.assertFalse((self.out / MX).exists())
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)
        self.assertTrue((self.out / (MX + ".assembling")).exists())
        for name in MX_SHARDS:
            self.assertEqual((self.out / name).read_bytes(), payload(name))

    def test_mxfp4_merge_rejects_missing_or_reordered_shards(self):
        self.out.mkdir()
        for name in MX_SHARDS:
            (self.out / name).write_bytes(payload(name))
        for names in [MX_SHARDS[:-1], list(reversed(MX_SHARDS))]:
            result = subprocess.run([
                "python3", str(self.root / "gguf-tools/merge_deepseek41_shards.py"),
                "--output", str(self.out / MX), "--expected-bytes", str(len(payload(MX))),
                "--sha256", hashlib.sha256(payload(MX)).hexdigest(),
                *[str(self.out / name) for name in names]],
                env=self.env, text=True, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Incorrect shard order/count", result.stderr)
            self.assertFalse((self.out / MX).exists())
            self.assertFalse((self.out / (MX + ".assembling")).exists())


if __name__ == "__main__":
    unittest.main()
