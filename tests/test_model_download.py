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
Q2 = "DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf"
Q4 = "DeepSeek-V4.1-Flash-Q4.gguf"
MX_BASE = "DeepSeek-V4.1-Flash-1017-MXFP4-experts"
MX = MX_BASE + ".gguf"
MX_SHARDS = [f"{MX_BASE}-{i:05d}-of-00009.gguf" for i in range(1, 10)]
PART1, PART2 = Q4 + ".part1", Q4 + ".part2"
VISION = "DeepSeek-V4.1-Flash-Vision.gguf"
QWEN_Q2 = "Qwen3.8-Flash-Next-Q2.gguf"
QWEN_Q4 = "Qwen3.8-Flash-Next-Q4.gguf"
QWEN4_Q8 = "Qwen4-35B-A3B-DS4-Q8_0.gguf"
QWEN4_VISION = "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
ARTIFACTS = {
    MX: (501609136128, "79608a69cd5bb919d8140c37105edc3a33419692d4e6caf4e68c901e4b359141"),
    MX_SHARDS[0]: (49353784544, "636918b09de6253bf41af29f06aac3ceeda220e46379d8a2058ef92c4e433ed8"),
    MX_SHARDS[1]: (49412635712, "b26d3fc1e6ae1be6c52665542f3c1fee6a33791478f26e6cd90b5a75940a9f96"),
    MX_SHARDS[2]: (49582960352, "20c7fe7adb0578336d8a5e5f9eed521aeb88e8c119ba46e0916cdaab28931c80"),
    MX_SHARDS[3]: (49418206432, "67592ba15870c4292a615666adcc2736b53cc345b2cccb1c36710a0a6caf15b4"),
    MX_SHARDS[4]: (49412829632, "ecd04e0aa71bfab8cfe79ea7fef7f35b6be0b6772455139e2081d6ce1dcc18ed"),
    MX_SHARDS[5]: (49257603776, "88214e0cc80fbae578b80c114527e6ce725199684e0b6849475c7d00b3d0f54c"),
    MX_SHARDS[6]: (2406482112, "38939faf3e4258f3ae333f0fa1954ce89515b75ceee90d37bf4ebe5fafe285e6"),
    MX_SHARDS[7]: (101377628544, "a9d1634da2ac57459a64b10b69ddedfadda7dcde0e71ca6e55bea7c293c4a9f0"),
    MX_SHARDS[8]: (101380404256, "b9832b355288c005da6ef444d02424464dd27f6ebdefeadbec2244264eb65285"),
    QWEN_Q2: (147207127040, "b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9"),
    QWEN_Q4: (177280286720, "680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a"),
    QWEN4_Q8: (79604940800, "283a93b9dd75de7b4a9343ebae14d603a6f055a7a4223797868731e782f0998c"),
    QWEN4_VISION: (614194208, "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491"),
    Q2: (365713686528, "5296e85ff64b42ecb62c8d0c0c54e1caa07e3df8e93112f2365ebbaed62ce93a"),
    Q4: (518596067328, "a5e2e2c3ada4b2e98d9f9e4b50f6d9c2a12c2c96f5da165c07e13aff9264984e"),
    PART1: (480000000000, "6442b1f9224079662c02003c0ef9ef6be6e2aff509510f681dab9e6cc41df246"),
    PART2: (38596067328, "7c3e10646c918eeaffbc39305a75ec96117450262c61454ff194cef00d7617f0"),
    VISION: (970555552, "cc283f032b3e8b8d78aeb5fccaa14e97b859b0c53aae3cd6bffa690ddf0e9e15"),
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


def payload(name):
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
            self.assertIn("expected_bytes=" + str(size), text)
            self.assertIn("expected_sha=" + sha, text)
            text = text.replace("expected_bytes=" + str(size), "expected_bytes=" + str(len(data)))
            text = text.replace("expected_sha=" + sha, "expected_sha=" + hashlib.sha256(data).hexdigest())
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
    assert args[1] == 'm3ftwz/Qwen4-35B-A3B-DS4-Q8'
    assert args[args.index('--revision') + 1] == '86120d47e4abe4ecc5e77645d149bd9d5bef2090'
elif args[2].startswith('mmproj-Qwen4-'):
    assert args[1] == 'ggml-org/Qwen4-35B-A3B-GGUF'
    assert args[args.index('--revision') + 1] == 'f9625e28250debafa952b44b4332645b9257e7c1'
else:
    assert args[1] == ('antirez/qwen3.8-flash-next-gguf' if args[2].startswith('Qwen3.8')
                       else 'antirez/deepseek-v4.1-flash-gguf')
    assert '--revision' not in args
if os.environ.get('FAIL_DOWNLOAD') or os.environ.get('FAIL_FILE') == args[2]:
    sys.exit(7)
out = Path(args[args.index('--local-dir') + 1])
out.mkdir(parents=True, exist_ok=True)
payloads = PAYLOADS
(out / args[2]).write_bytes(payloads[args[2]])
""".replace("PAYLOADS", repr({name: payload(name) for name in ARTIFACTS})))
        hf.chmod(0o755)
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
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-vision"))
        self.assertEqual(link.resolve(), self.out / Q4)

    def test_truncated_and_corrupt_artifacts(self):
        self.out.mkdir()
        for target, name in (("ds41f-q2", Q2), ("ds41f-q4", Q4), ("ds41f-mxfp4", MX), ("ds41f-vision", VISION),
                             ("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4),
                             ("qwen4-35b-q8", QWEN4_Q8), ("qwen4-35b-vision", QWEN4_VISION)):
            with self.subTest(target=target):
                path = self.out / name
                path.write_bytes(b"short")
                self.assertIn("Incorrect file size", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())
                path.write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_qwen_is_one_verified_file(self):
        for target, name in (("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4)):
            self.assertIn("Verifying SHA-256", self.run_download(target))
            self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / name)
            self.assertEqual((self.out / name).read_bytes(), payload(name))
        self.assertEqual({p.name for p in self.out.iterdir()}, {QWEN_Q2, QWEN_Q4})
        self.assertIn("Already downloaded", self.run_download("qwen38-iq2"))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / QWEN_Q2)
        self.assertNotIn("--ple", self.run_download("--help"))

    def test_qwen4_model_and_optional_vision(self):
        link = self.root / "ds4flash.gguf"
        self.assertIn("Verifying SHA-256", self.run_download("qwen4-35b-q8"))
        self.assertEqual(link.resolve(), self.out / QWEN4_Q8)
        self.assertEqual({p.name for p in self.out.iterdir()}, {QWEN4_Q8})
        self.assertIn("Verifying SHA-256", self.run_download("qwen4-35b-vision"))
        self.assertEqual((self.out / QWEN4_VISION).read_bytes(), payload(QWEN4_VISION))
        self.assertEqual(link.resolve(), self.out / QWEN4_Q8)
        self.env["FAIL_DOWNLOAD"] = "1"
        for target in ("qwen4-35b-q8", "qwen4-35b-vision"):
            self.assertIn("Already downloaded", self.run_download(target))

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
        self.assertIn("ds41f-vision", help_text)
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
