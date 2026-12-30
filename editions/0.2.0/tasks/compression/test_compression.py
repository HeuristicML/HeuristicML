"""Run offline with python -m unittest discover -s tasks/compression."""
import hashlib
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import unittest

TASK = Path(__file__).resolve().parent
judge = runpy.run_path(str(TASK / "score.py"))
data = runpy.run_path(str(TASK / "prepare.py"))


class CompressionChecks(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.pred = self.root / "pred"
        self.pred.mkdir()
        self.solution = self.root / "solution"
        self.solution.mkdir()
        (self.solution / "encode.sh").write_bytes(b"code")
        (self.solution / "dir").mkdir()
        (self.solution / "dir" / "decode.sh").write_bytes(b"decode")
        self.archive = self.pred / "archive"
        self.restored = self.pred / "restored"
        self.original = self.root / "input"
        self.original.write_bytes(b"\x00\xffA\r\nB\n!")
        self.restored.write_bytes(self.original.read_bytes())
        self.archive.write_bytes(b"abc")
        self.size = self.original.stat().st_size
        self.digest = hashlib.sha256(self.original.read_bytes()).hexdigest()

    def check(self):
        return judge["evaluate"](self.original, self.pred, self.solution, self.size, self.digest)

    def test_bits_and_frozen_sources(self):
        metrics, examples = self.check()
        self.assertEqual(metrics["score"], 3.0)
        self.assertEqual(metrics["bits_per_byte_with_submission"], 13.0)
        self.assertEqual(examples[0]["bytes_compared"], 8)
        self.assertEqual(examples[0]["archive_sha256"], hashlib.sha256(b"abc").hexdigest())

    def test_changed_byte_and_eof(self):
        gold = self.original.read_bytes()
        for edit in (gold[:-1], gold + b"\x00", b"Z" + gold[1:], gold[:-1] + b"?"):
            self.restored.write_bytes(edit)
            with self.assertRaises(ValueError):
                self.check()

    def test_boundary_offset(self):
        self.size = judge["CHUNK"] + 1
        self.original.write_bytes(b"0" * self.size)
        self.restored.write_bytes(b"0" * (self.size - 1) + b"1")
        with self.assertRaisesRegex(ValueError, f"offset {self.size - 1}"):
            self.check()

    def test_rejects_empty_missing_extra_and_symlink(self):
        extra = self.pred / "extra"
        extra.write_bytes(b"side")
        with self.assertRaises(ValueError):
            self.check()
        extra.unlink()
        self.archive.write_bytes(b"")
        with self.assertRaises(ValueError):
            self.check()
        self.archive.unlink()
        with self.assertRaises(ValueError):
            self.check()
        self.archive.symlink_to(self.original)
        with self.assertRaises(ValueError):
            self.check()

    def test_mutated_reference(self):
        self.original.write_bytes(b"bad data")
        self.restored.write_bytes(b"bad data")
        with self.assertRaises(ValueError):
            self.check()

    def test_cache_corruption_and_disjoint_data(self):
        self.assertEqual(data["TEST"], judge["CANONICAL_SHA256"])
        self.assertEqual(data["TEST_SIZE"], judge["BYTES"])
        self.assertGreaterEqual(data["START"], data["TEST_SIZE"])
        with self.assertRaises(ValueError):
            data["materialize"](self.root, "input", self.size, "wrong", "enwik8")

    @unittest.skipUnless(shutil.which("xz"), "requires XZ Utils")
    def test_real_codec(self):
        self.restored.unlink()
        self.archive.unlink()
        for stage, source, target in (("encode", self.original, self.archive),
                                     ("decode", self.archive, self.restored)):
            cwd = shutil.copytree(TASK / "baseline", self.root / stage)
            subprocess.run(["bash", f"{stage}.sh", source, target], cwd=cwd, check=True)
        metrics, _ = self.check()
        # Valid compression can expand very small inputs.
        self.assertGreater(metrics["score"], 8)

    @unittest.skipUnless(os.environ.get("ENWIK8_ROOT"), "set ENWIK8_ROOT for the LTCB cross-check")
    def test_published_gzip_size(self):
        """The original filename adds seven bytes to the gzip header."""
        source = Path(os.environ["ENWIK8_ROOT"]) / "test" / "input"
        original = self.root / "enwik8"
        shutil.copyfile(source, original)
        with self.archive.open("wb") as out:
            subprocess.run(["gzip", "-9c", original], stdout=out, check=True)
        with self.restored.open("wb") as out:
            subprocess.run(["gzip", "-dc", self.archive], stdout=out, check=True)
        metrics, _ = judge["evaluate"](original, self.pred, self.solution,
                                       judge["BYTES"], judge["CANONICAL_SHA256"])
        self.assertEqual(metrics["archive_bytes"], 36_445_248)
        self.assertEqual(metrics["score"], 2.91561984)


if __name__ == "__main__":
    unittest.main()
