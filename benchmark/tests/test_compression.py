"""Offline checks of enwik8 scoring, artifact verification and the Harbor receipt."""

import hashlib
import tempfile
import unittest
import zlib
from pathlib import Path

from hlbench.prediction import InvalidPredictionError

if not (Path(__file__).resolve().parents[1] / "tasks/compression").is_dir():
    raise unittest.SkipTest("Task is not installed")

from tasks.compression.tests import audit, score


def metrics(archive, submission):
    # One bit per byte on enwik8 corresponds to 12,500,000 stored bytes.
    total = (archive + submission) / 12_500_000
    return dict(
        metric="bits_per_byte_with_submission",
        score=total,
        n=1,
        input_bytes=100_000_000,
        exact_match=True,
        archive_bytes=archive,
        submission_bytes=submission,
        bits_per_byte=archive / 12_500_000,
        bits_per_byte_with_submission=total,
    )


class Compression(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.solution = self.root / "solution"
        (self.solution / "tables").mkdir(parents=True)
        (self.solution / "encode.sh").write_bytes(b"encode")
        (self.solution / "decode.sh").write_bytes(b"decode")
        (self.solution / "tables/params.bin").write_bytes(b"\xff\x00\x80")
        self.pred = self.root / "predictions"
        self.pred.mkdir()

    def test_round_trip_counts_all_frozen_files_once(self):
        original = self.root / "input"
        raw = b"\xff\x00\r\n" * 512
        archive = zlib.compress(raw)
        original.write_bytes(raw)
        (self.pred / "archive").write_bytes(archive)
        (self.pred / "restored").write_bytes(zlib.decompress(archive))

        def grade():
            return score.evaluate(
                original, self.pred, self.solution, len(raw), hashlib.sha256(raw).hexdigest()
            )[0]

        for extra in (0, 7):
            (self.solution / "unused").write_bytes(bytes(extra))
            result = grade()
            self.assertEqual(result["metric"], "bits_per_byte_with_submission")
            self.assertEqual(result["submission_bytes"], 15 + extra)
            self.assertEqual(result["score"], (len(archive) + 15 + extra) / 256)
            self.assertEqual(result["bits_per_byte_with_submission"], result["score"])
            self.assertEqual(result["bits_per_byte"], len(archive) / 256)
        for invalid in (raw[:-1], raw + b"!", raw[:-1] + b"!"):
            (self.pred / "restored").write_bytes(invalid)
            with self.assertRaises(InvalidPredictionError):
                grade()

    def test_independent_accounting(self):
        measurement = metrics(123, 2**32)
        audit.check_grade(measurement)
        for change in (
            {"exact_match": False},
            {"submission_bytes": 2**32 + 1},
            {"archive_bytes": 124},
            {"score": measurement["bits_per_byte"]},
        ):
            with self.assertRaises(ValueError):
                audit.check_grade(dict(measurement, **change))
