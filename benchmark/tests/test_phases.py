"""Original and diagnostic evidence, exercised through Grade and the offline reader."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hlbench import (
    audit,
    execution,
    grading,
    linux,
    measurement,
    records,
    shell,
    submission,
    suite,
)
from hlbench.records import digest
from hlbench.suite import RULES

IMAGE = "sha256:" + "a" * 64


def process(**changes):
    return dict(
        {
            "exit": 0,
            "timeout": False,
            "oom": False,
            "cancelled": False,
            "elapsed_s": 1,
            "limit_s": RULES["entry_point_s"],
            "usage": {"cpu_s": 0.5, "peak_bytes": 512},
        },
        **changes,
    )


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "verifier"
        self.record = self.root / "record"
        self.delivery = self.root / "delivery"
        self.log.mkdir()
        self.record.mkdir()
        self.delivery.mkdir()
        self.conditions = {"image": IMAGE, "cpus": 2}
        self.enterContext(patch.object(grading, "LOG", self.log))
        self.enterContext(patch.object(shell, "check_access"))
        self.enterContext(patch.object(shell, "conditions", return_value=self.conditions))
        self.enterContext(patch.object(execution, "check"))
        self.enterContext(patch.object(measurement, "time", SimpleNamespace(time=self.tick)))
        self.now = 0

    def tick(self):
        self.now += RULES["entry_point_s"] + RULES["judge_limit_s"]
        return self.now

    def select(self, folder, data, names):
        self.folder = folder
        self.enterContext(patch.object(grading, "TASK", folder))
        source = self.root / "source"
        for name in names:
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"abc")
            path.chmod(0o751)
        self.selected = {
            "task": folder.name,
            "status": "delivered" if names else "refused",
            "image": IMAGE,
            "limits": {"cpus": 2},
            "mode": "probe",
            "freeze": "fixture",
            "id": "test",
            "trial": "first",
            "data": data,
            "source_sha256": None,
            "submission_sha256": None,
        }
        if names:
            receipt = submission.source_tree(source)
            submission.deliver(source, self.delivery / "program", receipt, names)
            records.create(self.delivery / "submission.json", receipt)
            self.selected.update(
                source_sha256=digest(receipt),
                submission_sha256=submission.sha(self.delivery / "submission.json"),
            )
        self.grant = execution.Grant(self.selected, "first", "job", "trial", IMAGE, {"cpus": 2})
        records.create(self.delivery / "reference.json", self.grant.reference())

        def authorize(ref, task, *, collection):
            task.check_revision(data, diagnostic=not self.original)
            return self.grant, self.record, self.original

        self.original = True
        self.enterContext(patch.object(linux, "authorize", side_effect=authorize))

    def verify(self, diagnostic=False):
        native = records.read(self.log / "native.json")
        task = audit.Task(self.folder)
        task.check_revision(self.selected["data"], diagnostic=diagnostic)
        expected, rewards = measurement.Measurement(
            task, self.delivery, self.record, grant=self.grant
        ).verify(self.log, diagnostic=diagnostic)
        self.assertEqual(expected, native)
        self.assertEqual(rewards, records.read(self.log / "reward.json"))
        return native


class Prediction(Evidence):
    def prepare(self, *, delivered=True):
        self.enterContext(patch.dict(os.environ, PYTHONPATH=str(suite.ROOT)))
        folder = self.root / "absolute-error"
        data = self.root / "data"
        shutil.copytree(suite.ROOT / "examples/absolute-error", folder)
        subprocess.run(
            [sys.executable, str(folder / "prepare.py"), "--root", str(data)], check=True
        )
        self.enterContext(patch.object(grading, "DATA", data))
        task = audit.Task(folder)
        self.select(folder, task.fingerprint(data, task.checks()), ["run.sh"] if delivered else [])

    def grade(self, contents="102\n103\n104\n", **changes):
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            guest = Path(tmp)
            output = guest / "output"

            def run(command, seconds, *, directory):
                self.assertEqual(directory, "submission")
                self.assertTrue((guest / directory / "run.sh").is_file())
                output.mkdir()
                (output / "predictions").write_text(contents)
                return process(output="", **changes)

            with (
                patch.object(grading, "OUTPUT", output),
                patch.object(shell, "FOREGROUND", guest),
                patch.object(shell, "bash", side_effect=run),
                patch.object(os, "chown"),
            ):
                grade = grading.Grade(self.delivery)
                grade.finish(lambda directory: grade.score(grade.solve("run"), directory))

    def test_offline_rejects_matching_but_contradictory_receipts(self):
        self.prepare()
        self.grade()
        native = self.verify()
        self.assertEqual(native["score"], 0)
        raw = native["receipt"]
        for change in (
            {"execution": dict(raw["execution"], limit_s=1)},
            {"execution": dict(raw["execution"], elapsed_s=RULES["entry_point_s"] + 0.01)},
            {"execution": dict(raw["execution"], elapsed_s=False)},
            {"scoring": dict(raw["scoring"], elapsed_s=RULES["judge_limit_s"] + 0.01)},
            {"ended": raw["started"]},
            {"execution": dict(raw["execution"], cancelled=True)},
            {"scoring": dict(raw["scoring"], limit_s=1)},
            {"conditions": {"image": "sha256:" + "b" * 64}},
            {"predictions": {"predictions": "bad"}},
            {"predictions": {"wrong": "c" * 64}},
        ):
            with self.subTest(change=change):
                receipt = dict(raw, **change)
                records.write(self.record / "grade/receipt.json", receipt)
                records.write(self.log / "native.json", dict(native, receipt=receipt))
                with self.assertRaises(ValueError):
                    self.verify()
                with self.assertRaises(ValueError):
                    grading.Grade(self.delivery).finish(self.fail)

    def test_late_success_never_publishes_a_grade(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "frozen budget"):
            self.grade(elapsed_s=RULES["entry_point_s"] + 1)
        self.assertTrue((self.record / "grade/claim.json").exists())
        self.assertFalse((self.record / "grade/receipt.json").exists())
        self.assertFalse((self.log / "reward.json").exists())
        with self.assertRaisesRegex(ValueError, "Reconcile"):
            self.grade()

    def test_timeout_requires_measured_deadline(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "frozen budget"):
            self.grade(exit=-9, timeout=True, elapsed_s=RULES["entry_point_s"] - 1)
        self.assertFalse((self.log / "reward.json").exists())

    def test_exact_limit_is_allowed(self):
        self.prepare()
        self.grade(elapsed_s=RULES["entry_point_s"])
        self.assertEqual(self.verify()["score"], 0)

    def test_invalid_output_and_scorer_failure_are_distinct(self):
        self.prepare()
        self.grade("missing numbers")
        native = self.verify()
        self.assertEqual(native["status"], "invalid_output")
        self.assertEqual(native["receipt"]["scoring"]["exit"], os.EX_DATAERR)
        self.assertIsNone(native["score"])

    def test_timeout_and_oom_survive_together(self):
        self.prepare()
        self.grade(exit=-9, timeout=True, oom=True, elapsed_s=RULES["entry_point_s"])
        native = self.verify()
        self.assertEqual(
            (native["status"], native["timeout"], native["oom"]), ("timeout", True, True)
        )
        native["receipt"]["status"] = native["status"] = "oom"
        native["receipt"]["execution"]["oom"] = native["oom"] = False
        records.write(self.record / "grade/receipt.json", native["receipt"])
        records.write(self.log / "native.json", native)
        with self.assertRaises(ValueError):
            self.verify()

    def test_invalid_producer_is_not_committed_or_retried(self):
        self.prepare()
        grade = grading.Grade(self.delivery)
        with self.assertRaises(ValueError):
            grade.finish(
                lambda _: {"status": "oom", "predictions": {}, "execution": process(exit=1)}
            )
        self.assertFalse((self.record / "grade/receipt.json").exists())
        self.assertFalse((self.log / "reward.json").exists())
        with self.assertRaisesRegex(ValueError, "Reconcile"):
            grade.finish(self.fail)

    def test_refusal_keeps_conditions_and_cannot_execute(self):
        self.prepare(delivered=False)
        self.grade()
        native = self.verify()
        self.assertEqual(native["receipt"]["conditions"], self.conditions)
        self.assertEqual(native["status"], "refused")
        self.assertNotIn("execution", native["receipt"])

    def test_diagnostic_pins_original_and_only_changes_scorer(self):
        self.prepare()
        self.grade()
        old = submission.tree(self.record)
        self.original = False
        score = self.folder / "tests/score.py"
        score.write_text(score.read_text() + "\n# diagnostic\n")
        self.conditions["image"] = "sha256:" + "b" * 64
        self.grade()
        self.assertEqual(self.verify(diagnostic=True)["score"], 0)
        self.assertEqual(submission.tree(self.record), old)
        (self.folder / "instruction.md").write_text("different")
        with self.assertRaisesRegex(ValueError, "contract"):
            self.verify(diagnostic=True)
        with self.assertRaisesRegex(ValueError, "contract"):
            grading.Grade(self.delivery)

    def test_bad_original_blocks_diagnostic_before_claim(self):
        self.prepare()
        self.grade()
        (self.record / "grade/score/examples.json").write_text("different")
        self.original = False
        with self.assertRaisesRegex(ValueError, "evidence"):
            grading.Grade(self.delivery).finish(self.fail)
        self.assertFalse((self.log / "diagnostic").exists())


@unittest.skipUnless((suite.ROOT / "tasks/compression").is_dir(), "Task is not installed")
class Codec(Evidence):
    def setUp(self):
        super().setUp()
        task = suite.package("compression")
        files = audit.sources(task)
        data = {
            "definition_sha256": audit.digest(files),
            "contract_sha256": audit.digest(
                {k: v for k, v in files.items() if k != "tests/score.py"}
            ),
        }
        self.enterContext(patch.object(audit.Task, "fingerprint", return_value=data))
        self.select(
            task, data, ["encode.sh", "decode.sh", "weights/author.lock", "author.lock/value"]
        )
        (self.delivery / "author.lock").touch()
        self.sealed = self.root / "sealed"

    def collect(self, run):
        grade = grading.Grade(self.delivery, collection=True)
        with patch.object(os, "uname", return_value=SimpleNamespace(nodename="encoder")):
            return grade.collect(run, self.sealed)

    @staticmethod
    def encode(directory):
        archive = directory / "archive"
        archive.write_bytes(b"compressed")
        h = submission.sha(archive)
        return {
            "status": "ok",
            "execution": process(),
            "predictions": {"archive": h},
            "archive_sha256": h,
            "length": archive.stat().st_size,
        }

    def test_recollection_preserves_nested_locks_and_rejects_changed_bytes(self):
        (self.root / "staging").mkdir()
        receipt = self.collect(self.encode)
        self.assertEqual(self.collect(self.fail), receipt)
        self.assertFalse((self.sealed / "author.lock").exists())
        self.assertEqual((self.sealed / "program/weights/author.lock").read_bytes(), b"abc")
        self.assertEqual((self.sealed / "program/author.lock/value").read_bytes(), b"abc")
        published = records.read(self.sealed / "submission.json")
        self.assertEqual(published["execute_bits"]["weights/author.lock"], 0o111)
        (self.sealed / "archive").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Corrupt sealed archive"):
            self.collect(self.fail)

    def test_regrade_reuses_checked_archive_without_recharging_encode(self):
        from tasks.compression.tests.score import BYTES, CANONICAL_SHA256

        encoded = self.collect(self.encode)
        self.delivery = self.sealed

        def decode(directory):
            size = encoded["length"]
            total = 8 * (size + 12) / BYTES
            metrics = {
                "metric": "bits_per_byte_with_submission",
                "n": 1,
                "exact_match": True,
                "input_bytes": BYTES,
                "submission_bytes": 12,
                "archive_bytes": size,
                "bits_per_byte": 8 * size / BYTES,
                "bits_per_byte_with_submission": total,
                "score": total,
            }
            out = directory / "score"
            records.create(out / "metrics.json", metrics)
            records.create(out / "examples.json", [])
            return {
                "status": "scored",
                "metrics": metrics,
                "execution": process(),
                "predictions": {"restored": CANONICAL_SHA256},
                "examples_sha256": submission.sha(out / "examples.json"),
                "scoring": {
                    "exit": 0,
                    "cpu_s": 0.25,
                    "elapsed_s": 1,
                    "limit_s": RULES["judge_limit_s"],
                },
            }

        grading.Grade(self.sealed).finish(decode)
        self.assertEqual(self.verify()["cpu_s"], 1.25)
        original = submission.tree(self.record)
        self.original = False
        grading.Grade(self.sealed).finish(decode)
        self.assertEqual(self.verify(diagnostic=True)["cpu_s"], 0.75)
        self.assertEqual(original, submission.tree(self.record))
        (self.record / "encode/archive").write_bytes(b"0123456789")
        with self.assertRaisesRegex(ValueError, "Corrupt sealed archive"):
            self.verify(diagnostic=True)

    def test_failed_encode_skips_decode_and_preserves_both_flags(self):
        self.collect(
            lambda _: {
                "status": "timeout",
                "predictions": {},
                "execution": process(
                    exit=137, timeout=True, oom=True, elapsed_s=RULES["entry_point_s"]
                ),
            }
        )
        self.delivery = self.sealed
        grade = grading.Grade(self.delivery)
        grade.finish(self.fail)
        native = self.verify()
        self.assertTrue(native["timeout"] and native["oom"])
        self.assertNotIn("execution", native["receipt"])
        self.assertNotIn("scoring", native["receipt"])
        self.assertEqual(native["cpu_s"], 0.5)
