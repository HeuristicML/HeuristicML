"""Exercise the public file boundary without invoking a model or granting a Start."""

import copy
import fcntl
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import audit, collect, measurement, records, suite


class Standalone(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.task = audit.Task(suite.ROOT / "examples/absolute-error")
        self.inbox = self.root / "submission"
        self.inbox.mkdir()
        self.target = self.root / "sealed"
        self.target.mkdir()

    def test_invalid_is_not_absent(self):
        def status():
            return collect.snapshot(self.task, self.inbox, self.target)["status"]

        self.assertEqual(status(), "no_submission")
        (self.inbox / "wrong.sh").write_text("exit 0")
        self.assertEqual(status(), "invalid_submission")
        (self.inbox / "run.sh").symlink_to("wrong.sh")
        self.assertEqual(status(), "invalid_submission")
        self.assertEqual(list(self.target.iterdir()), [])

    def test_no_live_collection_or_replacement_after_sealing(self):
        file = self.inbox / "run.sh"
        file.write_text("exit 0")
        file.chmod(0o751)
        dst = self.root / "other"
        fd = os.open(self.inbox, os.O_DIRECTORY | os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                collect.collect(self.task, self.inbox, dst)
        finally:
            os.close(fd)
        self.assertFalse(dst.exists())
        with (
            patch.dict(os.environ, HML_IMAGE="image"),
            patch.object(collect, "read", return_value={}),
        ):
            collect.collect(self.task, self.inbox, dst)
            original = records.read(dst / "reference.json")
            file.write_text("exit 1")
            collect.collect(self.task, self.inbox, dst)
        for wrong in ({}, {"selection": original, "grant": object()}):
            with self.assertRaisesRegex(ValueError, "one submission authority"):
                measurement.Measurement(self.task, dst, self.root, **wrong)
        evidence = measurement.Measurement(self.task, dst, self.root, selection=original)
        records.write(dst / "reference.json", dict(original, id="different"))
        with self.assertRaisesRegex(ValueError, "Unconfirmed"):
            evidence.check_delivery(dst)
        records.write(dst / "reference.json", original)
        receipt = evidence.check_delivery(dst)
        self.assertEqual(receipt["execute_bits"]["run.sh"], 0o111)
        self.assertEqual((dst / "program/run.sh").read_text(), "exit 0")
        (dst / "program/run.sh").write_text("other")
        with self.assertRaisesRegex(ValueError, "Submission mismatch"):
            evidence.check_delivery(dst)

    def test_tasks_accept_file_submissions_without_an_agent_adapter(self):
        from harbor.models.task.task import Task

        for name in suite.discover():
            with self.subTest(name=name):
                task = Task(suite.package(name))
                self.assertIn("/submission", task.instruction)
                self.assertIn("No neural networks", task.instruction)
                self.assertNotIn("nominate early", task.instruction)
                self.assertEqual(task.config.verifier.environment_mode, "separate")
                self.assertEqual(len(task.config.artifacts), 1)
                self.assertIn(task.config.artifacts[0].service, {"collector", "encoder"})

    def test_zero_vs_inconsistent_components(self):
        selection = dict(
            status="delivered",
            source_sha256="1" * 64,
            task="absolute-error",
            image="image",
            data=dict(
                definition_sha256="2" * 64,
                n=3,
                metric="MAE",
                task="absolute-error",
                version="1.0.0",
            ),
        )
        grade = dict(
            claim=measurement.claim(selection, "grade"),
            started=1.0,
            ended=4.0,
            definition_sha256="2" * 64,
            conditions={"image": "image"},
            status="scored",
            predictions={"predictions": "3" * 64},
            execution=dict(
                exit=0,
                timeout=False,
                oom=False,
                cancelled=False,
                limit_s=3600,
                elapsed_s=1,
                usage={"cpu_s": 1, "peak_bytes": 5},
            ),
            scoring=dict(exit=0, limit_s=1800, cpu_s=1, elapsed_s=1),
            metrics={"metric": "MAE", "n": 3, "score": 0, "total": 0},
        )
        record = dict(
            selection=selection,
            status="scored",
            receipt=grade,
            prior=None,
            eligibility="unreviewed",
            schema="heuristicml.measurement.v1",
        )
        with patch.object(suite, "package", return_value=self.task.folder):
            self.assertEqual(measurement.inspect_public(record)["score"], 0)
            for fields in ({"score": False}, {"score": "0"}, {"total": 3}, {"n": 1}):
                bad = copy.deepcopy(record)
                bad["receipt"]["metrics"].update(fields)
                with self.assertRaises(ValueError):
                    measurement.inspect_public(bad)
