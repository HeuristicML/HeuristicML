"""Scientific admission, recovery, directory-only contributions and reviewed statistics."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from harbor.models.task.task import Task
from harbor.publisher.packager import Packager
from hlbench import (
    audit,
    execution,
    job,
    measurement,
    protocol,
    records,
    submission,
    suite,
)


class Receipts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "phase"
        self.intent = measurement.claim(
            execution.Grant({}, "A", "job", "name", "image", {}), "grade"
        )

    def test_lost_reply_and_simultaneous_collect(self):
        opened, release = Event(), Event()

        def measure(folder):
            opened.set()
            release.wait(3)
            return {"status": "solver_error"}

        with ThreadPoolExecutor(1) as executor:
            first = executor.submit(measurement.once, self.root, self.intent, measure)
            try:
                self.assertTrue(opened.wait(3))
                with self.assertRaisesRegex(ValueError, "Reconcile"):
                    measurement.once(self.root, self.intent, self.fail)
            finally:
                release.set()
        receipt = first.result()
        self.assertEqual(measurement.once(self.root, self.intent, self.fail), receipt)
        with self.assertRaises(ValueError):
            measurement.once(self.root, dict(self.intent, phase="another"), self.fail)
        records.write(self.root / "receipt.json", dict(receipt, claim={}))
        with self.assertRaises(ValueError):
            measurement.once(self.root, self.intent, self.fail)

    def test_only_original_totals_include_prior_phase(self):
        selected = {"trial": "one", "task": "example", "source_sha256": "source"}
        earlier = dict(started=0, ended=2, execution={"usage": {"cpu_s": 4}})
        final = dict(
            status="scored",
            metrics={"score": 0},
            started=10,
            ended=13,
            execution={"usage": {"cpu_s": 1}},
            scoring={"cpu_s": 0.25},
        )
        first = measurement.outcome(
            execution.Grant(selected, selected["trial"], "job", "name", "image", {}),
            final,
            earlier,
            diagnostic=False,
        )
        second = measurement.outcome(
            execution.Grant(selected, selected["trial"], "job", "name", "image", {}),
            final,
            earlier,
            diagnostic=True,
        )
        self.assertEqual((first["wall_s"], first["cpu_s"]), (5, 5.25))
        self.assertEqual((second["wall_s"], second["cpu_s"]), (3, 1.25))

    def test_multi_phase_counters_are_reproducible(self):
        selected = {"trial": "a", "task": "small", "source_sha256": "program"}
        first = dict(started=0, ended=1, execution={"usage": {"cpu_s": 0.9}})
        last = dict(
            started=2,
            ended=3,
            execution={"usage": {"cpu_s": 0.7}},
            scoring={"cpu_s": 0.1},
            status="invalid_output",
        )
        self.assertEqual(
            measurement.outcome(
                execution.Grant(selected, selected["trial"], "job", "name", "image", {}),
                last,
                first,
                diagnostic=False,
            )["cpu_s"],
            1.7,
        )

    def test_uncertain_execution_stays_claimed(self):
        def abort(_):
            raise ConnectionError

        with self.assertRaises(ConnectionError):
            measurement.once(self.root, self.intent, abort)
        with self.assertRaisesRegex(ValueError, "Reconcile"):
            measurement.once(self.root, self.intent, self.fail)
        self.assertFalse((self.root / "receipt.json").exists())

    def test_missing_claim_does_not_authorize_another_run(self):
        self.root.mkdir()
        with self.assertRaisesRegex(ValueError, "Reconcile"):
            measurement.once(self.root, self.intent, self.fail)

    def test_replace_program_and_receipt_while_waiting(self):
        (self.root / "program").mkdir(parents=True)
        script = self.root / "program/run.sh"
        receipt = self.root / "submission.json"
        script.write_text("A")
        records.write(receipt, submission.source_tree(script.parent))
        selected = dict(
            status="delivered",
            freeze="freeze",
            id="id",
            submission_sha256=submission.sha(receipt),
            source_sha256=records.digest(records.read(receipt)),
        )
        grant = execution.Grant(selected, "trial", "job", "name", "image", {})
        records.write(self.root / "reference.json", grant.reference())
        task = audit.Task(suite.ROOT / "examples/absolute-error")
        evidence = measurement.Measurement(task, self.root, self.root, grant=grant)
        evidence.check_delivery(self.root)
        script.write_text("B")
        records.write(receipt, submission.source_tree(script.parent))
        with self.assertRaisesRegex(ValueError, "receipt"):
            evidence.check_delivery(self.root)
        self.assertFalse((self.root / "claim.json").exists())


class Contribution(unittest.TestCase):
    def test_only_selected_content_enters_a_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = root / "bench"
            shutil.copytree(
                suite.ROOT,
                bench,
                ignore=shutil.ignore_patterns(
                    "__pycache__", ".ruff_cache", ".venv*", "jobs", "data", "cache"
                ),
            )
            env = dict(
                os.environ,
                PYTHONPATH=str(bench),
                HML_ROOT=str(bench),
                HML_HOME=str(root / "study"),
                HML_DATA=str(root / "data"),
                HML_VOLUME="test-contribution",
            )

            def run(*args):
                return subprocess.check_output(
                    [sys.executable, "-B", *args],
                    cwd=bench,
                    env=env,
                    text=True,
                    stderr=subprocess.PIPE,
                )

            tasks = bench / "tasks"
            original = {
                p.name: Packager.compute_content_hash(p)[0]
                for p in tasks.iterdir()
                if (p / "task.toml").exists()
            }
            new = tasks / "absolute-error"
            if not new.exists():
                shutil.copytree(bench / "examples/absolute-error", new)
            run("-m", "hlbench", "prepare", "absolute-error")
            freeze = root / "study/freeze.json"
            run(
                "-m",
                "hlbench",
                "classics",
                "freeze",
                "--task",
                "absolute-error",
                "--model",
                "luna",
                "--out",
                str(freeze),
                "--fingerprints",
                str(root / "study/inputs"),
            )
            self.assertEqual(set(records.read(freeze)["tasks"]), {"absolute-error"})
            # Registered runs and their readers do not depend on probes or Hub publishing.
            for script in (
                "examples/participant/README.md",
                "examples/participant/demo.py",
                "hlbench/hub.py",
            ):
                with (bench / script).open("a") as out:
                    out.write("\n")
            run("tests/example_study.py", str(freeze))
            shutil.rmtree(bench / "examples")
            run("-m", "hlbench", "result", "--help")
            run(
                "-m",
                "hlbench",
                "job",
                "registered",
                "--task",
                "absolute-error",
                "--model",
                "luna",
                "--wave",
                "1",
                "--out",
                str(root / "job.json"),
            )
            marker = root / "not-executed"
            unrelated = tasks / "unselected"
            shutil.copytree(new, unrelated)
            (unrelated / "tests/audit.py").write_text(f"open({str(marker)!r},'w').close()")
            run("-c", "from hlbench.suite import discover;print(discover())")
            self.assertFalse(marker.exists())
            for name, identity in original.items():
                self.assertEqual(Packager.compute_content_hash(tasks / name)[0], identity)
            before = Packager.compute_content_hash(new)[0]
            if (tasks / "compression").is_dir():
                shutil.rmtree(tasks / "compression")
            run("tests/example_study.py", str(freeze))
            self.assertEqual(Packager.compute_content_hash(new)[0], before)
            run("-m", "hlbench", "hub", "--task", "absolute-error", "--out", str(root / "dataset"))
            run(
                "-m", "hlbench", "hub", "--task", "absolute-error", "--check", str(root / "dataset")
            )
            self.assertFalse(marker.exists())
            with (bench / "hlbench/grading.py").open("a") as f:
                f.write("\n")
            with self.assertRaises(subprocess.CalledProcessError) as failed:
                run("tests/example_study.py", str(freeze))
            self.assertIn("Changed evaluator or registration", failed.exception.stderr)
            with (new / "instruction.md").open("a") as f:
                f.write("new task version")
            self.assertNotEqual(Packager.compute_content_hash(new)[0], before)

    def test_one_harbor_contract_per_task(self):
        names = suite.discover()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = job.config(names, home=Path(tmp), name="example")
        self.assertEqual([t["source"] for t in cfg["tasks"]], names)
        self.assertNotIn("import_path", cfg["environment"])
        self.assertNotIn("import_path", cfg["verifier"])
        self.assertEqual(cfg["retry"], {"max_retries": 0})
        for name in names:
            task = Task(suite.package(name))
            self.assertEqual(task.short_name, name)
            self.assertEqual(task.config.verifier.environment_mode, "separate")
            self.assertTrue(task.config.artifacts)
            self.assertIn(
                task.instruction.partition("## Harbor submission")[0].strip(), protocol.prompt(name)
            )

    def test_data_and_grade_audits_are_independent(self):
        example = suite.ROOT / "examples/absolute-error"
        task = audit.Task(example)
        checks = task.checks()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.check_call(
                [sys.executable, str(example / "prepare.py"), "--root", str(root)]
            )
            task.fingerprint(root, checks)
            (root / "private/target").write_text("different")
            with self.assertRaises(ValueError):
                task.fingerprint(root, checks)
        for score in (0, 101):
            task.check_grade(dict(metric="MAE", n=3, total=3 * score, score=score), checks)
        for invalid in (float("nan"), None, False, -1, 100):
            with self.assertRaises(ValueError):
                task.check_grade(dict(metric="MAE", n=3, total=303, score=invalid), checks)
