"""Admission and cancellation at the controller, including failure before any author work."""

import asyncio
import hashlib
import shutil
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hlbench import audit, classics, execution, job, records, suite
from hlbench.agent import Tools


class Controller(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_joins_thread_before_another_action(self):
        tools = Tools(None, {})
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        calls = []

        def request():
            calls.append("post")
            entered.set()
            release.wait(5)

        def author(link):
            try:
                link.guard(request)()
                calls.append("command")
            finally:
                finished.set()

        task = asyncio.create_task(tools.develop(author))
        self.assertTrue(await asyncio.to_thread(entered.wait, 5))
        task.cancel()
        self.assertTrue(await asyncio.to_thread(tools.stopped.wait, 5))
        self.assertFalse(task.done())
        task.cancel()
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(finished.is_set())
        self.assertEqual(calls, ["post"])

    def test_bad_probe_is_not_a_control(self):
        with self.assertRaisesRegex(ValueError, "probe case"):
            job.config(
                [suite.discover()[0]], home=Path("."), name="probe", author={"case": "invaild"}
            )

    def test_example_scripts_are_bound_only_when_used(self):
        examples = "examples/participant/"
        demo = examples + "demo.py"
        probes = examples + "probes.py"
        for author, scripts in (
            (None, set()),
            (dict(mode="probe"), {demo, probes}),
            (dict(mode="external", driver="examples.participant.demo:Script"), {demo}),
            (dict(mode="external", driver="other:driver"), set()),
        ):
            with self.subTest(author=author):
                pins = classics.identity(author)
                self.assertEqual({p for p in pins if p.startswith("examples/")}, scripts)
                self.assertTrue(
                    pins.keys().isdisjoint(
                        {
                            "hlbench/hub.py",
                            "deployment/check.py",
                            "deployment/program.yaml",
                            "deployment/Agent.Dockerfile",
                        }
                    )
                )
                self.assertIn("hlbench/grading.py", pins)
                self.assertIn("deployment/compose.yaml", pins)

    def test_guest_changes_in_either_direction(self):
        scope = {"guest_sha256": records.digest(execution.guest())}
        execution.check(scope)
        with TemporaryDirectory() as tmp:
            other = Path(tmp)
            target = other / "suites/ml-classics"
            shutil.copytree(suite.ROOT / "hlbench", other / "hlbench")
            shutil.copytree(suite.SUITE, target)
            for seconds in (1, 99999):
                rules = dict(suite.RULES, entry_point_s=seconds)
                records.write(target / "rules.json", rules)
                with (
                    patch.multiple(execution, ROOT=other, SUITE=target, RULES=rules),
                    self.assertRaisesRegex(ValueError, "differs from the freeze"),
                ):
                    execution.check(scope)

    def test_distinct_json_contracts(self):
        # Input manifests use ASCII escapes. Provider and registration receipts use UTF-8.
        value = {"x": "测"}
        self.assertEqual(audit.digest(value), hashlib.sha256(b'{"x":"\\u6d4b"}').hexdigest())
        self.assertEqual(records.digest(value), hashlib.sha256('{"x":"测"}'.encode()).hexdigest())
