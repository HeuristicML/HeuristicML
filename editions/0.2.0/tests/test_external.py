"""Exercise another provider's route to the same frozen-source judge."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from argparse import Namespace
from io import StringIO
from unittest.mock import patch

from hlbench.external import transact
from hlbench.prepare import prepare
from hlbench.evaluate import replay
from hlbench.report import verify_replay


class Interface(unittest.TestCase):
    def test_external_budget_and_instructions(self):
        with TemporaryDirectory() as tmp:
            trial = Path(tmp) / "trial"
            args = Namespace(
                task="compression",
                identity="example",
                out=trial,
                image="python:3.11",
                turns=2,
                exclude_coordinate_gradient=False,
            )
            req = '{"name":"shell","arguments":{"command":"pwd","seconds":5}}\n'
            with (
                patch("hlbench.external.bridge", return_value={"exit": 0}) as bridge,
                patch("sys.stdin", StringIO(req * 3)),
                patch("sys.stdout", StringIO()),
            ):
                with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                    transact(args)
            self.assertEqual(bridge.call_count, 3)  # start and two shell calls
            text = (trial / "prompt.md").read_text()
            self.assertIn("lean base Python", text)
            self.assertNotIn("Additional installed packages", text)
            self.assertIn("2 tool calls", text)
            self.assertFalse((trial / "submission.json").exists())

    def test_distinct_mounts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cache in (root, root / "train", root.parent):
                with self.assertRaises(ValueError):
                    prepare("vision", root, cache)
            with self.assertRaises(ValueError):
                prepare("translation", root / "data", root / "cache", scale="full-test")
            with self.assertRaises(ValueError):
                prepare("rain", root / "data", root / "cache", orders=root / "orders")
            with self.assertRaises(ValueError):
                prepare("rain", root / "data", root / "cache", offline=True, host_network=True)

    def test_traffic_for_trusted_preparation_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data/manifest.json").write_text("{}")
            with patch("hlbench.prepare.subprocess.run") as call:
                for option, mode in (
                    ({}, None),
                    ({"offline": True}, "none"),
                    ({"host_network": True}, "host"),
                ):
                    prepare("translation", root / "data", root / "cache", **option)
                    argv = call.call_args.args[0]
                    if mode:
                        self.assertEqual(argv[argv.index("--network") + 1], mode)
                    else:
                        self.assertNotIn("--network", argv)

    @unittest.skipUnless(os.environ.get("HL_DOCKER_TEST"), "set HL_DOCKER_TEST=1 on Docker host")
    def test_provider_protocol(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("train", "dev", "test", "private"):
                (root / name).mkdir()
            text = "one two three four\n"
            (root / "manifest.json").write_text("{}")
            (root / "test/source.de").write_text(text)
            (root / "private/reference.en").write_text(text)
            out = root / "trial"
            cmd = [
                sys.executable,
                "-m",
                "hlbench",
                "external",
                "translation",
                "--name",
                "adapter",
                "--identity",
                "fixture",
                "--root",
                tmp,
                "--data",
                tmp,
                "--out",
                str(out),
                "--turns",
                "3",
            ]
            submit = dict(
                name="submit",
                arguments=dict(
                    files=["run.sh"],
                    approach="identity",
                    compliance="copy",
                    development="small fixture",
                    limitations="fixture",
                ),
            )
            shell = dict(
                name="shell",
                arguments=dict(
                    seconds=20,
                    command="test ! -e /data/test && echo 'cp /data/test/source.de /output/predictions.en' >run.sh",
                ),
            )
            lines = "".join(json.dumps(m) + "\n" for m in (submit, shell, submit))
            result = subprocess.run(cmd, input=lines, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            prompt, invalid, ran, frozen = map(json.loads, result.stdout.splitlines())
            self.assertEqual([t["name"] for t in prompt["tools"]], ["shell", "submit"])
            self.assertIn("error", invalid)
            self.assertEqual(ran["exit"], 0)
            self.assertTrue(frozen["frozen"])
            receipt = json.loads((out / "submission.json").read_text())
            self.assertEqual(receipt["turn"], 3)
            replay("translation", root, out / "solution", root / "evaluation")
            grade = verify_replay(root / "evaluation", receipt)
            self.assertAlmostEqual(grade["score"], 100.0)


if __name__ == "__main__":
    unittest.main()
