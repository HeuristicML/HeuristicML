"""Guest admission, truthful diagnostic limits and development job failures."""

import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import background, resources, shell
from hlbench.records import InvalidRequest, write


class Guest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.multiple(
                shell,
                FOREGROUND=self.root / "front",
                BACKGROUND=self.root / "back",
                CGROUP=self.root,
                RUN=self.root,
            )
        )
        (self.root / "cpu.max").write_text("200000 100000")
        for root in (shell.FOREGROUND, shell.BACKGROUND):
            (root / "work").mkdir(parents=True)

    def test_measured_limits(self):
        self.assertIn("reserved and capped at 16", resources.author_budget())
        text = resources.author_budget({"cpus": 1.5, "memory_bytes": 4 * 1024**3})
        self.assertIn("1.5 vCPUs", text)
        self.assertIn("4 GiB", text)
        self.assertNotIn("reserved", text)

    def test_both_interpreters_must_pass_even_without_data_mounts(self):
        def guest(command, **kwargs):
            self.assertEqual(kwargs["env"]["OPENBLAS_NUM_THREADS"], "2")
            self.assertIn("python", command)
            return subprocess.CompletedProcess(command, int("--userspec=21002:21002" in command))

        with patch.object(subprocess, "run", side_effect=guest) as run:
            with self.assertRaisesRegex(ValueError, "21002"):
                shell.check_access()
            self.assertEqual(run.call_count, 2)

    def test_shared_oom_remains_ambiguous_after_peer_exits(self):
        events = self.root / "memory.events"
        events.write_text("oom_kill 0\n")
        with patch.object(shell, "_live", return_value=False):
            with shell._activity(21001) as first:
                self.assertFalse(shell.closed())
                self.assertFalse(first(137))
                with self.assertRaises(FileExistsError), shell._activity(21001):
                    pass
                with shell._activity(21002) as second:
                    events.write_text("oom_kill 1\n")
                    with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
                        second(-9)
                with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
                    first(137)
            with shell._activity(21001) as alone:
                events.write_text("oom_kill 2\n")
                self.assertTrue(alone(-9))
                with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
                    alone(0)
            self.assertTrue(shell.closed())

    def test_link_in_background_input_rejects_only_the_request(self):
        (shell.FOREGROUND / "work" / "private-name").symlink_to(self.root)
        with self.assertRaisesRegex(InvalidRequest, "ordinary files") as refused:
            background.launch({"seq": 1}, self.root, {}, {})
        self.assertNotIn("private-name", str(refused.exception))
        self.assertFalse((self.root / "jobs/1").exists())

    def test_link_in_background_output_keeps_receipt_and_withholds_files(self):
        folder = self.root / "jobs/1"
        (folder / "source").mkdir(parents=True)
        (folder / "output").mkdir()
        (self.root / "completed").mkdir()
        write(folder / "launch.json", {"id": 1, "deadline": time.time() + 90})

        def command(*args, **kwargs):
            output = shell.BACKGROUND / "output"
            (output / "ordinary").write_text("partial result")
            (output / "private-name").symlink_to(self.root)
            return {
                "exit": 0,
                "timeout": False,
                "cancelled": False,
                "oom": False,
                "output": "command output",
                "usage": {"cpu_s": 3},
                "elapsed_s": 2,
            }

        with (
            patch.object(shell, "develop", side_effect=command),
            patch("sys.stdin", io.StringIO(json.dumps([{}, {"feedback": {}}]))),
            patch.object(os, "chown"),
        ):
            background.supervise(folder)
        receipt = background.inspect(self.root, 1)
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["usage"]["cpu_s"], 3)
        self.assertIn("ordinary files", receipt["output"])
        self.assertNotIn("private-name", receipt["output"])
        for root in (shell.FOREGROUND, shell.BACKGROUND):
            self.assertEqual(list((root / "jobs/1").iterdir()), [])
