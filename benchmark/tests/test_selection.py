"""Test file identity at nomination, after transfer and at admission."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import authoring, protocol, submission


class Selection(unittest.TestCase):
    def test_clock_crossings_and_late_nomination(self):
        state = authoring.initial("local", "local", "translation", 1, "test")
        for step, at in enumerate((1799, 3601, 7200, 10801), 1):
            authoring.record_action(
                state,
                step,
                {"op": "nominate"},
                {
                    "snapshot": step,
                    "files_sha256": {"run.sh": str(step)},
                    "execute_bits": {"run.sh": 0},
                },
                {"status": "completed"},
                at,
            )
        self.assertEqual([m["snapshot"] for m in state["milestones"]], [1, 1, 3, 3])
        self.assertEqual(state["active"], 3)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.work = root / "work"
        self.work.mkdir()
        self.folder = root / "frozen"
        self.binary = self.work / "model"
        self.binary.write_bytes(b"\xff\x00\xff")
        self.script = self.work / "run.sh"
        self.script.write_text("true\n")

    def freeze(self, *extra):
        return submission.freeze(self.work, ["run.sh", "model", *extra], ["run.sh"], self.folder)

    def test_all_execute_masks_and_independent_copy(self):
        for mask in (0, 1, 8, 9, 64, 65, 72, 73):
            with self.subTest(mask=mask):
                self.folder = self.work.parent / str(mask)
                self.script.chmod(0o644 | mask)
                receipt = self.freeze()
                destination = self.work.parent / f"delivery-{mask}"
                staged = self.work.parent / f"stage-{mask}"
                submission.deliver(self.folder, destination, receipt, ["run.sh"])
                submission.stage(destination, staged, receipt, ["run.sh"])
                self.assertEqual(submission.source_tree(staged), receipt)
                self.assertEqual(receipt["execute_bits"]["run.sh"], mask)
                (staged / "model").write_bytes(b"changed")
                self.assertEqual(submission.source_tree(self.folder), receipt)
                (destination / "run.sh").chmod(0o755)
                with self.assertRaises(ValueError):
                    submission.check(destination, receipt, ["run.sh"], transported=True)

    def test_unsafe_input_never_starts_a_copy(self):
        (self.work / "link").symlink_to(self.script)
        os.mkfifo(self.work / "pipe")
        (self.work / "file").touch()
        os.link(self.work / "file", self.work / "hard")
        for name in ("link", "pipe", "hard", "run.sh", "../model", "/etc/passwd"):
            with self.assertRaises(ValueError):
                self.freeze(name)
        self.assertFalse(self.folder.exists())

    def test_size_includes_program_and_assets(self):
        with patch.dict(protocol.RULES, max_submission_bytes=8):
            self.freeze()
            (self.folder / "unused").write_text("a")
            with self.assertRaises(ValueError):
                submission.source_tree(self.folder)
        with self.binary.open("r+b") as f:
            f.truncate(2**32 - self.script.stat().st_size + 1)
        with self.assertRaisesRegex(ValueError, "4 GiB"):
            self.freeze()
