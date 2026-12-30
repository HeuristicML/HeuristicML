"""Public module commands should also work through the short CLI."""

import subprocess
import sys
import unittest


class Commands(unittest.TestCase):
    def test_public_help(self):
        for cmd in (
            "",
            "doctor",
            "prepare",
            "judge",
            "judge fingerprint",
            "judge replay",
            "classics",
            "classics freeze",
            "participant",
        ):
            with self.subTest(cmd=cmd):
                process = subprocess.run(
                    [sys.executable, "-B", "-m", "hlbench", *cmd.split(), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertIn("usage:", process.stdout.lower())
                if cmd:
                    self.assertIn("python3 -m hlbench " + cmd, process.stdout)
