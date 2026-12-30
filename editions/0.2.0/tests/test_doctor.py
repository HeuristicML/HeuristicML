import json
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import doctor


class Doctor(unittest.TestCase):
    def setUp(self):
        lock = (Path(__file__).resolve().parents[1] / "requirements.lock").read_text()
        versions = dict(line.lower().split("==") for line in lock.splitlines() if "==" in line)
        self.env = dict(
            os="Linux",
            python="3.11.9",
            network=["lo"],
            routes=0,
            packages=versions,
            utilities={"g++": True, "xz": True},
            fftw3f=True,
            arch="x86_64",
            avx2=True,
        )
        self.engine = dict(os="linux", cpus=4, bytes=16 * 1024**3)

    def test_drift_and_missing_lean_image(self):
        assess = lambda: doctor.diagnose(self.engine, self.env, 10**11, None, "rain")
        self.assertTrue(assess()["ready"])
        self.assertFalse(
            doctor.diagnose(self.engine, self.env, 10**11, None, "compression")["ready"]
        )
        self.env["packages"]["numpy"] = "bad"
        self.assertEqual(assess()["mismatches"], ["numpy"])

    def test_false_loopback_and_low_memory(self):
        self.engine["bytes"] = 7 * 1024**3
        self.env["network"].append("eth0")
        r = doctor.diagnose(self.engine, self.env, 10**11, None, None)
        self.assertFalse(r["ready"])
        self.assertEqual(len(r["problems"]), 2)

    def test_inspection_is_offline_and_without_mounts(self):
        with patch.object(
            doctor, "docker", side_effect=["image-hash", json.dumps(self.env)]
        ) as run:
            self.assertEqual(doctor.inspect("tag")["id"], "image-hash")
            cmd = run.call_args.args
            self.assertIn("--network=none", cmd)
            self.assertIn("--pull=never", cmd)
            self.assertNotIn("-v", cmd)
            self.assertNotIn("--mount", cmd)
