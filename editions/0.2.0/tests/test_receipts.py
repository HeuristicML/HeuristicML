"""Check source-only follow-ups and rejection of inconsistent replay receipts."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hlbench.agent import seed_detector
from hlbench.api import dump
from hlbench.box import sha, tree
from hlbench.report import verify_replay


class Receipts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.trial = self.root / "trial"
        self.src = self.trial / "solution"
        self.src.mkdir(parents=True)
        (self.src / "run.sh").write_text("echo OK\n")
        self.sub = {"files_sha256": tree(self.src)}
        dump(self.trial/"submission.json", self.sub)
        dump(self.trial/"config.json", {"args":{"task":"detection"}})
        self.args = Namespace(svm_replacement="trial", task="detection",
                              campaign=self.root, exclude_coordinate_gradient=True)

    def test_only_source(self):
        (self.trial / "trace.jsonl").write_text("private event")
        with patch("hlbench.agent.bridge", return_value=dict(exit=0)) as send:
            setup = seed_detector(self.args)
        self.assertEqual(setup["files_sha256"], self.sub["files_sha256"])
        command = send.call_args.kwargs["command"]
        self.assertNotIn("trace.jsonl", command)
        self.assertNotIn("private event", command)
        self.assertIn("run.sh", command)
        self.args.exclude_coordinate_gradient = False
        with self.assertRaises(ValueError):
            seed_detector(self.args)

    def test_changed_source(self):
        (self.src / "fit.py").write_text("x=2")
        with self.assertRaises(ValueError):
            seed_detector(self.args)

    def test_replay(self):
        p = self.trial / "evaluation"
        p.mkdir()
        dump(p/"manifest.json", {"split":"example"})
        dump(p/"metrics.json", {"score":0.5, "metric":"test", "n":1})
        stages = [dict(phase=phase, exit=0, timeout=False, oom=False, image=phase,
                       elapsed_s=5, usage={"cpu_s":7}) for phase in ["solve","score"]]
        run = dict(status="scored", manifest_sha256=sha(p/"manifest.json"),
                   solver_image="solve",judge_image="score",source_sha256=tree(self.src),
                   task="detection",steps=stages)
        dump(p/"run.json",run)
        self.assertEqual(verify_replay(p,self.sub)["cpu_s"],7)
        for edit in [dict(solver_image="other"),dict(steps=stages[:1]),dict(status="failed"),
                     dict(steps=stages[::-1]),dict(manifest_sha256="bad"),dict(source_sha256={})]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                dump(p/"run.json",{**run,**edit})
                verify_replay(p,self.sub)


if __name__ == "__main__":
    unittest.main()
