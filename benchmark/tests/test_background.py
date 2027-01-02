"""D056 tool contract, isolation and metering."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from hlbench import authoring, background, compaction, protocol


def invoke(name, **args):
    return protocol.action(
        {"status": "completed", "calls": [{"name": name, "arguments": args}]}, 12.5, 1
    )


class Contract(unittest.TestCase):
    def test_schema_and_no_implicit_background(self):
        self.assertEqual(
            {t["name"] for t in protocol.TOOLS}, {"shell", "job", "nominate", "restore", "finish"}
        )
        self.assertFalse(invoke("shell", command="echo")[0]["background"])
        self.assertEqual(
            invoke("shell", command="echo", background=True, seconds=300)[0],
            dict(op="shell", command="echo", seconds=12, background=True),
        )
        self.assertIsNone(invoke("shell", command="echo", background=1)[0])
        for job_id, action, seconds in [
            (True, "status", 0),
            (-1, "wait", 0),
            (1, "write", 0),
            (1, "wait", False),
            (1, "cancel", 5),
            (1, "wait", 3601),
        ]:
            self.assertIsNone(invoke("job", id=job_id, action=action, seconds=seconds)[0])
        self.assertEqual(invoke("job", id=1, action="wait", seconds=0)[0]["action"], "wait")

    def test_compaction_retains_live_job_without_private_metadata(self):
        state = authoring.initial("test", "fixture", "vision", 1, "fixture")
        state["background_jobs"]["3"] = {
            "id": 3,
            "status": "running",
            "elapsed_s": 12,
            "source_sha256": "source",
            "resource_receipt": "private",
            "request_sha256": "internal",
        }
        memory = {"recent": [], "summary": ""}
        message, _ = compaction.rebuild("Instructions", memory, state, 10, None, {})
        self.assertIn('"background_job"', message["text"])
        self.assertIn('"source"', message["text"])
        self.assertNotIn("private", message["text"])
        self.assertNotIn("internal", message["text"])

    def test_passive_completion_counted_once(self):
        state = authoring.initial("test", "fixture", "speech", 1, "fixture")
        state["background_jobs"]["2"] = {"status": "running", "id": 2, "source_sha256": "sha"}

        link = Mock()
        link.call.return_value = {
            "receipts": {
                "2": {
                    "id": 2,
                    "status": "completed",
                    "source_sha256": "sha",
                    "usage": {"cpu_s": 7.1},
                    "elapsed_s": 5.5,
                    "resource_receipt": "hidden",
                    "output": "a" * 3000,
                }
            }
        }
        authoring._collect(link, state)
        authoring._collect(link, state, stop=True)
        self.assertEqual(link.call.call_count, 1)
        self.assertEqual(
            (state["background_s"], state["dev_cpu_s"], state["unknown_cpu_steps"]), (5.5, 7.1, 0)
        )
        info = background.context(state)
        self.assertEqual(len(info["job_notifications"][0]["output"]), 2000)
        self.assertNotIn("hidden", json.dumps(info))
        self.assertNotIn("background_job", info)

    def test_partial_output_and_masking(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "live.log").write_bytes(b"speaker 123-44-0001\nunfinished 456")
            text, flags = background._tail(root, {"feedback": {"ids": r"\d+-\d+-\d{4}"}})
            self.assertEqual(text, "speaker [ID]")
            self.assertEqual(flags["id"], 1)
