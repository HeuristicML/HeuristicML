"""Exercise guest recovery through the Agent's operations in disposable directories."""

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import audit, execution, protocol, records, shell, submission, workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.session = root / "sessions" / "attempt"
        self.work = root / "foreground" / "work"
        self.delivery = root / "delivery"
        self.data = root / "data"
        for path in (self.session.parent, self.work.parent, root / "background", self.data):
            path.mkdir()
        self.scope = dict(
            id="attempt",
            freeze="frozen",
            guide_sha256=submission.sha(protocol.METHODS_GUIDE),
            data=dict(public_sha256=audit.digest({}), definition_sha256=audit.digest({})),
        )
        task = {"metadata": {"heuristicml": {"entrypoints": ["run.sh"]}}}
        for module, name, value in [
            (workspace, "SESSIONS", self.session.parent),
            (workspace, "DELIVERY", self.delivery),
            (workspace, "DATA", self.data),
            (workspace, "definition", lambda _: task),
            (shell, "FOREGROUND", self.work.parent),
            (shell, "BACKGROUND", root / "background"),
            (shell, "closed", lambda: True),
            (shell, "check_access", lambda: None),
            (shell, "conditions", lambda: {"cpus": 16}),
            (execution, "check", lambda _: None),
            (audit, "sources", lambda _: {}),
        ]:
            self.enterContext(patch.object(module, name, value))
        self.enterContext(patch.object(os, "chown"))
        self.call("start")
        script = self.work / "run.sh"
        script.write_text("echo test")
        script.chmod(0o751)

    def grant(self, source, trial="original"):
        return execution.Grant(source, trial, "job", trial, "image", {})

    def close(self, source, trial="original"):
        return self.call("close", grant=vars(self.grant(source, trial)))

    def call(self, op, seq=0, **kw):
        return workspace.invoke(
            dict(op=op, seq=seq, scope=self.scope, deadline_utc=time.time() + 60, **kw)
        )

    def select(self, step=1):
        nomination = self.call("nominate", step, files=["run.sh"])
        return dict(
            self.scope,
            author_trial="original",
            active=step,
            status="delivered",
            conditions={"cpus": 16},
            submission_sha256=nomination["submission_sha256"],
            source_sha256=records.digest(submission.source_manifest(nomination)),
        )

    def test_failed_admission_and_failed_second_pause_preserve_first_copy(self):
        external = self.session.parent / "outside"
        external.write_text("outside")
        (self.work / "link").symlink_to(external)
        (self.work / "dangling").symlink_to("missing")
        self.call("pause", state_sha256="first")
        marker = self.session / "paused.json"
        original = records.read(marker)
        checkpoint = self.session / original["checkpoint"]
        self.assertEqual(original["state_sha256"], "first")
        shutil.rmtree(self.work)
        external.write_text("changed")
        with patch.object(shell, "conditions", side_effect=ValueError("admission failed")):
            with self.assertRaisesRegex(ValueError, "admission failed"):
                self.call("start")
        for _ in range(2):
            self.call("start")
            self.assertEqual(records.read(marker), original)
            self.assertEqual((self.work / "link").readlink(), external)
            self.assertEqual((self.work / "dangling").readlink(), Path("missing"))
            self.assertEqual((self.work / "run.sh").read_text(), "echo test")
        (self.work / "run.sh").write_text("next")
        with patch.object(records, "hand_back", side_effect=OSError("pause failed")):
            with self.assertRaisesRegex(OSError, "pause failed"):
                self.call("pause", state_sha256="second")
        self.assertEqual(records.read(marker), original)
        self.assertEqual((checkpoint / "work/run.sh").read_text(), "echo test")
        self.call("pause", state_sha256="second")
        self.assertFalse(checkpoint.exists())
        self.assertEqual(records.read(marker)["state_sha256"], "second")
        self.call("start")
        self.assertEqual((self.work / "run.sh").read_text(), "next")
        self.assertEqual(external.read_text(), "changed")

    def test_old_checkpoint_cannot_undo_a_new_operation(self):
        self.call("pause", state_sha256="first")
        self.call("start")
        selected = self.select()
        with self.assertRaisesRegex(ValueError, "Stale workspace"):
            self.call("start")
        self.call("start", handoff=True)
        self.close(selected)
        self.assertFalse((self.session / "paused.json").exists())

    def test_changed_checkpoint_cannot_resume(self):
        self.call("pause", state_sha256="first")
        marker = records.read(self.session / "paused.json")
        (self.session / marker["checkpoint"] / "work/run.sh").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed checkpoint"):
            self.call("start")

    def test_background_outputs_survive_lost_start_reply(self):
        output = self.session / "completed/1"
        output.mkdir()
        (output / "score").write_text("held out")
        self.call("pause", state_sha256="first")
        for _ in range(2):
            self.call("start")
            for root in (shell.FOREGROUND, shell.BACKGROUND):
                shown = root / "jobs/1"
                self.assertEqual((shown / "score").read_text(), "held out")
                # Emulate privileged guest cleanup on an unprivileged test host.
                shown.chmod(0o755)
        (output / "score").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed background"):
            self.call("start")

    def test_malformed_nomination_is_terminal_feedback(self):
        reply = self.call("nominate", 1, files=["run.sh", None])
        self.assertIn("error", reply)
        self.assertEqual(records.read(self.session / "cache/1.json")["result"], reply)
        self.assertEqual(self.select(step=2)["active"], 2)

    def test_close_after_lost_acknowledgement_does_not_reopen_author(self):
        selected = self.select()
        with patch.object(records, "hand_back", side_effect=OSError("lost")):
            with self.assertRaisesRegex(OSError, "lost"):
                self.close(selected)
        original = (self.session / "closed.json").read_bytes()
        self.assertFalse((self.delivery / "reference.json").exists())
        for _ in range(2):
            self.assertEqual(self.close(selected), {"closed": True})
        self.assertEqual(
            records.read(self.delivery / "reference.json"), self.grant(selected).reference()
        )
        with self.assertRaisesRegex(ValueError, "not open"):
            self.call("nominate", 2, files=["run.sh"])
        with self.assertRaisesRegex(ValueError, "Conflicting author closure"):
            self.close(dict(selected, author_trial="changed"))
        shutil.rmtree(self.delivery)
        self.call("start")
        self.close(selected, "second")
        self.assertEqual((self.session / "closed.json").read_bytes(), original)
        self.assertEqual(
            records.read(self.delivery / "reference.json"),
            self.grant(selected, "second").reference(),
        )
        program = self.delivery / "program/run.sh"
        self.assertEqual(program.read_text(), "echo test")
        self.assertEqual(program.stat().st_mode & 0o111, 0)
        receipt = records.read(self.delivery / "submission.json")
        self.assertEqual(receipt["execute_bits"]["run.sh"], 0o111)
        program.write_text("tampered")
        with self.assertRaisesRegex(ValueError, "Submission mismatch"):
            self.close(selected, "second")

    def test_unfinished_shell_blocks_pause_and_closure(self):
        selected = self.select()
        records.create(self.session / "cache/2.json", {"op": "shell"})
        with self.assertRaisesRegex(ValueError, "Unresolved tool call"):
            self.call("pause", state_sha256="first")
        with self.assertRaisesRegex(ValueError, "Unresolved tool call"):
            self.close(selected)
        self.assertFalse((self.session / "closed.json").exists())

    def test_refusal_closes_only_after_shutdown_and_without_delivery(self):
        refused = dict(
            self.scope,
            status="refused",
            conditions={"cpus": 16},
            source_sha256=None,
            submission_sha256=None,
            author_trial="origin",
        )
        with patch.object(shell, "closed", return_value=False):
            with self.assertRaisesRegex(ValueError, "Author still active"):
                self.close(refused)
        self.assertFalse((self.session / "closed.json").exists())
        for _ in range(2):
            self.close(refused)
        self.assertFalse((self.delivery / "program").exists())
        self.assertFalse((self.delivery / "submission.json").exists())
