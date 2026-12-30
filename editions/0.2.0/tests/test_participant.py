"""External model transport, the shared controller and a separate key-free Docker replay."""

import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import box, classics, judge, participant, protocol, report
from hlbench.transport import TimeExpired, read


def response(name="shell", arguments=None, **changes):
    call = dict(id="call", name=name, arguments=arguments or {"command": "first", "seconds": 0})
    return (
        dict(
            model="custom",
            effort="high",
            calls=[call],
            status="completed",
            usage={"input_tokens": 50, "output_tokens": 7},
            usd=0,
        )
        | changes
    )


def nominate(method, **changes):
    return response(
        "nominate",
        dict(
            files=["run.sh"],
            approach=method,
            compliance="counts",
            development="synthetic",
            limitations="small",
        ),
        **changes,
    )


class Script:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.events = []

    def send(self, event, deadline):
        self.events.append(event)

    def receive(self, deadline):
        item = next(self.answers, None)
        if isinstance(item, Exception):
            raise item
        if item is None:
            raise participant.AdapterError("disconnected")
        return {"turn": len(self.events)} | item


class Bridge(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.out = self.root / "attempt"
        self.data = self.root / "data"
        self.args = argparse.Namespace(
            task="translation",
            provider="local",
            model="custom",
            effort="high",
            out=self.out,
            data=self.data,
            image=None,
            synthetic=False,
            budget_usd=0,
            reserve_usd=0,
        )
        image = patch.object(box, "image_id", return_value="sha256:" + "a" * 64)
        image.start()
        self.addCleanup(image.stop)
        participant.synthetic(self.data, None)
        # Exercise the full prepared-data branch on a tiny known test manifest.
        pilot = patch.dict(judge.PILOT, translation=box.sha(self.data / "manifest.json"))
        pilot.start()
        self.addCleanup(pilot.stop)
        runner = patch.object(box, "execute", side_effect=self.execute)
        self.runner = runner.start()
        self.addCleanup(runner.stop)

    def execute(self, image, command, mounts, seconds):
        self.assertEqual(
            set(mounts), {"/data/train", "/data/dev", "/work", "/output", "/hl-command.sh"}
        )
        self.assertEqual(seconds, 900)
        command_text = mounts["/hl-command.sh"][0].read_text()
        (mounts["/work"][0] / "run.sh").write_text(command_text)
        return dict(
            exit=0,
            elapsed_s=1,
            usage={"cpu_s": 0.5},
            image=image,
            output=(self.data / "train/reference.en").read_text(),
        )

    def drive(self, *answers):
        self.script = Script(answers)
        before = classics.funded_once
        with contextlib.redirect_stderr(io.StringIO()):
            state = participant.run(self.args, self.script)
        self.assertIs(classics.funded_once, before)
        self.assertEqual(state, read(self.out / "state.json"))
        return state

    def test_shared_feedback_replacement_restore_and_replay_handoff(self):
        state = self.drive(
            response(),
            nominate("initial"),
            response(arguments={"command": "second"}),
            nominate("revision"),
            response("restore", {"snapshot": 2}),
            response("finish", {"snapshot": 2}),
        )
        events = self.script.events
        self.assertTrue(events[0]["reset"])
        self.assertFalse(events[1]["reset"])
        self.assertEqual(events[0]["message"]["text"], protocol.prompt("translation"))
        self.assertEqual(events[0]["tools"], protocol.TOOLS)
        self.assertEqual(events[0]["limit"], 65536)
        self.assertIn("[withheld dataset text", str(events[1]))
        self.assertNotIn("one two three four", str(events))
        self.assertNotIn(str(self.root), str(events))
        self.assertNotIn("files_sha256", str(events))
        self.assertEqual(events[-1]["type"], "end")
        self.assertEqual(events[-1]["snapshot"], 2)
        self.assertEqual(state["dev_cpu_s"], 1)
        self.assertEqual([x["snapshot"] for x in state["milestones"]], [2] * 4)
        sub = read(self.out / "submission.json")
        self.assertEqual(sub["statement"]["approach"], "initial")
        self.assertEqual((self.out / "solution/run.sh").read_text(), "first")
        self.assertEqual(sub["files_sha256"], box.tree(self.out / "solution"))
        self.assertEqual(sub["source_sha256"], state["nominations"]["2"]["source_sha256"])
        self.assertEqual(
            judge.fingerprint("translation", self.data), read(self.out / "fingerprint.json")
        )
        freeze = read(self.out / "freeze.json")
        self.assertEqual(freeze["prompt_sha256"], box.sha(self.out / "prompt.md"))
        self.assertEqual(protocol.digest(freeze), sub["freeze"])
        self.assertFalse(freeze["verified"])
        self.assertFalse((self.out / "evaluation").exists())
        with self.assertRaises(FileExistsError):
            self.drive()

    def test_invalid_generations_rollover_and_refusal(self):
        state = self.drive(
            response(calls=response()["calls"] * 2),
            response(arguments={"command": "bad", "image": "override"}),
            response(status="incomplete"),
            response("finish", {"snapshot": 2}, usage={"input_tokens": 799999, "output_tokens": 1}),
            response(status="refused"),
        )
        self.runner.assert_not_called()
        self.assertEqual(state["turns"], 5)
        self.assertEqual(state["status"], "refused")
        self.assertFalse(state["delivered"])
        self.assertEqual(state["rollovers"], [3, 4])
        for step in (3, 4):
            event = self.script.events[step]
            self.assertTrue(event["reset"])
            self.assertIn("Context rollover.", event["message"]["text"])
        self.assertFalse((self.out / "submission.json").exists())

    def test_disconnect_preserves_explicit_nomination_and_charge_hold(self):
        self.args.budget_usd, self.args.reserve_usd = 2, 0.5
        state = self.drive(
            response(usd=0.1),
            nominate("first", usd=0.2),
            response(arguments={"command": "unnominated"}, usd=0.1),
        )
        self.assertEqual((state["usd"], state["held_usd"]), (0.4, 0.5))
        self.assertEqual((state["status"], state["reason"]), ("interrupted", "disconnected"))
        self.assertEqual((self.out / "solution/run.sh").read_text(), "first")

    def test_funding_stop_before_next_request(self):
        self.args.budget_usd, self.args.reserve_usd = 0.5, 0.5
        state = self.drive(response(usd=0.1))
        self.assertEqual(state["reason"], "funding_interrupted")
        self.assertEqual([e["type"] for e in self.script.events], ["generate", "end"])

    def test_excess_charge_records_cost_and_stops_before_tool(self):
        self.args.budget_usd, self.args.reserve_usd = 2, 0.5
        state = self.drive(response(usd=0.7))
        self.assertEqual(state["reason"], "charge_exceeded_reservation")
        self.assertEqual(state["usd"], 0.7)
        self.runner.assert_not_called()

    def test_free_attempt_reports_unexpected_charge(self):
        state = self.drive(response(usd=0.01))
        self.assertEqual(state["reason"], "unexpected_charge")
        self.assertEqual(state["usd"], 0.01)
        self.assertEqual(state["unreserved_usd"], 0.01)
        self.runner.assert_not_called()

    def test_repeated_receipt_never_repeats_shell(self):
        state = self.drive(response(), response(turn=1))
        self.assertEqual((state["turns"], state["reason"]), (1, "identity_mismatch"))
        self.runner.assert_called_once()

    def test_generation_deadline_selects_previous_nomination(self):
        state = self.drive(response(), nominate("first"), TimeExpired())
        self.assertEqual((state["reason"], state["active"], state["turns"]), ("deadline", 2, 2))

    def test_receipt_errors_fail_closed(self):
        for i, invalid in enumerate(
            [
                {"turn": True},
                {"model": "wrong"},
                {"effort": "low"},
                {"usd": -1},
                {"usage": {"input_tokens": 5, "output_tokens": 65537}},
                {"usage": {}},
                {"status": "open"},
                {"calls": [{}]},
                {"authorization": "unexpected"},
            ]
        ):
            with self.subTest(invalid=invalid):
                self.out = self.args.out = self.root / str(i)
                state = self.drive(response(**invalid))
                self.assertEqual(state["status"], "interrupted")
                self.assertFalse(state["delivered"])
        self.runner.assert_not_called()

    def test_dataset_integrity_before_prompt(self):
        with self.assertRaises(ValueError):
            self.args.out = self.data / "train/attempt"
            self.drive()
        self.args.out = self.out
        (self.data / "private/reference.en").write_text("changed")
        with self.assertRaisesRegex(judge.GateError, "Changed corpus"):
            self.drive()
        self.assertFalse(self.script.events)


class Framing(unittest.TestCase):
    def test_partial_input_cannot_extend_a_deadline(self):
        r, w = os.pipe()
        self.addCleanup(os.close, r)
        self.addCleanup(os.close, w)
        pipe = participant.Pipe(r, w)
        os.write(w, b'{"a":')
        with self.assertRaises(TimeExpired):
            pipe.receive(time.time() + 0.05)
        os.write(w, b'1}\n{"b":2}\nNaN\n')
        self.assertEqual(pipe.receive(time.time() + 2), {"a": 1})
        self.assertEqual(pipe.receive(time.time() + 2), {"b": 2})
        with self.assertRaises(participant.AdapterError):
            pipe.receive(time.time() + 2)
        with self.assertRaises(TimeExpired):
            pipe.send({"body": "x" * 2_000_000}, time.time() + 0.05)
        self.assertTrue(os.get_blocking(w))


@unittest.skipUnless(os.environ.get("HL_DOCKER_TEST"), "set HL_DOCKER_TEST=1 on Docker host")
class Demo(unittest.TestCase):
    def exercise(self, out, *extra):
        image = os.environ.get("HL_WORKSPACE_TEST_IMAGE", box.IMAGE)
        proc = subprocess.run(
            [
                sys.executable,
                "examples/participant/demo.py",
                "--out",
                out,
                "--image",
                image,
                *extra,
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return read(out / "state.json")

    def test_key_free_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo"
            state = self.exercise(out)
            self.assertEqual((state["active"], state["turns"]), (2, 6))
            self.assertEqual(set(state["nominations"]), {"2", "4"})
            self.assertEqual(state["usd"], 0)
            self.assertTrue(read(out / "fingerprint.json")["synthetic"])
            self.assertEqual(read(out / "turns/5/observation.json")["result"]["restored"], 2)
            grade = report.verify_replay(out / "evaluation", read(out / "submission.json"))
            self.assertEqual((grade["metric"], grade["n"]), ("BLEU", 2))
            self.assertAlmostEqual(grade["score"], 100.0)

    @unittest.skipUnless(
        os.environ.get("HL_PARTICIPANT_TEST_DATA"), "provide prepared IWSLT14 pilot"
    )
    def test_prepared_dataset_without_grading(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "trial"
            state = self.exercise(out, "--data", os.environ["HL_PARTICIPANT_TEST_DATA"])
            self.assertEqual(state["reason"], "finished")
            self.assertEqual(read(out / "fingerprint.json")["n"], 6750)
            self.assertFalse((out / "evaluation").exists())


if __name__ == "__main__":
    unittest.main()
