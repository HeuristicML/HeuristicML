"""Controller invariants with synthetic receipts and no network calls."""

import concurrent.futures
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from hlbench import classics as c, transport as t, protocol as p, carbon, opus
from hlbench.funding import Account, Book, CreditLimit, money
from hlbench.comparison import build


def reply(name="shell", args=None, **extra):
    result = dict(
        role="assistant",
        model="gpt-6.3-astra",
        effort="max",
        status="completed",
        raw={"id": "resp_test", "tier": "default"},
        text="",
        usage=dict(
            input_tokens=1100,
            cached_tokens=0,
            cache_write_tokens=1024,
            output_tokens=128,
            reasoning_tokens=50,
        ),
        calls=[dict(name=name, id="test", arguments=args or {})],
    )
    result.update(extra)
    return result


def nom(filename="run.sh"):
    return reply(
        "nominate",
        dict(
            files=[filename],
            approach="baseline",
            compliance="counts",
            limitations="synthetic",
            development="tiny",
        ),
    )


class Link:
    config = {}

    def call(self, seq, op):
        if not seq:
            return dict(image="fixed", manifest_sha256="abc")
        if op["op"] == "nominate":
            return dict(snapshot=seq, files_sha256={"run.sh": str(seq) * 64})
        if op["op"] == "restore":
            return dict(restored=op["snapshot"], files_sha256={"run.sh": str(op["snapshot"]) * 64})
        if "deadline_utc" not in op:
            raise AssertionError("missing time bound")
        return dict(exit=0, elapsed_s=1, usage={"cpu_s": 2})


class TestProtocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = Book(self.root)
        self.acct = Account("A", "A", money(100), "synthetic")
        self.fp = dict(image_id="fixed", manifest_sha256="abc")

    def drive(self, link=None):
        return c.develop(
            link=link or Link(),
            book=self.book,
            acct=self.acct,
            folder=self.root,
            trial="unit",
            model="astra",
            task="rain",
            wave=1,
            config_hash="test",
            fp=self.fp,
            message="test",
        )

    def test_full_lifecycle(self):
        scripted = [
            reply(args=dict(command="pwd", seconds=0)),
            nom(),
            nom(),
            reply("restore", dict(snapshot=2)),
            reply("finish", dict(snapshot=3)),
            reply("finish", dict(snapshot=2)),
        ]
        with patch.object(t.astra, "generate", side_effect=scripted) as model:
            result = self.drive()
            self.assertEqual(self.drive(), result)
            self.assertEqual(model.call_count, 6)
        self.assertEqual(result["turns"], 6)
        self.assertEqual(result["active"], 2)
        self.assertEqual(result["dev_cpu_s"], 2)
        self.assertEqual(result["invalid_steps"], 1)
        self.assertEqual([r["snapshot"] for r in result["milestones"]], [2] * 4)
        self.assertTrue(all(r["carried_forward"] for r in result["milestones"]))
        self.assertEqual(len(self.book.rows()), 6)

    def test_timing_rules(self):
        state = c.initial("unit", "astra", "rain", 1, "test")
        state["turns"] = 1
        r = {"snapshot": 1, "files_sha256": {"run.sh": "old"}}
        op, err = p.action(nom(), 1000, None)
        self.assertIsNone(err)
        c.record_action(state, 1, op, r, nom(), 1799, [])
        state["turns"] = 2
        c.record_action(
            state, 2, op, dict(snapshot=2, files_sha256={"run.sh": "next"}), nom(), 3601, []
        )
        reason = c.record_action(
            state, 3, op, dict(snapshot=3, files_sha256={"run.sh": "late"}), nom(), 10801, []
        )
        self.assertEqual(reason, "deadline")
        self.assertEqual(state["active"], 2)
        self.assertEqual([x["snapshot"] for x in state["milestones"]], [1, 1, 2, 2])

    def test_guardrails(self):
        for req, left, expected in [(0, 3000, 900), (3600, 4000, 3600), (3200, 419.9, 419)]:
            op, _ = p.action(reply(args=dict(command="true", seconds=req)), left, None)
            self.assertEqual(op["seconds"], expected)
        for request in [
            reply(calls=[]),
            reply(calls=nom()["calls"] * 2),
            reply("shell", dict(seconds=300, command="true", data="bad")),
            reply("shell", dict(seconds=1.5, command="true")),
            nom("a") | {"status": "incomplete"},
            reply("finish", dict(snapshot=2)),
        ]:
            self.assertIsNone(p.action(request, 3600, None)[0])
        self.assertIsNone(p.action(reply(args={"command": "true"}), 0.1, None)[0])

    def test_no_late_request(self):
        with patch.object(t.astra, "generate") as model, self.assertRaises(t.TimeExpired):
            t.funded_once(
                self.book,
                self.acct,
                "unit",
                1,
                self.root / "late",
                "astra",
                [dict(role="user", text="test")],
                deadline=time.time() - 1,
            )
        model.assert_not_called()
        self.assertFalse(self.book.rows())

    def test_pool_collision(self):
        def try_call(index):
            a = Account(f"k{index}", "shared", money(2), "test")
            try:
                return self.book.reserve(a, str(index), 1, 0.25)
            except CreditLimit:
                return None

        with concurrent.futures.ThreadPoolExecutor(18) as jobs:
            result = list(jobs.map(try_call, range(18)))
        self.assertEqual(sum(bool(v) for v in result), 8)
        self.assertEqual(self.book.totals()["shared"]["held_usd"], 2)
        one = next(v for v in result if v)
        self.book.settle(one, None, "hold", {})
        self.assertIsNone(try_call(19))
        self.book.settle(one, 0, "rejected", {})
        self.assertTrue(try_call(19))

    def test_identity_and_cost(self):
        with patch.object(t.astra, "generate", return_value=reply(effort="low")):
            with self.assertRaisesRegex(RuntimeError, "identity"):
                self.drive()
        self.assertGreater(self.book.totals()["A"]["held_usd"], 0)
        with self.assertRaisesRegex(RuntimeError, "review"):
            self.book.reserve(self.acct, "next", 1, 2)
        self.assertFalse(t.verified("opus", reply(model=opus.MODEL, raw={"speed": "fast"})))
        self.assertFalse(
            t.verified(
                "carbon",
                reply(model=carbon.MODEL, effort="high", raw={"service_tier": "priority"}),
            )
        )

    def test_disconnected_poll(self):
        paid = []

        def api(key, history, tools, limit, save, resume):
            if not resume:
                paid.append(1)
                save({"id": "resp_test"})
                raise t.astra.ProviderError("poll", retryable=True)
            return reply(status="refused", calls=[])

        with patch.object(t.astra, "generate", side_effect=api), patch.object(c.time, "sleep"):
            result = self.drive()
        self.assertEqual(len(paid), 1)
        self.assertEqual(result["status"], "refused")
        self.assertEqual(len(self.book.rows()), 1)
        self.assertEqual(result["held_usd"], 0)

    def test_hold_unacknowledged_post(self):
        turn = self.root / "turns/1/call-0"
        with (
            patch.object(t.astra, "generate", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.drive()
        self.assertTrue((turn / "intent.json").exists())
        with (
            patch.object(t.astra, "generate") as again,
            self.assertRaisesRegex(c.Infrastructure, "unknown_post"),
        ):
            self.drive()
        again.assert_not_called()
        self.assertEqual(len(self.book.rows()), 1)
        self.assertGreater(self.book.totals()["A"]["held_usd"], 0)

    def test_rollover(self):
        with patch.object(
            t.astra,
            "generate",
            side_effect=[reply(status="incomplete"), nom(), reply("finish", dict(snapshot=2))],
        ):
            state = self.drive()
        self.assertEqual(state["rollovers"], [1])
        h = c._history(self.root, state, "test")
        self.assertIn("Context rollover", h[0]["text"])
        self.assertEqual(len(h), 5)

    def test_missing_and_excluded_rows(self):
        a = dict(
            id="luna-rain-1",
            model="luna",
            task="rain",
            wave=1,
            score=0.0,
            status="scored",
            eligibility="eligible",
            delivered=True,
        )
        b = dict(a, id="luna-rain-2", wave=2, eligibility="excluded", score=0.8)
        report = build([a, b], {})
        self.assertEqual(len(report["trials"]), 2 * len(report["cells"]))
        cell = next(x for x in report["cells"] if x["task"] == "rain" and x["model"] == "luna")
        self.assertEqual(cell["scores"], [0.0, None])
        self.assertIsNone(cell["mean"])
        self.assertEqual(cell["delivered"], 2)
        self.assertRaises(ValueError, build, [a, a], {})


if __name__ == "__main__":
    unittest.main()
