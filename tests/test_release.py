"""Catch contradictory receipts even if a new inventory was generated with them."""

import copy
import unittest
from unittest.mock import patch

import verify


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = verify.load(verify.SUITE / "freeze.json")
        cls.rows = {r["id"]: r for r in verify.load(verify.SUITE / "results.json")["trials"]}

    def reject(self, ident, edit):
        row = copy.deepcopy(self.rows[ident])
        path = verify.ROOT / "trials" / ident / "receipt.json"
        receipt = verify.load(path)
        original = verify.load
        verify.record(row, self.manifest)
        edit(receipt, row)

        def changed(p):
            return receipt if p == path else original(p)

        with patch.object(verify, "load", changed):
            with self.assertRaises((KeyError, ValueError)):
                verify.record(row, self.manifest)

    def test_replay(self):
        for changes in [
            dict(timeout=True, exit=137, oom=True),
            dict(cpu_s=1.0),
            dict(elapsed_s=0.25),
            dict(phase="decode"),
        ]:
            with self.subTest(changes=changes):
                self.reject(
                    "carbon-compression-1", lambda r, _: r["gate"]["steps"][0].update(changes)
                )
        self.reject("carbon-compression-1", lambda r, _: r["gate"].pop("predictions_sha256"))
        self.reject(
            "carbon-compression-1",
            lambda r, _: r["gate"].update(bits_per_byte_with_submission=0.1),
        )
        self.reject("carbon-vision-1", lambda r, _: r["gate"].update(permutation_sha256="0" * 64))

    def test_milestones(self):
        for k, value in (
            ("turns", 0),
            ("dev_cpu_s", 0),
            ("usd", 0),
            ("held_usd", 1),
            ("carried_forward", False),
        ):

            def change(r, row):
                for ref in (r, row):
                    ref["milestones"][-1][k] = value

            with self.subTest(field=k):
                self.reject("carbon-speech-1", change)

    def test_non_delivery_and_review(self):
        self.reject("opus-compression-1", lambda _, row: row.update(replay_cpu_s=1))
        self.reject("carbon-compression-1", lambda _, row: row.update(reason="finished"))
        self.reject("carbon-speech-1", lambda r, _: r["review"].pop("evidence"))

    def test_billing(self):
        def duplicate(r, row):
            b = r["billing"]
            b["calls"].append(dict(b["calls"][0], turn=333, usd=0))
            b["requests"] += 1

        self.reject("carbon-speech-1", duplicate)

    def test_failed_generation_cannot_nominate(self):
        def fail(r, row):
            turn = r["active"]
            event = r["events"][turn - 1]
            self.assertEqual(event["op"], "nominate")
            call = next(c for c in r["billing"]["calls"] if c["turn"] == turn and "usage" in c)
            event["status"] = call["status"] = "failed"
            r["interrupted_steps"] += 1

        self.reject("carbon-speech-1", fail)
