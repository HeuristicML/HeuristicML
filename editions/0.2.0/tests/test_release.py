"""Reject contradictions in the actual edition even with a regenerated inventory."""

import copy
import unittest
from unittest.mock import patch

import verify


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = verify.load(verify.SUITE / "freeze.json")
        cls.rows = {r["id"]: r for r in verify.load(verify.SUITE / "results.json")["trials"]}

    def example(self, *, task=None, delivered=True, scored=False, milestones=False):
        for row in self.rows.values():
            if row["delivered"] is not delivered or (task and row["task"] != task):
                continue
            if (scored and row["status"] != "scored") or (milestones and not row["milestones"]):
                continue
            return row["id"]
        self.skipTest("No matching receipt in this export")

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
        name = self.example(scored=True)
        for changes in [
            dict(timeout=True, exit=137, oom=True),
            dict(cpu_s=-1),
            dict(elapsed_s=-1),
            dict(phase="decode"),
        ]:
            with self.subTest(changes=changes):
                self.reject(name, lambda r, _: r["gate"]["steps"][0].update(changes))
        self.reject(name, lambda r, _: r["gate"].pop("predictions_sha256"))

    def test_compression(self):
        self.reject(
            self.example(task="compression", scored=True),
            lambda r, _: r["gate"].update(bits_per_byte_with_submission=-1),
        )

    def test_gallery(self):
        self.reject(self.example(task="vision"), lambda r, _: r["gate"].update(permutation_sha256="wrong"))

    def test_milestones(self):
        for key in ("turns", "dev_cpu_s", "usd", "held_usd", "carried_forward"):
            def change(r, row):
                for ref in (r, row):
                    mark = ref["milestones"][-1]
                    mark[key] = not mark[key] if key == "carried_forward" else mark[key] + 1

            with self.subTest(field=key):
                self.reject(self.example(milestones=True), change)

    def test_non_delivery(self):
        self.reject(self.example(delivered=False), lambda _, row: row.update(replay_cpu_s=1))

    def test_review(self):
        self.reject(self.example(), lambda _, row: row.update(reason="changed"))
        self.reject(self.example(), lambda r, _: r["review"].pop("evidence"))

    def test_billing(self):
        def duplicate(r, row):
            b = r["billing"]
            b["calls"].append(dict(next(c for c in b["calls"] if "usage" in c)))
            b["requests"] += 1
            b["metered"] += 1

        self.reject(self.example(), duplicate)

    def test_failed_generation_cannot_nominate(self):
        def fail(r, row):
            turn = r["active"]
            event = r["events"][turn - 1]
            self.assertEqual(event["op"], "nominate")
            call = next(c for c in r["billing"]["calls"] if c["turn"] == turn and "usage" in c)
            event["status"] = call["status"] = "failed"
            r["interrupted_steps"] += 1

        self.reject(self.example(), fail)
