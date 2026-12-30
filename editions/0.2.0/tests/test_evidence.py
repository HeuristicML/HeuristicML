"""Fail closed if selected source, billing, or checkpoint records disagree."""

import copy
import json
import unittest
from pathlib import Path

import verify


class PublicRecords(unittest.TestCase):
    def test_checked_in_records(self):
        verify.check_inventory()

    def test_reject_different_price(self):
        rows = verify.load(verify.SUITE / "preflight.json")
        for model, row in rows.items():
            with self.subTest(model=model):
                self.assertTrue(verify.ledger(model, row))
                changed = copy.deepcopy(row)
                c = next(c for c in changed["calls"] if c["usd"])
                c["usage"]["output_tokens"] += 50
                with self.assertRaisesRegex(ValueError, "price"):
                    verify.ledger(model, changed)

    def test_native_currency_and_rounding(self):
        rows = verify.load(verify.SUITE / "preflight.json")
        for model, row in rows.items():
            for field, value in (("currency", "EUR"), ("cost_nanos", -1)):
                with self.subTest(model=model, field=field):
                    changed = copy.deepcopy(row)
                    c = changed["calls"][row["verified_calls"][0]]
                    c[field] = value
                    with self.assertRaisesRegex(ValueError, "price"):
                        verify.ledger(model, changed)

    def test_checkpoint_must_link_to_the_right_source(self):
        example = next(
            (
                f
                for f in sorted((verify.ROOT / "trials").glob("*/receipt.json"))
                if any(m["source_sha256"] for m in verify.load(f)["milestones"])
            ),
            None,
        )
        if example is None:
            self.skipTest("Development export has no completed nomination")
        rec = verify.load(example)
        calls = verify.ledger(rec["model"], rec["billing"], trial=True)
        verify.selection(rec, calls)
        changed = copy.deepcopy(rec)
        last = next(m for m in reversed(changed["milestones"]) if m["source_sha256"])
        last["source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Checkpoint digest"):
            verify.selection(changed, calls)

    def test_mixed_eligibility_stays_out_of_means(self):
        rows = verify.load(verify.SUITE / "results.json")["trials"]
        model = next(iter(verify.RULES["models"]))
        a, b = [dict(r) for r in rows if r["task"] == "rain" and r["model"] == model]
        a.update(delivered=True, status="scored", score=0.0, eligibility="eligible")
        b.update(delivered=True, status="scored", score=0.9, eligibility="disputed")
        result = verify.comparison.build([a, b], {})
        cell = next(c for c in result["cells"] if c["task"] == "rain" and c["model"] == model)
        self.assertEqual(cell["scores"], [0.0, None])
        self.assertIsNone(cell["mean"])
        self.assertEqual(cell["eligible"], 1)
        self.assertEqual(cell["delivered"], 2)
