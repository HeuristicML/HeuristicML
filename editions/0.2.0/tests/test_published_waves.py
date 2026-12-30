"""The first release scope is a specific set of attempts, never an arbitrary sample."""

import unittest

from hlbench import comparison
from research.studies.authoring.waves import published_trials


PAIRS = len(comparison.RULES["tasks"]) * len(comparison.RULES["models"])


def snapshot(waves):
    plan = comparison.build([], {})["trials"]
    records = []
    for row in plan:
        if row["wave"] <= waves:
            row.update(status="scored", delivered=True, eligibility="eligible", score=0.0)
            records.append(row)
    return dict(comparison.build(records, {}), published_waves=waves)


class PublishedWaves(unittest.TestCase):
    def test_first_wave_keeps_failures_and_full_plan(self):
        table = snapshot(1)
        rows = table["trials"]
        rows[0].update(status="refused", delivered=False, eligibility="unavailable", score=None)
        rows[1].update(status="oom", eligibility="excluded", score=None)
        rows[2].update(eligibility="excluded")
        table = dict(comparison.build(rows[:PAIRS], {}), published_waves=1)
        published = published_trials(table, comparison.RULES)
        self.assertEqual(len(published), PAIRS)
        self.assertEqual({r["wave"] for r in published}, {1})
        self.assertEqual(len(table["trials"]), 2 * PAIRS)
        self.assertEqual(sum(c["eligible"] for c in table["cells"]), PAIRS - 3)
        self.assertTrue(all(c["mean"] is None for c in table["cells"]))

    def test_equal_count_with_second_wave_substitution(self):
        table = snapshot(1)
        table["trials"][0] = comparison.build([], {})["trials"][0]
        table["trials"][PAIRS] = snapshot(2)["trials"][PAIRS]
        with self.assertRaisesRegex(ValueError, "Incomplete release"):
            published_trials(table, comparison.RULES)

    def test_out_of_scope_and_unfinished_rows(self):
        for i, edit in [
            (PAIRS, {"usd": 0.5}),
            (PAIRS, {"status": "refused"}),
            (0, {"status": "evaluating"}),
            (0, {"eligibility": "pending"}),
            (0, {"score": None}),
            (0, {"wave": 2}),
        ]:
            with self.subTest(index=i, edit=edit):
                table = snapshot(1)
                table["trials"][i].update(edit)
                with self.assertRaises(ValueError):
                    published_trials(table, comparison.RULES)

    def test_incomplete_or_duplicate_plan(self):
        for replacement in [[], [snapshot(1)["trials"][0]]]:
            table = snapshot(1)
            table["trials"][-1:] = replacement
            with self.assertRaises(ValueError):
                published_trials(table, comparison.RULES)

    def test_no_implicit_downgrade(self):
        for waves in (True, 0, 1.0, "1", 3, None, 2):
            with self.subTest(waves=waves), self.assertRaises(ValueError):
                published_trials(dict(snapshot(1), published_waves=waves), comparison.RULES)
        first = snapshot(1)
        del first["published_waves"]
        with self.assertRaises(ValueError):
            published_trials(first, comparison.RULES)
        both = snapshot(2)
        self.assertEqual(len(published_trials(both, comparison.RULES)), 2 * PAIRS)
        self.assertTrue(all(c["mean"] == 0 for c in both["cells"]))
        del both["published_waves"]
        self.assertEqual(len(published_trials(both, comparison.RULES)), 2 * PAIRS)
