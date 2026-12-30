"""Public aggregates must preserve units and exclude per-example fields."""

from statistics import fmean, median
import unittest

from hlbench import diagnostics


class AggregateChecks(unittest.TestCase):
    def test_speech_edges_and_zero(self):
        values = [-99, -16, -14, -0.0000000000000001, 0, 1, 2, 26, 28, 100] * 300
        metrics = dict(
            n=3000, score=fmean(values), median_si_sdri=median(values), improved_mixtures=1500
        )
        aggregate = diagnostics.histogram(values, metrics)
        self.assertEqual(aggregate["negative"], 1200)
        self.assertEqual(aggregate["counts"][:2], [600, 300])
        self.assertEqual(aggregate["counts"][7:10], [300, 600, 300])
        self.assertEqual(aggregate["counts"][-1], 900)
        self.assertEqual(diagnostics.project("speech", metrics, speech=aggregate), aggregate)
        with self.assertRaises(ValueError):
            diagnostics.histogram(values, dict(metrics, score=0.1))
        for other in (
            dict(aggregate, ids=[1]),
            dict(aggregate, negative=3),
            dict(aggregate, counts=[0] * 22),
        ):
            with self.assertRaises(ValueError):
                diagnostics.project("speech", metrics, speech=other)

    def test_rank_directions_have_different_denominators(self):
        m = dict(i2t_r1=10, i2t_r5=30, i2t_r10=50, t2i_r1=5, t2i_r5=10, t2i_r10=15, score=20)
        self.assertEqual(diagnostics.project("vision", m)["hits"], [100, 300, 500, 250, 500, 750])
        with self.assertRaises(ValueError):
            diagnostics.project("vision", dict(m, i2t_r1=10.02))

    def test_precision_units_and_class_order(self):
        precisions = [80, 40, 20, 10]
        m = dict(precisions=precisions, brevity_penalty=0.9, score=0.9 * 640000**0.25)
        self.assertEqual(diagnostics.project("translation", m)["precision"], precisions)
        per_class = {k: {"ap": i} for i, k in reversed(list(enumerate(diagnostics.CLASSES)))}
        result = diagnostics.project("detection", dict(score=9.5, per_class=per_class))
        self.assertEqual(result["ap"], list(range(20)))
        with self.assertRaises(ValueError):
            diagnostics.project("translation", dict(m, score=m["score"] / 100))

    def test_eligible_only(self):
        table = dict(
            version="test",
            trials=[
                dict(status="oom", eligibility="eligible"),
                dict(status="scored", eligibility="excluded"),
                dict(status="scored", eligibility="disputed"),
            ],
        )
        self.assertFalse(diagnostics.build(None, table)["trials"])
