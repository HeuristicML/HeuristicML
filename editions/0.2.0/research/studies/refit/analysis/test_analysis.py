"""Synthetic checks for the refit comparison. No evaluation files or GPU needed."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

import compare
from audit import N, changed_positions, digest
from reduce import check_metrics, counts, score

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tasks.rain import score as native


class RefitTests(unittest.TestCase):
    def test_nested_windows_can_change_pixel_seeds(self):
        rows = [dict(name=k) for k in ('c', 'a', 'd', 'b')]
        self.assertEqual(changed_positions(rows[:2], rows),
                         dict(shared_windows=2, changed_pixel_seeds=1))

    def test_histograms_match_native_at_cutoffs(self):
        codes = [0, 255] + [t + d for t in native.THRESHOLDS for d in (-1, 0, 1)]
        rng = np.random.default_rng(12)
        truth, pred = rng.choice(np.uint8(codes), size=(2, 12, 20, 20))
        hmf, sse = counts(pred, truth)
        reference = native.counts(pred, truth)
        np.testing.assert_array_equal(hmf, reference)
        self.assertEqual(sse, np.square(pred.astype(float) - truth).sum())
        raw = np.r_[hmf.sum(1).ravel(), sse]
        stats = native.metrics(reference * N, int(sse) * N, N)
        check_metrics(np.tile(raw, (N, 1)), stats)
        stats['sse_vil'] += 1
        with self.assertRaises(ValueError):
            check_metrics(np.tile(raw, (N, 1)), stats)

    def test_pooled_bootstrap_uses_same_events(self):
        a = np.zeros((N, 19), dtype=np.int64)
        a[:N//2, :18:3] = 1
        a[N//2:, 1:18:3] = 100
        b = a.copy()
        b[:, :18:3] += b[:, 1:18:3]
        b[:, 1:18:3] = 0
        b[:, -1] = np.arange(N)
        grades = compare.bootstrap({'A192': a, 'repeat': a, 'flow': b})
        gaps = compare.contrasts(grades)
        np.testing.assert_array_equal(gaps['repeat_minus_A192'], 0)
        self.assertLess(grades['A192'][0, 0], .01)  # Event-wise averaging would be about 0.5.
        rng = np.random.default_rng(compare.SEED)
        for i, draw in enumerate(rng.integers(N, size=(48, N)), 1):
            expected = score(a[draw].sum(0)) - score(b[draw].sum(0))
            np.testing.assert_array_equal(gaps['A192_minus_flow'][i], expected)

    def test_reordered_events_and_changed_truth_fail(self):
        ids = np.arange(N)
        a = np.ones((N, 19), dtype=np.int64)
        with patch.object(compare, 'ORDERED_IDS', digest(ids.tolist())):
            target = compare.validate(ids, a, None)
            with self.assertRaises(ValueError):
                compare.validate(ids[::-1], a, target)
            a[1, 1] += 1
            with self.assertRaises(AssertionError):
                compare.validate(ids, a, target)

    def test_missing_conditions_and_arithmetic_means(self):
        grades = {'A192': 20., 'B192': 17., 'B64': 15., 'C192': 12., 'C64': 13.,
                  'A0_calibrated': 14., 'A1_calibrated': 10., 'A2_calibrated': 12.,
                  'B0_calibrated': 13., 'C0_calibrated': 11.}
        contrasts = compare.contrasts(grades)
        self.assertEqual(contrasts['BC_mean_192_minus_64'], .5)
        self.assertEqual(contrasts['gap_calibrated_A_mean'], 8.)
        self.assertEqual(contrasts['gap_calibrated_BC_mean'], 2.5)
        self.assertEqual(contrasts['gap_calibrated_BC_mean_minus_A0'], -3.5)
        self.assertNotIn('repeat_minus_A192', contrasts)
        self.assertNotIn('gap_rule_BC_mean', contrasts)
        del grades['C192']
        partial = compare.contrasts(grades)
        self.assertNotIn('BC_mean_192_minus_64', partial)
        self.assertNotIn('gap_calibrated_BC_mean', partial)
        self.assertIn('gap_calibrated_B0', partial)


if __name__ == '__main__':
    unittest.main()
