"""CPU-only tests in the independent neural environment."""
from fractions import Fraction
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import grade as grader
from calibrate import best_ratio, calibrate, forecast
from fit import CUTS, THRESHOLDS, Decisions, pool
from grade import assignments, summarize
from protocol import READOUTS, choose
from score import counts


class ControlTests(unittest.TestCase):
    def test_grader_constructs_ordinary_parameters(self):
        # Changing the mode at construction broke all 17 dev replays.
        class Checked(Exception):
            pass

        def check_mode(config):
            self.assertFalse(torch.is_inference_mode_enabled())
            raise Checked

        info = dict(run='A0', config='dummy', weights=grader.WEIGHTS,
                    rule_cuts=grader.CUTS, environment={})
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
                grader, read=lambda _: info, verify_fit=lambda _: None,
                labels=lambda *_: {}, sha=lambda _: 'dummy', environment=lambda: {},
                network=check_mode):
            with self.assertRaises(Checked):
                grader.grade(Path(tmp), Path(tmp), Path(tmp))

    def test_ratio_against_exhaustive_choices(self):
        rng = np.random.default_rng(10)
        for n in (0, 3, 500000):
            for _ in range(12):
                h = rng.integers(0, n + 1, size=(3, 2, 6))
                def calculate(cuts):
                    hits = sum(int(h[k, 1, c + 1:].sum()) for k, c in enumerate(cuts))
                    fa = sum(int(h[k, 0, c + 1:].sum()) for k, c in enumerate(cuts))
                    return Fraction(10000 * hits, 10000 * (int(h[:, 1].sum()) + fa) + 1)
                choices = itertools.product(range(5), repeat=3)
                best = max(choices, key=lambda cuts: (calculate(cuts), cuts))
                np.testing.assert_array_equal(best_ratio(h), best)

    def test_full_grid_bounds(self):
        hist = np.zeros((12, 2, 1002), dtype=np.int64)
        hist[:, 1, 200] = 32 * 384 ** 2 - 1
        hist[:, 0, 199] = 1
        np.testing.assert_array_equal(best_ratio(hist), np.full(12, 199))
        with self.assertRaises(ValueError):
            best_ratio(hist * 10)

    def test_strict_cut_and_forced_events(self):
        p = torch.tensor([[[[[.9, .5], [.1, .6], [.5, .5], [.6, .1]]]]])
        y = torch.tensor([[[[0, 10, 0, 0]]]])
        cuts = calibrate(p, y, (5, 10), steps=10)
        self.assertEqual(cuts, [[1.0, 0.5]])
        output = torch.cat([p, torch.zeros_like(p[..., :1])], -1)
        self.assertEqual(forecast(output, (5, 10), cuts).tolist(), y.tolist())

    def test_reference_readout_and_judge(self):
        rng = np.random.default_rng(1)
        output = torch.as_tensor(rng.normal(size=(2, 12, 12, 11, 7)), dtype=torch.float32)
        ref = Decisions.__new__(Decisions)
        ref.limits = torch.tensor([0, *THRESHOLDS, 256])
        ref.idx = torch.arange(1, 7, dtype=torch.int32)
        ref.cuts = torch.tensor(CUTS)[None, :, None, None, :]
        output[0, :, 0, 0, :6] = torch.tensor(CUTS)
        expected = list(ref.forecasts(output))[2]
        torch.testing.assert_close(forecast(output, THRESHOLDS, CUTS), expected)
        truth = torch.as_tensor(rng.integers(0, 256, expected.shape, dtype=np.uint8))
        for pred, y, total in zip(expected, truth, pool(expected, truth)):
            np.testing.assert_array_equal(total, counts(pred.numpy(), y.numpy()))

    def test_independent_selection_and_ties(self):
        history = [{'epoch': e, 'dev': {name: {'score': int(e == i)}
                    for i, name in enumerate(READOUTS)}} for e in range(1, 4)]
        self.assertEqual(choose(history), dict(mean=1, half=1, rule=2, calibrated=3))

    def test_coincident_epoch_assignments(self):
        jobs = assignments(dict(mean=1, half=2, rule=2, calibrated=2))
        self.assertEqual(jobs[1], {'mean': 'mean'})
        self.assertEqual(jobs[2], dict(half='half', rule='rule', calibrated='calibrated',
                                       rule_epoch_mean='mean', rule_epoch_half='half',
                                       rule_epoch_calibrated='calibrated'))

    def test_sse_is_over_integers(self):
        p = torch.tensor([[[[255., 0., 74.]]]])
        truth = torch.tensor([[[[0, 255, 74]]]], dtype=torch.uint8)
        totals, sse = summarize(p, truth)[0]
        self.assertEqual(sse, 2 * 255**2)
        np.testing.assert_array_equal(totals[1, 0], [1, 1, 1])
        with self.assertRaises(ValueError):
            summarize(p + .1, truth)

    def test_calibration_against_conditional_grid_search(self):
        rng = np.random.default_rng(19)
        scores = torch.tensor(rng.integers(-1, 12, size=(2, 3, 8, 8, 3)) / 10,
                              dtype=torch.float32)
        truth = torch.tensor(rng.integers(0, 8, size=scores.shape[:-1]))
        thresholds = (1, 3, 6)
        cuts = np.array(calibrate(scores, truth, thresholds, steps=10))
        grid = np.array(list(itertools.product(range(11), repeat=3))) / 10
        forced = np.zeros(truth.shape, dtype=bool)
        for i in reversed(range(3)):
            p = scores[..., i].numpy().clip(0, 1)
            decisions = (p > grid.astype('f')[:, None, :, None, None]) | forced
            actual = truth.numpy() >= thresholds[i]
            h = (decisions & actual).sum(axis=(1, 2, 3, 4))
            u = (decisions | actual).sum(axis=(1, 2, 3, 4))
            best = grid[::-1][np.argmax((h / (u + .0001))[::-1])]
            np.testing.assert_array_equal(cuts[:, i], best)
            forced |= p > best.astype('f')[None, :, None, None]


if __name__ == '__main__':
    unittest.main()
