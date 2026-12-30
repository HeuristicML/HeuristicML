import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import module_si_sdr
from baseline.separate import separate
from prepare import make_audio
from score import evaluate, score


class MetricTests(unittest.TestCase):
    def test_pinned_evaluator(self):
        code = Path(module_si_sdr.__file__).read_bytes()
        self.assertEqual(hashlib.sha256(code).hexdigest(),
                         "1c56fa4a9222993853f2b3e186e6ab28e9d26b3179c6f1283a251f1dde1888bd")

    def test_permutation_gain_and_dc(self):
        # Orthogonal zero-mean signals with equal energy.
        s = np.array([[1., -1., 1., -1.], [1., 1., -1., -1.]])
        x = s.sum(0)
        est = np.array([s[1] + s[0] / 10, s[0] + s[1] / 2])
        result = evaluate(x, s, est)
        self.assertTrue(result["swap"])
        self.assertAlmostEqual(result["input_si_sdr"], 0, places=6)
        self.assertAlmostEqual(result["s1_improvement"], 10*np.log10(4), places=5)
        self.assertAlmostEqual(result["s2_improvement"], 20, places=5)
        shifted = evaluate(x, s, -3 * est[::-1] + 42)
        self.assertFalse(shifted["swap"])
        self.assertAlmostEqual(shifted["score"], result["score"], places=5)
        self.assertEqual(evaluate(x, s, np.stack([x, x]))["score"], 0)
        self.assertAlmostEqual(evaluate(x, s, np.zeros_like(s))["score"], -80, places=5)

    def test_global_not_framewise_assignment(self):
        a = np.array([1., -1., 1., -1.])
        b = np.array([1., 1., -1., -1.])
        refs = np.array([np.tile(a, 2), np.tile(b, 2)])
        swapped_half = np.array([np.r_[a, b], np.r_[b, a]])
        self.assertLess(evaluate(refs.sum(0), refs, swapped_half)["score"], -4)


class FilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pred = self.root / "pred"
        self.out = self.root / "results"
        self.pred.mkdir()
        self.output = self.pred / "000000.f32"
        t = np.arange(8001) / 8000.
        a, b = 0.2*np.sin(2*np.pi*115*t), 0.2*np.sin(2*np.pi*205*t)
        for name, values in [("test/input", a+b), ("private/s1", a), ("private/s2", b)]:
            folder = self.root / name
            folder.mkdir(parents=True)
            sf.write(folder / "000000.wav", values, 8000)
        (self.root / "private/ids.csv").write_text("filename,s1,s2\n000000.wav,a,b\n")
        (self.root / "private/pair_groups.json").write_text('{"000000.wav":"same"}')
        self.x = sf.read(self.root / "test/input/000000.wav")[0]

    def test_zero_and_complete_cli_outputs(self):
        np.tile(self.x, 2).astype("<f4").tofile(self.output)
        score(self.root, self.pred, self.out)
        metrics = json.loads((self.out / "metrics.json").read_text())
        self.assertEqual(metrics["n"], 1)
        self.assertEqual(metrics["score"], 0)
        self.assertEqual(metrics["same_recorded_sex"], {"n": 1, "si_sdri": 0})
        for row in json.loads((self.out / "examples.json").read_text()):
            self.assertEqual(sf.info(self.out / row["prediction"]).channels, 2)

    def test_reject_bad_predictions(self):
        def reject():
            with self.assertRaises(ValueError):
                score(self.root, self.pred, self.out)
        reject()
        self.output.write_bytes(b"x")
        reject()
        for bad in [np.nan, np.inf, -np.inf]:
            np.full(2 * len(self.x), bad, dtype="<f4").tofile(self.output)
            reject()
        estimates = np.tile(self.x, 2).astype("<f4")
        estimates.tofile(self.output)
        (self.pred / "extraneous.txt").touch()
        reject()
        (self.pred / "extraneous.txt").unlink()
        self.output.rename(self.root / "linked.f32")
        self.output.symlink_to(self.root / "linked.f32")
        reject()

    def test_prepare_min_and_baseline_length(self):
        row = {}
        for i in (1, 2):
            path = self.root / f"{i}.flac"
            sf.write(path, self.x[:8001 - 5 * i], 16000)
            row[f"source_{i}_path"] = path.name
            row[f"source_{i}_gain"] = 0.5 * i
        x, a, b = make_audio(row, self.root)
        self.assertEqual(len(x), 3996)
        np.testing.assert_array_equal(x, a + b)
        prediction = separate(self.x)
        self.assertEqual(prediction.shape, (2, len(self.x)))
        np.testing.assert_allclose(prediction.sum(0), self.x, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
