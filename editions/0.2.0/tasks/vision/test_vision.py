"""Run from this folder with python -m unittest -v."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from prepare import shuffled
from score import evaluate, read_scores


class Retrieval(unittest.TestCase):
    def test_shuffled_images_and_captions(self):
        names = ["first", "second", "third"]
        captions = {name: {k: f"{name}-{k}" for k in range(5)} for name in names}
        order = [[1, 2, 0], [14, 2, 7, 3, 10, 6, 12, 1, 5, 9, 8, 0, 11, 4, 13]]
        images, texts, owners = shuffled(names, captions, order)
        self.assertEqual(images, ["second", "third", "first"])
        self.assertEqual(owners[:4], [1, 2, 0, 2])
        for j, text in enumerate(texts):
            self.assertEqual(text, f"{images[owners[j]]}-{order[1][j] % 5}")
        with self.assertRaises(ValueError):
            shuffled(names, captions, [[0, 1, 1], order[1]])

    def test_perfect_noncontiguous(self):
        owners = np.tile(np.arange(14), 5)
        scores = (owners == np.arange(14)[:, None]).astype(float)
        report, examples = evaluate(scores, owners)
        self.assertEqual(report["n"], 84)
        self.assertEqual(report["score"], 100)
        self.assertEqual(report["rsum"], 600)
        self.assertTrue(all(e["first_gold_rank"] == 1 for e in examples))
        self.assertEqual(examples[0]["gold"], [0, 14, 28, 42, 56])

    def test_ties_and_recall_cutoffs(self):
        # All queries rank candidates in index order. Image 1 gets its
        # first caption at rank 6. Image 2 misses the top 10 by one.
        owners = np.repeat(np.arange(20), 5)
        report, examples = evaluate(np.zeros((20, 100)), owners)
        self.assertEqual([report[f"i2t_r{k}"] for k in (1, 5, 10)], [5, 5, 10])
        self.assertEqual([report[f"t2i_r{k}"] for k in (1, 5, 10)], [5, 25, 50])
        self.assertEqual(report["i2t_medr"], 48)
        self.assertEqual(report["t2i_medr"], 10)
        self.assertAlmostEqual(report["score"], 100 / 6)
        self.assertEqual(examples[1]["first_gold_rank"], 6)

    def test_unequal_directions_and_label_rejection(self):
        owners = np.tile(np.arange(20), 5)
        scores = (owners == np.arange(20)[:, None]).astype(float)
        scores[0] += 2
        report, _ = evaluate(scores, owners)
        self.assertEqual(report["i2t_r1"], 100)
        self.assertEqual(report["t2i_r1"], 5)
        with self.assertRaises(ValueError):
            evaluate(scores, np.zeros(100, dtype=int))
        with self.assertRaises(ValueError):
            evaluate(scores, owners[:-1])

    def test_file_validation(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "scores.npy"
            with self.assertRaises(FileNotFoundError):
                read_scores(path, 3)
            for dtype in (np.float32, np.float64):
                x = np.arange(45, dtype=dtype).reshape(3, 15)
                for y in (x, np.asfortranarray(x)):
                    np.save(path, y)
                    np.testing.assert_array_equal(read_scores(path, 3), x)
            for x in [np.zeros((3, 15), dtype=object), np.zeros((15, 3)),
                      np.zeros((3, 15), dtype=int), np.zeros((3, 15), dtype=np.float16),
                      np.full((3, 15), np.nan), np.full((3, 15), np.inf)]:
                np.save(path, x)
                with self.assertRaises(ValueError):
                    read_scores(path, 3)
            np.save(path, np.zeros((3, 15)))
            raw = path.read_bytes()
            for payload in (raw + b"extra", raw[:-1], b"not an array"):
                path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    read_scores(path, 3)
            symlink = Path(temp) / "link.npy"
            symlink.symlink_to(path)
            with self.assertRaises(ValueError):
                read_scores(symlink, 3)


if __name__ == "__main__":
    unittest.main()
