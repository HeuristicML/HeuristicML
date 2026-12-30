"""Offline checks. Run with 'python tasks/translation/test_translation.py'."""
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from translation.prepare import prepare, test_text as _test_text, training_text
from translation.score import evaluate


class Translation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.pred = self.root / "predictions.en"
        self.out = self.root / "results"
        (self.root / "test").mkdir()
        (self.root / "private").mkdir()
        (self.root / "test/source.de").write_text("eins zwei drei vier fünf\nsechs sieben acht neun\n")
        self.gold = "one two three four five\nsix seven eight nine\n"
        (self.root / "private/reference.en").write_text(self.gold)

    def score(self, predictions):
        if predictions is not None:
            self.pred.write_bytes(predictions)
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate(self.root, self.root, self.out)
        return json.loads((self.out / "metrics.json").read_text())

    def test_identity_and_case(self):
        res = self.score(self.gold.upper().encode())
        self.assertAlmostEqual(res["score"], 100)
        self.assertAlmostEqual(res["chrf"], 100)
        self.assertEqual(res["n"], 2)
        self.assertEqual(res["exact"], 2)
        self.assertEqual(res["total"], [9, 7, 5, 3])

    def test_corpus_statistics_and_brevity(self):
        res = self.score(b"one two three four\nsix seven eight six")
        self.assertEqual(res["total"], [8, 6, 4, 2])
        self.assertEqual(res["matched"], [7, 5, 3, 1])
        expected = 100 * math.exp(1 - 9/8) * (7/8 * 5/6 * 3/4 * 1/2) ** .25
        self.assertAlmostEqual(res["score"], expected)

    def test_no_smoothing_or_retokenization(self):
        self.assertEqual(self.score(b"one two three four.\nsix seven eight nine.")["score"], 0)
        self.assertEqual(self.score(b"one two three\nsix seven eight")["score"], 0)

    def test_invalid(self):
        for data in (None, b"", b"only one line", b"1\n2\n3", b"one\n   \n",
                     b"\nsecond", b"a\nb\n\n", b"a\r\nb\r\n", b"a\n\xff", b"\0x\nb"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.score(data)
        self.assertFalse(self.out.exists())

    def test_link(self):
        self.pred.symlink_to(self.root / "private/reference.en")
        with self.assertRaises(ValueError):
            self.score(None)

    def test_reject_stale_labels(self):
        (self.root / "test/reference.en").write_text("stale")
        with self.assertRaisesRegex(ValueError, "Unexpected files"):
            prepare(self.root, self.root / "cache", "pilot")

    def test_recipe(self):
        train = [b"<url>x</url>\n", b"<title>Heading</title>\n", b"Speech\n"]
        self.assertEqual(list(training_text(train)), [b"Heading\n", b"Speech\n"])
        xml = [b"<doc>\n", '<seg id="17"> it’s new </seg>\n'.encode()]
        self.assertEqual(list(_test_text(xml)), [b"it's new\n"])


if __name__ == "__main__":
    unittest.main()
