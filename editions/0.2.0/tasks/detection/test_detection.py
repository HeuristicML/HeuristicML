import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("voc_score", Path(__file__).with_name("score.py"))
voc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(voc)


class TestDetection(unittest.TestCase):
    def setUp(self):
        self.gold = {
            "a": [{"box": [1, 1, 10, 10], "difficult": False}],
            "b": [{"box": [2, 1, 11, 10], "difficult": False},
                  {"box": [1, 1, 10, 10], "difficult": True}],
            "c": [],
        }
        self.box = [1, 1, 10, 10]

    def test_inclusive_and_threshold(self):
        self.assertEqual(voc.iou([1, 1, 5, 10], self.box), 0.5)
        self.assertEqual(voc.iou([1, 1, 1, 1], self.box), 0.01)
        result = voc.evaluate([(2, "a", [1, 1, 5, 10])], self.gold, {})
        self.assertEqual(result["tp"], 1)
        self.assertAlmostEqual(result["ap"], 600 / 11)

    def test_difficult_duplicate_global_ranking_and_interpolation(self):
        rows = [(4, "c", self.box), (2, "a", self.box), (1, "b", [2, 1, 11, 10]),
                (5, "b", self.box), (3, "a", self.box)]
        r = voc.evaluate(rows, self.gold, {})
        self.assertEqual((r["tp"], r["fp"], r["ignored"], r["positives"]), (2, 2, 1, 2))
        self.assertAlmostEqual(r["ap"], 50)
        rows = [(5, "a", self.box), (3, "a", self.box), (1, "b", [2, 1, 11, 10])]
        self.assertAlmostEqual(voc.evaluate(rows, self.gold, {})["ap"], 100 * (6 + 5 * 2/3) / 11)

    def test_ties_and_no_fallback_to_unmatched_object(self):
        rows = [(1, "c", self.box), (1, "a", self.box)]
        self.assertAlmostEqual(voc.evaluate(rows, self.gold, {})["ap"], 300 / 11)
        self.gold["a"].append({"box": self.box, "difficult": False})
        r = voc.evaluate([(3, "a", self.box), (2, "a", self.box)], self.gold, {})
        self.assertEqual((r["tp"], r["fp"]), (1, 1))
        self.assertEqual(voc.evaluate([], self.gold, {})["ap"], 0)

    def test_reference_floating_recall_grid(self):
        # Three of ten positives reach exactly 0.3. Octave and VOC Python's
        # arange count the first three recall thresholds (0, 0.1, 0.2).
        objects = {str(i): self.gold["a"] for i in range(10)}
        rows = [(1, str(i), self.box) for i in range(3)]
        self.assertAlmostEqual(voc.evaluate(rows, objects, {})["ap"], 300 / 11)

    def test_reject_malformed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.txt"
            with self.assertRaises(ValueError):
                list(voc.detections(path, self.gold))
            for raw in ("a 1 1 2 3", "z 1 1 2 3 4", "a NaN 1 2 3 4", "a 1 1 2 inf 4",
                        "a 1 5 4 3 4", "a 1 1 2 3 4 5", "a 0 1_1 2 3 4"):
                path.write_text(raw)
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    list(voc.detections(path, self.gold))

    def test_output_contract_and_macro_average(self):
        with tempfile.TemporaryDirectory() as d:
            labels, pred, out = (Path(d) / part for part in ["labels", "pred", "out"])
            labels.mkdir()
            pred.mkdir()
            box = "<bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox>"
            xml = "".join(f"<object><name>{cls}</name><difficult>0</difficult>{box}</object>"
                          for cls in voc.CLASSES)
            (labels / "x.xml").write_text(f"<annotation>{xml}</annotation>")
            for cls in voc.CLASSES:
                (pred / voc.FILE.format(cls)).touch()
            self.assertEqual(voc.score(labels, pred, out)["score"], 0)
            one = pred / voc.FILE.format("car")
            one.write_text("x 0.5 1 1 9 9\n")
            voc.score(labels, pred, out)
            result = json.loads((out / "metrics.json").read_text())
            self.assertEqual((result["n"], result["score"]), (1, 5.0))
            self.assertEqual(json.loads((out / "examples.json").read_text())[0]["outcome"], "true_positive")
            dev = Path(d) / "dev"
            dev.mkdir()
            labels.rename(dev / "Annotations")
            dev_out = Path(d) / "validation"
            stdout = subprocess.check_output([sys.executable, "-B", voc.__file__, "--dev",
                "--root", d, "--pred", str(pred), "--out", str(dev_out)])
            self.assertEqual(json.loads(stdout), result)
            self.assertEqual([p.name for p in dev_out.iterdir()], ["metrics.json"])
            self.assertEqual((dev_out / "metrics.json").read_bytes(), (out / "metrics.json").read_bytes())
            (dev / "Annotations").rename(labels)
            one.unlink()
            with self.assertRaises(ValueError):
                voc.score(labels, pred, out)

    def test_auxiliary_integral_and_partial_recall(self):
        # FP, TP, TP, duplicate, ignored. Of three positives only two are
        # detected. Precision at the first TP rises from 1/2 to 2/3 on the envelope.
        with tempfile.TemporaryDirectory() as d:
            labels = Path(d) / "private/Annotations"
            pred = Path(d) / "pred"
            labels.mkdir(parents=True)
            pred.mkdir()
            box = "<bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox>"
            for key in ("a", "b", "c", "d"):
                (labels / f"{key}.xml").write_text(
                    f"<annotation><object><name>cat</name><difficult>{int(key == 'd')}</difficult>"
                    f"{box}</object></annotation>")
            for cls in voc.CLASSES:
                (pred / voc.FILE.format(cls)).touch()
            (pred / voc.FILE.format("cat")).write_text(
                "a 5 1 1 1 1\na 4 1 1 9 9\nb 3 1 1 9 9\na 2 1 1 9 9\nd 1 1 1 9 9\n")
            result = subprocess.check_output([sys.executable, str(Path(__file__).with_name("diagnose.py")),
                                              "--root", d, "--pred", str(pred)])
            stats = json.loads(result)
            self.assertEqual((stats["tp"], stats["fp"], stats["ignored"]), (2, 2, 1))
            self.assertAlmostEqual(stats["micro_recall"], 200/3)
            self.assertAlmostEqual(stats["integral_map"], 100 * 4/9 / 20)
            self.assertAlmostEqual(stats["zero_recall_contribution"], 100 * 2/3 / 11 / 20)


if __name__ == "__main__":
    unittest.main()
