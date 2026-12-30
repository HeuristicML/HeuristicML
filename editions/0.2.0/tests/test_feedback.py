"""Synthetic shell tails. No campaign data, Docker or provider access."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hlbench.feedback import sanitize


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for split in ("train", "dev"):
            folder = self.root / split
            (folder / "input").mkdir(parents=True)
            (folder / "source.de").write_text(f"wir testen künstliche sätze {split} .\nja .\n")
            (folder / "reference.en").write_text(f"we test synthetic sentences {split} .\nyes .\n")
            (folder / "owners.json").write_text(json.dumps(list(range(24 if split == "train" else 40))))
            (folder / "input/captions.json").write_text(
                json.dumps([f"A tiny silver airship floats above the {split} set.", "A blue cat."])
            )

    def compression(self):
        (self.root / "dev/input/captions.json").unlink()
        (self.root / "dev/input").rmdir()
        (self.root / "dev/input").write_bytes(
            b"Unrelated artificial paragraph with an invented phrase and a long ending.\n"
        )

    def test_unmodified_diagnostics_and_source(self):
        digest = "5a" * 32
        s = (
            "[tail only]\n"
            "\x1b[31mfoo.cpp:10:8: warning: unused variable 'counter'\x1b[0m\n"
            "    std::vector<size> entries;  // shape = (12, 384, 384)\n"
            "    rows = [x.find('name').text for x in root.findall('object')]\n"
            '    if (!memcmp(buf, "<page>", 6) || !memcmp(buf, "</title>", 8)) ++pages;\n'
            "ValueError: could not broadcast input array from shape (13,384,384)\r\n"
            "BLEU = 13.1 50.1/21.0/9.3/2.2 (BP = 0.995 ratio = 0.989)\n"
            f"image digest: {digest}\n{digest}\n{digest}\n"
            "thresholds [16, 74, 133, 160, 181, 219] average=0.000123 CPU=1s\n"
            "example generated in code: an orange octopus carrying an umbrella"
        )
        for task in ("translation", "vision", "rain", "detection", "speech", "compression"):
            with self.subTest(task=task):
                if task == "compression":
                    self.compression()
                self.assertEqual(sanitize(task, self.root, s), (s, {}))
                self.assertEqual(sanitize(task, self.root, ""), ("", {}))

    def test_translation_rows_in_logs_and_lists(self):
        text = (
            "n = 3\nWir testen künstliche Sätze train .\n"
            "ref: ['we', 'test', 'synthetic', 'sentences', 'dev', '.']\n"
            "yes .\nBLEU=1.25"
        )
        safe, counts = sanitize("translation", self.root, text)
        self.assertEqual(json.loads(json.dumps(counts)), {"dataset_text": 3})
        self.assertNotIn("testen", safe)
        self.assertNotIn("synthetic',", safe)
        self.assertNotIn("yes", safe)
        self.assertEqual(safe.count("[withheld"), 1)
        self.assertTrue(safe.startswith("n = 3\n"))
        self.assertTrue(safe.endswith("\nBLEU=1.25"))

    def test_long_segment_inside_numbered_log(self):
        row = " ".join(f"w{i}" for i in range(175))
        (self.root / "dev/reference.en").write_text(row + "\n")
        text = f"example 88 {row} end\n" + json.dumps("ja .\nja .\n")
        safe, counts = sanitize("translation", self.root, text)
        self.assertEqual(counts, {"dataset_text": 2})
        self.assertNotIn("w174", safe)
        self.assertNotIn("ja .", safe)

    def test_escaped_short_and_truncated_rows(self):
        text = json.dumps(["wir testen künstliche sätze train ."]) + "\nref: 'ja .'\n"
        safe, counts = sanitize("translation", self.root, text)
        self.assertEqual(counts, {"dataset_text": 2})
        self.assertNotIn("testen", safe)
        self.assertNotIn("ja .", safe)
        safe, counts = sanitize("vision", self.root, 'sample="A blue cat." (length 3)')
        self.assertEqual(counts, {"dataset_text": 1})
        self.assertNotIn("cat", safe)
        safe, counts = sanitize("vision", self.root, "labels=['A blue cat', 'A blue cat']")
        self.assertEqual(counts, {"dataset_text": 1})
        self.assertNotIn("cat", safe)
        self.compression()
        text = (
            "[tail only]\nparagraph with an invented phrase and a long ending.\n"
            "BPB=3.2\nUnrelated artificial paragraph with"
        )
        safe, counts = sanitize("compression", self.root, text)
        self.assertEqual(counts, {"dataset_text": 2})
        self.assertNotIn("paragraph", safe)
        self.assertIn("BPB=3.2", safe)

    def test_per_example_annotations_and_aggregate_controls(self):
        for s in ["owners=" + str(list(range(20))), "[25 26 27 28 29\n 30 31 32 33 34]"]:
            self.assertEqual(sanitize("vision", self.root, s)[1], {"annotation": 1})
        s = "histogram " + str([17, 6, 2, 3, 7, 9, 0, 7, 0, 0, 1, 1])
        self.assertEqual(sanitize("vision", self.root, s), (s, {}))
        (self.root / "dev/owners.json").unlink()
        self.assertEqual(sanitize("vision", self.root, s)[1], {"reference_unavailable": 1})
        annotation = '{"gold":\n  {"box": [1,2,3,4], "name": "car", "difficult": false}}'
        self.assertEqual(sanitize("detection", self.root, annotation)[1], {"annotation": 1})
        metrics = '{"car":{"ap":10.1,"positives":14,"tp":1,"fp":1}}'
        self.assertEqual(sanitize("detection", self.root, metrics), (metrics, {}))

    def test_flickr_json_and_filenames(self):
        text = (
            "path=/data/dev/input/images/0421.png missing\n"
            '["A tiny silver airship floats above the dev set.", "A blue cat."]\n'
            "train row 0: A tiny silver airship floats above the train set.\n"
            "Images=1000 Captions=5000\n"
        )
        safe, counts = sanitize("vision", self.root, text)
        self.assertEqual(counts, {"id": 1, "dataset_text": 2})
        self.assertIn("/images/[ID].png missing", safe)
        self.assertNotIn("airship", safe)
        self.assertIn("Images=1000 Captions=5000", safe)

    def test_only_expected_development_paths(self):
        read = Path.read_bytes
        for task, names in (
            ("translation", ["source.de", "reference.en"]),
            ("vision", ["input/captions.json"]),
            ("compression", ["input"]),
        ):
            with self.subTest(task=task):
                if task == "compression":
                    self.compression()
                splits = ["dev"] if task == "compression" else ["train", "dev"]
                expected = {self.root / s / n for s in splits for n in names}
                with patch.object(Path, "read_bytes", autospec=True, side_effect=read) as reader:
                    sanitize(task, self.root, "shapes only")
                self.assertEqual({call.args[0] for call in reader.call_args_list}, expected)

    def test_missing_corrupt_or_redirected_data_withholds_output(self):
        caption = self.root / "train/input/captions.json"
        caption.write_text('["broken json"')
        missing = self.root / "dev/reference.en"
        missing.unlink()
        for task, redirect in (("vision", False), ("translation", False), ("translation", True)):
            if redirect:
                missing.symlink_to(self.root / "train/reference.en")
            safe, counts = sanitize(task, self.root, "some private-looking text")
            self.assertEqual(counts, {"reference_unavailable": 1})
            self.assertNotIn("private-looking", safe)

    def test_identifier_only_replacement_in_diagnostics(self):
        for task, name in (
            ("rain", "0123456789abcdef01234567.npy"),
            ("detection", "abcde12345abcde12345.jpg"),
            ("speech", "000731.wav"),
        ):
            message = f"FileNotFoundError: /data/dev/input/{name}\r\n"
            safe, counts = sanitize(task, self.root, message)
            self.assertEqual(safe, message.replace(Path(name).stem, "[ID]"))
            self.assertEqual(counts, {"id": 1})
        safe, counts = sanitize(
            "speech", self.root, "filename,s1,s2\n000001.wav,47-1234-0034,871-27153-0234\n"
        )
        self.assertEqual(safe, "filename,s1,s2\n[ID].wav,[ID],[ID]\n")
        self.assertEqual(counts, {"id": 3})

    def test_annotation_and_dump_xml(self):
        for task, block in (
            ("detection", "<annotation>\n<name>\nfictional\n</name>\n</annotation>"),
            ("compression", "<page><title>fictional</title></page>"),
        ):
            if task == "compression":
                self.compression()
            safe, counts = sanitize(task, self.root, block + "\nfinished\n")
            self.assertNotIn("fictional", safe)
            self.assertEqual(counts, {"xml": len(block.splitlines())})
            self.assertTrue(safe.endswith("finished\n"))
        safe, counts = sanitize("compression", self.root, (self.root / "dev/input").read_text())
        self.assertEqual(counts, {"dataset_text": 1})
        self.assertNotIn("invented phrase", safe)
        safe, counts = sanitize("compression", self.root, 'record = "<title>fictional</title>"')
        self.assertEqual(counts, {"xml": 1})
        self.assertNotIn("fictional", safe)

    def test_binary_payloads(self):
        for payload in (
            "RIFF\x00\nprintable island",
            "\ufffd\ufffd",
            "b'" + "\\xff" * 12 + "'",
            "Z3VhcmQ" * 40,
            "iVBORw0KGgoAAAANSUhEUgAA",
            ("Ag9Z" * 16 + "\n") * 2,
            ("0a" * 30 + "\n") * 2,
            "00000000: ffd8 ffe0 0010 4a46 4946 0001 0100 0001  ....",
        ):
            safe, counts = sanitize("speech", self.root, payload)
            self.assertNotIn(payload, safe)
            self.assertEqual(counts, {"binary": 1})
        vector = "[[" + "\n  ".join(["1.0 -0.02 3e-6 4.5 .70"] * 12) + "]]"
        safe, counts = sanitize("rain", self.root, vector)
        self.assertNotIn("3e-6", safe)
        self.assertEqual(counts, {"array": 1})
