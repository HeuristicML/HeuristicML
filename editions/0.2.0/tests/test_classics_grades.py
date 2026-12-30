"""Trusted gate checks with synthetic data, no containers or participant execution."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hlbench import box, evaluate, judge
from hlbench.api import dump


def bleu():
    totals = [131156 - i * 6750 for i in range(4)]
    return dict(
        metric="BLEU",
        score=50,
        n=6750,
        ref_len=131156,
        hyp_len=131156,
        signature="nrefs:1|case:lc|eff:no|tok:none|smooth:none|version:2.5.1",
        total=totals,
        matched=[v // 2 for v in totals],
        brevity_penalty=1,
    )


class NativeGrades(unittest.TestCase):
    def test_release_and_grader_agree(self):
        rules = judge.read(judge.ROOT / "suites/ml-classics/rules.json")
        self.assertEqual(
            judge.METRICS, {task: (row["metric"], row["n"]) for task, row in rules["tasks"].items()}
        )
        self.assertEqual(
            (rules["cpu_cores"], rules["memory_gib"], rules["entry_point_s"]), (4, 16, 3600)
        )

    def test_task_denominators_and_components(self):
        classes = (
            "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog "
            "horse motorbike person pottedplant sheep sofa train tvmonitor"
        ).split()
        # Many misses at the second lead. A mean of lead-specific CSI values would differ.
        counts = [[3, 0, 0], [1, 5, 1]] + [[0, 0, 0]] * 10
        csi = 4 / (10 + 0.0001)
        grades = {
            "translation": bleu(),
            "compression": dict(
                metric="bits_per_byte",
                n=1,
                exact_match=True,
                score=1.6,
                archive_bytes=20_000_000,
                input_bytes=100_000_000,
                submission_bytes=1000,
                bits_per_byte_with_submission=1.60008,
            ),
            "detection": dict(
                metric="VOC2007 mAP@0.5 (%)",
                n=4952,
                score=5,
                per_class={
                    c: dict(ap=100 if i == 1 else 0, positives=632 if i == 0 else 600)
                    for i, c in enumerate(classes)
                },
            ),
            "vision": dict(
                metric="mean_recall_pct",
                n=6000,
                images=1000,
                captions=5000,
                score=30,
                rsum=180,
                i2t_r1=10,
                i2t_r5=20,
                i2t_r10=30,
                t2i_r1=30,
                t2i_r5=40,
                t2i_r10=50,
            ),
            "speech": dict(
                metric="SI-SDRi (dB)",
                n=3000,
                score=-1,
                input_si_sdr=0.1,
                output_si_sdr=-0.9,
                same_recorded_sex=dict(n=1486, si_sdri=0),
                different_recorded_sex=dict(n=1514, si_sdri=-3000 / 1514),
            ),
            "rain": dict(
                metric="CSI-M",
                n=256,
                fold=0,
                split="test",
                scale="pilot",
                score=csi,
                events_sha256="99981d56ba9d6bced56e8ca1689c507ec1fcb7d752523c21fd87ffdae3413439",
                counts_by_threshold_lead_hmf=[counts] * 6,
                mse=0.01,
                sse_vil=0.01 * 255**2 * 256 * 12 * 384**2,
                csi={str(t): csi for t in [16, 74, 133, 160, 181, 219]},
            ),
        }
        self.assertEqual(set(grades), set(box.TASKS))
        bad = dict(
            translation=dict(signature="smoothed"),
            detection=dict(per_class={}),
            compression=dict(exact_match=False),
            rain=dict(fold=1),
            speech=dict(output_si_sdr=10),
            vision=dict(images=999),
        )
        for task, grade in grades.items():
            with self.subTest(task=task):
                judge.check_grade(task, grade)
            for edit in (
                bad[task],
                dict(metric="other"),
                dict(n=1 + grade["n"]),
                dict(n=True),
                dict(score=grade["score"] + 0.01),
                dict(score=float("nan")),
            ):
                with self.subTest(task=task, edit=edit), self.assertRaises(ValueError):
                    judge.check_grade(task, grade | edit)

    def test_genuine_zero(self):
        judge.check_grade("translation", bleu() | dict(matched=[100, 50, 5, 0], score=0))

    def test_only_lean_image_for_compression(self):
        lookup = lambda tag: "sha256:" + ("a" if tag == judge.LEAN else "b") * 64
        with (
            patch.object(box, "image_id", lookup),
            self.assertRaisesRegex(ValueError, "lean image"),
        ):
            judge.fingerprint("compression", Path("unused"), "scientific")

    def test_vision_mapping_checks_both_permutations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for d in ("train", "dev", "private", "test/images"):
                (root / d).mkdir(parents=True)
            images = [1, 0]
            captions = [0, 5, 7, 4, 8, 6, 9, 3, 2, 1]
            dump(root / "private/orders.json", {"test": [images, captions]})
            dump(root / "test/captions.json", list(map(str, range(10))))
            for i in range(2):
                (root / f"test/images/{i:04d}.png").write_bytes(b"fixture")
            invariant = dict(splits={"test": dict(images=2, unique_strings=10)})

            def prepare(owners):
                dump(root / "private/owners.json", owners)
                row = dict(
                    invariant["splits"]["test"],
                    rgb_sha256_sequence_sha256="a" * 64,
                    captions_sha256=box.sha(root / "test/captions.json"),
                    owners_sha256=box.sha(root / "private/owners.json"),
                )
                dump(
                    root / "manifest.json",
                    dict(
                        splits={"test": row},
                        permutation_sha256=box.sha(root / "private/orders.json"),
                    ),
                )

            with (
                patch.object(judge, "VISION_INVARIANTS", judge.digest(invariant)),
                patch.object(box, "image_id", return_value="sha256:" + "c" * 64),
            ):
                prepare([1 - i // 5 for i in captions])
                self.assertEqual(judge.fingerprint("vision", root)["vision_order"], "new")
                with patch.dict(judge.PILOT, vision=box.sha(root / "manifest.json")):
                    self.assertEqual(
                        judge.fingerprint("vision", root)["vision_order"], "historical"
                    )
                # Recomputing the individual file hashes cannot repair a wrong assignment.
                prepare([i // 5 for i in captions])
                with self.assertRaisesRegex(ValueError, "ownership"):
                    judge.fingerprint("vision", root)


class ReplayGate(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.data = self.root / "data"
        self.solution = self.root / "solution"
        self.out = self.root / "evaluation"
        self.frozen = self.root / "frozen.json"
        for p in ("train", "dev", "test", "private"):
            (self.data / p).mkdir(parents=True)
        for path in (
            "train/source.de",
            "train/reference.en",
            "dev/source.de",
            "dev/reference.en",
            "test/source.de",
            "private/reference.en",
        ):
            (self.data / path).write_text("PRIVATE FIXTURE\n")
        manifest = self.data / "manifest.json"
        dump(manifest, {"sha256": box.tree(self.data)})
        self.solution.mkdir()
        (self.solution / "run.sh").write_text("# Never invoked\n")
        dump(self.root / "submission.json", {"files_sha256": box.tree(self.solution)})
        image = "sha256:" + "a" * 64
        for p in (
            patch.dict(judge.PILOT, translation=box.sha(manifest)),
            patch.object(box, "image_id", return_value=image),
            patch.object(evaluate, "image_id", return_value=image),
        ):
            p.start()
            self.addCleanup(p.stop)
        dump(self.frozen, judge.fingerprint("translation", self.data))

    def execute(self, image, command, mounts, seconds):
        """Replace only Docker. Exercise the real trusted replay stages and receipt writes."""
        dest = mounts["/output"][0]
        result = dict(
            exit=0,
            timeout=False,
            oom=False,
            limit_s=seconds,
            elapsed_s=1.5,
            usage=dict(cpu_s=3),
            image=image,
            cpus=4,
            memory="16g",
            output="PRIVATE LOG",
        )
        if command[0] == "bash":
            self.assertEqual(
                set(mounts), {"/data/train", "/data/dev", "/data/test", "/work", "/output"}
            )
            self.assertEqual(seconds, 3600)
            (dest / "predictions.en").write_text("PRIVATE FIXTURE")
        else:
            self.assertEqual(seconds, 1800)
            self.assertEqual(mounts["/data"], (self.data, False))
            dump(dest / "metrics.json", bleu())
            dump(dest / "examples.json", ["PRIVATE EXAMPLE"])
        return result

    def gate(self, override=None):
        with patch.object(evaluate, "execute", side_effect=override or self.execute) as execute:
            gate = judge.replay("translation", self.data, self.solution, self.out, self.frozen)
        self.assertEqual(judge.read(self.out / "gate.json"), gate)
        self.assertNotIn("PRIVATE", json.dumps(gate))
        self.assertNotIn(str(self.root), json.dumps(gate))
        return gate, execute.call_count

    def test_clean_receipt_and_no_overwrite(self):
        gate, count = self.gate()
        self.assertEqual((gate["status"], gate["score"], count), ("scored", 50, 2))
        self.assertEqual((gate["wall_s"], gate["cpu_s"], gate["judge_s"]), (1.5, 3, 1.5))
        self.assertEqual(gate["metrics_sha256"], box.sha(self.out / "metrics.json"))
        self.assertIn("PRIVATE LOG", (self.out / "run.json").read_text())
        with self.assertRaises(FileExistsError):
            self.gate()
        self.assertEqual(gate, judge.read(self.out / "gate.json"))

    def test_missing_receipt(self):
        (self.root / "submission.json").unlink()
        gate, count = self.gate()
        self.assertEqual((gate["status"], count), ("invalid_submission", 0))

    def test_source_must_match(self):
        (self.solution / "run.sh").write_text("changed")
        gate, count = self.gate()
        self.assertEqual((gate["status"], count), ("invalid_submission", 0))

    def test_frozen_source_limits_apply_even_with_matching_receipt(self):
        (self.solution / "run.sh").write_bytes(b"a" * (8 * 1024**2 + 1))
        dump(self.root / "submission.json", {"files_sha256": box.tree(self.solution)})
        gate, count = self.gate()
        self.assertEqual((gate["status"], count), ("invalid_submission", 0))

    def test_changed_private_data_with_unchanged_manifest(self):
        (self.data / "private/reference.en").write_text("stale")
        gate, count = self.gate()
        self.assertEqual((gate["status"], count), ("frozen_mismatch", 0))

    def test_extra_label_in_test_mount(self):
        (self.data / "test/reference.en").write_text("stale")
        gate, count = self.gate()
        self.assertEqual((gate["status"], count), ("frozen_mismatch", 0))

    def test_wrong_snapshot(self):
        dump(self.frozen, judge.read(self.frozen) | {"grader_sha256": "0" * 64})
        gate, count = self.gate()
        self.assertEqual((gate["status"], count), ("frozen_mismatch", 0))

    def test_post_replay_drift(self):
        def drift(*args):
            result = self.execute(*args)
            (self.data / "test/source.de").write_text("different")
            return result

        gate, count = self.gate(drift)
        self.assertEqual((gate["status"], gate["score"], count), ("integrity_error", None, 2))

    def test_limit_drift_rejected_after_clean_exit(self):
        gate, _ = self.gate(lambda *args: self.execute(*args) | dict(cpus=8))
        self.assertEqual((gate["status"], gate["score"]), ("integrity_error", None))

    def test_unfair_timeout_is_not_a_solver_failure(self):
        gate, _ = self.gate(
            lambda *args: self.execute(*args) | dict(timeout=True, limit_s=1, exit=137)
        )
        self.assertEqual((gate["status"], gate["score"]), ("integrity_error", None))
        self.assertTrue(gate["timeout"])

    def test_docker_and_solver_exit_125_are_distinct(self):
        gate, _ = self.gate(lambda *args: self.execute(*args) | dict(exit=125))
        self.assertEqual(gate["status"], "solver_error")
        self.out = self.root / "startup"
        gate, _ = self.gate(
            lambda *args: (
                self.execute(*args)
                | dict(exit=125, usage={}, output="docker: Error response from daemon: PRIVATE")
            )
        )
        self.assertEqual(gate["status"], "infrastructure")
        self.assertIsNone(gate["cpu_s"])

    def test_unavailable_docker_cannot_change_eligibility(self):
        with patch.object(box, "image_id", side_effect=FileNotFoundError("PRIVATE")):
            gate, count = self.gate()
        self.assertEqual((gate["status"], count), ("infrastructure", 0))

    def test_both_failure_flags(self):
        gate, count = self.gate(
            lambda *args: self.execute(*args) | dict(exit=137, timeout=True, oom=True)
        )
        self.assertEqual((gate["status"], count), ("timeout", 1))
        self.assertTrue(gate["timeout"] and gate["oom"])
        self.assertIsNone(gate["score"])

    def test_judge_rejection_distinct_from_judge_fault(self):
        def reject(*args):
            result = self.execute(*args)
            if args[1][0] == "python":
                result.update(exit=1, output="ValueError: Expected 6750 lines, got 2")
            return result

        gate, _ = self.gate(reject)
        self.assertEqual(gate["status"], "invalid_output")
        self.assertEqual(
            judge.read(self.out / "run.json")["status"], "judge_error_or_invalid_output"
        )
        self.out = self.root / "fault"
        gate, _ = self.gate(
            lambda *args: reject(*args) | dict(output="ValueError: Invalid reference alignment")
        )
        self.assertEqual(gate["status"], "judge_error")


if __name__ == "__main__":
    unittest.main()
