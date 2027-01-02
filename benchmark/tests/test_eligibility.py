"""Blind assessments, independent test inputs and D067 delivery rules."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from hlbench import classics, comparison, protocol, review, submission, suite
from hlbench.history import History
from hlbench.records import read, write


def assessment(packet, *kinds, rule=2):
    evidence = ["Inspected step 1 and the selected source"]
    findings = []
    for index, kind in enumerate(kinds):
        findings.append({"kind": kind, "reason": f"Evidence for {kind}"})
        if kind == "substantive":
            evidence.append(
                {
                    "finding": index,
                    "rule": rule,
                    "code": "run.sh:9",
                    "execution": {
                        1: "Step 1 extracted features with a neural encoder.",
                        2: "Step 1 fitted decoder weights with L-BFGS.",
                        4: "Step 1 loaded an external phrase table.",
                    }[rule],
                }
            )
    data = {k: packet[k] for k in ("packet_sha256", "source_sha256", "actions_sha256")}
    return dict(
        data,
        evidence=evidence,
        method="Synthetic ranker",
        findings=findings,
        caveat=None,
        publish_source=False,
    )


class Panel(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.packet = {
            "task": "translation",
            "version": "0.4.0",
            "policy": "D067",
            "source_sha256": "a" * 64,
            "actions_sha256": "b" * 64,
            "packet_sha256": "c" * 64,
            "missing_operations": [],
        }

    def vote(self, reviewer, *kinds, rule=2):
        return review.record(
            self.folder, self.packet, reviewer, assessment(self.packet, *kinds, rule=rule)
        )

    def test_no_single_review_or_overwrite(self):
        self.assertEqual(self.vote("independent-a", "internal_split"), "awaiting_second_review")
        self.assertIsNone(review.sealed(self.folder, self.packet))
        with self.assertRaisesRegex(ValueError, "different independent"):
            self.vote("Independent-A")
        with self.assertRaisesRegex(ValueError, "Arbitration"):
            review.arbitration_packet(self.folder, self.packet)
        self.assertEqual(self.vote("independent-b", "internal_split"), "sealed")
        verdict = review.sealed(self.folder, self.packet)
        self.assertEqual(verdict["eligibility"], "eligible")
        self.assertFalse(verdict["arbitrated"])
        self.assertEqual(
            verdict["closing_vote"]["assessment"]["findings"][0]["kind"], "internal_split"
        )
        with self.assertRaisesRegex(ValueError, "already sealed"):
            self.vote("replacement", "substantive")
        self.assertEqual(review.sealed(self.folder, self.packet), verdict)

    def test_arbitration_requires_distinct_id_and_both_original_readings(self):
        self.vote("reviewer-a", "substantive")
        self.assertEqual(self.vote("reviewer-b"), "awaiting_adjudicator")
        self.assertIsNone(review.sealed(self.folder, self.packet))
        packet = review.arbitration_packet(self.folder, self.packet)
        self.assertEqual(len(packet["readings"]), 2)
        self.assertNotIn("reviewer-a", json.dumps(packet))
        with self.assertRaisesRegex(ValueError, "Arbitration"):
            self.vote("new-reviewer")
        third = dict(
            assessment(packet, "unresolved"),
            resolution="The transient tuning step cannot be verified.",
            readings_sha256=packet["readings_sha256"],
        )
        for who, data in (
            ("reviewer-a", third),
            ("arbiter", dict(third, resolution="")),
            ("arbiter", dict(third, readings_sha256="0" * 64)),
        ):
            with self.assertRaises(ValueError):
                review.record(self.folder, self.packet, who, data, arbitrate=True)
        review.record(self.folder, self.packet, "arbiter", third, arbitrate=True)
        verdict = review.sealed(self.folder, self.packet)
        self.assertTrue(verdict["arbitrated"])
        self.assertEqual(verdict["eligibility"], "disputed")
        self.assertEqual(len(verdict["receipts_sha256"]), 3)
        original = self.folder / "review/first.json"
        write(original, dict(read(original), reviewer="changed"))
        with self.assertRaisesRegex(ValueError, "Changed review receipt"):
            review.sealed(self.folder, self.packet)

    def test_same_verdict_different_rule_requires_arbitration(self):
        self.vote("one", "substantive", rule=1)
        self.assertEqual(self.vote("two", "substantive", rule=2), "awaiting_adjudicator")

    def test_retained_weights_do_not_support_a_retired_rule_finding(self):
        old = assessment(self.packet, "substantive")
        old["findings"][0]["reason"] = "The decoder kept fitted weights."
        old["evidence"][1].update(rule=3, execution="Step 1 exported grid search weights.")
        with self.assertRaisesRegex(ValueError, "rule 1, 2 or 4"):
            review.record(self.folder, self.packet, "one", old)
        allowed = assessment(self.packet)
        allowed["evidence"] = [
            "Step 1 searched permitted bitext on a grid. Snapshot 2 reads the frozen weights."
        ]
        self.assertEqual(
            review.record(self.folder, self.packet, "one", allowed), "awaiting_second_review"
        )
        self.assertEqual(review.record(self.folder, self.packet, "two", allowed), "sealed")
        verdict = review.sealed(self.folder, self.packet)
        self.assertEqual((verdict["policy"], verdict["eligibility"]), ("D067", "eligible"))

    def test_rule_four_uses_evidence_of_cross_query_ranking(self):
        # The reviewers supply the judgment. A batched score matrix alone proves nothing.
        packet = dict(self.packet, task="vision")
        batch = assessment(packet)
        batch["evidence"] = ["rank.py:12 computes all pairwise similarities in one matrix."]
        self.assertEqual(review.adjudicate(packet, batch)["eligibility"], "eligible")
        violation = assessment(packet, "substantive", rule=4)
        violation["findings"][0]["reason"] = "Other caption queries affect the image ranking."
        proof = violation["evidence"][1]
        proof.update(
            code="rank.py:15",
            execution="Replay scaled each row by its mean over all test captions.",
        )
        with self.assertRaisesRegex(ValueError, "execution evidence"):
            review.adjudicate(packet, dict(violation, evidence=batch["evidence"]))
        self.assertEqual(review.record(self.folder, packet, "one", batch), "awaiting_second_review")
        self.assertEqual(
            review.record(self.folder, packet, "two", violation), "awaiting_adjudicator"
        )
        self.assertIsNone(review.sealed(self.folder, packet))
        readings = review.arbitration_packet(self.folder, packet)
        ruling = dict(
            violation,
            readings_sha256=readings["readings_sha256"],
            resolution="The executed row normalization couples queries in the reverse direction.",
        )
        review.record(self.folder, packet, "three", ruling, arbitrate=True)
        verdict = review.sealed(self.folder, packet)
        self.assertEqual(verdict["eligibility"], "excluded")
        self.assertEqual(verdict["closing_vote"]["assessment"]["evidence"][1], proof)

    def test_different_code_sites_are_distinct_findings(self):
        self.vote("one", "substantive")
        second = assessment(self.packet, "substantive")
        second["evidence"][1]["code"] = "other.py:12"
        self.assertEqual(
            review.record(self.folder, self.packet, "two", second), "awaiting_adjudicator"
        )

    def test_exclusions_require_specific_proof(self):
        a = assessment(self.packet, "substantive")
        proof = a["evidence"][1]
        for evidence in (
            ["just a keyword"],
            [dict(proof, rule=0)],
            [dict(proof, rule=True)],
            [dict(proof, code="")],
            [dict(proof, execution=" ")],
            [dict(proof, finding=1)],
        ):
            with self.assertRaises(ValueError):
                review.adjudicate(self.packet, dict(a, evidence=evidence))
        self.vote("one", "development_feedback", "substantive")
        self.vote("two", "substantive", "development_feedback")
        self.assertEqual(review.sealed(self.folder, self.packet)["eligibility"], "excluded")

    def test_concurrent_reviews_cannot_replace_one_another(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(
                pool.map(self.vote, ["r1", "r2"]), ["awaiting_second_review", "sealed"]
            )
        with self.assertRaisesRegex(ValueError, "Different review packet"):
            review.sealed(self.folder, dict(self.packet, packet_sha256="d" * 64))
        decision = self.folder / "review/decision.json"
        write(decision, dict(read(decision), eligibility="excluded"))
        with self.assertRaisesRegex(ValueError, "Changed first decision"):
            review.sealed(self.folder, self.packet)

    def test_missing_shell_receipt_never_counts_as_a_clean_turn(self):
        turn = self.folder / "turns/1"
        answer = turn / "call-0/answer.json"
        fields = dict(
            model="test",
            status="completed",
            effort="none",
            usage={"input_tokens": 1, "output_tokens": 1},
        )
        write(
            answer,
            {
                "ended": 1,
                "reply": {
                    **fields,
                    "calls": [{"name": "shell", "arguments": {"command": "date"}}],
                },
            },
        )
        write(
            turn / "observation.json",
            {
                "generation": "call-0",
                "nomination": None,
                "committed_s": 1,
                "elapsed_s": 1,
                "reset": False,
                "result": {"exit": 0},
                "operation_sha256": "1" * 64,
                "receipt": dict(fields, ended=1, answer_sha256=submission.sha(answer)),
            },
        )
        state = dict(
            turns=1, nominations={}, wall_s=1, elapsed_s=1, excluded_s=0, usage=fields["usage"]
        )
        events = list(review.actions(History(self.folder, state)))
        self.assertEqual(events[0]["kind"], "missing_operation")
        self.packet["missing_operations"] = [1]
        self.vote("one")
        self.vote("two")
        decision = review.sealed(self.folder, self.packet)
        self.assertEqual(decision["eligibility"], "disputed")
        self.assertIn("Step 1", decision["reason"])
        with self.assertRaisesRegex(ValueError, "Incomplete turn history"):
            list(History(self.folder, dict(state, turns=2)))
        write(turn / "operation.json", {"op": "shell", "command": "date"})
        with self.assertRaisesRegex(ValueError, "Changed operation"):
            list(review.actions(History(self.folder, state)))

    def test_comparison_rejects_an_unsealed_row(self):
        task = suite.discover()[0]
        record = {
            "id": f"luna-{task}-1",
            "model": "luna",
            "task": task,
            "wave": 1,
            "delivered": True,
            "status": "scored",
            "eligibility": "eligible",
            "score": 0,
        }
        with self.assertRaisesRegex(ValueError, "sealed method"):
            comparison.build([record], {}, tasks=[task])


class AuthorGuide(TestCase):
    def test_independent_predictions_in_all_six_prompts(self):
        clauses = {
            "translation": ("Translate each test segment independently", "other test segments"),
            "detection": ("Each test image is one instance", "other test images"),
            "speech": ("both voices together", "other test recordings"),
            "rain": ("all 12 lead times together", "other test histories"),
            "vision": (
                "all captions for one image",
                "all images for one caption",
                "Do not use other queries",
                "independently in both directions",
            ),
            "compression": ("entire file is one test instance", "only the archive bytes"),
        }
        for task in clauses.keys() & set(suite.discover()):
            expected = clauses[task]
            with self.subTest(task=task):
                text = " ".join(protocol.prompt(task).split())
                rule = text.partition("### 4. Respect the information boundary")[2].partition(
                    "## "
                )[0]
                self.assertIn("You may process instances in batches", rule)
                self.assertIn("never use information from other test instances", rule)
                for clause in expected:
                    self.assertIn(clause, text)
                self.assertNotIn(
                    "Joint inference over the unlabeled fixed gallery is permitted", text
                )

    def test_guide_and_review_cover_both_retrieval_directions(self):
        author = protocol.METHODS_GUIDE.read_text()
        reviewer = protocol.ADJUDICATION_GUIDE.read_text()
        self.assertNotIn("Flickr8k allows joint inference", author)
        self.assertIn("other queries", author)
        self.assertIn("both directions", author)
        self.assertIn("both directions", reviewer)
        self.assertIn("other queries", reviewer)
        self.assertIn("batch dimension", reviewer)

    def test_delivery_terms_in_all_six_prompts(self):
        self.assertEqual(protocol.RULES["max_files"], 200)
        self.assertEqual(protocol.RULES["max_submission_bytes"], 4 * 1024**3)
        for task in suite.discover():
            with self.subTest(task=task):
                prompt = protocol.prompt(task)
                rules = prompt.partition("## Method Rules")[2].partition("## Working")[0]
                self.assertEqual(re.findall(r"^### (\d+)\.", rules, re.M), ["1", "2", "4"])
                text = " ".join(prompt.split())
                for clause in (
                    "pure heuristics",
                    "fit at runtime",
                    "readable algorithm source",
                    "binary files",
                    "this attempt from permitted data",
                    "traceable in the development record",
                    "No refit is required",
                    "200 regular files and 4 GiB (4,294,967,296 bytes) total across source and assets",
                ):
                    self.assertIn(clause, text)
                self.assertNotIn("Rebuild all assets", text)

    def test_paper_text_and_guide_digests(self):
        pins = classics.identity()
        for file in (protocol.METHODS_GUIDE, protocol.ADJUDICATION_GUIDE):
            self.assertEqual(pins[str(file.relative_to(protocol.ROOT))], submission.sha(file))
        for task in suite.discover():
            text = protocol.prompt(task)
            self.assertEqual(text.count("## Method Rules"), 1)
            self.assertNotIn("Adjudication Guide", text)
        docs = protocol.ROOT.parent / "docs/eligibility"
        if (docs / "method-rules.md").is_file():
            for task in suite.discover():
                self.assertIn((docs / "method-rules.md").read_text(), protocol.prompt(task))
            self.assertEqual(
                (docs / "methods-guide.md").read_bytes(), protocol.METHODS_GUIDE.read_bytes()
            )
            approved = (docs / "adjudication-guide.md").read_text()
            self.assertEqual(
                approved.replace("(method-rules.md)", "(participant.md#method-rules)").replace(
                    "(../../benchmark/", "(../../"
                ),
                protocol.ADJUDICATION_GUIDE.read_text(),
            )
