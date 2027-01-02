"""Exercise independent Harbor trial reads and campaign accounting without a provider."""

import shutil
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from harbor.job_plan import JobPlan
from harbor.models.job.config import JobConfig
from harbor.models.job.lock import build_job_lock
from harbor.models.trial.config import SourceTrialConfig
from harbor.models.trial.result import TrialResult
from harbor.tasks.client import TaskDownloadResult
from hlbench import (
    audit,
    classics,
    comparison,
    execution,
    job,
    measurement,
    resources,
    result,
    starts,
    table,
)
from hlbench.protocol import prompt
from hlbench.records import digest, read, write
from hlbench.submission import sha
from hlbench.suite import RULES, definition, discover, package


@unittest.skipUnless(
    {"translation", "rain"}.issubset(discover()),
    "Mixed-job fixtures require the ML Classics translation and rain task packages",
)
class Registered(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        tasks = ["translation", "rain"]
        for name in tasks:
            files = audit.sources(package(name))
            write(
                self.root / "inputs" / f"{name}.json",
                dict(
                    task=name,
                    definition_sha256=audit.digest(files),
                    contract_sha256=audit.digest(
                        {k: v for k, v in files.items() if k != "tests/score.py"}
                    ),
                ),
            )
        self.manifest = classics.freeze(self.root / "inputs", ["luna"], tasks)
        self.freeze = digest(self.manifest)
        write(self.root / "freeze.json", self.manifest)
        self.image = "sha256:" + "a" * 64
        profile = self.manifest["rules"]["models"]["luna"]
        run = "0" * 16
        probe = self.root / "preflight/luna"
        answers = []
        for step in (1, 2):
            folder = probe / run / str(step)
            write(folder / "intent.json", dict(trial="smoke-luna", model="luna", step=step))
            reply = dict(
                status="completed",
                model=profile["model"],
                effort=profile["effort"],
                raw={"tier": "default"},
            )
            write(folder / "answer.json", dict(reply=reply))
            answers.append(sha(folder / "answer.json"))
        self.probe = dict(binding=dict(freeze=self.freeze, model="luna"), run=run, answers=answers)
        write(probe / "verified.json", self.probe)
        self.deployment = dict(
            freeze=self.freeze,
            budget=resources.budget(),
            images=dict.fromkeys(tasks, self.image),
            hardware="fixture",
            placement="fixture",
            capacity="fixture",
            storage="fixture",
            monitoring="fixture",
            calibration="fixture",
            network="fixture",
        )
        write(self.root / "deployment.json", self.deployment)

    def launch(self, name, tasks, *, wave=1, incident=None, resume=False):
        author = dict(
            mode="registered",
            profile="luna",
            wave=wave,
            resume=resume,
            model=RULES["models"]["luna"]["model"],
        )
        config = JobConfig.model_validate(
            job.config(tasks, home=self.root, name=name, author=author)
        )
        plan = JobPlan.from_resolved(
            config,
            task_configs=config.tasks,
            metrics={},
            task_download_results={
                t.get_task_id(): TaskDownloadResult(path=t.path, cached=True, download_time_sec=0)
                for t in config.tasks
            },
        )
        directory = self.root / "jobs" / name
        write(directory / "config.json", config.model_dump(mode="json"))
        write(directory / "lock.json", plan.job_lock.model_dump(mode="json"))
        now = datetime.now(UTC)
        for cfg, lock in zip(plan.trial_configs, plan.job_lock.trials, strict=True):
            task = cfg.task.source
            folder = directory / cfg.trial_name
            write(folder / "config.json", cfg.model_dump(mode="json"))
            write(folder / "lock.json", lock.model_dump(mode="json"))
            ident, trial = f"luna-{task}-{wave}", str(uuid4())
            admission = starts.admit(self.root, self.freeze, ident, trial, folder, resume=resume)
            if task == incident:
                fields = dict(
                    exception_info=dict(
                        exception_type="OSError",
                        exception_message="fixture",
                        exception_traceback="",
                        occurred_at=now,
                    )
                )
            else:
                selection = self.no_submission(
                    folder, ident, task, wave, trial, str(plan.id), admission
                )
                fields = dict(agent_result={"metadata": selection}, verifier_result={"rewards": {}})
            outcome = TrialResult(
                id=trial,
                task_name=definition(package(task))["task"]["name"],
                trial_name=folder.name,
                trial_uri=folder.as_uri(),
                task_id=cfg.task.get_task_id(),
                task_checksum="fixture",
                source=task,
                config=cfg,
                agent_info={"name": "heuristicml", "version": RULES["version"]},
                verifier_environment_mode="separate",
                started_at=now,
                finished_at=now,
                **fields,
            )
            write(folder / "result.json", outcome.model_dump(mode="json"))
        write(
            directory / "result.json",
            dict(
                id=str(plan.id),
                started_at=now.isoformat(),
                finished_at=now.isoformat(),
                n_total_trials=len(tasks),
                stats=dict(
                    n_completed_trials=len(tasks), n_errored_trials=int(incident is not None)
                ),
            ),
        )
        return directory

    def no_submission(self, folder, ident, task, wave, trial, job_id, admission):
        # A terminal non-delivery still has original grade evidence. No method vote is needed.
        attempt = self.root / "attempts" / ident
        state = dict(
            id=ident,
            task=task,
            freeze=self.freeze,
            status="no_submission",
            model="luna",
            wave=wave,
            delivered=False,
            usage={},
            active=None,
            nominations={},
            turns=0,
            author_trial=trial,
            context_window=RULES["models"]["luna"]["context_window"],
            wall_s=0,
            elapsed_s=0,
            excluded_s=0,
            ended_utc=datetime.now(UTC).isoformat(),
        )
        write(attempt / "state.json", state)
        write(folder / "agent/trajectory.json", dict(session_id=trial))

        (attempt / "prompt.md").write_text(prompt(task))
        conditions = dict(
            cpus=resources.VCPUS, memory_bytes=resources.MEMORY_GIB * 1024**3, image=self.image
        )
        intent = classics.author_intent(
            self.manifest,
            self.freeze,
            ident,
            task,
            "luna",
            wave,
            environment=digest(self.deployment),
            preflight=digest(self.probe),
        )
        write(attempt / "intent.json", intent)
        selected = execution.closure(
            intent, state, conditions, digest([]), sha(folder / "agent/trajectory.json")
        )
        grant = execution.Grant(
            selected,
            trial,
            job_id,
            folder.name,
            self.image,
            {k: conditions[k] for k in ("cpus", "memory_bytes")},
            admission,
        )
        grant.seal(self.root)
        write(self.root / "sessions" / ident / "closed.json", selected)
        write(folder / "artifacts/delivery/reference.json", grant.reference())
        write(
            folder / "artifacts/manifest.json",
            [
                dict(
                    source="/delivery",
                    service="collector",
                    exclude=[],
                    destination="artifacts/delivery",
                    type="directory",
                    status="ok",
                )
            ],
        )
        binding = measurement.claim(grant, "grade")
        phase = dict(
            claim=binding,
            started=0,
            ended=1,
            host="fixture",
            status=state["status"],
            conditions=conditions,
            definition_sha256=selected["data"]["definition_sha256"],
        )
        write(folder / "measurement/grade/claim.json", binding)
        write(folder / "measurement/grade/receipt.json", phase)
        write(
            folder / "verifier/native.json",
            measurement.outcome(grant, phase, None, diagnostic=False),
        )
        write(folder / "verifier/reward.json", {})
        return grant.reference()

    def test_mixed_failure_does_not_erase_good_sibling(self):
        directory = self.launch("mixed", ["rain", "translation"], incident="rain")
        self.assertEqual(
            result.read_start(self.root, "luna-translation-1")["status"], "no_submission"
        )
        self.assertCountEqual(
            [row["status"] for row in result.inspect(directory)], ["no_submission", "incident"]
        )
        with self.assertRaisesRegex(ValueError, "incident"):
            result.read_start(self.root, "luna-rain-1")
        with self.assertRaisesRegex(ValueError, "incident"):
            result.final_comparison(self.root)
        self.launch("continued", ["rain"], resume=True)
        jobs = read(self.root / "jobs.json")
        rows, incidents = result.Campaign(self.root).close()
        self.assertEqual([r["id"] for r in rows], ["luna-rain-1", "luna-translation-1"])
        self.assertEqual(incidents[0]["trial"], jobs[0]["origin_trial"])
        with self.assertRaisesRegex(ValueError, "Incomplete campaign"):
            result.final_comparison(self.root)
        original = starts.directory(self.root, jobs[0])
        write(original / "measurement/grade/claim.json", {})
        with self.assertRaisesRegex(ValueError, "duplicate original"):
            result.read_start(self.root, "luna-rain-1")
        self.assertEqual(
            result.read_start(self.root, "luna-translation-1")["status"], "no_submission"
        )
        with self.assertRaisesRegex(ValueError, "duplicate original"):
            result.Campaign(self.root).close()

    def test_unresolved_predecessor_blocks_continuation_before_admission(self):
        self.launch("interrupted", ["rain"], incident="rain")
        ledger = self.root / "jobs.json"
        (event,) = read(ledger)
        write(starts.directory(self.root, event) / "measurement/grade/claim.json", {})
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            self.launch("continue", ["rain"], resume=True)
        self.assertEqual(read(ledger), [event])

    def test_turn_budget_and_accounting(self):
        from hlbench.history import History

        state = dict(
            turns=0, usage={}, wall_s=RULES["time_s"] + 30, excluded_s=20, elapsed_s=RULES["time_s"]
        )
        self.assertEqual(list(History(self.root, state)), [])
        for bad in (
            dict(elapsed_s=RULES["time_s"] + 1),
            dict(turns=RULES["turn_limit"] + 1),
            dict(wall_s=20),
            dict(excluded_s=-1),
            dict(usage={"input_tokens": False}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(History(self.root, dict(state, **bad)))

    def test_strict_grant_ledger_and_reward_types(self):
        self.launch("types", ["translation"])
        ledger = self.root / "jobs.json"
        (event,) = read(ledger)
        folder = starts.directory(self.root, event)
        ident = event["id"]
        path = execution.grant_path(self.root, self.freeze, ident)
        original = read(path)
        write(path, dict(original, source=dict(original["source"], active=False)))
        with self.assertRaisesRegex(ValueError, "grant"):
            result.read_start(self.root, ident)
        write(path, original)
        write(ledger, [dict(event, sequence=True)])
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            result.final_comparison(self.root)
        write(ledger, [event])
        trial = read(folder / "result.json")
        for wrong in (False, "0", None):
            with self.subTest(wrong=wrong):
                write(
                    folder / "result.json",
                    dict(trial, verifier_result={"rewards": {"BLEU": wrong}}),
                )
                with self.assertRaisesRegex(ValueError, "Non-numeric"):
                    result.read_start(self.root, ident)

    def test_duplicate_fields_rejected_before_interpretation(self):
        self.launch("duplicate", ["translation"])
        ledger = self.root / "jobs.json"
        ledger.write_text(
            ledger.read_text().replace('"sequence":', '"sequence": false, "sequence":')
        )
        with self.assertRaisesRegex(ValueError, "Duplicate evidence"):
            result.read_start(self.root, "luna-translation-1")

    def test_projections_are_reconstructed_only_from_original_evidence(self):
        self.launch("reply", ["translation"])
        folder = starts.directory(self.root, read(self.root / "jobs.json")[0])
        position = "luna-translation-1"
        expected = result.read_start(self.root, position)
        for name in ("native", "reward"):
            (folder / f"verifier/{name}.json").unlink()
        self.assertEqual(result.read_start(self.root, position), expected)
        self.assertFalse((folder / "verifier/reward.json").exists())
        write(folder / "verifier/reward.json", {"unexpected": 100})
        with self.assertRaisesRegex(ValueError, "Inconsistent phase evidence"):
            result.read_start(self.root, position)
        (folder / "verifier/reward.json").unlink()
        (folder / "measurement/grade/receipt.json").unlink()
        with self.assertRaisesRegex(ValueError, "Reconcile"):
            result.read_start(self.root, position)

    def test_registered_order_is_observed_at_start(self):
        order = ["luna-rain-1", "luna-translation-1"]
        write(self.root / "schedule.json", dict(freeze=self.freeze, order=order))
        self.launch("z", ["translation"])
        self.launch("a", ["rain"])
        jobs = read(self.root / "jobs.json")
        with self.assertRaisesRegex(ValueError, "Actual Start sequence"):
            result.final_comparison(self.root)
        jobs.reverse()
        write(self.root / "jobs.json", jobs)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            result.final_comparison(self.root)
        for sequence, entry in enumerate(jobs, 1):
            entry["sequence"] = sequence
        write(self.root / "jobs.json", jobs)
        with self.assertRaisesRegex(ValueError, "Wrong original"):
            result.final_comparison(self.root)

    def test_shared_lock_and_trial_identity_are_required(self):
        directory = self.launch("mixed", ["rain", "translation"])
        jobs = read(self.root / "jobs.json")
        folder = starts.directory(self.root, jobs[0])
        (folder / "lock.json").unlink()
        with self.assertRaises(FileNotFoundError):
            result.read_start(self.root, jobs[0]["id"])
        self.assertEqual(result.read_start(self.root, jobs[1]["id"])["status"], "no_submission")
        lock = read(directory / "lock.json")
        lock["trials"][0]["task"]["digest"] = "sha256:" + "2" * 64
        write(directory / "lock.json", lock)
        with self.assertRaisesRegex(ValueError, "Changed Harbor job lock"):
            result.read_start(self.root, jobs[1]["id"])

    def test_diagnostic_checks_original_and_diagnostic_lock(self):
        directory = self.launch("source", ["translation"])
        (admission,) = read(self.root / "jobs.json")
        original = starts.directory(self.root, admission)
        trial = TrialResult.model_validate(read(original / "result.json"))
        grant = execution.Grant.read(self.root, trial.agent_result.metadata)
        job_id, trial_name = uuid4(), "translation__diagnostic"
        config = JobConfig.model_validate(
            job.config(["translation"], home=self.root, name="diagnostic", source=directory)
        )
        destination = directory.parent / "diagnostic"
        folder = destination / trial_name
        trial.config.verifier = config.verifier
        trial.config.job_id = job_id
        trial.config.trial_name = trial_name
        trial.config.trials_dir = destination
        trial.config.source_trial = SourceTrialConfig(
            action="regrade",
            type="local",
            path=original,
            trial_id=trial.id,
        )
        trial.id = uuid4()
        trial.trial_name = trial_name
        trial.trial_uri = folder.as_uri()
        lock = build_job_lock(
            config=config,
            trial_configs=[trial.config],
            task_download_results={
                trial.task_id: TaskDownloadResult(
                    path=package("translation"), cached=True, download_time_sec=0
                )
            },
        )
        write(destination / "config.json", config.model_dump(mode="json"))
        write(destination / "lock.json", lock.model_dump(mode="json"))
        write(destination / "result.json", dict(read(directory / "result.json"), id=str(job_id)))
        write(folder / "config.json", trial.config.model_dump(mode="json"))
        write(folder / "result.json", trial.model_dump(mode="json"))
        write(folder / "lock.json", lock.trials[0].model_dump(mode="json"))
        shutil.copytree(original / "artifacts", folder / "artifacts")
        phase = read(original / "measurement/grade/receipt.json")
        binding = measurement.claim(grant, "grade", original=phase)
        measured = dict(phase, claim=binding)
        write(folder / "verifier/diagnostic/claim.json", binding)
        write(folder / "verifier/diagnostic/receipt.json", measured)
        write(
            folder / "verifier/native.json",
            measurement.outcome(grant, measured, None, diagnostic=True),
        )
        write(folder / "verifier/reward.json", {})
        self.assertEqual(result.inspect(destination)[0]["mode"], "diagnostic")
        # Corrupt both locks together. A comparison between the copies would miss this.
        lock.trials[0].timeout_multiplier = 3
        write(destination / "lock.json", lock.model_dump(mode="json"))
        write(folder / "lock.json", lock.trials[0].model_dump(mode="json"))
        self.assertIn("diagnostic lock", result.inspect(destination)[0]["reason"])
        lock.trials[0].timeout_multiplier = 1.0
        write(destination / "lock.json", lock.model_dump(mode="json"))
        write(folder / "lock.json", lock.trials[0].model_dump(mode="json"))
        (original / "measurement/grade/receipt.json").unlink()
        self.assertEqual(result.inspect(destination)[0]["status"], "incident")

    def test_complete_campaign_preserves_order_and_incidents(self):
        self.launch("mixed", ["rain", "translation"], incident="rain")
        self.launch("continued", ["rain"], resume=True)
        for wave in range(2, 6):
            self.launch(f"wave-{wave}", ["translation", "rain"], wave=wave)
        jobs = read(self.root / "jobs.json")
        report = result.final_comparison(self.root)
        self.assertEqual(
            [row["id"] for row in report["trials"]], [j["id"] for j in jobs if not j["resume"]]
        )
        self.assertEqual(
            report["incidents"],
            [dict(id=jobs[0]["id"], trial=jobs[0]["origin_trial"], errors=["OSError"])],
        )
        self.assertEqual(report["jobs_sha256"], digest(jobs))
        for cell in report["cells"]:
            self.assertEqual(cell["planned"], 5)
            self.assertEqual(cell["eligible"], 0)
            self.assertIsNone(cell["mean"])
            self.assertIsNone(cell["std"])
        self.assertIn("no submission", table.render(report))

    def test_zero_and_sample_deviation_require_all_five_eligible(self):
        source = "a" * 64
        verdict = dict(
            reason=None, source_sha256=source, review_sha256="b" * 64, eligibility="eligible"
        )
        rows = []
        for wave, score in enumerate([0, 25, 50, 75, 100], 1):
            state = dict(
                id=f"luna-translation-{wave}",
                model="luna",
                task="translation",
                wave=wave,
                freeze=self.freeze,
                delivered=True,
                status="delivered",
                active=1,
                nominations={"1": {"source_sha256": source}},
                reason="finished",
            )
            metrics = dict(
                signature="nrefs:1|case:lc|eff:no|tok:none|smooth:none|version:2.5.1",
                metric="BLEU",
                n=6750,
                ref_len=131156,
                hyp_len=131156,
                brevity_penalty=1,
                matched=[131156 * score // 100] * 4,
                total=[131156] * 4,
                score=score,
            )
            gate = dict(
                task="translation",
                source_sha256=source,
                status="scored",
                score=score,
                metrics=metrics,
                timeout=False,
                oom=False,
            )
            rows.append(comparison.trial(state, verdict, gate))

        def cell():
            return comparison.build(
                rows,
                {},
                roster=self.manifest["rules"]["models"],
                tasks=["translation"],
                freeze=self.freeze,
            )["cells"][0]

        self.assertEqual(cell()["scores"], [0, 25, 50, 75, 100])
        self.assertEqual(cell()["mean"], 50)
        self.assertAlmostEqual(cell()["std"], (6250 / 4) ** 0.5)
        rows[-1] = comparison.trial(
            state,
            verdict,
            dict(
                gate,
                status="timeout",
                score=None,
                metrics=None,
                timeout=True,
                oom=True,
            ),
        )
        self.assertTrue(rows[-1]["timeout"] and rows[-1]["oom"])
        self.assertEqual(cell()["eligible"], 4)
        self.assertIsNone(cell()["mean"])
        self.assertIsNone(cell()["std"])
