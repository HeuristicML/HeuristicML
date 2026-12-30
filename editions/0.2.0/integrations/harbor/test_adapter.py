"""Offline contract tests plus an opt-in original-controller rehearsal on local IWSLT14."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from examples.participant.demo import Script
from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from hlbench import astra, box, classics, judge, preflight, protocol, transport
from hlbench.funding import Account, Book, money
from hlbench.transport import read, write

from . import adapter, operator_run
from .bridge import ClassicsEnvironment, IndependentVerifier


class Contract(unittest.TestCase):
    def setUp(self):
        work = adapter.HERE / "work"
        work.mkdir(exist_ok=True, mode=0o700)
        folder = tempfile.TemporaryDirectory(dir=work)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_native_packages(self):
        dest = self.root / "bundle"
        adapter.build(dest)
        self.assertEqual({p.name for p in (dest / "tasks").iterdir()}, set(protocol.RULES["tasks"]))
        for name, spec in protocol.RULES["tasks"].items():
            folder = dest / "tasks" / name
            self.assertTrue(Task.is_valid_dir(folder))
            task = Task(folder)
            self.assertEqual(task.instruction, protocol.prompt(name))
            self.assertEqual(task.config.verifier.environment_mode, "separate")
            self.assertIsNone(task.config.agent.timeout_sec)
            self.assertEqual(task.config.environment.network_mode, "no-network")
            self.assertEqual(task.config.environment.memory_mb, 16384)
            self.assertEqual(task.config.environment.cpus, 4)
            for k in ("direction", "metric", "n", "unit"):
                self.assertEqual(task.config.metadata[k], spec[k])
            self.assertEqual(
                set(box.tree(folder)),
                {"instruction.md", "task.toml", "environment/contract.json", "tests/test.sh"},
            )
            self.assertEqual(read(folder / "environment/contract.json")["tools"], protocol.TOOLS)
        with self.assertRaises(FileExistsError):
            adapter.build(dest)

    def environment(self):
        dest = self.root / "run"
        adapter.build(dest, {"task": "translation", "mode": "demo", "case": "valid"})
        cfg = JobConfig.model_validate(read(dest / "job.json"))
        task = Task(cfg.tasks[0].path)
        self.assertEqual(cfg.retry.max_retries, 0)
        self.assertEqual(cfg.n_samples, 1)
        paths = TrialPaths(dest / "trial")
        paths.mkdir()
        env = ClassicsEnvironment(
            environment_dir=task.paths.environment_dir,
            environment_name=task.short_name,
            trial_paths=paths,
            task_env_config=task.config.environment,
            session_id="unit",
            network_policy=task.config.environment.resolve_baseline(),
            **cfg.environment.kwargs,
        )
        asyncio.run(env.start(False))
        return env, task, paths

    def test_no_generic_shell_files_or_added_instruction(self):
        env, task, _ = self.environment()
        for operation in (
            env.exec("pwd"),
            env.upload_file("src", "dst"),
            env.download_file("src", "dst"),
        ):
            with self.assertRaises(PermissionError):
                asyncio.run(operation)
        with self.assertRaisesRegex(ValueError, "instructions"):
            asyncio.run(env.develop(task.instruction + "extra"))
        task.paths.instruction_path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "package"):
            asyncio.run(env.start(False))
        write(env.plan_path, {})
        with self.assertRaisesRegex(ValueError, "plan"):
            asyncio.run(env.start(False))

    def test_reject_foreign_modified_or_missing_artifact(self):
        env, _, _ = self.environment()
        record = {
            "trial": str(env.context_id),
            "task": "translation",
            "mode": "demo",
            "source_sha256": "fixed",
        }
        write(env.private / "selection.json", record)
        for artifact in (None, {**record, "source_sha256": "changed"}):
            env.incoming = artifact
            with self.assertRaisesRegex(ValueError, "selection"):
                asyncio.run(env.grade())
        env.incoming = record
        env.context_id = "other"
        with self.assertRaisesRegex(ValueError, "selection"):
            asyncio.run(env.grade())
        folder = self.root / "artifacts"
        write(folder / "selection.json", record)
        write(folder / "extra", {})
        with self.assertRaisesRegex(ValueError, "import"):
            asyncio.run(env.upload_dir(folder, "/logs/artifacts"))

    def test_replay_rejects_changed_submission_before_docker(self):
        env, _, _ = self.environment()
        solution = self.root / "solution"
        solution.mkdir()
        (solution / "run.sh").write_text("exit 0")
        write(self.root / "submission.json", {"files_sha256": box.tree(solution)})
        inventory, receipt = judge._submission("translation", solution)
        selection = {"source_sha256": protocol.digest(inventory), "submission_sha256": receipt}
        plan = {
            "task": "translation",
            "mode": "replay",
            "solution": str(solution),
            "fingerprint_sha256": "test",
            "frozen": {"image_id": "test"},
        }
        (solution / "run.sh").write_text("exit 1")
        with self.assertRaisesRegex(ValueError, "changed"):
            operator_run.verify(plan, env.private, selection)

    def test_failure_flags_are_independent_of_reward(self):
        env, task, paths = self.environment()
        verifier = IndependentVerifier(task=task, trial_paths=paths, environment=env)
        for status in (
            "oom",
            "timeout",
            "no_submission",
            "refused",
            "infrastructure",
            "judge_error",
            "invalid_output",
            "solver_error",
            "frozen_mismatch",
        ):
            record = {"status": status, "score": None, "timeout": True, "oom": True}
            with patch.object(env, "grade", return_value=record):
                self.assertIsNone(asyncio.run(verifier.verify()).rewards)
                self.assertEqual(read(paths.verifier_dir / "native.json"), record)
                self.assertFalse((paths.verifier_dir / "reward.json").exists())

    def test_operator_fingerprint_is_pinned(self):
        path = self.root / "fingerprint.json"
        write(path, {"task": "translation"})
        plan = {
            "fingerprint_path": str(path),
            "fingerprint_sha256": box.sha(path),
            "frozen": read(path),
        }
        self.assertEqual(operator_run.pinned_file(plan), path)
        write(path, {"task": "rain"})
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            operator_run.pinned_file(plan)

    def test_selection_distinguishes_unknown_reasoning_from_zero(self):
        plan = {"task": "translation", "mode": "classics"}
        state = classics.initial("trial", "opus", "translation", 1, "freeze")
        state["turns"] = 2
        classics.finish(state, "refused", [])
        usage = {"input_tokens": 9, "output_tokens": 4, "cached_tokens": 2}
        zero = dict(usage, reasoning_tokens=0)
        known = dict(usage, reasoning_tokens=3)
        cases = [
            (known, dict(usage, reasoning_tokens=None), {}),
            (usage, known, {}),
            (zero, zero, {"reasoning_tokens": 0}),
            (known, zero, {"reasoning_tokens": 3}),
        ]
        with patch.object(operator_run, "author", return_value=(self.root, state)):
            for i, (first, second, expected) in enumerate(cases):
                observations = [{"charge": {"usage": u}} for u in (first, second)]
                with (
                    self.subTest(case=i),
                    patch.object(operator_run, "read", side_effect=observations),
                ):
                    result = operator_run.select(plan, self.root / str(i), "prompt", "trial")
                    self.assertEqual(
                        result["usage"],
                        {"input_tokens": 18, "output_tokens": 8, "cached_tokens": 4, **expected},
                    )

    def test_clock_crossings_and_late_nomination(self):
        state = classics.initial("local", "local", "translation", 1, "test")
        for step, at in enumerate((1799, 3601, 7200, 10801), 1):
            classics.record_action(
                state,
                step,
                {"op": "nominate"},
                {"snapshot": step, "files_sha256": {"run.sh": str(step)}},
                {"status": "completed"},
                at,
                [],
            )
        self.assertEqual([m["snapshot"] for m in state["milestones"]], [1, 1, 3, 3])
        self.assertEqual(state["active"], 3)

    @unittest.skipUnless(os.getenv("ML_CLASSICS_TEST_ROOT"), "needs prepared IWSLT14 and Docker")
    def test_original_controller_pause_resume(self):
        """Real Harbor job + controller + judge. Replace account and generation in memory."""
        from harbor.job import Job

        prepared = Path(os.environ["ML_CLASSICS_TEST_ROOT"]).resolve()
        data, frozen = prepared / "data/translation", prepared / "translation.json"
        campaign = self.root / "campaign"
        lock = adapter.check_release()
        lock["tasks"]["translation"]["data"] = read(frozen)
        write(campaign / "freeze.json", lock)
        alias = "luna"
        profile = transport.PROVIDERS[alias]
        self.assertIs(profile.client, astra)
        account = Account("TEST", "TEST", money(100), "")
        attempt = campaign / "attempts" / f"{alias}-translation-1"
        script = Script()
        turns = []
        probing = True

        def generate(key, history, tools, limit, callback, resume=None, *, model, effort):
            self.assertEqual(key, "")
            self.assertEqual((model, effort), (profile.MODEL, profile.EFFORT))
            self.assertEqual(tools, protocol.TOOLS)
            self.assertEqual(limit, 65536)
            turn = (len(history) + 1) // 2
            if probing:
                # Exercise both preflight receipts with the same scripted client.
                if turn == 1:
                    call = dict(name="shell", arguments=dict(command="echo ready", seconds=0))
                else:
                    nonce = json.loads(history[-1]["results"][0]["output"])["result"]["output"]
                    call = dict(name="finish", arguments=dict(snapshot=int(nonce)))
                frame = dict(status="completed", calls=[dict(call, id=str(turn))])
            else:
                if turn == 3 and turns == [1, 2]:
                    turns.append("pause")
                    raise astra.ProviderError("simulated_pause", unbilled=True)
                turns.append(turn)
                frame = script({"message": history[-1], "turn": turn})
            frame.update(
                role="assistant",
                model=model,
                effort=effort,
                usage={"input_tokens": 1000, "output_tokens": 20},
                raw={"tier": "default", "id": "resp_fixture"},
            )
            return frame

        def launch(args, **kwargs):
            self.assertEqual(args[1:5], ["-B", "-m", "hlbench.classics", "run"])
            with patch.object(sys, "argv", list(map(str, args[3:]))):
                try:
                    classics.main()
                except classics.Infrastructure:
                    return SimpleNamespace(returncode=1)
            return SimpleNamespace(returncode=0)

        async def run(folder, resume):
            args = [
                "adapter",
                "--task",
                "translation",
                "--out",
                str(folder),
                "--campaign",
                str(campaign),
                "--data",
                str(data),
                "--frozen",
                str(frozen),
                "--model",
                alias,
                "--account",
                "TEST",
                "--wave",
                "1",
            ]
            with patch.object(sys, "argv", args + (["--resume"] if resume else [])):
                adapter.main()
            config = JobConfig.model_validate(read(folder / "job.json"))
            job = await Job.create(config)
            await job.run()
            [trial] = (folder / "jobs/check").glob("*/result.json")
            self.assertEqual(read(folder / "jobs/check/result.json")["stats"]["n_retries"], 0)
            if resume:
                self.assertIsNone(read(trial)["exception_info"])
            else:
                self.assertIsNotNone(read(trial)["exception_info"])

        with (
            patch.dict(
                os.environ,
                {"HEURISTICML_ACCOUNTS_FILE": str(self.root / "absent"), "HARBOR_TELEMETRY": "0"},
            ),
            patch.object(
                operator_run, "subprocess", SimpleNamespace(run=launch, DEVNULL=subprocess.DEVNULL)
            ),
            patch.object(classics, "account", return_value=account),
            patch.object(astra, "generate", side_effect=generate) as scripted,
        ):
            preflight.probe(campaign, lock, alias, account)
            self.assertEqual(scripted.call_count, 2)
            probing = False
            asyncio.run(run(self.root / "first", False))
            paused = read(attempt / "state.json")
            self.assertEqual(
                (paused["status"], paused["paused_reason"]), ("running", "simulated_pause")
            )
            self.assertEqual((paused["turns"], paused["active"]), (2, 2))
            self.assertFalse((self.root / "first/private/evaluation").exists())
            asyncio.run(run(self.root / "second", True))
            self.assertEqual(scripted.call_count, 9)
        state = read(attempt / "state.json")
        self.assertEqual(turns, [1, 2, "pause", 3, 4, 5, 6])
        self.assertEqual(state["active"], 2)
        self.assertEqual(state["status"], "delivered")
        [path] = (self.root / "second/jobs/check").glob("*/verifier/native.json")
        native = read(path)
        self.assertEqual(native["status"], "scored")
        self.assertEqual(native["n"], 6750)
        self.assertEqual(native["eligibility"], "pending")
        self.assertEqual(native["milestones"], state["milestones"])
        self.assertEqual(native["usage"], {"input_tokens": 6000, "output_tokens": 120})
        self.assertEqual(native["usd"], state["usd"])
        self.assertGreater(native["usd"], 0)
        self.assertEqual(native["held_usd"], 0)
        self.assertEqual(len(Book(campaign).rows("smoke-" + alias)), 2)
        self.assertEqual(len(Book(campaign).rows(attempt.name)), 7)
