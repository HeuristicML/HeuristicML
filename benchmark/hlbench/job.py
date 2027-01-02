"""Construct Harbor Jobs and independently verify their recorded configurations and locks."""

import argparse
import hashlib
import os
from importlib.metadata import version
from pathlib import Path

from harbor.job_plan import JobPlan
from harbor.models.job.config import JobConfig
from harbor.models.job.lock import JobLock, TrialLock, build_trial_lock
from harbor.models.job.result import JobResult
from harbor.models.trial.config import TaskConfig, TrialConfig
from harbor.models.trial.paths import TrialPaths
from harbor.models.trial.result import TrialResult
from harbor.tasks.client import TaskDownloadResult

from . import execution, linux, starts
from .records import create, decode, digest, read, require
from .suite import RULES, discover, package


def config(names, *, home, name, author=None, source=None):
    require(names and len(set(names)) == len(names), "Select distinct tasks")
    require(version("harbor") == RULES["runner"]["version"], "Install requirements-harbor.txt")
    params = dict(
        schema_version=2,
        job_name=name,
        jobs_dir=str(home / "jobs"),
        n_samples=1,
        n_concurrent_trials=1,
        retry=dict(max_retries=0),
        environment=linux.environment(),
        tasks=[dict(path=str(package(t)), source=t) for t in names],
    )
    if source:
        params["verifier"] = dict(env=execution.diagnostic_env(names))
        params["source_jobs"] = [dict(type="local", action="regrade", path=str(source.resolve()))]
    else:
        options = dict(author or {})
        if options.setdefault("mode", "probe") == "probe":
            from examples.participant.probes import CASES

            require(
                options.get("case", "valid") in CASES, f"Unknown probe case. Choose from {CASES}"
            )
        else:
            require(
                "case" not in options and options.get("model"),
                "Expected a model without a probe case",
            )
        params["verifier"] = {}
        model = options.pop("model", "script-v1")
        params["agents"] = [
            dict(
                import_path="hlbench.agent:HeuristicMLAgent",
                # Allow controller startup/cleanup outside the metered author clock.
                override_timeout_sec=RULES["time_s"] + 3600,
                skip_model_parsing=True,
                model_name=model,
                kwargs=options,
            )
        ]
    JobConfig.model_validate(params)
    return params


class Job:
    """Verify shared inputs once, before looking at any individual outcome."""

    def __init__(self, directory, *, config=None):
        self.directory = directory
        config = JobConfig.model_validate(
            read(directory / "config.json") if config is None else config
        )
        summary = JobResult.model_validate(read(directory / "result.json"))
        raw_lock = (directory / "lock.json").read_bytes()
        lock = JobLock.model_validate(decode(raw_lock), extra="forbid")
        originals = {t.source: t for t in config.tasks}
        require(
            config.retry.max_retries == 0
            and config.n_samples == 1
            and not summary.stats.n_retries
            and summary.n_total_trials == len(lock.trials) == len(config.tasks) == len(originals)
            and lock.harbor.version == RULES["runner"]["version"]
            and lock.retry == config.retry
            and lock.n_concurrent_trials == config.n_concurrent_trials
            and {t.task.source for t in lock.trials} == set(originals),
            "Unverified or retried Harbor job",
        )
        self.config, self.summary = config, summary
        self.locks = {t.task.source: t for t in lock.trials}
        self.lock_sha256 = hashlib.sha256(raw_lock).hexdigest()
        if config.is_regrade:
            require(len(config.source_jobs) == 1, "Expected one source job")
            return
        # Rebuild Harbor's locks from current content. Recorded paths describe
        # the original deployment and need not exist here.
        tasks = [TaskConfig(path=package(t), source=t) for t in originals]
        plan = JobPlan.from_resolved(
            config,
            job_id=summary.id,
            task_configs=tasks,
            metrics={},
            task_download_results={
                t.get_task_id(): TaskDownloadResult(path=t.path, cached=True, download_time_sec=0)
                for t in tasks
            },
        )
        require(lock == plan.job_lock, "Changed Harbor job lock")
        self.expected = {t.task.source: t for t in plan.trial_configs}
        for name, wanted in self.expected.items():
            wanted.task = originals[name]

    def diagnostic(self, trial, grant, origin):
        # Harbor 0.32 Job._build_regrade_trial_configs inherits the source agent
        # and artifacts. Resolve saved source paths relative to the moved store.
        config = self.config
        source = trial.config.source_trial
        require(
            source.type == "local"
            and source.path.parent == config.source_jobs[0].path
            and trial.agent_execution is None
            and source.trial_id != trial.id,
            "Regrade is not diagnostic",
        )
        lock = self.locks[trial.source]
        require(origin.name == source.path.name, "Wrong source trial")
        raw = read(origin / "result.json")
        original = self._result(raw)
        original_lock = read(origin / "lock.json")
        require(
            original.id == source.trial_id
            and str(original.config.job_id) == grant.job_id
            and digest(raw["config"]) == digest(read(origin / "config.json"))
            and read(origin.parent / "lock.json")["trials"].count(original_lock) == 1
            and original.source == trial.source
            and original.trial_name == origin.name
            and not original.config.is_regrade
            and original.agent_result.metadata == grant.reference(),
            "Changed original trial",
        )
        wanted = TrialConfig(
            task=next(t for t in config.tasks if t.source == trial.source),
            trials_dir=config.jobs_dir / config.job_name,
            timeout_multiplier=config.timeout_multiplier,
            verifier_timeout_multiplier=config.verifier_timeout_multiplier,
            environment_build_timeout_multiplier=config.environment_build_timeout_multiplier,
            agent=original.config.agent,
            environment=config.environment,
            verifier=config.verifier,
            override_error_policy=config.override_error_policy,
            artifacts=original.config.artifacts,
            job_id=self.summary.id,
            source_trial=source,
        )
        expected = build_trial_lock(
            trial_config=wanted,
            task_download_result=TaskDownloadResult(
                path=package(trial.source), cached=True, download_time_sec=0
            ),
            source_trial_dir=origin,
        )
        require(
            lock == expected
            and lock.source_trial.task.digest == grant.source["package_digest"]
            and lock.source_trial.task.source == trial.source,
            "Changed diagnostic lock",
        )
        self._check_config(trial, wanted)

    @staticmethod
    def _result(raw):
        # Validate the JSON types before Harbor normalizes strings and booleans.
        if raw.get("verifier_result") is not None:
            rewards = raw["verifier_result"]["rewards"]
            require(
                isinstance(rewards, dict)
                and all(type(v) in (float, int) for v in rewards.values()),
                "Non-numeric Harbor reward",
            )
        return TrialResult.model_validate(raw)

    def trial(self, folder):
        p = TrialPaths(folder)
        require(folder.parent == self.directory and not folder.is_symlink(), "Wrong trial path")
        raw = read(p.result_path)
        trial = self._result(raw)
        lock = TrialLock.model_validate(read(p.lock_path), extra="forbid")
        name = trial.source
        require(
            name in self.locks
            and trial.finished_at
            and str(trial.id) == raw["id"]
            and trial.config.job_id == self.summary.id
            and trial.trial_name == trial.config.trial_name == folder.name
            and trial.config.is_regrade == self.config.is_regrade
            and trial.task_id == trial.config.task.get_task_id()
            and trial.agent_info.name == "heuristicml"
            and trial.agent_info.version == RULES["version"]
            and raw["reward_valid"] is trial.reward_valid
            and digest(raw["config"]) == digest(read(p.config_path))
            and lock.model_dump() == self.locks[name].model_dump(),
            "Unverified Harbor trial or trial lock",
        )
        if not self.config.is_regrade:
            self._check_config(trial, self.expected[name])
        return trial

    @staticmethod
    def _check_config(trial, wanted):
        wanted = wanted.model_copy(update={"trial_name": trial.trial_name})
        require(
            digest(trial.config.model_dump(mode="json")) == digest(wanted.model_dump(mode="json"))
            and trial.trial_uri == (wanted.trials_dir / wanted.trial_name).as_uri(),
            "Trial configuration changed",
        )

    def admitted(self, folder, trial, event):
        return (
            event["origin_trial"] == str(trial.id)
            and event["job_id"] == str(self.summary.id)
            and event["job_lock_sha256"] == self.lock_sha256
            and starts.directory(self.directory.parent.parent, event) == folder
        )

    @property
    def registered(self):
        return not self.config.is_regrade and any(
            a.kwargs.get("mode") == "registered" for a in self.config.agents
        )

    def folders(self):
        return sorted(
            p for p in self.directory.iterdir() if p.is_dir() and p.name != ".harbor-upload"
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("probe", "registered", "external", "regrade"))
    cli.add_argument("--task", action="append", required=True, choices=discover())
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--model")
    cli.add_argument("--wave", type=int)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--driver")
    cli.add_argument("--effort")
    cli.add_argument("--window", type=int)
    cli.add_argument("--case", help="Diagnostic case for probe mode (default: valid)")
    a = cli.parse_args()
    home = Path(os.environ["HML_HOME"]).resolve()
    for sub in ("sessions", "records", "jobs"):
        (home / sub).mkdir(parents=True, mode=0o700, exist_ok=True)
    author = dict(mode=a.mode)
    if a.case is not None and a.mode != "probe":
        cli.error("--case requires probe mode")
    if a.mode == "probe":
        author.update(case=a.case if a.case is not None else "valid")
    elif a.mode == "external":
        if not (a.model and a.driver and a.effort):
            cli.error("Supply --model, --driver and --effort")
        author.update(model=a.model, driver=a.driver, effort=a.effort, window=a.window)
    elif a.mode == "registered":
        lock = read(home / "freeze.json")
        if (
            a.model not in lock["rules"]["models"]
            or a.wave is None
            or not 1 <= a.wave <= RULES["attempts_per_cell"]
            or not set(a.task) <= set(lock["tasks"])
        ):
            cli.error("Choose an enrolled --model, --task and --wave")
        author.update(
            profile=a.model,
            model=lock["rules"]["models"][a.model]["model"],
            wave=a.wave,
            resume=a.resume,
        )
    if bool(a.source) != (a.mode == "regrade"):
        cli.error("--source is required only for regrade")
    result = config(a.task, home=home, name=a.out.stem, author=author, source=a.source)
    create(a.out, result)
    print("harbor run -c", a.out)
