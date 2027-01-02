"""Verify a Start independently. Close a campaign only after accounting for every Job."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from harbor.models.job.result import JobStats
from harbor.models.trial.artifact_manifest import ArtifactManifestEntry
from harbor.models.trial.paths import TrialPaths

from . import (
    audit,
    classics,
    comparison,
    execution,
    measurement,
    preflight,
    review,
    starts,
    submission,
)
from .history import History
from .job import Job
from .records import digest, read, require, validate_name
from .suite import metadata, package


def _grade(paths, trial, task, grant, record):
    diagnostic = trial.config.is_regrade
    grant.verify(trial.config.model_dump(mode="json"), task, trial_id=str(trial.id))
    doc = task.doc
    [artifact] = doc["artifacts"]
    delivery = paths.host_artifact_path(artifact.get("service", "main"), artifact["source"])
    # Keep the raw decoder's duplicate-key check, then use Harbor's entry schema.
    entries = [
        ArtifactManifestEntry.model_validate(x, strict=True, extra="forbid")
        for x in read(paths.artifacts_manifest_path)
    ]
    [item] = [e for e in entries if e.source != "/logs/artifacts"]
    require(
        item.status == "ok"
        and item.type == "directory"
        and item.exclude == []
        and item.service == artifact.get("service")
        and item.source == artifact["source"]
        and item.destination == delivery.relative_to(paths.trial_dir).as_posix(),
        "Missing Harbor artifact",
    )
    evidence = measurement.Measurement(task, delivery, record, grant=grant)
    native, rewards = evidence.verify(paths.verifier_dir, diagnostic=diagnostic)
    require(
        not paths.reward_text_path.exists()
        and trial.verifier_result.rewards == rewards
        and trial.reward_valid is bool(rewards),
        "Reward mismatch",
    )
    return native


def _author(home, paths, trial, grant, reg, campaign):
    source = grant.source
    ident = source["id"]
    attempt = home / "attempts" / ident
    state = read(attempt / "state.json")
    trajectory = paths.agent_dir / "trajectory.json"
    intent = reg.check_author(attempt, state)
    history = History(attempt, state)
    packet = None
    if state["delivered"]:
        packet = review.packet(history, reg.tasks[trial.source], intent["prompt_sha256"])
    else:
        for _ in history:
            pass
    require(
        state["id"] == ident
        and state["task"] == trial.source
        and read(trajectory)["session_id"] == state["author_trial"]
        and all(
            getattr(trial.agent_result, field) == state["usage"].get(key)
            for field, key in (
                ("n_input_tokens", "input_tokens"),
                ("n_output_tokens", "output_tokens"),
                ("n_cache_tokens", "cached_tokens"),
            )
        ),
        "Changed history, enrollment or usage",
    )
    if campaign:
        campaign.check_author(trial, grant, state, intent)
    else:
        require(
            state["author_trial"] == grant.trial
            and digest(reg.manifest["conditions"]) == digest(grant.limits)
            and intent["environment"] is None
            and intent["preflight"] is None,
            "Changed standalone trial",
        )
    expected = execution.closure(
        intent, state, source["conditions"], history.sha256, submission.sha(trajectory)
    )
    closed = read(home / "sessions" / ident / "closed.json")
    require(digest(closed) == digest(source) == digest(expected), "Changed author closure")
    return state, packet


def _position(job, folder, trial, *, campaign=None, start=None):
    require(
        not trial.recorded_exceptions()
        and trial.agent_result is not None
        and trial.verifier_environment_mode == "separate"
        and trial.verifier_result is not None,
        f"Unresolved Harbor incident in {folder.name}",
    )
    home = job.directory.parent.parent
    paths = TrialPaths(folder)
    grant = execution.Grant.read(home, trial.agent_result.metadata)
    source = grant.source
    ident, mode = source["id"], source["mode"]
    name = validate_name(trial.source)
    candidates = campaign.trials.get(grant.trial_name, ()) if campaign else None
    origin = starts.original_directory(home, grant, candidates=candidates)
    diagnostic = trial.config.is_regrade
    reg = None
    if diagnostic:
        job.diagnostic(trial, grant, origin)
    else:
        require(origin == folder and (start is not None) == (mode == "registered"), "Wrong Start")
        if start:
            start.check_grant(grant)
            reg = campaign.registration
        else:
            reg = classics.Registration(read(home / "attempts" / ident / "freeze.json"))

    if reg:
        task = reg.tasks[name]
        enrolled = reg.manifest["tasks"][name]
        require(digest(source["data"]) == digest(enrolled["data"]), "Wrong enrolled inputs")
    else:
        task = audit.Task(package(name))
        fp = dict(source["data"], definition_sha256=task.definition_sha256)
        enrolled = classics.enrollment(task, fp)
        execution.check(source)
    require(
        trial.task_name == task.doc["task"]["name"]
        and job.locks[name].task.digest == enrolled["package_digest"]
        and (diagnostic or source["package_digest"] == enrolled["package_digest"]),
        "Wrong task, digest or source",
    )
    native = _grade(paths, trial, task, grant, origin / "measurement")
    if diagnostic:
        return dict(native, mode="diagnostic", eligibility="unavailable")

    state, packet = _author(home, paths, trial, grant, reg, campaign)
    verdict = gate = None
    if packet:
        require(packet["source_sha256"] == source["source_sha256"], "Wrong final nomination")
        verdict = review.sealed(home / "attempts" / ident, packet)
        if mode != "probe" and verdict is None:
            return dict(
                id=ident,
                mode=mode,
                task=name,
                origin_trial=grant.trial,
                status="awaiting_review",
                eligibility="pending",
            )
        gate = dict(native, metrics=native["receipt"].get("metrics"))
    if mode == "probe":
        return dict(native, id=ident, mode=mode, eligibility="unavailable")
    return dict(
        comparison.trial(state, verdict, gate),
        mode=mode,
        origin_trial=grant.trial,
        gate_sha256=digest(native["receipt"]),
        environment_sha256=source["environment_sha256"],
        closed_utc=verdict["closing_vote"]["recorded_utc"] if verdict else state["ended_utc"],
    )


def _interruption(folder, trial, ident):
    errors = sorted({e.exception_type for e in trial.recorded_exceptions()})
    starts.require_unmeasured(folder)
    require(
        errors and trial.verifier_result is None, "Unresolved or duplicate original measurement"
    )
    return dict(id=ident, trial=str(trial.id), errors=errors)


def _identity(trial):
    args = trial.config.agent.kwargs
    return starts.position(args["profile"], trial.source, args["wave"])


class Campaign:
    """Read one registration and its ordered Start chains from the authoritative store."""

    def __init__(self, home):
        self.home = home.resolve(strict=True)
        manifest = read(self.home / "freeze.json")
        self.registration = classics.Registration(manifest)
        require(self.registration.models, "Expected a registered campaign")
        self.jobs = read(self.home / "jobs.json")
        self.starts = starts.admissions(self.home, self.registration.freeze, self.jobs)
        self.deployment = preflight.deployment(self.home, manifest)
        self.probes = {}
        # Directory names are locators only. Consult only matching configs for each Start.
        self.trials = {}
        for path in (self.home / "jobs").glob("*/*/config.json"):
            self.trials.setdefault(path.parent.name, []).append(path)

    def check_author(self, trial, grant, state, intent):
        model = state["model"]
        if model not in self.probes:
            self.probes[model] = preflight.require_probe(
                self.home, self.registration.manifest, model
            )
        preflight.require_conditions(grant.source["conditions"])
        args = trial.config.agent.kwargs
        require(
            intent["environment"] == digest(self.deployment)
            and intent["preflight"] == self.probes[model]
            and grant.image == self.deployment["images"][trial.source]
            and args["profile"] == model
            and type(args["wave"]) is int
            and args["wave"] == state["wave"]
            and trial.config.agent.model_name == self.registration.models[model]["model"],
            "Wrong deployment or position",
        )

    def verify(self, start, observed):
        """The same verification for a single Start and a full sweep, including predecessors."""
        incidents = []
        for event in start.admissions:
            folder = starts.directory(self.home, event)
            require(folder in observed, "Missing original handoff")
            job, trial = observed.pop(folder)
            require(
                job.registered
                and _identity(trial) == start.id
                and job.admitted(folder, trial, event),
                "Wrong original admission",
            )
            if event is not start.latest:
                incidents.append(_interruption(folder, trial, start.id))
        return _position(job, folder, trial, campaign=self, start=start), incidents

    def read(self, position, current=None):
        require(position in self.starts, "Missing registered Start")
        start = self.starts[position]
        observed = {}
        for event in start.admissions:
            folder = starts.directory(self.home, event)
            if current and event is start.latest:
                job, trial = current
                require(folder == job.directory / trial.trial_name, "Not the authorized trial")
            else:
                job = Job(folder.parent)
                trial = job.trial(folder)
            observed[folder] = job, trial
        return self.verify(start, observed)[0]

    def close(self):
        schedule = self.home / "schedule.json"
        if schedule.exists():
            plan = read(schedule)
            require(
                plan["freeze"] == self.registration.freeze and plan["order"] == list(self.starts),
                "Actual Start sequence differs from registered order",
            )
        observed = {}
        origins = set()
        for directory in sorted((self.home / "jobs").iterdir()):
            if not directory.is_dir():
                continue
            require(directory.resolve() == directory, "Linked Job directory")
            config = read(directory / "config.json")
            if config.get("source_jobs") or not any(
                a.get("kwargs", {}).get("mode") == "registered" for a in config["agents"]
            ):
                continue
            job = Job(directory, config=config)
            seen = set()
            expected = JobStats()
            for folder in job.folders():
                trial = job.trial(folder)
                require(
                    _identity(trial) in self.starts
                    and trial.id not in origins
                    and trial.source not in seen,
                    "Duplicate trial or unregistered position",
                )
                seen.add(trial.source)
                origins.add(trial.id)
                observed[folder] = job, trial
                expected.increment(trial)
            stats = job.summary.stats
            require(
                job.summary.finished_at
                and seen == set(job.locks)
                and stats.n_completed_trials == expected.n_completed_trials
                and stats.n_errored_trials == expected.n_errored_trials
                and stats.n_cancelled_trials == expected.n_cancelled_trials
                and not (stats.n_running_trials or stats.n_pending_trials),
                "Missing or inconsistent Job evidence",
            )
        records, incidents = [], []
        for start in self.starts.values():
            row, prior = self.verify(start, observed)
            records.append(row)
            incidents.extend(prior)
        for folder, (_, trial) in observed.items():
            incidents.append(_interruption(folder, trial, _identity(trial)))
        return records, incidents


def read_start(campaign: Path, position: str) -> dict:
    return Campaign(campaign).read(position)


def final_comparison(campaign):
    """Only full closeout covers unindexed trials, complete roster, order and reviews."""
    study = Campaign(campaign)
    manifest = study.registration.manifest
    records, incidents = study.close()
    if not records or any(row["status"] == "awaiting_review" for row in records):
        raise ValueError("Position lacks a final outcome or review")
    # Compare actual instants, never the reader's time zone or wall clock.
    closed = [datetime.fromisoformat(r["closed_utc"]) for r in records]
    if any(t.tzinfo is None for t in closed):
        raise ValueError("Position close time requires an explicit UTC offset")
    data = comparison.summarize(
        records,
        {},
        freeze=study.registration.freeze,
        models=manifest["rules"]["models"],
        tasks=manifest["rules"]["tasks"],
        updated=max(closed).astimezone(UTC).isoformat(),
    )
    if len(records) != len(data["trials"]):
        raise ValueError("Incomplete campaign. Supply one verified original per Start")
    rows = {row["id"]: row for row in data["trials"]}
    data.update(
        trials=[rows[record["id"]] for record in records],
        purpose=manifest["purpose"],
        jobs_sha256=digest(study.jobs),
        incidents=incidents,
    )
    return data


def inspect(directory, name=None):
    """Report all available trials, retaining incidents beside successful outcomes."""
    directory = Path(directory).resolve(strict=True)
    job = Job(directory)
    campaign = Campaign(directory.parent.parent) if job.registered else None
    rows, seen = [], set()
    for folder in [directory / validate_name(name)] if name else job.folders():
        try:
            trial = job.trial(folder)
            require(trial.source not in seen, "Duplicate trial for the same source")
            seen.add(trial.source)
            rows.append(
                campaign.read(_identity(trial), (job, trial))
                if campaign
                else _position(job, folder, trial)
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            rows.append(dict(trial=folder.name, status="incident", reason=str(exc)))
    if name:
        return rows
    for name in sorted(set(job.locks) - seen):
        rows.append(dict(task=name, status="incident", reason="Missing verified Harbor trial"))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("--trial", help="Verify just this original Harbor trial directory name")
    args = cli.parse_args()
    rows = inspect(args.job, args.trial)
    output = []
    for row in rows:
        if row["status"] == "incident":
            output.append(row)
            continue
        summary = {
            k: row[k]
            for k in (
                "task",
                "mode",
                "status",
                "eligibility",
                "score",
                "origin_trial",
                "source_sha256",
                "id",
            )
            if k in row
        }
        spec = metadata(row["task"])
        summary.update(metric=spec["metric"], n=spec["n"])
        output.append(summary)
    print(json.dumps(output, indent=2, allow_nan=False))
    incidents = [r["reason"] for r in rows if r["status"] == "incident"]
    if incidents:
        cli.exit(1, "\n".join(incidents) + "\n")
