"""Record actual registered starts, including continuations, before author work."""

import fcntl
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from .records import digest, read, require, validate_name, write
from .submission import sha


def position(model, task, wave):
    require(type(wave) is int and wave > 0, "Invalid wave")
    return validate_name(f"{model}-{task}-{wave}")


@dataclass(frozen=True)
class Start:
    """A position within one freeze, with its admissions in actual order."""

    freeze: str
    id: str
    admissions: tuple

    @property
    def latest(self):
        return self.admissions[-1]

    def check_grant(self, grant):
        require(
            self.id == grant.source["id"]
            and self.freeze == grant.source["freeze"]
            and digest(self.latest) == grant.admission_sha256
            and self.latest["origin_trial"] == grant.trial
            and any(e["origin_trial"] == grant.source["author_trial"] for e in self.admissions),
            "Wrong original trial or Start",
        )

    def require_continuable(self, root):
        for event in self.admissions:
            previous = directory(root, event)
            require_unmeasured(previous)
            result = read(previous / "result.json")
            require(
                result["id"] == event["origin_trial"]
                and result["verifier_result"] is None
                and result.get("exception_info") is not None,
                "Previous trial is unresolved",
            )


def directory(root, entry):
    """Handoffs survive relocation. Never follow paths outside the original store."""
    job = Path(entry["job"])
    path = root / job / validate_name(entry["trial"])
    require(
        job.parent == Path("jobs")
        and job.name == validate_name(job.name)
        and path.resolve() == path,
        "Invalid trial handoff",
    )
    return path


def require_unmeasured(folder):
    """Neither admission nor inspection may advance past an occupied earlier phase."""
    store = folder / "measurement"
    require(
        folder.is_dir()
        and not store.is_symlink()
        and (not store.exists() or (store.is_dir() and not any(store.iterdir())))
        and not any(
            (folder / "verifier" / f).exists() for f in ("native.json", "reward.json", "reward.txt")
        ),
        "Unresolved or duplicate original measurement",
    )


def _schedule(root):
    path = root / "schedule.json"
    return digest(read(path)) if path.exists() else None


def admissions(root, freeze, jobs):
    """Retain the entire chain, ordered by first admission."""
    schedule = _schedule(root)
    chains = {}
    trials, folders = set(), set()
    require(isinstance(jobs, list), "Expected registered trial handoffs")
    for seq, entry in enumerate(jobs, 1):
        ident = validate_name(entry["id"])
        chain = chains.setdefault(ident, [])
        prior = chain[-1] if chain else None
        origin = entry["origin_trial"]
        folder = directory(root, entry)
        require(
            entry["freeze"] == freeze
            and entry["schedule_sha256"] == schedule
            and type(entry["sequence"]) is int
            and entry["sequence"] == seq
            and entry["resume"] is (prior is not None)
            and entry["previous_sha256"] == (digest(prior) if prior else None)
            and str(UUID(origin)) == origin
            and origin not in trials
            and folder not in folders
            and datetime.fromisoformat(entry["admitted_utc"]).utcoffset() is not None,
            "Conflicting or out-of-order Start evidence",
        )
        trials.add(origin)
        folders.add(folder)
        chain.append(entry)
    return {key: Start(freeze, key, tuple(chain)) for key, chain in chains.items()}


def admit(root, freeze, ident, trial, trial_dir, *, resume):
    """Serialize the short admission only. Concurrent author work may overlap."""
    path = root / "jobs.json"
    folder = Path(trial_dir).resolve()
    with (root / "freeze.json").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = read(path) if path.exists() else []
        start = admissions(root, freeze, jobs).get(ident)
        prior = start.latest if start else None
        require(resume or prior is None, "Start already admitted")
        require(
            prior is not None or not (root / "attempts" / ident / "state.json").exists(),
            "Cannot backfill a missing Start",
        )
        if start:
            start.require_continuable(root)
        entry = dict(
            sequence=len(jobs) + 1,
            admitted_utc=datetime.now(UTC).isoformat(),
            freeze=freeze,
            schedule_sha256=_schedule(root),
            id=ident,
            job=folder.parent.relative_to(root).as_posix(),
            job_id=read(folder / "config.json")["job_id"],
            job_lock_sha256=sha(folder.parent / "lock.json"),
            trial=folder.name,
            origin_trial=trial,
            resume=prior is not None,
            previous_sha256=digest(prior) if prior else None,
        )
        require(
            str(UUID(trial)) == trial and not any(e["origin_trial"] == trial for e in jobs),
            "Duplicate trial",
        )
        directory(root, entry)
        write(path, [*jobs, entry])
    return digest(entry)


def original_directory(home, grant, *, candidates=None):
    """A relocated Job may have a new name. Still require a unique original trial."""
    name = validate_name(grant.trial_name)
    if candidates is None:
        candidates = (home / "jobs").glob(f"*/{name}/config.json")
    matches = [
        p.parent
        for p in candidates
        if not p.is_symlink()
        and not p.parent.is_symlink()
        and not p.parent.parent.is_symlink()
        and read(p)["job_id"] == grant.job_id
    ]
    require(len(matches) == 1, "Missing or duplicate original trial")
    return matches[0]
