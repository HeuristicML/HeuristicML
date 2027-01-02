"""Scientific commitments for a frozen delivery and the one trial allowed to measure it."""

import json
import re
from dataclasses import dataclass

from . import audit
from .records import create, decode, digest, read, require, validate_name
from .suite import ROOT, RULES, SUITE, package


def limits(task, env):
    runtime = task.doc["environment"]
    return dict(
        cpus=env["override_cpus"] or runtime["cpus"],
        memory_bytes=(env["override_memory_mb"] or runtime["memory_mb"]) * 1024**2,
    )


def require_runtime(source, conditions):
    require(
        conditions["image"] == source["image"]
        and all(conditions[k] == v for k, v in source["limits"].items()),
        "Deployment differs from approved conditions",
    )


def guest():
    """Inventory both runtime mounts. Hub packaging never runs in a trial."""
    files = {
        f"{folder.relative_to(ROOT)}/{name}": sha
        for folder in (ROOT / "hlbench", SUITE)
        for name, sha in audit.sources(folder).items()
    }
    files.pop("hlbench/hub.py", None)
    return files


def check(scope):
    """Compare the actual guest mounts with the registered build, independently of the host."""
    require(
        digest(guest()) == scope["guest_sha256"]
        and digest(read(SUITE / "rules.json")) == digest(RULES),
        "Guest implementation or suite differs from the freeze",
    )


def closure(intent, state, conditions, history, trajectory):
    """Commit the last developer and nomination independently of the transport trial."""
    scope = intent["scope"]
    require(
        state["status"] in ("delivered", "refused", "no_submission")
        and state["freeze"] == scope["freeze"]
        and state["id"] == scope["id"]
        and all(state[k] == intent[k] for k in ("model", "wave", "task"))
        and state["context_window"] == intent["window"]
        and state["delivered"] is (state["active"] is not None)
        and state["delivered"] is (state["status"] == "delivered"),
        "Author did not close",
    )
    chosen = state["nominations"][str(state["active"])] if state["delivered"] else {}
    return dict(
        scope,
        task=state["task"],
        mode=intent["mode"],
        intent_sha256=digest(intent),
        status=state["status"],
        active=state["active"],
        author_trial=state["author_trial"],
        state_sha256=digest(state),
        history_sha256=history,
        trajectory_sha256=trajectory,
        package_digest=intent["package_digest"],
        conditions=conditions,
        environment_sha256=intent["environment"] or digest(conditions),
        source_sha256=chosen.get("source_sha256"),
        submission_sha256=chosen.get("submission_sha256"),
    )


def grant_path(home, freeze, ident):
    return home / "records" / validate_name(freeze) / validate_name(ident) / "grant.json"


@dataclass(frozen=True)
class Grant:
    """Only the controller publishes this record. Harbor transports its reference."""

    source: dict
    trial: str
    job_id: str
    trial_name: str
    image: str
    limits: dict
    admission_sha256: str | None = None

    def reference(self):
        return dict(
            freeze=self.source["freeze"], id=self.source["id"], grant_sha256=digest(vars(self))
        )

    def seal(self, home):
        create(grant_path(home, self.source["freeze"], self.source["id"]), vars(self))

    @classmethod
    def read(cls, home, reference):
        path = grant_path(home, reference["freeze"], reference["id"])
        require(not path.is_symlink(), "Linked grant")
        raw = read(path)
        grant = cls(**raw)
        require(
            grant.reference() == reference and digest(raw) == reference["grant_sha256"],
            "Wrong grant or trial",
        )
        return grant

    def verify(self, config, task, *, trial_id=None):
        """Online and offline use the same original and diagnostic identity rules."""
        source = self.source
        prior = config.get("source_trial")
        env = config["verifier"].get("env")
        require(config["task"]["source"] == task.name == source["task"], "Foreign task")
        require(
            source["mode"] in ("probe", "registered", "external")
            and (self.admission_sha256 is not None) == (source["mode"] == "registered"),
            "Invalid grant kind",
        )
        task.check_revision(source["data"], diagnostic=bool(prior))
        require(re.fullmatch("sha256:[0-9a-f]{64}", self.image), "Invalid runtime image")
        if prior:
            require(
                prior["action"] == "regrade"
                and prior["trial_id"] == self.trial
                and config["job_id"] != self.job_id
                and trial_id != self.trial
                and env
                and set(env) == {"HML_DEFINITIONS"}
                and decode(env["HML_DEFINITIONS"])[task.name] == task.definition_sha256,
                "Invalid diagnostic trial",
            )
        else:
            require(
                not env
                and (trial_id is None or trial_id == self.trial)
                and config["job_id"] == self.job_id
                and config["trial_name"] == self.trial_name
                and config["agent"]["kwargs"]["mode"] == source["mode"]
                and digest(self.limits) == digest(limits(task, config["environment"])),
                "Wrong original trial or limits",
            )
        require_runtime(vars(self), source["conditions"])


def diagnostic_env(tasks):
    definitions = {name: audit.Task(package(name)).definition_sha256 for name in tasks}
    return {"HML_DEFINITIONS": json.dumps(definitions, sort_keys=True)}
