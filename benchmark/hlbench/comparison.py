"""Emit the public ML Classics result interface from reviewed per-trial receipts."""

import math
import re
from statistics import mean, stdev

from .audit import Task
from .records import now
from .starts import position
from .suite import RULES, package, summary

FIELDS = (
    "id",
    "freeze",
    "model",
    "task",
    "wave",
    "status",
    "delivered",
    "eligibility",
    "review_sha256",
    "score",
    "usage",
    "wall_s",
    "excluded_s",
    "timeout",
    "oom",
    "environment_sha256",
    "gate_sha256",
    "source_sha256",
    "origin_trial",
    "elapsed_s",
    "turns",
    "dev_cpu_s",
    "unknown_cpu_steps",
    "replay_cpu_s",
    "replay_wall_s",
    "reason",
    "milestones",
)


def valid_score(spec, score):
    return (
        type(score) in (int, float)
        and math.isfinite(score)
        and spec.get("minimum", -math.inf) <= score <= spec.get("maximum", math.inf)
    )


def _freeze_id(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Missing or invalid campaign freeze digest")
    return value


def trial(state, review=None, gate=None):
    """Join the first method verdict to the independent grade without altering either."""
    row = {k: state[k] for k in FIELDS if k in state}
    _freeze_id(row.get("freeze"))
    if state["status"] in ("refused", "no_submission"):
        if state["delivered"] or state["active"] or review is not None or gate is not None:
            raise ValueError("Unexpected submission for a missing delivery")
        return dict(row, eligibility="unavailable", score=None)
    if state["status"] != "delivered" or not state["delivered"] or not review or not gate:
        raise ValueError("Expected a closed submission, method review and independent gate")
    source = state["nominations"][str(state["active"])]["source_sha256"]
    if (
        source != review["source_sha256"]
        or source != gate["source_sha256"]
        or state["task"] != gate["task"]
    ):
        raise ValueError("Review or grade concerns a different submission")
    if review["eligibility"] not in ("eligible", "excluded", "disputed") or (
        (review["reason"] is None) != (review["eligibility"] == "eligible")
    ):
        raise ValueError("Inconsistent eligibility record")
    scored = gate["status"] == "scored"
    if scored:
        row["metrics"] = gate["metrics"]
    return dict(
        row,
        review_sha256=review["review_sha256"],
        eligibility=review["eligibility"],
        score=gate["score"],
        status=gate["status"],
        reason=review["reason"] or (state["reason"] if scored else gate["status"]),
        replay_cpu_s=gate.get("cpu_s"),
        replay_wall_s=gate.get("wall_s"),
        timeout=gate.get("timeout"),
        oom=gate.get("oom"),
        source_sha256=source,
    )


def build(records, controls, *, updated=None, freeze=None, roster=None, tasks):
    """Bind the whole roster to the requested manifest digest or the first verified result."""
    models = RULES["models"] if roster is None else roster
    if not models or any(RULES["models"].get(k) != v for k, v in models.items()):
        raise ValueError("Invalid campaign roster")
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Choose distinct tasks")
    chosen = {t: Task(package(t)) for t in tasks}
    specs = {t: summary(task.spec) for t, task in chosen.items()}
    data = summarize(records, controls, models=models, tasks=specs, freeze=freeze, updated=updated)
    for name, task in chosen.items():
        measured = [r for r in data["trials"] if r["task"] == name and r["status"] == "scored"]
        if measured:
            checks = task.checks()
            for row in measured:
                task.check_grade(row["metrics"], checks)
    return data


def summarize(records, controls, *, models, tasks, freeze, updated):
    """Aggregate checked task measurements. Importers must validate their own input first."""
    if freeze is not None:
        _freeze_id(freeze)
    attempts = RULES["attempts_per_cell"]
    waves = range(1, attempts + 1)
    plan = {
        position(m, t, i): dict(id=position(m, t, i), model=m, task=t, wave=i)
        for i in waves
        for t in tasks
        for m in models
    }
    seen = set()
    for r in records:
        ident = r["id"]
        if (
            ident not in plan
            or ident in seen
            or r.get("mode", "registered") != "registered"
            or r.get("version", RULES["version"]) != RULES["version"]
            or type(r["wave"]) is not int
            or any(r[k] != v for k, v in plan[ident].items())
        ):
            raise ValueError("Mismatched result identity")
        missing = r["status"] in ("refused", "no_submission")
        if (
            r["status"]
            not in (
                "scored",
                "timeout",
                "oom",
                "invalid_output",
                "solver_error",
                "refused",
                "no_submission",
            )
            or type(r.get("delivered")) is not bool
            or r["delivered"] == missing
            or missing
            and (r.get("eligibility") != "unavailable" or r.get("review_sha256") is not None)
        ):
            raise ValueError("Inconsistent terminal outcome")
        if r["status"] == "scored" and (
            r["delivered"] is not True or not valid_score(tasks[r["task"]], r.get("score"))
        ):
            raise ValueError("A scored submission requires a valid numeric grade")
        if r["status"] != "scored" and r.get("score") is not None:
            raise ValueError("Only scored submissions can carry a grade")
        if r.get("delivered") is True and (
            r.get("eligibility") not in ("eligible", "excluded", "disputed")
            or not isinstance(r.get("review_sha256"), str)
            or not re.fullmatch("[a-f0-9]{64}", r["review_sha256"])
        ):
            raise ValueError("A delivered result requires a sealed method review")
        # Check failures and exclusions too. They determine the denominator.
        recorded = _freeze_id(r.get("freeze"))
        if freeze is None:
            freeze = recorded
        elif recorded != freeze:
            raise ValueError(
                f"Campaign freeze mismatch for {ident}: expected {freeze}, got {recorded}"
            )
        seen.add(ident)
        plan[ident].update({k: r[k] for k in FIELDS if k in r})
        if r["status"] == "scored":
            if r["score"] != r["metrics"]["score"]:
                raise ValueError("Score mismatch")
            plan[ident]["metrics"] = r["metrics"]
    for row in plan.values():
        row.setdefault("freeze", freeze)
        row.setdefault("status", "planned")
        row.setdefault("eligibility", "pending")
        row.setdefault("milestones", [])
        for f in FIELDS:
            row.setdefault(f, None)
    cells = []
    for t in tasks:
        for m in models:
            rows = [plan[position(m, t, i)] for i in waves]
            scores = [
                r["score"] if r["eligibility"] == "eligible" and r["status"] == "scored" else None
                for r in rows
            ]
            complete = None not in scores
            cells.append(
                dict(
                    task=t,
                    model=m,
                    planned=attempts,
                    delivered=sum(r["delivered"] is True for r in rows),
                    eligible=attempts - scores.count(None),
                    scores=scores,
                    mean=mean(scores) if complete else None,
                    std=stdev(scores) if complete else None,
                )
            )
    return dict(
        schema_version=1,
        freeze=freeze,
        suite=RULES["suite"],
        version=RULES["version"],
        updated_utc=updated or now(),
        models=models,
        tasks=tasks,
        trials=list(plan.values()),
        cells=cells,
        baselines=controls,
    )
