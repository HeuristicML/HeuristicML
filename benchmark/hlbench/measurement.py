"""Measure once. Publication, receipt retrieval and offline reads check the same facts."""

import math
import os
import re
import time
import uuid

from . import audit, records, submission
from .records import digest, read, require, validate_name
from .suite import RULES


def claim(grant, phase, predecessor=None, *, original=None):
    intent = dict(phase=phase, predecessor_sha256=digest(predecessor) if predecessor else None)
    if isinstance(grant, dict):
        intent["selection_sha256"] = digest(grant)
    else:
        intent["grant_sha256"] = digest(vars(grant))
    if original is not None:
        intent["original_sha256"] = digest(original)
    return intent


def completed(directory, intent):
    """Read a phase after a lost reply. No part of this path can claim work."""
    claim, receipt = directory / "claim.json", directory / "receipt.json"
    require(
        not directory.is_symlink()
        and claim.is_file()
        and receipt.is_file()
        and not claim.is_symlink()
        and not receipt.is_symlink(),
        "Reconcile unresolved or conflicting execution",
    )
    claimed, result = read(claim), read(receipt)
    require(
        digest(claimed) == digest(intent) and digest(result["claim"]) == digest(claimed),
        "Conflicting receipt",
    )
    return result


def once(directory, intent, execute, *, check=None):
    """An existing directory, even with a lost claim, can never start work again."""
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        result = completed(directory, intent)
        if check:
            check(result)
        return result
    records.sync(directory.parent)
    records.create(directory / "claim.json", intent)
    started = time.time()
    result = dict(claim=intent, started=started, **execute(directory))
    result.update(ended=time.time())
    if check:
        check(result)
    records.sync_tree(directory)
    records.create(directory / "receipt.json", result)
    return result


def solver_status(info, files, phase, checks):
    """Classify a participant process independently of any reported status."""
    require(
        type(info["exit"]) is int
        and type(info["timeout"]) is type(info["oom"]) is bool
        and info["cancelled"] is False
        and info["limit_s"] == RULES["entry_point_s"]
        and (not info["oom"] or info["exit"] in (-9, 137)),
        "Invalid execution or budget",
    )
    elapsed = audit.number(info["elapsed_s"], 0)
    limit = RULES["entry_point_s"]
    require(
        elapsed >= limit if info["timeout"] else elapsed <= limit,
        "Execution time contradicts frozen budget",
    )
    audit.number(info["usage"]["cpu_s"], 0)
    audit.count(info["usage"]["peak_bytes"])
    if files is not None:
        require(
            isinstance(files, dict)
            and all(
                path
                and not {"", ".", ".."}.intersection(path.split("/"))
                and isinstance(value, str)
                and re.fullmatch("[a-f0-9]{64}", value)
                for path, value in files.items()
            ),
            "Malformed prediction manifest",
        )
    if info["timeout"]:
        return "timeout"
    if info["oom"]:
        return "oom"
    if info["exit"]:
        return "solver_error"
    # A null manifest means the output tree contained links or special files.
    if files is None or (
        "valid_predictions" in checks and not checks["valid_predictions"](phase, files)
    ):
        return "invalid_output"
    return "ok"


def check_measurement(phase, receipt, selected, predecessor, checks):
    """A failed predecessor or non-delivery must not buy another execution."""
    skipped = selected["source_sha256"] is None
    if skipped:
        require(
            selected["status"] in ("refused", "no_submission", "invalid_submission"),
            "Invalid non-delivery",
        )
    if predecessor is not None and predecessor["status"] != "ok":
        skipped = True
        status = predecessor["status"]
    else:
        status = selected["status"]
    if skipped:
        require("execution" not in receipt and "predictions" not in receipt, "Unexpected execution")
    else:
        require(status == "delivered", "Invalid selection")
        status = solver_status(receipt["execution"], receipt["predictions"], phase, checks)
    if phase == "grade" and status == "ok":
        scoring = receipt["scoring"]
        require(
            type(scoring["exit"]) is int
            and scoring["exit"] in (0, os.EX_DATAERR)
            and scoring["limit_s"] == RULES["judge_limit_s"],
            "Invalid scoring or budget",
        )
        audit.number(scoring["elapsed_s"], 0, RULES["judge_limit_s"])
        audit.number(scoring["cpu_s"], 0)
        status = "scored" if scoring["exit"] == 0 else "invalid_output"
    else:
        require("scoring" not in receipt, "Unexpected scoring")
    span = audit.number(receipt["ended"], 0) - audit.number(receipt["started"], 0)
    measured = sum(receipt[k]["elapsed_s"] for k in ("execution", "scoring") if k in receipt)
    # Guest elapsed counters use a monotonic clock. Phase timestamps use UTC.
    require(span >= 0 and measured <= span + 0.001, "Execution outside phase interval")
    require(receipt["status"] == status, "Status contradicts execution")


def check_conditions(grant, conditions, *, diagnostic):
    selected = grant.source
    if not diagnostic:
        from . import execution

        execution.require_runtime(vars(grant), conditions)
    image = conditions["image"]
    require(
        isinstance(image, str)
        and re.fullmatch(r"sha256:[0-9a-f]{64}", image)
        and (
            selected["mode"] != "registered" or digest(conditions) == digest(selected["conditions"])
        ),
        "Deployment differs from approved conditions",
    )


class Measurement:
    """Resolve the original evidence once in each independent trust context."""

    def __init__(self, task, delivery, record, *, collection=False, grant=None, selection=None):
        require((grant is None) != (selection is None), "Expected one submission authority")
        self.task = task
        self.grant = grant
        self.source = grant.source if grant is not None else selection
        self.delivery = delivery
        self.record = record
        self.checks = task.checks()
        self.prior = None
        phase = self.checks.get("PREDECESSOR")
        require(not phase or bool(task.doc["verifier"].get("collect")), "Unexpected phase contract")
        if phase:
            require(validate_name(phase) != "grade", "Invalid predecessor")
            if not collection:
                if grant:
                    self.prior = self.read(record / phase, phase)
                else:
                    self.prior = read(delivery / (phase + ".json"))
                    require(self.prior["claim"] == claim(self.source, phase), "Wrong phase binding")
                    self.validate(delivery, self.prior, phase, diagnostic=False)
                self.check_transfer(delivery, self.prior)
        self.phase = phase if collection else "grade"
        require(self.phase, "No collection phase")

    def check_delivery(self, folder):
        reference = self.grant.reference() if self.grant else self.source
        require(
            digest(read(folder / "reference.json")) == digest(reference), "Unconfirmed selection"
        )
        selected = self.source
        if selected["source_sha256"] is None:
            require(
                selected["status"] in ("refused", "no_submission", "invalid_submission")
                and selected["submission_sha256"] is None
                and not (folder / "program").exists()
                and not (folder / "submission.json").exists(),
                "Missing delivery",
            )
            return None
        receipt = read(folder / "submission.json")
        require(
            selected["status"] == "delivered"
            and submission.sha(folder / "submission.json") == selected["submission_sha256"]
            and digest(submission.source_manifest(receipt)) == selected["source_sha256"],
            "Wrong submission receipt",
        )
        submission.check(
            folder / "program", receipt, self.task.spec["entrypoints"], transported=True
        )
        return receipt

    def confirm_predecessor(self):
        """A live execution separates two independent observations of the handoff."""
        if self.prior is None:
            return
        phase = self.prior["claim"]["phase"]
        if not self.grant:
            self.check_transfer(self.delivery, self.prior)
            return
        directory = self.record / phase
        require(
            digest(completed(directory, claim(self.grant, phase))) == digest(self.prior),
            "Changed predecessor during measurement",
        )
        self.checks["check_artifact"](directory, self.prior)
        self.check_transfer(self.delivery, self.prior)

    def commit(self, execute, *, diagnostic_log):
        """Read, or claim the only permitted phase. Diagnostics have a separate target."""
        diagnostic = diagnostic_log is not None
        if diagnostic:
            require(self.phase == "grade", "Only final grades can be diagnosed")
            original = self.read(self.record / "grade", "grade")
            directory = diagnostic_log / "diagnostic"
        else:
            original = None
            directory = self.record / self.phase
        intent = claim(self.grant or self.source, self.phase, self.prior, original=original)

        def check(receipt):
            self.validate(directory, receipt, self.phase, diagnostic=diagnostic)

        receipt = once(directory, intent, execute, check=check)
        if not diagnostic:
            records.hand_back(directory, self.record)
        return receipt

    def check_transfer(self, folder, receipt):
        phase = receipt["claim"]["phase"]
        require(
            digest(read(folder / (phase + ".json"))) == digest(receipt), "Wrong predecessor receipt"
        )
        self.checks["check_artifact"](folder, receipt)

    def read(self, directory, phase, *, original=None):
        intent = claim(self.grant, phase, self.prior, original=original)
        receipt = completed(directory, intent)
        self.validate(directory, receipt, phase, diagnostic=original is not None)
        return receipt

    def validate(self, directory, receipt, phase, *, diagnostic):
        source = self.source
        expected = (
            self.task.definition_sha256 if diagnostic else source["data"]["definition_sha256"]
        )
        require(
            receipt["definition_sha256"] == expected
            and isinstance(receipt["host"], str)
            and receipt["host"],
            "Wrong phase definition or deployment",
        )
        if self.grant:
            check_conditions(self.grant, receipt["conditions"], diagnostic=diagnostic)
        else:
            require(receipt["conditions"]["image"] == self.source["image"], "Changed task runtime")
        check_measurement(phase, receipt, source, self.prior, self.checks)
        if receipt["status"] == "scored":
            metrics = receipt["metrics"]
            self.task.check_grade(metrics, self.checks)
            require(
                receipt["predictions"]
                and digest(read(directory / "score/metrics.json")) == digest(metrics)
                and submission.sha(directory / "score/examples.json") == receipt["examples_sha256"],
                "Changed scored evidence",
            )
        else:
            require(
                "metrics" not in receipt
                and "examples_sha256" not in receipt
                and not (directory / "score/metrics.json").exists(),
                "Unscored phase carries metrics",
            )
        if phase != "grade":
            self.checks["check_artifact"](directory, receipt)
        elif self.prior is not None:
            self.checks["check_evidence"](self.delivery, self.prior, receipt)

    def verify(self, log, *, diagnostic):
        self.check_delivery(self.delivery)
        grade = self.read(self.record / "grade", "grade")
        if diagnostic:
            grade = self.read(log / "diagnostic", "grade", original=grade)
        native, rewards = self.project(grade, diagnostic=diagnostic)
        for name, expected in (("native.json", native), ("reward.json", rewards)):
            path = log / name
            require(
                not path.is_symlink()
                and (not path.exists() or digest(read(path)) == digest(expected)),
                "Inconsistent phase evidence",
            )
        return native, rewards

    def project(self, receipt, *, diagnostic):
        if self.grant:
            native = outcome(self.grant, receipt, self.prior, diagnostic=diagnostic)
        else:
            native = dict(
                schema="heuristicml.measurement.v1",
                id=str(uuid.uuid4()),
                selection=self.source,
                eligibility="unreviewed",
                status=receipt["status"],
                receipt=receipt,
                prior=self.prior,
            )
        metrics = receipt.get("metrics")
        return native, {metrics["metric"]: metrics["score"]} if metrics else {}


def outcome(grant, receipt, predecessor, *, diagnostic):
    """Reconstruct the native record from checked phases, counting only work done here."""
    metrics = receipt.get("metrics")
    status = receipt["status"]
    phases = [receipt]
    if not diagnostic and predecessor is not None:
        phases.insert(0, predecessor)
    steps = [phase[k] for phase in phases for k in ("execution", "scoring") if k in phase]
    failure = (
        predecessor
        if predecessor and predecessor.get("status") != "ok" and "execution" not in receipt
        else receipt
    )
    info = failure.get("execution", {})
    return dict(
        # The verifier runs Python 3.11 and controllers use 3.12 or later.
        # fsum makes multi-phase accounting reproducible across those versions.
        cpu_s=math.fsum(step.get("usage", step)["cpu_s"] for step in steps),
        wall_s=math.fsum(phase["ended"] - phase["started"] for phase in phases),
        origin_trial=grant.trial,
        task=grant.source["task"],
        source_sha256=grant.source["source_sha256"],
        diagnostic=diagnostic,
        timeout=info.get("timeout", False),
        oom=info.get("oom", False),
        receipt=receipt,
        status=status,
        score=metrics["score"] if metrics else None,
    )


def inspect_public(record):
    """Audit recorded components with a local task. Never load code from the result."""
    from .suite import package

    require(
        record["schema"] == "heuristicml.measurement.v1" and record["eligibility"] == "unreviewed",
        "Expected an unreviewed program measurement",
    )
    source, receipt, prior = record["selection"], record["receipt"], record["prior"]
    task = audit.Task(package(source["task"]))
    checks = task.checks()
    data = source["data"]
    require(
        data["task"] == task.name
        and data["version"] == task.doc["task"]["version"]
        and data["n"] == task.spec["n"]
        and data["metric"] == task.spec["metric"],
        "Different task or cohort",
    )
    phase = checks.get("PREDECESSOR")
    require(bool(phase) == (prior is not None), "Wrong phase count")
    phases = [("grade", receipt, prior)]
    if phase:
        phases.insert(0, (phase, prior, None))
        require(
            prior["ended"] <= receipt["started"] and prior["host"] != receipt["host"],
            "Broken stage lineage",
        )
    for key, item, previous in phases:
        require(
            item["claim"] == claim(source, key, previous)
            and item["definition_sha256"] == data["definition_sha256"]
            and item["conditions"]["image"] == source["image"],
            "Different delivery or execution conditions",
        )
        check_measurement(key, item, source, previous, checks)
    require(record["status"] == receipt["status"], "Inconsistent outcome")
    result = dict(task=task.name, status=receipt["status"], eligibility="unreviewed", score=None)
    if receipt["status"] == "scored":
        task.check_grade(receipt["metrics"], checks)
        result.update(
            score=receipt["metrics"]["score"], metric=task.spec["metric"], n=task.spec["n"]
        )
    else:
        require("metrics" not in receipt, "Unscored attempt carries a metric")
    return result


def main():
    import argparse
    import json
    from pathlib import Path

    cli = argparse.ArgumentParser(description=inspect_public.__doc__)
    cli.add_argument("record", type=Path)
    args = cli.parse_args()
    print(json.dumps(inspect_public(read(args.record)), allow_nan=False))
