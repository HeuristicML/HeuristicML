"""Trusted execution inside a Harbor verifier or a task-owned collection role."""

import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from . import audit, records, shell, submission
from .collect import DELIVERY, TASK
from .measurement import (
    Measurement,
    check_conditions,
    solver_status,
)
from .records import digest, read, require, validate_name, write
from .suite import RULES

DATA = Path("/reference")
LOG = Path("/logs/verifier")
OUTPUT = shell.FOREGROUND / "output"


class Grade:
    """A task supplies participant commands. The current role determines its authority."""

    def __init__(self, delivery, *, collection=False, standalone=False):
        self.delivery = delivery
        task = audit.Task(TASK)
        self.spec = task.spec
        reference = read(delivery / "reference.json")
        if standalone:
            grant = None
            self.original = True
            record = Path("/run/measurement") if collection else LOG / "measurement"
            record.mkdir(mode=0o700, exist_ok=True)
            require(
                reference["task"] == task.name
                and digest(reference["data"])
                == digest(read(Path("/inputs") / (task.name + ".json")))
                and reference["image"] == os.environ["HML_IMAGE"],
                "Foreign delivery",
            )
        else:
            from . import linux

            grant, record, self.original = linux.authorize(reference, task, collection=collection)
        shell.check_access()
        self.conditions = shell.conditions()
        if grant:
            check_conditions(grant, self.conditions, diagnostic=not self.original)
        self.evidence = Measurement(
            task,
            delivery,
            record,
            collection=collection,
            grant=grant,
            selection=reference if standalone else None,
        )
        self.receipt = self.verify_inputs(task)

    def verify_inputs(self, task):
        facts = task.fingerprint(DATA, self.evidence.checks)
        expected = self.evidence.source["data"]
        if not self.original:
            expected = dict(expected, definition_sha256=self.evidence.task.definition_sha256)
        require(digest(facts) == digest(expected), "Data or task definition changed")
        return self.evidence.check_delivery(self.delivery)

    def _run(self, execute):
        evidence = self.evidence

        def measure(out):
            if evidence.prior and evidence.prior["status"] != "ok":
                result = dict(status=evidence.prior["status"])
            else:
                result = execute(out)
            if evidence.grant:
                from . import execution

                execution.check(evidence.source)
            self.verify_inputs(audit.Task(TASK))
            evidence.confirm_predecessor()
            require(
                digest(shell.conditions()) == digest(self.conditions), "Changed grading conditions"
            )
            return dict(
                result,
                definition_sha256=evidence.task.definition_sha256,
                conditions=self.conditions,
                host=os.uname().nodename,
            )

        return evidence.commit(measure, diagnostic_log=None if self.original else LOG)

    def solve(self, command):
        if self.receipt is None:
            return dict(status=self.evidence.source["status"])
        stage(self.delivery, self.receipt, self.spec["entrypoints"])
        require(not OUTPUT.exists(), "Dirty solver root")
        info = shell.bash(command, RULES["entry_point_s"], directory="submission")
        info.pop("output")
        try:
            files = submission.tree(OUTPUT)
        except ValueError:
            files = None
        status = solver_status(info, files, self.evidence.phase, self.evidence.checks)
        return dict(status=status, execution=info, predictions=files)

    def score(self, run, directory, *args, trusted=None):
        if run["status"] != "ok":
            return run
        out = directory / "score"
        run["scoring"] = score(
            TASK / "tests/score.py",
            DATA,
            OUTPUT,
            out,
            args,
            RULES["judge_limit_s"],
        )
        if run["scoring"]["exit"] == os.EX_DATAERR:
            return dict(run, status="invalid_output")
        metrics = read(out / "metrics.json")
        require(
            submission.tree(OUTPUT) == run["predictions"] | (trusted or {}),
            "Changed predictions",
        )
        return dict(
            run,
            status="scored",
            metrics=metrics,
            examples_sha256=submission.sha(out / "examples.json"),
        )

    @property
    def prior(self):
        return self.evidence.prior

    def collect(self, execute, destination):
        """Seal only the approved delivery and the checked intermediate artifact."""
        import shutil
        import tempfile

        phase = self.evidence.phase
        require(phase != "grade", "Not a collection role")
        receipt = self._run(execute)

        def check(folder):
            self.evidence.check_delivery(folder)
            self.evidence.check_transfer(folder, receipt)

        if destination.exists():
            check(destination)
            return receipt
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "artifact"
            stage.mkdir(mode=0o700)
            shutil.copyfile(self.delivery / "reference.json", stage / "reference.json")
            if self.receipt is not None:
                submission.copy_tree(self.delivery / "program", stage / "program")
                shutil.copyfile(self.delivery / "submission.json", stage / "submission.json")
            if receipt["status"] == "ok":
                self.evidence.checks["transfer"](self.evidence.record / phase, stage)
            records.create(stage / (phase + ".json"), receipt)
            check(stage)
            records.sync_tree(stage)
            stage.rename(destination)
            records.sync(destination.parent)
        return receipt

    def finish(self, execute):
        require(self.evidence.phase == "grade", "Expected a final measurement")
        receipt = self._run(execute)
        native, rewards = self.evidence.project(receipt, diagnostic=not self.original)
        write(
            LOG / ("native.json" if self.evidence.grant else "measurement.json"), native, owner=LOG
        )
        # Harbor may read the reward even after a nonzero script exit. Publish it last.
        write(LOG / "reward.json", rewards, owner=LOG)


def stage(delivery, receipt, entrypoints):
    work = shell.FOREGROUND / "submission"
    submission.stage(delivery / "program", work, receipt, entrypoints)
    for p in work.rglob("*"):
        os.chown(p, 21001, 21001)


def score(script, data, predictions, output, args, seconds):
    """Measure the trusted scorer separately from participant time and cleanup."""
    start = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--root",
            str(data),
            "--pred",
            str(predictions),
            "--out",
            str(output),
            *args,
        ],
        check=False,
        timeout=seconds,
    )
    elapsed = time.monotonic() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if result.returncode != os.EX_DATAERR:
        result.check_returncode()
    return dict(
        exit=result.returncode,
        elapsed_s=elapsed,
        limit_s=seconds,
        cpu_s=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
    )


def prediction():
    grade = Grade(DELIVERY, standalone=os.environ["HML_PROFILE"] == "public")
    (entry,) = grade.spec["entrypoints"]
    grade.finish(lambda out: grade.score(grade.solve("exec bash " + validate_name(entry)), out))


if __name__ == "__main__":
    prediction()
