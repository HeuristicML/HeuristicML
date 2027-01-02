"""Freeze a file submission from the task-owned service after Harbor stops main."""

import fcntl
import os
import tempfile
import uuid
from pathlib import Path

from . import audit, records, submission
from .records import digest, read

TASK = Path("/definition")
INBOX = Path("/submission")
DELIVERY = Path("/delivery")
SEALED = Path("/sealed")


def snapshot(task, inbox, target):
    """Check every submitted file before Harbor normalizes archive permissions."""
    try:
        manifest = submission.source_tree(inbox)
    except ValueError:
        return {"status": "invalid_submission"}
    names = manifest["files_sha256"]
    if not names:
        return {"status": "no_submission"}
    if not set(task.spec["entrypoints"]) <= names.keys():
        return {"status": "invalid_submission"}
    submission.deliver(inbox, target / "program", manifest, task.spec["entrypoints"])
    records.create(target / "submission.json", manifest)
    return dict(
        status="delivered",
        source_sha256=digest(manifest),
        submission_sha256=submission.sha(target / "submission.json"),
    )


def collect(task, inbox, sealed):
    """A lock on the volume root cannot be replaced by renaming a file inside it."""
    fd = os.open(inbox, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sealed.exists():
            return
        with tempfile.TemporaryDirectory(dir=sealed.parent) as tmp:
            stage = Path(tmp) / "artifact"
            stage.mkdir()
            result = snapshot(task, inbox, stage)
            selection = dict(
                task=task.name,
                id=str(uuid.uuid4()),
                data=read(Path("/inputs") / (task.name + ".json")),
                image=os.environ["HML_IMAGE"],
                source_sha256=None,
                submission_sha256=None,
            )
            selection.update(result)
            records.create(stage / "reference.json", selection)
            stage.rename(sealed)
    finally:
        os.close(fd)


def handoff():
    """Study authors already froze a nomination. Public agents only write files."""
    public = os.environ["HML_PROFILE"] == "public"
    collect(audit.Task(TASK), INBOX if public else DELIVERY, DELIVERY)
    return public


if __name__ == "__main__":
    handoff()
