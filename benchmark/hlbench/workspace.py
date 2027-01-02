"""Implementation of the Agent's five tools inside Harbor's author environment."""

import errno
import fcntl
import json
import os
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

from . import audit, background, execution, records, shell, submission
from .records import (
    InvalidRequest,
    digest,
    read,
    require,
    sync,
    sync_tree,
    validate_name,
    write,
)
from .suite import definition

SESSIONS = Path("/sessions")
DELIVERY = Path("/delivery")
DATA = shell.FOREGROUND / "data"


def _source(work, files, entrypoints, solution):
    if work.is_symlink() or not work.is_dir():
        raise RuntimeError("Invalid workspace mount")
    if not isinstance(files, list) or not all(isinstance(name, str) for name in files):
        raise InvalidRequest("List source and optional parameter file paths")
    try:
        return submission.freeze(work, files, entrypoints, solution)
    except ValueError as exc:
        # submission.freeze's validation messages are constants. Keep system
        # exceptions and their filenames out of participant feedback.
        raise InvalidRequest(str(exc)) from None
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.ENAMETOOLONG):
            raise InvalidRequest("A selected source path is missing or unreadable") from None
        raise


def _nominate(req, path, recovering):
    seq = req["seq"]
    target = path / "snapshots" / str(seq)
    work = shell.FOREGROUND / "work"
    if target.exists():
        # A crash after the directory rename but before committing the reply.
        if not recovering:
            raise RuntimeError("Snapshot already exists")
        manifest = submission.source_manifest(read(target / "submission.json"))
        if submission.source_tree(target / "solution") != manifest:
            raise RuntimeError("Snapshot changed")
    else:
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "snapshot"
            solution = staged / "solution"
            solution.mkdir(parents=True)
            manifest = _source(work, req.get("files"), req["entrypoints"], solution)
            sync_tree(solution)
            write(staged / "submission.json", manifest)
            staged.rename(target)
            sync(target.parent)
    return dict(
        snapshot=seq, submission_sha256=submission.sha(target / "submission.json"), **manifest
    )


def _restore(req, path):
    step = req["snapshot"]
    if not 0 < step < req["seq"]:
        raise InvalidRequest("Invalid nomination")
    snapshot = path / "snapshots" / str(step)
    if not snapshot.is_dir():
        raise InvalidRequest("Unknown nomination")
    receipt = read(snapshot / "submission.json")
    require(
        receipt == submission.source_manifest(read(path / "cache" / f"{step}.json")["result"]),
        "Snapshot changed",
    )
    submission.check(snapshot / "solution", receipt, req["entrypoints"])
    for name in ("work", "output"):
        target = shell.FOREGROUND / name
        if target.exists():
            shutil.rmtree(target)
        if name == "work":
            submission.copy_tree(snapshot / "solution", target)
            for file in target.rglob("*"):
                os.chown(file, 21001, 21001, follow_symlinks=False)
        else:
            target.mkdir()
    return dict(restored=step, **receipt)


def _frontier(path):
    """The dispatcher cannot advance past an unacknowledged tool call."""
    latest = max((int(p.stem) for p in (path / "cache").glob("*.json")), default=0)
    if latest:
        require("result" in read(path / "cache" / f"{latest}.json"), "Unresolved tool call")
    return latest


def _stopped(path):
    require(
        shell.closed() and all((p / "result.json").is_file() for p in (path / "jobs").iterdir()),
        "Author still active",
    )


def _copy_workspace(source, target):
    """Preserve scratch links as links, including broken and absolute ones."""

    def ordinary(src, dst):
        info = os.lstat(src)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "Unsafe workspace file")
        return shutil.copy2(src, dst, follow_symlinks=False)

    require(not source.is_symlink() and source.is_dir(), "Invalid workspace directory")
    shutil.copytree(source, target, symlinks=True, copy_function=ordinary)


def _workspace_digest(root, *, flush=False, links=False):
    """Hash and optionally sync a stopped workspace without opening any links."""
    require(not root.is_symlink() and root.is_dir(), "Invalid checkpoint")
    entries = {}
    for item in sorted(root.rglob("*"), reverse=True):
        info = item.lstat()
        mode = info.st_mode
        if links and stat.S_ISLNK(mode):
            content = os.readlink(item)
        elif stat.S_ISDIR(mode):
            content = None
            if flush:
                sync(item)
        else:
            require(stat.S_ISREG(mode) and info.st_nlink == 1, "Unsafe checkpoint file")
            content = submission.sha(item)
            if flush:
                with item.open("rb") as stream:
                    os.fsync(stream.fileno())
        entries[str(item.relative_to(root))] = (mode, content)
    if flush:
        sync(root)
    return audit.digest(entries)


def _pause(path, req):
    _stopped(path)
    frontier = _frontier(path)
    marker = path / "paused.json"
    previous = _checkpoint(path, read(marker)) if marker.exists() else None
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        for name in ("work", "output"):
            _copy_workspace(shell.FOREGROUND / name, stage / name)
        receipt = dict(
            checkpoint="paused-" + Path(tmp).name,
            workspace_sha256=_workspace_digest(stage, flush=True, links=True),
            completed_sha256=_workspace_digest(path / "completed", flush=True),
            state_sha256=req.get("state_sha256"),
            frontier=frontier,
        )
        # Publish only once the new copy exists independently of the guest.
        # A failed pause or admission leaves the previous checkpoint untouched.
        write(Path(tmp) / "marker.json", receipt)
        records.hand_back(path, SESSIONS)
        stage.rename(path / receipt["checkpoint"])
        sync(path)
        (Path(tmp) / "marker.json").replace(marker)
        sync(path)
    if previous:
        shutil.rmtree(previous)
    return {"paused": True}


def _checkpoint(path, receipt):
    name = validate_name(receipt["checkpoint"])
    require(name.startswith("paused-"), "Invalid checkpoint name")
    return path / name


def _resume(path):
    _stopped(path)
    receipt = read(path / "paused.json")
    require(_frontier(path) == receipt["frontier"], "Stale workspace checkpoint")
    checkpoint = _checkpoint(path, receipt)
    require(
        _workspace_digest(checkpoint, links=True) == receipt["workspace_sha256"],
        "Changed checkpoint",
    )
    require(
        _workspace_digest(path / "completed") == receipt["completed_sha256"],
        "Changed background outputs",
    )
    for name in ("work", "output"):
        target = shell.FOREGROUND / name
        require(not target.is_symlink(), "Invalid workspace mount")
        if target.exists():
            shutil.rmtree(target)
        _copy_workspace(checkpoint / name, target)
        for item in target.rglob("*"):
            os.chown(item, 21001, 21001, follow_symlinks=False)
    for output in (path / "completed").iterdir():
        # A lost start reply may have already projected this read-only output.
        for root in (shell.FOREGROUND, shell.BACKGROUND):
            jobs = root / "jobs"
            require(not jobs.is_symlink(), "Invalid jobs directory")
            target = jobs / output.name
            if target.exists():
                shutil.rmtree(target)
        background.publish(output)


def _initialize(path, scope, *, handoff=False):
    shell.check_access()
    require(
        audit.digest(submission.tree(DATA)) == scope["data"]["public_sha256"], "Wrong public inputs"
    )
    require(
        audit.digest(audit.sources(Path("/definition"))) == scope["data"]["definition_sha256"],
        "Wrong package",
    )
    execution.check(scope)
    if not path.exists():
        path.mkdir(mode=0o700)
        for name in ("cache", "snapshots", "jobs", "completed"):
            (path / name).mkdir()
        write(path / "config.json", scope)
    else:
        require(read(path / "config.json") == scope, "Changed attempt")
    for root in (shell.FOREGROUND, shell.BACKGROUND):
        guide = root / "methods-guide.md"
        require(not guide.is_symlink(), "Invalid methods guide")
        if not guide.exists():
            shutil.copyfile(
                Path(__file__).parents[1] / "suites/ml-classics/methods-guide.md", guide
            )
            guide.chmod(0o444)
        require(submission.sha(guide) == scope["guide_sha256"], "Wrong methods guide")
    conditions = shell.conditions()
    if not handoff and (path / "paused.json").exists() and not (path / "closed.json").exists():
        _resume(path)
    for name in ("work", "output"):
        (shell.FOREGROUND / name).mkdir(exist_ok=True)
    return {"conditions": conditions, "guest_utc": time.time()}


def _close(path, grant, required):
    """Commit the author selection once. A retry can only materialize that selection."""
    _stopped(path)
    _frontier(path)
    selection = grant.source
    execution.check(selection)
    require(selection["id"] == path.name, "Invalid closure")
    closed = path / "closed.json"
    published = DELIVERY / "reference.json"
    program = DELIVERY / "program"
    manifest = DELIVERY / "submission.json"
    require(
        not any(p.is_symlink() for p in (closed, published, program, manifest)),
        "Linked delivery or closure",
    )
    reference = grant.reference()
    if closed.exists():
        require(digest(read(closed)) == digest(selection), "Conflicting author closure")
    if published.exists():
        require(read(published) == reference, "Conflicting delivery")
    require(
        audit.digest(submission.tree(DATA)) == selection["data"]["public_sha256"],
        "Public inputs changed",
    )
    require(shell.conditions() == selection["conditions"], "Author conditions changed")
    if selection.get("active"):
        require(
            selection["status"] == "delivered"
            and type(selection["active"]) is int
            and selection["active"] > 0,
            "Bad nomination",
        )
        snap = path / "snapshots" / str(selection["active"])
        require(
            not snap.is_symlink() and not (snap / "submission.json").is_symlink(),
            "Linked nomination",
        )
        receipt = read(snap / "submission.json")
        require(
            submission.sha(snap / "submission.json") == selection["submission_sha256"]
            and digest(submission.source_manifest(receipt)) == selection["source_sha256"],
            "Changed original submission",
        )
        require(
            submission.source_manifest(receipt)
            == submission.source_manifest(
                read(path / "cache" / f"{selection['active']}.json")["result"]
            ),
            "Selection differs from nomination",
        )
        if program.exists():
            submission.check(snap / "solution", receipt, required)
            submission.check(program, receipt, required, transported=True)
        else:
            with tempfile.TemporaryDirectory(dir=DELIVERY) as tmp:
                staged = Path(tmp) / "program"
                submission.deliver(snap / "solution", staged, receipt, required)
                sync_tree(staged)
                staged.rename(program)
                sync(DELIVERY)
        if not manifest.exists():
            write(manifest, receipt)
        require(submission.sha(manifest) == selection["submission_sha256"], "Changed manifest")
    else:
        require(
            selection["status"] in ("no_submission", "refused")
            and selection["source_sha256"] is None
            and selection["submission_sha256"] is None
            and not program.exists()
            and not manifest.exists(),
            "Unexpected delivery",
        )
    if not closed.exists():
        records.create(closed, selection)
    marker = path / "paused.json"
    if marker.exists():
        checkpoint = _checkpoint(path, read(marker))
        marker.unlink()
        sync(path)
        shutil.rmtree(checkpoint)
    records.hand_back(path, SESSIONS)
    if not published.exists():
        write(published, reference)
    return {"closed": True}


def invoke(req):
    scope = req["scope"]
    path = SESSIONS / validate_name(scope["id"])
    op = req["op"]
    spec = definition(Path("/definition"))["metadata"]["heuristicml"]
    req["entrypoints"] = spec["entrypoints"]
    env = dict(feedback=spec.get("feedback", {}))
    with (SESSIONS / (path.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if op == "start":
            DELIVERY.mkdir(exist_ok=True)
            return _initialize(path, scope, handoff=req.get("handoff", False))
        require(read(path / "config.json") == scope, "Changed attempt")
        if op == "close":
            grant = execution.Grant(**req["grant"])
            require(
                digest({k: grant.source[k] for k in scope}) == digest(scope),
                "Selection differs from attempt",
            )
            return _close(path, grant, spec["entrypoints"])
        require(not (path / "closed.json").exists(), "Attempt is not open")
        if op == "pause":
            return _pause(path, req)
        if op == "collect":
            return {
                "receipts": {
                    str(k): background.inspect(
                        path, k, action="cancel" if req["stop"] else "status"
                    )
                    for k in req["ids"]
                }
            }
        return _action(req, path, env)


def _action(req, path, env):
    seq, op = req["seq"], req["op"]
    entry = path / "cache" / f"{seq}.json"
    intent = dict(op=op, request_sha256=audit.digest(req))
    recovering = entry.exists()
    if recovering:
        prior = read(entry)
        require(prior["request_sha256"] == intent["request_sha256"], "Conflicting tool request")
        if "result" in prior:
            return prior["result"]
        if op == "shell":
            if not req.get("background") or not (path / "jobs" / str(seq) / "owner").exists():
                raise RuntimeError("Ambiguous command")
            result = background.inspect(path, seq)
            result = dict(
                job_id=seq, source_sha256=result["source_sha256"], completed_at=result["started"]
            )
            write(entry, dict(intent, result=result))
            return result
    else:
        require(seq > _frontier(path), "Unresolved tool call")
        if time.time() >= req["deadline_utc"]:
            return dict(error="Development deadline passed.", completed_at=time.time())
        records.create(entry, intent)
    try:
        if op == "shell":
            if chr(0) in req["command"]:
                raise InvalidRequest("Invalid shell command")
            if req["background"]:
                result = background.launch(req, path, env, intent)
            else:
                result = shell.develop(req, env["feedback"])
        elif op == "job":
            result = background.action(req, path, env)
        elif op == "nominate":
            result = _nominate(req, path, recovering)
        elif op == "restore":
            result = _restore(req, path)
        else:
            raise RuntimeError("Unknown tool")
    except InvalidRequest as exc:
        result = dict(error=str(exc))
    result["completed_at"] = time.time()
    write(entry, dict(intent, result=result))
    return result


if __name__ == "__main__":
    print(json.dumps(invoke(json.load(sys.stdin)), allow_nan=False))
