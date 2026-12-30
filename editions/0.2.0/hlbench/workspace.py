"""Trusted ML Classics development endpoint. One request and reply per process.

The controller supplies the attempt identity, paths, image and monotonically
increasing seq. A transport retry must repeat the identical request. Only the
controller selects a final nomination. This endpoint has no grading operation.
"""

import base64
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time

from . import box


class InvalidRequest(ValueError):
    """A safe message for the participant. Never include a host path or file content."""


def _require(condition, message):
    if not condition:
        raise InvalidRequest(message)


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path):
    return json.loads(path.read_bytes())


def _sync_tree(staged):
    """Flush a trusted staging tree before publishing it by rename."""
    for directory, _, files in os.walk(staged, topdown=False):
        for name in files:
            with (Path(directory) / name).open("rb") as stream:
                os.fsync(stream.fileno())
        _sync(directory)


def _save(path, obj):
    # As in CPython importlib._bootstrap_external._write_atomic, stage on the
    # same filesystem. Sync the intent before running a non-repeatable command.
    data = json.dumps(obj, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)
    _sync(path.parent)


def _environment(req, data):
    for src, _ in box.inputs(data).values():
        if src.is_symlink() or not src.is_dir():
            raise RuntimeError("Missing public split")
    manifest = data / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise RuntimeError("Missing manifest")
    if req["task"] == "detection":
        # Existing prepared roots may still contain the v0.1 scorer, even
        # when the data manifest (which covers images) has not changed.
        dev = data / "dev/score.py"
        scorer = Path(__file__).resolve().parents[1] / "tasks/detection/score.py"
        if dev.is_symlink() or not dev.is_file() or box.sha(dev) != box.sha(scorer):
            raise RuntimeError("Refresh the detection development scorer before running")
    return dict(
        task=req["task"],
        attempt=req["attempt"],
        data=str(data),
        tag=req["image"],
        image=box.image_id(req["image"]),
        manifest_sha256=box.sha(manifest),
    )


def _start(path, env, intent):
    result = {key: env[key] for key in ("image", "manifest_sha256")}
    # A new attempt becomes visible with its configuration and cached reply.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "attempt"
        staged.mkdir(mode=0o700)
        for name in ("work", "output", "snapshots", "cache"):
            (staged / name).mkdir()
        _save(staged / "config.json", env)
        _save(staged / "cache/0.json", dict(intent, result=result))
        staged.rename(path)
        _sync(path.parent)
    return result


def _source(work, files, task):
    if work.is_symlink() or not work.is_dir():
        raise RuntimeError("Invalid workspace mount")
    _require(
        isinstance(files, list)
        and len(files) <= 200
        and all(isinstance(name, str) for name in files),
        "List up to 200 source file paths",
    )
    _require(len(set(files)) == len(files), "Duplicate source path")
    try:
        return box.freeze(work, files, task)
    except UnicodeError:
        raise InvalidRequest("All source files must be UTF-8") from None
    except ValueError as exc:
        # box.freeze's validation messages are constants. Keep system
        # exceptions and their filenames out of participant feedback.
        raise InvalidRequest(str(exc)) from None
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.ENAMETOOLONG):
            raise InvalidRequest("A selected source path is missing or unreadable") from None
        raise


def _nominate(req, path, recovering):
    seq = req["seq"]
    target = path / "snapshots" / str(seq)
    work = path / "work"
    if target.exists():
        # A crash after the directory rename but before committing the reply.
        if not recovering:
            raise RuntimeError("Snapshot already exists")
        hashes = _read(target / "submission.json")["files_sha256"]
        if box.tree(target / "solution") != hashes:
            raise RuntimeError("Snapshot changed")
    else:
        source = _source(work, req.get("files"), req["task"])
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "snapshot"
            solution = staged / "solution"
            solution.mkdir(parents=True)
            for name, encoded in source.items():
                dest = solution / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Preserve exact UTF-8 bytes and execute bits. No untrusted
                # symlinks, special permissions, or writable guest mounts.
                with dest.open("xb") as stream:
                    stream.write(base64.b64decode(encoded, validate=True))
                    os.fchmod(stream.fileno(), 0o644 | ((work / name).stat().st_mode & 0o111))
            _sync_tree(solution)
            hashes = box.tree(solution)
            _save(staged / "submission.json", dict(files_sha256=hashes))
            staged.rename(target)
            _sync(target.parent)
    return dict(snapshot=seq, files_sha256=hashes)


def _restore(req, path):
    snapshot = req.get("snapshot")
    _require(type(snapshot) is int and 0 < snapshot < req["seq"], "Expected an earlier snapshot")
    entry = path / "cache" / f"{snapshot}.json"
    _require(entry.is_file(), "Unknown snapshot")
    receipt = _read(entry).get("result", {})
    _require(receipt.get("snapshot") == snapshot, "Expected a successful nomination")
    frozen = path / "snapshots" / str(snapshot)
    hashes = receipt["files_sha256"]
    if (
        _read(frozen / "submission.json")["files_sha256"] != hashes
        or box.tree(frozen / "solution") != hashes
    ):
        raise RuntimeError("Snapshot changed")

    # Stage both new directories before touching the old ones. Each rename
    # is recoverable by inspecting its destination under the attempt lock.
    retired = path / "retired" / str(req["seq"])
    retired.mkdir(parents=True, exist_ok=True)
    _sync(retired.parent)
    _sync(path)
    fresh = retired / "fresh"
    if not fresh.exists():
        with tempfile.TemporaryDirectory(dir=retired) as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            shutil.copytree(frozen / "solution", stage / "work")
            (stage / "output").mkdir()
            _sync_tree(stage)
            stage.rename(fresh)
            _sync(retired)
    for name in ("work", "output"):
        if not (retired / name).exists():
            (path / name).rename(retired / name)
            _sync(retired)
            _sync(path)
        if not (path / name).exists():
            (fresh / name).rename(path / name)
            _sync(path)
            _sync(fresh)
    if box.tree(path / "work") != hashes or any((path / "output").iterdir()):
        raise RuntimeError("Restore incomplete")
    return dict(restored=snapshot, files_sha256=hashes)


def _shell(req, path, env, entry, intent):
    command, seconds = req.get("command"), req.get("seconds", 900)
    _require(type(seconds) is int and 1 <= seconds <= box.TIMEOUT, "Use 1 to 3600 seconds")
    _require(isinstance(command, str) and "\0" not in command, "Expected a Bash command")
    try:
        script = command.encode("utf-8")
    except UnicodeError:
        raise InvalidRequest("Use UTF-8 for Bash commands") from None
    from .feedback import sanitize

    data = Path(env["data"])
    mounts = box.inputs(data)
    for name in ("work", "output"):
        folder = path / name
        if folder.is_symlink() or not folder.is_dir():
            raise RuntimeError("Invalid workspace mount")
        mounts["/" + name] = (folder, True)
    # Linux also limits individual argv strings. Bind only this script,
    # read-only, so even a long generated heredoc uses the same Bash path.
    with tempfile.NamedTemporaryFile(dir=path) as stream:
        stream.write(script)
        stream.flush()
        mounts["/hl-command.sh"] = (Path(stream.name), False)
        _save(entry, intent)
        info = box.execute(env["image"], ["bash", "/hl-command.sh"], mounts, seconds)
    # A daemon error after docker create can still have an OOM inspection
    # record. Its text may contain host paths. Ordinary Bash exit 125 remains
    # a tool result when the wrapper ran.
    daemon_error = info["output"].startswith(("docker:", "Error response from daemon:"))
    if (
        info["exit"] in (125, 126, 127)
        and not info["timeout"]
        and not info.get("oom")
        and (info.get("oom") is None or (daemon_error and not info.get("usage")))
    ):
        return dict(error="Container startup failed", infrastructure=True)
    # A truncated wrapper log could include guest-supplied usage metadata.
    usage = info.get("usage")
    info["usage"] = {
        key: value
        for key, value in (usage if isinstance(usage, dict) else {}).items()
        if key in ("cpu_s", "peak_bytes")
        and type(value) in (int, float)
        and 0 <= value < 2**63
        and math.isfinite(value)
    }
    info["output"], info["feedback_filter"] = sanitize(env["task"], data, info["output"])
    return info


def _locked(req, path, data, digest):
    op, seq = req["op"], req["seq"]
    intent = dict(op=op, request_sha256=digest)
    if not path.exists():
        _require(op == "start", "Start a new attempt first")
        return _start(path, _environment(req, data), intent)

    cache = path / "cache"
    if not path.is_dir() or cache.is_symlink() or not (cache / "0.json").is_file():
        raise InvalidRequest("Attempt directory already in use")
    entry = cache / f"{seq}.json"
    recovering = entry.exists()
    if recovering:
        prior = _read(entry)
        _require(prior["request_sha256"] == digest, "Sequence already used for another request")
        if "result" in prior:
            return prior["result"]
        if op == "shell":
            return dict(
                error="Shell outcome unknown. Inspect before continuing.", infrastructure=True
            )
        if op == "start":
            raise RuntimeError("Incomplete initial receipt")
    else:
        latest = max(int(p.stem) for p in cache.glob("[0-9]*.json"))
        _require(seq > latest, "Sequence must increase")
        if "result" not in _read(cache / f"{latest}.json"):
            return dict(
                error="Previous operation unresolved. Recover it first.", infrastructure=True
            )

    env = _read(path / "config.json")
    if _environment(req, data) != env:
        return dict(error="Attempt settings, image or manifest changed", infrastructure=True)
    # A disconnected caller may repeat an old operation for its durable
    # receipt after expiry. A new operation cannot start at that point.
    deadline = req.get("deadline_utc")
    if deadline is not None and not recovering and time.time() >= deadline:
        return dict(error="Development deadline passed.", completed_at=time.time())
    try:
        if op == "shell":
            if deadline is not None:
                left = int(deadline - time.time())
                if left < 1:
                    return dict(error="Development deadline passed.", completed_at=time.time())
                req = dict(req, seconds=min(left, req.get("seconds", 900)))
            result = _shell(req, path, env, entry, intent)
        else:
            if not recovering:
                _save(entry, intent)
            if op == "nominate":
                result = _nominate(req, path, recovering)
            else:
                result = _restore(req, path)
    except InvalidRequest as exc:
        result = dict(error=str(exc))
    if deadline is not None:
        result["completed_at"] = time.time()
    _save(entry, dict(intent, result=result))
    return result


def _handle(req):
    _require(isinstance(req, dict), "Expected a JSON object")
    for key in ("root", "attempt", "task", "data", "image", "op"):
        _require(
            isinstance(req.get(key), str) and req[key] and "\0" not in req[key],
            "Missing or invalid " + key,
        )
    op, seq = req["op"], req.get("seq")
    _require(req["task"] in box.TASKS, "Unknown task")
    _require(op in ("start", "shell", "nominate", "restore"), "Unknown operation")
    _require(
        type(seq) is int and 0 <= seq < 2**63 and (seq == 0) == (op == "start"),
        "Start at sequence 0 and use positive integers for tools",
    )
    _require(not req["image"].startswith("-"), "Invalid image")
    try:
        name = box.validate_name(req["attempt"])
        payload = json.dumps(req, sort_keys=True, allow_nan=False).encode()
    except (ValueError, TypeError):
        raise InvalidRequest("Invalid identifier or JSON request") from None
    _require(
        Path(req["root"]).is_absolute() and Path(req["data"]).is_absolute(),
        "Use absolute root and data paths",
    )
    root, data = Path(req["root"]).resolve(), Path(req["data"]).resolve()
    path = root / name
    _require(
        path != data
        and path not in data.parents
        and all(not path.is_relative_to(data / sub) for sub in ("train", "dev", "private", "test")),
        "Keep workspaces separate from datasets",
    )
    _require("," not in str(path) and "," not in str(data), "Comma in mount path")
    root.mkdir(parents=True, exist_ok=True)
    lockfile = os.open(root / f".{name}.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lockfile, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _require(not path.is_symlink(), "Invalid attempt directory")
        return _locked(req, path, data, hashlib.sha256(payload).hexdigest())


def handle(req):
    """Run a trusted controller request. Fail closed on any host or filter fault."""
    try:
        return _handle(req)
    except InvalidRequest as exc:
        return dict(error=str(exc))
    except Exception as exc:
        return dict(error=f"Workspace failure ({type(exc).__name__})", infrastructure=True)


def main():
    # Allow a disconnected SSH session's command to finish and cache its reply.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        req = json.load(sys.stdin)
    except (ValueError, RecursionError):
        req = None
    reply = json.dumps(handle(req), allow_nan=False)
    # No further work depends on delivery. A broken pipe here only means the
    # caller will need to look up the cached result with the original request.
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    print(reply)


if __name__ == "__main__":
    main()
