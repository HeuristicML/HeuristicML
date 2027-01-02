"""One durable, isolated development job per attempt. No model or judge access."""

import fcntl
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import shell, submission
from .feedback import sanitize
from .records import InvalidRequest, digest, read, require, sync, write
from .suite import ROOT, RULES


def launch(req, path, env, intent):
    jobs = path / "jobs"
    jobs.mkdir(mode=0o700, exist_ok=True)
    (path / "completed").mkdir(mode=0o700, exist_ok=True)
    job_id = req["seq"]
    target = jobs / str(job_id)
    if target.exists():
        raise RuntimeError("Unreconciled launch")
    live = [p for p in jobs.iterdir() if p.name.isdecimal() and not (p / "result.json").exists()]
    if len(live) >= RULES["development_jobs"]["max_background"]:
        raise InvalidRequest("One job is already running. Wait or cancel it first.")
    # The foreground dispatcher owns the workspace lock until the copy is ready.
    # Neither a mutable foreground file nor a host symlink may enter the snapshot.
    with tempfile.TemporaryDirectory(dir=jobs) as tmp:
        staged = Path(tmp) / "job"
        staged.mkdir(mode=0o700)
        source = staged / "source"
        try:
            files = submission.tree(shell.FOREGROUND / "work")
            submission.copy_tree(shell.FOREGROUND / "work", source)
            if submission.tree(source) != files:
                raise RuntimeError("Source changed during launch")
        except (ValueError, PermissionError) as exc:
            raise InvalidRequest(
                "Background /work must contain readable ordinary files only."
            ) from exc
        manifest = {k: [v, (source / k).stat().st_mode & 0o777] for k, v in files.items()}
        (staged / "output").mkdir()
        started = time.time()
        deadline = min(req.get("deadline_utc", float("inf")), started + req["seconds"])
        if deadline <= started:
            raise InvalidRequest("Development deadline passed.")
        launch = dict(
            id=job_id,
            started=started,
            deadline=deadline,
            request_sha256=intent["request_sha256"],
            source_sha256=digest(manifest),
        )
        write(staged / "launch.json", launch)
        write(staged / "files.json", manifest)
        staged.rename(target)
        sync(jobs)
    # The supervisor owns the timeout even if a tool call is disconnected.
    # A process-lifetime lock belongs to the running environment. Some bind
    # filesystems release inherited locks on the launching process's exit.
    with (Path("/run") / f"job-{job_id}").open("xb") as lock, tempfile.TemporaryFile() as config:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config.write(json.dumps([req, env]).encode())
        config.seek(0)
        child = subprocess.Popen(
            [sys.executable, "-B", "-m", "hlbench.background", str(target)],
            cwd=ROOT,
            stdin=config,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=(lock.fileno(),),
        )
        (target / "owner").touch(exist_ok=False)
        threading.Thread(target=child.wait, daemon=True).start()
    return {"job_id": job_id, "source_sha256": launch["source_sha256"]}


def supervise(folder):
    import shutil

    req, env = json.load(sys.stdin)
    launch = read(folder / "launch.json")
    outcome = {"infrastructure": True, "error": "Background execution failed."}
    try:
        remaining = launch["deadline"] - time.time()
        if remaining <= 0 or (folder / "cancel").exists():
            result = dict(
                elapsed_s=0,
                usage={"cpu_s": 0},
                output="",
                timeout=remaining <= 0,
                cancelled=remaining > 0,
                oom=False,
            )
        else:
            for name in ("work", "output"):
                dest = shell.BACKGROUND / name
                if dest.exists():
                    shutil.rmtree(dest)
                if name == "work":
                    submission.copy_tree(folder / "source", dest)
                else:
                    shutil.move(folder / name, dest)
                for p in dest.rglob("*"):
                    os.chown(p, 21002, 21002, follow_symlinks=False)
            result = shell.develop(
                dict(req, deadline_utc=launch["deadline"]), env["feedback"], job=folder
            )
        if result.get("infrastructure") or result.get("feedback_filter", {}).get(
            "reference_unavailable"
        ):
            raise RuntimeError("Unverified background result")
        status = (
            "timeout"
            if result["timeout"]
            else "cancelled"
            if result["cancelled"]
            else "oom"
            if result["oom"]
            else "failed"
            if result.get("exit")
            else "completed"
        )
        # Publish only output, never the private control directory or live log.
        published = folder.parents[1] / "completed"
        source = folder / "output" if (folder / "output").exists() else shell.BACKGROUND / "output"
        target = published / folder.name
        try:
            submission.tree(source)
        except ValueError:
            # A participant-created link or special file invalidates the whole export.
            # Keep timing, the real exit code and any timeout or cancellation.
            if status == "completed":
                status = "failed"
            result["output"] = (
                "Background /output must contain ordinary files only. No files published."
            )
            target.mkdir()
        else:
            shutil.move(source, target)
        publish(target)
        sync(published)
        outcome = dict(result, **launch, status=status, ended=time.time())
    finally:
        (folder / "live.log").unlink(missing_ok=True)
        write(folder / "result.json", outcome)


def publish(source):
    for root in (shell.FOREGROUND, shell.BACKGROUND):
        target = root / "jobs" / source.name
        target.parent.mkdir(exist_ok=True)
        target.parent.chmod(0o755)
        submission.copy_tree(source, target)
        for p in [target, *target.rglob("*")]:
            os.chown(p, 0, 0)
            p.chmod(0o555 if p.is_dir() else 0o444 | (p.stat().st_mode & 0o111))


def _read_result(folder):
    """A dead owner with no receipt is an incident, never permission to relaunch."""
    result = folder / "result.json"
    if not result.exists():
        with (Path("/run") / f"job-{folder.name}").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            if not result.exists():
                raise RuntimeError("Background supervisor lost")
    receipt = read(result)
    if receipt.get("infrastructure"):
        raise RuntimeError("Missing background execution evidence")
    return receipt


def _tail(folder, env):
    # Read complete lines only. Do not forward a fragment of a filtered row.
    try:
        with (folder / "live.log").open("rb") as f:
            end = f.seek(0, os.SEEK_END)
            f.seek(max(0, end - shell.OUTPUT_BYTES))
            data = f.read(min(shell.OUTPUT_BYTES, end))
    except FileNotFoundError:
        return "", {}
    if end > shell.OUTPUT_BYTES:
        data = data.partition(b"\n")[2]
    data = data.rpartition(b"\n")[0]
    return sanitize(
        env["feedback"], shell.FOREGROUND / "data", data.decode("utf-8", errors="replace")
    )


def inspect(path, job_id, *, action="status", wait=0, env=None):
    if type(job_id) is not int or not 0 < job_id <= RULES["turn_limit"]:
        raise InvalidRequest("Invalid job id.")
    folder = path / "jobs" / str(job_id)
    if not (folder / "launch.json").is_file():
        raise InvalidRequest("No such job in this attempt.")
    launch = read(folder / "launch.json")
    if action == "cancel" and not (folder / "result.json").exists():
        (folder / "cancel").touch(mode=0o600, exist_ok=True)
        wait = 90
    end = time.monotonic() + wait
    while True:
        result = _read_result(folder)
        if result is not None:
            if any(result.get(k) != v for k, v in launch.items()):
                raise RuntimeError("Mismatched job receipt")
            return result
        left = end - time.monotonic()
        if left <= 0:
            if action == "cancel":
                raise RuntimeError("Background shutdown unconfirmed")
            current = dict(
                launch,
                status="running",
                elapsed_s=round(max(0, time.time() - launch["started"]), 3),
            )
            if env is not None:
                current["output"], current["feedback_filter"] = _tail(folder, env)
            return current
        time.sleep(min(0.1, left))


def visible(receipt):
    return {
        k: v
        for k, v in receipt.items()
        if k
        in (
            "id",
            "status",
            "elapsed_s",
            "source_sha256",
            "exit",
            "timeout",
            "oom",
            "cancelled",
            "method_blocks",
        )
    }


def context(state):
    """Only controller facts and filtered excerpts may enter the model context."""
    info = {}
    for job in state.get("background_jobs", {}).values():
        if job["status"] == "running":
            info["background_job"] = visible(job)
    if state.get("job_notifications"):
        info["job_notifications"] = state["job_notifications"]
    return info


def action(req, path, env):
    name, seconds = req["action"], req["seconds"]
    require(
        name in ("status", "wait", "cancel")
        and type(seconds) is int
        and 0 <= seconds <= RULES["max_command_s"]
        and (name == "wait" or not seconds),
        "Invalid job operation.",
    )
    wait = 0
    if name == "wait":
        wait = min(
            seconds or RULES["max_command_s"],
            max(0, req.get("deadline_utc", float("inf")) - time.time()),
        )
    receipt = inspect(path, req["id"], action=name, wait=wait, env=env)
    return dict(
        job=visible(receipt),
        output=receipt.get("output", ""),
        feedback_filter=receipt.get("feedback_filter", {}),
    )


if __name__ == "__main__":
    os.umask(0o077)
    supervise(Path(sys.argv[1]))
