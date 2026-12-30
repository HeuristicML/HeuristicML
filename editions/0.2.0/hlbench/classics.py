"""Run one blind, budgeted ML Classics participant on a trusted controller."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import time

from .api import now
from .box import validate_name
from .funding import account, Book, CreditLimit, UNITS
from .protocol import (
    action,
    clock_info,
    context_size,
    digest,
    feedback,
    prompt,
    rollover,
    RULES,
    ROOT,
    SUITE,
    TOOLS,
)
from .transport import funded_once, Interrupted, TimeExpired, read, write
from .providers import validate_roster


class Infrastructure(Exception):
    """An operator-visible incident. Never sent as raw tool feedback."""


def identity():
    """Pin the implementation without including local paths, assets or credentials."""
    paths = [
        ROOT / "hlbench" / (k + ".py")
        for k in (
            "api",
            "agent",
            "box",
            "evaluate",
            "workspace",
            "feedback",
            "judge",
            "funding",
            "transport",
            "chat",
            "providers",
            "preflight",
            "doctor",
            "astra",
            "opus",
            "carbon",
            "comparison",
            "protocol",
            "classics",
        )
    ]
    paths += [
        SUITE / "rules.json",
        SUITE / "participant.md",
        ROOT / "requirements.lock",
        ROOT / "requirements.txt",
        ROOT / "Dockerfile",
    ]
    for t in RULES["tasks"]:
        paths += [ROOT / "tasks" / t / s for s in ("instruction.md", "prepare.py", "score.py")]
    paths += [
        ROOT / "tasks/speech/module_si_sdr.py",
        ROOT / "tasks/rain/sources.json",
        SUITE / "METHODS.md",
    ]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def freeze(fingerprints):
    from . import judge

    records = {}
    for task, spec in RULES["tasks"].items():
        fp = read(fingerprints / (task + ".json"))
        for k, v in dict(
            task=task,
            metric=spec["metric"],
            n=spec["n"],
            cpus=4,
            memory="16g",
            limit_s=3600,
            judge_limit_s=1800,
        ).items():
            if fp.get(k) != v:
                raise ValueError(f"Inconsistent preparation for {task} {k}")
        if task == "vision" and fp.get("vision_order") != "new":
            raise ValueError("Use a fresh permutation")
        if fp.get("grader_sha256") != judge.digest(judge._grader(task)):
            raise ValueError(f"Stale {task} fingerprint. Prepare and fingerprint the current scorer.")
        records[task] = dict(
            data=fp, prompt_sha256=hashlib.sha256(prompt(task).encode()).hexdigest()
        )
    validate_roster(RULES["models"])
    return dict(files=identity(), rules=RULES, tools=TOOLS, tasks=records)


class Link:
    """Trusted endpoint. Only the validated tool operation enters the guest."""

    def __init__(self, host, repo, root, data, trial, task, image):
        self.host = host
        self.repo = repo
        self.config = dict(
            root=str(root), data=str(data), attempt=validate_name(trial), task=task, image=image
        )

    def call(self, seq, op):
        req = dict(self.config, seq=seq, **op)
        if not self.host:
            from .workspace import handle

            return handle(req)
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            self.host,
            "cd " + shlex.quote(str(self.repo)) + " && python3 -B -m hlbench.workspace",
        ]
        data = json.dumps(req, allow_nan=False).encode()
        for attempt in range(5):
            if attempt:
                time.sleep(2**attempt)
            try:
                response = subprocess.run(
                    cmd,
                    input=data,
                    capture_output=True,
                    check=True,
                    timeout=op.get("seconds", 0) + 120,
                )
                return json.loads(response.stdout)
            except (ValueError, subprocess.SubprocessError, OSError):
                continue  # Idempotent operation by attempt and sequence number.
        raise Infrastructure("workspace_unavailable")


def elapsed(state, at=None):
    wall = (time.time() if at is None else at) - state["start"]
    return max(0, wall - state.get("excluded_s", 0))


def charges(rows, when=None):
    """Compute costs as known at the checkpoint, including in-flight work."""
    total = held = 0
    for r in rows:
        if when is not None and r["created"] > when:
            continue
        if r["billed"] is None or (when is not None and r["updated"] > when):
            held += r["reserved"]
        else:
            total += r["billed"]
    return dict(usd=total / UNITS, held_usd=held / UNITS)


def snap(state, asof, rows, *, carry=False):
    """Close each crossed checkpoint before committing a later tool action."""
    for threshold in RULES["milestones_s"][len(state["milestones"]) :]:
        if threshold > asof and not carry:
            break
        active = state["active"]
        stamp = state["start"] + state["excluded_s"] + threshold
        state["milestones"].append(
            dict(
                at_s=threshold,
                snapshot=active,
                source_sha256=state["nominations"][str(active)]["source_sha256"]
                if active
                else None,
                turns=state["turns"],
                dev_cpu_s=state["dev_cpu_s"],
                carried_forward=threshold > asof,
                **charges(rows, stamp if threshold <= asof else None),
            )
        )


def initial(trial, model, task, wave, identity_hash):
    return dict(
        id=trial,
        model=model,
        task=task,
        wave=wave,
        freeze=identity_hash,
        start=time.time(),
        started_utc=now(),
        excluded_s=0,
        elapsed_s=0,
        status="running",
        turns=0,
        dev_cpu_s=0,
        unknown_cpu_steps=0,
        shell_s=0,
        api_s=0,
        active=None,
        nominations={},
        milestones=[],
        retries=0,
        recoveries=[],
        rollovers=[],
        invalid_steps=0,
        interrupted_steps=0,
        context=0,
        held_usd=0,
        usd=0,
        reason=None,
    )


def record_action(state, step, request, result, reply, stamp, rows):
    """Only a successful explicit freeze or restore can change the selection."""
    deadline = RULES["time_s"]
    # At the exact checkpoint a completed action becomes visible.
    snap(state, math.nextafter(stamp, -math.inf), rows)
    if request and request["op"] == "shell":
        state["shell_s"] += result.get("elapsed_s", 0)
        cpu = result.get("usage", {}).get("cpu_s")
        if cpu is None:
            state["unknown_cpu_steps"] += 1
        else:
            state["dev_cpu_s"] += cpu
    if "error" in result:
        state["invalid_steps"] += 1
    if stamp <= deadline and request and "error" not in result:
        if request["op"] == "nominate" and result.get("snapshot") == step:
            state["nominations"][str(step)] = dict(
                at_s=stamp,
                turn=step,
                source_sha256=digest(result["files_sha256"]),
                files_sha256=result["files_sha256"],
            )
            state["active"] = step
        elif request["op"] == "restore" and "restored" in result:
            restored = result["restored"]
            if state["nominations"][str(restored)]["files_sha256"] != result["files_sha256"]:
                raise Infrastructure("restore_hash_mismatch")
            state["active"] = restored
    snap(state, stamp, rows)
    if stamp >= deadline:
        return "deadline"
    if result.get("finalized") and result["finalized"] == state["active"]:
        return "finished"
    if reply["status"] == "refused":
        return "refused"
    if step >= RULES["turn_limit"]:
        return "turn_limit"
    return None


def finish(state, reason, rows):
    seconds = elapsed(state)
    snap(state, seconds, rows, carry=reason in ("finished", "turn_limit", "refused", "deadline"))
    state.update(
        delivered=bool(state["active"]),
        reason=reason,
        ended_utc=now(),
        wall_s=round(time.time() - state["start"], 3),
        elapsed_s=min(RULES["time_s"], seconds),
        status="delivered"
        if state["active"]
        else ("refused" if reason == "refused" else "no_submission"),
        **charges(rows),
    )


def _start(link, folder, trial, model, task, wave, config_hash, fp, message):
    spec = dict(
        trial=trial,
        model=model,
        task=task,
        wave=wave,
        config_hash=config_hash,
        workspace=link.config,
        prompt_sha256=hashlib.sha256(message.encode()).hexdigest(),
    )
    if (folder / "config.json").exists():
        if read(folder / "config.json") != spec or (folder / "prompt.md").read_text() != message:
            raise Infrastructure("configuration_changed")
    else:
        (folder / "prompt.md").write_text(message)
        write(folder / "config.json", spec)
    env = link.call(0, dict(op="start"))
    if env.get("image") != fp["image_id"] or env.get("manifest_sha256") != fp["manifest_sha256"]:
        raise Infrastructure("workspace_start_failed")
    state = initial(trial, model, task, wave, config_hash)
    write(folder / "state.json", state)
    return state


def _history(folder, state, message):
    result = [dict(role="user", text=message)]
    for i in range(1, state["turns"] + 1):
        step = folder / "turns" / str(i)
        obs = read(step / "observation.json")
        if obs.get("reset"):
            result = [obs["feedback"]]
        else:
            answer = read(step / obs["generation"] / "answer.json")
            result.extend([answer["reply"], obs["feedback"]])
    return result


def _generate(book, acct, trial, step, turn, model, history, state, folder):
    """An error without a usable generation cannot cause a tool side effect."""
    index = state.get("retry_index", 0)
    while True:
        label = f"call-{index}"
        try:
            reply, meta = funded_once(
                book,
                acct,
                trial,
                step,
                turn / label,
                model,
                history,
                deadline=state["start"] + state["excluded_s"] + RULES["time_s"],
            )
            return label, reply, meta
        except CreditLimit as exc:
            # Do not turn another worker's transient hold into a non-delivery.
            if not exc.transient or state.get("funding_waits", 0) >= 240:
                raise
            started = time.time()
            time.sleep(5)
            wait = time.time() - started
            state["funding_waits"] = state.get("funding_waits", 0) + 1
            state["recoveries"].append(dict(kind="pool_queue", step=step, delay_s=wait))
            state["excluded_s"] += wait
            write(folder / "state.json", state)
        except Interrupted as ex:
            issue = ex.issue
            if elapsed(state) >= RULES["time_s"]:
                raise TimeExpired from None
            # A polling failure always reuses the same reservation and handle.
            poll = issue.get("recoverable", False)
            retries = state.get("retry_count", 0)
            # A second paid generation cannot resolve an ambiguous POST.
            if not (poll or (issue["unbilled"] and issue["retryable"])) or retries >= 9:
                state.update(
                    retry_index=index if poll else index + 1,
                    retry_count=0,
                    paused_at=time.time(),
                    paused_reason=issue["code"],
                )
                state["recoveries"].append(dict(step=step, kind="pause", issue=issue))
                write(folder / "state.json", state)
                raise Infrastructure("provider_" + issue["code"]) from None
            next_index = index if poll else index + 1
            delay = min(60, 2 ** (retries + 2))
            state["recoveries"].append(
                dict(step=step, kind="poll" if poll else "post", issue=issue, delay_s=delay)
            )
            state.update(
                retry_count=retries + 1, retry_index=next_index, retries=state["retries"] + 1
            )
            # Ordinary generation latency and incomplete answers count. Exclude
            # only failed transports and explicit backoff, never working time.
            failed = (
                0
                if poll or issue["code"] == "unknown_post"
                else max(0, issue["ended"] - issue["started"])
            )
            time.sleep(delay)
            state["excluded_s"] += failed + delay
            write(folder / "state.json", state)
            index = next_index


def develop(*, link, book, acct, folder, trial, model, task, wave, config_hash, fp, message):
    """One persistent private state machine. No judge or grades in this process."""
    state_file = folder / "state.json"
    if state_file.exists():
        state = read(state_file)
        config = read(folder / "config.json")
        if (
            state["freeze"] != config_hash
            or state["id"] != trial
            or config["workspace"] != link.config
            or (folder / "prompt.md").read_text() != message
            or state["model"] != model
            or state["wave"] != wave
        ):
            raise Infrastructure("recovery_identity_mismatch")
        if state["status"] != "running":
            return state
    else:
        state = _start(link, folder, trial, model, task, wave, config_hash, fp, message)
    history = _history(folder, state, message)
    if "paused_at" in state:
        # Re-entry is an explicit operator decision after inspecting the
        # incident. Transport-only downtime cannot be used to develop code.
        duration = max(0, time.time() - state.pop("paused_at"))
        state["excluded_s"] += duration
        state["recoveries"].append(
            dict(
                step=state["turns"] + 1,
                kind="resumed",
                reason=state.pop("paused_reason"),
                delay_s=duration,
            )
        )
        write(state_file, state)
    while state["status"] == "running":
        step = state["turns"] + 1
        turn = folder / "turns" / str(step)
        turn.mkdir(parents=True, exist_ok=True)
        if elapsed(state) >= RULES["time_s"] and not list(turn.glob("call-*/intent.json")):
            finish(state, "deadline", book.rows(trial))
            write(state_file, state)
            break
        try:
            label, reply, meta = _generate(
                book, acct, trial, step, turn, model, history, state, folder
            )
        except (TimeExpired, CreditLimit) as exc:
            reason = "deadline" if isinstance(exc, TimeExpired) else "funding_interrupted"
            finish(state, reason, book.rows(trial))
            write(state_file, state)
            break
        state["funding_waits"] = 0
        state["retry_index"] = state["retry_count"] = 0
        rows = book.rows(trial)
        stamp = elapsed(state, meta["ended"])
        snap(state, math.nextafter(stamp, -math.inf), rows)
        state.update(
            turns=step, api_s=state["api_s"] + meta["elapsed_s"], context=context_size(reply)
        )
        if reply["status"] != "completed":
            state["interrupted_steps"] += 1
        # Reuse the exact shell timeout and request after a broken connection.
        reqfile = turn / "operation.json"
        if reqfile.exists():
            op = read(reqfile)
            result = None
        elif elapsed(state) >= RULES["time_s"]:
            op, result = None, dict(error="Deadline passed")
        else:
            op, result = action(reply, RULES["time_s"] - elapsed(state), state["active"])
            if op:
                op["deadline_utc"] = state["start"] + state["excluded_s"] + RULES["time_s"]
                write(reqfile, op)
        if op:
            if op["op"] == "restore" and str(op.get("snapshot")) not in state["nominations"]:
                result = {"error": "No such nomination."}
            else:
                result = link.call(step, op)
            if result.get("infrastructure") or result.get("feedback_filter", {}).get(
                "reference_unavailable"
            ):
                write(turn / "infrastructure.json", result)
                if result.get("error") == "Container startup failed":
                    state["recoveries"].append(dict(step=step, kind="container_start_failed"))
                    result = {"error": "Container did not start. Retry this command."}
                else:
                    raise Infrastructure("workspace_incident")
        end = elapsed(state)
        completed_at = result.pop("completed_at", None)
        closed = max(stamp, elapsed(state, completed_at)) if completed_at else end
        reason = record_action(state, step, op, result, reply, closed, rows)
        if end >= RULES["time_s"] and not reason:
            reason = "deadline"
        state.update(elapsed_s=min(RULES["time_s"], end), updated_utc=now(), **charges(rows))
        info = clock_info(end, step, state["active"], state["context"])
        follow = feedback(reply, result, info)
        history.extend([reply, follow])
        reset = state["context"] >= RULES["rollover_tokens"] or reply["status"] in (
            "failed",
            "incomplete",
        )
        if reset and not reason:
            state["rollovers"].append(step)
            follow = rollover(
                message,
                history,
                clock_info(end, step, state["active"], 0),
                list(state["nominations"]),
            )
            history = [follow]
        if reason:
            finish(state, reason, rows)
        write(
            turn / "observation.json",
            dict(
                generation=label,
                result=result,
                feedback=follow,
                reset=reset,
                elapsed_s=end,
                committed_s=closed,
                nomination=state["active"],
                charge=meta,
            ),
        )
        write(state_file, state)
        print(
            now(),
            trial,
            step,
            reply["status"],
            op["op"] if op else "controller",
            "seconds",
            round(end),
            "nomination",
            state["active"],
            "usd",
            state["usd"],
            flush=True,
        )
    return state


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--fingerprints", required=True, type=Path)
    f.add_argument("--out", required=True, type=Path)
    check = sub.add_parser("preflight", help="Offline by default. --live makes two paid synthetic calls per selected model.")
    check.add_argument("--campaign", required=True, type=Path)
    check.add_argument("--host")
    check.add_argument("--repo", default=".")
    check.add_argument("--live", action="store_true")
    check.add_argument("--accounts", type=Path)
    check.add_argument("--model", action="append", choices=RULES["models"])
    status = sub.add_parser("status", help="Read-only progress, cost, cache and missing CPU report")
    status.add_argument("--campaign", required=True, type=Path)
    run = sub.add_parser("run")
    for name in ("campaign", "accounts"):
        run.add_argument("--" + name, required=True, type=Path)
    run.add_argument("--freeze", type=Path, help="Optional additional pin against the campaign freeze")
    for name in ("account", "root", "data"):
        run.add_argument("--" + name, required=True)
    run.add_argument("--host")
    run.add_argument("--repo", default=".")
    run.add_argument("--model", choices=RULES["models"], required=True)
    run.add_argument("--task", choices=RULES["tasks"], required=True)
    run.add_argument("--wave", type=int, choices=(1, 2), required=True)
    a = cli.parse_args()
    os.umask(0o077)
    if a.command == "freeze":
        lock = freeze(a.fingerprints)
        if a.out.exists():
            raise FileExistsError(a.out)
        write(a.out, lock)
        print(digest(lock))
        return
    from . import preflight
    if a.command == "status":
        from .status import snapshot
        print(json.dumps(snapshot(a.campaign), indent=2))
        return
    conf = read(a.campaign / "freeze.json")
    if a.command == "preflight":
        if a.live and not a.accounts:
            cli.error("--live requires --accounts")
        report = preflight.check_worker(conf, a.host, a.repo)
        names = list(dict.fromkeys(a.model or RULES["models"]))
        failures = preflight.check_models(a.campaign, conf, names, a.accounts) if a.live else {}
        print(json.dumps(dict(worker=report, models=names, live=a.live, failed=failures), indent=2))
        if failures:
            raise SystemExit(1)
        return
    if a.freeze and read(a.freeze) != conf:
        raise ValueError("Mixed campaign freezes")
    preflight.check_worker(conf, a.host, a.repo, source_only=True)
    acct = account(a.accounts, a.account, a.campaign)
    preflight.require_probe(a.campaign, conf, a.model, acct)
    fp = conf["tasks"][a.task]["data"]
    message = prompt(a.task)
    if hashlib.sha256(message.encode()).hexdigest() != conf["tasks"][a.task]["prompt_sha256"]:
        raise ValueError("Prompt changed")
    ident = f"{a.model}-{a.task}-{a.wave}"
    folder = a.campaign / "attempts" / ident
    folder.mkdir(exist_ok=True, parents=True)
    link = Link(a.host, a.repo, a.root, a.data, ident, a.task, fp["image_id"])
    with (folder / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            state = develop(
                link=link,
                book=Book(a.campaign),
                acct=acct,
                folder=folder,
                trial=ident,
                model=a.model,
                task=a.task,
                wave=a.wave,
                config_hash=digest(conf),
                fp=fp,
                message=message,
            )
            print(ident, state["status"], state["reason"])
        except (Infrastructure, CreditLimit) as exc:
            write(folder / "interruption.json", dict(at=now(), wall=time.time(), code=str(exc)))
            raise


if __name__ == "__main__":
    main()
