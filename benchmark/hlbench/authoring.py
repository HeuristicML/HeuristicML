"""One metered development opportunity, including recovery and context compaction."""

import hashlib
import math
import time

from . import background, compaction
from .api import add_usage
from .history import answer
from .protocol import action, clock_info, context_size, feedback
from .records import digest, now, read, write
from .submission import source_manifest
from .suite import RULES
from .transport import Infrastructure, Interrupted, Request, TimeExpired


class _Replan(Exception):
    """A confirmed context rejection needs a different request."""


def elapsed(state, at=None):
    wall = (time.time() if at is None else at) - state["start"]
    return max(0, wall - state.get("excluded_s", 0))


def snap(state, asof, *, carry=False):
    """Close each crossed checkpoint before committing a later tool action."""
    for threshold in RULES["milestones_s"][len(state["milestones"]) :]:
        if threshold > asof and not carry:
            break
        active = state["active"]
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
                usage=state["usage"],
            )
        )


def initial(trial, model, task, wave, identity_hash, window=None):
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
        background_jobs={},
        background_s=0,
        api_s=0,
        active=None,
        nominations={},
        milestones=[],
        retries=0,
        recoveries=[],
        compactions=[],
        context_window=window if window is not None else RULES["compaction"]["default_window"],
        invalid_steps=0,
        interrupted_steps=0,
        context=0,
        usage={},
        reason=None,
    )


def record_action(state, step, request, result, reply, stamp):
    """Only a successful explicit freeze or restore can change the selection."""
    deadline = RULES["time_s"]
    # At the exact checkpoint a completed action becomes visible.
    snap(state, math.nextafter(stamp, -math.inf))
    if request and request["op"] == "shell" and not request.get("background"):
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
            manifest = source_manifest(result)
            state["nominations"][str(step)] = dict(
                at_s=stamp,
                turn=step,
                source_sha256=digest(manifest),
                submission_sha256=result.get("submission_sha256"),
                **manifest,
            )
            state["active"] = step
        elif request["op"] == "restore" and "restored" in result:
            restored = result["restored"]
            if state["nominations"][str(restored)]["source_sha256"] != digest(
                source_manifest(result)
            ):
                raise Infrastructure("restore_hash_mismatch")
            state["active"] = restored
    snap(state, stamp)
    if stamp >= deadline:
        return "deadline"
    if result.get("finalized") and result["finalized"] == state["active"]:
        return "finished"
    if reply["status"] == "refused":
        return "refused"
    if step >= RULES["turn_limit"]:
        return "turn_limit"
    return None


def _running(state):
    return [job["id"] for job in state["background_jobs"].values() if job["status"] == "running"]


def _collect(link, state, *, stop=False):
    """Record a terminal receipt once, including when an author never asks for it."""
    ids = _running(state)
    if not ids:
        return
    response = link.call(0, dict(op="collect", ids=ids, stop=stop))
    receipts = response.get("receipts", {})
    if set(receipts) != set(map(str, ids)):
        raise Infrastructure("background_receipt_missing")
    _apply_jobs(state, receipts, stop=stop)


def _apply_jobs(state, receipts, *, stop):
    for key, result in receipts.items():
        prior = state["background_jobs"][key]
        if (
            result["id"] != prior["id"]
            or result["source_sha256"] != prior["source_sha256"]
            or result["status"] == "running"
            and stop
        ):
            raise Infrastructure("background_receipt_mismatch")
        row = {k: v for k, v in result.items() if k != "output"}
        state["background_jobs"][key] = row
        if row["status"] == "running":
            continue
        state["background_s"] += row["elapsed_s"]
        cpu_s = row["usage"].get("cpu_s")
        if cpu_s is None:
            state["unknown_cpu_steps"] += 1
        else:
            state["dev_cpu_s"] += cpu_s
            # A job can finish before a milestone but be collected on the
            # next action, after that milestone has already been recorded.
            if "ended" in row:
                for mark in state["milestones"]:
                    if elapsed(state, row["ended"]) <= mark["at_s"]:
                        mark["dev_cpu_s"] += cpu_s
        tail = result["output"].encode()[-RULES["development_jobs"]["completion_bytes"] :]
        state.setdefault("job_notifications", []).append(
            dict(background.visible(row), output=tail.decode(errors="replace"))
        )


def finish(state, reason, author_trial):
    ended = time.time()
    seconds = elapsed(state, ended)
    snap(
        state,
        seconds,
        carry=reason in ("finished", "turn_limit", "refused", "deadline"),
    )
    state.update(
        delivered=bool(state["active"]),
        reason=reason,
        ended_utc=now(),
        wall_s=ended - state["start"],
        author_trial=author_trial,
        elapsed_s=min(RULES["time_s"], seconds),
        status="delivered"
        if state["active"]
        else ("refused" if reason == "refused" else "no_submission"),
    )


def _open(folder, intent):
    scope = intent["scope"]
    path = folder / "state.json"
    if path.exists():
        state = read(path)
        if (
            state["id"] != scope["id"]
            or state["freeze"] != scope["freeze"]
            or state["context_window"] != intent["window"]
            or any(state[k] != intent[k] for k in ("model", "task", "wave"))
        ):
            raise Infrastructure("recovery_identity_mismatch")
        if state["status"] != "running":
            raise Infrastructure("attempt_already_closed")
        return state
    state = initial(
        scope["id"],
        intent["model"],
        intent["task"],
        intent["wave"],
        scope["freeze"],
        intent["window"],
    )
    write(path, state)
    return state


def _advance(history, reply, observation):
    """Apply the same visible history transition live and on recovery."""
    if "restart" in observation:
        history = [observation["restart"]]
    follow = observation["feedback"]
    if observation["reset"]:
        return [follow]
    if follow.get("retry"):
        history[-1] = follow
    else:
        history.extend([reply, follow])
    return history


def _history(folder, state, message):
    result = [dict(role="user", text=message)]
    resets = {e["step"]: e for e in state["compactions"]}
    for i in range(1, state["turns"] + 1):
        step = folder / "turns" / str(i)
        obs = read(step / "observation.json")
        reply = answer(step, obs)
        if i in resets or obs.get("reset") or "restart" in obs:
            saved = obs.get("restart", obs["feedback"])
            if (
                i not in resets
                or obs.get("compaction") != resets[i]
                or digest(saved) != resets[i]["context_sha256"]
            ):
                raise Infrastructure("changed_compaction_record")
        result = _advance(result, reply, obs)
        # A paused provider can return to an already cancelled job. Preserve
        # exactly what was sent on resume, including on subsequent restarts.
        if update := state.get("resume_inputs", {}).get(str(i)):
            result[-1] = update
    return result


def _generate(turn, history, state, folder, transport, *, summary):
    """Own the development clock, including time with a live request or job."""
    step = state["turns"] + 1
    while True:
        request = Request(turn, state)
        if not request.pending and elapsed(state) >= RULES["time_s"]:
            raise TimeExpired
        try:
            return request.send(transport, state, history, summary=summary)
        except Interrupted as ex:
            issue = ex.issue
            recovery = issue["disposition"]
            expired = elapsed(state) >= RULES["time_s"]
            if expired and recovery == "rejected":
                raise TimeExpired from None
            lost = issue["code"] in compaction.LOST_PARENT_CODES and len(history) > 1
            overflow = issue["code"] in compaction.OVERFLOW_CODES and (summary or len(history) > 1)
            if recovery == "rejected" and (lost or overflow):
                # No generation or tool was produced. Move to a fresh request ID.
                cause = "lost_parent" if lost else "context_overflow"
                state.update(
                    retry_count=0,
                    compact="rejected_summary" if summary else cause,
                )
                state["recoveries"].append(dict(step=step, kind=state["compact"], issue=issue))
                write(folder / "state.json", state)
                raise _Replan from None
            retries = state.get("retry_count", 0)
            if expired or recovery == "unknown" or not issue["retryable"] or retries >= 9:
                state.update(
                    retry_count=0,
                    paused_at=time.time(),
                    paused_reason=issue["code"],
                    paused_request=recovery,
                )
                state["recoveries"].append(dict(step=step, kind="pause", issue=issue))
                write(folder / "state.json", state)
                raise Infrastructure("provider_" + issue["code"]) from None
            delay = min(60, 2 ** (retries + 2))
            state["recoveries"].append(
                dict(
                    step=step,
                    kind="poll" if recovery == "poll" else "post",
                    issue=issue,
                    delay_s=delay,
                )
            )
            state.update(
                retry_count=retries + 1,
                retries=state["retries"] + 1,
            )
            time.sleep(delay)
            # A failed poll leaves the original generation in flight. Only a
            # rejected submission with no running command earns time back.
            if recovery == "rejected" and not _running(state):
                failed = max(0, issue["ended"] - issue["started"])
                state["excluded_s"] += failed + delay
            write(folder / "state.json", state)


def _statement(folder, state):
    if state["active"] is None:
        return None
    turn = folder / "turns" / str(state["active"])
    obs = read(turn / "observation.json")
    args = answer(turn, obs)["calls"][0]["arguments"]
    return {k: args[k] for k in ("approach", "compliance", "development", "limitations")}


def _rebuild(folder, state, message, memory, cause, reply=None):
    notice = dict(cause=cause, last_error=state.get("last_error"))
    return compaction.rebuild(
        message, memory, state, elapsed(state), _statement(folder, state), notice, reply
    )


def develop(*, link, folder, **kwargs):
    """An interrupted author must leave no work running on a released allocation."""
    pending = set()
    try:
        return _develop(link=link, folder=folder, pending=pending, **kwargs)
    except BaseException:
        if pending:
            response = link.call(0, dict(op="collect", ids=sorted(pending), stop=True))
            if set(response.get("receipts", {})) != set(map(str, pending)):
                raise Infrastructure("background_shutdown_unconfirmed") from None
            # Only time after background work stopped can count as an excluded pause.
            state_file = folder / "state.json"
            state = read(state_file) if state_file.is_file() else {}
            if state.get("status") == "running":
                committed = {
                    str(k): response["receipts"][str(k)] for k in _running(state) if k in pending
                }
                _apply_jobs(state, committed, stop=True)
            if "paused_at" in state:
                state["paused_at"] = time.time()
            if state.get("status") == "running":
                write(state_file, state)
        raise


def _resume(folder, state, message, threshold):
    """Recover the exact next request, retaining any in-flight input."""
    state_file = folder / "state.json"
    history = _history(folder, state, message)
    if "paused_at" in state:
        # Pausing the controller cannot pause an in-flight provider generation.
        recovery = state.pop("paused_request", None)
        if recovery not in ("poll", "rejected"):
            raise Infrastructure("provider_reconciliation_required")
        duration = max(0, time.time() - state.pop("paused_at"))
        if recovery == "rejected":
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
    # A pending action or summary already has a fixed input. Include any new
    # cancellation notices in the next fresh request.
    next_turn = folder / "turns" / str(state["turns"] + 1)
    pending_call = Request(next_turn, state).pending
    if (
        state.get("job_notifications")
        and not pending_call
        and not (next_turn / "summary.json").exists()
    ):
        info = clock_info(
            elapsed(state), state["turns"], state["active"], state["context"], threshold=threshold
        )
        info.update(background.context(state))
        history[-1] = compaction.correction(
            history[-1], "Background command stopped during interruption. Check job status.", info
        )
        state.setdefault("resume_inputs", {})[str(state["turns"])] = history[-1]
        state.pop("job_notifications")
        write(state_file, state)
    return history


def _execute(link, turn, state, reply, pending, summary):
    """Only an action can create a durable operation. Never change it on recovery."""
    step = state["turns"]
    # Reuse the exact shell timeout and request after a broken connection.
    reqfile = turn / "operation.json"
    if summary:
        if reqfile.exists():
            raise Infrastructure("unexpected_summary_operation")
        return None, dict(compaction=True), None
    if reqfile.exists():
        op = read(reqfile)
    else:
        left = RULES["time_s"] - elapsed(state)
        if left <= 0:
            return None, dict(error="Deadline passed"), None
        op, result = action(reply, left, state["active"])
        if not op:
            return None, result, None
        op["deadline_utc"] = state["start"] + state["excluded_s"] + RULES["time_s"]
        write(reqfile, op)

    operation_sha = hashlib.sha256(reqfile.read_bytes()).hexdigest()
    if op["op"] == "restore" and str(op["snapshot"]) not in state["nominations"]:
        return op, {"error": "No such nomination."}, operation_sha

    if op.get("background"):
        pending.add(step)
    result = link.call(step, op)
    if result.get("infrastructure") or result.get("feedback_filter", {}).get(
        "reference_unavailable"
    ):
        write(turn / "infrastructure.json", result)
        raise Infrastructure("workspace_incident")
    if op.get("background"):
        if "job_id" not in result:
            pending.discard(step)
        elif result["job_id"] != step:
            raise Infrastructure("wrong_background_job")
        else:
            state["background_jobs"][str(step)] = dict(
                id=step, status="running", source_sha256=result["source_sha256"]
            )
    return op, result, operation_sha


class TurnContext:
    """Choose the exact provider input and record its visible effect on the next turn."""

    def __init__(self, folder, turn, state, message, history):
        self.folder, self.state, self.message = folder, state, message
        self.threshold = compaction.threshold(state["context_window"])
        self.request = history
        self.summary = False
        self.restart = None
        cause = state.get("compact")
        if cause == "unrecoverable":
            raise Infrastructure("context_rejected_after_reset")
        if not cause:
            if compaction.input_size(history, state["context"]) < self.threshold:
                return
            if len(history) == 1:
                raise Infrastructure("context_too_small_for_prompt")
            cause = "threshold"
        self.cause = cause
        query, self.memory = compaction.prepare(
            message, history, state["context_window"], recover=cause == "lost_parent"
        )
        self.summary = (
            cause != "rejected_summary"
            and not self.memory["recovered"]
            and state["turns"] + 1 < RULES["turn_limit"]
        )
        if self.summary:
            path = turn / "summary.json"
            if not path.exists():
                write(path, query)
            self.request = [read(path)]
            if digest(self.request[0]) != digest(query):
                raise Infrastructure("changed_summary_request")
        else:
            # Reserve the final generation for an action. Persist the exact input before sending.
            path = turn / "restart.json"
            if not path.exists():
                restart, receipt = _rebuild(folder, state, message, self.memory, cause)
                write(path, dict(message=restart, receipt=receipt))
            self.restart = read(path)
            if digest(self.restart["message"]) != self.restart["receipt"]["context_sha256"]:
                raise Infrastructure("changed_restart")
            self.request = [self.restart["message"]]

    def observe(self, reply, result, elapsed_s, meta):
        state = self.state
        step = state["turns"]
        obs = dict(reset=self.summary)
        receipt = None
        if self.summary:
            follow, receipt = _rebuild(
                self.folder, state, self.message, self.memory, self.cause, reply
            )
            receipt.update(
                request_sha256=digest(self.request),
                elapsed_s=meta["elapsed_s"],
                usage=reply["usage"],
            )
            state["context"] = compaction.input_size([follow], 0)
            state.pop("last_error", None)
        else:
            if self.restart:
                obs["restart"] = self.restart["message"]
                receipt = self.restart["receipt"]
            failed = reply["status"] in ("failed", "incomplete", "context_overflow")
            size = (
                compaction.input_size(self.request, state["context"])
                if failed
                else state["context"]
            )
            info = clock_info(elapsed_s, step, state["active"], size, threshold=self.threshold)
            info.update(background.context(state))
            if failed:
                state["last_error"] = result["error"]
                follow = compaction.correction(self.request[-1], result["error"], info)
                if compaction.overflow(reply):
                    state["compact"] = (
                        "context_overflow" if len(self.request) > 1 else "unrecoverable"
                    )
            else:
                state.pop("last_error", None)
                follow = feedback(reply, result, info)
        state.pop("job_notifications", None)
        if receipt:
            obs["compaction"] = dict(receipt, cause=self.cause, step=step, metered=self.summary)
            state["compactions"].append(obs["compaction"])
        return dict(obs, feedback=follow)


def _develop(*, link, pending, folder, intent, transport, author_trial):
    """One persistent development history. Never pass a grade to the model."""
    state_file = folder / "state.json"
    message = (folder / "prompt.md").read_text()
    window = intent["window"]
    threshold = compaction.threshold(window)
    state = _open(folder, intent)
    pending.update(_running(state))
    history = _resume(folder, state, message, threshold)
    while state["status"] == "running":
        step = state["turns"] + 1
        turn = folder / "turns" / str(step)
        turn.mkdir(parents=True, exist_ok=True)
        if elapsed(state) >= RULES["time_s"] and not Request(turn, state).pending:
            break
        context = TurnContext(folder, turn, state, message, history)
        try:
            label, reply, meta = _generate(
                turn, context.request, state, folder, transport, summary=context.summary
            )
        except _Replan:
            continue
        except TimeExpired:
            break
        state.pop("compact", None)
        stamp = elapsed(state, meta["ended"])
        snap(state, math.nextafter(stamp, -math.inf))
        if reply["status"] == "refused" and reply["usage"] is None:
            # Retain the terminal answer outside the metered turn sequence.
            state["unmetered_refusal"] = dict(
                step=step, generation=label, receipt=meta, metered_usage=state["usage"]
            )
            state["usage"] = {}
            state["api_s"] += meta["elapsed_s"]
            _collect(link, state, stop=True)
            finish(state, "deadline" if stamp >= RULES["time_s"] else "refused", author_trial)
            write(state_file, state)
            break
        state.update(
            turns=step,
            usage=add_usage(state["usage"], reply["usage"]),
            api_s=state["api_s"] + meta["elapsed_s"],
            context=context_size(reply) if reply["status"] == "completed" else state["context"],
        )
        if reply["status"] != "completed":
            state["interrupted_steps"] += 1
        op, result, operation_sha = _execute(link, turn, state, reply, pending, context.summary)
        end = elapsed(state)
        completed_at = result.pop("completed_at", None)
        closed = max(stamp, elapsed(state, completed_at)) if completed_at else end
        reason = record_action(state, step, op, result, reply, closed)
        if end >= RULES["time_s"] and not reason:
            reason = "deadline"
        _collect(link, state, stop=bool(reason))
        pending.intersection_update(_running(state))
        end = elapsed(state)
        state.update(elapsed_s=min(RULES["time_s"], end), updated_utc=now())
        observation = context.observe(reply, result, end, meta)
        history = _advance(history, reply, observation)
        if reason:
            finish(state, reason, author_trial)
        write(
            turn / "observation.json",
            dict(
                generation=label,
                operation_sha256=operation_sha,
                result=result,
                elapsed_s=end,
                committed_s=closed,
                nomination=state["active"],
                receipt=meta,
                **observation,
            ),
        )
        write(state_file, state)
        print(
            now(),
            state["id"],
            step,
            reply["status"],
            op["op"] if op else "controller",
            "seconds",
            round(end),
            "nomination",
            state["active"],
            "output_tokens",
            state["usage"]["output_tokens"],
            flush=True,
        )
    if state["status"] == "running":
        _collect(link, state, stop=True)
        finish(state, "deadline", author_trial)
        write(state_file, state)
    return state
