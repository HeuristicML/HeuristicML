"""Export an authored ML Classics job as a private Harbor ATIF trajectory."""

from datetime import datetime, timezone

from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)

from . import background
from .history import History
from .records import create, digest, read, require, validate_name
from .suite import RULES


def _metrics(usage):
    if usage is None:
        return None
    extra = {
        k: usage[k]
        for k in (
            "reasoning_tokens",
            "cache_write_tokens",
            "cache_write_1h_tokens",
            "context_tokens",
        )
        if usage.get(k) is not None
    }
    return Metrics(
        prompt_tokens=usage["input_tokens"],
        completion_tokens=usage["output_tokens"],
        cached_tokens=usage.get("cached_tokens"),
        extra=extra or None,
    )


def _observation(feedback, call):
    # Only the bounded feedback sent to the author. Tool results also contain
    # resource receipts, private paths, image identifiers and file manifests.
    if feedback is None:
        return None
    if feedback["role"] == "user":
        return Observation(results=[ObservationResult(content=feedback["text"])])
    return Observation(
        results=[
            ObservationResult(
                source_call_id=call.tool_call_id if call else None, content=item["output"]
            )
            for item in feedback["results"]
        ]
    )


def _context(turn, folder, record):
    """Recover a separate request only when the controller started a fresh context."""
    if "feedback" not in record:
        # An unmetered refusal ends authoring before the normal observation is written.
        intent = read(folder / "intent.json")
        if intent["purpose"] != "summary":
            restart = turn / "restart.json"
            return read(restart)["message"] if restart.exists() else None
        expected = intent.get("summary_sha256")
    elif record["reset"]:
        expected = record["compaction"]["request_sha256"]
    else:
        return record.get("restart")
    request = read(turn / "summary.json")
    require(expected is None or digest([request]) == expected, "Changed summary request")
    return request


def _generation(n, turn, record, reply, resume, steps):
    receipt = record["receipt"]
    folder = turn / validate_name(record["generation"])
    extra = dict(turn=n, status=reply["status"], model_verified=receipt["verified"])
    if compaction := record.get("compaction"):
        extra["compaction"] = {k: compaction[k] for k in ("cause", "mode", "metered")}
    if context := _context(turn, folder, record):
        steps.append(
            Step(
                step_id=len(steps) + 1,
                source="user",
                message=context["text"],
                is_copied_context=True,
            )
        )

    call = None
    if record.get("operation_sha256") or "finalized" in record.get("result", {}):
        # A successful finish is handled by the controller without a workspace operation.
        [action] = reply["calls"]
        call = ToolCall(
            tool_call_id=action["id"], function_name=action["name"], arguments=action["arguments"]
        )
    elif reply["calls"]:
        # Non-object arguments, multiple proposals and interrupted generations
        # have no tool authority. Preserve them without inventing tool dispatches.
        extra["rejected_calls"] = [
            {k: item[k] for k in ("id", "name", "arguments")} for item in reply["calls"]
        ]
    if "error" in record.get("result", {}):
        extra["error"] = True
    if resume:
        extra["resumed"] = True
    steps.append(
        Step(
            step_id=len(steps) + 1,
            source="agent",
            timestamp=datetime.fromtimestamp(receipt["ended"], timezone.utc).isoformat(),
            model_name=reply["model"],
            reasoning_effort=reply["effort"],
            message=reply.get("text", ""),
            tool_calls=[call] if call else None,
            observation=_observation(resume or record.get("feedback"), call),
            metrics=_metrics(receipt["usage"]),
            extra=extra,
        )
    )


def export_trajectory(attempt, state, freeze, mode, output):
    """Derive both commitments from the same checked stream."""
    history = History(attempt, state)
    steps = [
        Step(
            step_id=1,
            source="user",
            timestamp=state["started_utc"],
            message=(attempt / "prompt.md").read_text(),
        )
    ]
    for n, turn, obs, reply in history:
        _generation(n, turn, obs, reply, state.get("resume_inputs", {}).get(str(n)), steps)
    if history.refusal:
        _generation(*history.refusal, None, steps)
    usage = state["usage"]
    trajectory = Trajectory(
        session_id=state["author_trial"],
        agent=Agent(
            name="heuristicml",
            version=RULES["version"],
            model_name=state["model"],
            tool_definitions=freeze["tools"],
        ),
        steps=steps,
        final_metrics=FinalMetrics(
            total_steps=len(steps),
            total_prompt_tokens=usage.get("input_tokens"),
            total_completion_tokens=usage.get("output_tokens"),
            total_cached_tokens=usage.get("cached_tokens"),
        ),
        extra=dict(
            mode=mode,
            task=state["task"],
            status=state["status"],
            reason=state["reason"],
            active=state["active"],
            background_jobs=[background.visible(job) for job in state["background_jobs"].values()],
        ),
    )
    create(output, trajectory.to_json_dict())
    return history.sha256
