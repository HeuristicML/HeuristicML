"""Common information, tool selection and nomination rules for ML Classics."""

import json
import math
import re

from . import resources
from .records import digest
from .submission import source_manifest
from .suite import ROOT, RULES, SUITE, package


def tool(name, description, **fields):
    return dict(
        type="function",
        name=name,
        description=description,
        strict=True,
        parameters=dict(
            type="object",
            properties=fields,
            required=list(fields),
            additionalProperties=False,
        ),
    )


STRING = {"type": "string"}

METHODS_GUIDE = SUITE / "methods-guide.md"
ADJUDICATION_GUIDE = SUITE / "adjudication-guide.md"
TOOLS = [
    tool(
        "shell",
        "Run Bash. Set seconds to 0 for 900 or request 1 to 3600. Set background=false to wait. "
        "Set true to run on a copy of /work with fresh /output and return a job id.",
        command=STRING,
        seconds={"type": "integer"},
        background={"type": "boolean"},
    ),
    tool(
        "job",
        "Check a background job and its filtered output, wait, or cancel. Use seconds=0 for "
        "status or cancel. For wait, use 0 until completion or 1 to 3600 to return earlier.",
        id={"type": "integer"},
        action={"type": "string", "enum": ["status", "wait", "cancel"]},
        seconds={"type": "integer"},
    ),
    tool(
        "nominate",
        "Freeze source and optional parameter files by path in /work (4 GiB total). "
        "Make this snapshot current and continue. Each success returns a snapshot number.",
        files={"type": "array", "items": STRING},
        approach=STRING,
        compliance=STRING,
        development=STRING,
        limitations=STRING,
    ),
    tool(
        "restore",
        "Replace /work and clear /output. Make an earlier immutable nomination current.",
        snapshot={"type": "integer"},
    ),
    tool(
        "finish",
        "End development with the current nomination. Confirm its snapshot number.",
        snapshot={"type": "integer"},
    ),
]


def prompt(task, conditions=None):
    instructions = (SUITE / "participant.md").read_text().strip()
    parts = [
        instructions.replace("{resource_budget}", resources.author_budget(conditions))
        .replace("{development_seconds}", f"{RULES['time_s']:,}")
        .replace("{entry_seconds}", f"{RULES['entry_point_s']:,}")
    ]
    runtime = package(task) / "environment/runtime.txt"
    if runtime.exists():
        parts.append(
            runtime.read_text()
            .strip()
            .replace("{packages}", (ROOT / "requirements.txt").read_text().strip())
        )
    parts.append(
        (ROOT / "tasks" / task / "instruction.md")
        .read_text()
        .partition("## Harbor submission")[0]
        .strip()
    )
    return "\n\n".join(parts) + "\n"


def campaign_digest(manifest):
    """Bind identical scientific settings to distinct registrations."""
    ident = manifest.get("campaign_id")
    if not isinstance(ident, str) or not re.fullmatch("[0-9a-f]{32}", ident):
        raise ValueError(
            "Missing or invalid campaign_id. Use the original evaluator for old campaigns."
        )
    return digest(manifest)


def action(reply, seconds_left, active):
    """Return an operation for the trusted host, or an immediate controller reply."""
    if reply["status"] != "completed":
        return None, {
            "error": "No tool executed. Prior response was "
            + reply["status"]
            + ". Try a smaller complete step."
        }
    if len(reply["calls"]) != 1:
        return None, {"error": "No tool executed. Supply exactly one tool call per response."}
    c = reply["calls"][0]
    name, args = c["name"], c["arguments"]
    if not isinstance(args, dict) or not isinstance(name, str):
        return None, {"error": "Invalid tool arguments."}
    if name == "finish":
        if (
            active
            and set(args) == {"snapshot"}
            and type(args["snapshot"]) is int
            and args["snapshot"] == active
        ):
            return None, {"finalized": active}
        return None, {
            "error": "Finish requires the current nomination. Nominate or restore a valid snapshot first."
        }
    if name == "restore" and set(args) == {"snapshot"} and type(args["snapshot"]) is int:
        return dict(op=name, snapshot=args["snapshot"]), None
    if name == "nominate" and set(args) == {
        "files",
        "approach",
        "compliance",
        "development",
        "limitations",
    }:
        if (
            isinstance(args["files"], list)
            and all(isinstance(path, str) for path in args["files"])
            and all(
                isinstance(args[k], str) and args[k].strip()
                for k in ("approach", "compliance", "development", "limitations")
            )
        ):
            return dict(op=name, files=args["files"]), None
    if name == "job" and set(args) == {"id", "action", "seconds"}:
        job_id, task, wait = args["id"], args["action"], args["seconds"]
        if (
            type(job_id) is int
            and 0 < job_id <= RULES["turn_limit"]
            and task in ("status", "wait", "cancel")
            and type(wait) is int
            and 0 <= wait <= RULES["max_command_s"]
            and (task == "wait" or wait == 0)
        ):
            return dict(op="job", id=job_id, action=task, seconds=wait), None
    if name == "shell" and "command" in args and set(args) <= {"command", "seconds", "background"}:
        timeout = args.get("seconds", 0)
        if (
            type(timeout) is int
            and 0 <= timeout <= RULES["max_command_s"]
            and isinstance(args["command"], str)
            and type(args.get("background", False)) is bool
        ):
            if seconds_left < 1:
                return None, {"error": "No time left."}
            return dict(
                op=name,
                command=args["command"],
                background=args.get("background", False),
                seconds=min(timeout or RULES["default_command_s"], math.floor(seconds_left)),
            ), None
    return None, {"error": "Invalid tool or arguments. Use the exact tool schema."}


def context_size(reply):
    u = reply["usage"]
    return u.get("context_tokens", u["input_tokens"] + u["output_tokens"])


def clock_info(elapsed, step, active, context, *, threshold=None):
    remaining = max(0, math.floor(RULES["time_s"] - elapsed))
    msg = {
        "seconds_left": remaining,
        "turns_left": max(0, RULES["turn_limit"] - step),
        "current_nomination": active,
        "estimated_context_tokens_used": context,
        "estimated_tokens_to_rollover": max(0, (threshold or RULES["rollover_tokens"]) - context),
    }
    if not active and (remaining <= 900 or step >= RULES["turn_limit"] - 3):
        msg["notice"] = "Nominate a complete version now. Unnominated files cannot be judged."
    elif remaining <= 180:
        msg["notice"] = "Deadline near. Only successful nominations count."
    return msg


def feedback(reply, result, info):
    visible = {
        k: v
        for k, v in result.items()
        if k
        not in (
            "image",
            "submission_sha256",
            "files_sha256",
            "execute_bits",
            "completed_at",
            "resource_receipt",
        )
    }
    if "files_sha256" in result:
        visible.update(
            frozen_source_sha256=digest(source_manifest(result)),
            files=len(result["files_sha256"]),
        )
    s = json.dumps(dict(result=visible, clock=info), ensure_ascii=False, allow_nan=False)
    if reply["status"] == "completed" and reply["calls"]:
        return dict(
            role="tool",
            results=[dict(id=c["id"], name=c["name"], output=s) for c in reply["calls"]],
        )
    return dict(role="user", text=s)
