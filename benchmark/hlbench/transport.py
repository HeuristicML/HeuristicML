"""One durable generation at a time. Keep private handles on the controller."""

import hashlib
import json
import re
import time
from pathlib import Path

from .api import validate_usage
from .protocol import TOOLS
from .providers import generate, verified
from .records import create, digest, read, write
from .suite import RULES


class Interrupted(Exception):
    def __init__(self, issue):
        self.issue = issue
        super().__init__(issue["code"])


class TimeExpired(Exception):
    pass


def generate_once(
    trial,
    step,
    folder,
    model,
    history,
    *,
    key,
    limit=RULES["generation_limit"],
    tools=TOOLS,
    deadline=None,
):
    """A directory represents one request. Reuse its answer or handle, never repeat a POST."""
    profile = RULES["models"][model]
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    intent, handle, output, incident = [
        folder / k for k in ("intent.json", "background.json", "answer.json", "issue.json")
    ]
    identity = dict(
        trial=trial,
        step=step,
        model=model,
        limit=limit,
        purpose="action" if tools else "summary",
        # Native continuations can depend on key order. Match the exact input
        # even when polling or reading a previously completed action.
        input_sha256=hashlib.sha256(
            json.dumps([history, tools], allow_nan=False).encode()
        ).hexdigest(),
        summary_sha256=None if tools else digest(history),
    )
    initial = not intent.exists()
    if initial:
        if any(path.exists() for path in (handle, output, incident)):
            raise RuntimeError("Missing generation intent")
        if deadline is not None and time.time() >= deadline:
            raise TimeExpired
        started = time.time()
        # The controller lock serializes writers. Persist intent before sending any bytes.
        create(intent, dict(identity, started=started))
        if deadline is not None and time.time() >= deadline:
            raise TimeExpired
    else:
        saved = read(intent)
        started = saved.pop("started")
        if digest(saved) != digest(identity):
            raise RuntimeError("Attempt identity changed during recovery")
        if incident.exists():
            issue = read(incident)
            if output.exists() or (issue["disposition"] == "rejected" and handle.exists()):
                raise RuntimeError("Conflicting generation evidence")
            raise Interrupted(issue)

    if output.exists():
        response = read(output)
    else:
        resume = read(handle) if handle.exists() else None
        if not initial and not resume:
            issue = dict(
                code="unknown_post",
                disposition="unknown",
                retryable=False,
                http=None,
                started=started,
                ended=time.time(),
            )
            write(incident, issue)
            raise Interrupted(issue)
        try:
            reply = generate(
                profile, key, history, tools, limit, lambda obj: create(handle, obj), resume
            )
        except Exception as exc:
            retryable = bool(getattr(exc, "retryable", False))
            code = str(getattr(exc, "code", type(exc).__name__))
            if not re.fullmatch(r"[\w.-]{1,80}", code):
                code = "provider_error"
            if handle.exists():
                disposition = (
                    "poll" if retryable and not getattr(exc, "terminal", False) else "unknown"
                )
            else:
                disposition = "rejected" if getattr(exc, "rejected", False) else "unknown"
            issue = dict(
                code=code,
                http=getattr(exc, "http", None),
                disposition=disposition,
                retryable=retryable,
                started=started,
                ended=time.time(),
            )
            if disposition == "poll":
                issue["handle_sha256"] = digest(read(handle))
            else:
                write(incident, issue)
            raise Interrupted(issue) from None
        response = dict(reply=reply, ended=time.time())
        write(output, response)
    reply = response["reply"]
    terminal = (
        reply.get("status") == "refused" and reply.get("usage") is None and not reply.get("calls")
    )
    if not terminal:
        validate_usage(reply.get("usage"))
    if not verified(model, reply) or (not terminal and reply["usage"]["output_tokens"] > limit):
        raise RuntimeError(
            "Model identity, effort, tier or generation cap mismatch. No actions executed."
        )
    return reply, receipt(output, reply, started, response["ended"], verified=True)


def receipt(output, reply, started, ended, *, verified):
    return dict(
        model=reply["model"],
        effort=reply["effort"],
        usage=reply["usage"],
        status=reply["status"],
        verified=verified,
        elapsed_s=round(ended - started, 3),
        answer_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        ended=ended,
    )


class Infrastructure(RuntimeError):
    """Operator-visible incident, never forwarded as tool feedback."""


class Request:
    """One durable generation identity. Only a confirmed rejection releases it."""

    def __init__(self, turn, state):
        self.index = state.get("retry_index", 0)
        self.label = f"call-{self.index}"
        self.folder = turn / self.label
        self.pending = (self.folder / "intent.json").exists()
        if "poll_handle_sha256" in state:
            handle = self.folder / "background.json"
            if (
                not self.pending
                or not handle.is_file()
                or digest(read(handle)) != state["poll_handle_sha256"]
            ):
                raise Infrastructure("changed_provider_handle")

    def send(self, transport, state, history, *, summary):
        try:
            reply, meta = transport(
                state["id"],
                state["turns"] + 1,
                self.folder,
                state["model"],
                history,
                deadline=state["start"] + state["excluded_s"] + RULES["time_s"],
                tools=[] if summary else TOOLS,
                limit=RULES["compaction"]["summary_tokens"]
                if summary
                else RULES["generation_limit"],
            )
        except Interrupted as exc:
            issue = exc.issue
            if issue["disposition"] == "poll":
                state["poll_handle_sha256"] = issue["handle_sha256"]
            elif issue["disposition"] == "rejected":
                state["retry_index"] = self.index + 1
            raise
        state.pop("poll_handle_sha256", None)
        state["retry_index"] = state["retry_count"] = 0
        return self.label, reply, meta
