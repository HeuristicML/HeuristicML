"""Google Interactions. Stored interactions preserve thought signatures across restarts."""

import json
import time
from http.client import HTTPException
from urllib import error, parse, request

from .api import unmetered_refusal
from .compaction import overflow_rejection
from .completion import PENDING_INTERVAL_S, created

BASE = "https://generativelanguage.googleapis.com/v1/interactions"
MAX_OUTPUT = 65_536
POLL_SECONDS = 3600
POLL_RETRIES = 5


class InteractionError(RuntimeError):
    """Only controlled codes leave the transport. Provider messages can echo input."""

    def __init__(self, code, *, http=None, retryable=False, rejected=False):
        self.code = code
        self.http = http
        self.retryable = retryable
        self.rejected = rejected
        super().__init__(code)


def _counts(*values):
    return all(type(v) is int and v >= 0 for v in values)


def _usage(data):
    if not isinstance(data, dict) or "total_input_tokens" not in data:
        raise InteractionError("missing_usage")
    n = data["total_input_tokens"]
    cached = data.get("total_cached_tokens", 0)
    thoughts = data.get("total_thought_tokens", 0)
    visible = data.get("total_output_tokens", 0)
    tool_input = data.get("total_tool_use_tokens", 0)
    initial = data.get("initial_input_tokens", n)
    if not _counts(n, cached, thoughts, visible, tool_input, initial) or cached > n or initial > n:
        raise InteractionError("invalid_usage")
    # Protobuf JSON may omit a zero count (e.g. a thought-only truncation).
    total = data.get("total_tokens", n + tool_input + visible + thoughts)
    if not _counts(total) or total != n + tool_input + visible + thoughts:
        raise InteractionError("inconsistent_usage")
    if not any(k in data for k in ("total_tokens", "total_thought_tokens", "total_output_tokens")):
        raise InteractionError("missing_output_usage")
    return dict(
        input_tokens=n + tool_input,
        cached_tokens=cached,
        cache_write_tokens=0,
        output_tokens=visible + thoughts,
        reasoning_tokens=thoughts,
        context_tokens=(initial or n) + tool_input + visible + thoughts,
    )


def _valid_id(value):
    return isinstance(value, str) and bool(value) and value not in (".", "..")


def _body(history, tools, limit, *, model, effort):
    if type(limit) is not int or not 1 <= limit <= MAX_OUTPUT:
        raise InteractionError("invalid_limit", rejected=True)
    if not history or history[0]["role"] != "user" or len(history) % 2 == 0:
        raise InteractionError("invalid_history", rejected=True)
    body = dict(
        model=model,
        background=True,
        stream=True,
        store=True,
        service_tier="standard",
        generation_config=dict(max_output_tokens=limit, thinking_level=effort),
    )
    if tools:
        if any(t["type"] != "function" for t in tools):
            raise InteractionError("invalid_tools", rejected=True)
        body["tools"] = [
            {k: t[k] for k in ("type", "name", "description", "parameters")} for t in tools
        ]
    if len(history) > 1:
        assistant = history[-2]
        previous = assistant["raw"]["id"]
        if assistant["role"] != "assistant" or not _valid_id(previous):
            raise InteractionError("invalid_parent", rejected=True)
        body["previous_interaction_id"] = previous
    last = history[-1]
    if last["role"] == "user":
        body["input"] = last["text"]
    elif last["role"] == "tool" and len(history) > 1:
        results = last["results"]
        if not results or [(r["id"], r["name"]) for r in results] != [
            (c["id"], c["name"]) for c in assistant["calls"]
        ]:
            raise InteractionError("unmatched_results", rejected=True)
        # https://aistudio.google.com/docs/function-calling#step-4
        body["input"] = [
            dict(
                type="function_result",
                call_id=r["id"],
                name=r["name"],
                result=[dict(type="text", text=r["output"])],
            )
            for r in results
        ]
    else:
        raise InteractionError("invalid_history", rejected=True)
    return json.dumps(body, ensure_ascii=False, allow_nan=False).encode()


def _request(key, *, payload=None, interaction_id=None, save=None):
    poll = interaction_id is not None
    url = BASE + "/" + parse.quote(interaction_id, safe="") if poll else BASE
    req = request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    req.add_unredirected_header("x-goog-api-key", key)
    try:
        with request.urlopen(req, timeout=60) as response:
            data = json.load(response) if poll else created(response, "interaction", save, _valid_id)
        if not isinstance(data, dict):
            raise ValueError
        return data
    except error.HTTPError as exc:
        status = exc.code
        code = f"http_{status}"
        if not poll and status in (400, 422) and overflow_rejection(exc):
            code = "context_overflow"
        if status == 429 and not poll:
            try:
                if b"limit: 0 input tokens per minute on Free Tier" in exc.read(16384):
                    code = "quota_unavailable"
            except (OSError, HTTPException):
                pass
        exc.close()
        # A failed poll says nothing about the state of the original POST.
        rejected = not poll and status in (400, 401, 403, 404, 422, 429)
        transient = (status == 429 and code != "quota_unavailable") or (
            poll and (status in (404, 408) or status >= 500)
        )
        raise InteractionError(code, http=status, retryable=transient, rejected=rejected) from None
    except (OSError, HTTPException, ValueError, RecursionError):
        raise InteractionError("poll_transport" if poll else "uncertain_post", retryable=poll) from None


def _poll(key, interaction_id):
    # Only GETs may be retried here. Reposting would create a second turn.
    deadline = time.monotonic() + POLL_SECONDS
    failures = 0
    while time.monotonic() < deadline:
        try:
            data = _request(key, interaction_id=interaction_id)
        except InteractionError as exc:
            if not exc.retryable or failures == POLL_RETRIES:
                raise
            failures += 1
            time.sleep(min(30, 2**failures))
            continue
        failures = 0
        if data.get("id") != interaction_id:
            raise InteractionError("poll_id_mismatch")
        if data.get("status") not in ("queued", "in_progress"):
            return data
        time.sleep(PENDING_INTERVAL_S)
    raise InteractionError("poll_timeout", retryable=True)


def _output(steps):
    calls, text = [], []
    for step in steps:
        kind = step["type"]
        if kind in ("user_input", "function_result"):
            # Stored GETs can include input steps. Never re-run prior tools.
            calls.clear()
            text.clear()
        elif kind == "model_output":
            for content in step["content"]:
                if content["type"] == "text":
                    text.append(content["text"])
        elif kind == "function_call":
            ident, name, args = step["id"], step["name"], step.get("arguments", {})
            if (
                not _valid_id(ident)
                or not isinstance(name, str)
                or not name
                or not isinstance(args, dict)
                or any(c["id"] == ident for c in calls)
            ):
                raise ValueError
            calls.append(dict(id=ident, name=name, arguments=args))
        elif kind != "thought":
            raise ValueError
    return calls, "".join(text)


def _citations(data):
    """Retain annotations with native byte offsets for private license review.

    https://aistudio.google.com/api-reference/interactions-api/create-interaction#Resource:Content
    Only inspect generated output and call metadata, never thought steps or
    tool arguments, input messages or execution results.
    """
    records = []

    def collect(obj, **location):
        metadata = {
            k: obj[k]
            for k in ("annotations", "citations", "citation_metadata", "citationMetadata")
            if obj.get(k)
        }
        if metadata:
            records.append({**location, **metadata})

    collect(data)
    steps = data.get("steps")
    if isinstance(steps, list):
        for i, step in enumerate(steps):
            if not isinstance(step, dict) or step.get("type") not in (
                "model_output",
                "function_call",
            ):
                continue
            collect(step, step=i)
            if step["type"] == "model_output" and isinstance(step.get("content"), list):
                for j, part in enumerate(step["content"]):
                    if isinstance(part, dict) and part.get("type") == "text":
                        collect(part, step=i, part=j)
    return records


def _result(data, limit, *, effort, context_window):
    status = data.get("status")
    errors = data.get("errors") or []
    # Preserve a bounded diagnostic without leaking prompts or vendor messages.
    known = {
        "UNAVAILABLE",
        "INTERNAL",
        "RESOURCE_EXHAUSTED",
        "DEADLINE_EXCEEDED",
        "INVALID_ARGUMENT",
        "PERMISSION_DENIED",
        "SAFETY",
        "PROHIBITED_CONTENT",
    }
    if not isinstance(errors, list):
        errors = [errors]
    codes = [
        e["code"]
        for e in errors
        if isinstance(e, dict) and isinstance(e.get("code"), str) and e["code"] in known
    ]
    refusal = any(c in ("SAFETY", "PROHIBITED_CONTENT") for c in codes)
    if not data.get("usage") and status == "failed":
        if refusal and _valid_id(data.get("id")):
            config = data.get("generation_config") or {}
            return unmetered_refusal(
                data.get("model"), config.get("thinking_level", effort),
                id=data["id"], errors=codes, service_tier=data.get("service_tier"),
            )
        code = codes[0] if codes else "background_failed"
        failure = InteractionError(
            code,
            retryable=code
            in {"UNAVAILABLE", "INTERNAL", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED"},
        )
        failure.terminal = True
        raise failure
    usage = _usage(data.get("usage"))
    config = data.get("generation_config") or {}
    if not isinstance(config, dict):
        config = {"thinking_level": ""}
    tier = data.get("service_tier", "standard")
    raw = dict(
        id=data.get("id"),
        status=status,
        service_tier=tier,
        errors=codes,
        effort_echoed="thinking_level" in config,
    )
    if citations := _citations(data):
        raw["citations"] = citations
    result = dict(
        role="assistant",
        model=data.get("model", ""),
        effort=config.get("thinking_level", effort),
        raw=raw,
        calls=[],
        text="",
        status="failed",
        usage=usage,
    )
    if (
        not _valid_id(raw["id"])
        or tier != "standard"
        or result["effort"] != effort
        or config.get("max_output_tokens", limit) != limit
        or usage["output_tokens"] > limit
        or usage["context_tokens"] > context_window
    ):
        return result
    if refusal:
        result["status"] = "refused"
    elif status == "incomplete":
        result["status"] = "incomplete"
    elif status in ("requires_action", "completed") and not errors:
        try:
            calls, text = _output(data["steps"])
        except (KeyError, TypeError, ValueError):
            return result
        if status == "requires_action" and not calls:
            return result
        result.update(status="completed", calls=calls, text=text)
    return result


def generate(key, history, tools, limit, save, resume=None, *, model, effort, context_window):
    """Issue one request or fetch its stored interaction."""
    if not isinstance(key, str) or not key or not key.isascii() or not key.isprintable():
        raise InteractionError("invalid_key", rejected=resume is None)
    if resume is None:
        try:
            payload = _body(history, tools, limit, model=model, effort=effort)
        except (KeyError, TypeError, ValueError, RecursionError):
            raise InteractionError("invalid_request", rejected=True) from None
        data = _request(key, payload=payload, save=save)
        ident = data.get("id")
        if data.get("status") not in ("queued", "in_progress"):
            return _result(data, limit, effort=effort, context_window=context_window)
    else:
        ident = resume.get("id") if isinstance(resume, dict) else None
    if not _valid_id(ident):
        raise InteractionError("missing_interaction_id")
    return _result(_poll(key, ident), limit, effort=effort, context_window=context_window)
