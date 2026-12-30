"""Gemini Carbon adapter for ML Classics v0.1, Google Interactions API v1.

Background execution permits a single 65,536-token hop on Carbon. The foreground
non-streaming API would stop after 32,768. Stored interaction IDs preserve opaque
thought signatures on Google's servers, including across local restarts.
https://aistudio.google.com/docs/long-decode
https://aistudio.google.com/docs/thinking#stateful-mode-recommended
"""

from http.client import HTTPException
import json
import time
from urllib import error, parse, request


MODEL = "gemini-4-carbon"
EFFORT = "high"
BASE = "https://generativelanguage.googleapis.com/v1/interactions"
CONTEXT = 1_048_576
MAX_OUTPUT = 65_536
POLL_SECONDS = 3600
POLL_RETRIES = 5


class CarbonError(RuntimeError):
    """Only controlled codes leave the transport. Provider messages can echo input."""

    def __init__(self, code, *, http=None, retryable=False, unbilled=False):
        self.code = code
        self.http = http
        self.retryable = retryable
        self.unbilled = unbilled
        super().__init__(f"Carbon {code}")


def _counts(*values):
    return all(type(v) is int and v >= 0 for v in values)


def price(usage):
    """USD at December 2026 Standard prices. Recheck cache writes on 2027-01-12.

    https://aistudio.google.com/docs/pricing#gemini-4-carbon
    The campaign uses implicit caching. Reasoning is included in output_tokens.
    """
    n, out = usage["input_tokens"], usage["output_tokens"]
    cached = usage.get("cached_tokens", 0)
    writes = usage.get("cache_write_tokens", 0)
    thoughts = usage.get("reasoning_tokens", 0)
    if not _counts(n, out, cached, writes, thoughts) or cached + writes > n or thoughts > out:
        raise ValueError("Invalid Carbon usage")
    return (40 * (n - cached) + 2 * cached + 200 * out) / 10_000_000


def _usage(data):
    if not isinstance(data, dict) or "total_input_tokens" not in data:
        raise CarbonError("missing_usage")
    n = data["total_input_tokens"]
    cached = data.get("total_cached_tokens", 0)
    thoughts = data.get("total_thought_tokens", 0)
    visible = data.get("total_output_tokens", 0)
    tool_input = data.get("total_tool_use_tokens", 0)
    initial = data.get("initial_input_tokens", n)
    if not _counts(n, cached, thoughts, visible, tool_input, initial) or cached > n or initial > n:
        raise CarbonError("invalid_usage")
    # Protobuf JSON may omit a zero count (e.g. a thought-only truncation).
    total = data.get("total_tokens", n + tool_input + visible + thoughts)
    if not _counts(total) or total != n + tool_input + visible + thoughts:
        raise CarbonError("inconsistent_usage")
    if not any(k in data for k in ("total_tokens", "total_thought_tokens", "total_output_tokens")):
        raise CarbonError("missing_output_usage")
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


def _body(history, tools, limit, *, model=MODEL, effort=EFFORT):
    if type(limit) is not int or not 1 <= limit <= MAX_OUTPUT:
        raise CarbonError("invalid_limit", unbilled=True)
    if not history or history[0]["role"] != "user" or len(history) % 2 == 0:
        raise CarbonError("invalid_history", unbilled=True)
    body = dict(
        model=model,
        background=True,
        store=True,
        service_tier="standard",
        generation_config=dict(max_output_tokens=limit, thinking_level=effort),
    )
    if tools:
        if any(t["type"] != "function" for t in tools):
            raise CarbonError("invalid_tools", unbilled=True)
        body["tools"] = [
            {k: t[k] for k in ("type", "name", "description", "parameters")} for t in tools
        ]
    if len(history) > 1:
        assistant = history[-2]
        previous = assistant["raw"]["id"]
        if assistant["role"] != "assistant" or not _valid_id(previous):
            raise CarbonError("invalid_parent", unbilled=True)
        body["previous_interaction_id"] = previous
    last = history[-1]
    if last["role"] == "user":
        body["input"] = last["text"]
    elif last["role"] == "tool" and len(history) > 1:
        results = last["results"]
        if not results or [(r["id"], r["name"]) for r in results] != [
            (c["id"], c["name"]) for c in assistant["calls"]
        ]:
            raise CarbonError("unmatched_results", unbilled=True)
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
        raise CarbonError("invalid_history", unbilled=True)
    return json.dumps(body, ensure_ascii=False, allow_nan=False).encode()


def _request(key, *, payload=None, interaction_id=None):
    poll = interaction_id is not None
    url = BASE + "/" + parse.quote(interaction_id, safe="") if poll else BASE
    req = request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    req.add_unredirected_header("x-goog-api-key", key)
    try:
        with request.urlopen(req, timeout=60) as response:
            data = json.load(response)
        if not isinstance(data, dict):
            raise ValueError
        return data
    except error.HTTPError as exc:
        status = exc.code
        code = f"http_{status}"
        if status == 429 and not poll:
            try:
                if b"limit: 0 input tokens per minute on Free Tier" in exc.read(16384):
                    code = "no_paid_quota"
            except (OSError, HTTPException):
                pass
        exc.close()
        # A failed poll says nothing about whether the original POST was billed.
        rejected = not poll and status in (400, 401, 403, 404, 422, 429)
        transient = (status == 429 and code != "no_paid_quota") or (
            poll and (status in (404, 408) or status >= 500)
        )
        raise CarbonError(code, http=status, retryable=transient, unbilled=rejected) from None
    except (OSError, HTTPException, ValueError, RecursionError):
        raise CarbonError("poll_transport" if poll else "uncertain_post", retryable=poll) from None


def _poll(key, interaction_id):
    # Only GETs may be retried here. Reposting would create a second paid turn.
    deadline = time.monotonic() + POLL_SECONDS
    failures = 0
    while time.monotonic() < deadline:
        try:
            data = _request(key, interaction_id=interaction_id)
        except CarbonError as exc:
            if not exc.retryable or failures == POLL_RETRIES:
                raise
            failures += 1
            time.sleep(min(30, 2**failures))
            continue
        failures = 0
        if data.get("id") != interaction_id:
            raise CarbonError("poll_id_mismatch")
        if data.get("status") not in ("queued", "in_progress"):
            return data
        time.sleep(2)
    raise CarbonError("poll_timeout", retryable=True)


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


def _result(data, limit, *, effort=EFFORT):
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
    if not data.get("usage") and status == "failed":
        code = codes[0] if codes else "background_failed"
        failure = CarbonError(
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
        or usage["context_tokens"] > CONTEXT
    ):
        return result
    if any(c in ("SAFETY", "PROHIBITED_CONTENT") for c in codes):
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


def generate(key, history, tools, limit, save, resume=None, *, model=MODEL, effort=EFFORT):
    """Create at most one generation, or retrieve an already paid interaction.

    The caller reserves before entry, verifies model and effort, enforces the
    single-tool policy and settles every receipt, including failed generations.
    """
    if not isinstance(key, str) or not key or not key.isascii() or not key.isprintable():
        raise CarbonError("invalid_key", unbilled=resume is None)
    if resume is None:
        try:
            payload = _body(history, tools, limit, model=model, effort=effort)
        except (KeyError, TypeError, ValueError, RecursionError):
            raise CarbonError("invalid_request", unbilled=True) from None
        data = _request(key, payload=payload)
        ident = data.get("id")
        if _valid_id(ident):
            save({"id": ident})
        if data.get("status") not in ("queued", "in_progress"):
            return _result(data, limit, effort=effort)
    else:
        ident = resume.get("id") if isinstance(resume, dict) else None
    if not _valid_id(ident):
        raise CarbonError("missing_interaction_id")
    return _result(_poll(key, ident), limit, effort=effort)
