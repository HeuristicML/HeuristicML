"""Single Responses request with durable background retrieval.

The opaque response handle stays with the trusted operator. Re-reading an existing response never creates a new one.
"""

import json
import re
import time
from http.client import HTTPException
from urllib import error, request

from .api import unmetered_refusal
from .compaction import OVERFLOW_CODES
from .completion import PENDING_INTERVAL_S, created

BASE_URL = "https://api.openai.com/v1/responses"


class ProviderError(Exception):
    def __init__(self, code, http=None, retryable=False, rejected=False):
        self.code, self.http = code, http
        self.retryable, self.rejected = retryable, rejected
        super().__init__(code)


def payload(history, tools, limit, *, model, effort):
    new = history[-1]
    if new["role"] == "tool":
        items = [
            {"type": "function_call_output", "call_id": r["id"], "output": r["output"]}
            for r in new["results"]
        ]
    elif new["role"] == "user":
        items = new["text"]
    else:
        raise ValueError("A generation needs input")
    body = dict(
        model=model,
        reasoning={"effort": effort},
        service_tier="default",
        background=True,
        stream=True,
        store=True,
        input=items,
        max_output_tokens=limit,
        tools=tools,
        parallel_tool_calls=False,
    )
    if len(history) > 1:
        previous = history[-2]["raw"]["id"]
        if not _valid_id(previous):
            raise ValueError("Invalid parent response")
        body["previous_response_id"] = previous
    return body


def _valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"resp_[A-Za-z0-9_-]+", value)


def fetch(key, body=None, rid=None, *, save=None):
    if body is None and not _valid_id(rid):
        raise ValueError("Invalid background identifier")
    url = BASE_URL + ("/" + rid if rid else "")
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = request.Request(
        url,
        data=data,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=120) as r:
            return json.load(r) if rid else created(r, "response", save, _valid_id)
    except error.HTTPError as ex:
        try:
            details = json.load(ex)["error"]
            code = details.get("code") or details.get("type")
            if not isinstance(code, str) or not re.fullmatch("[A-Za-z0-9_.-]{1,64}", code):
                code = "http"
        except Exception:
            code = "http"
        raise ProviderError(
            code,
            ex.code,
            ex.code in (408, 409, 429) or ex.code >= 500,
            not rid and ex.code in (400, 401, 403, 404, 422, 429),
        ) from None
    except (OSError, HTTPException, ValueError, EOFError) as ex:
        raise ProviderError(type(ex).__name__, retryable=bool(rid)) from None


def parse(result):
    u = result.get("usage")
    if not u:
        if result.get("status") == "completed" and any(
            part.get("type") == "refusal"
            for item in result.get("output", []) if item.get("type") == "message"
            for part in item.get("content", [])
        ):
            return unmetered_refusal(
                result.get("model"), (result.get("reasoning") or {}).get("effort"),
                id=result["id"], tier=result.get("service_tier"), stop_reason="refusal",
            )
        err = (result.get("error") or {}).get("code") or "unmetered"
        failure = ProviderError(
            err if re.fullmatch("[a-z_]{1,64}", err) else "unmetered",
            retryable=err in ("server_error", "rate_limit_exceeded", "unmetered"),
        )
        failure.terminal = True
        raise failure
    details = u.get("input_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    usage = dict(
        input_tokens=u["input_tokens"],
        output_tokens=u["output_tokens"],
        cached_tokens=cached,
        reasoning_tokens=(u.get("output_tokens_details") or {}).get("reasoning_tokens"),
    )
    if "cache_write_tokens" in details:
        usage["cache_write_tokens"] = details["cache_write_tokens"]
    status = result.get("status", "failed")
    code = (result.get("error") or {}).get("code") or (result.get("incomplete_details") or {}).get("reason")
    calls, parts = [], []
    for item in result.get("output", []):
        if item.get("type") == "function_call":
            try:
                arguments = json.loads(item["arguments"])
            except (ValueError, TypeError, KeyError):
                arguments = None
            calls.append(
                dict(id=item.get("call_id", ""), name=item.get("name", ""), arguments=arguments)
            )
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "refusal":
                    status = "refused"
                elif part.get("type") == "output_text":
                    parts.append(part.get("text", ""))
    if result.get("service_tier") != "default":
        status = "failed"
    return dict(
        role="assistant",
        model=result.get("model"),
        effort=(result.get("reasoning") or {}).get("effort"),
        status=status,
        usage=usage,
        raw={"id": result["id"], "tier": result.get("service_tier"),
             "error_code": code if isinstance(code, str) and code in OVERFLOW_CODES else None},
        calls=calls,
        text="".join(parts),
    )


def generate(key, history, tools, limit, save, resume=None, *, model, effort):
    if resume is not None:
        rid = resume["id"]
    else:
        result = fetch(key, payload(history, tools, limit, model=model, effort=effort), save=save)
        rid = result["id"]
        if result["status"] not in ("queued", "in_progress"):
            return parse(result)
    # Recovery and non-streaming responses only. The first GET is immediate.
    end = time.monotonic() + 900
    while time.monotonic() < end:
        result = fetch(key, rid=rid)
        if result.get("id") != rid:
            raise ProviderError("poll_id_mismatch")
        if result["status"] not in ("queued", "in_progress"):
            return parse(result)
        time.sleep(PENDING_INTERVAL_S)
    raise ProviderError("poll_timeout", retryable=True)
