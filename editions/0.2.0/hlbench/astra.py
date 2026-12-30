"""Single paid Responses request with durable background retrieval.

The caller owns spending reservations. The opaque response handle stays with
the trusted operator. Re-reading an existing response never creates a new one.
"""

import json
import re
import time
from urllib import request, error

from .api import BASE_URL, MODEL, price as historical_price

EFFORT = "max"


class ProviderError(Exception):
    def __init__(self, code, http=None, retryable=False, unbilled=False):
        self.code, self.http = code, http
        self.retryable, self.unbilled = retryable, unbilled
        super().__init__(code)


def price(usage):
    return historical_price(
        dict(
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            input_tokens_details={
                k: usage[k] for k in ("cached_tokens", "cache_write_tokens") if k in usage
            },
        )
    )


def payload(history, tools, limit, *, model=MODEL, effort=EFFORT):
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
        store=True,
        input=items,
        max_output_tokens=limit,
        tools=tools,
        parallel_tool_calls=False,
    )
    if len(history) > 1:
        previous = history[-2]["raw"]["id"]
        if not re.fullmatch(r"resp_[A-Za-z0-9_-]+", previous):
            raise ValueError("Invalid parent response")
        body["previous_response_id"] = previous
    return body


def fetch(key, body=None, rid=None):
    if rid and not re.fullmatch(r"resp_[A-Za-z0-9_-]+", rid):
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
            return json.load(r)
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
    except (OSError, ValueError, EOFError) as ex:
        raise ProviderError(type(ex).__name__, retryable=bool(rid)) from None


def parse(result):
    u = result.get("usage")
    if not u:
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
        cache_write_tokens=details.get("cache_write_tokens", u["input_tokens"] - cached),
        reasoning_tokens=(u.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
    )
    status = result.get("status", "failed")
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
        raw={"id": result["id"], "tier": result.get("service_tier")},
        calls=calls,
        text="".join(parts),
    )


def generate(key, history, tools, limit, save, resume=None, *, model=MODEL, effort=EFFORT):
    if resume:
        rid = resume["id"]
        result = None
    else:
        result = fetch(key, payload(history, tools, limit, model=model, effort=effort))
        rid = result["id"]
        save({"id": rid})
    delay = 1.0
    end = time.monotonic() + 900
    while not result or result["status"] in ("queued", "in_progress"):
        if time.monotonic() > end:
            raise ProviderError("poll_timeout", retryable=True)
        if result:
            time.sleep(delay)
            delay = min(5.0, delay * 1.35)
        result = fetch(key, rid=rid)
    return parse(result)
