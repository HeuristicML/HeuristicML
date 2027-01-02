"""Chat Completions adapters. Only normalized actions leave the private controller."""

import http.client
import json

from .api import unmetered_refusal
from .compaction import overflow_rejection

# Fixed official endpoints. A roster file cannot redirect a provider key.
ENDPOINTS = {
    "DeepSeek": ("api.deepseek.com", "/chat/completions"),
    "MiniMax": ("api.minimax.io", "/v1/chat/completions"),
    "Alibaba": ("cn-beijing.maas.qianwenaiapi.com", "/compatible-mode/v1/chat/completions"),
}


class ChatError(RuntimeError):
    def __init__(self, code, http=None):
        super().__init__(code)
        self.code = code
        self.http = http
        self.rejected = http in (400, 401, 402, 403, 404, 413, 422, 429)
        self.retryable = http == 429


def payload(history, tools, limit, *, lab, model, effort):
    if lab not in ENDPOINTS or type(limit) is not int or not 1 <= limit <= 65536:
        raise ValueError("Unknown endpoint or output budget")
    messages = []
    for item in history:
        if item["role"] == "user":
            messages.append(dict(role="user", content=item["text"]))
        elif item["role"] == "assistant":
            # Preserve tool IDs and provider continuation fields verbatim.
            messages.append(item["raw"]["message"])
        elif item["role"] == "tool":
            for r in item["results"]:
                messages.append(dict(role="tool", tool_call_id=r["id"], content=r["output"]))
        else:
            raise ValueError("Unknown role")
    body = dict(model=model, messages=messages, reasoning_effort=effort, stream=False)
    body["max_tokens" if lab == "DeepSeek" else "max_completion_tokens"] = limit
    if lab == "Alibaba":
        # Qwen calls the automatic end-of-input breakpoint "implicit".
        body["prompt_cache_options"] = {"mode": "implicit", "ttl": "5m"}
        body.update(enable_thinking=True, preserve_thinking=True)
        if any(m.get("encrypted_content") for m in messages):
            body["thinking_display"] = "summarized"
    if tools:
        body["tools"] = [
            dict(type="function", function={k: tool[k] for k in ("name", "description", "parameters")})
            for tool in tools
        ]
        if lab != "DeepSeek":
            body["parallel_tool_calls"] = False
    return body


def _cache_usage(native):
    detail = native.get("prompt_tokens_details") or {}
    if not isinstance(detail, dict):
        raise ChatError("inconsistent_cache")
    creation = detail.get("cache_creation") or {}
    if not isinstance(creation, dict):
        raise ChatError("inconsistent_cache")
    hits = native.get("prompt_cache_hit_tokens", detail.get("cached_tokens", 0))
    short = creation.get("ephemeral_5m_input_tokens", 0)
    hour = creation.get("ephemeral_1h_input_tokens", 0)
    if any(type(x) is not int or x < 0 for x in (hits, short, hour)):
        raise ChatError("inconsistent_cache")
    # Qwen reports the same writes under two names and may also split them by TTL.
    written = detail.get("cache_write_tokens", detail.get("cache_creation_input_tokens", short + hour))
    if (
        type(written) is not int
        or written < 0
        or detail.get("cache_creation_input_tokens", written) != written
        or (creation and short + hour != written)
        or hits + written > native["prompt_tokens"]
        or detail.get("cached_tokens", hits) != hits
        or native.get("prompt_cache_miss_tokens", native["prompt_tokens"] - hits)
        != native["prompt_tokens"] - hits
    ):
        raise ChatError("inconsistent_cache")
    return hits, written, hour


def parse(response, *, effort):
    # MiniMax can signal errors inside a 200 response. Never copy status_msg
    # into the log or execute any accompanying tool calls.
    base = response.get("base_resp", {"status_code": 0})
    code = base.get("status_code") if isinstance(base, dict) else None
    filtered = code in (1026, 1027) or response.get("input_sensitive") or response.get("output_sensitive")
    issue = None
    if type(code) is not int or not 0 <= code <= 99999:
        issue = "invalid_service_status"
    elif code:
        issue = f"minimax_{code}"
    elif filtered:
        issue = "minimax_sensitive"
    native = response.get("usage")
    if native is None or native == {}:
        choices = response.get("choices") or []
        choice = choices[0] if len(choices) == 1 else {}
        if filtered or choice.get("finish_reason") in ("content_filter", "refusal"):
            return unmetered_refusal(
                response.get("model"), effort, service_tier=response.get("service_tier"),
                stop_reason=issue or choice["finish_reason"],
            )
    if not isinstance(native, dict) or any(
        type(native.get(k)) is not int or native[k] < 0 for k in ("prompt_tokens", "completion_tokens")
    ):
        raise ChatError(issue or "missing_usage")
    hits, written, hour = _cache_usage(native)
    usage = dict(
        input_tokens=native["prompt_tokens"],
        output_tokens=native["completion_tokens"],
        reasoning_tokens=(native.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        cached_tokens=hits,
        cache_write_tokens=written,
        cache_write_1h_tokens=hour,
    )
    if "created" in response:
        usage["created_utc_s"] = response["created"]
    # A malformed or partial generation still counts. Never
    # execute a prefix of an incomplete response, even if its JSON parses.
    result = dict(
        role="assistant",
        model=response.get("model"),
        effort=effort,
        status="failed",
        raw=dict(service_tier=response.get("service_tier"), effort_echoed=False),
        usage=usage,
        text="",
        calls=[],
    )
    if issue:
        result["raw"]["service_error"] = issue
        if filtered:
            result["status"] = "refused"
        return result
    try:
        (choice,) = response["choices"]
        msg = choice["message"]
        reason = choice["finish_reason"]
        if reason == "length":
            result["status"] = "incomplete"
        elif reason in ("content_filter", "refusal") or msg.get("refusal"):
            result["status"] = "refused"
        elif reason in ("stop", "tool_calls") and msg["role"] == "assistant":
            calls = []
            for c in msg.get("tool_calls") or []:
                f = c["function"]
                if c["type"] != "function" or not c["id"] or not isinstance(c["id"], str):
                    return result
                args = json.loads(f["arguments"])
                calls.append(dict(id=c["id"], name=f["name"], arguments=args))
            if bool(calls) != (reason == "tool_calls"):
                return result
            result["raw"]["message"] = {
                k: msg[k]
                for k in ("role", "content", "tool_calls", "reasoning_content", "encrypted_content")
                if k in msg
            }
            result.update(text=msg.get("content") or "", calls=calls, status="completed")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        pass
    return result


def generate(key, history, tools, limit, *, lab, model, effort):
    host, path = ENDPOINTS[lab]
    body = payload(history, tools, limit, lab=lab, model=model, effort=effort)
    conn = http.client.HTTPSConnection(host, timeout=1200)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(body, allow_nan=False).encode(),
            {
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        with conn.getresponse() as r:
            if r.status != 200:
                if r.status in (400,413,422) and overflow_rejection(r):
                    raise ChatError("context_overflow", r.status)
                raise ChatError("http", r.status)
            return parse(json.load(r), effort=effort)
    except (OSError, http.client.HTTPException):
        # No resumable request handle. A disconnect does not imply rejection.
        raise ChatError("uncertain_post") from None
    finally:
        conn.close()
