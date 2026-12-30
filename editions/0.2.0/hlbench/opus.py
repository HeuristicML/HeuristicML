"""Anthropic Messages adapter for ML Classics. One POST per reserved generation.

The caller owns the private history. Opus 5.6 binds even empty thinking blocks
to the exact preceding messages and tools. Start a new history after rollover.
https://platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6
"""

import http.client
import json

MODEL = "claude-opus-5-6"
EFFORT = "max"
MAX_OUTPUT = 65_536


class OpusError(RuntimeError):
    def __init__(self, code, *, http=None, retryable=False, unbilled=False):
        super().__init__(code)
        self.code = code
        self.http = http
        self.retryable = retryable
        self.unbilled = unbilled


def price(usage):
    """Standard global USD. Missing write count reserves all non-reads as 5m writes.

    https://platform.claude.com/docs/en/about-claude/pricing
    """
    n, out = usage["input_tokens"], usage["output_tokens"]
    read = usage.get("cached_tokens", 0)
    write = usage.get("cache_write_tokens", n - read)
    hour = usage.get("cache_write_1h_tokens", 0)
    thoughts = usage.get("reasoning_tokens")
    if (
        any(type(x) is not int or x < 0 for x in (n, out, read, write, hour))
        or read + write > n
        or hour > write
        or thoughts is not None
        and (type(thoughts) is not int or not 0 <= thoughts <= out)
    ):
        raise ValueError("Invalid Opus usage breakdown")
    # Units of 0.2 USD per million tokens avoid binary rounding before division.
    return (20 * (n - read - write) + read + 25 * write + 15 * hour + 100 * out) / 5e6


def _usage(native):
    # Anthropic reports *disjoint* uncached, write and read counts.
    write = native["cache_creation_input_tokens"]
    read = native["cache_read_input_tokens"]
    hour = (native.get("cache_creation") or {}).get("ephemeral_1h_input_tokens", 0)
    reasoning = (native.get("output_tokens_details") or {}).get("thinking_tokens")
    usage = dict(
        input_tokens=native["input_tokens"] + read + write,
        cached_tokens=read,
        cache_write_tokens=write,
        output_tokens=native["output_tokens"],
        reasoning_tokens=reasoning,
    )
    if hour:
        usage["cache_write_1h_tokens"] = hour
    price(usage)
    return usage


def _payload(history, tools, limit, *, model=MODEL, effort=EFFORT):
    if type(limit) is not int or not 1 <= limit <= MAX_OUTPUT:
        raise ValueError("Invalid generation limit")
    if not history or history[0]["role"] != "user" or len(history) % 2 == 0:
        raise ValueError("Invalid history")
    messages = []
    for index, item in enumerate(history):
        role = item["role"]
        if (role == "assistant") != bool(index % 2):
            raise ValueError("Invalid history")
        if role == "assistant":
            content = item["raw"]["content"]
            if item["status"] != "completed":
                # Truncated calls were never executed and have no tool result.
                content = [b for b in content if b["type"] != "tool_use"]
            calls = [(b["id"], b["name"]) for b in content if b["type"] == "tool_use"]
            following = history[index + 1]
            results = following["results"] if following["role"] == "tool" else []
            if calls != [(r["id"], r["name"]) for r in results]:
                raise ValueError("Unmatched tool results")
            if not content:
                continue
        elif role == "user":
            content = item["text"]
        elif role == "tool":
            role = "user"
            content = [
                dict(type="tool_result", tool_use_id=r["id"], content=r["output"])
                for r in item["results"]
            ]
        else:
            raise ValueError("Unknown history item")
        messages.append(dict(role=role, content=content))
    body = dict(
        model=model,
        max_tokens=limit,
        stream=True,
        service_tier="standard_only",
        inference_geo="global",
        thinking=dict(type="adaptive", display="omitted"),
        output_config=dict(effort=effort),
        cache_control=dict(type="ephemeral", ttl="5m"),
        messages=messages,
    )
    if model == MODEL:
        body["speed"] = "standard"
    if tools:
        body.update(
            tools=[
                dict(
                    name=t["name"],
                    description=t["description"],
                    input_schema=t["parameters"],
                    strict=t.get("strict", False),
                )
                for t in tools
            ],
            tool_choice=dict(type="auto", disable_parallel_tool_use=True),
        )
    return json.dumps(body, ensure_ascii=False, allow_nan=False).encode()


def _content(events):
    """Build complete native blocks only after collecting the billing receipt."""
    blocks = []
    block = None
    for event in events:
        kind = event["type"]
        if event["index"] != len(blocks):
            raise ValueError("Invalid block index")
        if kind == "content_block_start" and block is None:
            block = event["content_block"].copy()
            if block["type"] not in ("text", "thinking", "redacted_thinking", "tool_use"):
                raise ValueError("Unexpected block")
            fragments = []
        elif kind == "content_block_delta" and block is not None:
            delta = event["delta"]
            field = {
                "text_delta": "text",
                "thinking_delta": "thinking",
                "signature_delta": "signature",
                "input_json_delta": "partial_json",
            }[delta["type"]]
            if field == "partial_json":
                fragments.append(delta[field])
            else:
                block[field] = block.get(field, "") + delta[field]
        elif kind == "content_block_stop" and block is not None:
            if fragments and "".join(fragments).strip():
                block["input"] = json.loads("".join(fragments))
            if block["type"] == "tool_use":
                if not all(
                    isinstance(block[k], str) and block[k] for k in ("id", "name")
                ) or not isinstance(block["input"], dict):
                    raise ValueError("Malformed tool")
                json.dumps(block["input"], ensure_ascii=False, allow_nan=False).encode()
            blocks.append(block)
            block = None
        else:
            raise ValueError("Invalid block order")
    if block is not None:
        raise ValueError("Unfinished block")
    return blocks


def _stream(response, limit, *, effort=EFFORT):
    # /docs/en/build-with-claude/streaming: message_delta counts are cumulative.
    # message_start alone is provisional and cannot release a reservation.
    events, usage = [], {}
    start = {}
    reason = None
    billed = stopped = malformed = False
    try:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            try:
                event = json.loads(line[5:])
                kind = event["type"]
                if kind == "message_start":
                    if start or not isinstance(event["message"], dict):
                        malformed = True
                        continue
                    start = event["message"]
                    usage.update(start["usage"])
                elif kind in ("content_block_start", "content_block_delta", "content_block_stop"):
                    if not start or billed:
                        malformed = True
                    events.append(event)
                elif kind == "message_delta":
                    usage.update(event["usage"])
                    billed = "output_tokens" in event["usage"]
                    reason = event["delta"].get("stop_reason")
                    if not isinstance(reason, str):
                        reason = None
                elif kind == "message_stop":
                    stopped = True
                    break
                elif kind == "error":
                    break
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                malformed = True
    except (OSError, http.client.HTTPException):
        pass
    if not billed:
        raise OpusError("incomplete_stream", retryable=True)
    try:
        receipt = _usage(usage)
    except (ValueError, TypeError, KeyError, AttributeError):
        raise OpusError("invalid_usage") from None
    status = {
        "end_turn": "completed",
        "tool_use": "completed",
        "refusal": "refused",
        "max_tokens": "incomplete",
        "model_context_window_exceeded": "incomplete",
    }.get(reason, "failed")
    tier = usage.get("service_tier")
    geo = usage.get("inference_geo")
    speed = usage.get("speed")
    if (
        malformed
        or not stopped
        or not start.get("id")
        or receipt["output_tokens"] > limit
        or tier not in (None, "standard")
        or geo not in (None, "global")
        or speed not in (None, "standard")
    ):
        status = "failed"
    content, calls, text = [], [], ""
    try:
        content = _content(events)
        text = "".join(b["text"] for b in content if b["type"] == "text")
        if status == "completed":
            calls = [
                dict(id=b["id"], name=b["name"], arguments=b["input"])
                for b in content
                if b["type"] == "tool_use"
            ]
            if len(calls) != int(reason == "tool_use"):
                status = "failed"
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        if status == "completed":
            status = "failed"
    # The Messages API reports the served model. Effort is the request setting.
    return dict(
        role="assistant",
        model=start.get("model"),
        effort=effort,
        raw=dict(
            content=content,
            id=start.get("id"),
            stop_reason=reason,
            service_tier=tier,
            inference_geo=geo,
            speed=speed,
            effort_echoed=False,
        ),
        calls=calls if status == "completed" else [],
        text=text,
        status=status,
        usage=receipt,
    )


def _rejection(response):
    # https://platform.claude.com/docs/en/api/errors
    # Monthly spend caps share HTTP 429 with transient rate limits.
    status = response.status
    retry = status in (408, 409, 429) or status >= 500
    if response.getheader("x-should-retry") == "false":
        retry = False
    code = f"http_{status}"
    if status == 429:
        try:
            detail = json.loads(response.read(16_384))["error"]["details"]["error_code"]
            if detail in ("contract_spend_limit_reached", "enforced_spend_limit_reached"):
                retry = False
                code = detail
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            TypeError,
            RecursionError,
        ):
            pass
    return OpusError(
        code,
        http=status,
        retryable=retry,
        unbilled=status in (400, 401, 402, 403, 404, 413, 422, 429),
    )


def generate(key, history, tools, limit, save, resume=None, *, model=MODEL, effort=EFFORT):
    """No remote handle or paid retries. Preserve a hold on ambiguous failures."""
    try:
        payload = _payload(history, tools, limit, model=model, effort=effort)
        if not key or not key.isascii() or not key.isprintable():
            raise ValueError("Invalid key")
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise OpusError("invalid_request", unbilled=True) from None
    conn = http.client.HTTPSConnection("api.anthropic.com", timeout=120)
    try:
        conn.request(
            "POST",
            "/v1/messages",
            payload,
            {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise _rejection(response)
            return _stream(response, limit, effort=effort)
    except (OSError, http.client.HTTPException):
        raise OpusError("transport", retryable=True) from None
    finally:
        conn.close()
