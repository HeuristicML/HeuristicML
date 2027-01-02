"""Provider refusals and metered token usage."""


def unmetered_refusal(model, effort, **raw):
    """A confirmed terminal event has no tool authority or invented token counts."""
    return dict(
        role="assistant",
        model=model,
        effort=effort,
        raw=raw,
        status="refused",
        text="",
        calls=[],
        usage=None,
    )


def validate_usage(usage):
    """Reject impossible token counts before any tool runs. Reasoning may be unreported."""
    if not isinstance(usage, dict):
        raise ValueError("Missing token usage")
    inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
    cached = usage.get("cached_tokens", 0)
    written = usage.get("cache_write_tokens", 0)
    hour = usage.get("cache_write_1h_tokens", 0)
    reasoning = usage.get("reasoning_tokens")
    if (
        any(type(n) is not int or n < 0 for n in (inputs, outputs, cached, written, hour))
        or cached + written > inputs
        or hour > written
        or reasoning is not None
        and (type(reasoning) is not int or not 0 <= reasoning <= outputs)
        or "context_tokens" in usage
        and (type(usage["context_tokens"]) is not int or usage["context_tokens"] < 0)
    ):
        raise ValueError("Inconsistent token usage")


def add_usage(total, usage):
    """Only report a total when every generation supplied the count."""
    keys = (
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "cache_write_tokens",
        "cache_write_1h_tokens",
    )
    return {
        k: total.get(k, 0) + usage[k]
        for k in keys
        if type(usage.get(k)) is int and (not total or k in total)
    }
