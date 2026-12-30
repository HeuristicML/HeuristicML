"""Exactly one funded generation at a time. Keep private handles on the controller."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

from . import astra, chat
from .protocol import TOOLS, context_size
from .providers import PROVIDERS


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    """Never sort provider history. Some continuations bind exact prior blocks."""
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(
            json.dumps(obj, allow_nan=False, ensure_ascii=True, separators=(",", ":")).encode()
            + b"\n"
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def estimate(provider, history, tools, limit):
    # Budget all new bytes plus framing at uncached or cache-creation rates.
    # Prior metered tokens include reasoning. No hosted or non-text tools.
    previous = context_size(history[-2]) if len(history) > 1 else 0
    added = len(json.dumps([history[-1], tools], ensure_ascii=True).encode())
    u = {"input_tokens": min(1_048_576, previous + added + 16_384), "output_tokens": limit}
    return provider.price(u)


def verified(model, reply):
    expected = PROVIDERS[model]
    name = reply.get("model", "") or ""
    suffix = r"(?:-\d{4}-?\d\d-?\d\d)?"
    raw = reply["raw"]
    tier_ok = (
        raw.get("tier") == "default"
        if getattr(expected, "client", expected) is astra
        else (raw.get("service_tier") in (None, "standard") or
              getattr(expected, "client", None) is chat and raw.get("service_tier") == "default")
        and raw.get("inference_geo") in (None, "global")
        and raw.get("speed") in (None, "standard")
    )
    return bool(
        re.fullmatch(re.escape(expected.MODEL) + suffix, name)
        and reply.get("effort") == expected.EFFORT
        and tier_ok
    )


class Interrupted(Exception):
    def __init__(self, issue):
        self.issue = issue
        super().__init__(issue["code"])


class TimeExpired(Exception):
    pass


def funded_once(
    book, account, trial, step, folder, model, history, *, limit=65536, tools=TOOLS, deadline=None
):
    """Never repeat a POST on resumption. A new paid retry needs a fresh folder."""
    provider = PROVIDERS[model]
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    intent, handle, output, incident = [
        folder / k for k in ("intent.json", "background.json", "answer.json", "issue.json")
    ]
    if incident.exists():
        raise Interrupted(read(incident))
    initial = not intent.exists()
    if initial:
        usd = estimate(provider, history, tools, limit)
        txn = uuid.uuid4().hex
        spec = dict(
            txn=txn,
            step=step,
            account=account.name,
            model=model,
            trial=trial,
            limit=limit,
            reserved_usd=usd,
            started=time.time(),
        )
        # Record the intent first. A lost process between the two operations is
        # safe to restart only if no reservation exists in the book.
        write(intent, spec)
    else:
        spec = read(intent)
        txn = spec["txn"]
        if [spec[k] for k in ("step", "account", "model", "trial", "limit")] != [
            step,
            account.name,
            model,
            trial,
            limit,
        ]:
            raise RuntimeError("Attempt identity changed during recovery")
        entry = next((r for r in book.rows(trial) if r["txn"] == txn), None)
        if entry and entry["outcome"] == "rejected":
            raise Interrupted(json.loads(entry["details"]))
        if entry and entry["outcome"] == "deadline":
            raise TimeExpired
        initial = entry is None
    if initial:
        if deadline is not None and time.time() >= deadline:
            raise TimeExpired
        # An earlier reservation may have been refused under pool pressure.
        spec["started"] = time.time()
        write(intent, spec)
        book.reserve(account, trial, step, spec["reserved_usd"], txn=txn)
        if deadline is not None and time.time() >= deadline:
            book.settle(txn, 0, "deadline", {})
            raise TimeExpired
    if output.exists():
        response = read(output)
    else:
        resume = read(handle) if handle.exists() else None
        if not initial and not resume:
            issue = dict(
                code="unknown_post",
                unbilled=False,
                http=None,
                retryable=False,
                started=spec["started"],
                ended=time.time(),
                txn=txn,
            )
            book.settle(txn, None, "hold", issue)
            write(incident, issue)
            raise Interrupted(issue)
        try:
            reply = provider.generate(
                account.key, history, tools, limit, lambda obj: write(handle, obj), resume=resume
            )
        except Exception as exc:
            end = time.time()
            retryable = bool(getattr(exc, "retryable", False))
            unbilled = bool(getattr(exc, "unbilled", False)) and not handle.exists()
            code = str(getattr(exc, "code", type(exc).__name__))
            if not re.fullmatch(r"[\w.-]{1,80}", code):
                code = "provider_error"
            issue = dict(
                code=code,
                http=getattr(exc, "http", None),
                unbilled=unbilled,
                retryable=retryable,
                started=spec["started"],
                ended=end,
                txn=txn,
                recoverable=handle.exists() and retryable and not getattr(exc, "terminal", False),
            )
            book.settle(txn, 0 if unbilled else None, "rejected" if unbilled else "hold", issue)
            if not issue["recoverable"]:
                write(incident, issue)
            raise Interrupted(issue) from None
        response = dict(reply=reply, ended=time.time())
        write(output, response)
    reply = response["reply"]
    try:
        price = provider.price(reply["usage"])
    except (ValueError, TypeError, KeyError, OverflowError, OSError):
        book.settle(txn, None, "review", {"code": "inconsistent_usage"})
        raise RuntimeError("Inconsistent usage. No actions executed.") from None
    meta = dict(
        model=reply.get("model"),
        effort=reply.get("effort"),
        usage=reply["usage"],
        status=reply.get("status"),
        verified=verified(model, reply),
        elapsed_s=round(response["ended"] - spec["started"], 3),
        answer_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
    )
    if hasattr(provider, "native_nanos"):
        meta.update(currency=provider.currency, cost_nanos=provider.native_nanos(reply["usage"]))
    if not meta["verified"] or reply["usage"]["output_tokens"] > limit:
        book.settle(txn, None, "review", meta)
        raise RuntimeError(
            "Model identity, effort, tier or generation cap mismatch. No actions executed."
        )
    book.settle(txn, price, reply["status"], meta)
    return reply, dict(**meta, usd=price, txn=txn, ended=response["ended"])
