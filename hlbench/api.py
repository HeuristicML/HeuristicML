"""Responses client with pre-payment reservations shared by all concurrent runs."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import time
from urllib import request, error
from uuid import uuid4

MODEL = "gpt-6.3-astra"
LIMIT = 200.0
BASE_URL = "https://api.openai.com/v1/responses"

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def dump(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)

def read_key(path=None):
    if path:
        p = Path(path)
        if p.stat().st_mode & 0o077:
            raise ValueError("Use chmod 600 for key file")
        return next(line.split("=", 1)[1].strip() for line in p.read_text().splitlines()
                    if line.startswith("OPENAI_API_KEY="))
    return os.environ["OPENAI_API_KEY"]

def price(usage):
    """Return USD, conservatively pricing missing cache writes as all non-reads."""
    n, out = usage["input_tokens"], usage["output_tokens"]
    details = usage.get("input_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    write = details.get("cache_write_tokens", n - cached)
    if not 0 <= write <= n - cached <= n or out < 0:
        raise ValueError("Invalid usage breakdown")
    rate = 2 if n > 272_000 else 1
    return round(((8 * (n - cached - write) + 0.4 * cached + 10 * write) * rate
                 + out * (60 if rate == 2 else 40)) / 1e6, 7)

def verified(r):
    return (re.fullmatch(r"gpt-6\.3-astra(?:-\d{4}-\d\d-\d\d)?", r.get("model", "")) is not None
            and (r.get("reasoning") or {}).get("effort") == "max"
            and r.get("service_tier") == "default")

def totals(records, attempt=None):
    booked = {}
    for r in records:
        if attempt is None or r["attempt"] == attempt:
            booked[r["txn"]] = r
    return {event: round(sum(r["usd"] for r in booked.values() if r["event"] == event), 7)
            for event in ("charge", "reserve")}

class Ledger:
    def __init__(self, directory):
        self.path = Path(directory) / "ledger.jsonl"
        self.path.parent.mkdir(exist_ok=True, parents=True)

    @contextmanager
    def lock(self):
        with self.path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            records = [json.loads(line) for line in f]
            def append(record):
                f.write(json.dumps(dict(record, utc=now()), separators=(",", ":")) + "\n")
                f.flush()
                os.fsync(f.fileno())
            yield records, append

    def balance(self, attempt=None):
        with self.lock() as (records, _):
            return totals(records, attempt)

    def reserve(self, attempt, usd, cap):
        with self.lock() as (records, append):
            if not (0 < usd <= cap <= LIMIT and
                    sum(totals(records).values()) + usd <= LIMIT and
                    sum(totals(records, attempt).values()) + usd <= cap):
                raise RuntimeError("Insufficient unreserved budget")
            txn = dict(attempt=attempt, txn=uuid4().hex)
            append(dict(txn, event="reserve", usd=usd))
            return txn

    def settle(self, txn, **kwargs):
        with self.lock() as (_, append):
            append(dict(txn, **kwargs))

def respond(key, ledger, attempt, cap, items, *, previous=None, history=0, tools=None, max_tokens=12000, background=False):
    body = dict(model=MODEL, reasoning={"effort": "max"}, service_tier="default",
                input=items, max_output_tokens=max_tokens, store=True)
    if background:
        body["background"] = True
    if previous:
        body["previous_response_id"] = previous
    if tools:
        body.update(tools=tools, parallel_tool_calls=False)
    payload = json.dumps(body, ensure_ascii=False).encode()
    # A byte per token for new text, measured total prior context, extra framing allowance.
    # Only text and our own local functions. No hosted tools or billable modalities.
    n = min(history + len(payload) + 16384, 922000)
    reserve = price(dict(input_tokens=n, output_tokens=max_tokens))
    req = request.Request(BASE_URL, data=payload, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    txn = ledger.reserve(attempt, reserve, cap)
    start = time.monotonic()
    try:
        with request.urlopen(req, timeout=1800) as response:
            r = json.load(response)
            rid = response.headers.get("x-request-id")
    except error.HTTPError as e:
        try:
            d = json.loads(e.read())["error"]
            label = (d.get("type"), d.get("param"), d.get("code"))
        except Exception:
            label = None
        if e.code in (400, 401, 403, 404, 422, 429):
            ledger.settle(txn, event="reject", usd=0, http=e.code, reason=label)
        raise RuntimeError(f"Responses HTTP {e.code} {label}") from None
    if background:
        # Poll by ID. Retrying retrieval never creates a second paid request.
        ledger.settle(txn,event="reserve",usd=reserve,response_id=r["id"],request_id=rid)
        print(now(), "background", r["id"], flush=True)
        r = retrieve(key, r["id"], r)
    if r.get("usage") is None:
        raise RuntimeError(f"Responses {r.get('status')} without billing receipt: {r.get('error')}")
    # Ambiguous failures retain their reservation. No automatic paid retries.
    usd = price(r["usage"])
    record = {k:r.get(k) for k in ("id", "model", "reasoning", "service_tier", "status", "usage", "incomplete_details")}
    record.update(request_id=rid, elapsed_s=round(time.monotonic()-start, 2), verified=verified(r),
                  previous=previous, max_output_tokens=max_tokens)
    ledger.settle(txn, event="charge", usd=usd, **record)
    print(attempt, r["status"], "USD", usd, ledger.balance(attempt), flush=True)
    if not verified(r) or usd > reserve or r["status"] not in ("completed","incomplete"):
        raise RuntimeError("Unexpected model, effort, tier or price. Check ledger.")
    return r


def retrieve(key, response_id, initial=None):
    if not re.fullmatch(r"resp_[A-Za-z0-9_-]+",response_id):
        raise ValueError("Invalid response id")
    req=request.Request(BASE_URL+"/"+response_id,headers={"Authorization":"Bearer "+key})
    r=initial
    errors=0
    while not r or r["status"] in ("queued","in_progress"):
        if r:
            time.sleep(4)
        try:
            with request.urlopen(req,timeout=90) as f:
                r=json.load(f)
            errors=0
        except (error.URLError,TimeoutError) as exc:
            errors+=1
            if errors>6 or (isinstance(exc,error.HTTPError) and exc.code in (401,403,404)):
                raise
            time.sleep(min(30,2**errors))
    return r
