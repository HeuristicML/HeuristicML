"""Local campaign accounting in integer tenths of a microdollar.

Only the trusted controller may read credentials. All controllers using a
billing pool share a single SQLite file on local disk. A missing receipt
retains its full reservation. A recovered GET settles the original reservation.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4

UNITS = 10_000_000
# CFETS midpoint, 2026-12-30. Fixed for the entire 0.2 comparison.
CNY_PER_USD_10000 = 66998


def money(usd):
    value = Decimal(str(usd))
    if not value.is_finite() or value < 0:
        raise ValueError("Invalid USD amount")
    return int((value * UNITS).to_integral_value(rounding=ROUND_CEILING))


@dataclass(frozen=True)
class Account:
    name: str
    pool: str
    limit: int
    key: str = field(repr=False)


def ceiling(amount, currency):
    value = Decimal(str(amount))
    if currency not in ("USD", "CNY") or not value.is_finite() or value < 0:
        raise ValueError("Invalid account limit")
    numerator, denominator = value.as_integer_ratio()
    if currency == "CNY":
        numerator *= 10000
        denominator *= CNY_PER_USD_10000
    return numerator * UNITS // denominator


def account(path, name, campaign=None):
    path = Path(path)
    if not re.fullmatch("[A-Z][A-Z0-9_]*", name):
        raise ValueError("Invalid account label")
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError("Private account file must be a regular mode 0600 file")
    env = {}
    for row in path.read_text().splitlines():
        pair = re.fullmatch(r"(?:export\s+)?([A-Z][A-Z0-9_]*)\s*=\s*(.*)", row.strip())
        if pair:
            env[pair[1]] = pair[2].strip().strip('"').strip("'")
    pool = env.get(name + "_POOL", name)
    if not re.fullmatch("[A-Z][A-Z0-9_]*", pool):
        raise ValueError("Invalid pool label")
    value = env.get(name + "_API_KEY", "")
    if not value:
        raise ValueError("Missing provider credentials")
    for other, token in env.items():
        if other.endswith("_API_KEY") and token == value:
            label = other[:-8]
            if env.get(label + "_POOL", label) != pool:
                raise ValueError("Shared credentials must use a single pool")
    currency = "CNY" if name in ("QWEN", "DEEPSEEK") else "USD"
    limits = []
    credit = pool + "_CREDIT_" + currency
    if credit in env:
        limits.append(ceiling(env[credit], currency))
    if campaign is not None:
        local = Path(campaign) / "funding-limits.json"
        if local.is_symlink():
            raise ValueError("Invalid campaign ceilings")
        if local.exists():
            settings = json.loads(local.read_bytes())
            rule = settings["pools"][pool]
            if rule["currency"] != currency or settings["cny_per_usd_10000"] != CNY_PER_USD_10000:
                raise ValueError("Inconsistent local pool or reporting basis")
            limits.append(ceiling(rule["available"], currency))
    if not limits:
        raise ValueError("No compatible funding ceiling")
    return Account(name, pool, min(limits), value)


class CreditLimit(Exception):
    def __init__(self, pool, transient=False):
        self.transient = transient
        super().__init__(pool)


class Book:
    """The server-side provider can impose a lower limit than the supplied credit."""

    def __init__(self, root):
        self.path = Path(root) / "funding.sqlite"
        self.path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        with self.db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS calls (
                txn TEXT PRIMARY KEY, pool TEXT NOT NULL, account TEXT NOT NULL,
                trial TEXT NOT NULL, step INTEGER NOT NULL, created REAL NOT NULL,
                ceiling INTEGER NOT NULL, reserved INTEGER NOT NULL, billed INTEGER,
                outcome TEXT, updated REAL, details TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS by_pool ON calls(pool)")
            c.execute("CREATE INDEX IF NOT EXISTS by_trial ON calls(trial)")
            c.execute("""CREATE TABLE IF NOT EXISTS pools (
                account TEXT PRIMARY KEY, pool TEXT NOT NULL)""")

    @contextmanager
    def db(self):
        c = sqlite3.connect(self.path, timeout=45)
        c.row_factory = sqlite3.Row
        try:
            c.execute("BEGIN IMMEDIATE")
            yield c
            c.commit()
        finally:
            c.close()

    def reserve(self, acct, trial, step, usd, *, txn=None):
        amount = money(usd)
        if not amount:
            raise ValueError("Empty reservation")
        txn = txn or uuid4().hex
        with self.db() as c:
            c.execute("INSERT OR IGNORE INTO pools VALUES (?,?)", (acct.name, acct.pool))
            prior = c.execute("SELECT pool FROM pools WHERE account=?", (acct.name,)).fetchone()[0]
            if prior != acct.pool:
                raise ValueError("Reconcile existing costs before changing billing pools")
            if c.execute(
                "SELECT 1 FROM calls WHERE trial=? AND billed IS NULL "
                "AND (outcome IS NULL OR outcome IN ('hold','review'))",
                (trial,),
            ).fetchone():
                raise RuntimeError("Reconcile the outstanding request before another generation")
            if c.execute(
                "SELECT 1 FROM calls WHERE pool=? AND (outcome='review' OR billed>reserved)",
                (acct.pool,),
            ).fetchone():
                raise RuntimeError("Provider identity or price requires review")
            used = c.execute(
                "SELECT COALESCE(SUM(COALESCE(billed,reserved)),0) FROM calls WHERE pool=?",
                (acct.pool,),
            ).fetchone()[0]
            if used + amount > acct.limit:
                waiting = c.execute(
                    "SELECT outcome,details FROM calls WHERE pool=? AND trial!=? AND billed IS NULL",
                    (acct.pool, trial),
                )
                pending = any(
                    r["outcome"] is None
                    or (r["details"] and json.loads(r["details"]).get("recoverable"))
                    for r in waiting
                )
                raise CreditLimit(acct.pool, transient=pending)
            c.execute(
                "INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,NULL,NULL,NULL,NULL)",
                (txn, acct.pool, acct.name, trial, step, time.time(), acct.limit, amount),
            )
        return txn

    def settle(self, txn, usd, outcome, details):
        """usd=None deliberately holds the full reservation until reconciled."""
        amount = None if usd is None else money(usd)
        raw = json.dumps(details, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self.db() as c:
            before = c.execute("SELECT * FROM calls WHERE txn=?", (txn,)).fetchone()
            if not before:
                raise ValueError("Unknown reservation")
            if before["billed"] is not None:
                if (amount, outcome, raw) != (
                    before["billed"],
                    before["outcome"],
                    before["details"],
                ):
                    raise ValueError("Receipt already finalized")
                if amount > before["reserved"]:
                    raise RuntimeError(
                        "Recorded charge exceeded estimate, pause for reconciliation"
                    )
                return
            c.execute(
                "UPDATE calls SET billed=?, outcome=?, updated=?, details=? WHERE txn=?",
                (amount, outcome, time.time(), raw, txn),
            )
        if amount is not None and amount > before["reserved"]:
            raise RuntimeError("Recorded charge exceeded estimate, pause for reconciliation")

    def rows(self, trial=None):
        with self.db() as c:
            if trial is not None:
                return [
                    dict(r)
                    for r in c.execute(
                        "SELECT * FROM calls WHERE trial=? ORDER BY created", (trial,)
                    )
                ]
            return [dict(r) for r in c.execute("SELECT * FROM calls ORDER BY created")]

    def totals(self, trial=None):
        out = {}
        for r in self.rows(trial):
            t = out.setdefault(
                r["pool"], dict(usd=0, held_usd=0, receipts=0, pending=0, rejected=0)
            )
            if r["billed"] is None:
                t["held_usd"] += r["reserved"]
                t["pending"] += 1
            else:
                t["usd"] += r["billed"]
                t["receipts" if r["billed"] else "rejected"] += 1
        return {
            k: {z: v / UNITS if z.endswith("usd") else v for z, v in t.items()}
            for k, t in out.items()
        }
