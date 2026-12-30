"""Read sealed attempt identities and usage without loading or re-hashing the runner."""

from collections import Counter
import json
from pathlib import Path
import sqlite3

from .funding import UNITS
from .protocol import digest


def snapshot(root):
    root = Path(root).resolve()
    conf = json.loads((root / "freeze.json").read_bytes())
    key = digest(conf)
    rules = conf["rules"]
    by_trial = {
        f"{model}-{task}-{wave}": model
        for model in rules["models"]
        for task in rules["tasks"]
        for wave in range(1, rules["attempts_per_cell"] + 1)
    }
    models = {
        m: dict(
            states=Counter(),
            missing_cpu=0,
            charged=0,
            held=0,
            input_tokens=0,
            cached_tokens=0,
            output_tokens=0,
            calls=0,
        )
        for m in rules["models"]
    }
    issues = []
    setup = dict(charged=0, held=0, calls=0, input_tokens=0, cached_tokens=0, output_tokens=0)
    for src in (root / "attempts").glob("*/state.json"):
        if src.parent.name not in by_trial:
            raise ValueError("Unregistered attempt in campaign")
    for trial, model in by_trial.items():
        p = root / "attempts" / trial / "state.json"
        stats = models[model]
        if not p.exists():
            stats["states"]["planned"] += 1
            continue
        state = json.loads(p.read_bytes())
        expected = f"{state['model']}-{state['task']}-{state['wave']}"
        if (
            state["freeze"] != key
            or state["id"] != trial
            or state["model"] != model
            or expected != trial
        ):
            raise ValueError(f"Mixed experiment identity for {trial}")
        status = "paused" if "paused_at" in state else state["status"]
        stats["states"][status] += 1
        stats["missing_cpu"] += state["unknown_cpu_steps"]
        if state["unknown_cpu_steps"] or status == "paused":
            issues.append(dict(trial=trial, status=status, missing_cpu=state["unknown_cpu_steps"]))
    db = root / "funding.sqlite"
    if db.exists():
        conn = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        try:
            for tid, billed, reserved, outcome, details in conn.execute(
                "SELECT trial,billed,reserved,outcome,details FROM calls"
            ):
                if tid.startswith(("initial-", "smoke-")):
                    stats = setup
                elif tid in by_trial:
                    stats = models[by_trial[tid]]
                else:
                    raise ValueError("Unregistered trial in ledger")
                stats["calls"] += 1
                if billed is None:
                    stats["held"] += reserved
                    if outcome in ("hold", "review"):
                        issues.append(dict(trial=tid, status=outcome))
                else:
                    stats["charged"] += billed
                    usage = json.loads(details or "{}").get("usage", {})
                    for name in ("input_tokens", "cached_tokens", "output_tokens"):
                        stats[name] += usage.get(name, 0)
        finally:
            conn.close()
    for s in [*models.values(), setup]:
        s["metered_usd"] = s.pop("charged") / UNITS
        s["held_usd"] = s.pop("held") / UNITS
        s["cache_fraction"] = s["cached_tokens"] / s["input_tokens"] if s["input_tokens"] else None
    return dict(freeze=key, planned=len(by_trial), models=models, preflight=setup, issues=issues)
