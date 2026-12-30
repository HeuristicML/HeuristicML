"""Emit the public ML Classics result interface from reviewed per-trial receipts."""

import argparse
from pathlib import Path
import json

from .api import dump, now

SUITE = Path(__file__).resolve().parents[1] / "suites/ml-classics"
RULES = json.loads((SUITE / "rules.json").read_text())
FIELDS = (
    "id",
    "model",
    "task",
    "wave",
    "status",
    "delivered",
    "eligibility",
    "score",
    "usd",
    "held_usd",
    "elapsed_s",
    "turns",
    "dev_cpu_s",
    "unknown_cpu_steps",
    "replay_cpu_s",
    "replay_wall_s",
    "reason",
    "milestones",
)


def build(records, controls, historical=None, updated=None):
    models, tasks = RULES["models"], RULES["tasks"]
    plan = {
        f"{m}-{t}-{i}": dict(id=f"{m}-{t}-{i}", model=m, task=t, wave=i)
        for i in (1, 2)
        for t in tasks
        for m in models
    }
    seen = set()
    for r in records:
        ident = r["id"]
        if ident not in plan or ident in seen or any(r[k] != v for k, v in plan[ident].items()):
            raise ValueError("Mismatched result identity")
        if r["status"] == "scored" and (
            r["delivered"] is not True or type(r.get("score")) not in (int, float)
        ):
            raise ValueError("A scored submission requires a valid numeric grade")
        seen.add(ident)
        plan[ident].update({k: r[k] for k in FIELDS if k in r})
    for row in plan.values():
        row.setdefault("status", "planned")
        row.setdefault("eligibility", "pending")
        row.setdefault("milestones", [])
        for f in FIELDS:
            row.setdefault(f, None)
    cells = []
    for t in tasks:
        for m in models:
            rows = [plan[f"{m}-{t}-{i}"] for i in (1, 2)]
            scores = [
                r["score"] if r["eligibility"] == "eligible" and r["status"] == "scored" else None
                for r in rows
            ]
            cells.append(
                dict(
                    task=t,
                    model=m,
                    planned=2,
                    delivered=sum(r["delivered"] is True for r in rows),
                    eligible=2 - scores.count(None),
                    scores=scores,
                    mean=sum(scores) / 2 if None not in scores else None,
                )
            )
    return dict(
        schema_version=1,
        suite=RULES["suite"],
        version=RULES["version"],
        updated_utc=updated or now(),
        models=models,
        tasks=tasks,
        trials=list(plan.values()),
        cells=cells,
        baselines=controls,
        historical=historical or {},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.receipts.read_text())
    dump(
        args.out,
        build(spec["trials"], spec["baselines"], spec.get("historical"), spec["updated_utc"]),
    )
