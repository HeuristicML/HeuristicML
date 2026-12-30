"""Summarize public trial receipts, with explicit attempt denominators."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from research.studies.authoring.waves import published_trials

TIMES = (1800, 3600, 7200, 10800)


def read(p):
    return json.loads(p.read_bytes())


def dollars(rows, key):
    return round(sum(round(r[key] * 1e7) for r in rows) / 1e7, 7)


def native(calls):
    amounts = Counter()
    for call in calls:
        if "usage" in call:
            amounts[call["currency"]] += call["cost_nanos"]
    return dict(sorted(amounts.items()))


def summarize(records, rows):
    if any(r["id"] != s["id"] for r, s in zip(records, rows)) or len(rows) != len(records):
        raise ValueError("Trial row order changed")
    events = [e for r in records for e in r["events"]]
    shell = [e for e in events if e["op"] == "shell"]
    paid = [b for r in records for b in r["billing"]["calls"] if b.get("usage")]
    usage = [p["usage"] for p in paid]
    milestones = []
    for at in TIMES:
        observed = present = same = changed = 0
        for trial in records:
            point = next((p for p in trial["milestones"] if p["at_s"] == at), None)
            if not point:
                continue
            observed += 1
            if point["snapshot"] is None:
                continue
            present += 1
            final = trial["nominations"][str(trial["active"])]["source_sha256"]
            if final == point["source_sha256"]:
                same += 1
            else:
                changed += 1
        milestones.append(
            dict(
                at_s=at,
                reported=observed,
                nominated=present,
                same_source_as_final=same,
                different_source_from_final=changed,
            )
        )
    times = [
        min(n["at_s"] for n in r["nominations"].values()) for r in records if r["nominations"]
    ]
    bill = [r["billing"] for r in records]
    timed = [r for r in records if r["reason"] == "deadline"]
    delivered = [r for r in rows if r["delivered"]]
    scored = [r for r in rows if r["status"] == "scored"]
    qualifying = [r for r in scored if r["eligibility"] == "eligible"]
    coverage = [c for c in usage if c.get("reasoning_tokens") is not None]
    bins = {}
    for name, long in (("through_32768", False), ("over_32768", True)):
        calls = [p for p in paid if (p["usage"]["output_tokens"] > 32768) == long]
        bins[name] = dict(
            metered=len(calls),
            status=dict(sorted(Counter(c["status"] for c in calls).items())),
            failed_usd=dollars([c for c in calls if c["status"] == "failed"], "usd"),
        )
    return dict(
        starts=len(records),
        delivered=len(delivered),
        scored=len(scored),
        eligible_scored=len(qualifying),
        eligibility=dict(sorted(Counter(r["eligibility"] for r in rows).items())),
        outcome=dict(sorted(Counter(r["status"] for r in rows).items())),
        stopping_reason=dict(sorted(Counter(r["reason"] for r in records).items())),
        milestones=milestones,
        median_first_nomination_s=round(median(times), 3) if times else None,
        nominal_deadline=len(timed),
        nominated_versions=sum(len(r["nominations"]) for r in records),
        unique_versions_within_starts=sum(
            len({n["source_sha256"] for n in r["nominations"].values()}) for r in records
        ),
        successful_restores=sum(
            e["op"] == "restore" and e["accepted"] and e["at_s"] <= 10800 for e in events
        ),
        authoring_s=round(sum(r["elapsed_s"] for r in records), 3),
        model_latency_s=round(sum(r["api_s"] for r in records), 3),
        dev_shell_s=round(sum(r["shell_s"] for r in records), 3),
        dev_cpu_s=round(sum(r["dev_cpu_s"] for r in records), 6),
        missing_dev_cpu=sum(r["unknown_cpu_steps"] for r in records),
        shell_requested=len(shell),
        shell_nonzero=sum(e.get("exit") not in (0, None) for e in shell),
        shell_timeouts=sum(e.get("timeout") is True for e in shell),
        replay_wall_s=round(sum(r["replay_wall_s"] or 0 for r in delivered), 3),
        replay_cpu_s=round(sum(r["replay_cpu_s"] or 0 for r in delivered), 6),
        missing_replay_cpu=sum(r["replay_cpu_s"] is None for r in delivered),
        generation_status=dict(sorted(Counter(c["status"] for c in paid).items())),
        effort_returned=sum(e["effort_echoed"] is True for e in events),
        served_models=dict(sorted(Counter(c["model"] for c in paid).items())),
        interruptions=dict(
            sorted(Counter(i["kind"] for r in records for i in r["incidents"]).items())
        ),
        excluded_s=round(sum(r["excluded_s"] for r in records), 3),
        generation_length=bins,
        unsuccessful_responses=[
            dict(
                id=r["id"],
                turn=c["turn"],
                status=c["status"],
                output_tokens=c["usage"]["output_tokens"],
                usd=c["usd"],
                reported_errors=r["events"][c["turn"] - 1].get("reported_errors", []),
            )
            for r in records
            for c in r["billing"]["calls"]
            if c.get("usage") and c["status"] != "completed"
        ],
        context_restarts=sum(len(r["rollovers"]) for r in records),
        api=dict(
            usd=dollars(bill, "usd"),
            held_usd=dollars(bill, "held_usd"),
            native_nanos=native(paid),
            metered=len(paid),
            input_tokens=sum(c["input_tokens"] for c in usage),
            cached_input_tokens=sum(c["cached_tokens"] for c in usage),
            output_tokens=sum(c["output_tokens"] for c in usage),
            reasoning_observed=len(coverage),
            reported_reasoning_tokens=sum(c["reasoning_tokens"] for c in coverage)
            if coverage
            else None,
        ),
    )


def repeated(data):
    """Describe the two measurements in each native unit. Never impute a failed score."""
    results = {}
    for task in data["tasks"]:
        cells = [c for c in data["cells"] if c["task"] == task]
        if len(cells) != len(data["models"]) or {c["model"] for c in cells} != set(data["models"]):
            raise ValueError("Missing task cell")
        results[task] = {}
        for c in cells:
            x, y = c["scores"]
            results[task][c["model"]] = dict(
                qualifying=c["eligible"],
                second_minus_first=y - x if c["eligible"] == 2 else None,
                absolute_gap=abs(y - x) if c["eligible"] == 2 else None,
                mean=c["mean"],
            )
    return results


def sensitivity(data):
    """Reverse one review at a time, conditional on an available numeric grade."""
    out = {}
    for row in data["trials"]:
        if row["status"] != "scored":
            continue
        cell = next(
            c for c in data["cells"] if (c["model"], c["task"]) == (row["model"], row["task"])
        )
        first = list(cell["scores"])
        alt = first.copy()
        at = row["wave"] - 1
        alt[at] = row["score"] if first[at] is None else None
        out[row["id"]] = dict(
            action="withhold" if first[at] is not None else "admit",
            native_score=row["score"],
            observed=dict(qualifying=cell["eligible"], scores=first, mean=cell["mean"]),
            alternative=dict(
                qualifying=sum(n is not None for n in alt),
                scores=alt,
                mean=sum(alt) / 2 if None not in alt else None,
            ),
        )
    return out


def compute(root):
    suite = root / "suites/ml-classics"
    data = read(suite / "results.json")
    rules = read(suite / "rules.json")
    trials = published_trials(data, rules)
    waves = data.get("published_waves", 2)
    records = [read(root / "trials" / row["id"] / "receipt.json") for row in trials]
    if any(
        r[k] != row[k]
        for r, row in zip(records, trials)
        for k in ("model", "task", "wave")
    ):
        raise ValueError("Receipt identity differs from trial")
    result = {"models": {}, "total": summarize(records, trials)}
    preflight = read(suite / "preflight.json")
    for key in rules["models"]:
        rows = [r for r in trials if r["model"] == key]
        per_model = [r for r in records if r["model"] == key]
        result["models"][key] = summarize(per_model, rows)
    result["preflight"] = {k: dollars(preflight.values(), k) for k in ("usd", "held_usd")}
    result["preflight"]["native_nanos"] = native(
        call for receipt in preflight.values() for call in receipt["calls"]
    )
    result["waves"] = {}
    for wave in range(1, waves + 1):
        rs = [r for r in records if r["wave"] == wave]
        rows = [r for r in trials if r["wave"] == wave]
        result["waves"][str(wave)] = summarize(rs, rows)
    result["repeat_measurements"] = repeated(data) if waves == 2 else {}
    result["individual_review_sensitivity"] = sensitivity(data)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = compute(args.root)
    if args.check:
        if result != read(args.check):
            raise ValueError("Public authoring statistics disagree with the trial records")
        t = result["total"]
        print(
            "Checked",
            t["starts"],
            "starts,",
            t["delivered"],
            "deliveries and",
            t["eligible_scored"],
            "eligible scores",
        )
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
