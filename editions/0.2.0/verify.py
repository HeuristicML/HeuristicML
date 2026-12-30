"""Check ML Classics using only the Python standard library, without executing submissions."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from hlbench import classics, comparison, diagnostics, judge, protocol
from hlbench.box import tree, sha, freeze
from hlbench.funding import money, UNITS
from hlbench.transport import PROVIDERS

SUITE = ROOT / "suites/ml-classics"
RULES = protocol.RULES
USAGE_FIELDS = {
    "input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens",
    "cache_write_1h_tokens", "context_tokens", "created_utc_s",
}


def check(value, message):
    if not value:
        raise ValueError(message)


def same(x, y):
    return all(type(v) in (float, int) and math.isfinite(v) for v in (x, y)) and math.isclose(
        x, y, rel_tol=1e-11, abs_tol=1e-8
    )


def fingerprint_digest(data):
    # The trusted CLI serializes a per-task fingerprint as one sorted line.
    return hashlib.sha256((json.dumps(data, sort_keys=True) + "\n").encode()).hexdigest()


def unique(pairs):
    d = {}
    for k, v in pairs:
        check(k not in d, "Duplicate JSON field")
        d[k] = v
    return d


def load(p):
    return json.loads(p.read_bytes(), object_pairs_hook=unique)


def ledger(model, b, trial=False):
    charged = held = 0
    metered = []
    expected = RULES["models"][model]
    profile = PROVIDERS[model]
    fields = {"usd", "held_usd", "requests", "metered", "calls"}
    if not trial:
        fields.add("verified_calls")
    check(set(b) == fields, "Unexpected ledger fields")
    for call in b["calls"]:
        allowed = {"turn", "status", "usd", "held_usd"}
        if trial:
            allowed |= {"reserved_usd", "created_wall_s", "updated_wall_s"}
        cost = money(call["usd"])
        reservation = money(call["held_usd"])
        has_usage = "usage" in call
        if has_usage:
            allowed |= {"usage", "model", "effort", "currency", "cost_nanos", "api_s"}
        else:
            allowed |= {"http", "incident"}
            check(call["status"] in ("rejected", "hold", "outstanding")
                  or (trial and call["status"] == "deadline"), "Unresolved billing review")
        check(set(call) <= allowed and type(call["turn"]) is int and call["turn"] >= 1,
              "Unexpected generation receipt fields")
        check(
            (not cost or has_usage)
            and has_usage == (call["status"] in ("completed", "refused", "failed", "incomplete")),
            "Inconsistent generation receipt",
        )
        check(call["usd"] == cost / UNITS and call["held_usd"] == reservation / UNITS,
              "Unexpected ledger precision")
        check(
            bool(reservation) == (call["status"] in ("hold", "outstanding")),
            "Missing or unexpected hold",
        )
        if trial:
            reserved = money(call["reserved_usd"])
            check(
                reserved > 0 and reserved >= cost and reservation in (0, reserved),
                "Reservation and settlement differ",
            )
            check(
                0 <= call["created_wall_s"]
                and (
                    call["updated_wall_s"] is None
                    and call["status"] == "outstanding"
                    or call["updated_wall_s"] is not None
                    and call["updated_wall_s"] >= call["created_wall_s"]
                ),
                "Invalid billing clock",
            )
        check(not (cost and reservation), "A settled charge still has a hold")
        charged += cost
        held += reservation
        if has_usage:
            check(
                re.fullmatch(
                    re.escape(expected["model"]) + r"(?:-\d{4}-?\d\d-?\d\d)?", call["model"]
                )
                and call["effort"] == expected["effort"],
                "Incorrect service setting",
            )
            u = call["usage"]
            check(
                set(u) <= USAGE_FIELDS
                and all(type(v) is int and v >= 0 or k == "reasoning_tokens" and v is None
                        for k, v in u.items())
                and u["cached_tokens"] <= u["input_tokens"],
                "Invalid usage counters",
            )
            check(u["output_tokens"] <= RULES["generation_limit"], "Output cap exceeded")
            if u.get("reasoning_tokens") is not None:
                check(0 <= u["reasoning_tokens"] <= u["output_tokens"], "Bad reasoning count")
            check(
                call.get("currency") == profile.currency
                and type(call.get("cost_nanos")) is int
                and call["cost_nanos"] == profile.native_nanos(u)
                and call["usd"] == profile.price(u),
                "Usage, native currency or reporting price differ",
            )
            check(type(call["api_s"]) in (int, float) and math.isfinite(call["api_s"])
                  and call["api_s"] >= 0, "Unexpected provider duration")
            metered.append(call)
    check(
        b["metered"] == len(metered) and b["requests"] == len(b["calls"]),
        "Inconsistent request counts",
    )
    check(b["usd"] == charged / UNITS and b["held_usd"] == held / UNITS, "Inconsistent spend")
    if trial:
        check(
            [r["turn"] for r in metered] == list(range(1, len(metered) + 1)),
            "Missing or repeated turn",
        )
    else:
        verified = b["verified_calls"]
        check(
            len(verified) == 2
            and all(type(i) is int and 0 <= i < len(b["calls"]) for i in verified)
            and verified[0] < verified[1]
            and all(b["calls"][i]["status"] == "completed" and b["calls"][i]["turn"] == step
                    for step, i in enumerate(verified, 1)),
            "Incorrect two-turn preflight",
        )
    return metered


def verify_milestone(r, mark, reply_times):
    """Rebuild the time, CPU and cost snapshots without reading private outputs."""
    t = mark["at_s"]
    carry = t > r["elapsed_s"]
    evs = r["events"]
    check(mark["carried_forward"] is carry, "Incorrect carried checkpoint")
    check(sum(v <= t for v in reply_times) == mark["turns"], "Wrong checkpoint turn")
    cpu = sum(e.get("cpu_s", 0) for e in evs if e["op"] == "shell" and e["at_s"] <= t)
    check(same(mark["dev_cpu_s"], cpu), "Wrong checkpoint CPU total")
    # The first operation closing at or past the mark observes every
    # transport pause through that step. The next operation has yet to start.
    step = next((e["turn"] for e in evs if e["at_s"] >= t), len(evs) + 1)
    adjustment = sum(p["excluded_s"] for p in r["incidents"] if p["step"] <= step)
    wall = math.inf if carry else t + adjustment
    usd = held = 0
    for call in r["billing"]["calls"]:
        if call["created_wall_s"] > wall:
            continue
        if call["updated_wall_s"] is None or call["updated_wall_s"] > wall:
            held += money(call["reserved_usd"])
        else:
            held += money(call["held_usd"])
            usd += money(call["usd"])
    check(
        money(mark["usd"]) == usd and money(mark["held_usd"]) == held,
        "Checkpoint charges or pending reservations differ",
    )


def selection(r, calls):
    check(
        len(r["events"]) == len(calls) == r["turns"] <= RULES["turn_limit"],
        "Turn denominator mismatch",
    )
    nominations = {}
    current = None
    times = []
    replies = []
    incidents = r["incidents"]
    check(
        all(1 <= v["step"] <= len(calls) + 1 and v["excluded_s"] >= 0 for v in incidents)
        and same(sum(v["excluded_s"] for v in incidents), r["excluded_s"])
        and r["retries"] == sum(v["kind"] in ("poll", "post") for v in incidents),
        "Invalid interruption accounting",
    )
    cpu = shell = unknown = invalid = 0
    for ev, call in zip(r["events"], calls):
        step = ev["turn"]
        check(step == call["turn"] and ev["status"] == call["status"], "Turn and usage differ")
        check(
            ev["op"] in ("nominate", "shell", "restore", "finish", "no_operation")
            and type(ev["accepted"]) is bool
            and (ev["op"] != "no_operation" or not ev["accepted"])
            and (ev["status"] == "completed" or ev["op"] == "no_operation")
            and re.fullmatch("[a-f0-9]{64}", ev["answer_sha256"]),
            "Invalid action or response",
        )
        reply = ev["reply_wall_s"] - sum(i["excluded_s"] for i in incidents if i["step"] <= step)
        check(
            call["created_wall_s"] <= ev["reply_wall_s"] <= call["updated_wall_s"]
            and 0 <= reply <= ev["at_s"] + 1e-6
            and (not times or reply + 1e-6 >= times[-1][0])
            and ev["received_s"] <= r["wall_s"] - r["excluded_s"] + 0.002,
            "Inconsistent model or tool clock",
        )
        replies.append(reply)
        check(ev["at_s"] >= 0 and (not times or ev["at_s"] >= times[-1][0]), "Invalid event order")
        if ev["op"] == "shell":
            shell += ev.get("elapsed_s", 0)
            cpu += ev.get("cpu_s", 0)
            unknown += int("cpu_s" not in ev)
            check(ev.get("limit_s", 0) <= 3600, "Invalid shell limit")
        invalid += int(not ev["accepted"])
        if ev["accepted"] and ev["at_s"] <= RULES["time_s"]:
            if ev["op"] == "nominate":
                check(
                    ev["snapshot"] == step and re.fullmatch(r"[0-9a-f]{64}", ev["source_sha256"]),
                    "Invalid nomination",
                )
                current = step
                nominations[str(step)] = dict(
                    turn=step, at_s=ev["at_s"], source_sha256=ev["source_sha256"]
                )
            elif ev["op"] == "restore":
                current = ev["snapshot"]
                check(
                    nominations[str(current)]["source_sha256"] == ev["source_sha256"],
                    "Invalid restore",
                )
            elif ev["op"] == "finish":
                check(current and step == len(calls), "Invalid finish")
        check(ev["active"] == current, "Changed selection")
        times.append((ev["at_s"], current))
    check(
        nominations == r["nominations"] and current == r["active"], "Unexpected final nomination"
    )
    check(
        bool(current) == r["delivered"]
        and r["delivered"] == (r["authoring_status"] == "delivered"),
        "Delivery mismatch",
    )
    check(
        same(cpu, r["dev_cpu_s"])
        and same(shell, r["shell_s"])
        and unknown == r["unknown_cpu_steps"],
        "Shell accounting mismatch",
    )
    check(
        invalid == r["invalid_steps"]
        and same(sum(c["api_s"] for c in calls), r["api_s"])
        and r["interrupted_steps"] == sum(c["status"] != "completed" for c in calls),
        "Turn totals differ",
    )
    check(
        0 <= r["elapsed_s"] <= RULES["time_s"]
        and abs(min(RULES["time_s"], r["wall_s"] - r["excluded_s"]) - r["elapsed_s"]) < 0.002
        and abs(
            (
                datetime.fromisoformat(r["ended_utc"]) - datetime.fromisoformat(r["started_utc"])
            ).total_seconds()
            - r["wall_s"]
        )
        < 1.002,
        "Invalid elapsed time",
    )
    last = r["events"][-1] if r["events"] else {}
    stops = {
        "deadline": r["elapsed_s"] == RULES["time_s"],
        "finished": last.get("op") == "finish" and last.get("accepted"),
        "refused": last.get("status") == "refused"
        or any(i["kind"] == "refusal_without_usage" for i in incidents),
        "turn_limit": len(calls) == RULES["turn_limit"],
        "funding_interrupted": r["elapsed_s"] < RULES["time_s"],
    }
    check(stops.get(r["reason"]), "Inconsistent stop reason")
    expected = RULES["milestones_s"]
    if r["reason"] == "funding_interrupted":
        expected = [t for t in expected if t <= r["elapsed_s"]]
    check([m["at_s"] for m in r["milestones"]] == expected, "Missing checkpoints")
    for m in r["milestones"]:
        active = next((n for t, n in reversed(times) if t <= m["at_s"]), None)
        check(active == m["snapshot"], "Checkpoint nomination differs")
        check(
            (nominations[str(active)]["source_sha256"] if active else None) == m["source_sha256"],
            "Checkpoint digest differs",
        )
        verify_milestone(r, m, replies)
    return current


def replay(gate):
    phases = ["encode", "decode", "score"] if gate["task"] == "compression" else ["solve", "score"]
    steps = gate["steps"]
    check(
        steps and [s["phase"] for s in steps] == phases[: len(steps)],
        "Incorrect replay phases",
    )
    for i, s in enumerate(steps):
        check(
            set(s) == {"phase", "elapsed_s", "cpu_s", "exit", "timeout", "oom"}
            and s["elapsed_s"] >= 0
            and (s["cpu_s"] is None or s["cpu_s"] >= 0)
            and type(s["exit"]) is int
            and type(s["timeout"]) is bool
            and (s["oom"] is None or type(s["oom"]) is bool),
            "Invalid replay counters",
        )
        if i < len(steps) - 1 or gate["status"] == "scored":
            check(
                s["exit"] == 0 and not s["timeout"] and s["oom"] is False,
                "Failed step before a successful replay phase",
            )
    solve = [s for s in steps if s["phase"] != "score"]
    cpu = None
    if all(s["cpu_s"] is not None for s in solve):
        cpu = round(sum(s["cpu_s"] for s in solve), 3)
    check(
        gate["cpu_s"] == cpu
        and gate["wall_s"] == round(sum(s["elapsed_s"] for s in solve), 3)
        and same(gate["judge_s"], sum(s["elapsed_s"] for s in steps if s["phase"] == "score"))
        and gate["timeout"] is any(s["timeout"] for s in steps)
        and gate["oom"] is any(s["oom"] for s in steps),
        "Replay totals differ",
    )
    for field in ("frozen_sha256", "run_sha256"):
        check(re.fullmatch("[a-f0-9]{64}", gate[field]), "Missing replay digest")
    status = gate["status"]
    if status == "scored":
        check(
            len(steps) == len(phases)
            and re.fullmatch("[a-f0-9]{64}", gate.get("predictions_sha256", "")),
            "Incomplete replay",
        )
    elif status == "invalid_output":
        check(not gate["timeout"] and not gate["oom"], "Unexplained replay interruption")
    else:
        check(steps[-1]["phase"] != "score", "Resolve judge failures before release")
        expected = (
            "timeout"
            if gate["timeout"]
            else "oom"
            if gate["oom"]
            else "solver_error"
            if steps[-1]["exit"]
            else None
        )
        check(expected and status == expected, "Unknown replay failure")


def record(row, manifest):
    name = row["id"]
    check(name == f"{row['model']}-{row['task']}-{row['wave']}", "Invalid trial ID")
    d = ROOT / "trials" / name
    if row["status"] == "planned":
        check(not d.exists(), "Unreported trial folder")
        return None
    r = load(d / "receipt.json")
    expected_files = {"receipt.json"}
    if row["delivered"]:
        expected_files |= {"solution", "submission.json"}
    if row["status"] == "scored":
        expected_files.add("metrics.json")
        if row["task"] == "speech" and row["eligibility"] == "eligible":
            expected_files.add("histogram.json")
    check({p.name for p in d.iterdir()} == expected_files, "Unexpected trial files")
    task = r["task"]
    for k in (
        "id",
        "model",
        "task",
        "wave",
        "delivered",
        "turns",
        "elapsed_s",
        "dev_cpu_s",
        "unknown_cpu_steps",
        "milestones",
    ):
        check(r[k] == row[k], f"Inconsistent {k} in {name}")
    check(r["freeze"] == protocol.digest(manifest), "Different protocol")
    check(r["prompt_sha256"] == manifest["tasks"][task]["prompt_sha256"], "Wrong task prompt")
    calls = ledger(r["model"], r["billing"], trial=True)
    check(all(r["billing"][k] == row[k] for k in ("usd", "held_usd")), "Cost differs from table")
    selected = selection(r, calls)
    if not selected:
        check(
            row["status"] == r["authoring_status"]
            and row["eligibility"] == "unavailable"
            and row["score"] is None
            and row["reason"] == r["reason"]
            and row["replay_wall_s"] is None
            and row["replay_cpu_s"] is None
            and "gate" not in r
            and "review" not in r
            and not (d / "submission.json").exists()
            and not (d / "metrics.json").exists()
            and not (d / "solution").exists(),
            "Invalid unsubmitted attempt",
        )
        return r
    src = d / "solution"
    files = tree(src)
    freeze(src, list(files), task)
    check(files == load(d / "submission.json")["files_sha256"], "Source files differ")
    gate = r["gate"]
    review = r["review"]
    replay(gate)
    check(
        set(review) == {"actions_sha256", "method", "evidence", "reason", "caveat",
                        "eligibility", "source_sha256"}
        and re.fullmatch("[a-f0-9]{64}", review["actions_sha256"])
        and isinstance(review["method"], str)
        and review["method"].strip()
        and isinstance(review["evidence"], list)
        and review["evidence"]
        and all(isinstance(e, str) and e.strip() for e in review["evidence"])
        and (
            (review["reason"] is None and review["eligibility"] == "eligible")
            or (review["eligibility"] != "eligible" and review["reason"])
        ),
        "Incomplete method review",
    )
    check(
        row["reason"]
        == (review["reason"] or (r["reason"] if gate["status"] == "scored" else gate["status"])),
        "Unmatched result reason",
    )
    check(
        gate["source_sha256"]
        == protocol.digest(files)
        == review["source_sha256"]
        == r["nominations"][str(selected)]["source_sha256"],
        "Unexpected solution",
    )
    check(sha(d / "submission.json") == gate["submission_sha256"], "Wrong submission receipt")
    check(
        review["eligibility"] == row["eligibility"] in ("eligible", "excluded", "disputed"),
        "Missing review",
    )
    check(
        gate["status"] == row["status"] and gate["score"] == row["score"], "Unmatched native grade"
    )
    check(
        gate.get("wall_s") == row["replay_wall_s"] and gate.get("cpu_s") == row["replay_cpu_s"],
        "Replay resources differ",
    )
    fp = manifest["tasks"][task]["data"]
    check(gate["frozen_sha256"] == fingerprint_digest(fp), "Wrong frozen task file")
    if task == "vision":
        check(
            gate["vision_order"] == fp["vision_order"]
            and gate["permutation_sha256"] == fp["permutation_sha256"],
            "Mismatched gallery",
        )
    for k in (
        "task",
        "n",
        "metric",
        "content_sha256",
        "manifest_sha256",
        "grader_sha256",
        "image_id",
        "cpus",
        "memory",
        "limit_s",
        "judge_limit_s",
    ):
        check(gate[k] == fp[k], f"Inconsistent replay {k}")
    if gate["status"] == "scored":
        check(not gate["timeout"] and not gate["oom"], "Invalid scored stage")
        check(sha(d / "metrics.json") == gate["metrics_sha256"], "Changed grade")
        m = load(d / "metrics.json")
        judge.check_grade(task, m)
        check(gate["score"] == m["score"], "Grade does not match replay receipt")
        if task == "compression":
            check(
                all(
                    gate[k] == m[k]
                    for k in (
                        "archive_bytes",
                        "input_bytes",
                        "submission_bytes",
                        "bits_per_byte_with_submission",
                    )
                ),
                "Compression auxiliary metrics differ",
            )
            check(
                sum((src / x).stat().st_size for x in files) == m["submission_bytes"],
                "Source size changed",
            )
        if task == "rain":
            check(gate["mse"] == m["mse"], "MSE mismatch")
    else:
        check(
            row["score"] is None and not (d / "metrics.json").exists(),
            "Unscored attempt has a grade",
        )
    return r


def check_inventory():
    """Cover public evidence and executable bits. Text edits to docs stay independent."""
    index = SUITE / "integrity.json"
    recorded = load(index)
    actual = {}
    for folder in (SUITE, ROOT / "trials"):
        for f in sorted(folder.rglob("*")):
            check(not f.is_symlink(), "Unexpected link in results")
            if f == index or (f.parent == SUITE and f.suffix == ".md"):
                continue
            if f.is_file():
                actual[f.relative_to(ROOT).as_posix()] = {
                    "sha256": sha(f),
                    "executable": bool(f.stat().st_mode & 0o111),
                }
    check(recorded == actual, "Changed trial evidence or executable mode")


def check_adapter(manifest):
    """The optional adapter reports only key-free diagnostics on the pinned inputs."""
    path = ROOT / "integrations/harbor"
    data = load(path / "paired.json")
    check(
        data["adapter_files"] == {str(p.relative_to(ROOT)): sha(p) for p in path.glob("*.py")}
        and (path / "requirements.txt").read_text().strip() == "harbor==" + data["harbor"],
        "Changed adapter or requirements",
    )
    check(set(data["tasks"]) == set(manifest["tasks"]), "Missing paired check")
    for task, pair in data["tasks"].items():
        fp = manifest["tasks"][task]["data"]
        row = pair["summary"]
        check(
            pair["frozen_sha256"] == fingerprint_digest(fp)
            and all(row[k] == fp[k] for k in ("task", "metric", "n"))
            and row["status"] == "scored"
            and row["mode"] == "fixed"
            and row["eligibility"] == "unavailable"
            and all(
                re.fullmatch("[0-9a-f]{64}", row[k])
                for k in ("source_sha256", "metrics_sha256", "predictions_sha256")
            )
            and set(pair["timings"]) == {"direct", "harbor"},
            "Inconsistent adapter evidence",
        )


def run(partial=False):
    check_inventory()
    table = load(SUITE / "results.json")
    # A declared release always receives full checks, even with --partial.
    partial = partial and "published_waves" not in table
    expected_ids = None
    if not partial:
        from research.studies.authoring.waves import published_trials

        check("published_waves" in table, "Development export without a published wave declaration")
        expected_ids = {row["id"] for row in published_trials(table, RULES)}
    reference = ROOT / "runs/astra/rain-01/solution/radar.py"
    if not partial or reference.exists():
        check(
            sha(reference) == sha(ROOT / "evidence/pilot/rain-01/solution/radar.py"),
            "The reference in the frozen training plan differs from the archived source",
        )
    manifest = load(SUITE / "freeze.json")
    check_adapter(manifest)
    check(classics.identity() == manifest["files"], "A frozen implementation file changed")
    check(
        set(manifest) == {"files", "rules", "tools", "tasks"}
        and manifest["rules"] == RULES and manifest["tools"] == protocol.TOOLS
        and set(manifest["tasks"]) == set(RULES["tasks"]),
        "Tool or protocol drift",
    )
    for task in RULES["tasks"]:
        p = SUITE / "prompts" / (task + ".md")
        check(
            sha(p) == manifest["tasks"][task]["prompt_sha256"]
            and p.read_text() == protocol.prompt(task),
            "Changed prompt",
        )
        fp = manifest["tasks"][task]["data"]
        check(
            fp["grader_sha256"] == judge.digest(judge._grader(task))
            and (fp["metric"], fp["n"]) == judge.METRICS[task]
            and fp["cpus"] == RULES["cpu_cores"]
            and fp["memory"] == str(RULES["memory_gib"]) + "g"
            and fp["limit_s"] == RULES["entry_point_s"] and fp["judge_limit_s"] == 1800
            and fp["version"] == "ml-classics-v0.1"
            and fp["task"] == task,
            "Incorrect grader identity",
        )
    check(manifest["tasks"]["vision"]["data"]["vision_order"] == "new", "Retired gallery")
    costs = load(SUITE / "preflight.json")
    check(set(costs) == set(RULES["models"]), "Missing provider checks")
    for model, receipt in costs.items():
        check(ledger(model, receipt), "Missing preflight")
    bases = load(ROOT / "evidence/pilot/baselines.json")
    control = {k: v["metrics"]["score"] for k, v in bases.items()}
    original_controls = control.copy()
    fg = SUITE / "vision-control"
    g = load(fg / "gate.json")
    v = load(fg / "metrics.json")
    check(
        g["status"] == "scored" and g["metrics_sha256"] == sha(fg / "metrics.json"),
        "Changed gallery control",
    )
    replay(g)
    fp = manifest["tasks"]["vision"]["data"]
    check(
        g["frozen_sha256"] == fingerprint_digest(fp)
        and all(k == "version" or g[k] == v for k, v in fp.items()),
        "Wrong gallery control task file",
    )
    check(
        g["source_sha256"] == protocol.digest(tree(ROOT / "tasks/vision/baseline")),
        "Changed control source",
    )
    judge.check_grade("vision", v)
    check(g["score"] == v["score"], "Invalid control grade")
    control["vision"] = g["score"]
    full = load(ROOT / "evidence/diagnostics/rain.json")["astra"]["pooled"]
    historical = dict(
        baselines=original_controls,
        sevir_full_test=dict(
            events=4053,
            windows=12159,
            training_windows=576,
            model="gpt-6.3-astra",
            metric="CSI-M",
            score=full["score"],
            mse=full["mse"],
        ),
    )
    rebuilt = comparison.build(
        [r for r in table["trials"] if r["status"] != "planned"],
        control,
        historical,
        table["updated_utc"],
    )
    if "published_waves" in table:
        rebuilt["published_waves"] = table["published_waves"]
    check(rebuilt == table, "Published aggregates differ from eligible trials")
    with (SUITE / "results.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == [k for k in comparison.FIELDS if k != "milestones"],
              "Unexpected CSV columns")
        csv_rows = list(reader)
    pairs = len(RULES["models"]) * len(RULES["tasks"])
    planned = pairs * RULES["attempts_per_cell"]
    check(
        len(csv_rows) == len(table["trials"]) == planned and len(table["cells"]) == pairs,
        "Wrong number of cells",
    )
    done = {}
    for row, csv_row in zip(table["trials"], csv_rows):
        expected = {k: ("" if v is None else str(v)) for k, v in row.items() if k != "milestones"}
        check(csv_row == expected, "CSV and JSON differ")
        receipt = record(row, manifest)
        if receipt:
            done[row["id"]] = receipt
    check(partial or set(done) == expected_ids, "Incomplete release")
    check(table["updated_utc"] == max((r["ended_utc"] for r in done.values()), default="pending"),
          "Report timestamp differs from final receipt")
    check(
        diagnostics.build(ROOT, table) == load(SUITE / "diagnostics.json"),
        "Diagnostic aggregates do not match the comparison",
    )
    if not partial or (ROOT / "research/studies/authoring/rebuilds.json").is_file():
        from research.studies.authoring.rebuilds import compare, table as render, FOLDER

        data = load(ROOT / FOLDER / "rebuilds.json")
        computed = compare(ROOT, data, replay, judge.check_grade, fingerprint_digest)
        check(computed == data["summary"], "Changed release verification statistics")
        check(
            (ROOT / FOLDER / "ACCEPTANCE.md").read_text().endswith(render(computed)),
            "Rebuild table does not match the paired scores",
        )
        print("Checked", computed["checked"], "additional release replays.")
    check(
        {p.name for p in (ROOT / "trials").iterdir()} == set(done) | {"README.md"},
        "Unlisted attempts",
    )
    if not partial:
        from research.studies.authoring import catalogue, summarize

        check(load(ROOT / "research/studies/authoring/summary.json") == summarize.compute(ROOT),
              "Authoring totals differ from the verified receipts")
        check((ROOT / "trials/README.md").read_text() == catalogue.render(ROOT, table),
              "Published catalogue differs from the verified receipts")
    totals = list(costs.values()) + [r["billing"] for r in done.values()]
    coverage = "development" if partial else f"{table.get('published_waves', 2)} of 2 waves"
    print(
        f"ML Classics • {coverage} • {len(done)}/{planned} attempt records • "
        f"{sum(r['delivered'] for r in done.values())} deliveries"
    )
    print(
        f"Estimated API usage USD {sum(money(b['usd']) for b in totals) / UNITS:.4f} including preflights. "
        f"Unresolved holds USD {sum(money(b['held_usd']) for b in totals) / UNITS:.4f}."
    )
    return done


def compare_local(trials, ident, folder):
    """Check a trusted local judge output without re-running participant code."""
    check(ident in trials and trials[ident]["delivered"], "Select a delivered trial ID")
    original = trials[ident]["gate"]
    source = ROOT / "trials" / ident / "solution"
    files = tree(source)
    actual = load(folder / "gate.json")
    check(
        all(
            original[k] == actual[k]
            for k in (
                "source_sha256",
                "submission_sha256",
                "task",
                "grader_sha256",
                "metric",
                "n",
                "cpus",
                "memory",
                "limit_s",
                "judge_limit_s",
            )
        ),
        "Local submission, grader or resource settings do not match the archived trial",
    )
    replay(actual)
    check(sha(folder / "run.json") == actual["run_sha256"], "Local run record changed")
    run = load(folder / "run.json")
    task = original["task"]
    judge._check_run(task, folder, run, files, actual, actual["status"] == "scored")
    check(all(actual[k] == v for k, v in judge._timings(run).items()), "Runtime details differ")
    if actual["status"] == "scored":
        computed = judge._check_results(task, folder, source, files)
        check(all(actual[k] == v for k, v in computed.items()), "Local grade differs from files")
    print(f"{ident} | original {original['status']} | local {actual['status']}")
    changed = [
        k
        for k in ("image_id", "manifest_sha256", "content_sha256", "permutation_sha256")
        if actual.get(k) != original.get(k)
    ]
    print("Different fingerprint fields:", ", ".join(changed) if changed else "none")
    if original["status"] != "scored" or actual["status"] != "scored":
        print("Two numeric results are required for an output comparison.")
        return False
    equal = [original[k] == actual[k] for k in ("score", "metrics_sha256", "predictions_sha256")]
    print(f"{actual['metric']} | original {original['score']} | local {actual['score']}")
    print("Exact grade, complete metrics and prediction index:", *equal)
    return all(equal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial", action="store_true", help="Allow a development export with missing attempts"
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("TRIAL", "OUTPUT"),
        help="Also check a trusted local judge replay against a published trial",
    )
    args = parser.parse_args()
    records = run(args.partial)
    if args.compare:
        ident, folder = args.compare
        try:
            matched = compare_local(records, ident, Path(folder))
        except (KeyError, IndexError, OSError, ValueError, TypeError, ArithmeticError) as exc:
            sys.exit(
                f"Cannot validate local replay ({type(exc).__name__}). Check the ID, "
                "gate, source, run record and output files."
            )
        if not matched:
            sys.exit(1)
