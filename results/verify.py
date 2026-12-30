"""Verify the combined ML Classics downloads using only local public records.

Run with python3 -I -B -S results/verify.py. This checks the reader view without
importing either edition or executing any submission. Run the two native verifiers
as well for the frozen implementation, preflights and full experiment audit.

The six reconstructions follow each edition's hlbench/judge.py. Following
research/studies/authoring/rebuilds.py, replay coverage counts all deliveries,
while exact score agreement counts only pairs with two native grades.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import io
import json
import math
from pathlib import Path
import re


OLD, NEW = "0.1.0", "0.2.0"
PUBLICATION = "0.2.0-preview.1"
COMBINED = OLD + "+" + NEW
PATHS = {OLD: "", NEW: "editions/0.2.0/"}
MODELS = {OLD: ("astra", "opus", "carbon"), NEW: ("luna", "flash", "haiku", "m4", "qwen", "helium")}
TASKS = ("translation", "rain", "vision", "speech", "detection", "compression")
# hlbench.protocol.digest of the two registered manifests. These bind the
# complete rules, model profiles, task definitions, prompts and gallery orders.
FREEZES = {
    OLD: "ccb0e4a793bda20878c25c097b525b3fc33e2fc8ee258679f2912c237d157101",
    NEW: "56fffabace3cd1c0455ca3d211997c3223d67f1d0dc39f2fa18571ebdd4d8a6b",
}
# SHA-256 of the canonical, compact ASCII trial arrays in the two original downloads.
FIRST = "bbe139bbd53dcb440ea066fc0a9e7f4bb7d34abaa3faafd827602174c7bc0909"
BOTH = "5dceefb6ea9bc90abb720f9521dfa71183eb722c9f99ac0212929f61930805c8"
# Original blinded evaluations with the common research-preview inclusion rule.
# The prediction, score, error status, time and cost fields stay unchanged.
REVIEWED_FIRST = "796dd410113c0c608e14ed17996731687ee1cc946b835f596f47f0129441b2e3"
REVIEWED = "bdf3a3cda99aa72c68c28498a271a5731960a9d8a2a1bc5ed14206fb8a6fe744"
RECLASSIFIED = frozenset(("opus-vision-1", "opus-vision-2", "opus-detection-1", "carbon-detection-1"))
JOINED_FIRST = "222e2dede2df9a46cc309b061d32b16d0032da760041d831611bc83c449f2866"
JOINED_OLD = "ed689d53b83d9f41f4a688c2e5ae0990f5f0792aaa569192ac88fec7790fd4e2"
# The three earlier releases retain their own hashes above. The combined
# report applies the same fitted-asset review to ranking and waveform fusion.
SPEECH_HISTOGRAM = "2f04db6be07c362d288a6ce4c1c4b45b248f1e968f37548f9b7e0191dd92e989"
RANKER_REVIEW = {
    "astra-speech-1": (
        "excluded",
        "The final waveform combiner retains a simplified version of a regression fitted "
        "on development references. The author adjusted its five coefficients before "
        "submission. The program does not fit the combiner again.",
    ),
    "astra-translation-1": (
        "excluded",
        "The submitted decoder carries two 47-coefficient ranking vectors fitted to development "
        "references. Both match the earlier calibration output and score candidates without refitting.",
    ),
    "astra-translation-2": (
        "disputed",
        "The author reported calibrating ranking weights on development labels. The submitted "
        "decoder uses fixed weights. Manual revisions leave uncertainty about which fitted "
        "coefficients survived in the final ranking model.",
    ),
    "opus-translation-1": (
        "excluded",
        "The submitted decoder loads a ranking vector fitted on two held-out training blocks. "
        "The program copies the tuned coefficients into the submission and uses them without refitting.",
    ),
    "opus-translation-2": (
        "excluded",
        "Six decoder configurations and a system combiner retain ranking weights fitted on "
        "training holdouts. The submitted program loads the fitted values without re-estimating them.",
    ),
}
CONTROLS = dict(translation=24.82477913367127, rain=0.34960500931841104, vision=11.736666666666666,
                speech=1.4528269098534763, detection=8.687176506400291, compression=1.98653184)
DISPLAY = {
    "astra": ("OpenAI", "GPT-6.3 Astra", "GPT-6.3"),
    "opus": ("Anthropic", "Claude Opus 5.6", "Opus 5.6"),
    "carbon": ("Google DeepMind", "Gemini 4 Carbon", "Carbon"),
}
ICONS = {
    "OpenAI": "openai", "Anthropic": "claude", "Google DeepMind": "gemini",
    "DeepSeek": "deepseek", "MiniMax": "minimax", "Alibaba": "qwen",
    "Meta": "meta", "Moonshot": "kimi", "Z.ai": "zai",
}
UPCOMING = (
    ("OpenAI", "GPT-6.2 Astra"), ("OpenAI", "GPT-6.2 Sol"), ("Anthropic", "Claude Fable 5.2"),
    ("Anthropic", "Claude Sonnet 5.6"), ("Anthropic", "Claude Opus 5.5"),
    ("Google DeepMind", "Gemini 4 Neon"), ("Meta", "Muse Wonder"),
    ("Moonshot", "Kimi K3.1 Pro"), ("Z.ai", "GLM-5.4"),
)
USAGE = ("usd", "held_usd", "elapsed_s", "turns", "dev_cpu_s", "replay_wall_s", "replay_cpu_s")
FIELDS = ("id", "model", "task", "wave", "status", "eligibility", "delivered", "score", "reason", *USAGE)
SNAPSHOT = ("at_s", "snapshot", "turns", "usd", "held_usd")
TOTALS = ("checked", "both_scored", "score_equal", "status_equal")
STUDY = Path("research/studies/authoring")
CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
           "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x, low=-math.inf, high=math.inf):
    require(type(x) in (int, float) and math.isfinite(x) and low <= x <= high, "Invalid measurement")
    return x


def count(x):
    require(type(x) is int and x >= 0, "Invalid count")
    return x


def close(x, y):
    require(math.isclose(number(x), number(y), rel_tol=1e-10, abs_tol=1e-12), "Measurements disagree")


def canonical(value, ascii_only=True):
    return json.dumps(value, sort_keys=True, ensure_ascii=ascii_only, separators=(",", ":"), allow_nan=False)


def encode(data) -> str:
    return canonical(data) + "\n"


def same(x, y):
    # In particular, keep false, zero and null distinct.
    return canonical(x) == canonical(y)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value, ascii_only=True):
    return sha(canonical(value, ascii_only).encode())


def _controls(version, reference):
    return dict(reference, vision=11.753333333333332) if version == NEW else dict(reference)


def _annotations(row, reference):
    model = row["model"]
    version = OLD if model in MODELS[OLD] else NEW
    require(model in MODELS[version] and row["task"] in TASKS, "Unknown model or task")
    return dict(protocol=version, baseline=_controls(version, reference)[row["task"]])


def _unannotate(rows, reference):
    stripped = []
    for row in rows:
        fields = _annotations(row, reference)
        require(all(k in row and same(row[k], v) for k, v in fields.items()),
                "Incorrect source protocol or matching control")
        stripped.append({k: v for k, v in row.items() if k not in fields})
    return stripped


def flat(data):
    """Project the verified evidence through the existing single-table reader.

    The top-level version identifies the publication. Each trial carries its
    actual experimental protocol and the corresponding control. The task
    references on the original graph remain the original project controls.
    """
    try:
        require(data["version"] == COMBINED and "evidence" not in data
                and data["edition"] == "complete" and data["reviewed"] is True,
                "Expected the complete reviewed comparison")
        reference = {t: data["tasks"][t]["baseline"] for t in TASKS}
        evidence = {
            v: dict(models=list(MODELS[v]), baselines=_controls(v, reference), path=path)
            for v, path in PATHS.items()
        }
        require(same(data["protocols"], evidence) and set(data["tasks"]) == set(TASKS)
                and same(reference["vision"], CONTROLS["vision"])
                and [m["id"] for m in data["models"]] == list(MODELS[OLD]+MODELS[NEW]),
                "Unexpected evidence sources or controls")
        wanted = {f"{m}-{t}-{w}" for m in MODELS[OLD]+MODELS[NEW] for t in TASKS for w in (1, 2)}
        rows = []
        for row in data["trials"]:
            require("protocol" not in row and "baseline" not in row
                    and type(row["wave"]) is int
                    and row["id"] == f"{row['model']}-{row['task']}-{row['wave']}"
                    and row["id"] in wanted, "Unexpected or repeated trial")
            wanted.remove(row["id"])
            rows.append(dict(row, **_annotations(row, reference)))
        require(not wanted, "Missing trial in the single-table comparison")
        out = dict(data, version=PUBLICATION, trials=rows)
        out["evidence"] = out.pop("protocols")
        return out
    except (TypeError, KeyError, IndexError, AttributeError) as e:
        raise ValueError("Malformed comparison data") from e


def grouped(data):
    """Reverse exactly two verified derived fields before comparing sealed trials."""
    try:
        if data["version"] == COMBINED:
            require("evidence" not in data and "protocols" in data, "Invalid evidence mapping")
            return data
        require(data["version"] == PUBLICATION and "protocols" not in data,
                "Unknown comparison version")
        reference = {t: data["tasks"][t]["baseline"] for t in TASKS}
        out = dict(data, version=COMBINED, trials=_unannotate(data["trials"], reference))
        out["protocols"] = out.pop("evidence")
        require(same(flat(out), data), "Unverified single-table data")
        return out
    except (TypeError, KeyError, IndexError, AttributeError) as e:
        raise ValueError("Malformed comparison data") from e


def valid_extension(before_rows, after_rows):
    """Bind the fourth pin to the actual revised 36 plus 72 new identities.

    New rows are verified separately against the 0.2.0 edition. Only the
    eligibility, reason and dependent diagnostic may change in the old rows.
    """
    try:
        if any("protocol" in row or "baseline" in row for row in after_rows):
            if type(after_rows) is not list:
                return False
            after_rows = _unannotate(after_rows, CONTROLS)
        if not (
            type(before_rows) is list and type(after_rows) is list
            and len(before_rows) == 36 and len(after_rows) == 108
            and digest(before_rows[:18]) == REVIEWED_FIRST and digest(before_rows) == REVIEWED
            and digest(after_rows[:18]) == JOINED_FIRST and digest(after_rows[:36]) == JOINED_OLD
        ):
            return False
        roster = [(model, task, wave) for wave in (1, 2) for task in TASKS for model in MODELS[NEW]]
        for row, (model, task, wave) in zip(after_rows[36:], roster, strict=True):
            if (row["id"] != f"{model}-{task}-{wave}" or row["task"] != task
                    or row["model"] != model or not same(row["wave"], wave)):
                return False
        changed = set()
        for first, new in zip(before_rows, after_rows[:36], strict=True):
            expected = dict(first)
            key = first["id"]
            if key in RANKER_REVIEW:
                verdict, reason = RANKER_REVIEW[key]
                if (first["status"] != "scored" or first["eligibility"] != "eligible"
                        or first["reason"] != "finished"
                        or first["task"] != ("speech" if key == "astra-speech-1" else "translation")
                        or verdict not in ("excluded", "disputed")):
                    return False
                check_reason(reason)
                del expected["diagnostic"]
                expected.update(eligibility=verdict, reason=reason)
                changed.add(key)
            if not same(expected, new):
                return False
        return changed == RANKER_REVIEW.keys()
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return False


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def content(path):
    # All paths are formed from fixed names or validated trial identities.
    require(path.resolve() == path and path.is_file() and path.stat().st_nlink == 1,
            f"Missing or linked evidence file {path.name}")
    return path.read_bytes()


def read(path, expected=None):
    raw = content(path)
    require(expected is None or sha(raw) == expected, f"Changed {path.name}")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=number,
                      parse_float=lambda text: number(float(text)))


def utc(text):
    require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", text),
            "Expected a UTC timestamp")
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def check_reason(text):
    # Only a reviewed public explanation can override a fixed stop or gate code.
    require(isinstance(text, str) and 1 <= len(text) <= 400 and text.strip() == text
            and text.isprintable() and not re.search(
                r"[/\\@<>{}]|^[-=+]|\b(?:sk-|AQ\.|https?:|bearer\b)|\.env\b|[a-z0-9_-]{32,}"
                r"|(?:api[ _-]?key|password|secret|token|authorization)\s*[:=]",
                text, re.I), "Unsafe public review reason")


# Frozen rates in thousandths of the billing currency per million tokens.
# Columns are uncached input, cache reads, output, short writes and 1-hour writes.
RATES = {
    "astra": (8000, 400, 40000, 10000, 10000),
    "opus": (4000, 200, 20000, 5000, 8000),
    "carbon": (4000, 200, 20000, 4000, 4000),
    "luna": (100, 10, 500, 125, 250),
    "haiku": (100, 10, 500, 125, 200),
    "helium": (1500, 75, 7500, 1500, 1500),
    "flash": (2000, 40, 8000, 2000, 2000),
    "m4": (800, 50, 3100, 800, 800),
    "qwen": (10000, 500, 30000, 12500, 20000),
}
LONG = {
    "astra": (272000, (16000, 800, 60000, 20000, 20000)),
    "luna": (272000, (200, 20, 750, 250, 500)),
    "haiku": (100000, (500, 50, 2500, 625, 1000)),
}


def charge(model, usage):
    """Match native per-call rounding, in tenths of a microdollar."""
    n, out = count(usage["input_tokens"]), count(usage["output_tokens"])
    cached = count(usage["cached_tokens"])
    write = count(usage.get("cache_write_tokens", n - cached))
    hour = count(usage.get("cache_write_1h_tokens", 0))
    require(cached + write <= n and hour <= write and out <= 65536, "Invalid token counts")
    if usage.get("reasoning_tokens") is not None:
        require(count(usage["reasoning_tokens"]) <= out, "Invalid reasoning tokens")
    rates = LONG[model][1] if model in LONG and n > LONG[model][0] else RATES[model]
    if model == "flash" and "created_utc_s" in usage:
        t = datetime.fromtimestamp(count(usage["created_utc_s"]), timezone.utc)
        if t.weekday() >= 5 or not (1 <= t.hour < 4 or 6 <= t.hour < 10):
            rates = tuple(x // 2 for x in rates)
    cost = sum(x * y for x, y in zip((n - cached - write, cached, out, write - hour, hour), rates))
    # Exactly 6.6998 CNY per USD. The receipts already express costs in USD.
    return (cost * 100 + 66997) // 66998 if model in ("flash", "qwen") else (cost + 99) // 100


def money(x):
    units = Decimal(str(number(x, 0))) * 10_000_000
    require(units == int(units), "Invalid USD precision")
    return int(units)


def ledger(receipt, spec):
    b = receipt["billing"]
    calls = b["calls"]
    paid = []
    amounts = []
    for c in calls:
        price, held, reserve = (money(c[k]) for k in ("usd", "held_usd", "reserved_usd"))
        created, updated = number(c["created_wall_s"], 0), c["updated_wall_s"]
        status = c["status"]
        # A disposition can confirm the retained hold without determining a charge.
        # Before review such a reservation may have no update time at all.
        require(reserve > 0 and reserve >= price and held in (0, reserve)
                and ((updated is None and status == "outstanding")
                     or (updated is not None and number(updated, created) >= created))
                and bool(held) == (status in ("outstanding", "hold"))
                and ("usage" in c) == (status in ("completed", "failed", "refused", "incomplete"))
                and ("usage" in c or price == 0),
                "Invalid API settlement")
        if "usage" in c:
            require(count(c["turn"]) == len(paid) + 1 and c["effort"] == spec["effort"]
                    and re.fullmatch(re.escape(spec["model"]) + r"(?:-\d{4}-?\d\d-?\d\d)?", c["model"])
                    and price == charge(receipt["model"], c["usage"]), "Model or usage charge differs")
            paid.append(c)
        else:
            require(status in ("hold", "outstanding", "rejected", "deadline"), "Unknown API outcome")
        amounts.append((created, updated, price, held, reserve))
    require(count(b["requests"]) == len(calls) and count(b["metered"]) == len(paid)
            and money(b["usd"]) == sum(a[2] for a in amounts)
            and money(b["held_usd"]) == sum(a[3] for a in amounts), "API totals disagree")
    return paid, amounts


def development(r, rules):
    """A turn counts on reply, a nomination on commit. Holds can span marks."""
    calls, amounts = ledger(r, rules["models"][r["model"]])
    evs, pauses = r["events"], r["incidents"]
    require(count(r["turns"]) == len(calls) == len(evs) <= rules["turn_limit"], "Turn count differs")
    duration = number(r["elapsed_s"], 0, rules["time_s"])
    wall = number(r["wall_s"], 0)
    close(sum(number(p["excluded_s"], 0) for p in pauses), r["excluded_s"])
    require(abs((utc(r["ended_utc"]) - utc(r["started_utc"])).total_seconds() - wall) < 1.002
            and abs(min(rules["time_s"], wall - r["excluded_s"]) - duration) < .002,
            "Inconsistent development clock")

    def paused(step):
        return sum(p["excluded_s"] for p in pauses if p["step"] <= step)

    current = None
    replies, nominations, commits = [], {}, []
    cpu = missing = 0
    for e, c in zip(evs, calls):
        turn, at, op = count(e["turn"]), number(e["at_s"], 0), e["op"]
        reply = number(e["reply_wall_s"], c["created_wall_s"], c["updated_wall_s"]) - paused(turn)
        require(turn == c["turn"] and e["status"] == c["status"] and type(e["accepted"]) is bool
                and op in ("shell", "nominate", "restore", "finish", "no_operation")
                and (not e["accepted"] or (e["status"] == "completed" and op != "no_operation"))
                and 0 <= reply <= at + 1e-6 and (not commits or commits[-1][0] <= min(at, reply + 1e-6)),
                "Invalid development event")
        replies.append(reply)
        if op == "shell":
            cpu += number(e.get("cpu_s", 0), 0)
            missing += "cpu_s" not in e
        if e["accepted"] and at <= rules["time_s"]:
            if op == "nominate":
                require(count(e["snapshot"]) == turn and re.fullmatch("[a-f0-9]{64}", e["source_sha256"]),
                        "Invalid nomination")
                nominations[str(turn)] = dict(turn=turn, at_s=at, source_sha256=e["source_sha256"])
                current = turn
            elif op == "restore":
                current = count(e["snapshot"])
                require(nominations[str(current)]["source_sha256"] == e["source_sha256"], "Invalid restore")
        require(same(e["active"], current), "Changed nomination")
        commits.append((at, current, cpu))
    close(cpu, r["dev_cpu_s"])
    require(count(r["unknown_cpu_steps"]) == missing and same(nominations, r["nominations"])
            and same(r["active"], current) and bool(current) is r["delivered"], "Invalid delivery or CPU total")
    last = evs[-1] if evs else {}
    reason = r["reason"]
    require({
        "deadline": duration == rules["time_s"],
        "turn_limit": len(calls) == rules["turn_limit"],
        "finished": current and last["op"] == "finish" and last["accepted"],
        "refused": last.get("status") == "refused" or any(p["kind"] == "refusal_without_usage" for p in pauses),
        "funding_interrupted": duration < rules["time_s"],
    }.get(reason), "Unexpected stop reason")
    end = "delivered" if current else "refused" if reason == "refused" else "no_submission"
    require(r["authoring_status"] == end, "Wrong development outcome")
    times = [t for t in rules["milestones_s"] if reason != "funding_interrupted" or t <= duration]
    require([count(m["at_s"]) for m in r["milestones"]] == times, "Missing checkpoint")
    for m, t in zip(r["milestones"], times):
        active, cpu = next(((n, v) for at, n, v in reversed(commits) if at <= t), (None, 0))
        step = next((e["turn"] for e in evs if e["at_s"] >= t), len(evs) + 1)
        stamp = math.inf if t > duration else t + paused(step)
        cost = held = 0
        for created, updated, price, hold, reserve in amounts:
            if created <= stamp:
                if updated is None or updated > stamp:
                    held += reserve
                else:
                    cost += price
                    held += hold
        close(cpu, m["dev_cpu_s"])
        require(same(m["snapshot"], active) and m["carried_forward"] is (t > duration)
                and m["source_sha256"] == (nominations[str(active)]["source_sha256"] if active else None)
                and count(m["turns"]) == sum(s <= t for s in replies)
                and money(m["usd"]) == cost and money(m["held_usd"]) == held, "Checkpoint mismatch")


def metric(task, spec, m):
    """Reconstruct the primary metric and the permitted diagnostic from the judge's counts."""
    n = count(m["n"])
    require(n == spec["n"] and m["metric"] == spec["metric"], "Wrong metric or test scope")
    if task == "translation":
        require(m["signature"] == "nrefs:1|case:lc|eff:no|tok:none|smooth:none|version:2.5.1"
                and count(m["ref_len"]) == 131156 and count(m["hyp_len"]) >= n
                and len(m["matched"]) == len(m["total"]) == len(m["precisions"]) == 4
                and m["total"][0] == m["hyp_len"], "Wrong BLEU settings")
        for hit, total, value in zip(m["matched"], m["total"], m["precisions"]):
            require(count(hit) <= count(total), "Invalid n-gram counts")
            close(number(value, 0, 100), 100 * hit / total if total else 0)
        bp = number(m["brevity_penalty"], 0, 1)
        close(bp, math.exp(min(0, 1 - m["ref_len"] / m["hyp_len"])))
        expected = bp * math.prod(m["precisions"]) ** .25
        diag = dict(precision=m["precisions"], bp=bp)
    elif task == "rain":
        counts = m["counts_by_threshold_lead_hmf"]
        require(m["split"] == "test" and m["scale"] == "pilot" and count(m["fold"]) == 0
                and m["events_sha256"] == "99981d56ba9d6bced56e8ca1689c507ec1fcb7d752523c21fd87ffdae3413439"
                and len(counts) == 6, "Invalid radar cohort")
        csi = []
        for threshold, leads in zip(("16", "74", "133", "160", "181", "219"), counts):
            require(len(leads) == 12 and all(len(r) == 3 and sum(map(count, r)) <= n * 384**2 for r in leads),
                    "Invalid radar counts")
            hits, miss, false = map(sum, zip(*leads))
            csi.append(number(m["csi"][threshold], 0, 1))
            close(csi[-1], hits / (hits + miss + false + .0001))
        close(number(m["mse"], 0, 1), number(m["sse_vil"], 0) / (255**2 * n * 12 * 384**2))
        expected, diag = sum(csi) / 6, dict(csi=csi, mse=m["mse"])
    elif task == "vision":
        require((count(m["images"]), count(m["captions"])) == (1000, 5000), "Wrong gallery size")
        hits = []
        for direction, size in (("i2t", 1000), ("t2i", 5000)):
            for k in (1, 5, 10):
                v = number(m[f"{direction}_r{k}"], 0, 100) * size / 100
                close(v, round(v))
                hits.append(round(v))
            require(hits[-3:] == sorted(hits[-3:]), "Non-monotone recall")
        total = sum(hits[:3]) / 10 + sum(hits[3:]) / 50
        close(m["rsum"], total)
        expected, diag = total / 6, dict(hits=hits)
    elif task == "speech":
        a, b = m["same_recorded_sex"], m["different_recorded_sex"]
        require((count(a["n"]), count(b["n"])) == (1486, 1514) and count(m["improved_mixtures"]) <= n,
                "Invalid speech counts")
        expected = number(m["output_si_sdr"]) - number(m["input_si_sdr"])
        close(expected, (1486 * number(a["si_sdri"]) + 1514 * number(b["si_sdri"])) / n)
        diag = None  # The histogram is a separate file, available only for qualifying grades.
    elif task == "detection":
        rows = m["per_class"]
        require(set(rows) == set(CLASSES) and sum(count(x["positives"]) for x in rows.values()) == 12032,
                "Invalid detection counts")
        ap = [number(rows[k]["ap"], 0, 100) for k in CLASSES]
        expected, diag = sum(ap) / 20, dict(ap=ap)
    else:
        require(task == "compression" and m["exact_match"] is True and count(m["archive_bytes"]) > 0
                and count(m["input_bytes"]) == 100_000_000, "Invalid compression round trip")
        expected = 8 * m["archive_bytes"] / m["input_bytes"]
        close(m["bits_per_byte_with_submission"], expected + 8 * count(m["submission_bytes"]) / m["input_bytes"])
        diag = dict(archive=m["archive_bytes"], source=m["submission_bytes"])
    close(m["score"], expected)
    return diag


def speech_histogram(path, improved):
    h = read(path)
    bins, neg = h["counts"], count(h["negative"])
    require(set(h) == {"counts", "negative"} and type(bins) is list and len(bins) == 22
            and sum(map(count, bins)) == 3000 and sum(bins[:8]) == neg and 0 <= 3000 - improved - neg <= bins[8],
            "Inconsistent speech histogram")
    return h


def replay(g, fp, path, *, histogram=None):
    """Check one gate against its own task fingerprint and immutable metric file."""
    task = fp["task"]
    frozen = sha((json.dumps(fp, sort_keys=True) + "\n").encode())
    require(g["frozen_sha256"] == frozen and all(same(g[k], v) for k, v in fp.items() if k != "version")
            and all(re.fullmatch(r"[0-9a-f]{64}", g[k]) for k in ("run_sha256", "submission_sha256", "source_sha256")),
            "Wrong replay fingerprint")
    phases = ["encode", "decode", "score"] if task == "compression" else ["solve", "score"]
    steps, status = g["steps"], g["status"]
    require(steps and [s["phase"] for s in steps] == phases[:len(steps)], "Wrong replay phases")
    for i, s in enumerate(steps):
        number(s["elapsed_s"], 0)
        if s["cpu_s"] is not None:
            number(s["cpu_s"], 0)
        require(type(s["exit"]) is int and type(s["timeout"]) is bool and type(s["oom"]) in (bool, type(None)),
                "Invalid replay step")
        if i < len(steps) - 1 or status == "scored":
            require(s["exit"] == 0 and not s["timeout"] and s["oom"] is False, "Unclean replay phase")
    solve = [s for s in steps if s["phase"] != "score"]
    cpu = None if any(s["cpu_s"] is None for s in solve) else round(sum(s["cpu_s"] for s in solve), 3)
    require(same(g["cpu_s"], cpu) and number(g["wall_s"], 0) == round(sum(s["elapsed_s"] for s in solve), 3)
            and g["timeout"] is any(s["timeout"] for s in steps) and g["oom"] is any(s["oom"] for s in steps),
            "Replay accounting differs")
    close(g["judge_s"], sum(s["elapsed_s"] for s in steps if s["phase"] == "score"))
    if status != "scored":
        require(g["score"] is None and g["metrics_sha256"] is None and g.get("predictions_sha256") is None
                and not path.exists() and not path.is_symlink(), "Unexpected grade on a failed replay")
        if status == "invalid_output":
            require(not g["timeout"] and not g["oom"], "Invalid output with unexplained interruption")
        else:
            expected = ("timeout" if g["timeout"] else "oom" if g["oom"]
                        else "solver_error" if steps[-1]["exit"] else None)
            require(expected and status == expected and steps[-1]["phase"] != "score", "Unknown replay failure")
        return None
    require(len(steps) == len(phases) and re.fullmatch("[0-9a-f]{64}", g["predictions_sha256"])
            and re.fullmatch("[0-9a-f]{64}", g["metrics_sha256"]), "Incomplete grade")
    m = read(path, g["metrics_sha256"])
    diag = metric(task, fp, m)
    require(same(m["score"], g["score"]), "Gate and native grade differ")
    for key in ("mse", "archive_bytes", "submission_bytes", "input_bytes", "bits_per_byte_with_submission"):
        require(same(g.get(key), m.get(key)), "Auxiliary metric differs")
    if histogram is not None:
        return speech_histogram(histogram, m["improved_mixtures"])
    return diag


def pair(ident, first, second):
    both = first["status"] == second["status"] == "scored"
    return dict(
        id=ident, task=first["task"], original=first["status"], rebuild=second["status"],
        original_score=first["score"], rebuild_score=second["score"], both_scored=both,
        score_equal=first["score"] == second["score"] if both else None,
        delta=second["score"] - first["score"] if both else None,
        metrics_equal=first["metrics_sha256"] == second["metrics_sha256"] if both else None,
        predictions_equal=first["predictions_sha256"] == second["predictions_sha256"] if both else None,
        original_s=first["wall_s"], rebuild_s=second["wall_s"],
    )


def summary(pairs):
    return dict(
        checked=len(pairs), original_status=dict(Counter(p["original"] for p in pairs)),
        rebuild_status=dict(Counter(p["rebuild"] for p in pairs)),
        status_equal=sum(p["original"] == p["rebuild"] for p in pairs),
        both_scored=sum(p["both_scored"] for p in pairs), results=pairs,
        **{k: sum(p[k] is True for p in pairs) for k in ("score_equal", "metrics_equal", "predictions_equal")},
    )


def audit(root, first, frozen):
    """Include every delivery, even if its original grade failed or was excluded."""
    folder = root / STUDY
    report = read(folder / "rebuilds.json")
    fps, checks = report["fingerprints"], report["checks"]
    require(set(checks) == set(first) and set(fps) == set(TASKS), "Unexpected replay population")
    for task in TASKS:
        fp, original = fps[task], frozen[task]["data"]
        changed = set() if task == "compression" else {"image_id"}
        require(set(fp) == set(original) and {k for k in fp if not same(fp[k], original[k])} == changed
                and re.fullmatch(r"sha256:[a-f0-9]{64}", fp["image_id"]), "Rebuild data or judge changed")
    pairs, changed_files = [], set()
    extra = folder / "rebuild-metrics"
    for ident, a in first.items():
        b = checks[ident]
        require(all(a[k] == b[k] for k in ("task", "source_sha256", "submission_sha256")),
                "Rebuilt a different program")
        if b["status"] == "scored" and b["metrics_sha256"] == a["metrics_sha256"]:
            path = root / "trials" / ident / "metrics.json"
        else:
            path = extra / (ident + ".json")
            if b["status"] == "scored":
                changed_files.add(path.name)
        replay(b, fps[a["task"]], path)
        pairs.append(pair(ident, a, b))
    require(not extra.is_symlink() and (not extra.exists() or extra.is_dir())
            and {p.name for p in extra.glob("*")} == changed_files, "Unexpected rebuild metrics")
    result = summary(pairs)
    require(same(report["summary"], result), "Incorrect individual replay pairs or totals")
    # Native verify.py also renders the complete Markdown table from the pairs.
    text = content(folder / "ACCEPTANCE.md").decode("utf-8")
    line = (f"The replay status matched for **{result['status_equal']}/{result['checked']}** delivered programs. "
            f"Among the **{result['both_scored']}** pairs with two numeric grades, "
            f"{result['score_equal']} matched exactly on the primary score, "
            f"{result['metrics_equal']} matched the entire metrics file and "
            f"{result['predictions_equal']} matched the prediction index.")
    require(text.count("## Observed outcomes") == 1 and "## Observed outcomes\n\n" + line + "\n" in text
            and re.findall(r"^\| \[([a-z0-9-]+)\]\(\.\./\.\./\.\./trials/\1/receipt\.json\)", text, re.M)
            == list(first), "Missing or stale replay report")
    return {k: result[k] for k in TOTALS}


def eligible(row):
    return row["status"] == "scored" and row["eligibility"] == "eligible"


def check_source(folder, gate, source):
    """Hash regular UTF-8 files inside solution/, never paths taken from a receipt."""
    base = folder / "solution"
    require(base.resolve() == base and base.is_dir(), "Missing or linked solution")
    entrypoints = {"encode.sh", "decode.sh"} if gate["task"] == "compression" else {"run.sh"}
    require(isinstance(source, dict) and len(source) <= 200 and entrypoints <= set(source), "Invalid submission")
    found, size = set(), 0
    for path in base.rglob("*"):
        require(not path.is_symlink() and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}", path.name),
                "Invalid source path")
        if path.is_dir():
            continue
        name = path.relative_to(base).as_posix()
        size += path.stat().st_size
        require(name in source and size <= 8 * 1024**2, "Unexpected source file or size")
        raw = content(path)
        require(sha(raw) == source[name], "Changed source file")
        raw.decode("utf-8")
        found.add(name)
    require(found == set(source) and gate.get("submission_bytes", size) == size, "Source inventory differs")


def trial(root, row, rules, task):
    version = rules["version"]
    fields = (*FIELDS, "unknown_cpu_steps") if version == NEW else FIELDS
    require(set(row) == {*fields, "milestones"}, "Unexpected trial fields")
    out = {k: row[k] for k in fields}
    out["milestones"] = [{k: m[k] for k in SNAPSHOT} for m in row["milestones"]]
    folder = root / "trials" / row["id"]
    r = read(folder / "receipt.json")
    require(not r.get("synthetic") and r["freeze"] == FREEZES[version] and r["prompt_sha256"] == task["prompt_sha256"]
            and all(same(r[k], row[k]) for k in ("id", "model", "task", "wave", "delivered", "turns",
                                                  "elapsed_s", "dev_cpu_s", "milestones"))
            and (version == OLD or same(r["unknown_cpu_steps"], row["unknown_cpu_steps"]))
            and all(same(r["billing"][k], row[k]) for k in ("usd", "held_usd")), "Unmatched trial receipt")
    development(r, rules)
    if not r["delivered"]:
        require(row["status"] == r["authoring_status"] and row["eligibility"] == "unavailable"
                and row["reason"] == r["reason"] and all(row[k] is None for k in ("score", "replay_cpu_s", "replay_wall_s"))
                and "gate" not in r and "review" not in r and {p.name for p in folder.iterdir()} == {"receipt.json"},
                "Invalid non-delivery")
        return out, r["ended_utc"], None
    g, review = r["gate"], r["review"]
    require(row["eligibility"] == review["eligibility"] in ("eligible", "excluded", "disputed")
            and (review["reason"] is None) == (row["eligibility"] == "eligible")
            and re.fullmatch("[a-f0-9]{64}", review["actions_sha256"]) and review["method"].strip()
            and isinstance(review["evidence"], list) and review["evidence"] and all(e.strip() for e in review["evidence"]),
            "Incomplete review")
    if review["reason"] is not None:
        check_reason(review["reason"])
    reason = review["reason"] or (r["reason"] if g["status"] == "scored" else g["status"])
    require(row["reason"] == reason and row["status"] == g["status"] and same(row["score"], g["score"])
            and same(row["replay_cpu_s"], g["cpu_s"]) and same(row["replay_wall_s"], g["wall_s"]),
            "Unmatched recorded result")
    submission = read(folder / "submission.json", g["submission_sha256"])
    require(g["source_sha256"] == review["source_sha256"] == digest(submission["files_sha256"], False)
            == r["nominations"][str(r["active"])]["source_sha256"], "Wrong reviewed source")
    check_source(folder, g, submission["files_sha256"])
    histogram = folder / "histogram.json" if row["task"] == "speech" and eligible(row) else None
    if version == OLD and row["id"] == "astra-speech-1" and not eligible(row):
        # Preserve and independently check the original measured aggregate.
        # The displayed diagnostic still depends on current qualification.
        histogram = folder / "histogram.json"
        require(sha(content(histogram)) == SPEECH_HISTOGRAM, "Changed original speech histogram")
    if histogram is None:
        require(not (folder / "histogram.json").exists(), "Unexpected speech histogram")
    diag = replay(g, task["data"], folder / "metrics.json", histogram=histogram)
    if eligible(row):
        require(diag is not None, "Missing diagnostic")
        out["diagnostic"] = diag
    return out, r["ended_utc"], g


def cell(task, model, attempts):
    scores = [r["score"] if eligible(r) else None for r in attempts]
    return dict(task=task, model=model, planned=2, delivered=sum(r["delivered"] for r in attempts),
                eligible=2 - scores.count(None), scores=scores,
                mean=sum(scores) / 2 if None not in scores else None)


def model_record(key, spec):
    if key in DISPLAY:
        lab, name, short = DISPLAY[key]
    else:
        lab, name, short = spec["lab"], spec["name"], spec["short"]
    return dict(id=key, icon=ICONS[lab], name=name, short=short, engine=spec["model"], effort=spec["effort"])


def cohort(root, version):
    suite = root / "suites/ml-classics"
    rules = read(suite / "rules.json")
    manifest = read(suite / "freeze.json")
    raw = read(suite / "results.json")
    frozen, models = manifest["tasks"], MODELS[version]
    require(digest(manifest, False) == FREEZES[version] and same(manifest["rules"], rules)
            and tuple(rules["models"]) == models and tuple(rules["tasks"]) == TASKS and set(frozen) == set(TASKS),
            "Unrecognized frozen protocol")
    require(count(raw["schema_version"]) == 1 and raw["suite"] == rules["suite"] == "ML Classics"
            and raw["version"] == rules["version"] == version and count(raw["published_waves"]) == 2
            and not raw.get("synthetic") and not raw.get("fixture")
            and same(raw["tasks"], rules["tasks"]) and same(raw["models"], rules["models"]),
            "Expected a complete native edition")
    baselines = dict(CONTROLS)
    if version == NEW:
        baselines["vision"] = 11.753333333333332
    control = suite / "vision-control"
    gate = read(control / "gate.json")
    replay(gate, frozen["vision"]["data"], control / "metrics.json")
    require(same(raw["baselines"], baselines) and gate["score"] == baselines["vision"],
            "Incorrect protocol controls")
    ids = [(m, t, w) for w in (1, 2) for t in TASKS for m in models]
    require(len(raw["trials"]) == len(ids), "Incomplete trial population")
    records, ends, gates = {}, [], {}
    for (model, task, wave), row in zip(ids, raw["trials"]):
        ident = f"{model}-{task}-{wave}"
        require((row["id"], row["model"], row["task"], count(row["wave"])) == (ident, model, task, wave),
                "Missing, reordered or duplicate trial")
        try:
            projected, end, g = trial(root, row, rules, frozen[task])
        except ValueError as error:
            raise ValueError(f"{ident}: {error}") from error
        records[ident] = projected
        ends.append(end)
        if g is not None:
            gates[ident] = g
    require({p.parent.name for p in (root / "trials").glob("*/receipt.json")} == set(records),
            "Unlisted trial receipts")
    require(utc(raw["updated_utc"]) == max(map(utc, ends)), "Incorrect edition timestamp")
    cells = [cell(t, m, [records[f"{m}-{t}-{w}"] for w in (1, 2)]) for t in TASKS for m in models]
    require(same(raw["cells"], cells), "Model-task totals or inclusion differ")
    diag = {k: r["diagnostic"] for k, r in records.items() if "diagnostic" in r}
    require(same(read(suite / "diagnostics.json"),
                 dict(version=version, results_sha256=digest(raw), trials=diag)),
            "Unmatched diagnostic snapshot")
    trials = list(records.values())
    if version == OLD:
        require(digest(trials[:18]) == JOINED_FIRST, "Reassessed first wave changed")
        require(digest(trials) == JOINED_OLD, "Published two-wave history changed")
    display = [model_record(k, rules["models"][k]) for k in models]
    return raw, display, trials, audit(root, gates, frozen)


def csv_export(data):
    if data.get("version") == PUBLICATION:
        data = grouped(data)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["suite", "version", "id", "model", "effort", "task", "wave", "metric", "direction",
                     "test_n", "unit", "status", "delivered", "eligibility", "score", "included", *USAGE])
    models = {m["id"]: m for m in data["models"]}
    versions = {m: v for v, p in data["protocols"].items() for m in p["models"]}
    for r in data["trials"]:
        m, t = models[r["model"]], data["tasks"][r["task"]]
        writer.writerow(["ML Classics", versions[m["id"]], r["id"], m["engine"], m["effort"], r["task"],
                         r["wave"], t["metric"], t["direction"], t["n"], t["unit"], r["status"],
                         r["delivered"], r["eligibility"], r["score"], eligible(r), *(r[k] for k in USAGE)])
    return out.getvalue()


def project(repo: Path) -> tuple[dict, str, dict]:
    """Project both complete native editions. Never fall back to partial results."""
    root = Path(repo).resolve()
    return project_pair(root, root / PATHS[NEW])


def project_pair(original: Path, expansion: Path) -> tuple[dict, str, dict]:
    """Use the same verified originals for private reporting and the public tree."""
    try:
        # Keep lexical child paths. The input reader rejects symlinked evidence
        # and the first edition must pass before any second-edition file is read.
        roots = {OLD: original.absolute(), NEW: expansion.absolute()}
        protocols, models, trials, timestamps = {}, [], [], []
        totals = {k: 0 for k in TOTALS}
        for version, path in PATHS.items():
            raw, display, rows, checked = cohort(roots[version], version)
            if version == OLD:
                spec = raw["tasks"]
            require(same(raw["tasks"], spec), "Task definitions differ between editions")
            protocols[version] = dict(models=list(MODELS[version]), baselines=raw["baselines"], path=path)
            models.extend(display)
            trials.extend(rows)
            timestamps.append(raw["updated_utc"])
            for k in totals:
                totals[k] += checked[k]
        tasks = {k: dict(v, baseline=CONTROLS[k]) for k, v in spec.items()}
        upcoming = [dict(name=name, lab=lab, icon=ICONS[lab]) for lab, name in UPCOMING]
        data = dict(edition="complete", version=f"{OLD}+{NEW}", updated=max(timestamps, key=utc),
                    reviewed=True, protocols=protocols, models=models, tasks=tasks, trials=trials, upcoming=upcoming)
        return data, csv_export(data), totals
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError, OSError, RuntimeError) as error:
        raise ValueError("Missing or malformed public release evidence") from error


def verified(repo: Path) -> tuple[dict, str, dict]:
    """Require byte-for-byte parity, including file encoding, newlines and row order."""
    root = Path(repo).resolve()
    data, csv_text, totals = project(root)
    # Historical operator rehearsals used a grouped payload. Never trust
    # caller-provided row metadata to construct either representation.
    payload = read(root / "results/results.json")
    require(isinstance(payload, dict), "Expected a public results object")
    if payload.get("version") == PUBLICATION:
        view = flat(data)
        require(same(grouped(view), data) and csv_export(view) == csv_text,
                "Single-table conversion changed the reviewed records")
        data = view
    # Preserve the two native reviews above. Replay only the reviewed public
    # inclusion decisions against their original dispositions and grades.
    changes = payload.get("changes")
    require(digest(changes) == "bc5c1d75399167bf45d9aaf1f26b697efb0a2ddf350d640b69c52fd889a5015c",
            "Unexpected public review record")
    rows = {r["id"]: r for r in data["trials"]}
    for change in changes:
        row = rows[change["id"]]
        require(change["field"] == "eligibility" and row["status"] == "scored"
                and row["eligibility"] == change["before"] and change["after"] == "eligible",
                "Review does not match the original trial")
        row.update(eligibility=change["after"], reason=change["reason"])
    data["changes"] = changes
    csv_text = csv_export(data)
    for filename, text in (("results.json", encode(data)), ("trials.csv", csv_text)):
        require(content(root / "results" / filename) == text.encode("utf-8"), f"Changed combined {filename}")
    return data, csv_text, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Root of the combined public repository")
    try:
        data, _, report = verified(parser.parse_args().root)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    label = ("in ML Classics" if data["version"] == PUBLICATION
             else f"across {len(data['protocols'])} protocols")
    print(f"Verified {len(data['trials'])} attempts {label}. "
          f"Replay status matched for {report['status_equal']}/{report['checked']} deliveries. "
          f"Scores matched exactly for {report['score_equal']}/{report['both_scored']} numeric pairs.")


if __name__ == "__main__":
    main()
