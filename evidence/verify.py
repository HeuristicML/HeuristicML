"""Verify the historical HeuristicML evidence in place with Python 3.10+.

Only read files in this bundle. Never import submitted code, run a solver,
retrieve data or require credentials. See README.md for the limits of this check.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent
# An independent copy of this verifier can check a regenerated manifest.
# Hash only the frozen pilot, generations and diagnostics file digest map.
DATA_SHA256 = "d1bf814d819d040fe5fb3177223c17d1895c863a197a440aad051892c24286fd"
TASKS = {
    "compression": ("bits_per_byte", 1, 30, 18),
    "detection": ("VOC2007 mAP@0.5 (%)", 4952, 34, 30),
    "rain": ("CSI-M", 256, 30, 25),
    "speech": ("SI-SDRi (dB)", 3000, 34, 30),
    "translation": ("BLEU", 6750, 30, 26),
    "vision": ("mean_recall_pct", 6000, 34, 28),
}
MODELS = {
    "51": ("gpt-5.1-2025-11-13", "high"),
    "54": ("gpt-5.4-2026-03-05", "xhigh"),
    "63": ("gpt-6.3-astra", "max"),
}
PILOT = sorted([f"{task}-01" for task in TASKS] + [
    "detection-02", "detection-03", "speech-02", "translation-02", "vision-02",
])
EXCLUSIONS = {"detection-01", "speech-02", "speech-51", "speech-54"}
THRESHOLDS = ("16", "74", "133", "160", "181", "219")
COUNTS = "counts_by_threshold_lead_hmf"
TOKENS = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens")


def position(task, version):
    if version == "63":
        return f"{task}-01"
    if task == "compression" and version == "54":
        return "compression_2-54"
    return f"{task}-{version}"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    check(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), message)


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_hash(value):
    check(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "Invalid SHA-256")


def check_inventory(root):
    path = root / "manifest.json"
    check(path.is_file() and not path.is_symlink(), "Missing or linked manifest")
    index = read(path)
    check(index["format"] == "heuristicml.history.v1", "Unrecognized evidence format")
    files = {"README.md", "verify.py"}
    for group in ("pilot", "generations", "diagnostics"):
        folder = root / group
        check(folder.is_dir() and not folder.is_symlink(), f"Missing or linked folder {group}")
        for path in folder.rglob("*"):
            check(not path.is_symlink(), "Unexpected link in bundle")
            if not path.is_dir():
                files.add(path.relative_to(root).as_posix())
    check(files == set(index["sha256"]), "Evidence inventory changed")
    for name in sorted(files):
        path = root / name
        check(path.is_file() and not path.is_symlink() and digest(path.read_bytes()) == index["sha256"][name],
              f"File digest mismatch for {name}")
    data = {k: v for k, v in index["sha256"].items() if "/" in k}
    return digest(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())


def check_rain(metrics):
    # Earthformer mode 0 pools counts over leads before taking the six ratios.
    counts = metrics[COUNTS]
    check(len(counts) == 6 and all(len(row) == 12 for row in counts), "Wrong SEVIR grid")
    for row in counts:
        for cell in row:
            check(len(cell) == 3 and all(type(v) is int and v >= 0 for v in cell)
                  and sum(cell) <= metrics["n"] * 384 ** 2, "Invalid SEVIR pixel counts")
    values = []
    for threshold, row in zip(THRESHOLDS, counts):
        value = sum(c[0] for c in row) / (sum(map(sum, row)) + 1e-4)
        close(metrics["csi"][threshold], value, "CSI differs from counts")
        values.append(value)
    for lead, cells in enumerate(zip(*counts), 1):
        value = sum(c[0] / (sum(c) + 1e-4) for c in cells) / 6
        close(metrics["csi_m_by_lead_minutes"][str(lead * 5)], value, "Lead CSI differs")
    close(metrics["score"], sum(values) / 6, "Wrong pooled CSI-M")
    close(metrics["mse"], metrics["sse_vil"] / (metrics["n"] * 12 * 384**2 * 255**2),
          "Wrong normalized MSE")


def check_grade(task, m, source_bytes, n=None):
    metric, size, _, _ = TASKS[task]
    check((m["metric"], m["n"]) == (metric, n or size), f"Wrong {task} metric or denominator")
    if task == "rain":
        check_rain(m)
        return
    if task == "compression":
        check(m["input_bytes"] == 100_000_000 and m["exact_match"] is True and m["archive_bytes"] > 0
              and m["submission_bytes"] == source_bytes, "Invalid reconstruction or source size")
        value = 8 * m["archive_bytes"] / m["input_bytes"]
        close(m["bits_per_byte_with_submission"], value + 8 * source_bytes / m["input_bytes"],
              "Invalid source-inclusive rate")
    elif task == "translation":
        check(m["signature"] == "nrefs:1|case:lc|eff:no|tok:none|smooth:none|version:2.5.1"
              and len(m["matched"]) == len(m["total"]) == 4 and m["total"][0] == m["hyp_len"],
              "Wrong BLEU convention")
        bp = math.exp(min(0, 1 - m["ref_len"] / m["hyp_len"]))
        close(m["brevity_penalty"], bp, "Wrong BLEU brevity penalty")
        value = 100 * bp * math.prod(h / total for h, total in zip(m["matched"], m["total"])) ** 0.25
    elif task == "speech":
        value = m["output_si_sdr"] - m["input_si_sdr"]
        groups = [m[k] for k in ("same_recorded_sex", "different_recorded_sex")]
        check(sum(q["n"] for q in groups) == size, "Speech subgroup counts differ")
        close(sum(q["si_sdri"] * q["n"] for q in groups) / size, value, "Speech subgroup scores differ")
    elif task == "vision":
        check((m["images"], m["captions"]) == (1000, 5000), "Wrong gallery size")
        total = sum(m[f"{d}_r{k}"] for d in ("i2t", "t2i") for k in (1, 5, 10))
        close(m["rsum"], total, "Wrong recall sum")
        value = total / 6
    else:
        check(len(m["per_class"]) == 20, "Wrong VOC category count")
        value = sum(q["ap"] for q in m["per_class"].values()) / 20
    close(m["score"], value, f"Wrong aggregate {task} score")


def check_replay(replay, task, *, timeout=False, full=False, seconds=3600):
    check(replay["task"] == task and replay["stage"] == ("timeout" if timeout else "scored"),
          f"Unexpected {task} replay status")
    for key in ("manifest_sha256", "score_py_sha256"):
        check_hash(replay[key])
    for key in ("source_sha256", "framework_sha256"):
        for value in replay[key].values():
            check_hash(value)
    for key in ("solver_image", "judge_image"):
        check(re.fullmatch("sha256:[a-f0-9]{64}", replay[key]), "Invalid image identifier")
    if replay["prediction_index_sha256"] is not None:
        check_hash(replay["prediction_index_sha256"])
    steps = replay["steps"]
    stages = ["encode", "decode"] if task == "compression" else ["solve"]
    check([s["phase"] for s in steps] == stages + ([] if timeout else ["score"]), "Wrong replay stages")
    for s in steps:
        check(s["cpus"] == 4 and s["memory"] == "16g"
              and s["limit_s"] == (1800 if s["phase"] == "score" else seconds), "Wrong resource limit")
        check(s["elapsed_s"] > 0 and (s["exit"], s["timeout"], s["oom"]) ==
              ((137, True, True) if timeout else (0, False, False)), "Unexpected solver flags")
        check(s["cpu_s"] is None if timeout else s["cpu_s"] >= 0, "Wrong CPU receipt")
    if timeout:
        check(replay["metrics"] is None and steps[0]["elapsed_s"] >= seconds, "Spurious timeout grade")
    else:
        check_grade(task, replay["metrics"], replay["source_bytes"], 4053 if full else None)


def price(call):
    """Historical rates in tenths of a USD per million tokens."""
    n, out, reasoning, cached, write = (call[k] for k in TOKENS)
    check(all(type(call[k]) is int for k in TOKENS) and 0 <= write <= n - cached <= n
          and 0 <= reasoning <= out <= call["max_output_tokens"], "Invalid usage")
    rate = 2 if n > 272_000 else 1
    return ((80 * (n - cached - write) + 4 * cached + 100 * write) * rate
            + out * (600 if rate == 2 else 400)) / 10_000_000


def metered_usage(calls, holds, *, preflight=False):
    for call in calls:
        check((call["model"], call["effort"]) == MODELS["63"] and call["tier"] == "default"
              and call["status"] == "completed" and call["max_output_tokens"] == (512 if preflight else 16000),
              "Unexpected Astra receipt")
        check(price(call) == call["usd"], "Astra usage price differs")
    check(all(v > 0 for v in holds), "Invalid unmetered reservation")
    return dict(requests=len(calls), charge=round(sum(q["usd"] for q in calls), 7),
                reserve=round(sum(holds), 7), incomplete=0, api_seconds=round(sum(q["elapsed_s"] for q in calls), 2),
                **{key: sum(q[key] for q in calls) for key in TOKENS})


def shell_usage(commands):
    check([q["turn"] for q in commands] == list(range(1, len(commands) + 1)), "Shell turn gap")
    check(all((q["cpu_s"] is None) == q["timeout"] for q in commands), "Inconsistent CPU availability")
    return dict(dev_shell=len(commands), dev_shell_failed=sum(q["exit"] != 0 for q in commands),
                dev_shell_seconds=round(sum(q["elapsed_s"] for q in commands), 3),
                dev_shell_cpu_seconds=round(sum(q["cpu_s"] or 0 for q in commands), 3),
                dev_timeouts=sum(q["timeout"] for q in commands),
                dev_cpu_missing=sum(q["cpu_s"] is None for q in commands))


def check_trial(root, name, version, task, baseline):
    pilot = version == "63"
    folder = root / ("pilot" if pilot else "generations") / name
    t = read(folder / "receipt.json")
    check((t["name"], t["task"], t["version"]) == (name, task, version)
          and (t["model"], t["effort"]) == MODELS[version], f"Wrong participant for {name}")
    replay = t["replay"]
    timeout = name == "detection-54"
    check_replay(replay, task, timeout=timeout)
    for key in ("manifest_sha256", "score_py_sha256", "solver_image", "judge_image"):
        check(replay[key] == baseline[key], f"{name} differs from control on {key}")
    check((replay["prediction_index_sha256"] is not None) == pilot, "Unexpected prediction evidence")
    source = {f.name: f.read_bytes() for f in (folder / "solution").iterdir()}
    check({k: digest(v) for k, v in source.items()} == replay["source_sha256"]
          and sum(map(len, source.values())) == replay["source_bytes"], f"Wrong source for {name}")
    entries = {"encode.sh", "decode.sh"} if task == "compression" else {"run.sh"}
    check(entries <= set(source), f"Missing entry point for {name}")
    prompt = folder / "prompt.md" if pilot else root / "pilot" / f"{task}-01" / "prompt.md"
    check(digest(prompt.read_bytes()) == t["prompt_sha256"], f"Wrong prompt for {name}")
    _, _, turns, usd = TASKS[task]
    turns, usd = {"detection-02": (34, 12), "detection-03": (20, 20)}.get(name, (turns, usd))
    usage = t["usage"]
    check((t["turn_cap"], t["usd_cap"], t["max_output_per_response"]) == (turns, usd, 16000)
          and 0 < usage["requests"] == t["turn_submitted"] <= turns
          and 0 < usage["charge"] + usage["reserve"] <= usd, f"Invalid budget for {name}")
    parent = "detection-01" if name == "detection-03" else None
    eligible = "excluded" if name in EXCLUSIONS else "unscored" if timeout else "eligible"
    check(t["eligibility"] == eligible and t["parent"] == parent and t["review"], f"Wrong status for {name}")
    if pilot:
        check(usage == metered_usage(t["calls"], t["holds_usd"]) | shell_usage(t["commands"])
              and usage["requests"] == usage["dev_shell"] + 1, f"Wrong costs for {name}")
        check(t["context_resets_after_turn"] == ([7] if name == "translation-01" else []), "Wrong recovery")
        check(set(t["declaration"]) == {"approach", "compliance", "development", "limitations"},
              "Incomplete submission statement")
    return t


def row(t, baseline):
    """One historical position. Leave missing grades and solver CPU unknown."""
    r = t["replay"]
    m = r["metrics"]
    common = {k: t[k] for k in ("task", "version", "name", "model", "effort", "parent", "eligibility",
                                 "turn_cap", "usd_cap", "max_output_per_response", "turn_submitted", "prompt_sha256")}
    sign = -1 if t["task"] == "compression" else 1
    return dict(**common, **t["usage"], stage=r["stage"], metric=TASKS[t["task"]][0], baseline=baseline,
                source_files=len(r["source_sha256"]), source_bytes=r["source_bytes"],
                n=m["n"] if m else None, score=m["score"] if m else None,
                gain=sign * (m["score"] - baseline) if m else None,
                solution_seconds=round(sum(s["elapsed_s"] for s in r["steps"][:-1]), 3) if m else None,
                solution_cpu_seconds=round(sum(s["cpu_s"] for s in r["steps"][:-1]), 3) if m else None,
                judge_seconds=r["steps"][-1]["elapsed_s"] if m else None,
                manifest_sha256=r["manifest_sha256"], score_py_sha256=r["score_py_sha256"])


def resources(rows):
    keys = ("requests", "charge", "reserve", "input_tokens", "output_tokens", "reasoning_tokens",
            "dev_shell", "dev_shell_failed", "dev_timeouts", "dev_cpu_missing", "dev_shell_seconds",
            "dev_shell_cpu_seconds", "solution_seconds", "solution_cpu_seconds")
    totals = {k: round(sum(r[k] for r in rows if r[k] is not None), 7) for k in keys}
    return dict(**totals, submitted=len(rows), scored=sum(r["score"] is not None for r in rows),
                eligible=sum(r["eligibility"] == "eligible" for r in rows),
                above_baseline=sum(r["gain"] is not None and r["gain"] > 0 for r in rows))


def pilot_summary(trials, bases, preflight):
    rows = [row(trials[name], bases[trials[name]["task"]]["metrics"]["score"]) for name in PILOT]
    first = [r for r in rows if r["parent"] is None]
    calls = [preflight] + [q for name in PILOT for q in trials[name]["calls"]]
    holds = [v for name in PILOT for v in trials[name]["holds_usd"]]
    return dict(rows=rows, submissions=resources(rows), independent=len(first),
                independent_eligible=sum(r["eligibility"] == "eligible" for r in first),
                preflight=preflight, unmetered=len(holds), including_preflight=metered_totals(calls, holds))


def metered_totals(calls, holds):
    # The first call is the smaller, 512-token preflight.
    a = metered_usage(calls[:1], [], preflight=True)
    b = metered_usage(calls[1:], holds)
    return {k: round(a[k] + b[k], 7) for k in a}


def comparison(trials, bases, interruption):
    rows, complete = [], []
    for task in TASKS:
        group = [trials[position(task, v)] for v in MODELS]
        reference = group[0]["replay"]["framework_sha256"]
        for t in group:
            framework = t["replay"]["framework_sha256"]
            diff = sorted(k for k in reference.keys() | framework.keys() if reference.get(k) != framework.get(k))
            expected = ["agent.py", "report.py"] if task in ("vision", "speech") and t["version"] == "63" else []
            check(diff == expected, f"Unexpected historical framework difference for {task}")
            record = row(t, bases[task]["metrics"]["score"])
            rows.append(dict(record, framework_hash_diff=diff))
        if all(t["eligibility"] == "eligible" for t in group):
            complete.append(task)
    by_version = {v: resources([r for r in rows if r["version"] == v]) for v in MODELS}
    older = resources([r for r in rows if r["version"] != "63"])
    costs = dict(requests=older["requests"] + interruption["turns"],
                 charge=round(older["charge"] + interruption["charged"], 7),
                 reserve=round(older["reserve"] + interruption["held_usd"], 7))
    return dict(rows=rows, complete_tasks=complete, submitted=len(rows),
                scored=sum(r["score"] is not None for r in rows),
                eligible=sum(r["eligibility"] == "eligible" for r in rows),
                resources_by_version=by_version, interruption=interruption,
                older_including_interruption=costs)


def check_campaigns(root):
    bases = read(root / "pilot/baselines.json")
    check(set(bases) == set(TASKS), "Missing baseline")
    for task, base in bases.items():
        check_replay(base, task)
    trials = {}
    for name in PILOT:
        task = name.split("-")[0]
        trials[name] = check_trial(root, name, "63", task, bases[task])
    pilot = read(root / "pilot/summary.json")
    check(pilot == pilot_summary(trials, bases, pilot["preflight"]), "Pilot summary differs")
    check((pilot["independent"], pilot["independent_eligible"], pilot["unmetered"]) == (10, 8, 5),
          "Wrong pilot sample")
    billed = pilot["including_preflight"]
    check((billed["requests"], billed["charge"], billed["reserve"]) == (337, 58.5421744, 6.2272),
          "Pilot ledger differs")
    for task in TASKS:
        for version in ("51", "54"):
            name = position(task, version)
            trials[name] = check_trial(root, name, version, task, bases[task])
    report = read(root / "generations/comparison.json")
    check(report == comparison(trials, bases, report["interruption"]), "Historical comparison differs")
    check((report["submitted"], report["scored"], report["eligible"]) == (18, 17, 14)
          and report["complete_tasks"] == ["compression", "rain", "translation", "vision"],
          "Wrong historical denominators")
    check(report["older_including_interruption"] == dict(requests=353, charge=13.1786989, reserve=0.3367525)
          and report["interruption"]["attempt"] == "compression-54"
          and report["interruption"]["replacement"] == "compression_2-54", "Wrong historical spend")
    return trials, bases


def interval(bounds, value):
    check(len(bounds) == 2 and bounds[0] <= value <= bounds[1], "Inconsistent reported interval")


def check_paired(paired, metrics):
    check((paired["events"], paired["draws"], paired["seed"]) == (4053, 4000, 20261229),
          "Incorrect bootstrap dimensions")
    check(set(paired["systems"]) == set(metrics)
          and set(paired["astra_minus"]) == set(metrics) - {"astra"}, "Missing paired comparison")
    points = {}
    for name, m in metrics.items():
        check_grade("rain", m, None, 12159)
        points[name] = {"csi_m": m["score"], "mse": m["mse"], **{f"csi_{k}": m["csi"][k] for k in THRESHOLDS}}
        for row, ref in zip(m[COUNTS], metrics["astra"][COUNTS]):
            check(all(a[0] + a[1] == b[0] + b[1] for a, b in zip(row, ref)), "Positive counts differ")
    def validate(stats, left, right=None):
        check(set(stats) == set(points[left]), "Missing paired metric")
        for key, q in stats.items():
            value = points[left][key] - (points[right][key] if right else 0)
            close(q["value"], value, f"Paired {key} difference does not match pooled scores")
            interval(q["event_95pct"], value)
    for name, stats in paired["systems"].items():
        validate(stats, name)
        if name != "astra":
            validate(paired["astra_minus"][name], "astra", name)
    for a, b in (("six_cuts", "clipped"), ("joint_rule", "joint_mean"), ("joint_rule", "six_cuts")):
        validate(paired[f"{a}_minus_{b}"], a, b)


def check_full_test(data, trials, bases):
    pilot = trials["rain-01"]["replay"]
    manifests, metrics = [], {}
    for label, ref, seconds in (("astra", pilot, 57000), ("flow", bases["rain"], 3600)):
        folds = data[label]["folds"]
        pooled = metrics[label] = data[label]["pooled"]
        check(len(folds) == 3 and len({f["solver_image"] for f in folds}) == 1,
              "Missing folds or inconsistent images")
        for i, fold in enumerate(folds):
            check_replay(fold, "rain", full=True, seconds=seconds)
            m = fold["metrics"]
            check(m["fold"] == i and m["events_sha256"] == pooled["events_sha256"]
                  and m["scale"] == "full-test", "Inconsistent test event pool")
            for key in ("source_sha256", "score_py_sha256", "train_dev_sha256"):
                check(fold[key] == ref[key], f"SEVIR {key} changed")
            if label == "astra":
                manifests.append(fold["manifest_sha256"])
                check(fold["solver_image"] == pilot["solver_image"], "Astra image changed")
            else:
                check(manifests[i] == fold["manifest_sha256"], "Astra and flow data differ")
        close(pooled["sse_vil"], sum(f["metrics"]["sse_vil"] for f in folds), "Pooled SSE differs")
        for i in range(6):
            for j in range(12):
                summed = list(map(sum, zip(*(f["metrics"][COUNTS][i][j] for f in folds))))
                check(pooled[COUNTS][i][j] == summed, "Pooled counts differ from fold totals")
    check(len(set(manifests)) == 3 and data["astra"]["pilot_matches"] == 256
          and data["astra"]["fold0_subset_sha256"] == pilot["prediction_index_sha256"],
          "Wrong pilot overlap")
    for name, target, size, chosen, outputs in (
        ("single", "network", 8659677, 81, ("network", "clipped", "six_cuts")),
        ("joint", "joint_rule", 8659779, 85, ("joint_mean", "joint_half", "joint_rule")),
    ):
        control = data[name]
        check(control["manifests"] == manifests and control["manifest"] == pilot["manifest_sha256"]
              and control["seed"] == 0 and control["parameters"] == size and control["chosen"] == chosen,
              "Wrong control or training data")
        check_hash(control["checkpoint"])
        curve = control["dev_csi_m"][target]
        check(len(curve) == 100 and curve.index(max(curve)) + 1 == chosen, "Wrong development selection")
        if name == "joint":
            mean = control["dev_csi_m"]["joint_mean"]
            check(mean.index(max(mean)) + 1 == 63, "Wrong mean-readout development optimum")
        for output in outputs:
            check_grade("rain", control["readouts"][output]["pilot"], None)
            metrics[output] = control["readouts"][output]["full"]
    check_paired(data["paired"], metrics)
    return metrics


def check_transfer(data, trials, bases):
    scores = {}
    for suffix in ("base", "01", "02"):
        old = bases["vision"] if suffix == "base" else trials[f"vision-{suffix}"]["replay"]
        new = data["transfers"][suffix]
        check_replay(new, "vision")
        for k in ("source_sha256", "score_py_sha256", "train_dev_sha256", "judge_image", "solver_image"):
            check(old[k] == new[k], f"Transfer changed {k}")
        check(old["manifest_sha256"] == data["source_labels_sha256"] != new["manifest_sha256"]
              and new["manifest_sha256"] == data["transfers"]["base"]["manifest_sha256"],
              "Inconsistent gallery identity")
        scores[suffix] = old["metrics"], new["metrics"]
    for index, (key, prefix) in enumerate((("source", "vision"), ("target", "transfer"))):
        ranks = data["ranks"][key]
        words = data["vocabulary"][key]
        for which, label in (("first", "01"), ("second", "02")):
            m = scores[label][index]
            for d, count in (("i2t", 1000), ("t2i", 5000)):
                r = ranks[which][d]
                check((r["n"], r["mean"], math.floor(r["median"])) ==
                      (count, m[f"{d}_meanr"], m[f"{d}_medr"]), "Wrong first-match ranks")
                for k in (1, 5, 10):
                    close(m[f"{d}_r{k}"], 100 * (count - r["outside"][str(k)]) / count, "Wrong tail counts")
            groups = words["per_system"][f"{prefix}-{label}"]
            known, novel = groups["all_seen"], groups["any_unseen"]
            check(known["n"] == words["all_seen"] and known["n"] + novel["n"] == words["captions"] == 5000,
                  "Vocabulary counts differ")
            for j, k in enumerate((1, 5, 10)):
                weighted = sum(q["n"] * q["recall"][j] for q in (known, novel)) / 5000
                close(m[f"t2i_r{k}"], weighted, "Recall by vocabulary differs")
        close(ranks["delta_pp"], scores["01"][index]["score"] - scores["02"][index]["score"],
              "Paired retrieval difference differs")
        interval(ranks["paired_image_95pct"], ranks["delta_pp"])
    return scores


def check_translation(data, trials, bases):
    first = trials["translation-01"]["replay"]["metrics"]
    for key, control in (("baseline", bases["translation"]), ("translation-02", trials["translation-02"]["replay"])):
        q = data[key]
        check((q["documents"], q["samples"]) == (57, 4000), "Wrong translation bootstrap dimensions")
        close(q["agent"], first["score"], "Wrong translation score")
        close(q["control"], control["metrics"]["score"], "Wrong translation comparator")
        close(q["difference"], q["agent"] - q["control"], "Wrong paired BLEU difference")
        interval(q["difference_95pct"], q["difference"])


def verify(root=ROOT):
    snapshot = check_inventory(root)
    trials, bases = check_campaigns(root)
    diagnostics = root / "diagnostics"
    systems = check_full_test(read(diagnostics / "rain.json"), trials, bases)
    galleries = check_transfer(read(diagnostics / "transfer.json"), trials, bases)
    check_translation(read(diagnostics / "translation.json"), trials, bases)
    check(snapshot == DATA_SHA256, "Evidence differs from the frozen historical snapshot")
    return systems, galleries


def main():
    try:
        systems, galleries = verify()
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        sys.exit(f"Historical evidence verification failed: {exc}")
    print("Pilot verified | 11 submissions, 10 independent, 8 eligible independent | "
          "337 metered calls, USD 58.5421744 estimated plus 6.2272 held")
    print("Historical comparison verified | 18 positions including six reused | "
          "17 scored, 14 eligible, four complete tasks")
    print("Full SEVIR | 4,053 events, 12,159 windows | " +
          " | ".join(f"{k} CSI-M {systems[k]['score']:.5f}, MSE {systems[k]['mse']:.8f}"
                     for k in ("astra", "flow", "joint_mean", "joint_rule")))
    print("Flickr8k to COCO | " +
          " | ".join(f"{key} {a['score']:.2f}% to {b['score']:.2f}%" for key, (a, b) in galleries.items()))
    print("Checked archived digests, costs and aggregate arithmetic. No program replay or interval resampling.")


if __name__ == "__main__":
    main()
