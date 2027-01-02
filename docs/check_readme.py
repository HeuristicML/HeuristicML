"""Check the reader tables with python3 -I -B -S docs/check_readme.py."""

from decimal import Decimal
import json
from pathlib import Path
import re
import runpy


VERSION = "0.2.0-preview.1"
RELEASE = "0.4.0-preview.1"
SNAPSHOT = "s-894ea56b63bd6af5c773a91e"
DOWNLOADS = f"results/snapshots/{SNAPSHOT}"
TASKS = {
    "translation": ("IWSLT14", "BLEU", 2),
    "rain": ("SEVIR", "CSI-M", 5),
    "vision": ("Flickr8k", "Mean recall (%)", 2),
    "speech": ("Libri2Mix", "SI-SDRi (dB)", 3),
    "detection": ("VOC 2007", "mAP (%)", 2),
    "compression": ("enwik8", "Bits per byte", 6),
}


def line(*cells):
    return "| " + " | ".join(cells) + " |"


def qualifies(row):
    return row["status"] == "scored" and row["eligibility"] == "eligible"


def score(pair, digits):
    """Use the published two-start convention, including ordered non-qualifying outcomes."""
    if len(pair) != 2:
        raise ValueError("A cell requires two registered attempts")
    values = [r["score"] for r in pair if qualifies(r)]
    if values:
        return f"{sum(values) / len(values):.{digits}f} ({len(values)}/2)"
    return " / ".join(
        r["eligibility"] if r["status"] == "scored" else r["status"].replace("_", " ")
        for r in pair
    )


def cost_row(model, rows):
    def fraction(n):
        return f"{n}/{len(rows)}"

    amount = sum(Decimal(str(r["usd"])) for r in rows)
    return line(
        model["name"],
        model["effort"],
        fraction(sum(r["delivered"] for r in rows)),
        fraction(sum(r["status"] == "scored" for r in rows)),
        fraction(sum(qualifies(r) for r in rows)),
        f"${amount:.2f}",
    )


def sources(data):
    """Read either verified export while keeping the control attached to its trial."""
    flat = "evidence" in data
    if flat == ("protocols" in data):
        raise ValueError("Expected one evidence index")
    evidence = data["evidence" if flat else "protocols"]
    old, new = evidence["0.1.0"], evidence["0.2.0"]
    if (
        old["path"] != "" or new["path"] != "editions/0.2.0/"
        or old["models"] != ["astra", "opus", "carbon"]
        or old["models"] + new["models"] != [m["id"] for m in data["models"]]
        or any(data["tasks"][k]["baseline"] != old["baselines"][k] for k in TASKS)
        or any(old["baselines"][k] != new["baselines"][k] for k in TASKS if k != "vision")
    ):
        raise ValueError("Model or reference mismatch")
    if flat:
        if data["version"] != VERSION:
            raise ValueError("Snapshot version mismatch")
        for row in data["trials"]:
            source = evidence[row["protocol"]]
            if row["model"] not in source["models"] or row["baseline"] != source["baselines"][row["task"]]:
                raise ValueError("Trial does not match the registered control")
    return old, new


def fields(root, data, replay):
    """Use the public comparison layout and the original grades in registration order."""
    trials = data["trials"]
    rows = {r["id"]: r for r in trials}
    models = data["models"]
    delivered = sum(r["delivered"] for r in trials)
    scored = sum(r["status"] == "scored" for r in trials)
    qualified = sum(qualifies(r) for r in trials)
    if delivered != replay["checked"] or len(trials) != len(rows) or len(rows) != 108 or len(models) != 9:
        raise ValueError("Expected 108 starts, nine models and a rebuild of each delivery")

    old, new = sources(data)
    columns = []
    for task, (name, unit, _) in TASKS.items():
        arrow = "↓" if data["tasks"][task]["direction"] == "lower" else "↑"
        columns.append(f"[{name}](tasks/{task}/README.md)<br><sub>{unit} {arrow}</sub>")
    scores = [line("Model", *columns), "|:--|" + "--:|" * len(columns)]
    costs = [
        line("Model", "Effort", "Delivered", "Scored", "Qualified", "API cost"),
        "|:--|:--|--:|--:|--:|--:|",
    ]
    for model in models:
        key = model["id"]
        cells = []
        for task, (_, _, digits) in TASKS.items():
            pair = [rows[f"{key}-{task}-{wave}"] for wave in (1, 2)]
            cells.append(score(pair, digits))
        scores.append(line(model["name"], *cells))
        costs.append(cost_row(model, [r for r in trials if r["model"] == key]))
    baseline = [f"{old['baselines'][k]:.{d}f}" for k, (_, _, d) in TASKS.items()]
    scores.append(line("Baseline", *baseline))

    transitions = []
    refusals = []
    interruptions = []
    for source in old, new:
        path = source["path"]
        study = path + "research/studies/authoring/"
        checks = json.loads((root / study / "rebuilds.json").read_bytes())["checks"]
        for row in trials:
            if row["model"] not in source["models"]:
                continue
            ident = row["id"]
            receipt = f"{path}trials/{ident}/receipt.json"
            record = json.loads((root / receipt).read_bytes())
            if row["delivered"] and row["status"] != checks[ident]["status"]:
                new_status = checks[ident]["status"]
                target = (
                    f"{study}rebuild-metrics/{ident}.json"
                    if new_status == "scored"
                    else f"{study}ACCEPTANCE.md#observed-outcomes"
                )
                transitions.append(f"[{ident}]({target}) ({row['status']} → {new_status})")
            if record["reason"] == "funding_interrupted":
                interruptions.append(f"[{ident}]({receipt})")
            if record["reason"] == "refused" and row["delivered"]:
                refusals.append(f"[{ident}]({receipt})")
    if len(transitions) != delivered - replay["status_equal"]:
        raise ValueError("Program status changes differ from the verified rebuilds")
    status_changes = " The status changed for " + ", ".join(transitions) + "." if transitions else ""
    exceptions = (
        f"Of the {len(rows)} attempts, {len(rows) - delivered} produced no program, "
        f"{delivered - scored} failed evaluation and {scored - qualified} received a grade outside the comparison."
    )
    if interruptions:
        exceptions += " Funding interrupted development for " + ", ".join(interruptions) + "."
    if refusals:
        exceptions += " We evaluated the last nomination despite a later refusal for " + ", ".join(refusals) + "."
    methods = (
        "The Flickr8k baseline was "
        f"[{old['baselines']['vision']:.2f}](suites/ml-classics/vision-control/metrics.json) "
        "for Astra, Opus and Carbon. For the other six models, we reordered the same hidden images "
        "and captions and measured "
        f"[{new['baselines']['vision']:.2f}](editions/0.2.0/suites/ml-classics/vision-control/metrics.json). "
        "We also [limited annotation feedback](editions/0.2.0/suites/ml-classics/METHODS.md#version-boundary) "
        "for those six and returned only aggregate VOC development scores. "
        "Score differences can reflect both model and feedback differences."
    )
    fields_note = (
        "The CSV records each trial’s evaluator version in `version`. "
        "In the JSON, `version` identifies the snapshot. Each trial has its own `protocol` and `baseline`."
        if "evidence" in data else
        "Use the CSV’s `version` column to find the matching `protocols[version].baselines` in the JSON."
    )
    return dict(
        version=VERSION,
        coverage=(
            f"Each model had two independent starts on each task. Of {len(rows)} attempts, "
            f"{delivered} produced a program, {scored} received a score and {qualified} qualified for comparison."
        ),
        scores="\n".join(scores),
        methods=methods,
        costs="\n".join(costs),
        fields_note=fields_note,
        exceptions=exceptions,
        replays=(
            f"We rebuilt all {delivered} delivered programs from the "
            "[first 36 attempts](research/studies/authoring/ACCEPTANCE.md#observed-outcomes) and "
            "[next 72](editions/0.2.0/research/studies/authoring/ACCEPTANCE.md#observed-outcomes). "
            f"Evaluation status matched for {replay['status_equal']}/{delivered}. "
            f"Of the {replay['both_scored']} programs that scored twice, {replay['score_equal']} "
            f"matched their original grade exactly.{status_changes} "
            "Only the first evaluation supplies the reported score."
        ),
        change=(
            f"This snapshot reports {len(rows)} attempts across {len(models)} models and {len(TASKS)} tasks. "
            f"It retains the [{len(old['models']) * len(TASKS) * 2} starts](trials/README.md) "
            f"and adds [{len(new['models']) * len(TASKS) * 2} starts]"
            "(editions/0.2.0/trials/README.md)."
        ),
    )


def validate(root, documents, expected):
    readme, change, citation = (documents[k] for k in ("README.md", "CHANGELOG.md", "CITATION.cff"))
    details = documents["docs/RESULTS.md"]
    for key, value in expected.items():
        if key == "version":
            continue
        if key in ("methods", "costs", "fields_note", "exceptions", "replays"):
            target, value = details, value.replace("](", "](../")
        else:
            target = change if key == "change" else readme
        if target.count(value) != 1:
            raise ValueError(f"Reader field differs: {key}")
    for page, table in ((readme, "scores"), (details, "costs")):
        if re.findall(r"^ *\|.*$", page, re.M) != expected[table].splitlines():
            raise ValueError(f"Unexpected or reordered {table} table")
    for link in ("trials.csv", "results.json"):
        if readme.count(f"]({DOWNLOADS}/{link})") != 1:
            raise ValueError(f"Missing snapshot download: {link}")
    for link in ("trials/README.md", "editions/0.2.0/trials/README.md"):
        if details.count(f"](../{link})") != 1:
            raise ValueError(f"Expected a link to {link}")
    if (f"api/v1/snapshots/{SNAPSHOT})" not in readme
            or "docs/RESULTS.md#study-conditions" not in readme
            or "93 of 108 attempts" not in documents["docs/ELIGIBILITY.md"]):
        raise ValueError("Check the preview scope, eligibility and snapshot links")
    if (
        f"version = {{{RELEASE}}}" not in readme
        or f'\nversion: "{RELEASE}"\n' not in citation
        or "author  = {{HeuristicML Contributors}}" not in readme
        or 'authors:\n  - name: "HeuristicML Contributors"\nversion:' not in citation
        or "affiliation" in citation.lower()
        or not change.startswith(f"# Release history\n\n## HeuristicML v{RELEASE}\n")
        or f"## HeuristicML v{VERSION}" not in change
        or "## HeuristicML v0.1.0-preview.3" not in change
        or "## HeuristicML v0.1.0-preview.2" not in change
        or "https://github.com/HeuristicML/HeuristicML/tree/f61e0a97765cbce3a5a3f20ae0bb11a2b645cea5" not in change
    ):
        raise ValueError("Check the release version, history and attribution")
    for text, parent in ((readme, root), (change, root), (details, root / "docs")):
        for link in re.findall(r'(?:\]\(|(?:href|src|srcset)=")([^)"\s]+)', text):
            if link.startswith(("https://", "#")):
                continue
            path = parent / link.split("#", 1)[0]
            if not path.exists() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Missing or external reader target: {link}")


def check():
    root = Path(__file__).resolve().parents[1]
    verifier = runpy.run_path(str(root / "results/verify.py"))
    data, _, replay = verifier["verified"](root)
    # Reproduce the one subsequent inclusion from the checked historical export.
    folder = root / DOWNLOADS
    correction = dict(
        id="flash-speech-1", field="eligibility", before="excluded", after="eligible",
        reason="The speech experiments used greedy matching pursuit on a fixed dictionary. "
               "Residual projection is permitted under the revised method interpretation.",
    )
    row, = (r for r in data["trials"] if r["id"] == correction["id"])
    if row["status"] != "scored" or row["eligibility"] != correction["before"]:
        raise ValueError("Mismatched original speech result")
    row.update(eligibility=correction["after"], reason=correction["reason"])
    data["changes"].append(correction)
    for name, expected in (("results.json", verifier["encode"](data)),
                           ("trials.csv", verifier["csv_export"](data))):
        if (folder / name).read_bytes() != expected.encode():
            raise ValueError(f"Changed December snapshot: {name}")
    documents = {
        k: (root / k).read_text(encoding="utf-8")
        for k in ("README.md", "CHANGELOG.md", "CITATION.cff", "docs/RESULTS.md", "docs/ELIGIBILITY.md")
    }
    validate(root, documents, fields(root, data, replay))
    print(
        f"Verified {len(data['trials'])} starts, both controls, costs, reviews and rebuilds for {VERSION}."
    )


if __name__ == "__main__":
    check()
