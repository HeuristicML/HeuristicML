"""Check the benchmark and cost tables against the original trial records. No model or Docker."""
import csv
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import verify
from hlbench import diagnostics
from research.studies.authoring import catalogue, summarize
from research.studies.authoring.waves import published_trials



def require(condition, message):
    if not condition:
        raise ValueError(message)


def check():
    text = (ROOT / "README.md").read_text()
    data = verify.load(verify.SUITE / "results.json")
    manifest = verify.load(verify.SUITE / "freeze.json")
    verify.check_inventory()
    verify.check_adapter(manifest)
    require(verify.classics.identity() == manifest["files"], "Frozen files changed")
    require(manifest["rules"] == verify.RULES, "Rules changed")
    selected = published_trials(data, manifest["rules"])
    require(data["published_waves"] == 1, "Table requires first-wave results")
    require({p.parent.name for p in (ROOT / "trials").glob("*/receipt.json")} ==
            {r["id"] for r in selected}, "Missing or extraneous trial")
    require(catalogue.render(ROOT, data) == (ROOT / "trials/README.md").read_text(), "Catalogue mismatch")
    counts = summarize.compute(ROOT)
    require(counts == verify.load(ROOT / "research/studies/authoring/summary.json"), "Cost summary mismatch")
    require([counts["total"][k] for k in ("starts", "delivered", "scored", "eligible_scored")] ==
            [18, 17, 16, 14], "Coverage changed")
    require(diagnostics.build(ROOT, data) == verify.load(verify.SUITE / "diagnostics.json"),
            "Native diagnostics changed")
    with (verify.SUITE / "results.csv").open(newline="") as f:
        for row, item in zip(data["trials"], csv.DictReader(f), strict=True):
            require(item == {k: "" if v is None else str(v) for k, v in row.items() if k != "milestones"},
                    "CSV mismatch")
            verify.record(row, manifest)
    baselines = verify.load(ROOT / "evidence/pilot/baselines.json")
    control = {k: v["metrics"]["score"] for k, v in baselines.items()}
    control["vision"] = verify.load(verify.SUITE / "vision-control/metrics.json")["score"]
    rebuilt = verify.comparison.build(selected, control, data["historical"], data["updated_utc"])
    require(dict(rebuilt, published_waves=1) == data, "Comparison or control changed")
    table = [[cell.strip() for cell in line.split("|")[1:-1]]
             for line in text.splitlines() if line.startswith("| ")]
    require(len(table) == 9, "Expected a six-task table and a three-model summary")
    require(len(table[0]) == 7 and all(f"tasks/{task}/README.md" in cell
            for cell, task in zip(table[0][1:], catalogue.TASKS, strict=True)), "Task headers")
    by_id = {r["id"]: r for r in selected}
    for index, (model, name) in enumerate(catalogue.MODELS.items(), 1):
        scores = table[index]
        require(len(scores) == 7 and scores[0] == name, f"Model row for {name}")
        for i, task in enumerate(catalogue.TASKS, 1):
            places = 5 if task in ("rain", "compression") else 2
            require(table[4][i] == f"{control[task]:.{places}f}", f"{task} baseline")
            ident = f"{model}-{task}-1"
            row = by_id[ident]
            if row["status"] == "scored" and row["eligibility"] == "eligible":
                label = f"{row['score']:.{places}f}"
                target = "metrics.json"
            else:
                label = {"scored": "Excluded", "oom": "OOM", "refused": "Refused"}[row["status"]]
                target = "receipt.json"
            require(scores[i] == f"[{label}](trials/{ident}/{target})", f"Wrong cell for {ident}")
        stats = counts["models"][model]
        expected = [name, data["models"][model]["effort"]]
        expected += [f"{stats[k]}/{stats['starts']}" for k in ("delivered", "scored", "eligible_scored")]
        expected.append(f"${stats['api']['usd']:.2f}")
        require(table[5 + index] == expected, f"Coverage or cost differs for {name}")
    for link in re.findall(r'(?:\]\(|(?:src|srcset|href)=")([^)"\s]+)', text):
        path = link.split("#", 1)[0]
        if path and "://" not in path:
            require((ROOT / path).exists(), f"Broken link {link}")
    print("Checked 18 first attempts, 17 deliveries, 16 grades, 14 qualifying scores and 6 baselines.")
    print("Checked model settings, denominators and metered costs.")


if __name__ == "__main__":
    check()
