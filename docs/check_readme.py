"""Render and check the two-start comparison using the release's original trial table."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from research.studies.authoring.catalogue import MODELS, TASKS  # noqa: E402


def results(data, summary):
    total = summary["total"]
    if total["starts"] != 36 or data["published_waves"] != 2:
        raise ValueError("Both waves required")
    table = {c["model"] + "-" + c["task"]: c for c in data["cells"]}
    rows = {r["id"]: r for r in data["trials"]}

    def line(items):
        return "| " + " | ".join(items) + " |"

    def pair(model, task, digits):
        key = f"{model}-{task}"
        scores = table[key]["scores"]
        valid = [n for n in scores if n is not None]
        if not valid:

            def reason(wave):
                row = rows[f"{key}-{wave}"]
                return (
                    row["eligibility"] if row["status"] == "scored" else row["status"].replace("_", " ")
                )

            return " / ".join(reason(w) for w in [1, 2])
        score = sum(valid) / len(valid)
        return f"{score:.{digits}f} ({len(valid)}/2)"

    lines = [
        "**[Early Research Preview](docs/ELIGIBILITY.md) · Both waves**",
        "",
        f"Each model had two independent starts on each task. Of 36 attempts, {total['delivered']} produced a program, "
        f"{total['scored']} received a score and {total['eligible_scored']} qualified for comparison.",
        "",
        line(
            ["Model"]
            + [
                f"[{label}](tasks/{task}/README.md)<br><sub>{unit}</sub>"
                for task, (label, unit, _) in TASKS.items()
            ]
        ),
        "|:--|" + "--:|" * len(TASKS),
    ]
    for key, name in MODELS.items():
        lines.append(line([name] + [pair(key, k, d) for k, (_, _, d) in TASKS.items()]))
    lines.extend(
        [
            line(["Baseline"] + [f"{data['baselines'][k]:.{d}f}" for k, (_, _, d) in TASKS.items()]),
            "",
            "A pair of qualifying grades shows the mean (2/2). A single qualifying grade shows its own value (1/2). "
            "When neither qualified, the outcomes appear in start order. We [reassessed eligibility](docs/ELIGIBILITY.md) after grading. All [original scores and failures](trials/README.md) are preserved.",
            "",
            "### Coverage and cost",
            "",
            "| Model | Effort | Delivered | Scored | Qualified | API cost |",
            "|:--|:--|--:|--:|--:|--:|",
        ]
    )
    for key, name in MODELS.items():
        stats = summary["models"][key]
        lines.append(
            line(
                [name, data["models"][key]["effort"]]
                + [f"{stats[k]}/{stats['starts']}" for k in ("delivered", "scored", "eligible_scored")]
                + [f"${stats['api']['usd']:.2f}"]
            )
        )
    lines.extend(
        [
            "",
            "[Estimated API costs](research/studies/authoring/README.md) cover both starts, including failures. Unresolved holds are separate.",
            "",
            "[Interactive results](https://heuristicml.org/#/results/models) · [CSV](suites/ml-classics/results.csv) · [JSON](suites/ml-classics/results.json) · [Fields](suites/ml-classics/INTERFACE.md)",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    data = json.loads((ROOT / "suites/ml-classics/results.json").read_bytes())
    summary = json.loads((ROOT / "research/studies/authoring/summary.json").read_bytes())
    actual = (ROOT / "README.md").read_text().split("## Results\n")[1].split("## Quickstart")[0]
    if actual.strip() != results(data, summary):
        raise ValueError("README results changed")
    print("Verified all model–task pairs, costs and coverage.")
