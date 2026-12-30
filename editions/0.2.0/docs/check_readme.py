"""Render and check the two-start comparison using the release's original trial table."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from research.studies.authoring.catalogue import model_names, TASKS


def results(data, summary):
    total = summary["total"]
    pairs = len(data["models"]) * len(data["tasks"])
    waves = data["published_waves"]
    expected = waves * pairs
    if waves not in (1, 2) or total["starts"] != expected or len(data["trials"]) != 2 * pairs:
        raise ValueError("Coverage differs from the registered model and task sets")
    label = "Both waves" if waves == 2 else "Wave 1 of 2"
    starts = "two independent attempts" if waves == 2 else "one attempt"
    policy = (
        "A pair of qualifying grades shows the mean (2/2). A single qualifying grade shows its own value (1/2). "
        "When neither qualified, the outcomes appear in start order."
        if waves == 2
        else "Each cell reports one attempt. A single attempt cannot measure repeatability."
    )
    table = {c["model"] + "-" + c["task"]: c for c in data["cells"]}
    rows = {r["id"]: r for r in data["trials"]}

    def line(items):
        return "| " + " | ".join(items) + " |"

    def pair(model, task, digits):
        key = f"{model}-{task}"
        scores = table[key]["scores"][:waves]
        valid = [n for n in scores if n is not None]
        if not valid:

            def reason(wave):
                row = rows[f"{key}-{wave}"]
                return (
                    row["eligibility"] if row["status"] == "scored" else row["status"].replace("_", " ")
                )

            return " / ".join(reason(w) for w in range(1, waves + 1))
        score = sum(valid) / len(valid)
        return f"{score:.{digits}f}" + (f" ({len(valid)}/2)" if waves == 2 else "")

    lines = [
        f"**[Early Research Preview](CHANGELOG.md) · {label}**",
        "",
        f"Each model had {starts} on each task. Of {expected} attempts, {total['delivered']} produced a program, "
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
    for key, name in model_names(data).items():
        lines.append(line([name] + [pair(key, k, d) for k, (_, _, d) in TASKS.items()]))
    lines.extend(
        [
            line(["Baseline"] + [f"{data['baselines'][k]:.{d}f}" for k, (_, _, d) in TASKS.items()]),
            "",
            policy
            + " [Individual scores and failures](trials/README.md) · [Exclusions](docs/ELIGIBILITY.md)",
            "",
            "### Coverage and cost",
            "",
            "| Model | Effort | Delivered | Scored | Qualified | API cost (USD) | Original cost | Held (USD) |",
            "|:--|:--|--:|--:|--:|--:|--:|--:|",
        ]
    )
    for key, name in model_names(data).items():
        stats = summary["models"][key]
        api = stats["api"]
        native = api.get("native_nanos", {})
        lines.append(
            line(
                [name, data["models"][key]["effort"]]
                + [f"{stats[k]}/{stats['starts']}" for k in ("delivered", "scored", "eligible_scored")]
                + [f"{api['usd']:.2f}",
                   ", ".join(f"{k} {n / 1e9:.2f}" for k, n in native.items()) or "—",
                   f"{api['held_usd']:.2f}" if "held_usd" in api else "—"]
            )
        )
    lines.extend(
        [
            "",
            "[Estimated API costs](research/studies/authoring/README.md) include failed attempts. "
            "Setup calls are separate. DeepSeek and Qwen use 6.6998 CNY per USD. "
            "Each charge rounds up to the nearest 0.0000001 USD before summation.",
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
