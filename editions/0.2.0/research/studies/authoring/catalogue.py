"""Render a model-neutral index of the reviewed source and native outcomes."""

from argparse import ArgumentParser
from pathlib import Path
from html import escape
import json

ROOT = Path(__file__).resolve().parents[3]
def model_names(data):
    return {k: v.get("name", v["model"]) for k, v in data["models"].items()}

TASKS = {
    "translation": ("IWSLT14", "BLEU ↑", 2),
    "rain": ("SEVIR", "CSI-M ↑", 5),
    "vision": ("Flickr8k", "Mean recall (%) ↑", 2),
    "speech": ("Libri2Mix", "SI-SDRi (dB) ↑", 3),
    "detection": ("VOC 2007", "mAP (%) ↑", 2),
    "compression": ("enwik8", "Bits per byte ↓", 6),
}


def text(s):
    return escape(" ".join(s.split()), quote=False).replace("|", "&#124;")


def outcome(row, digits):
    if row["status"] == "planned":
        return "—"
    if row["score"] is None:
        reason = {
            "oom": "Out of memory",
            "refused": "Refusal",
            "no_submission": "No delivery",
            "timeout": "Timeout",
            "invalid_output": "Invalid output",
            "solver_error": "Solver error",
        }
        return f"[{reason[row['status']]}]({row['id']}/receipt.json)"
    grade = f"[{row['score']:.{digits}f}]({row['id']}/metrics.json)"
    if row["eligibility"] != "eligible":
        grade += " (" + row["eligibility"] + ")"
    return grade


def render(root, data):
    first = data.get("published_waves") == 1
    rows = {row["id"]: row for row in data["trials"]}
    cells = {(cell["task"], cell["model"]): cell for cell in data["cells"]}
    finished = sum(i["status"] != "planned" for i in rows.values())
    delivered = sum(i["delivered"] is True for i in rows.values())
    scored = sum(i["status"] == "scored" for i in rows.values())
    valid = sum(c["eligible"] for c in cells.values())
    coverage = (
        f"Wave 1 covers all {len(cells)} model–task pairs. The qualified fraction uses the one published "
        "start per pair. A qualifying result covers 1/2 of the planned starts."
        if first
        else "Each row pairs two independent starts." if "published_waves" in data
        else "Development export. Dashes indicate missing results or means."
    )
    lines = [
        "# Programs and results",
        "",
        f"**{finished} of {len(rows)} attempts recorded · {delivered} programs delivered · {scored} numeric grades · {valid} qualifying grades**",
        "",
        f"{coverage} Follow a grade to the native metrics, "
        "a program to its frozen files, or a receipt to its method review, selection history and usage. "
        "An excluded grade stays visible. Only two qualifying grades earn a mean. "
        "Failure never counts as a numerical zero.",
        "",
        "[Protocol](../suites/ml-classics/METHODS.md) · [Review criteria](../docs/ELIGIBILITY.md) · "
        "[Development costs](../research/studies/authoring/README.md) · "
        "[Full precision CSV](../suites/ml-classics/results.csv) · [Verify a program](../docs/VERIFY.md)",
        "",
        " · ".join(
            f"[{title}](#{title.lower().replace(' ', '-')})" for title, _, _ in TASKS.values()
        ),
        "",
    ]
    for task, (title, metric, digits) in TASKS.items():
        lines.extend(
            [
                f"## {title}",
                "",
                f"**{metric}** · [Task and control](../tasks/{task}/README.md) · "
                f"Control {data['baselines'][task]:.{digits}f} · [Prompt](../suites/ml-classics/prompts/{task}.md)",
                "",
                "| Author | Start 1 | Qualified (published) |"
                if first
                else "| Author | Start 1 | Start 2 | Qualified | Mean |",
                "|---|---:|---:|" if first else "|---|---:|---:|---:|---:|",
            ]
        )
        notes = []
        for model, label in model_names(data).items():
            pair = [rows[f"{model}-{task}-{n}"] for n in (1, 2)]
            c = cells[task, model]
            a = outcome(pair[0], digits)
            if first:
                lines.append(f"| {label} | {a} | {c['eligible']}/1 |")
            else:
                mean = "—" if c["mean"] is None else f"{c['mean']:.{digits}f}"
                b = outcome(pair[1], digits)
                lines.append(f"| {label} | {a} | {b} | {c['eligible']}/2 | {mean} |")
            for row in pair:
                if row["status"] == "planned":
                    continue
                ident = row["id"]
                r = json.loads((root / "trials" / ident / "receipt.json").read_bytes())
                line = f"**{label} · {row['wave']}**"
                if row["delivered"]:
                    line += f" · [Program]({ident}/solution/)"
                line += f" · [Receipt]({ident}/receipt.json) · USD {row['usd']:.2f}"
                native = [call for call in r["billing"]["calls"] if call.get("currency") == "CNY"]
                if native:
                    line += f" (CNY {sum(c['cost_nanos'] for c in native) / 1e9:.2f})"
                if row["held_usd"]:
                    line += f" + {row['held_usd']:.2f} held"
                if row["delivered"]:
                    line += f" · {row['replay_wall_s']:,.1f} s replay"
                notes.extend([line, ""])
                details = []
                if not row["delivered"]:
                    details.append(
                        "No successful nomination was available when development stopped."
                    )
                else:
                    review = r["review"]
                    details.append(text(review["method"]))
                    if review["reason"]:
                        details.append(
                            "**"
                            + row["eligibility"].capitalize()
                            + ".** "
                            + text(review["reason"])
                        )
                    if row["status"] != "scored":
                        details.append("The independent replay returned no grade.")
                    if r["reason"] == "refused":
                        details.append(
                            "A later provider refusal left the earlier nomination in place."
                        )
                notes.extend([" ".join(details), ""])
        lines.extend(["", *notes])
    lines.extend(
        [
            "## Reading the records",
            "",
            "USD amounts estimate API usage at the recorded rates. DeepSeek and Qwen charges use "
            "6.6998 CNY per USD. Holds represent unresolved requests. "
            "Replay seconds cover the solution, including both compression stages where applicable. "
            "The judge runs separately. The listed methods summarize operator review of the executed "
            "trajectory. Read the receipt for details and limitations. Some programs adapt their work "
            "to elapsed time, so a slower machine may change the predictions.",
            "",
            "The [index generator](../research/studies/authoring/catalogue.py) reads the same receipts "
            "as the [comparison table](../suites/ml-classics/results.json).",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    result = render(a.root, json.loads((a.root / "suites/ml-classics/results.json").read_bytes()))
    if a.check:
        if (a.root / "trials/README.md").read_text() != result:
            raise ValueError("Trial catalogue differs from reviewed records")
        print("Verified program catalogue and native score tables.")
    else:
        print(result, end="")
