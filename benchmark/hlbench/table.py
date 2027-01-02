"""Render the paper and website tables from one reviewed ML Classics comparison."""

import argparse
import json
from html import escape
from pathlib import Path

from .comparison import build
from .records import digest
from .starts import position
from .suite import RULES


def render(data, *, html=False):
    """Check the summaries against the exported positions before rounding for display."""
    if any(data[key] != RULES[key] for key in ("suite", "version")):
        raise ValueError("Expected a comparison from this paper edition")
    if data.get("freeze") is None:
        raise ValueError("Comparison is missing its campaign freeze")
    expected = build(
        data["trials"], {}, freeze=data["freeze"], roster=data["models"], tasks=data["tasks"]
    )
    if (
        len(data["trials"]) != len(expected["trials"])
        or digest(data["cells"]) != digest(expected["cells"])
        or digest(data["tasks"]) != digest(expected["tasks"])
    ):
        raise ValueError("Incomplete roster or inconsistent comparison statistics")
    trials = {r["id"]: r for r in expected["trials"]}
    count = RULES["attempts_per_cell"]
    headings = ["Model", "Qualified", "Mean ± SD", *(f"Run {i}" for i in range(1, count + 1))]
    note = (
        f"Mean ± one sample standard deviation across {count} independent starts. "
        f"A dash means fewer than {count} starts qualified."
    )
    lines = [f"<p>{note}</p>" if html else note]
    for task, spec in data["tasks"].items():
        direction = "↑" if spec["direction"] == "higher" else "↓"
        title = f"{task.title()} · {spec['metric'].replace('_', ' ')} {direction}"
        digits = spec.get("digits", 2)
        rows = []
        for cell in expected["cells"]:
            if cell["task"] != task:
                continue
            model = cell["model"]
            summary = "—"
            if cell["mean"] is not None:
                summary = f"{cell['mean']:.{digits}f} ± {cell['std']:.{digits}f}"
            row = [RULES["models"][model]["name"], f"{cell['eligible']}/{count}", summary]
            for wave, score in enumerate(cell["scores"], 1):
                trial = trials[position(model, task, wave)]
                if score is not None:
                    row.append(f"{score:.{digits}f}")
                elif trial["status"] == "scored":
                    row.append(f"{trial['score']:.{digits}f} ({trial['eligibility']})")
                else:
                    row.append(trial["status"].replace("_", " "))
            rows.append(row)
        if html:
            lines.append(f"<table><caption>{escape(title)}</caption><thead><tr>")
            lines.extend(f'<th scope="col">{escape(h)}</th>' for h in headings)
            lines.append("</tr></thead><tbody>")
            for name, *values in rows:
                lines.append(f'<tr><th scope="row">{escape(name)}</th>')
                lines.extend(f"<td>{escape(v)}</td>" for v in values)
                lines.append("</tr>")
            lines.append("</tbody></table>")
        else:
            lines.extend(["", f"### {title}", ""])
            separators = ["---"] + ["---:"] * (len(headings) - 1)
            for row in [headings, separators, *rows]:
                lines.append(
                    "| " + " | ".join(escape(v).replace("|", "&#124;") for v in row) + " |"
                )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", nargs="?", type=Path, help="Verified comparison JSON")
    parser.add_argument(
        "--campaign", type=Path, help="Check the complete roster against original Harbor jobs"
    )
    parser.add_argument("--format", choices=("markdown", "html", "json"), default="markdown")
    args = parser.parse_args()
    try:
        if bool(args.campaign) == bool(args.comparison):
            parser.error("Supply either a comparison or --campaign DIRECTORY")
        if args.campaign:
            from .result import final_comparison

            data = final_comparison(args.campaign)
        else:
            from .records import read

            if args.format == "json":
                parser.error("Final JSON export requires --campaign")
            data = read(args.comparison)
        print(
            json.dumps(data, allow_nan=False, indent=2)
            if args.format == "json"
            else render(data, html=args.format == "html")
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
