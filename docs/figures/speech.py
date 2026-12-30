"""Generate the task figure from the three first-wave Libri2Mix histograms.

Run 'python3 -B docs/figures/speech.py --check' to compare the SVGs byte for byte.
Requires Python 3.10 or later. Only the published aggregate bins are used.
"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = {"astra": "GPT-6.3 Astra", "opus": "Claude Opus 5.6", "carbon": "Gemini 4 Carbon"}
BINS = range(-16, 28, 2)


def read(path):
    return json.loads(path.read_bytes())


def series():
    suite = ROOT / "suites/ml-classics"
    trials = read(suite / "results.json")["trials"]
    diagnostics = read(suite / "diagnostics.json")["trials"]
    rows = []
    for model, name in MODELS.items():
        key = f"{model}-speech-1"
        trial, = [r for r in trials if r["id"] == key]
        record = ROOT / "trials" / key
        metrics = read(record / "metrics.json")
        hist = read(record / "histogram.json")
        if ((trial["wave"], trial["status"], trial["eligibility"]) != (1, "scored", "eligible")
                or trial["score"] != metrics["score"] or diagnostics[key] != hist):
            raise ValueError(f"Inconsistent speech trial: {key}")
        bins = dict(zip(BINS, hist["counts"], strict=True))
        n = metrics["n"]
        improved = metrics["improved_mixtures"]
        # A bin starting at zero can contain ties. Never count those as improvements.
        if not (sum(bins.values()) == n == 3000
                and all(type(v) is int and 0 <= v <= 1000 for v in bins.values())
                and sum(v for db, v in bins.items() if db < 0) == hist["negative"]
                and 0 <= n - improved - hist["negative"] <= bins[0]
                and all(v == 0 for db, v in bins.items() if db < -8 or db >= 20)):
            raise ValueError(f"Check the axis limits and bin totals for {key}")
        rows.append((name, bins, improved))
    return rows


def render(rows, dark=False, compact=False):
    ink, muted, grid, plus, minus = (
        ("#f0f6fc", "#b2bece", "#35404e", "#9faefb", "#faa487") if dark else
        ("#191e2b", "#505c70", "#d9dfe7", "#536bc2", "#cb6543")
    )
    width, height = (364, 638) if compact else (958, 265)
    panel = 364 if compact else 320
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Speech separation on Libri2Mix, first attempts</title>',
        '<desc id="desc">Each histogram counts the same 3,000 mixtures in 2 dB bins. '
        'Negative changes are orange. The vertical line marks zero improvement.</desc>',
        f'<g fill="{ink}" font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, value, size=14, color=None, anchor="start", weight=400):
        parts.append(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" '
                     f'font-size="{size}" font-weight="{weight}" fill="{color or ink}">'
                     f'{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, stroke=grid, dash=""):
        parts.append(f'<path d="M{x1:g} {y1:g}L{x2:g} {y2:g}" stroke="{stroke}" '
                     f'stroke-width="1"{dash}/>')

    for j, (name, bins, improved) in enumerate(rows):
        dx, dy = (0, 207*j) if compact else (j*panel, 0)
        parts.append(f'<g transform="translate({dx} {dy})">')
        left, step, base, h = (39, 22, 168, 110) if compact else (41, 19, 203, 135)
        right = left + 14*step
        center = (left + right) / 2
        label(center, 22, name, 17 if compact else 19, anchor="middle", weight=600)
        label(center, 43, f"{improved:,} improved", 14 if compact else 16, muted, "middle")
        for count in (0, 300, 600, 900):
            y = base - h*count/1000
            label(left-8, y+4.5, count, 13 if compact else 14, muted, "end")
            line(left, y, right, y)
        for db, count in bins.items():
            if not count:
                continue
            x = left + (db + 8)*step/2
            bar = count*h/1000
            color = plus if db >= 0 else minus
            parts.append(f'<rect x="{x+1:g}" y="{base-bar:g}" width="{step-2}" '
                         f'height="{bar:g}" fill="{color}"><title>{name}, '
                         f'{db} to {db+2} dB: {count} mixtures</title></rect>')
        line(left+4*step, base-h, left+4*step, base, ink)
        for tick in [-8, 0, 10, 20]:
            x = left + (tick+8)*step/2
            line(x, base, x, base+4, muted)
            label(x, base+20, str(tick).replace("-", "−"), 14, muted, "middle")
        parts.append('</g>')
    label(width/2, height-7, "SI-SDR improvement (dB)", 15 if compact else 17, ink, "middle")
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    rows = series()
    for dark in [False, True]:
        for compact in [False, True]:
            suffix = ("-mobile" if compact else "") + ("-dark" if dark else "")
            svg = HERE / f"speech{suffix}.svg"
            data = render(rows, dark, compact).encode()
            if args.check:
                if svg.read_bytes() != data:
                    raise SystemExit(f"Chart differs from counts: {svg.name}")
            else:
                svg.write_bytes(data)
    for name, _, improved in rows:
        print(f"{name}: {improved:,} improved")
