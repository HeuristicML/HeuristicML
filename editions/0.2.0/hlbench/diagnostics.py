"""Build an aggregate-only companion to one reviewed ML Classics table."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median


CLASSES = (
    "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
    "dog horse motorbike person pottedplant sheep sofa train tvmonitor"
).split()
THRESHOLDS = ("16", "74", "133", "160", "181", "219")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def same(x, y):
    return math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10)


def histogram(values, metrics):
    """Two-dB bins from -16 to 28, folding both tails into the edge bins."""
    require(len(values) == metrics["n"] == 3000, "Unexpected number of test mixtures")
    require(all(math.isfinite(v) for v in values), "Nonfinite speech gain")
    require(same(fmean(values), metrics["score"]), "Unmatched speech mean")
    require(same(median(values), metrics["median_si_sdri"]), "Unmatched speech median")
    require(sum(v > 0 for v in values) == metrics["improved_mixtures"], "Unmatched positives")
    bins = [0] * 22
    for gain in values:
        # Divide before shifting so a small negative number stays below zero.
        bins[min(21, max(0, math.floor(gain / 2) + 8))] += 1
    return dict(counts=bins, negative=sum(x < 0 for x in values))


def validate_histogram(data, metrics):
    require(set(data) == {"negative", "counts"}, "Unexpected speech fields")
    bins = data["counts"]
    require(
        isinstance(bins, list)
        and len(bins) == 22
        and all(type(x) is int and x >= 0 for x in bins)
        and sum(bins) == metrics["n"] == 3000,
        "Invalid speech counts",
    )
    neg = data["negative"]
    require(type(neg) is int and neg == sum(bins[:8]), "Invalid negative count")
    zero = metrics["n"] - metrics["improved_mixtures"] - neg
    require(0 <= zero <= bins[8], "Zero changes must be in the bin starting at zero")
    return data


def project(task, metrics, *, speech=None):
    if task == "rain":
        result = dict(csi=[metrics["csi"][k] for k in THRESHOLDS], mse=metrics["mse"])
        score = fmean(result["csi"])
    elif task == "vision":
        hits = []
        for label, size in (("i2t", 1000), ("t2i", 5000)):
            for k in (1, 5, 10):
                n = metrics[f"{label}_r{k}"] * size / 100
                require(same(n, round(n)) and 0 <= n <= size, "Invalid recall count")
                hits.append(round(n))
            require(hits[-3:] == sorted(hits[-3:]), "Non-monotone recall")
        result = dict(hits=hits)
        score = (sum(hits[:3]) / 10 + sum(hits[3:]) / 50) / 6
    elif task == "translation":
        result = dict(precision=metrics["precisions"], bp=metrics["brevity_penalty"])
        score = math.prod(result["precision"]) ** 0.25 * result["bp"]
    elif task == "compression":
        result = dict(archive=metrics["archive_bytes"], source=metrics["submission_bytes"])
        score = 8 * result["archive"] / 100_000_000
    elif task == "detection":
        result = dict(ap=[metrics["per_class"][label]["ap"] for label in CLASSES])
        score = fmean(result["ap"])
    elif task == "speech":
        return validate_histogram(speech, metrics)
    else:
        raise ValueError("Unknown task")
    require(same(score, metrics["score"]), "Aggregate does not recover the native score")
    return result


def build(root, table):
    trials = {}
    for row in table["trials"]:
        if row["status"] != "scored" or row["eligibility"] != "eligible":
            continue
        trial = root / "trials" / row["id"]
        native = json.loads((trial / "metrics.json").read_bytes())
        require(native["score"] == row["score"], "Unmatched native score")
        speech = None
        if row["task"] == "speech":
            speech = json.loads((trial / "histogram.json").read_bytes())
        trials[row["id"]] = project(row["task"], native, speech=speech)
    return dict(version=table["version"], results_sha256=digest(table), trials=trials)


def private_histogram(folder):
    """Read trusted local judge output. No IDs or individual scores leave the host."""
    raw = (folder / "metrics.json").read_bytes()
    with (folder / "per_mixture.csv").open(newline="") as f:
        values = [float(r["score"]) for r in csv.DictReader(f)]
    return dict(
        metrics_sha256=hashlib.sha256(raw).hexdigest(),
        histogram=histogram(values, json.loads(raw)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=Path, help="Trusted speech judge output directory")
    args = parser.parse_args()
    if args.speech:
        print(json.dumps(private_histogram(args.speech), allow_nan=False))
    else:
        root = Path(__file__).resolve().parents[1]
        suite = root / "suites/ml-classics"
        table = json.loads((suite / "results.json").read_bytes())
        computed = build(root, table)
        require(
            computed == json.loads((suite / "diagnostics.json").read_bytes()),
            "Diagnostics do not match the result table",
        )
        print(f"Checked aggregate diagnostics for {len(computed['trials'])} eligible trials.")
