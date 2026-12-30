"""Assess how much signal persists in unordered, fixed-duration output pairs.

Only a trusted analyst running after the official score may use the references here.
The test-time system never gets the reordered waveforms or decisions.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from score import load_example, evaluate


def reassign(refs, estimates, samples):
    """Swap channels in each block iff it lowers the sum of squared sample errors."""
    # The difference in squared errors is twice this inner product.
    diff = (refs[0] - refs[1]) * (estimates[0] - estimates[1])
    swaps = np.add.reduceat(diff, np.arange(0, len(diff), samples)) < 0
    y = estimates.copy()
    mask = np.repeat(swaps, samples)[:len(diff)]
    y[:, mask] = estimates[::-1, mask]
    return y


def summary(rows):
    official = np.array([r["actual"] for r in rows])
    diff = official - [r["baseline"] for r in rows]
    out = dict(n=len(rows), mean_db=float(official.mean()), vs_harmonic_db=float(diff.mean()),
               wins=int((diff > 0).sum()), nonpositive=int((official <= 0).sum()))
    for ms in [1000, 250]:
        assisted = np.array([r[str(ms)] for r in rows])
        delta = assisted - official
        out[f"block_{ms}ms"] = dict(mean_db=float(assisted.mean()), change_db=float(delta.mean()),
                gain_over_3db=int((delta > 3).sum()), losses=int((delta < -1e-6).sum()))
    return out


def analyze(root, pred, control, scores):
    def read(path):
        with path.open(newline="") as f:
            return {r["filename"]:r for r in csv.DictReader(f)}
    rows = []
    groups = json.loads((root / "private/pair_groups.json").read_text())
    reference = read(control)
    primary = read(scores)
    with (root / "private/ids.csv").open(newline="") as f:
        index = list(csv.DictReader(f))
    if set(reference) != set(primary) or set(primary) != {r["filename"] for r in index}:
        raise ValueError("Mismatched evaluations")
    for pair in index:
        name = pair["filename"]
        if any(r[k] != pair[k] for r in (reference[name], primary[name]) for k in ("s1","s2")):
            raise ValueError("Mismatched sources")
        x, refs, y = load_example(root, pred, name)
        actual = evaluate(x, refs, y)["score"]
        np.testing.assert_allclose(actual, float(primary[name]["score"]), atol=1e-6)
        row = dict(name=name, actual=actual, baseline=float(reference[name]["score"]),
                   group=groups[name], speakers={pair[k].split("-")[0] for k in ("s1","s2")})
        for ms in [1000, 250]:
            row[str(ms)] = evaluate(x, refs, reassign(refs, y, 8 * ms))["score"]
        rows.append(row)
    result = dict(all=summary(rows))
    for label in ("same","different"):
        result[label+"_recorded_sex"] = summary([r for r in rows if r["group"] == label])
    speakers = sorted(set.union(*(r["speakers"] for r in rows)))
    leave_one = [summary([r for r in rows if s not in r["speakers"]])["vs_harmonic_db"] for s in speakers]
    result["drop_one_speaker"] = dict(speakers=len(speakers), min_db=min(leave_one), max_db=max(leave_one))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pred", "control", "scores", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    result = analyze(args.root, args.pred, args.control, args.scores)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
