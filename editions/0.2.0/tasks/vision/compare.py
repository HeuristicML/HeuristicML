"""Optional fixed-gallery uncertainty and randomization checks for scored submissions."""
import argparse
import json
from pathlib import Path

import numpy as np

from score import KS, evaluate, read_scores


def contributions(scores, owners):
    """Return percentage-point contributions grouped by image and its five captions."""
    rows = np.argsort(-scores, axis=1, kind="stable")[:, :max(KS)]
    cols = np.argsort(-scores.T, axis=1, kind="stable")[:, :max(KS)]

    def grouped(labels):
        matched_text = labels[rows] == np.arange(len(scores))[:, None]
        matched_image = cols == labels[:, None]
        grouped_ids = np.argsort(labels).reshape(-1, 5)
        hits = []
        for k in KS:
            hits.append(matched_text[:, :k].any(axis=1))
            hits.append(matched_image[:, :k].any(axis=1)[grouped_ids].mean(axis=1))
        return 100 * np.mean(hits, axis=0)

    result = grouped(owners)
    np.testing.assert_allclose(result.mean(), evaluate(scores, owners)[0]["score"])
    return result, grouped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Second predictions folder from the same split")
    args = p.parse_args()
    labels = np.array(json.loads((args.root / "private/owners.json").read_text()))
    values, grouped = contributions(read_scores(args.pred / "scores.npy"), labels)
    rng = np.random.default_rng(2026)
    samples = rng.integers(0, len(values), size=(4000, len(values)))

    def summary(x):
        return {"mean": float(x.mean()),
                "image_cluster_95pct": np.percentile(x[samples].mean(1), [2.5, 97.5]).tolist()}

    result = {"mean_recall_pct": summary(values)}
    if args.reference:
        other, _ = contributions(read_scores(args.reference / "scores.npy"), labels)
        result["paired_difference_pp"] = summary(values - other)
    null = [grouped(rng.permutation(labels)).mean() for _ in range(1000)]
    result["shuffled_labels_pct"] = {"mean": float(np.mean(null)), "max": float(np.max(null))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
