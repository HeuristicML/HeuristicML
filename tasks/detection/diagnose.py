"""Auxiliary diagnostics. Reuse the VOC07 files and matching conventions unchanged."""
import argparse
from itertools import accumulate
import json
import math
from pathlib import Path

from score import CLASSES, FILE, annotations, detections, evaluate, iou


def diagnostics(rows, objects):
    # Independently reconstruct the ranking, then require agreement with the judge.
    primary = evaluate(rows, objects, {})
    npos = primary["positives"]
    matched = set()
    tp_precision = []
    counted = ignored = 0
    for _, key, box in sorted(rows, key=lambda r: -r[0]):
        group = objects[key]
        overlaps = [iou(box, gt["box"]) for gt in group]
        best = max(overlaps, default=0)
        if best >= 0.5:
            index = overlaps.index(best)
            if group[index]["difficult"]:
                ignored += 1
                continue
            if (key, index) not in matched:
                matched.add((key, index))
                tp_precision.append(len(matched) / (counted + 1))
        counted += 1
    tp = len(matched)
    if (tp, counted - tp, ignored) != (primary["tp"], primary["fp"], primary["ignored"]):
        raise ValueError("Match counts disagree with the primary scorer")

    # Only TPs increase recall. At each TP take the best precision from that
    # point onward. Every TP advances recall by exactly 1/npos.
    envelope = list(accumulate(reversed(tp_precision), max))
    envelope.reverse()
    samples = [next((p for j, p in enumerate(envelope, 1) if j / npos >= k * 0.1), 0)
               for k in range(11)]
    if abs(100 * sum(samples) / 11 - primary["ap"]) > 1e-9:
        raise ValueError("11-point AP disagrees with the primary scorer")
    return dict(tp=tp, fp=counted - tp, ignored=ignored, positives=npos,
                recall=100 * tp / npos if npos else 0,
                voc07_ap=primary["ap"], zero_recall_contribution=100 * samples[0] / 11,
                integral_ap=100 * math.fsum(envelope) / npos if npos else 0)


def summarize(folder, pred):
    gold = annotations(folder)
    if {p.name for p in pred.iterdir()} != {FILE.format(k) for k in CLASSES}:
        raise ValueError("Expected exactly 20 class files")
    parts = {}
    for cls in CLASSES:
        objects = {k: [obj for obj in group if obj["name"] == cls] for k, group in gold.items()}
        parts[cls] = diagnostics(list(detections(pred / FILE.format(cls), gold)), objects)

    def mean(field):
        return math.fsum(d[field] for d in parts.values()) / len(parts)

    totals = {k: sum(d[k] for d in parts.values()) for k in ["tp", "fp", "ignored", "positives"]}
    return dict(n=len(gold), units="AP and recall in percent, contribution in percentage points",
                voc07_map=mean("voc07_ap"), integral_map=mean("integral_ap"),
                zero_recall_contribution=mean("zero_recall_contribution"),
                micro_recall=100 * totals["tp"] / totals["positives"], macro_recall=mean("recall"),
                **totals, per_class=parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--out", type=Path, help="save full JSON including per-class diagnostics")
    args = parser.parse_args()
    result = summarize(args.root / ("dev" if args.dev else "private") / "Annotations", args.pred)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_class"}, allow_nan=False))
