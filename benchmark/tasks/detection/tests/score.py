"""PASCAL VOC2007 comp3. Standalone for both validation and offline judging."""
import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree

from hlbench.prediction import InvalidPredictionError, scoring


CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
           "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
FILE = "comp3_det_test_{}.txt"


def annotations(folder):
    gold = {}
    for path in sorted(folder.glob("*.xml")):
        objects = []
        for obj in ElementTree.parse(path).findall("object"):
            box = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            objects.append({"name": obj.findtext("name"), "difficult": bool(int(obj.findtext("difficult"))),
                            "box": box})
        gold[path.stem] = objects
    if not gold:
        raise ValueError(f"No XML annotations in {folder}")
    return gold


def detections(path, gold):
    if path.is_symlink() or not path.is_file():
        raise InvalidPredictionError(f"Expected regular file {path.name}")
    with path.open(encoding="ascii") as f:
        for line, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            try:
                key, conf, left, top, right, bottom = raw.split()
                score, x1, y1, x2, y2 = map(float, (conf, left, top, right, bottom))
                area = (x2 - x1 + 1) * (y2 - y1 + 1)
                if key not in gold or x1 > x2 or y1 > y2 or "_" in raw:
                    raise InvalidPredictionError("unknown image ID or invalid box")
                if not all(map(math.isfinite, [score, x1, y1, x2, y2, area])):
                    raise InvalidPredictionError("nonfinite detection")
            except ValueError as exc:
                raise InvalidPredictionError(f"{path.name} line {line}: {exc}") from exc
            yield score, key, (x1, y1, x2, y2)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]) + 1
    h = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if min(w, h) <= 0:
        return 0.0
    aa = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    ab = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return w * h / (aa + ab - w * h)


def evaluate(rows, objects, examples):
    """Evaluate a class, keeping the first matching XML object on equal IoU."""
    positives = sum(not obj["difficult"] for group in objects.values() for obj in group)
    used = set()
    tp = fp = ignored = 0
    best = [0.0] * 11
    for score, key, box in sorted(rows, key=lambda r: -r[0]):
        group = objects[key]
        overlap, match = 0.0, None
        for j, obj in enumerate(group):
            v = iou(box, obj["box"])
            if v > overlap:
                overlap, match = v, j
        if overlap < 0.5:
            fp += 1
            outcome = "false_positive"
        elif group[match]["difficult"]:
            ignored += 1
            outcome = "ignored"
        elif (key, match) in used:
            fp += 1
            outcome = "duplicate"
        else:
            tp += 1
            used.add((key, match))
            outcome = "true_positive"
            # Precision can only rise on a TP. Reproduce Octave 0:0.1:1
            # and the reference Python arange (e.g. 0.30000000000000004).
            for level in range(11):
                if tp / positives < level * 0.1:
                    break
                best[level] = max(best[level], tp / (tp + fp))
        if outcome not in examples:
            examples[outcome] = dict(id=key, confidence=score, box=box, iou=overlap,
                                     gold=group[match] if match is not None else None)
    return dict(ap=100 * sum(best) / 11, positives=positives, tp=tp, fp=fp, ignored=ignored)


def score(folder, pred, out, *, include_examples=True):
    gold = annotations(folder)
    per_class, examples = {}, []
    expected = {FILE.format(cls) for cls in CLASSES}
    if {p.name for p in pred.iterdir()} != expected:
        raise InvalidPredictionError("Expected one comp3_det_test_<class>.txt file for each of 20 classes")
    for cls in CLASSES:
        category = {k: [obj for obj in group if obj["name"] == cls] for k, group in gold.items()}
        sample = {}
        try:
            per_class[cls] = evaluate(detections(pred / FILE.format(cls), gold), category, sample)
        except UnicodeDecodeError as exc:
            raise InvalidPredictionError("Invalid detection encoding") from exc
        for outcome, row in sample.items():
            examples.append({"class": cls, "outcome": outcome, **row})
    result = dict(metric="VOC2007 mAP@0.5 (%)", n=len(gold), per_class=per_class,
                  score=sum(d["ap"] for d in per_class.values()) / len(CLASSES))
    out.mkdir(exist_ok=True, parents=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if include_examples:
        (out / "examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/data"))
    parser.add_argument("--dev", action="store_true", help="use labeled validation images")
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = args.root / ("dev" if args.dev else "private") / "Annotations"
    with scoring():
        print(json.dumps(score(labels, args.pred, args.out, include_examples=not args.dev)))
