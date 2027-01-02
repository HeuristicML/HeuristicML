import argparse
import json
from pathlib import Path

from hlbench.prediction import InvalidPredictionError, scoring

parser = argparse.ArgumentParser()
for name in ("root", "pred", "out"):
    parser.add_argument("--" + name, type=Path, required=True)
args = parser.parse_args()
target = [int(x) for x in (args.root / "private/target").read_text().splitlines()]
with scoring():
    try:
        values = [int(x) for x in (args.pred / "predictions").read_text().splitlines()]
    except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
        raise InvalidPredictionError("Expected integer predictions") from exc
    if len(values) != len(target):
        raise InvalidPredictionError("Wrong number of rows")
errors = [abs(x - y) for x, y in zip(target, values)]
args.out.mkdir()
metrics = dict(metric="MAE", n=len(errors), score=sum(errors) / len(errors), total=sum(errors))
(args.out / "metrics.json").write_text(json.dumps(metrics))
(args.out / "examples.json").write_text(json.dumps(errors))
