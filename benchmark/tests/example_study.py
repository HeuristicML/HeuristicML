"""Run from a standalone example checkout, after adding and removing tasks."""

import sys
from pathlib import Path

from hlbench import classics, comparison, records, table


def check(manifest):
    freeze = classics.Registration(manifest).freeze
    (task,) = manifest["tasks"]
    (model,) = manifest["rules"]["models"]

    def build(rows):
        return comparison.build(
            rows, {}, tasks=[task], roster=manifest["rules"]["models"], freeze=freeze
        )

    rows = [
        dict(
            id=f"{model}-{task}-{wave}",
            wave=wave,
            model=model,
            task=task,
            score=score,
            metrics=dict(n=3, metric="MAE", score=score, total=3 * score),
            delivered=True,
            status="scored",
            eligibility="eligible",
            review_sha256="b" * 64,
            freeze=freeze,
        )
        for wave, score in enumerate([0, 50, 101, 150, 204], 1)
    ]
    (cell,) = build(rows)["cells"]
    assert cell["mean"] == 101 and cell["std"] > 0
    assert "MAE" in table.render(build(rows))
    assert build(rows[:-1])["cells"][0]["mean"] is None
    rows[-1]["eligibility"] = "excluded"
    assert build(rows)["cells"][0]["mean"] is None
    rows[-1]["metrics"]["total"] += 1
    try:
        build(rows)
    except ValueError:
        return
    raise AssertionError("Accepted a different measurement")


if __name__ == "__main__":
    check(records.read(Path(sys.argv[1])))
