"""Check and report on a second replay of the release sources, outside scoring."""

from collections import Counter
import hashlib
import json
from pathlib import Path

FOLDER = Path("research/studies/authoring")


def read(path):
    return json.loads(path.read_bytes())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def compare(root, record, validate_replay, validate_metric, fingerprint_digest):
    suite = root / "suites/ml-classics"
    original = read(suite / "freeze.json")["tasks"]
    fingerprints = record["fingerprints"]
    require(set(fingerprints) == set(original), "Incomplete rebuild fingerprint set")
    for task, original_task in original.items():
        a = original_task["data"]
        b = fingerprints[task]
        allowed = set() if task == "compression" else {"image_id"}
        require(
            set(a) == set(b) and {k for k in a if a[k] != b[k]} == allowed,
            "Rebuild changed the data or evaluation conditions",
        )
    rows = read(suite / "results.json")["trials"]
    names = [r["id"] for r in rows if r["delivered"]]
    require(set(names) == set(record["checks"]), "Missing or additional rebuild")
    results = []
    for ident in names:
        folder = root / "trials" / ident
        first = read(folder / "receipt.json")["gate"]
        second = record["checks"][ident]
        validate_replay(second)
        task = first["task"]
        for key in ("task", "source_sha256", "submission_sha256"):
            require(first[key] == second[key], "Checked a different program")
        fp = fingerprints[task]
        require(
            all(k == "version" or second[k] == v for k, v in fp.items())
            and second["frozen_sha256"] == fingerprint_digest(fp),
            "Incorrect rebuild fingerprint",
        )
        path = root / FOLDER / "rebuild-metrics" / (ident + ".json")
        if second["status"] == "scored":
            if first["metrics_sha256"] == second["metrics_sha256"]:
                require(not path.exists(), "Duplicate metrics")
                path = folder / "metrics.json"
            require(
                hashlib.sha256(path.read_bytes()).hexdigest() == second["metrics_sha256"],
                "Rebuild metrics changed",
            )
            metric = read(path)
            validate_metric(task, metric)
            require(metric["score"] == second["score"], "Wrong rebuilt grade")
            for key in (
                "mse",
                "bits_per_byte_with_submission",
                "archive_bytes",
                "submission_bytes",
                "input_bytes",
            ):
                if key in metric:
                    require(second[key] == metric[key], "Wrong additional measurement")
        else:
            require(
                second["score"] is None and second["metrics_sha256"] is None and not path.exists(),
                "Unexpected grade on rebuild failure",
            )
        both = first["status"] == second["status"] == "scored"
        results.append(
            dict(
                id=ident,
                task=task,
                original=first["status"],
                rebuild=second["status"],
                original_score=first["score"],
                rebuild_score=second["score"],
                both_scored=both,
                score_equal=(first["score"] == second["score"]) if both else None,
                delta=(second["score"] - first["score"]) if both else None,
                metrics_equal=(first["metrics_sha256"] == second["metrics_sha256"])
                if both
                else None,
                predictions_equal=(first["predictions_sha256"] == second["predictions_sha256"])
                if both
                else None,
                original_s=first["wall_s"],
                rebuild_s=second["wall_s"],
            )
        )
    return dict(
        checked=len(names),
        original_status=dict(Counter(r["original"] for r in results)),
        rebuild_status=dict(Counter(r["rebuild"] for r in results)),
        status_equal=sum(r["original"] == r["rebuild"] for r in results),
        both_scored=sum(r["both_scored"] for r in results),
        score_equal=sum(r["score_equal"] is True for r in results),
        metrics_equal=sum(r["metrics_equal"] is True for r in results),
        predictions_equal=sum(r["predictions_equal"] is True for r in results),
        results=results,
    )


def table(report):
    lines = [
        "## Observed outcomes",
        "",
        f"The replay status matched for **{report['status_equal']}/{report['checked']}** delivered programs. "
        f"Among the **{report['both_scored']}** pairs with two numeric grades, "
        f"{report['score_equal']} matched exactly on the primary score, "
        f"{report['metrics_equal']} matched the entire metrics file and "
        f"{report['predictions_equal']} matched the prediction index.",
        "",
        "A dash means no pair of numeric grades. The original grade remains the result of record. "
        "The [machine-readable comparison](rebuilds.json) gives full precision, separate timings, "
        "stage outcomes and hashes. A link on a rebuilt grade opens its changed metrics file. "
        "Solver seconds exclude the judge.",
        "",
        "| Attempt | Original | Rebuild | Exact metrics | Exact predictions | Solver seconds |",
        "|---|---:|---:|:---:|:---:|---:|",
    ]

    def cell(x):
        return "—" if x is None else ("Yes" if x else "No")

    def grade(r, k):
        s = r[k + "_score"]
        return r[k] if s is None else f"{s:.7g}"

    for r in report["results"]:
        ident = r["id"]
        b = grade(r, "rebuild")
        if r["rebuild_score"] is not None and not r["metrics_equal"]:
            b = f"[{b}](rebuild-metrics/{ident}.json)"
        lines.append(
            f"| [{ident}](../../../trials/{ident}/receipt.json) | {grade(r, 'original')} | {b} "
            f"| {cell(r['metrics_equal'])} | {cell(r['predictions_equal'])} "
            f"| {r['original_s']:.1f} → {r['rebuild_s']:.1f} |"
        )
    return "\n".join(lines) + "\n"
