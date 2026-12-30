"""Trusted ML Classics v0.1 replay. Freeze on the prepared host before development.

The operator keeps the frozen fingerprint outside all participant mounts. The
public gate receipt contains digests and measurements. Data, mappings, raw
replay logs, predictions and examples stay on the evaluator.
"""

import argparse
import contextlib
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from . import box, evaluate
from .api import dump


ROOT = Path(__file__).resolve().parents[1]
LEAN = "python:3.11@sha256:8ce0c4b7bad2a0939d3fe311e30f1f12b491b0ba335fe1f2daa1b99894588503"
METRICS = {
    "translation": ("BLEU", 6750),
    "rain": ("CSI-M", 256),
    "vision": ("mean_recall_pct", 6000),
    "speech": ("SI-SDRi (dB)", 3000),
    "detection": ("VOC2007 mAP@0.5 (%)", 4952),
    "compression": ("bits_per_byte", 1),
}
# Exact manifest bytes from the pilot replay receipts. Speech can also use
# OpenSLR train-clean-100 in place of pilot.tar, with identical WAV/ID hashes.
PILOT = {
    "translation": "2509ce126455ffaaf5b59c6229b302587b1e4abe503eb075b97a3384dd9910e8",
    "rain": "9cfc1f7761da12d1cd613ba05168de9cf29e1efd2d024133882d621d8547d8eb",
    "speech": "6fc3a7da86ee215e4c002665fd4da5faf5cdca6fb5225064f4207d41d2616bad",
    "detection": "897759fec9202b8a5dc73cf53c11bbebaa3d96c91f8ef0cd0c9e7fd408ea2e55",
    "compression": "e29f9f925427a25dba40f535cddf776d8137f45d6c10e23e505608496639ae32",
    "vision": "1825bd36e6abb6f163e910cb4938850e5e1c5df8a759038f3e916cb88ebbba29",
}
OPENSLR = "054d716b0936acd69d157ebc4b6943143a8d15b680f33f7a8f74dd88fcab5817"
VISION_INVARIANTS = "14248c86c8fd0ca96076da69221bdeeb718eff6db8fc7a7d8eca7a69bc5bdbee"
RETIRED_TEST_ORDERS = (
    "1dca34b68c7e6655b208fa2faccacee4b7654062298acd28ed511d4ba9858652",
    "24dfb444f50a2e06a2de4bd50bb0915b08da2b247bd0ff4e2423a431bff6f503",
)


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


class GateError(ValueError):
    """A fixed diagnostic safe to export without paths or raw data."""


def require(condition, message):
    if not condition:
        raise GateError(message)


def _inventory(root):
    """Reject unexpected filesystem types, including links on directory paths."""
    files = {}

    def visit(directory):
        require(not directory.is_symlink() and directory.is_dir(), "Invalid data directory")
        for path in directory.iterdir():
            require(not path.is_symlink(), "Unexpected data link")
            if path.is_dir():
                visit(path)
            else:
                require(path.is_file(), "Unexpected data file type")
                files[path.relative_to(root).as_posix()] = box.sha(path)

    visit(root)
    for name in ("train", "dev", "test", "private"):
        require((root / name).is_dir(), "Missing split")
    return files


def _vision(root, manifest, files, historical):
    # All fields other than the four order-dependent hashes are pinned.
    invariant = {k: v for k, v in manifest.items() if k != "permutation_sha256"}
    keys = ("owners_sha256", "captions_sha256", "rgb_sha256_sequence_sha256")
    invariant["splits"] = {
        s: {k: v for k, v in row.items() if k not in keys} for s, row in manifest["splits"].items()
    }
    require(digest(invariant) == VISION_INVARIANTS, "Unexpected Flickr8k recipe")
    require(files["private/orders.json"] == manifest["permutation_sha256"], "Changed permutations")
    orders = read(root / "private/orders.json")
    require(set(orders) == set(manifest["splits"]), "Unexpected Flickr8k splits")
    expected = {"private/orders.json"}
    for split, row in manifest["splits"].items():
        folder = split if split == "test" else split + "/input"
        owner_path = ("private" if split == "test" else split) + "/owners.json"
        caption_path = folder + "/captions.json"
        n = row["images"]
        expected.update((owner_path, caption_path))
        expected.update(f"{folder}/images/{i:04d}.png" for i in range(n))
        require(
            files[owner_path] == row["owners_sha256"]
            and files[caption_path] == row["captions_sha256"]
            and re.fullmatch("[a-f0-9]{64}", row["rgb_sha256_sequence_sha256"]),
            "Changed Flickr8k labels or captions",
        )
        images, captions = orders[split]
        for order, size in ((images, n), (captions, 5 * n)):
            require(
                all(type(i) is int for i in order) and sorted(order) == list(range(size)),
                "Invalid Flickr8k permutation",
            )
        if split == "test" and not historical:
            require(
                digest(images) != RETIRED_TEST_ORDERS[0]
                and digest(captions) != RETIRED_TEST_ORDERS[1],
                "Partial reuse of a retired test ordering",
            )
        positions = {original: i for i, original in enumerate(images)}
        owners = read(root / owner_path)
        require(
            all(type(i) is int for i in owners) and owners == [positions[j // 5] for j in captions],
            "Wrong caption ownership",
        )
        texts = read(root / caption_path)
        require(
            len(texts) == 5 * n and len(set(texts)) == row["unique_strings"],
            "Wrong Flickr8k caption pool",
        )
    return expected


def _detection(root, manifest, files):
    expected = {"dev/score.py", "private/original_ids.json"}
    require(
        files["dev/score.py"] == box.sha(ROOT / "tasks/detection/score.py"),
        "Development and test scorers differ",
    )
    ids = set()
    for split, row in manifest["splits"].items():
        folder = split if split == "test" else split + "/input"
        labels = "private" if split == "test" else split
        group = sorted(p.stem for p in (root / folder).glob("*.jpg"))
        require(len(group) == row["n"] and not ids.intersection(group), "Wrong VOC split")
        ids.update(group)
        image_hash = sha256()
        for key in group:
            path = f"{folder}/{key}.jpg"
            image_hash.update(key.encode() + bytes.fromhex(files[path]))
            expected.update((path, f"{labels}/Annotations/{key}.xml"))
        require(image_hash.hexdigest() == row["images_sha256"], "VOC images changed")
        if split != "test":
            masks = {p.stem for p in (root / split / "SegmentationClass").glob("*.png")}
            require(
                len(masks) == {"train": 209, "dev": 213}[split] and masks.issubset(group),
                "Wrong VOC masks",
            )
            for folder in ("SegmentationClass", "SegmentationObject"):
                expected.update(f"{split}/{folder}/{key}.png" for key in masks)
    mapping = read(root / "private/original_ids.json")
    require(
        set(mapping) == ids
        and all(
            sha256(f"hlbench-voc07-{v}".encode()).hexdigest()[:20] == k for k, v in mapping.items()
        ),
        "VOC IDs changed",
    )
    return expected


def _speech(root, manifest, files):
    expected = {"private/pair_groups.json"}
    for split, row in manifest["splits"].items():
        labels = "private" if split == "test" else split
        index = labels + "/ids.csv"
        expected.add(index)
        require(files[index] == row["ids_sha256"], "Speech identities changed")
        wav = sha256()
        for i in range(row["n"]):
            for folder in (split + "/input", labels + "/s1", labels + "/s2"):
                path = f"{folder}/{i:06d}.wav"
                expected.add(path)
                wav.update((root / path).read_bytes())
        require(wav.hexdigest() == row["wav_sha256"], "Speech waveforms changed")
    groups = read(root / "private/pair_groups.json")
    require(
        set(groups) == {f"{i:06d}.wav" for i in range(3000)}
        and sum(v == "same" for v in groups.values()) == 1486
        and sum(v == "different" for v in groups.values()) == 1514,
        "Invalid speech group mapping",
    )
    return expected


def _check_data(task, root, files):
    historical = files["manifest.json"] == PILOT[task]
    require(
        historical or task == "vision" or (task == "speech" and files["manifest.json"] == OPENSLR),
        "Unexpected pilot manifest",
    )
    manifest = read(root / "manifest.json")
    if task == "vision":
        expected = _vision(root, manifest, files, historical)
    elif task == "detection":
        expected = _detection(root, manifest, files)
    elif task == "speech":
        expected = _speech(root, manifest, files)
    elif task == "rain":
        expected = set()
        for split, rows in manifest["splits"].items():
            labels = "private" if split == "test" else split + "/target"
            for row in rows:
                for folder, count in ((split + "/input", 13), (labels, 12)):
                    path = f"{folder}/{row['name']}"
                    expected.add(path)
                    # The pinned recipe emits contiguous uint8 arrays with a 128-byte header.
                    require(
                        (root / path).stat().st_size == 128 + count * 384 * 384,
                        "Invalid SEVIR file size",
                    )
    else:
        pinned = (
            manifest["sha256"]
            if task == "translation"
            else {s + "/input": manifest[s]["sha256"] for s in ("dev", "test")}
        )
        require(all(files[k] == v for k, v in pinned.items()), "Changed corpus bytes")
        expected = set(pinned)
        if task == "compression":
            expected.add("private/sha256")
            require(
                (root / "private/sha256").read_text().strip() == pinned["test/input"],
                "Invalid corpus checksum",
            )
    require(set(files) == expected | {"manifest.json"}, "Unexpected or missing data files")


def _grader(task):
    names = ["score.py"]
    if task == "speech":
        names.append("module_si_sdr.py")
    return {name: box.sha(ROOT / "tasks" / task / name) for name in names}


def fingerprint(task: str, data: Path, image=None) -> dict:
    """Bind the actual bytes on all mounts and judge inputs to the task recipe."""
    metric, n = METRICS[task]
    tag = image or (LEAN if task == "compression" else box.IMAGE)
    require(not tag.startswith("-"), "Invalid image tag")
    try:
        image_id = box.image_id(tag)
        if task == "compression":
            require(image_id == box.image_id(LEAN), "Compression requires the pinned lean image")
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Image inspection failed") from exc
    require(re.fullmatch("sha256:[0-9a-f]{64}", image_id), "Missing Docker image identity")
    files = _inventory(Path(data))
    _check_data(task, Path(data), files)
    result = dict(
        version="ml-classics-v0.1",
        task=task,
        metric=metric,
        n=n,
        manifest_sha256=files["manifest.json"],
        content_sha256=digest(files),
        image_id=image_id,
        grader_sha256=digest(_grader(task)),
        cpus=4,
        memory="16g",
        limit_s=3600,
        judge_limit_s=1800,
    )
    if task == "vision":
        result["permutation_sha256"] = files["private/orders.json"]
        result["vision_order"] = "historical" if files["manifest.json"] == PILOT[task] else "new"
    return result


def _number(x, low=-math.inf, high=math.inf):
    require(
        type(x) in (int, float) and math.isfinite(x) and low <= x <= high, "Invalid measurement"
    )
    return x


def _count(x):
    require(type(x) is int and x >= 0, "Invalid count")
    return x


def _same(value, computed):
    require(
        math.isclose(_number(value), computed, rel_tol=1e-10, abs_tol=1e-12),
        "Inconsistent measurements",
    )


def _rain_score(m):
    require(
        m["split"] == "test"
        and m["scale"] == "pilot"
        and _count(m["fold"]) == 0
        and m["events_sha256"]
        == "99981d56ba9d6bced56e8ca1689c507ec1fcb7d752523c21fd87ffdae3413439",
        "Wrong SEVIR cohort",
    )
    # Earthformer SEVIRSkillScore mode 0 pools the full lead axis before division.
    thresholds = (16, 74, 133, 160, 181, 219)
    counts = m["counts_by_threshold_lead_hmf"]
    require(len(counts) == len(thresholds), "Wrong threshold count")
    csi = []
    for threshold, leads in zip(thresholds, counts):
        require(
            len(leads) == 12
            and all(len(row) == 3 and sum(map(_count, row)) <= 256 * 384 * 384 for row in leads),
            "Invalid radar counts",
        )
        hits, misses, false = map(sum, zip(*leads))
        csi.append(hits / (hits + misses + false + 0.0001))
        _same(m["csi"][str(threshold)], csi[-1])
    _same(_number(m["mse"], 0, 1), _number(m["sse_vil"], 0) / (255**2 * 256 * 12 * 384**2))
    return sum(csi) / 6


def check_grade(task, m):
    """Validate the native denominator and reconstruct the headline from its components."""
    metric, n = METRICS[task]
    require(m["metric"] == metric and _count(m["n"]) == n, "Wrong metric or test scope")
    if task == "rain":
        computed = _rain_score(m)
    elif task == "compression":
        require(
            m["exact_match"] is True
            and _count(m["input_bytes"]) == 100_000_000
            and _count(m["archive_bytes"]) > 0,
            "Invalid enwik8 round trip",
        )
        computed = 8 * m["archive_bytes"] / m["input_bytes"]
        _same(
            m["bits_per_byte_with_submission"],
            computed + 8 * _count(m["submission_bytes"]) / m["input_bytes"],
        )
    elif task == "detection":
        classes = (
            "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog "
            "horse motorbike person pottedplant sheep sofa train tvmonitor"
        ).split()
        rows = m["per_class"]
        require(
            set(rows) == set(classes)
            and sum(_count(r["positives"]) for r in rows.values()) == 12032,
            "Wrong VOC classes or positives",
        )
        computed = sum(_number(r["ap"], 0, 100.0000000001) for r in rows.values()) / 20
    elif task == "vision":
        require((_count(m["images"]), _count(m["captions"])) == (1000, 5000), "Wrong gallery size")
        recalls = []
        # Kiros et al. evaluation.py counts any hit for image queries, and one
        # owner for caption queries. Weight each of the six percentages equally.
        for direction, size in (("i2t", 1000), ("t2i", 5000)):
            values = [_number(m[f"{direction}_r{k}"], 0, 100) for k in (1, 5, 10)]
            require(sorted(values) == values, "Non-monotone recall")
            for value in values:
                hits = value * size / 100
                _same(hits, round(hits))
            recalls.extend(values)
        _same(m["rsum"], sum(recalls))
        computed = sum(recalls) / 6
    elif task == "speech":
        computed = _number(m["output_si_sdr"]) - _number(m["input_si_sdr"])
        a, b = m["same_recorded_sex"], m["different_recorded_sex"]
        require((_count(a["n"]), _count(b["n"])) == (1486, 1514), "Wrong speech groups")
        _same(computed, (1486 * _number(a["si_sdri"]) + 1514 * _number(b["si_sdri"])) / n)
    else:
        require(
            m["signature"] == "nrefs:1|case:lc|eff:no|tok:none|smooth:none|version:2.5.1"
            and _count(m["ref_len"]) == 131156
            and _count(m["hyp_len"]) >= n,
            "Wrong BLEU settings",
        )
        require(
            len(m["matched"]) == len(m["total"]) == 4 and m["total"][0] == m["hyp_len"],
            "Invalid BLEU order",
        )
        precisions = []
        for hit, total in zip(m["matched"], m["total"]):
            require(_count(hit) <= _count(total), "Invalid n-gram counts")
            precisions.append(hit / total if total else 0)
        bp = math.exp(min(0, 1 - m["ref_len"] / m["hyp_len"]))
        _same(m["brevity_penalty"], bp)
        computed = 100 * bp * math.prod(precisions) ** 0.25
    _same(m["score"], computed)


def _submission(task, solution):
    receipt = solution.parent / "submission.json"
    require(receipt.is_file() and not receipt.is_symlink(), "Missing submission receipt")
    sub = read(receipt)
    listed = sub["files_sha256"]
    require(isinstance(listed, dict) and sub.get("task", task) == task, "Wrong submission")
    require(not solution.is_symlink(), "Invalid solution directory")
    box.freeze(solution, list(listed), task)
    require(box.tree(solution) == listed, "Submission files changed")
    return listed, box.sha(receipt)


def _check_run(task, out, run, source, frozen, completed):
    # A timeout under different limits cannot be charged as a participant failure.
    require(run["task"] == task, "Wrong replay")
    require(
        run["source_sha256"] == source
        and run["manifest_sha256"] == frozen["manifest_sha256"] == box.sha(out / "manifest.json"),
        "Replay source or manifest changed",
    )
    require(run["solver_image"] == run["judge_image"] == frozen["image_id"], "Unexpected image")
    require(
        all(run["evaluator_sha256"][k] == v for k, v in _grader(task).items()),
        "Replay grader changed",
    )
    phases = ["encode", "decode", "score"] if task == "compression" else ["solve", "score"]
    if completed:
        require(run["status"] == "scored", "Missing grade")
    else:
        phases = phases[: len(run["steps"])]
    require([s["phase"] for s in run["steps"]] == phases, "Unexpected replay stages")
    for s in run["steps"]:
        require(
            s["image"] == frozen["image_id"]
            and s["cpus"] == 4
            and s["memory"] == "16g"
            and s["limit_s"] == (1800 if s["phase"] == "score" else 3600),
            "Wrong replay limits",
        )
        if completed:
            require(s["exit"] == 0 and s["timeout"] is False and s["oom"] is False, "Unclean stage")


def _check_results(task, out, solution, source):
    pred = out / "predictions"
    predictions = box.tree(pred)
    require(
        predictions and predictions == read(out / "predictions.sha256.json"), "Predictions changed"
    )
    m = read(out / "metrics.json")
    check_grade(task, m)
    if task == "compression":
        require(
            set(predictions) == {"archive", "restored"}
            and predictions["restored"]
            == "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"
            and (pred / "archive").stat().st_size == m["archive_bytes"],
            "Wrong compressed artifacts",
        )
        require(
            m["submission_bytes"] == sum((solution / f).stat().st_size for f in source),
            "Wrong source byte count",
        )
    result = dict(
        score=m["score"],
        metrics_sha256=box.sha(out / "metrics.json"),
        predictions_sha256=digest(predictions),
    )
    if task == "rain":
        result["mse"] = m["mse"]
    if task == "compression":
        for k in (
            "bits_per_byte_with_submission",
            "archive_bytes",
            "submission_bytes",
            "input_bytes",
        ):
            result[k] = m[k]
    return result


def _failure(run, exception):
    """Only assign invalid output for known participant-facing validation failures."""
    status = run.get("status")
    if status in ("invalid_archive", "invalid_decode"):
        return "invalid_output"
    if status in ("encode", "decode", "validating") and isinstance(exception, ValueError):
        return (
            "invalid_output"
            if str(exception).startswith("Refusing link or special file")
            else "integrity_error"
        )
    if not run.get("steps"):
        return "infrastructure"
    last = run["steps"][-1]
    if (
        last["exit"] in (125, 126, 127)
        and not last["timeout"]
        and not last["oom"]
        and (
            last["oom"] is None
            or (
                not last.get("usage")
                and last.get("output", "").startswith(("docker:", "Error response from daemon:"))
            )
        )
    ):
        return "infrastructure"
    if last["phase"] == "score":
        log = last.get("output", "")
        if status == "judge_error_or_invalid_output" and (
            re.search(
                r"(?m)^(?:UnicodeDecodeError:|(?:FileNotFoundError|IsADirectoryError): .*'/pred/)",
                log,
            )
            or re.search(
                r"(?m)^ValueError: (?:Expected (?:exactly|regular|one comp3|two raw|a regular|"
                r"NumPy|float32|6750 lines)|Empty archive|Unexpected input or restored|"
                r"Round trip failed|comp3_det_test_|predictions.en must|Use UTF-8|Empty translation|"
                r"Nonfinite output|Output must contain|provide one|expected an ordinary|expected numeric|"
                r"invalid (?:shape|file length|VIL)|Bad scores.npy|Every score must|"
                r"Cannot load file containing pickled|EOF: reading|the magic string)",
                log,
            )
        ):
            return "invalid_output"
        return "judge_error"
    if last["timeout"]:
        return "timeout"
    if last["oom"]:
        return "oom"
    if last["exit"]:
        return "solver_error"
    return "infrastructure"


def _timings(run):
    stages = []
    for s in run["steps"]:
        require(s["phase"] in ("encode", "decode", "solve", "score"), "Unknown replay stage")
        usage = s.get("usage")
        cpu = usage.get("cpu_s") if isinstance(usage, dict) else None
        if type(cpu) not in (int, float) or not 0 <= cpu < 2**63:
            cpu = None
        stages.append(
            dict(
                phase=s["phase"],
                elapsed_s=_number(s["elapsed_s"], 0),
                cpu_s=cpu,
                exit=int(s["exit"]),
                timeout=bool(s["timeout"]),
                oom=s["oom"] if type(s["oom"]) is bool else None,
            )
        )
    solve = [s for s in stages if s["phase"] != "score"]
    return dict(
        steps=stages,
        wall_s=round(sum(s["elapsed_s"] for s in solve), 3),
        cpu_s=(
            round(sum(s["cpu_s"] for s in solve), 3)
            if solve and all(s["cpu_s"] is not None for s in solve)
            else None
        ),
        judge_s=sum(s["elapsed_s"] for s in stages if s["phase"] == "score"),
        timeout=any(s["timeout"] for s in stages),
        oom=any(s["oom"] for s in stages),
    )


def replay(task, data, solution, out, frozen, image=None):
    """Run one clean replay and write a separate, whitelisted gate receipt."""
    data, solution, out, frozen = map(Path, (data, solution, out, frozen))
    require(
        all(not out.resolve().is_relative_to(p.resolve()) for p in (data, solution)),
        "Separate the output directory from replay inputs",
    )
    out.mkdir(parents=True)  # Reserve a new directory. Never replace a previous run.
    metric, n = METRICS[task]
    gate = dict(task=task, metric=metric, n=n, score=None, metrics_sha256=None)
    status = "invalid_submission"
    try:
        source, receipt = _submission(task, solution)
        gate.update(source_sha256=digest(source), submission_sha256=receipt)
        status = "frozen_mismatch"
        pinned = read(frozen)
        current = fingerprint(task, data, image)
        require(digest(current) == digest(pinned), "Data, image or grader differ from freeze")
        gate.update(current, frozen_sha256=box.sha(frozen))
        status = "infrastructure"
        raw = out / ".replay"
        failure = None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate.replay(task, data, solution, raw, image=current["image_id"], seconds=3600)
        except Exception as exc:
            failure = exc
        finally:
            if raw.is_dir():
                for path in raw.iterdir():
                    path.rename(out / path.name)
                raw.rmdir()
        run = read(out / "run.json")
        gate.update(_timings(run), run_sha256=box.sha(out / "run.json"))
        status = "integrity_error"
        require(
            _submission(task, solution) == (source, receipt), "Submission changed during replay"
        )
        require(
            fingerprint(task, data, image) == current and box.sha(frozen) == gate["frozen_sha256"],
            "Frozen inputs changed during replay",
        )
        _check_run(task, out, run, source, current, completed=failure is None)
        if failure is not None:
            status = _failure(run, failure)
        else:
            gate.update(_check_results(task, out, solution, source))
            status = "scored"
    except Exception as exc:
        # Never export arbitrary exception text, user paths, shell logs or examples.
        gate["error_type"] = type(exc).__name__
        if isinstance(exc, GateError):
            gate["reason"] = str(exc)
        if isinstance(exc, RuntimeError):
            status = "infrastructure"
    gate["status"] = status
    dump(out / "gate.json", gate)
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    for name in ("fingerprint", "replay"):
        sub = command.add_parser(name)
        sub.add_argument("task", choices=METRICS)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--image")
        if name == "replay":
            for field in ("solution", "out", "frozen"):
                sub.add_argument("--" + field, type=Path, required=True)
    args = vars(parser.parse_args())
    name = args.pop("command")
    try:
        result = fingerprint(**args) if name == "fingerprint" else replay(**args)
    except Exception as exc:
        parser.error(str(exc) if isinstance(exc, GateError) else type(exc).__name__)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if name == "replay" and result["status"] != "scored":
        sys.exit(1)


if __name__ == "__main__":
    main()
