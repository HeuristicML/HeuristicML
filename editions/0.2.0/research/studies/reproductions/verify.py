"""Check the frozen pilot replay study. Only reads files, never executes a submission."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p / "tasks").is_dir()), Path.cwd())
PILOT = HERE / "pilot"
SNAPSHOT = "df06076c9adb47c23afee1b8fa94d3c77d7daee47d587e1cbddce903620b75b7"
TASKS = ("compression", "detection", "rain", "speech", "translation", "vision")
SOURCES = [f"{t}-base" for t in TASKS] + [
    "compression-01", "detection-02", "rain-01", "speech-01", "translation-01", "vision-01",
]


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked {path.name}")
    return json.loads(path.read_bytes())


def file_hash(path):
    require(path.is_file() and not path.is_symlink(), "Missing or linked file")
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def index(folder):
    require(folder.is_dir() and not folder.is_symlink(), "Expected a directory")
    files = {}
    for path in folder.rglob("*"):
        require(not path.is_symlink(), "Unexpected link")
        if not path.is_dir():
            files[path.relative_to(folder).as_posix()] = file_hash(path)
    return files


def historical(pilot, name):
    task = name.split("-")[0]
    if name.endswith("-base"):
        ref = read(pilot / "baselines.json")[task]
        tree = ROOT / "tasks" / task / "baseline"
    else:
        receipt = read(pilot / name / "receipt.json")
        require(receipt["name"] == name and receipt["eligibility"] == "eligible"
                and receipt["parent"] is None, f"Unexpected historical submission {name}")
        ref = receipt["replay"]
        tree = pilot / name / "solution"
    require(ref["stage"] == "scored" and ref["task"] == task, f"Invalid pilot grade for {name}")
    require(index(tree) == ref["source_sha256"], f"Source changed for {name}")
    return ref


def check_steps(name, stages, steps, pilot_steps):
    phases = ["encode", "decode", "score"] if name.startswith("compression-") else ["solve", "score"]
    require(set(steps) == set(phases) and [s["phase"] for s in pilot_steps] == phases,
            f"Incorrect stage coverage for {name}")
    for old in pilot_steps:
        phase = old["phase"]
        limit = stages["judge_limit_s" if phase == "score" else "entry_limit_s"]
        require(old["limit_s"] == limit and all(old[k] == stages[k]
                for k in ("cpus", "memory", "exit", "oom", "timeout")), f"Stage settings differ for {name}")
        step = steps[phase]
        require(all(math.isfinite(step[k]) and step[k] > 0 for k in ("cpu_s", "elapsed_s")),
                f"Invalid stage time for {name}")


def verify(bundle, pilot):
    require(digest(bundle) == SNAPSHOT, "Receipts differ from the study snapshot")
    require(bundle["format"] == "heuristicml.reproductions.v1" and bundle["platform"] == "linux/amd64",
            "Wrong study or platform")
    runs = bundle["replays"]
    require(set(bundle["tasks"]) == set(TASKS) and set(runs) == {*SOURCES, "rain-repeat"},
            "Expected six controls, six programs and the SEVIR repeat")
    framework = bundle["framework"]["first_twelve_sha256"]
    extra = bundle["framework"]["rain_repeat_added_sha256"]
    require(len(framework) == 10 and len(extra) == 11 and framework.keys().isdisjoint(extra),
            "Inconsistent framework inventories")
    checks = {}
    for name, row in runs.items():
        source = "rain-01" if name == "rain-repeat" else name
        old = historical(pilot, source)
        task = old["task"]
        data = bundle["tasks"][task]
        require(data["image"] == old["solver_image"] == old["judge_image"]
                and data["manifest_sha256"] == old["manifest_sha256"]
                and data["judge_sha256"]["score.py"] == old["score_py_sha256"]
                and row["source_index_sha256"] == digest(old["source_sha256"]),
                f"Input, judge or image mismatch for {name}")
        for module, expected in data["judge_sha256"].items():
            base = PILOT if task == "detection" and module == "score.py" else ROOT
            require(file_hash(base / "tasks" / task / module) == expected, f"Judge changed for {name}")
        for module in ("box.py", "evaluate.py"):
            expected = framework[module]
            base = PILOT if module == "box.py" else ROOT
            require(old["framework_sha256"][module] == expected
                    and file_hash(base / "hlbench" / module) == expected, f"Replay driver changed for {name}")
        check_steps(name, bundle["stages"], row["steps"], old["steps"])
        m = row.get("metrics", old["metrics"])
        for key in ("metric", "n"):
            require(data[key] == m[key] == old["metrics"][key], f"Evaluation scope differs for {name}")
        require(row["score"] == m["score"] and row["metrics_sha256"] == digest(m),
                f"Invalid metrics for {name}")
        if task == "rain":
            require(row["mse"] == m["mse"] and m["n"] == 256 and m["fold"] == 0,
                    "Wrong radar result or scope")
        exact = row["prediction_index_sha256"] == old["prediction_index_sha256"]
        require(0 <= row["matched_files"] <= data["prediction_files"]
                and exact == (row["matched_files"] == data["prediction_files"]),
                f"File agreement is inconsistent for {name}")
        checks[name] = (row["score"] == old["metrics"]["score"],
                        row["metrics_sha256"] == digest(old["metrics"]), exact)
    return checks


def compare(folder, ref, bundle):
    """Compare a local evaluation to the original pilot, including the actual prediction bytes."""
    run = read(folder / "run.json")
    metrics = read(folder / "metrics.json")
    require(run["status"] == "scored" and run["task"] == ref["task"], "Wrong or incomplete local run")
    require(file_hash(folder / "manifest.json") == run["manifest_sha256"], "Local data receipt changed")
    outputs = index(folder / "predictions")
    require(outputs == read(folder / "predictions.sha256.json"), "Local prediction index is stale")
    old = ref["metrics"]
    require((metrics["metric"], metrics["n"]) == (old["metric"], old["n"]), "Wrong metric or denominator")
    flags = {key: run[key] == ref[key] for key in ("source_sha256", "manifest_sha256")}
    images = {key: run[key] == ref[key] for key in ("solver_image", "judge_image")}
    judge = bundle["tasks"][ref["task"]]["judge_sha256"]
    flags["scorer"] = all(run["evaluator_sha256"][k] == v for k, v in judge.items())
    flags["driver"] = all(run["framework_sha256"][k] == ref["framework_sha256"][k]
                          for k in ("box.py", "evaluate.py"))
    keys = ("phase", "limit_s", "cpus", "memory", "exit", "oom", "timeout")
    flags["stages"] = [[s[k] for k in keys] for s in run["steps"]] == [
        [s[k] for k in keys] for s in ref["steps"]]
    flags["metrics"] = digest(metrics) == digest(old)
    flags["predictions"] = digest(outputs) == ref["prediction_index_sha256"]
    print(f"Local {metrics['metric']} {metrics['score']:.10g} | pilot {old['score']:.10g}")
    for group in (flags, images):
        print(" | ".join(f"{k} {'match' if same else 'DIFFERS'}" for k, same in group.items()))
    if not all(images.values()):
        print("Image digests differ. Check versions before treating these as identical environments.")
    return all(flags.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    parser.add_argument("--compare", nargs=2, metavar=("SOURCE", "RUN_DIR"),
                        help="Also compare an existing local run to its pilot receipt")
    args = parser.parse_args()
    pilot = args.evidence / "pilot"
    bundle = read(HERE / "receipts.json")
    results = verify(bundle, pilot)
    totals = [sum(field) for field in zip(*results.values())]
    print(f"13 replays of 12 sources | {totals[0]}/13 grades, {totals[1]}/13 full metrics, "
          f"{totals[2]}/13 prediction indexes match the pilot")
    for k, values in results.items():
        if not all(values):
            print(f"{k} | grade, metrics, prediction index match = {values}")
    if args.compare:
        name, folder = args.compare
        require(name in SOURCES, "Use one of the twelve source names in the report")
        if not compare(Path(folder), historical(pilot, name), bundle):
            return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        sys.exit(f"Replay check failed: {exc}")
