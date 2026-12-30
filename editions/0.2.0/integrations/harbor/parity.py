"""Compare a free direct participant run with an independent real Harbor invocation."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from examples.participant import driver
from hlbench import box, evaluate, judge
from hlbench.protocol import RULES, digest
from hlbench.transport import read, write

from .fixed import probe
from .operator_run import require


def direct(root, task, case, image, data, frozen):
    attempt = root / "direct"
    options = [
        task,
        "--out",
        attempt,
        "--provider",
        "local",
        "--model",
        "script-v1",
        "--effort",
        "none",
        "--image",
        image,
    ]
    options += ["--data", data] if data else ["--synthetic"]
    with (root / "direct.log").open("x") as log:
        end = driver.run(options, probe(task, case), log=log)
    if end["snapshot"] is None:
        return {"status": end["status"]}
    solution = attempt / "solution"
    out = attempt / "evaluation"
    if data:
        return judge.replay(task, data, solution, out, frozen, image=image)
    try:
        grade = evaluate.replay(task, attempt / "fixture", solution, out, image=image)
    except (RuntimeError, ValueError) as exc:
        return {"status": judge._failure(read(out / "run.json"), exc)}
    return {"status": "scored", **grade}


def harbor(root, args):
    run = root / "harbor"
    subprocess.run(
        [sys.executable, "-m", "integrations.harbor.adapter", "--out", run, *args], check=True
    )
    with (root / "harbor.log").open("x") as log:
        subprocess.run(
            [Path(sys.executable).with_name("harbor"), "run", "-c", run / "job.json"],
            env={**os.environ, "HARBOR_TELEMETRY": "0", "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
            stdout=log,
            stderr=log,
            check=True,
        )
    job = run / "jobs/check"
    [trial] = job.glob("*/result.json")
    result = read(trial)
    require(
        not result["exception_info"] and result["verifier_environment_mode"] == "separate",
        "Harbor exception or wrong verifier. Inspect the private job.",
    )
    require(read(job / "result.json")["stats"]["n_retries"] == 0, "Unexpected retry")
    native = read(trial.parent / "verifier/native.json")
    reward = result["verifier_result"]["rewards"]
    expected = None if native["score"] is None else {native["metric"]: native["score"]}
    require(
        reward == expected and result["reward_valid"] == (expected is not None),
        "Harbor changed a native grade or invented a failure score",
    )
    require(
        (trial.parent / "verifier/reward.json").exists() == (reward is not None),
        "Inconsistent reward file",
    )
    return native


def keys(row, names):
    return {k: row[k] for k in names.split()}


def compare(root, task, case, gate, native):
    left, right = root / "direct", root / "harbor/private/attempt"
    out = right.parent / "evaluation"
    state = read(left / "state.json")
    expected = {"refused": "refused", "invalid": "invalid_output", "error": "solver_error"}.get(
        case, "scored"
    )
    require(gate["status"] == native["status"] == expected, "Wrong outcome")
    require(native["eligibility"] == "unavailable", "Probe cannot qualify")
    spec = RULES["tasks"][task]
    require(
        keys(native, "task metric direction unit")
        == {"task": task, **keys(spec, "metric direction unit")},
        "Changed metric or scale",
    )
    for name in ("prompt.md", "freeze.json", "fingerprint.json"):
        require(box.sha(left / name) == box.sha(right / name), f"{name} differs")
    for name in ("turns", "active", "reason", "delivered", "usd", "held_usd", "rollovers"):
        require(state[name] == native[name], f"{name} differs")
    require(state["usd"] == state["held_usd"] == 0, "Not a free probe")
    for i in range(1, state["turns"] + 1):
        rel = Path("turns") / str(i) / "call-0/answer.json"
        require(
            read(left / rel)["reply"] == read(right / rel)["reply"], "Scripted responses differ"
        )
    fields = "at_s snapshot turns source_sha256 carried_forward usd held_usd"
    require(
        [m["at_s"] for m in native["milestones"]] == RULES["milestones_s"]
        and [keys(m, fields) for m in state["milestones"]]
        == [keys(m, fields) for m in native["milestones"]],
        "Checkpoint mismatch",
    )
    require(
        native["expected_n"] == (2 if native["mode"] == "demo" else spec["n"]),
        "Wrong declared scope",
    )
    if state["active"]:
        files = box.tree(left / "solution")
        require(
            files == box.tree(right / "solution") and digest(files) == native["source_sha256"],
            "Nominated sources differ",
        )
        # Each controller creates a fresh UUID, hence a different receipt hash.
        receipts = [read(p / "submission.json") for p in (left, right)]
        require(
            receipts[0].pop("trial") != receipts[1].pop("trial")
            and receipts[0] == receipts[1]
            and box.sha(right / "submission.json") == native["submission_sha256"],
            "Different selection or reused trial",
        )
        raw = left / "evaluation"
        require(
            box.tree(raw / "predictions") == box.tree(out / "predictions"), "Predictions differ"
        )
        stage_fields = "phase image cpus memory limit_s exit oom timeout"
        runs = [read(p / "run.json") for p in (raw, out)]
        require(
            [keys(s, stage_fields) for s in runs[0]["steps"]]
            == [keys(s, stage_fields) for s in runs[1]["steps"]],
            "Stage or failure mismatch",
        )
        if (raw / "gate.json").exists():
            bound = "source_sha256 manifest_sha256 image_id content_sha256 grader_sha256 frozen_sha256 status score metric n"
            require(keys(gate, bound) == keys(read(out / "gate.json"), bound), "Gate mismatch")
            require(native["frozen_sha256"] == gate["frozen_sha256"], "Frozen receipt mismatch")
        if expected == "scored":
            require(
                box.sha(raw / "metrics.json")
                == box.sha(out / "metrics.json")
                == native["metrics_sha256"]
                and judge.digest(box.tree(raw / "predictions")) == native["predictions_sha256"]
                and gate["score"] == native["score"]
                and gate["n"] == native["n"],
                "Native metrics differ",
            )
            if native["mode"] == "demo":
                require(
                    native["n"] == 2
                    and math.isclose(native["score"], 0 if case == "zero" else 100),
                    "Unexpected synthetic score",
                )
    else:
        require(not out.exists() and native["source_sha256"] is None, "Graded without nomination")
    summary = keys(
        native,
        "task mode status metric direction unit n score eligibility turns active source_sha256",
    )
    summary.update(
        case=case,
        predictions_sha256=native.get("predictions_sha256"),
        metrics_sha256=native.get("metrics_sha256"),
    )
    write(root / "parity.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=RULES["tasks"], default="translation")
    parser.add_argument(
        "--case", choices=("valid", "zero", "invalid", "error", "refused"), default="valid"
    )
    parser.add_argument("--image")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--frozen", type=Path)
    a = parser.parse_args()
    os.umask(0o077)
    args = ["--task", a.task, "--case", a.case]
    if a.data and a.frozen and not a.image and a.case != "zero":
        image = read(a.frozen)["image_id"]
        require(not a.out.resolve().is_relative_to(a.data.resolve()), "Output inside data")
        require(judge.fingerprint(a.task, a.data, image) == read(a.frozen), "Fingerprint mismatch")
        args += ["--data", a.data, "--frozen", a.frozen]
    elif a.task == "translation" and not a.data and not a.frozen:
        tag = a.image or box.IMAGE
        require(not tag.startswith("-"), "Invalid image")
        image = box.image_id(tag)
        args += ["--image", image]
    else:
        parser.error("Use translation demo with --image or --data and --frozen for prepared runs")
    a.out.mkdir(mode=0o700, parents=True)
    gate = direct(a.out, a.task, a.case, image, a.data, a.frozen)
    native = harbor(a.out, args)
    compare(a.out, a.task, a.case, gate, native)


if __name__ == "__main__":
    main()
