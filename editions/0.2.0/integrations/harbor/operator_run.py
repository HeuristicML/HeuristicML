"""Trusted host operations. Only hlbench.box executes participant programs."""

import contextlib
import io
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from examples.participant import driver
from hlbench import box, evaluate, judge
from hlbench.protocol import RULES, SUITE, TOOLS, digest
from hlbench.transport import read

from .adapter import sha
from .fixed import probe


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned_file(plan):
    path = Path(plan["fingerprint_path"])
    require(
        box.sha(path) == plan["fingerprint_sha256"] and read(path) == plan["frozen"],
        "Operator fingerprint changed",
    )
    return path


def original(plan, private):
    """Invoke the unchanged local provider controller, with its own lock and book."""
    campaign = Path(plan["campaign"])
    task, model, wave = plan["task"], plan["alias"], plan["wave"]
    name = f"{model}-{task}-{wave}"
    attempt = campaign / "attempts" / name
    freeze = campaign / "freeze.json"
    require(digest(read(freeze)) == plan["freeze"], "Campaign freeze changed")
    accounts = os.environ.get("HEURISTICML_ACCOUNTS_FILE")
    require(accounts and Path(accounts).is_absolute(), "Original controller needs an operator file")
    require(
        not any(
            Path(accounts).resolve().is_relative_to(root)
            for root in (Path(plan["data"]), campaign / "sessions", private.parent)
        ),
        "Keep the account file outside the job, data and sessions",
    )
    if plan["resume"]:
        previous = read(attempt / "state.json")
        require(
            previous["status"] == "running" and previous["freeze"] == plan["freeze"],
            "Expected a running attempt under this freeze",
        )
    else:
        # Reserve the name once. Never silently re-enter a previous experiment.
        attempt.mkdir(mode=0o700, parents=True)
    args = [
        sys.executable,
        "-B",
        "-m",
        "hlbench.classics",
        "run",
        "--campaign",
        campaign,
        "--freeze",
        freeze,
        "--accounts",
        accounts,
        "--account",
        plan["account"],
        "--model",
        model,
        "--task",
        task,
        "--wave",
        str(wave),
        "--data",
        plan["data"],
        "--root",
        campaign / "sessions",
    ]
    with (private / "controller.log").open("xb") as log:
        proc = subprocess.run(args, check=False, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
    require(
        proc.returncode == 0, "Controller interrupted. Inspect private records before recovery."
    )
    state = read(attempt / "state.json")
    require(
        state["id"] == name
        and state["freeze"] == plan["freeze"]
        and state["task"] == task
        and state["status"] != "running",
        "Wrong original controller result",
    )
    return attempt, state


def author(plan, private, instruction):
    """Run one isolated controller process, then bind only its final selection."""
    task = plan["task"]
    attempt = private / "attempt"
    options = [
        task,
        "--out",
        attempt,
        "--provider",
        plan.get("provider", "local"),
        "--model",
        plan.get("model", "script-v1"),
        "--effort",
        plan.get("effort", "none"),
    ]
    if plan["mode"] == "demo":
        options.extend(["--synthetic", "--image", plan["image"]])
    else:
        pinned_file(plan)
        fp = plan["frozen"]
        require(
            judge.fingerprint(task, Path(plan["data"]), fp["image_id"]) == fp,
            "Prepared data, image or grader changed",
        )
        if plan["mode"] == "classics":
            return original(plan, private)
        options.extend(["--data", plan["data"], "--image", fp["image_id"]])
    if plan["mode"] == "external":
        module, factory = plan["driver"].split(":")
        generate = getattr(import_module(module), factory)()
    else:
        generate = probe(task, plan["case"])

    def respond(event):
        require(
            event["tools"] == TOOLS and event["limit"] == RULES["generation_limit"],
            "Controller interface changed",
        )
        if event["turn"] == 1:
            require(
                event["reset"] and event["message"]["text"] == instruction,
                "Author did not receive the packaged prompt",
            )
        return generate(event)

    with (private / "controller.log").open("x") as log:
        end = driver.run(options, respond, log=log)
    state = read(attempt / "state.json")
    lock = read(attempt / "freeze.json")
    require(
        state["freeze"] == digest(lock)
        and lock["prompt_sha256"] == sha(instruction)
        and state["task"] == task
        and state["active"] == end["snapshot"]
        and state["status"] == end["status"]
        and state["status"] != "running",
        "Terminal state does not match the controller",
    )
    if plan["mode"] != "demo":
        require(lock["data"] == plan["frozen"], "Controller fingerprint differs from operator")
    return attempt, state


def solution_path(plan, private, selection):
    if plan["mode"] == "replay":
        return Path(plan["solution"])
    if plan["mode"] == "classics":
        return (
            Path(plan["campaign"])
            / "sessions"
            / box.validate_name(selection["id"])
            / "snapshots"
            / str(selection["active"])
            / "solution"
        )
    return private / "attempt/solution"


def select(plan, private, instruction, trial):
    private.mkdir(mode=0o700)
    selection = {
        "task": plan["task"],
        "mode": plan["mode"],
        "trial": trial,
        "prompt_sha256": sha(instruction),
        "source_sha256": None,
        "submission_sha256": None,
    }
    if plan["mode"] == "replay":
        # A replay says nothing about the author's clock, spend or delivery.
        return dict(
            selection,
            source_sha256=plan["source_sha256"],
            submission_sha256=plan["submission_sha256"],
        )
    attempt, state = author(plan, private, instruction)
    usage = [
        read(attempt / "turns" / str(i) / "observation.json")["charge"]["usage"]
        for i in range(1, state["turns"] + 1)
    ]
    selection["usage"] = {
        key: sum(u[key] for u in usage)
        for key in ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")
        if usage and all(type(u.get(key)) is int for u in usage)
    }
    for key in (
        "id",
        "model",
        "wave",
        "status",
        "reason",
        "retries",
        "excluded_s",
        "api_s",
        "shell_s",
        "delivered",
        "active",
        "turns",
        "elapsed_s",
        "wall_s",
        "dev_cpu_s",
        "unknown_cpu_steps",
        "usd",
        "held_usd",
        "milestones",
        "rollovers",
        "invalid_steps",
        "interrupted_steps",
    ):
        selection[key] = state[key]
    if state["status"] == "delivered":
        active = state["active"]
        solution = solution_path(plan, private, selection)
        inventory, receipt = judge._submission(plan["task"], solution)
        require(
            digest(inventory) == state["nominations"][str(active)]["source_sha256"]
            and (
                plan["mode"] == "classics"
                or read(solution.parent / "submission.json")["turn"] == active
            ),
            "Export differs from the selected nomination",
        )
        selection.update(source_sha256=digest(inventory), submission_sha256=receipt)
    return selection


def demo_grade(task, data, solution, out, fp):
    """Small diagnostic only. No waiver of the prepared-data judge checks."""
    manifest = read(data / "manifest.json")
    require(
        fp.get("synthetic")
        and manifest["synthetic"]
        and box.sha(data / "manifest.json") == fp["manifest_sha256"]
        and box.tree(data) == {**manifest["sha256"], "manifest.json": fp["manifest_sha256"]},
        "Synthetic input changed",
    )
    grade = {}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            m = evaluate.replay(task, data, solution, out, image=fp["image_id"])
        except (ValueError, RuntimeError) as exc:
            status = judge._failure(read(out / "run.json"), exc)
        else:
            require(m["n"] == 2 and m["metric"] == "BLEU", "Wrong synthetic grade")
            status = "scored"
            grade.update(
                score=m["score"],
                n=m["n"],
                metrics_sha256=box.sha(out / "metrics.json"),
                predictions_sha256=judge.digest(box.tree(out / "predictions")),
            )
    return dict(status=status, **grade, **judge._timings(read(out / "run.json")))


def verify(plan, private, selection):
    task = plan["task"]
    spec = RULES["tasks"][task]
    result = dict(
        selection,
        metric=spec["metric"],
        direction=spec["direction"],
        unit=spec["unit"],
        expected_n=2 if plan["mode"] == "demo" else spec["n"],
        n=None,
        score=None,
        eligibility="pending"
        if plan["mode"] in ("external", "classics") and selection["source_sha256"]
        else "unavailable",
    )
    if plan["mode"] != "demo":
        original_fp = read(SUITE / "freeze.json")["tasks"][task]["data"]
        result.update(
            frozen_sha256=plan["fingerprint_sha256"],
            image_id=plan["frozen"]["image_id"],
            campaign_fingerprint_match=plan["frozen"] == original_fp,
        )
    if selection["source_sha256"] is None:
        return dict(result, status=selection["status"])
    attempt = private / "attempt"
    solution = solution_path(plan, private, selection)
    files, receipt = judge._submission(task, solution)
    require(
        digest(files) == selection["source_sha256"] and receipt == selection["submission_sha256"],
        "Final nomination changed",
    )
    out = private / "evaluation"
    if plan["mode"] == "demo":
        gate = demo_grade(
            task, attempt / "fixture", solution, out, read(attempt / "fingerprint.json")
        )
    else:
        fp = plan["frozen"]
        frozen = pinned_file(plan)
        gate = judge.replay(task, Path(plan["data"]), solution, out, frozen, image=fp["image_id"])
        if gate["status"] == "scored":
            require(
                gate["source_sha256"] == selection["source_sha256"]
                and gate["submission_sha256"] == receipt
                and gate["frozen_sha256"] == plan["fingerprint_sha256"]
                and gate["metric"] == spec["metric"]
                and gate["n"] == spec["n"],
                "Inconsistent judge receipt",
            )
    result["status"] = gate["status"]
    for key in ("steps", "cpu_s", "wall_s", "judge_s", "timeout", "oom"):
        if key in gate:
            result["replay_" + key if key in ("wall_s", "cpu_s") else key] = gate[key]
    if gate["status"] == "scored":
        for key in (
            "score",
            "n",
            "metrics_sha256",
            "predictions_sha256",
            "bits_per_byte_with_submission",
            "archive_bytes",
            "submission_bytes",
            "input_bytes",
            "mse",
        ):
            if key in gate:
                result[key] = gate[key]
    return result
