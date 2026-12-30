"""Build local Harbor task packages and a single-use, single-task job."""

import argparse
import hashlib
import os
import re
from importlib.metadata import version
from pathlib import Path

from hlbench import box, classics, judge, participant, protocol
from hlbench.protocol import RULES, SUITE, TOOLS, digest, prompt
from hlbench.transport import read, write

HERE = Path(__file__).resolve().parent
PLUGIN = "integrations.harbor.bridge:"
NOTICE = "\nSynthetic demonstration only. Two training, one development and two test segments.\n"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_release():
    if version("harbor") != "0.32.0":
        raise RuntimeError("Use the tested version from integrations/harbor/requirements.txt")
    lock = read(SUITE / "freeze.json")
    if lock["files"] != classics.identity() or lock["tools"] != TOOLS or lock["rules"] != RULES:
        raise ValueError("ML Classics implementation, tools or rules changed")
    for task, spec in RULES["tasks"].items():
        if (spec["metric"], spec["n"]) != judge.METRICS[task]:
            raise ValueError("Inconsistent metric or denominator")
        if lock["tasks"][task]["prompt_sha256"] != sha(prompt(task)):
            raise ValueError("ML Classics prompt changed")
    return lock


def adapter_identity():
    paths = [
        *(
            HERE / name
            for name in ("__init__.py", "adapter.py", "bridge.py", "fixed.py", "operator_run.py")
        ),
        Path(participant.__file__),
        *(protocol.ROOT / "examples/participant").glob("*.py"),
    ]
    return {str(p.relative_to(protocol.ROOT)): box.sha(p) for p in paths}


def package(folder, task, demo=False):
    spec = RULES["tasks"][task]
    instruction = prompt(task) + (NOTICE if demo else "")
    (folder / "environment").mkdir(parents=True)
    (folder / "tests").mkdir()
    (folder / "instruction.md").write_text(instruction)
    (folder / "task.toml").write_text(f'''schema_version = "1.4"
[task]
name = "heuristicml/{task}"
version = "{RULES["version"]}"

[metadata]
metric = "{spec["metric"]}"
direction = "{spec["direction"]}"
unit = "{spec["unit"]}"
n = {2 if demo else spec["n"]}
synthetic = {str(demo).lower()}
development_seconds = {RULES["time_s"]}
entry_point_seconds = {RULES["entry_point_s"]}

[environment]
network_mode = "no-network"
cpus = {RULES["cpu_cores"]}
memory_mb = {RULES["memory_gib"] * 1024}
gpus = 0

# Only the controller measures development, including inference and shell time.
[agent]
network_mode = "no-network"

[verifier]
environment_mode = "separate"
network_mode = "no-network"
# Outer watchdog includes two fingerprints, solver stages and private scoring.
timeout_sec = 21600
''')
    write(
        folder / "environment/contract.json",
        {
            "prompt_sha256": sha(instruction),
            "release_sha256": box.sha(SUITE / "freeze.json"),
            "tools": TOOLS,
            "rules": RULES,
            "runtime": "lean" if task == "compression" else "standard",
        },
    )
    # Harbor requires this file even for a custom verifier. Never run the
    # submission or request a host mount if someone omits the job plugins.
    guard = folder / "tests/test.sh"
    guard.write_text(
        '#!/bin/sh\necho "Use the ML Classics job with its host verifier." >&2\nexit 2\n'
    )
    guard.chmod(0o755)


def build(out, plan=None):
    check_release()
    out = out.resolve()
    out.mkdir(mode=0o700, parents=True)
    if plan is None:
        for name in RULES["tasks"]:
            package(out / "tasks" / name, name)
        return
    task = plan["task"]
    folder = out / "tasks" / task
    package(folder, task, plan["mode"] == "demo")
    plan_path = out / "plan.json"
    write(plan_path, dict(plan, package=box.tree(folder), adapter=adapter_identity()))
    write(
        out / "job.json",
        {
            "schema_version": 2,
            "jobs_dir": str(out / "jobs"),
            "job_name": "check",
            "n_concurrent_trials": 1,
            "n_samples": 1,
            "retry": {"max_retries": 0},
            "environment": {
                "import_path": PLUGIN + "ClassicsEnvironment",
                "kwargs": {"plan_path": str(plan_path), "plan_sha256": box.sha(plan_path)},
            },
            "agents": [
                {
                    "import_path": PLUGIN + "Controller",
                    "skip_model_parsing": True,
                    "model_name": plan.get("model"),
                }
            ],
            "verifier": {"import_path": PLUGIN + "IndependentVerifier"},
            "tasks": [{"path": str(folder)}],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--packages-only", action="store_true")
    parser.add_argument("--task", choices=RULES["tasks"], default="translation")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--frozen", type=Path, help="Trusted prepared judge fingerprint")
    parser.add_argument("--image", help="Local image for the synthetic demo")
    parser.add_argument(
        "--case", choices=("valid", "invalid", "refused", "zero", "error"), default="valid"
    )
    parser.add_argument("--solution", type=Path, help="Frozen source for replay only")
    parser.add_argument("--source-sha256", help="Expected digest of the selected file inventory")
    parser.add_argument("--driver", help="Trusted operator's module:factory for jsonl-v1")
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--campaign", type=Path, help="Original controller root with freeze.json")
    parser.add_argument("--account", help="Account label only, never a credential")
    parser.add_argument("--wave", type=int, choices=(1, 2))
    parser.add_argument(
        "--resume", action="store_true", help="Resume one inspected, paused original attempt"
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.packages_only:
        build(args.out)
        return
    plan = {"task": args.task, "case": args.case}
    if bool(args.data) != bool(args.frozen):
        parser.error("Use --data and --frozen together")
    if args.case == "zero" and args.data:
        parser.error("The literal-copy zero test is for invented translation pairs only")
    if any(
        (
            args.campaign,
            args.driver,
            args.model,
            args.provider,
            args.effort,
            args.account,
            args.wave,
            args.resume,
        )
    ):
        if (
            not (args.data and args.model and args.case == "valid")
            or args.solution
            or args.source_sha256
        ):
            parser.error(
                "Author jobs require --model, --data and --frozen, without a replay or probe"
            )
        if args.campaign:
            if (
                args.driver
                or args.provider
                or args.effort
                or args.model not in RULES["models"]
                or not args.wave
                or not re.fullmatch("[A-Z][A-Z0-9_]*", args.account or "")
            ):
                parser.error(
                    "Original controller requires a release model alias, --wave and --account"
                )
            campaign = args.campaign.resolve()
            if campaign.is_relative_to(args.data.resolve()):
                parser.error("Keep the campaign outside all data mounts")
            lock = read(campaign / "freeze.json")
            if lock["tasks"][args.task]["data"] != read(args.frozen):
                parser.error("Campaign and prepared fingerprints disagree")
            plan.update(
                mode="classics",
                campaign=str(campaign),
                freeze=digest(lock),
                alias=args.model,
                model=RULES["models"][args.model]["model"],
                account=args.account,
                wave=args.wave,
                resume=args.resume,
            )
        elif (
            args.driver
            and args.effort
            and args.provider
            and not (args.account or args.wave or args.resume)
        ):
            plan.update(
                mode="external",
                driver=args.driver,
                model=args.model,
                effort=args.effort,
                provider=args.provider,
            )
        else:
            parser.error("External jobs require --driver, --provider, --model and --effort")
    elif args.solution or args.source_sha256:
        if not (args.solution and args.source_sha256 and args.data and args.case == "valid"):
            parser.error("Replay requires prepared data, --solution and --source-sha256")
        source, receipt = judge._submission(args.task, args.solution)
        if digest(source) != args.source_sha256:
            parser.error("Source differs from the selection")
        plan.update(
            mode="replay",
            solution=str(args.solution.resolve()),
            source_sha256=args.source_sha256,
            submission_sha256=receipt,
        )
    elif args.data:
        plan.update(mode="fixed")
    else:
        if args.task != "translation":
            parser.error("The participant demo is translation only. Supply prepared data.")
        image = args.image or box.IMAGE
        if image.startswith("-"):
            parser.error("Invalid Docker image")
        plan.update(mode="demo", image=box.image_id(image))
    if args.data:
        if args.image:
            parser.error("Prepared runs use the image bound by --frozen")
        fp = read(args.frozen)
        if fp["task"] != args.task or (args.task == "vision" and fp.get("vision_order") != "new"):
            parser.error("Wrong task or retired gallery")
        data = args.data.resolve()
        if args.out.resolve().is_relative_to(data) or (
            args.solution and args.out.resolve().is_relative_to(args.solution.resolve())
        ):
            parser.error("Separate output from the data and submission")
        plan.update(
            data=str(data),
            frozen=fp,
            fingerprint_path=str(args.frozen.resolve()),
            fingerprint_sha256=box.sha(args.frozen),
        )
    build(args.out, plan)


if __name__ == "__main__":
    main()
