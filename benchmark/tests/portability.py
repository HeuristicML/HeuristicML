"""Rehearse contribution, relocation, denial and regrade on a disposable checkout.

Run from benchmark/. HML_DATA may point to approved prepared compression data.
No participant model, provider credential or registration is used.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from harbor.publisher.packager import Packager


def read(path):
    return json.loads(path.read_bytes())


def check(root, source, data, images):
    pins = [arg for image in images for arg in ("--image", image)]
    bench, study = root / "bench", root / "study"
    shutil.copytree(
        source,
        bench,
        ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache", ".venv", ".git", "jobs"),
    )
    tasks = bench / "tasks"
    prefix = "hm-" + uuid4().hex[:12]
    env = dict(
        os.environ,
        HML_VOLUME=prefix,
        HML_PROFILE="study",
        HML_HOME=str(study),
        HML_ROOT=str(bench),
        HML_DATA=str(root / "inputs"),
        PYTHONPATH=str(bench),
        HML_CPUS="2",
        HML_MEMORY_MB="4096",
        PYTHONDONTWRITEBYTECODE="1",
        HARBOR_TELEMETRY="0",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    env.pop("HEURISTICML_ACCOUNTS_FILE", None)

    def run(*cmd):
        return subprocess.run(
            cmd,
            env=env,
            cwd=bench,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout

    def cli(*args):
        return run(sys.executable, "-m", "hlbench", *args)

    def launch(name, mode, names, extra=(), *, failure=False, verifier_env=None):
        config = root / (name + ".json")
        cli("job", mode, *[x for t in names for x in ("--task", t)], *extra, "--out", str(config))
        if verifier_env:
            params = read(config)
            params["verifier"]["env"] = verifier_env
            config.write_text(json.dumps(params))
        (root / (name + ".log")).write_text(run("harbor", "run", "-c", str(config)))
        job = study / "jobs" / name
        trials = list(job.glob("*/result.json"))
        assert len(trials) == len(names)
        if failure:
            assert all(read(p)["exception_info"] and not read(p)["verifier_result"] for p in trials)
            return
        results = json.loads(cli("result", str(job)))
        for p in trials:
            r = read(p)
            assert (r.get("agent_execution") is None) == (mode == "regrade")
            assert read(p.parent / "lock.json")["task"]["digest"] == digests[r["source"]]
        scores = {r["task"]: r["score"] for r in results}
        print(name, scores, flush=True)
        return scores

    def identities():
        return {
            p.parent.name: "sha256:" + Packager.compute_content_hash(p.parent)[0]
            for p in tasks.glob("*/task.toml")
        }

    original = identities()
    if not (tasks / "absolute-error").exists():
        shutil.copytree(bench / "examples/absolute-error", tasks / "absolute-error")
    names = ["absolute-error"]
    if data:
        names.append("roundtrip")
        # Rename only the published identity and the corresponding volume names.
        codec = tasks / "roundtrip"
        shutil.copytree(tasks / "compression", codec)
        for path in [codec / "task.toml", *codec.glob("*/docker-compose.yaml")]:
            path.write_text(
                path.read_text()
                .replace("/compression", "/roundtrip")
                .replace("-compression-", "-roundtrip-")
            )
        shutil.copytree(data / "compression", root / "inputs/roundtrip")
        cli("prepare", "roundtrip", "--check")
    cli("prepare", "absolute-error")
    digests = identities()
    assert all(digests[k] == v for k, v in original.items())
    try:
        run(sys.executable, "deployment/volumes.py", *pins, *names)
        run(sys.executable, "deployment/check.py", *[str(tasks / n) for n in names])
        single = launch("single", "probe", names[:1])
        assert single == {"absolute-error": 101}
        # Hide a completed control's original record in this disposable store.
        # A copied configuration must never fill the empty first-grade slot.
        job = study / "jobs/single"
        trial = next(job.glob("absolute-error__*"))
        first = trial / "measurement/grade"
        first.rename(root / "held")
        try:
            for case, override in (("missing", None), ("copied", {"HML_INVOCATION": "old"})):
                launch(
                    case,
                    "regrade",
                    names[:1],
                    ("--source", str(job)),
                    failure=True,
                    verifier_env=override,
                )
                assert not first.exists()
                assert not list((study / "jobs" / case).glob("*/**/claim.json"))
        finally:
            (root / "held").rename(first)
        # Serve different rules to the guests without changing the controller.
        alternate = root / "alternate"
        shutil.copytree(bench, alternate)
        rules = alternate / "suites/ml-classics/rules.json"
        rules.write_text(json.dumps(dict(read(rules), entry_point_s=1, judge_limit_s=7200)))
        env["HML_VOLUME"] = prefix + "-drift"
        try:
            run(sys.executable, str(alternate / "deployment/volumes.py"), *pins, "absolute-error")
            launch("drift", "probe", names[:1], failure=True)
            broken = next((study / "jobs/drift").glob("*/result.json"))
            result = read(broken)
            assert "suite differs" in result["exception_info"]["exception_message"]
            assert not (study / "attempts" / ("probe-" + result["id"]) / "state.json").exists()
        finally:
            env["HML_VOLUME"] = prefix
        if data:
            # A failed peer cannot require a second run of a completed start.
            commitment = study / "inputs/roundtrip.json"
            commitment.rename(root / "withheld")
            try:
                config = root / "partial.json"
                cli("job", "probe", "--task", names[0], "--task", names[1], "--out", str(config))
                run("harbor", "run", "-c", str(config))
                partial = study / "jobs/partial"
                ok = next(partial.glob("absolute-error__*"))
                single_row = json.loads(cli("result", str(partial), "--trial", ok.name))
                assert single_row[0]["score"] == 101
                try:
                    cli("result", str(partial))
                except subprocess.CalledProcessError as exc:
                    assert sorted(r["status"] for r in json.loads(exc.stdout)) == [
                        "incident",
                        "scored",
                    ]
                else:
                    raise AssertionError("Incomplete job reported success")
            finally:
                (root / "withheld").rename(commitment)
        if (tasks / "compression").exists():
            shutil.rmtree(tasks / "compression")
        assert all(digests[k] == v for k, v in identities().items())
        mixed = launch("mixed", "probe", names)
        assert mixed["absolute-error"] == single["absolute-error"]
        if data:
            assert mixed["roundtrip"] > 0
        # The original job will no longer exist at its recorded path.
        relocated = study / "jobs" / "moved"
        (study / "jobs" / "mixed").rename(relocated)
        saved_results = json.loads(cli("result", str(relocated)))
        assert len(saved_results) == len(names)
        diagnostic = launch("diagnostic", "regrade", names, ("--source", str(relocated)))
        assert diagnostic == mixed
        source = next(relocated.glob("absolute-error__*/artifacts/delivery/program/run.sh"))
        source.write_text("exit 0")
        try:
            cli("result", str(relocated))
        except subprocess.CalledProcessError as exc:
            assert "Submission mismatch" in exc.stderr
        else:
            raise AssertionError("Changed delivery accepted")
        program = root / "program"
        program.mkdir()
        (program / "run.sh").write_text("printf '102\\n103\\n104\\n' > /output/predictions\n")

        def fixed(name, task, folder):
            with_public = dict(
                env,
                HML_PROFILE="public",
                HML_VOLUME=prefix + "-files",
                HML_HOME=str(root / "public"),
                HML_PROGRAM=str(folder),
            )
            subprocess.run(
                [
                    sys.executable,
                    "deployment/volumes.py",
                    *pins,
                    "--image",
                    f"heuristicml-agent:lean={lean}",
                    task,
                ],
                cwd=bench,
                env=with_public,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "harbor",
                    "run",
                    "-p",
                    str(tasks / task),
                    "-a",
                    "nop",
                    "--jobs-dir",
                    str(root / "standalone"),
                    "--job-name",
                    name,
                    "--extra-docker-compose",
                    str(bench / "deployment/program.yaml"),
                    "--override-cpus",
                    "2",
                    "--override-memory-mb",
                    "4096",
                ],
                cwd=bench,
                env=with_public,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            trial = next((root / "standalone" / name).glob("*/result.json"))
            raw = read(trial)
            assert raw["agent_info"]["name"] == "nop" and raw["exception_info"] is None, raw.get(
                "exception_info"
            )
            record = trial.parent / "verifier/measurement.json"
            summary = json.loads(cli("measurement", str(record)))
            assert summary["eligibility"] == "unreviewed"
            assert raw["verifier_result"]["rewards"] == {summary["metric"]: summary["score"]}
            return summary["score"], trial.parent

        lean = dict(pair.split("=", 1) for pair in images).get(
            "heuristicml:lean", "heuristicml:lean"
        )
        zero, record = fixed("zero", "absolute-error", program)
        assert zero == 0
        assert not (root / "standalone" / "records").exists()
        print("Public zero", zero, flush=True)
        if data:
            # Independently alter the sealed intermediate after a valid original.
            nested = root / "nested"
            shutil.copytree(tasks / "roundtrip/control", nested)
            (nested / "weights").mkdir()
            (nested / "weights/author.lock").write_bytes(b"abc")
            (nested / "weights/author.lock").chmod(0o751)
            codec, trial = fixed("codec", "roundtrip", nested)
            assert abs(codec - mixed["roundtrip"] - 24 / 100_000_000) < 1e-12
            print("Public renamed codec", codec, flush=True)
            saved = study / "jobs" / "mixed"
            relocated.rename(saved)
            sealed = next(saved.glob("*/artifacts/sealed/archive"))
            with sealed.open("r+b") as f:
                first = f.read(1)
                f.seek(0)
                f.write(bytes([first[0] ^ 1]))
            corrupt = root / "corrupt.json"
            cli(
                "job",
                "regrade",
                "--task",
                names[0],
                "--task",
                names[1],
                "--source",
                str(saved),
                "--out",
                str(corrupt),
            )
            run("harbor", "run", "-c", str(corrupt))
            assert not list(
                (study / "jobs/corrupt").glob("roundtrip__*/verifier/diagnostic/claim.json")
            )
            assert (
                "Corrupt sealed archive"
                in next(
                    (study / "jobs/corrupt").glob("roundtrip__*/verifier/test-stdout.txt")
                ).read_text()
            )
    finally:
        volumes = run("docker", "volume", "ls", "--format", "{{.Name}}").splitlines()
        for name in volumes:
            if name.startswith(prefix + "-"):
                run("docker", "volume", "rm", name)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions for this integration test")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", default=[], metavar="TASK_TAG=LOCAL_IMAGE")
    parser.add_argument("--data", type=Path, help="Include the enwik8 isolation checks")
    parser.add_argument("--out", type=Path, required=True, help="A new private scratch directory")
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True)
    check(args.out.resolve(), Path(__file__).resolve().parents[1], args.data, args.image)
