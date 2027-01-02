"""Prepare, check and inspect a campaign. Launch each evaluation with harbor run -c JOB/job.json."""

import argparse
import hashlib
import json
import os
import secrets
from pathlib import Path

from . import audit, compaction, execution, submission
from .protocol import TOOLS, campaign_digest, prompt
from .providers import ADAPTERS
from .records import create, digest, read, require
from .suite import ROOT, RULES, discover, package, summary


def identity(author=None):
    """Pin trial code, deployment inputs and any selected example scripts."""
    files = execution.guest()
    paths = [
        "deployment/Dockerfile",
        "deployment/compose.yaml",
        "deployment/volumes.py",
        "Dockerfile",
        "requirements.txt",
        "requirements.lock",
        "requirements-harbor.txt",
    ]
    if author and author["mode"] == "probe":
        paths.extend(("examples/participant/probes.py", "examples/participant/demo.py"))
    elif author and author.get("driver") == "examples.participant.demo:Script":
        paths.append("examples/participant/demo.py")
    files.update({name: submission.sha(ROOT / name) for name in paths})
    return files


def enrollment(task, fp, conditions=None):
    from harbor.publisher.packager import Packager

    require(fp["task"] == task.name, "Wrong task fingerprint")
    task.check_revision(fp, diagnostic=False)
    return dict(
        data=fp,
        package_digest="sha256:" + Packager.compute_content_hash(task.folder)[0],
        prompt_sha256=hashlib.sha256(prompt(task.name, conditions).encode()).hexdigest(),
    )


def _rules(models, tasks):
    require(tasks and all(RULES["models"].get(k) == v for k, v in models.items()), "Invalid roster")
    for profile in models.values():
        require(profile["lab"] in ADAPTERS, "Unsupported provider")
        compaction.threshold(profile["context_window"])
    return dict(RULES, models=models, tasks={k: summary(t.spec) for k, t in tasks.items()})


def freeze(fingerprints, models, tasks, *, purpose="study"):
    roster = {k: RULES["models"][k] for k in models}
    chosen = {t: audit.Task(package(t)) for t in tasks}
    require(len(roster) == len(models) and len(chosen) == len(tasks), "Duplicate model or task")
    return manifest(fingerprints, roster, chosen, purpose=purpose, conditions=None)


def manifest(fingerprints, roster, chosen, *, purpose, conditions, author=None):
    lock = dict(
        campaign_id=secrets.token_hex(16),
        purpose=purpose,
        conditions=conditions,
        files=identity(author),
        rules=_rules(roster, chosen),
        tools=TOOLS,
        tasks={
            t: enrollment(task, read(fingerprints / (t + ".json")), conditions)
            for t, task in chosen.items()
        },
    )
    if author:
        lock["author"] = author
    return lock


def author_intent(manifest, freeze, ident, task, model, wave, *, environment=None, preflight=None):
    """All immutable inputs to development and any continuation, before the clock starts."""
    enrolled = manifest["tasks"][task]
    author = manifest.get("author")
    profile = author or manifest["rules"]["models"][model]
    mounted = {
        k: v
        for k, v in manifest["files"].items()
        if k.startswith(("hlbench/", "suites/ml-classics/"))
    }
    return dict(
        scope=dict(
            id=ident,
            freeze=freeze,
            data=enrolled["data"],
            guest_sha256=digest(mounted),
            guide_sha256=manifest["files"]["suites/ml-classics/methods-guide.md"],
        ),
        mode=author["mode"] if author else "registered",
        task=task,
        model=model,
        wave=wave,
        window=profile["context_window"],
        prompt_sha256=enrolled["prompt_sha256"],
        package_digest=enrolled["package_digest"],
        environment=environment,
        preflight=preflight,
    )


class Registration:
    """A checked snapshot for one read. No live measurement reuses this admission."""

    def __init__(self, manifest):
        self.manifest = manifest
        self.freeze = campaign_digest(manifest)
        self.models = manifest["rules"]["models"]
        self.tasks = {t: audit.Task(package(t)) for t in manifest["tasks"]}
        conditions = manifest["conditions"]
        require(
            (
                self.models
                and "author" not in manifest
                and conditions is None
                and manifest["purpose"] in ("study", "rehearsal")
            )
            or (not self.models and manifest["purpose"] == "diagnostic" and manifest.get("author")),
            "Unregistered roster",
        )
        require(
            digest(manifest["rules"]) == digest(_rules(self.models, self.tasks))
            and digest(manifest["tools"]) == digest(TOOLS)
            and manifest["files"] == identity(manifest.get("author"))
            and all(
                digest(enrollment(self.tasks[t], v["data"], conditions)) == digest(v)
                for t, v in manifest["tasks"].items()
            ),
            "Changed evaluator or registration",
        )

    def check_author(self, folder, state):
        from .starts import position

        task = state["task"]
        intent = read(folder / "intent.json")
        expected = author_intent(
            self.manifest,
            self.freeze,
            folder.name,
            task,
            state["model"],
            state["wave"],
            environment=intent["environment"],
            preflight=intent["preflight"],
        )
        require(
            digest(intent) == digest(expected)
            and self.freeze == state["freeze"]
            and state["id"] == folder.name
            and state["context_window"] == expected["window"]
            and submission.sha(folder / "prompt.md") == expected["prompt_sha256"],
            "Wrong attempt or instructions",
        )
        if self.models:
            require(
                folder.parent.name == "attempts"
                and state["model"] in self.models
                and type(state["wave"]) is int
                and 1 <= state["wave"] <= RULES["attempts_per_cell"]
                and state["id"] == position(state["model"], task, state["wave"]),
                "Trial does not belong to the registered roster",
            )
        else:
            require(
                set(self.tasks) == {task} and self.manifest["author"]["model"] == state["model"],
                "Unexpected standalone attempt",
            )
        return intent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--fingerprints", required=True, type=Path)
    f.add_argument("--model", action="append", choices=RULES["models"])
    f.add_argument("--task", action="append", required=True, choices=discover())
    f.add_argument("--out", required=True, type=Path)
    check = sub.add_parser(
        "preflight",
        help="Offline by default. --live makes two provider calls with synthetic inputs per selected model.",
    )
    check.add_argument("--campaign", required=True, type=Path)

    check.add_argument("--live", action="store_true")
    check.add_argument("--accounts", type=Path)
    check.add_argument("--model", action="append", choices=RULES["models"])
    status = sub.add_parser(
        "status", help="Read-only progress, token usage, cache and missing CPU report"
    )
    status.add_argument("--campaign", required=True, type=Path)
    a = cli.parse_args()
    os.umask(0o077)
    if a.command == "freeze":
        lock = freeze(a.fingerprints, a.model or list(RULES["models"]), a.task)
        if a.out.exists():
            raise FileExistsError(a.out)
        create(a.out, lock)
        print(digest(lock))
        return
    if a.command == "status":
        from .status import snapshot

        print(json.dumps(snapshot(a.campaign), indent=2))
        return
    from . import preflight

    conf = read(a.campaign / "freeze.json")
    if a.live and not a.accounts:
        cli.error("--live requires --accounts")
    names = list(dict.fromkeys(a.model or conf["rules"]["models"]))
    if set(names) - conf["rules"]["models"].keys():
        cli.error("Model outside frozen roster")
    registration = Registration(conf).freeze
    failures = preflight.check_models(a.campaign, conf, names, a.accounts) if a.live else {}
    print(
        json.dumps(
            dict(registration=registration, models=names, live=a.live, failed=failures),
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
