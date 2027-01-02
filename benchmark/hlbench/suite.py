"""Read declarations without importing any task code."""

import json
import tomllib
from pathlib import Path

from .records import validate_name

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "suites/ml-classics"
RULES = json.loads((SUITE / "rules.json").read_text())


def discover():
    return sorted(
        p.parent.name for p in (ROOT / "tasks").glob("*/task.toml") if not p.parent.is_symlink()
    )


def package(task):
    folder = ROOT / "tasks" / validate_name(task)
    if folder.is_symlink() or not (folder / "task.toml").is_file():
        raise ValueError(f"Unknown task {task!r}")
    return folder


def definition(folder):
    # The same declaration is mounted as /definition in every guest.
    doc = tomllib.loads((folder / "task.toml").read_text())
    if folder.parent == ROOT / "tasks" and doc["task"]["name"].split("/")[-1] != folder.name:
        raise ValueError("Task folder and Harbor short name differ")
    spec = doc["metadata"]["heuristicml"]
    entries = spec["entrypoints"]
    artifacts = doc.get("artifacts", [])
    if (
        not doc["task"]["version"]
        or doc["verifier"]["environment_mode"] != "separate"
        or not isinstance(artifacts, list)
        or len(artifacts) != 1
        or not isinstance(artifacts[0], dict)
        or not artifacts[0].get("source")
        or artifacts[0].get("exclude")
        or spec["direction"] not in ("higher", "lower")
        or not spec["metric"]
        or not spec["unit"]
        or type(spec["n"]) is not int
        or spec["n"] <= 0
        or not isinstance(entries, list)
        or not entries
        or len({validate_name(e) for e in entries}) != len(entries)
        or (artifacts[0].get("service") != "encoder" and len(entries) != 1)
    ):
        raise ValueError("Invalid task definition")
    return doc


def metadata(task):
    return definition(package(task))["metadata"]["heuristicml"]


def summary(spec):
    return {
        k: v
        for k, v in spec.items()
        if k in ("metric", "direction", "n", "unit", "digits", "minimum", "maximum")
    }


def catalogue(tasks):
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Choose distinct tasks")
    return {t: summary(metadata(t)) for t in tasks}
