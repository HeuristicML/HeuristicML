"""Build or verify a Harbor Hub dataset locally. Never contacts the registry."""

import argparse
import json
import os
import tarfile
import tempfile
from pathlib import Path

from harbor.models.dataset.manifest import (
    DatasetFileRef,
    DatasetInfo,
    DatasetManifest,
    DatasetTaskRef,
)
from harbor.models.dataset.paths import DatasetPaths
from harbor.models.package.version_ref import format_content_hash
from harbor.models.task.task import Task
from harbor.publisher.packager import Packager
from harbor.publisher.publisher import Publisher

from . import audit, submission
from .suite import RULES, discover, package


def _export_task(folder, destination):
    """Exercise the pinned publisher and TaskClient extraction without a registry."""
    folder = folder.resolve()
    digest, files = Packager.compute_content_hash(folder)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "task.tar.gz"
        Publisher._create_archive(folder, files, archive)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(destination, filter="data")
    task = Task(destination)
    if task.name != Task(folder).name or Packager.compute_content_hash(destination)[0] != digest:
        raise ValueError("Harbor archive changed the task identity")
    return DatasetTaskRef(name=task.name, digest=format_content_hash(digest))


def export(directory, names):
    if not names or len(set(names)) != len(names):
        raise ValueError("Select distinct tasks")
    directory.mkdir(mode=0o700, parents=True)
    tasks = []
    definitions = {}
    for name in names:
        folder = package(name)
        sources = audit.sources(folder)
        definitions[name] = {
            "definition_sha256": audit.digest(sources),
            "executables": sorted(p for p in sources if (folder / p).stat().st_mode & 0o111),
        }
        tasks.append(_export_task(folder, directory / name))
    # A dataset file is covered by Harbor's dataset digest. Free-form metadata
    # would leave task-local recipes, controls and other omitted files unbound.
    index = directory / "definitions.json"
    index.write_text(json.dumps(definitions, indent=2, sort_keys=True) + "\n")
    manifest = DatasetManifest(
        dataset=DatasetInfo(
            name="heuristicml/ml-classics",
            version=RULES["version"],
            description=(
                f"ML Classics {RULES['version']}. Requires the matching evaluator, "
                "full task directories and independently prepared data."
            ),
        ),
        tasks=tasks,
        files=[DatasetFileRef(path=index.name, digest=format_content_hash(submission.sha(index)))],
    )
    path = DatasetPaths(directory).manifest_path
    path.write_text(manifest.to_toml())
    return DatasetManifest.from_toml_file(path)


def _inventory(directory):
    # Publisher normalizes permissions to executable or non-executable.
    return {
        path: (digest, bool((directory / path).stat().st_mode & 0o111))
        for path, digest in submission.tree(directory).items()
    }


def check(directory, names):
    # A manifest digest alone does not cover package names, extra files,
    # or the implementation used to produce these tasks.
    with tempfile.TemporaryDirectory() as tmp:
        expected = Path(tmp) / "dataset"
        manifest = export(expected, names)
        if _inventory(directory) != _inventory(expected):
            raise ValueError("Hub dataset differs from this ML Classics edition")
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Export to a new directory")
    mode.add_argument("--check", type=Path, help="Verify an existing export")
    cli.add_argument("--task", required=True, action="append", choices=discover())
    args = cli.parse_args()
    os.umask(0o077)
    try:
        manifest = export(args.out, args.task) if args.out else check(args.check, args.task)
    except (OSError, ValueError, RuntimeError) as exc:
        cli.error(str(exc))
    print(f"{manifest.dataset.name}@{format_content_hash(manifest.compute_content_hash())}")
    for task in manifest.tasks:
        print(f"{task.name}@{task.digest}")
