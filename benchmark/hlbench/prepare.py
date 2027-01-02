"""Run the selected, reviewed recipe and commit the inputs outside the task."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .audit import Task
from .records import create, read, require, sync, sync_tree
from .suite import discover, package


def _prepare(task, data, path, recipe):
    def require_fresh():
        if (path is not None and os.path.lexists(path)) or os.path.lexists(data):
            raise FileExistsError(
                "Use --check for existing inputs or choose a fresh data and study root"
            )

    require_fresh()
    data.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data.parent, prefix=f".{data.name}-") as tmp:
        # The stage is private. Split roots are mounted directly in the guest
        # and must be readable by its unrelated UID.
        stage = Path(tmp)
        subprocess.run(
            [sys.executable, "-B", str(task.folder / "prepare.py"), "--root", str(stage), *recipe],
            check=True,
            umask=0o022,
        )
        fp = task.fingerprint(stage, task.checks())
        sync_tree(stage)
        require_fresh()
        stage.rename(data)
        sync(data.parent)
        return fp


def register_inputs(path, fp):
    """Publish or verify an immutable split inventory for the selected deployment."""
    if path.exists():
        require(not path.is_symlink(), "Invalid input record")
        require(read(path) == fp, "Different prepared inputs. Use a new study directory.")
    else:
        create(path, fp)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("task", choices=discover())
    cli.add_argument("--check", action="store_true", help="Use an existing prepared dataset")
    args, recipe = cli.parse_known_args()
    if args.check and recipe:
        cli.error("Recipe arguments cannot accompany --check")
    # Recipes often enable argparse's option abbreviations.
    if any(arg.partition("=")[0] in ("--r", "--ro", "--roo", "--root") for arg in recipe):
        cli.error("--root is assigned by prepare")
    task = Task(package(args.task))
    data = Path(os.environ["HML_DATA"]) / args.task
    home = os.getenv("HML_HOME")
    path = Path(home) / "inputs" / (args.task + ".json") if home else None
    # Study and data roots may be on different filesystems. Only a durable
    # fingerprint admits a dataset. A lost reply after rename needs --check.
    fp = task.fingerprint(data, task.checks()) if args.check else _prepare(task, data, path, recipe)
    if path is None:
        print(data, fp["content_sha256"])
        return
    register_inputs(path, fp)
    print(path, fp["content_sha256"])
