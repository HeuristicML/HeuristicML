"""Run one of the six upstream dataset recipes inside the trusted image."""

import argparse
import os
from pathlib import Path
import subprocess

from .box import IMAGE, TASKS, CPUS

REPO = Path(__file__).resolve().parents[1]


def prepare(
    task,
    root,
    cache,
    scale="pilot",
    image=IMAGE,
    orders=None,
    fold=0,
    offline=False,
    host_network=False,
):
    root, cache = Path(root).resolve(), Path(cache).resolve()
    if root == cache or root in cache.parents or cache in root.parents:
        raise ValueError("Use separate data and download directories")
    if orders is not None and task != "vision":
        raise ValueError("Saved orders apply to vision only")
    if task != "rain" and (fold or scale == "full-test"):
        raise ValueError("Test folds apply to SEVIR only")
    if offline and host_network:
        raise ValueError("Choose offline or host networking, not both")
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    args = [
        "docker",
        "run",
        "--rm",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cpus",
        str(CPUS),
        "-v",
        f"{REPO / 'tasks' / task}:/adapter:ro",
        "-v",
        f"{root}:/dataset",
        "-v",
        f"{cache}:/cache",
    ]
    extra = []
    if offline:
        args += ["--network", "none"]
    elif host_network:
        # An explicit fallback for trusted dataset acquisition on Linux hosts
        # without a Docker bridge. Never propagated to authoring or judging.
        args += ["--network", "host"]
    if orders is not None:
        args += ["-v", f"{Path(orders).resolve(strict=True)}:/orders.json:ro"]
        extra = ["--orders", "/orders.json"]
    if task == "rain":
        extra = ["--fold", str(fold)]
    subprocess.run(
        args
        + [
            image,
            "python",
            "/adapter/prepare.py",
            "--root",
            "/dataset",
            "--scale",
            scale,
            "--cache",
            "/cache",
            *extra,
        ],
        check=True,
    )
    if not (root / "manifest.json").is_file():
        raise ValueError("Dataset did not produce a manifest")
    print("Prepared", task, root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--scale", choices=["pilot", "full-test", "full"], default="pilot")
    p.add_argument(
        "--root",
        type=Path,
        help="Defaults to data/TASK/SCALE with a fold suffix for SEVIR full runs",
    )
    p.add_argument("--cache", type=Path, help="Defaults to cache/TASK")
    p.add_argument(
        "--orders", type=Path, help="Archived Flickr8k permutation for historical reproduction"
    )
    p.add_argument("--fold", type=int, choices=range(3), default=0, help="SEVIR window rotation")
    p.add_argument("--image", default=IMAGE)
    network = p.add_mutually_exclusive_group()
    network.add_argument(
        "--offline",
        action="store_true",
        help="Use only a populated cache, with Docker networking disabled",
    )
    network.add_argument(
        "--host-network",
        action="store_true",
        help="Linux fallback for trusted downloads if the Docker bridge is unavailable",
    )
    a = p.parse_args()
    suffix = str(a.fold) if a.task == "rain" and (a.fold or a.scale != "pilot") else ""
    a.root = a.root or Path("data") / a.task / (a.scale + suffix)
    a.cache = a.cache or Path("cache") / a.task
    prepare(**vars(a))
