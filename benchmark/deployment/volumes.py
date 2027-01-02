"""Provision named volumes for a local Docker Engine using private prepared directories."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT))
from hlbench import audit
from hlbench.prepare import register_inputs
from hlbench.records import create, read, require, validate_name
from hlbench.suite import definition, package


def provision(name, path):
    path = path.resolve(strict=True)
    options = {"type": "none", "device": str(path), "o": "bind"}
    if not path.is_dir():
        raise ValueError(f"Expected directory {path}")
    args = [arg for k, v in options.items() for arg in ("--opt", f"{k}={v}")]
    subprocess.run(["docker", "volume", "create", "--driver", "local", *args, name], check=True)
    (info,) = json.loads(subprocess.check_output(["docker", "volume", "inspect", name]))
    if info["Driver"] != "local" or info["Options"] != options:
        raise ValueError(f"{name} is in use for another directory. Select another HML_VOLUME.")


def image_id(tag):
    return subprocess.check_output(
        ["docker", "image", "inspect", tag, "--format", "{{.Id}}"], text=True
    ).strip()


def pin(home, task, images, public):
    """Resolve each runtime once. Compose uses the immutable ID for every role."""
    doc = definition(package(task))
    for tag in {doc["environment"]["docker_image"], doc["verifier"]["environment"]["docker_image"]}:
        if Path(tag).is_absolute() or not tag or ".." in Path(tag).parts:
            raise ValueError("Use a local runtime tag")
        image = image_id(images.get(tag, tag))
        pinned = dict(image=image, environment={"HML_IMAGE": image})
        file = home / "images" / os.environ["HML_VOLUME"] / (tag + ".json")
        spec = dict(services=dict(pinned=pinned))
        if public:
            author_tag = tag.replace("heuristicml:", "heuristicml-agent:")
            author = image_id(images.get(author_tag, author_tag))
            spec["services"]["author"] = dict(image=author)
        if file.exists():
            require(read(file) == spec, "Image changed. Use a fresh deployment.")
        else:
            create(file, spec)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+")
    cli.add_argument("--image", action="append", default=[], metavar="TASK_TAG=LOCAL_IMAGE")
    args = cli.parse_args()
    images = dict(pair.split("=", 1) for pair in args.image)
    prefix = validate_name(os.environ["HML_VOLUME"])
    home = Path(os.environ["HML_HOME"])
    profile = os.getenv("HML_PROFILE", "public")
    require(profile in ("public", "study"), "Unknown deployment profile")
    public = profile == "public"
    for key in ("inputs",) if public else ("sessions", "records", "jobs"):
        (home / key).mkdir(mode=0o700, parents=True, exist_ok=True)
    provision(prefix + "-study", home)
    provision(prefix + "-code", ROOT)
    for task in args.tasks:
        pin(home, task, images, public)
        if public:
            definition = audit.Task(package(task))
            data = definition.fingerprint(Path(os.environ["HML_DATA"]) / task, definition.checks())
            path = home / "inputs" / (task + ".json")
            register_inputs(path, data)
        provision(f"{prefix}-{task}-definition", ROOT / "tasks" / task)
        provision(f"{prefix}-{task}-inputs", Path(os.environ["HML_DATA"]) / task)


if __name__ == "__main__":
    main()
