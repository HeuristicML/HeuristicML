"""The colocated Docker deployment. Bind identity and ownership are local facts."""

import os
import re
from pathlib import Path

from . import audit, execution
from .records import read, require


def environment():
    """The reference provider enforces ceilings. Capacity is attested by the operator."""
    env = dict(
        type="docker",
        kwargs={"auto_mounting": True},
        cpu_enforcement_policy="limit",
        memory_enforcement_policy="limit",
    )
    if "HML_CPUS" in os.environ:
        env.update(override_cpus=float(os.environ["HML_CPUS"]))
    if "HML_MEMORY_MB" in os.environ:
        env.update(override_memory_mb=int(os.environ["HML_MEMORY_MB"]))
    return env


def origin(home, paths, trial, task):
    config = read(paths.config_path)
    require(
        os.getenv("HML_PROFILE") == "study"
        and not config.get("source_trial")
        and not config["verifier"].get("env")
        and config["environment"]["kwargs"].get("auto_mounting") is True
        and paths.trial_dir.resolve().parent.parent == home / "jobs",
        "Expected a native trial with trial-local mounts",
    )
    tag = task.doc["environment"]["docker_image"]
    role = read(home / "images" / os.environ["HML_VOLUME"] / (tag + ".json"))["services"]["pinned"]
    image = role["image"]
    require(
        re.fullmatch("sha256:[0-9a-f]{64}", image)
        and role == dict(image=image, environment={"HML_IMAGE": image}),
        "Invalid runtime pin",
    )
    return dict(
        trial=trial,
        job_id=config["job_id"],
        trial_name=paths.trial_dir.name,
        image=image,
        limits=execution.limits(task, config["environment"]),
    )


def authorize(reference, task, *, collection):
    """After capacity is available, verify actual mounted files before claiming anything."""
    from .starts import original_directory

    grant = execution.Grant.read(Path("/"), reference)
    execution.check(grant.source)
    current = Path("/current-trial.json")
    config = read(current)
    grant.verify(config, task)
    original = original_directory(Path("/"), grant) / "measurement"
    require(
        audit.sources(Path("/tests")) == audit.sources(task.folder / "tests"), "Wrong mounted tests"
    )
    if config.get("source_trial"):
        require(not collection, "Cannot re-collect for a regrade")
        return grant, original, False
    output = Path("/measurement")
    require(
        os.environ["HML_IMAGE"] == grant.image
        and current.samefile(original.parent / "config.json")
        and output.samefile(original),
        "Wrong original trial or image",
    )
    owner = Path("/records").stat()
    os.chown(output, owner.st_uid, owner.st_gid)
    return grant, output, True
