"""Run Harbor lint and check the two trial mounts that require deployment review."""

import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


def check(folder, profile):
    doc = tomllib.loads((folder / "task.toml").read_text())
    for role in ("environment", "tests"):
        path = folder / role / "docker-compose.yaml"
        expected = (
            {"main"}
            if role == "tests"
            else {
                h["service"]
                for h in doc["verifier"].get("collect", [])
                if h["service"] != "collector"
            }
        )
        env = dict(
            os.environ,
            HML_PROFILE=profile,
            PREBUILT_IMAGE_NAME="harbor-lint",
            HOST_VERIFIER_LOGS_PATH="/trial/verifier",
        )
        model = json.loads(
            subprocess.check_output(
                ["docker", "compose", "-f", str(path), "config", "--format", "json"], env=env
            )
        )
        for service, spec in model["services"].items():
            mounts = [
                (os.path.normpath(v["source"]), v["target"], v.get("read_only", False))
                for v in spec.get("volumes", [])
                if v["type"] == "bind"
            ]
            want = (
                [
                    ("/trial/config.json", "/current-trial.json", True),
                    ("/trial/measurement", "/measurement", False),
                ]
                if profile == "study" and service in expected
                else []
            )
            if profile == "public":
                targets = {v["target"] for v in spec.get("volumes", [])}
                if targets & {
                    "/jobs",
                    "/sessions",
                    "/records",
                    "/current-trial.json",
                    "/measurement",
                }:
                    raise ValueError(f"Study mount in public task: {path}")
                if spec.get("network_mode") != "none":
                    raise ValueError(f"Expected offline service: {path}")
                if role == "environment" and service == "main":
                    if targets != {"/data/train", "/data/dev", "/rules", "/submission"}:
                        raise ValueError(f"Unexpected author data: {targets}")
            if sorted(mounts) != want or spec.get("image") != "harbor-lint":
                raise ValueError(f"Unexpected deployment in {path}, service {service}")
        if not expected <= model["services"].keys() or any(
            v.get("driver_opts") for v in model.get("volumes", {}).values()
        ):
            raise ValueError(f"Unexpected services or volume drivers in {path}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        # Harbor substitutes this image name during static Compose checks.
        os.environ["HML_HOME"] = tmp
        os.environ["HML_ROOT"] = str(Path(__file__).resolve().parents[1])
        os.environ["HML_VOLUME"] = "review"
        images = Path(tmp) / "images" / "review"
        images.mkdir(parents=True)
        (images / "harbor-lint.json").write_text(
            '{"services":{"pinned":{"image":"harbor-lint"},"author":{"image":"harbor-lint"}}}'
        )
        for task in sys.argv[1:]:
            for profile in ("public", "study"):
                check(Path(task), profile)
        subprocess.run(
            [
                "harbor",
                "lint",
                "--ignore",
                "compose-external-bind-mount",
                "--ignore",
                "compose-writable-bind-mount",
                *sys.argv[1:],
            ],
            check=True,
        )
