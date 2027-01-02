"""Reconstruct the enrolled measurement using the reviewed task's own checks."""

import hashlib
import json
import math
import runpy
from collections.abc import Mapping

from . import submission
from .records import read, require
from .suite import definition


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def number(x, low=-math.inf, high=math.inf):
    require(
        type(x) in (int, float) and math.isfinite(x) and low <= x <= high, "Invalid measurement"
    )
    return x


def count(x):
    require(type(x) is int and x >= 0, "Invalid count")
    return x


def same(value, computed):
    require(
        math.isclose(number(value), computed, rel_tol=1e-10, abs_tol=1e-12),
        "Inconsistent measurements",
    )


def sources(directory):
    """Exclude interpreter caches, never trial inputs or evidence."""
    return {
        name: submission.sha(p)
        for name, p in submission.regular_files(directory)
        if "__pycache__" not in p.parts and p.name != ".DS_Store" and not p.name.endswith(".pyc")
    }


class _DataFiles(Mapping):
    """Read-only inventory for a single audit. A task can hash a sequence in its own order."""

    def __init__(self, data):
        self._paths = dict(submission.regular_files(data))
        self._hashes = {}

    def __iter__(self):
        return iter(self._paths)

    def __len__(self):
        return len(self._paths)

    def __contains__(self, name):
        return name in self._paths

    def __getitem__(self, name):
        if name not in self._hashes:
            self._hashes[name] = submission.sha(self._paths[name])
        return self._hashes[name]

    def hash_into(self, name, aggregate):
        require(name not in self._hashes, "Sequence hashing requires a fresh file")
        self._hashes[name] = submission.sha(self._paths[name], aggregate=aggregate)


class Task:
    """One inspected definition. Reading declarations never imports task code."""

    def __init__(self, folder):
        self.folder = folder
        self.doc = definition(folder)
        self.name = self.doc["task"]["name"].split("/")[-1]
        self.spec = self.doc["metadata"]["heuristicml"]
        files = sources(folder)
        require("tests/score.py" in files, "Missing task scorer")
        self.definition_sha256 = digest(files)
        del files["tests/score.py"]
        self.contract_sha256 = digest(files)

    def check_revision(self, data, *, diagnostic):
        require(self.contract_sha256 == data["contract_sha256"], "Changed task contract")
        if not diagnostic:
            require(
                self.definition_sha256 == data["definition_sha256"], "Wrong original definition"
            )

    def checks(self):
        """Execute the reviewed audit only after selecting this exact task."""
        return runpy.run_path(str(self.folder / "tests/audit.py"))

    def fingerprint(self, data, checks):
        for split in ("train", "dev", "test", "private"):
            require((data / split).is_dir() and not (data / split).is_symlink(), "Missing split")
        inventory = _DataFiles(data)
        expected = checks["check_data"](data, read(data / "manifest.json"), inventory)
        require(set(inventory) == set(expected) | {"manifest.json"}, "Unexpected or missing data")
        files = dict(inventory)  # Also hash every file the task did not need to inspect.
        return dict(
            task=self.name,
            version=self.doc["task"]["version"],
            definition_sha256=self.definition_sha256,
            contract_sha256=self.contract_sha256,
            metric=self.spec["metric"],
            n=self.spec["n"],
            manifest_sha256=files["manifest.json"],
            content_sha256=digest(files),
            public_sha256=digest(
                {k: v for k, v in files.items() if k.startswith(("train/", "dev/"))}
            ),
        )

    def check_grade(self, metrics, checks):
        require(
            metrics["metric"] == self.spec["metric"] and count(metrics["n"]) == self.spec["n"],
            "Wrong metric or test scope",
        )
        number(
            metrics["score"],
            self.spec.get("minimum", -math.inf),
            self.spec.get("maximum", math.inf),
        )
        checks["check_grade"](metrics)
