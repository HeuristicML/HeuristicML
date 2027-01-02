"""Durable records. A claim must survive loss of the reply."""

import hashlib
import json
import math
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path


class InvalidRequest(ValueError):
    """A safe message for the participant. Never include a host path or file content."""


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def validate_name(name):
    if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}", name) is None:
        raise ValueError("Use a simple run identifier")
    return name


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate evidence field")
    return obj


def _finite(text):
    value = float(text)
    require(math.isfinite(value), "Non-finite evidence")
    return value


def decode(data):
    return json.loads(data, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def read(path):
    return decode(path.read_bytes())


def sync_tree(staged):
    """Flush a trusted staging tree before publishing it by rename."""
    for directory, _, files in os.walk(staged, topdown=False):
        for name in files:
            with (Path(directory) / name).open("rb") as stream:
                os.fsync(stream.fileno())
        sync(directory)


def write(path, obj, *, owner=None):
    """Atomic replacement preserving key order for exact provider continuations."""
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # As in CPython importlib._bootstrap_external._write_atomic, stage on the
    # same filesystem. Sync the intent before running a non-repeatable command.
    data = json.dumps(obj, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        # Harbor reads the reward before its Docker teardown fixes ownership.
        if owner is not None:
            stat = owner.stat()
            os.fchown(stream.fileno(), stat.st_uid, stat.st_gid)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)
    sync(path.parent)


def create(path, value):
    """Publish a complete private file without replacing an existing record."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as tmp:
        json.dump(value, tmp, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
        sync(path.parent)


def hand_back(root, owner):
    """Make private evidence readable by the operator of a bind-mounted volume."""
    stat = owner.stat()
    for path in [root, *root.rglob("*")]:
        os.chown(path, stat.st_uid, stat.st_gid, follow_symlinks=False)
