"""Content identity for data and size-bounded nominations."""

import errno
import fcntl
import hashlib
import os
import shutil
import stat
from pathlib import Path

from .records import validate_name
from .suite import RULES

METHOD_GUARD = Path(__file__).with_name("method_guard.py")


def _copy_file(src, dst):
    """Prefer independent copy-on-write files on supported filesystems."""
    if hasattr(fcntl, "FICLONE"):
        with open(src, "rb") as original, open(dst, "xb") as copy:
            try:
                fcntl.ioctl(copy, fcntl.FICLONE, original.fileno())
            except OSError as exc:
                if exc.errno not in (
                    errno.EXDEV,
                    errno.EINVAL,
                    errno.ENOTTY,
                    errno.EOPNOTSUPP,
                    errno.ENOSYS,
                ):
                    raise
            else:
                shutil.copystat(src, dst)
                return dst
    return shutil.copy2(src, dst)


def copy_tree(source, destination):
    """Each snapshot has its own inodes. Never dereference a participant symlink."""
    shutil.copytree(source, destination, symlinks=True, copy_function=_copy_file)


def sha(path, *, aggregate=None):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
            if aggregate is not None:
                aggregate.update(chunk)
    return h.hexdigest()


def regular_files(directory):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected real directory")
    for p in sorted(directory.rglob("*")):
        info = p.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Refusing link or special file {p.name}")
        yield p.relative_to(directory).as_posix(), p


def tree(directory):
    return {name: sha(path) for name, path in regular_files(directory)}


def source_tree(directory):
    """Validate the actual package, including any unlisted files, before hashing it."""
    root = Path(directory)
    names = (
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if not stat.S_ISDIR(p.lstat().st_mode)
    )
    files = _submission_files(root, names)
    return {
        "files_sha256": {name: sha(root / name) for name in files},
        "execute_bits": {name: info.st_mode & 0o111 for name, info in files.items()},
    }


def source_manifest(record):
    """Extract just the source identity from a receipt, observation or nomination."""
    return {key: record[key] for key in ("files_sha256", "execute_bits")}


def _submission_files(root, names):
    """Apply the same logical byte budget at nomination, restore, review and replay."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected real directory")
    files = {}
    size = 0
    for name in names:
        if len(files) >= RULES["max_files"]:
            raise ValueError(f"Submit at most {RULES['max_files']} files")
        if name in files:
            raise ValueError("Duplicate submission path")
        path = root
        for part in name.split("/"):
            path = path / validate_name(part)
            if path.is_symlink():
                raise ValueError("Symlink in submission")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Use regular files")
        size += info.st_size
        if size > RULES["max_submission_bytes"]:
            raise ValueError("Submit at most 4 GiB total across source and parameter files")
        files[name] = info
    return files


def freeze(work, files, entrypoints, destination):
    """Stream selected bytes into a private staging directory under the attempt lock."""
    if not set(entrypoints).issubset(files):
        raise ValueError("Missing entry point")
    selected = _submission_files(work, files)
    hashes, bits = {}, {}
    for name, info in selected.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(work / name, flags), "rb") as src, target.open("xb") as dst:
            current = os.fstat(src.fileno())
            if not os.path.samestat(info, current) or current.st_nlink != 1:
                raise ValueError("Selected file changed during nomination")
            # Bound even a growing file by the size charged during preflight.
            remaining = info.st_size
            while remaining:
                chunk = src.read(min(remaining, 1 << 20))
                if not chunk:
                    raise ValueError("Selected file changed during nomination")
                dst.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
            if src.read(1) or os.fstat(src.fileno()).st_ctime_ns != info.st_ctime_ns:
                raise ValueError("Selected file changed during nomination")
            bits[name] = info.st_mode & 0o111
            os.fchmod(dst.fileno(), 0o644 | bits[name])
        hashes[name] = digest.hexdigest()
    return {"files_sha256": hashes, "execute_bits": bits}


def check(directory, receipt, required, *, transported=False):
    """The immutable receipt, never tar's mode normalization, defines the program."""
    expected = source_manifest(receipt)
    actual = source_tree(directory)
    bits = expected["execute_bits"]
    if not (
        actual["files_sha256"] == expected["files_sha256"]
        and set(bits) == set(actual["files_sha256"])
        and set(required) <= bits.keys()
        and all(type(v) is int and not v & ~0o111 for v in bits.values())
    ):
        raise ValueError("Submission mismatch")
    # Only canonical non-executable blobs cross Harbor. Restore the signed-off
    # execute mask in the disposable copy, never on the source artifact.
    if actual["execute_bits"] != (dict.fromkeys(bits, 0) if transported else bits):
        raise ValueError("Changed execute mask")


def deliver(source, destination, receipt, required):
    check(source, receipt, required)
    copy_tree(source, destination)
    for name in receipt["execute_bits"]:
        (destination / name).chmod(0o644)
    check(destination, receipt, required, transported=True)


def stage(program, work, receipt, required):
    check(program, receipt, required, transported=True)
    copy_tree(program, work)
    for name, bits in receipt["execute_bits"].items():
        (work / name).chmod(0o644 | bits)
    check(work, receipt, required)
