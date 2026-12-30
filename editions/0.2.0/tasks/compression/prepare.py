"""Build both scales from the official Large Text Compression Benchmark data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

BASE = "https://mattmahoney.net/dc/"
TEST = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"
DEV = "4bf78df25cde18f9ceb4466fecd6646f169da40011b765fd346afca5eacf9f9e"
ENWIK9 = "159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc"
TEST_SIZE = 100_000_000
START, END = 200_000_000, 210_000_000


def verify(path, size, digest):
    if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected size or SHA-256 for {path}")


def materialize(cache, name, size, digest, member, offset=0):
    """Persist just the requested bytes. Check whole ZIP member before slicing."""
    target = cache / name
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            archive = cache / f"{member}.zip"
            if not archive.is_file():
                archive = Path(tmp) / archive.name
                print(f"Downloading {archive.name}", flush=True)
                with urllib.request.urlopen(BASE + archive.name, timeout=120) as src:
                    with archive.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            sliced = Path(tmp) / name
            full = hashlib.sha256()
            pos = 0
            with zipfile.ZipFile(archive) as z, z.open(member) as raw, sliced.open("wb") as dst:
                while block := raw.read(1 << 20):
                    full.update(block)
                    a, b = max(pos, offset), min(pos + len(block), offset + size)
                    if a < b:
                        dst.write(block[a - pos:b - pos])
                    pos += len(block)
            if full.hexdigest() != {"enwik8": TEST, "enwik9": ENWIK9}[member]:
                raise ValueError(f"Incorrect {member} SHA-256")
            verify(sliced, size, digest)
            sliced.replace(target)
    verify(target, size, digest)
    return target


def prepare(root, cache, scale):
    cache.mkdir(parents=True, exist_ok=True)
    test = materialize(cache, "enwik8", TEST_SIZE, TEST, "enwik8")
    dev = materialize(cache, "enwik9-200M-210M", END - START, DEV, "enwik9", START)
    for folder in ("train", "dev", "test", "private"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    for folder, source, size, digest in (("test", test, TEST_SIZE, TEST), ("dev", dev, END - START, DEV)):
        target = root / folder / "input"
        if not target.exists():
            shutil.copyfile(source, target)
        verify(target, size, digest)
    # The input itself is the reconstruction reference. The decoder sees neither copy.
    (root / "private" / "sha256").write_text(TEST + "\n")
    manifest = {
        "task": "compression",
        "scale": scale,
        "benchmark": "Large Text Compression Benchmark, full enwik8",
        "source": BASE + "textdata.html",
        "attribution": "English Wikipedia contributors, 2006-03-03 XML dump, GFDL",
        "train": None,
        "dev": {"url": BASE + "enwik9.zip", "member": "enwik9", "member_sha256": ENWIK9,
                "byte_range_half_open": [START, END], "input_bytes": END - START, "sha256": DEV},
        "test": {"url": BASE + "enwik8.zip", "member": "enwik8",
                 "byte_range_half_open": [0, TEST_SIZE], "input_bytes": TEST_SIZE, "sha256": TEST},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scale", choices=["pilot", "full"], required=True)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.cache or args.root.parent / ".cache", args.scale)
