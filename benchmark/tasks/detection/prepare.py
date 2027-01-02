"""Build the full VOC2007 detection task, including the closed-data comp3 labels."""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

BASE = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/"
PREFIX = "VOCdevkit/VOC2007/"
FILES = {
    "VOCtrainval_06-Nov-2007.tar": "7d8cd951101b0957ddfd7a530bdc8a94f06121cfc1e511bb5937e973020c7508",
    "VOCtest_06-Nov-2007.tar": "6836888e2e01dca84577a849d339fa4f73e1e4f135d312430c4856b5609b4892",
}
SPLITS = (("train", "train", 2501), ("val", "dev", 2510), ("test", "test", 4952))


def verified(cache, filename, sha):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / filename
    path = target if target.exists() else target.with_suffix(".partial")
    if path != target:
        with urlopen(BASE + filename, timeout=120) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != sha:
        raise ValueError(f"Wrong SHA256 for {path}, expected {sha}")
    if path != target:
        path.replace(target)
    return target


def opaque(original):
    return hashlib.sha256(f"hlbench-voc07-{original}".encode()).hexdigest()[:20]


def check_jpeg(raw):
    # This release uses one fixed JFIF header. Reject any extra APPn/COM records.
    jfif = bytes.fromhex("ffd8 ffe0 0010 4a46494600 0101 00 0001 0001 0000")
    if not raw.startswith(jfif) or not raw.endswith(b"\xff\xd9"):
        raise ValueError("Unexpected VOC JPEG framing")
    pos = len(jfif)
    while raw[pos:pos+2] != b"\xff\xda":
        if raw[pos] != 255 or raw[pos+1] not in (0xc0, 0xc4, 0xdb, 0xdd):
            raise ValueError(f"Unexpected VOC JPEG marker at {pos}")
        pos += 2 + int.from_bytes(raw[pos+2:pos+4], "big")


def prepare(root, cache, scale):
    # Earlier editions put a copy of the evaluator on the public mount.
    if os.path.lexists(root / "dev/score.py"):
        raise ValueError("Legacy VOC development scorer present. Prepare a fresh data root.")
    paths = [verified(cache, name, sha) for name, sha in FILES.items()]
    manifest = dict(dataset="PASCAL VOC2007 comp3", scale=scale, subset=False, splits={},
                    sources=[dict(url=BASE + name, sha256=sha) for name, sha in FILES.items()])
    lookup = {}
    for official, split, count in SPLITS:
        dest = root / split
        images = dest if split == "test" else dest / "input"
        labels = (root / "private" if split == "test" else dest) / "Annotations"
        for folder in (labels, images):
            folder.mkdir(exist_ok=True, parents=True)
        with tarfile.open(paths[int(split == "test")]) as tar:
            def read(name):
                return tar.extractfile(PREFIX + name).read()

            members = set(tar.getnames())
            ids = read(f"ImageSets/Main/{official}.txt").decode("ascii").split()
            if len(set(ids)) != count or len(ids) != count or lookup.keys() & set(map(opaque, ids)):
                raise ValueError(f"Invalid {split} split")
            digest = hashlib.sha256()
            positives = 0
            for old in sorted(ids, key=opaque):
                key = opaque(old)
                lookup[key] = old
                jpg = read(f"JPEGImages/{old}.jpg")
                check_jpeg(jpg)
                image = images / f"{key}.jpg"
                image.write_bytes(jpg)
                os.utime(image, (0, 0))
                digest.update(key.encode() + hashlib.sha256(jpg).digest())
                xml = ElementTree.fromstring(read(f"Annotations/{old}.xml"))
                xml.find("filename").text = f"{key}.jpg"
                for parent, field in [(xml, "owner"), (xml.find("source"), "flickrid")]:
                    if parent.find(field) is not None:
                        parent.remove(parent.find(field))
                positives += sum(o.findtext("difficult") == "0" for o in xml.findall("object"))
                (labels / f"{key}.xml").write_bytes(ElementTree.tostring(xml))
                if split != "test":
                    for folder in ("SegmentationObject", "SegmentationClass"):
                        name = f"{folder}/{old}.png"
                        if PREFIX + name in members:
                            (dest / folder).mkdir(exist_ok=True)
                            (dest / folder / f"{key}.png").write_bytes(read(name))
            if {p.name for p in images.iterdir()} != {f"{opaque(i)}.jpg" for i in ids}:
                raise ValueError(f"Unexpected files in {images}, use a clean destination")
            if {p.name for p in labels.iterdir()} != {f"{opaque(i)}.xml" for i in ids}:
                raise ValueError(f"Unexpected files in {labels}, use a clean destination")
            manifest["splits"][split] = dict(voc_split=official, n=count, non_difficult=positives,
                                             images_sha256=digest.hexdigest())
    (root / "private/original_ids.json").write_text(json.dumps(lookup, sort_keys=True))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scale", choices=["pilot", "full"], required=True)
    parser.add_argument("--cache", type=Path, help="directory containing the Oxford tar files")
    args = parser.parse_args()
    prepare(args.root, args.cache or args.root.parent / "cache", args.scale)
