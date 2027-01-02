from hashlib import sha256

from hlbench.audit import count, number, read, require, same

CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def valid_predictions(phase, files):
    return set(files) == {f"comp3_det_test_{cls}.txt" for cls in CLASSES}


def check_data(root, manifest, files):
    require(
        files["manifest.json"]
        in ["897759fec9202b8a5dc73cf53c11bbebaa3d96c91f8ef0cd0c9e7fd408ea2e55"],
        "Unexpected pilot manifest",
    )
    require(
        "dev/score.py" not in files,
        "Legacy VOC development scorer present. Prepare a fresh data root.",
    )
    expected = {"private/original_ids.json"}
    ids = set()
    for split, row in manifest["splits"].items():
        folder = split if split == "test" else split + "/input"
        labels = "private" if split == "test" else split
        group = sorted(p.stem for p in (root / folder).glob("*.jpg"))
        require(len(group) == row["n"] and not ids.intersection(group), "Wrong VOC split")
        ids.update(group)
        image_hash = sha256()
        for key in group:
            path = f"{folder}/{key}.jpg"
            image_hash.update(key.encode() + bytes.fromhex(files[path]))
            expected.update((path, f"{labels}/Annotations/{key}.xml"))
        require(image_hash.hexdigest() == row["images_sha256"], "VOC images changed")
        if split != "test":
            masks = {p.stem for p in (root / split / "SegmentationClass").glob("*.png")}
            require(
                len(masks) == {"train": 209, "dev": 213}[split] and masks.issubset(group),
                "Wrong VOC masks",
            )
            for folder in ("SegmentationClass", "SegmentationObject"):
                expected.update(f"{split}/{folder}/{key}.png" for key in masks)
    mapping = read(root / "private/original_ids.json")
    require(
        set(mapping) == ids
        and all(
            sha256(f"hlbench-voc07-{v}".encode()).hexdigest()[:20] == k for k, v in mapping.items()
        ),
        "VOC IDs changed",
    )
    return expected


def check_grade(m):
    rows = m["per_class"]
    require(
        set(rows) == set(CLASSES) and sum(count(r["positives"]) for r in rows.values()) == 12032,
        "Wrong VOC classes or positives",
    )
    computed = sum(number(r["ap"], 0, 100.0000000001) for r in rows.values()) / 20
    same(m["score"], computed)
