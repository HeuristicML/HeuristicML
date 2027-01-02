import re
from pathlib import Path

from hlbench.audit import count, digest, number, read, require, same

VISION_INVARIANTS = "14248c86c8fd0ca96076da69221bdeeb718eff6db8fc7a7d8eca7a69bc5bdbee"
# Canonical digest of the 7,004 train/dev paths and content hashes from the preview.
VISION_PUBLIC = "940b562e68bd7fdd1719e32efbd4081fd51925d5bad8ab9ff7cacacf963c64be"
# Reject reuse of either private axis from the pilot or either preview cohort.
RETIRED_TEST_ORDERS = {
    "1dca34b68c7e6655b208fa2faccacee4b7654062298acd28ed511d4ba9858652",
    "24dfb444f50a2e06a2de4bd50bb0915b08da2b247bd0ff4e2423a431bff6f503",
    "db0bd0d3a5691dddd2035939fcf416dc395e7f3190280cfb22251bf1bdfa6a40",
    "fe279159c13ee410af56086c497a5d8ac317cb3c5b989729e8776230e99e8172",
    "0b11cc8acbcde59fe1514ff9c48d34c6f8ceb4dd059b697e91a79e64bda3f09f",
    "19de000f6171e3961754acae579045cc2d6513706f6c8eba841c41c7ebe289bc",
}


def _check_public_vision(orders, files):
    public = read(Path(__file__).with_name("public-orders.json"))
    require({s: orders[s] for s in ("train", "dev")} == public, "Changed Flickr8k train/dev order")
    # An unchanged orders.json alone would miss swapped PNGs or rewritten labels.
    actual = {k: v for k, v in files.items() if k.startswith(("train/", "dev/"))}
    require(digest(actual) == VISION_PUBLIC, "Changed Flickr8k train/dev files")


def check_data(root, manifest, files):
    # All fields other than the four order-dependent hashes are pinned.
    invariant = {k: v for k, v in manifest.items() if k != "permutation_sha256"}
    keys = ("owners_sha256", "captions_sha256", "rgb_sha256_sequence_sha256")
    invariant["splits"] = {
        s: {k: v for k, v in row.items() if k not in keys} for s, row in manifest["splits"].items()
    }
    require(digest(invariant) == VISION_INVARIANTS, "Unexpected Flickr8k recipe")
    require(files["private/orders.json"] == manifest["permutation_sha256"], "Changed permutations")
    orders = read(root / "private/orders.json")
    require(set(orders) == set(manifest["splits"]), "Unexpected Flickr8k splits")
    _check_public_vision(orders, files)
    expected = {"private/orders.json"}
    for split, row in manifest["splits"].items():
        folder = split if split == "test" else split + "/input"
        owner_path = ("private" if split == "test" else split) + "/owners.json"
        caption_path = folder + "/captions.json"
        n = row["images"]
        expected.update((owner_path, caption_path))
        expected.update(f"{folder}/images/{i:04d}.png" for i in range(n))
        require(
            files[owner_path] == row["owners_sha256"]
            and files[caption_path] == row["captions_sha256"]
            and re.fullmatch("[a-f0-9]{64}", row["rgb_sha256_sequence_sha256"]),
            "Changed Flickr8k labels or captions",
        )
        images, captions = orders[split]
        for order, size in ((images, n), (captions, 5 * n)):
            require(
                all(type(i) is int for i in order) and sorted(order) == list(range(size)),
                "Invalid Flickr8k permutation",
            )
        if split == "test":
            require(
                not RETIRED_TEST_ORDERS.intersection((digest(images), digest(captions))),
                "Partial reuse of a retired test ordering",
            )
        positions = {original: i for i, original in enumerate(images)}
        owners = read(root / owner_path)
        require(
            all(type(i) is int for i in owners) and owners == [positions[j // 5] for j in captions],
            "Wrong caption ownership",
        )
        texts = read(root / caption_path)
        require(
            len(texts) == 5 * n and len(set(texts)) == row["unique_strings"],
            "Wrong Flickr8k caption pool",
        )
    return expected


def check_grade(m):
    require((count(m["images"]), count(m["captions"])) == (1000, 5000), "Wrong gallery size")
    recalls = []
    # Kiros et al. evaluation.py counts any hit for image queries, and one
    # owner for caption queries. Weight each of the six percentages equally.
    for direction, size in (("i2t", 1000), ("t2i", 5000)):
        values = [number(m[f"{direction}_r{k}"], 0, 100) for k in (1, 5, 10)]
        require(sorted(values) == values, "Non-monotone recall")
        for value in values:
            hits = value * size / 100
            same(hits, round(hits))
        recalls.extend(values)
    same(m["rsum"], sum(recalls))
    computed = sum(recalls) / 6
    same(m["score"], computed)


def valid_predictions(phase, files):
    return "scores.npy" in files
