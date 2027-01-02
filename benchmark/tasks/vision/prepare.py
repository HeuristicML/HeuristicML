"""Use the paper study's public Flickr8k order and a private test permutation."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import secrets
import shutil
import urllib.request
from zipfile import ZipFile

BASE = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
ARCHIVES = {
    "Flickr8k_text.zip": "4992ddc8110e9aa49da5bf698522b0c8f11c448814a488584ee6bf040e5137e7",
    "Flickr8k_Dataset.zip": "61e4b111d32b24a55b69dafd91f4c3aec07391b7b9217face15dd35d517fe6de",
}
COUNTS = {"train": 6000, "dev": 1000, "test": 1000}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
        return h.hexdigest()


def fetch(cache, name):
    path = cache / name
    if not path.exists():
        tmp = cache / (name + ".part")
        with urllib.request.urlopen(BASE + name, timeout=120) as source, tmp.open("wb") as dest:
            shutil.copyfileobj(source, dest)
        if digest(tmp) != ARCHIVES[name]:
            raise ValueError(f"Bad download for {name}")
        tmp.replace(path)
    elif digest(path) != ARCHIVES[name]:
        raise ValueError(f"Bad SHA-256 for cached file {path}")
    return path


def read_text(archive):
    captions = defaultdict(dict)
    for row in archive.read("Flickr8k.token.txt").decode().splitlines():
        key, sentence = row.split("\t", 1)
        name, index = key.split("#")
        if int(index) in captions[name] or not sentence.strip():
            raise ValueError(key)
        captions[name][int(index)] = sentence
    splits = {}
    seen = set()
    for split, n in COUNTS.items():
        names = archive.read(f"Flickr_8k.{split}Images.txt").decode().splitlines()
        if len(names) != n or len(set(names)) != n or seen.intersection(names):
            raise ValueError(f"Bad image split {split}")
        if any(set(captions[name]) != set(range(5)) for name in names):
            raise ValueError(f"Bad labels in {split}")
        seen.update(names)
        splits[split] = names
    return captions, splits


def orders_for(path, order_file=None):
    public = json.loads((Path(__file__).parent / "tests/public-orders.json").read_bytes())
    if set(public) != {"train", "dev"}:
        raise ValueError("Expected only train and dev in the public ordering")
    if order_file is not None or path.exists():
        orders = json.loads((order_file or path).read_bytes())
        if set(orders) != set(COUNTS) or any(orders[s] != public[s] for s in public):
            raise ValueError("Flickr8k train/dev order differs. Use a fresh data root.")
        return orders
    rng = secrets.SystemRandom()
    n = COUNTS["test"]
    return {**public, "test": [rng.sample(range(n), n), rng.sample(range(5 * n), 5 * n)]}


def shuffled(names, captions, order):
    images, texts = order
    n = len(names)
    if sorted(images) != list(range(n)) or sorted(texts) != list(range(5 * n)):
        raise ValueError("Invalid permutation")
    image_pos = {src: dst for dst, src in enumerate(images)}
    return ([names[i] for i in images],
            [captions[names[j // 5]][j % 5] for j in texts],
            [image_pos[j // 5] for j in texts])


def write_images(archive, names, directory):
    from PIL import Image

    directory.mkdir(exist_ok=True, parents=True)

    def convert(item):
        index, name = item
        with Image.open(BytesIO(archive.read("Flicker8k_Dataset/" + name))) as jpeg:
            rgb = jpeg.convert("RGB")
        # Drop JPEG/EXIF metadata without resizing or re-quantizing the decoded pixels.
        rgb.info.clear()
        path = directory / f"{index:04d}.png"
        rgb.save(path, compress_level=1)
        return sha256(rgb.tobytes()).digest()

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(convert, enumerate(names)))


def prepare(root, scale, cache, order_file):
    order_path = root / "private/orders.json"
    orders = orders_for(order_path, order_file)
    cache.mkdir(exist_ok=True, parents=True)
    private = root / "private"
    private.mkdir(exist_ok=True, parents=True)
    text, images = [fetch(cache, name) for name in ARCHIVES]
    save(order_path, orders)
    with ZipFile(text) as archive:
        captions, splits = read_text(archive)
    manifest = {
        "dataset": "Flickr8k", "scale": scale, "full_splits": True,
        "source": BASE, "archive_sha256": ARCHIVES, "splits": {},
        "permutation_sha256": digest(order_path),
    }
    seen_images, seen_text = set(), set()
    with ZipFile(images) as archive:
        for split, names in splits.items():
            image_names, texts, owners = shuffled(names, captions, orders[split])
            folder = root / split
            inputs = folder if split == "test" else folder / "input"
            labels = (private if split == "test" else folder) / "owners.json"
            pixels = write_images(archive, image_names, inputs / "images")
            save(inputs / "captions.json", texts)
            save(labels, owners)
            manifest["splits"][split] = {
                "images": len(image_names), "captions": len(texts),
                "unique_pixels": len(set(pixels)), "unique_strings": len(set(texts)),
                "pixel_overlap_earlier_splits": len(set(pixels) & seen_images),
                "string_overlap_earlier_splits": len(set(texts) & seen_text),
                "rgb_sha256_sequence_sha256": sha256(b"".join(pixels)).hexdigest(),
                "captions_sha256": digest(inputs / "captions.json"),
                "owners_sha256": digest(labels),
            }
            seen_images.update(pixels)
            seen_text.update(texts)
            print(split, manifest["splits"][split], flush=True)
    save(root / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--scale", required=True, choices=["pilot", "full"])
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--orders", type=Path, help="Replay a saved private/orders.json")
    args = parser.parse_args()
    prepare(args.root, args.scale, args.cache or args.root.parent / "cache", args.orders)
