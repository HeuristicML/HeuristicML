"""Compare against Karpathy's split and Kiros's unmodified ranking functions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from prepare import COUNTS, digest
from score import evaluate, read_scores

KARPATHY = "4cfd70132527b80933105e5829dc9034eaab9573482e2e680abbab6130244817"
KIROS = "443fa31e0f6487c633caeae09aa88cae603e0da5ac86f865b760ef4e5a0b902b"


def compare_corpus(root, karpathy, cache):
    if digest(karpathy) != KARPATHY:
        raise ValueError("Expected the 2014 Stanford caption_datasets.zip")
    with ZipFile(karpathy) as archive:
        data = json.loads(archive.read("dataset_flickr8k.json"))["images"]
    orders = json.loads((root / "private/orders.json").read_text())
    with ZipFile(cache / "Flickr8k_Dataset.zip") as photos, ZipFile(cache / "Flickr8k_text.zip") as split:
        for s, n in COUNTS.items():
            tag = "val" if s == "dev" else s
            oracle = {d["filename"]: [a["raw"] for a in d["sentences"]]
                      for d in data if d["split"] == tag}
            names = split.read(f"Flickr_8k.{s}Images.txt").decode().splitlines()
            assert len(oracle) == n and set(oracle) == set(names)
            inputs = root / s if s == "test" else root / s / "input"
            labels = root / "private" if s == "test" else root / s
            texts = json.loads((inputs / "captions.json").read_text())
            owners = json.loads((labels / "owners.json").read_text())
            im_order, txt_order = orders[s]
            assert sorted(im_order) == list(range(n))
            assert sorted(txt_order) == list(range(5 * n))
            assert len(texts) == len(owners) == 5 * n
            assert {p.name for p in inputs.iterdir()} == {"images", "captions.json"}
            assert {p.name for p in (inputs / "images").iterdir()} == {f"{i:04d}.png" for i in range(n)}
            for j, t in enumerate(txt_order):
                original = names[im_order[owners[j]]]
                assert original == names[t // 5] and texts[j] == oracle[original][t % 5]
            for i, src in enumerate(im_order):
                with photos.open("Flicker8k_Dataset/" + names[src]) as file, Image.open(file) as jpeg:
                    with Image.open(inputs / "images" / f"{i:04d}.png") as rgb:
                        assert jpeg.size == rgb.size and rgb.mode == "RGB" and not rgb.info
                        assert jpeg.convert("RGB").tobytes() == rgb.tobytes()
            print(f"{s}: matched {n} images pixel-for-pixel and {n * 5} original caption bindings")


def upstream(path):
    # Offline audit only. Pin the authors' source before loading its NumPy functions.
    source = path.read_bytes()
    if sha256(source).hexdigest() != KIROS:
        raise ValueError("Upstream evaluator hash mismatch")
    namespace = {"numpy": np}
    functions = source[source.index(b"def i2t("):]
    exec(compile(functions, str(path), "exec"), namespace)
    return namespace


def compare_metrics(official, scores, owners, resolve_ties=False):
    n, m = scores.shape
    report, _ = evaluate(scores, owners)
    if resolve_ties:
        # A unique order per cell. Smaller public index wins equal-score ties in
        # both directions, even after rearranging captions for the upstream API.
        _, levels = np.unique(scores, return_inverse=True)
        scores = (levels.reshape(n, m) * scores.size - np.arange(scores.size).reshape(n, m))
    # Encode arbitrary similarities as dot products with a one-hot image basis.
    images = np.repeat(np.eye(n), 5, axis=0)
    captions = np.ascontiguousarray(scores[:, np.argsort(owners)].T, dtype=np.float64)
    for direction in ("i2t", "t2i"):
        expected = official[direction](images, captions, npts=n)
        actual = tuple(report[f"{direction}_{key}"] for key in ("r1", "r5", "r10", "medr"))
        np.testing.assert_array_equal(actual, expected)
        print(f"{direction} matches upstream at n={n}: {actual}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--karpathy", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--pred", type=Path)
    args = parser.parse_args()
    if args.karpathy:
        if not (args.root and args.cache):
            parser.error("--karpathy requires --root and --cache")
        compare_corpus(args.root, args.karpathy, args.cache)
    ref = upstream(args.evaluation)
    rng = np.random.default_rng(14)
    owner = rng.permutation(np.repeat(np.arange(37), 5))
    compare_metrics(ref, rng.normal(size=(37, 185)), owner)
    compare_metrics(ref, rng.integers(-1, 2, size=(37, 185)), owner, resolve_ties=True)
    if args.pred:
        if not args.root:
            parser.error("--pred requires --root")
        labels = json.loads((args.root / "private/owners.json").read_text())
        compare_metrics(ref, read_scores(args.pred / "scores.npy"), labels, resolve_ties=True)
