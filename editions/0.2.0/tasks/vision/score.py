"""Independent Flickr8k judge. Inputs use independent image and caption order."""
import argparse
import json
from pathlib import Path
import stat

import numpy as np

N_IMAGES = 1000
KS = (1, 5, 10)


def read_scores(path, n=N_IMAGES):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 8 * n * 5 * n + 10010:
        raise ValueError("Expected a regular scores.npy of the prescribed size")
    # Validate before allocating, including the header and exact payload length.
    with path.open("rb") as f:
        readers = {(1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0}
        reader = readers.get(np.lib.format.read_magic(f))
        if reader is None:
            raise ValueError("Expected NumPy format v1 or v2")
        shape, fortran, dtype = reader(f)
        if shape != (n, 5 * n) or dtype.kind != "f" or dtype.itemsize not in (4, 8):
            raise ValueError(f"Expected float32/64 array of shape {(n, 5 * n)}")
        if info.st_size - f.tell() != n * 5 * n * dtype.itemsize:
            raise ValueError("Bad scores.npy payload length")
        values = np.fromfile(f, dtype=dtype, count=n * 5 * n)
    if not np.isfinite(values).all():
        raise ValueError("Every score must be finite")
    return values.reshape(shape, order="F" if fortran else "C")


def evaluate(scores, owners):
    n, m = scores.shape
    owners = np.asarray(owners)
    if (m != n * 5 or owners.shape != (m,) or owners.dtype.kind not in "iu"
            or not np.array_equal(np.sort(owners), np.repeat(np.arange(n), 5))):
        raise ValueError("Expected five captions for every image")
    # Stable sort favors the lower public candidate index on exact ties.
    by_image = np.argsort(-scores, axis=1, kind="stable")
    irank = (owners[by_image] == np.arange(n)[:, None]).argmax(axis=1) + 1
    by_text = np.argsort(-scores.T, axis=1, kind="stable")
    trank = (by_text == owners[:, None]).argmax(axis=1) + 1

    report = {"metric": "mean_recall_pct", "n": n + m, "images": n, "captions": m}
    examples = []
    recalls = []
    for name, ranks, order in (("i2t", irank, by_image), ("t2i", trank, by_text)):
        for k in KS:
            pct = 100.0 * int((ranks <= k).sum()) / len(ranks)
            report[f"{name}_r{k}"] = pct
            recalls.append(pct)
        report[f"{name}_medr"] = int(np.floor(np.median(ranks)))
        report[f"{name}_meanr"] = float(ranks.mean())
        # Fixed queries and the best/worst rank for inspection. Keep corpus material local.
        for i in dict.fromkeys([0, 1, 2, int(ranks.argmin()), int(ranks.argmax())]):
            gold = np.flatnonzero(owners == i).tolist() if name == "i2t" else [int(owners[i])]
            examples.append({"direction": name, "query": i, "top5": order[i, :5].tolist(),
                             "gold": gold, "first_gold_rank": int(ranks[i])})
    report["rsum"] = sum(recalls)
    report["score"] = report["rsum"] / len(recalls)
    return report, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "pred", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    owners = json.loads((args.root / "private" / "owners.json").read_text())
    report, examples = evaluate(read_scores(args.pred / "scores.npy"), owners)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("metrics", report), ("examples", examples)):
        (args.out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
