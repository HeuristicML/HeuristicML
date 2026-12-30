import json
import os
import numpy as np


def list_pngs(img_dir: str):
    fns = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    return [os.path.join(img_dir, fn) for fn in fns]


def load_splits():
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    use_dev = os.environ.get("USE_DEV", "1") == "1"
    train_splits = ["/data/train"]
    if use_dev and os.path.exists("/data/dev/owners.json"):
        train_splits.append("/data/dev")

    tr_paths, tr_caps, tr_own_parts = [], [], []
    offset = 0
    for sp in train_splits:
        p = list_pngs(os.path.join(sp, "input/images"))
        with open(os.path.join(sp, "input/captions.json")) as f:
            caps = json.load(f)
        with open(os.path.join(sp, "owners.json")) as f:
            own = np.array(json.load(f), dtype=np.int64) + offset
        tr_paths.extend(p)
        tr_caps.extend(caps)
        tr_own_parts.append(own)
        offset += len(p)

    te_paths = list_pngs(os.path.join(test_dir, "images"))
    with open(os.path.join(test_dir, "captions.json")) as f:
        te_caps = json.load(f)
    return train_splits, test_dir, use_dev, tr_paths, tr_caps, np.concatenate(tr_own_parts), te_paths, te_caps
