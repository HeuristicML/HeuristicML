"""How far can a remapping of a fixed 8-bit flow forecast go?

Fits a six-cut rule using public development labels before processing the three
test folds. The registered VIL thresholds and evaluator never change.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from score import EPS, THRESHOLDS, metrics
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from hlbench.api import dump
from hlbench.box import execute, inputs, tree, image_id


def histogram(pred, target, names):
    if sorted(p.name for p in pred.iterdir()) != sorted(names):
        raise ValueError("Extra or missing predictions")
    result = np.zeros((12, 256, 256), dtype=np.int64)
    for name in names:
        x, y = [np.load(folder/name, allow_pickle=False) for folder in (pred, target)]
        if x.shape != y.shape or x.dtype != np.uint8 or y.dtype != np.uint8:
            raise ValueError("Expected aligned uint8 arrays")
        for i, (a,b) in enumerate(zip(x,y)):
            pairs = a.astype(np.int32)*256 + b
            result[i] += np.bincount(pairs.ravel(), minlength=65536).reshape(256,256)
    return result


def best_cuts(dev):
    """Maximize pooled CSI-M over shared, nondecreasing cuts on the 256 codes."""
    h = dev.sum(axis=0)
    # For every VIL threshold, compute hits and prediction counts at cuts 0..256.
    suffix = np.vstack((h[::-1].cumsum(0)[::-1], np.zeros(256, dtype=np.int64)))
    previous = np.zeros(257)
    choices = []
    for t in THRESHOLDS:
        hits = suffix[:, t:].sum(axis=1)
        union = h[:, t:].sum() + suffix.sum(axis=1) - hits
        # Earlier lower-intensity cuts may not exceed this one.
        parents = np.array([np.argmax(previous[:j+1]) for j in range(257)])
        previous = hits/(union+EPS) + previous[parents]
        choices.append(parents)
    k = int(np.argmax(previous))
    cuts = []
    for parent in reversed(choices):
        cuts.append(k)
        k = int(parent[k])
    return np.array(cuts[::-1])


def mappings(dev):
    x = np.arange(256)
    raw = np.tile(x, (12, 1))
    cuts = best_cuts(dev)
    band = np.searchsorted(cuts, x, side="right")
    limits = np.array((0,)+THRESHOLDS+(256,))
    # Both forecasts use only the original forecast code and time offset.
    # The first changes codes by the minimum required for the desired decisions.
    # The second estimates a conditional mean inside each new decision band.
    remap = lambda v: np.clip(v, limits[band], limits[band+1]-1)
    count = dev.sum(2)
    mean = np.divide(dev @ x, count, out=raw.astype(float), where=count>0)
    offset_cuts = np.stack([best_cuts(row[None]) for row in dev])
    bins = (x[None,:,None] >= offset_cuts[:,None,:]).sum(-1)
    separate = np.clip(mean, limits[bins], limits[bins+1]-1)
    return cuts, offset_cuts, {"unchanged":raw, "cut_only":remap(raw),
                  "conditional_mean":mean, "mean_with_cuts":remap(mean), "lead_specific":separate}


def grade(h, forecast):
    nums = []
    for t in THRESHOLDS:
        yes = forecast >= t
        hits = (h[:,:,t:].sum(2)*yes).sum(1)
        missed = h[:,:,t:].sum((1,2))-hits
        false = (h[:,:,:t].sum(2)*yes).sum(1)
        nums.append(np.stack((hits, missed, false), axis=1))
    sse = np.sum(h * (forecast[:,:,None] - np.arange(256,dtype=float))**2)
    result = metrics(np.stack(nums), sse, int(h.sum())//(12*384*384))
    result.pop("counts_by_threshold_lead_hmf")
    result.pop("sse_vil")
    result["mean_of_lead_scores"] = float(np.mean(list(result["csi_m_by_lead_minutes"].values())))
    return result


def load(p):
    return json.loads(p.read_text())


def main():
    p = argparse.ArgumentParser()
    for name in ("datasets","control","out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    ref = load(a.control/"fold0/run.json")
    image = image_id(ref["solver_image"])
    root = a.datasets/"full-test0"
    with tempfile.TemporaryDirectory() as tmp:
        pred = Path(tmp)
        mounts = inputs(root)
        mounts.update({"/work":(HERE/"baseline",False),"/output":(pred,True)})
        job = execute(image, ["env","TEST_DIR=/data/dev","bash","run.sh"], mounts, 600)
        if job["exit"]:
            raise RuntimeError(job["output"][-500:])
        dev = histogram(pred, root/"dev/target", [p.name for p in (root/"dev/input").iterdir()])
    cuts, offset_cuts, rules = mappings(dev)
    out = dict(development_job=job, lead_cuts=offset_cuts.tolist(), cutpoints=cuts.tolist(), decision_thresholds=THRESHOLDS,
               development={k:grade(dev, v) for k,v in rules.items()})
    h = np.zeros_like(dev)
    for i in range(3):
        base, run = a.datasets/f"full-test{i}", a.control/f"fold{i}"
        if (tree(HERE/"baseline") != load(run/"run.json")["source_sha256"]
                or image != load(run/"run.json")["solver_image"]
                or (base/"manifest.json").read_bytes() != (run/"manifest.json").read_bytes()):
            raise ValueError("Baseline, host image or data mismatch")
        names = [item["name"] for item in load(base/"manifest.json")["splits"]["test"]]
        h += histogram(run/"predictions", base/"private", names)
        print("fold",i,flush=True)
    out["test"] = {k:grade(h, v) for k,v in rules.items()}
    original = load(a.control/"metrics.json")
    for key in ("score","mse","n"):
        np.testing.assert_allclose(out["test"]["unchanged"][key], original[key], rtol=1e-10)
    np.testing.assert_allclose(out["test"]["cut_only"]["score"],out["test"]["mean_with_cuts"]["score"])
    dump(a.out, out)
    for k,d in out["test"].items():
        print(k,d["score"],d["mse"])


if __name__=="__main__":
    main()
