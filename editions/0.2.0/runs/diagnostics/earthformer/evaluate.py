"""Hold the network fixed. Compare native values and a mapping chosen on public dev."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from train import model_for, load, forward, dump, metrics, sha, pool
from calibration import mappings
from score import counts


def read(p):
    return json.loads(p.read_text())


def predict(net, x):
    return torch.cat([forward(net,v)*255 for v in x.split(2)])


def fit_cuts(net, base, dev):
    x, y = load(base,"dev",dev)
    p = predict(net,x)
    h = np.zeros((12,256,256),np.int64)
    pairs = (p.round().clamp(0,255).long()*256+y).cpu().numpy()
    for t in range(12):
        h[t] = np.bincount(pairs[:,t].ravel(),minlength=65536).reshape(256,256)
    cuts,_,rules = mappings(h)
    return cuts, torch.from_numpy(rules["cut_only"][0]).cuda()


def summarize(yhat, truth):
    nums = pool(yhat,truth).cpu().numpy()
    err = (yhat.double()-truth).square().sum((-1,-2,-3)).cpu().numpy()
    return nums,err


@torch.inference_mode()
def test(net, base, data, pilot, lookup, out):
    systems = ("network","clipped","six_cuts")
    stats = {k:defaultdict(list) for k in systems}
    events = defaultdict(lambda:np.zeros((len(systems),19),np.float64))
    for fold in range(3):
        path = base/f"full-test{fold}"
        manifest = read(path/"manifest.json")
        rows = manifest["splits"]["test"]
        assert manifest["fold"]==fold and len(rows)==4053
        for split in ("train","dev"):
            assert manifest["splits"][split] == data[split]
        for j in range(0,len(rows),8):
            batch = rows[j:j+8]
            x,y = load(path,"test",batch)
            raw = predict(net,x)
            clipped = raw.clamp(0,255)
            adjusted = lookup[raw.round().clamp(0,255).long()]
            if not raw.isfinite().all():
                raise ValueError("Non-finite forecast")
            for idx,p in enumerate((raw,clipped,adjusted)):
                nums,err = summarize(p,y)
                if j==0:
                    ref = counts(p[0].cpu().numpy(),y[0].cpu().numpy())
                    np.testing.assert_array_equal(nums[0],ref)
                for i,r in enumerate(batch):
                    for subset in (["full","pilot"] if r["name"] in pilot else ["full"]):
                        stats[systems[idx]][subset].append((nums[i],err[i]))
                    events[r["id"]][idx] += np.r_[nums[i].sum(1).ravel(),err[i]]
            if j%512==0:
                print(fold,j,flush=True)
        out["manifests"].append(sha(path/"manifest.json"))
    assert len(events)==4053
    for name,groups in stats.items():
        out[name] = {}
        for subset,entries in groups.items():
            nums,err = zip(*entries)
            result = metrics(np.sum(nums,0),sum(err),len(err))
            assert result["n"] == {"pilot":256,"full":12159}[subset]
            out[name][subset] = result
            print(name, subset, result["score"],result["mse"],flush=True)
    assert out["clipped"]["full"]["score"]==out["network"]["full"]["score"]
    keys = sorted(events)
    return dict(ids=keys, **{s:np.stack([events[i][j] for i in keys]) for j,s in enumerate(systems)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("datasets","fit","config","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True)
    start = time.monotonic()
    pilot = a.datasets/"pilot"
    meta = read(a.fit/"training.json")
    if (meta["manifest"] != sha(pilot/"manifest.json")
        or meta["best_checkpoint"] != sha(a.fit/"best.pt")):
        raise ValueError("Data or checkpoint changed")
    data = read(pilot/"manifest.json")["splits"]
    model,_ = model_for(a.config)
    model.load_state_dict(torch.load(a.fit/"best.pt",weights_only=True,map_location="cpu"),strict=True)
    model.cuda().eval()
    with torch.inference_mode():
        cuts, lookup = fit_cuts(model, pilot, data["dev"])
    result = dict(checkpoint=meta["best_checkpoint"], cutpoints=cuts.tolist(),
                  manifests=[], program=sha(Path(__file__)), torch=str(torch.__version__))
    records = test(model,a.datasets,data,{r["name"] for r in data["test"]},lookup,result)
    np.savez_compressed(a.out/"events.npz",**records)
    result.update(events=sha(a.out/"events.npz"), elapsed_s=round(time.monotonic()-start,2))
    dump(a.out/"metrics.json",result)


if __name__=="__main__":
    main()
