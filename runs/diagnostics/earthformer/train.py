"""Independent neural comparator only. Train from scratch on the HL pilot labels."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO/"tasks/rain"))
from hlbench.api import dump
from hlbench.box import sha
from score import metrics, THRESHOLDS


def model_for(path):
    from earthformer.cuboid_transformer import cuboid_transformer as ct
    if (sha(path) != "0fc86c0f1533b7fe6a8a5e597f38c7933d37ba343249c86c50a49ae14534e7d9"
        or sha(Path(ct.__file__)) != "672206cf0d5daa3847a401846da6aadf88309c290684c8a24ec63d3deb7c67b7"):
        raise ValueError("Use the pinned upstream configuration and architecture")
    cfg = yaml.safe_load(path.read_text())
    m = cfg["model"].copy()
    m["block_units"] = None
    for dst, src in [("enc_attn_patterns", "self_pattern"),
                     ("dec_self_attn_patterns", "cross_self_pattern"),
                     ("dec_cross_attn_patterns", "cross_pattern")]:
        m[dst] = [m.pop(src)] * len(m["enc_depth"])
    return ct.CuboidTransformerModel(**m), cfg["optim"]


def load(root, split, rows):
    def array(folder):
        a = [np.load(folder/r["name"], allow_pickle=False) for r in rows]
        return torch.from_numpy(np.stack(a)).cuda()
    return array(root/split/"input"), array(root/("private" if split=="test" else split+"/target"))


def forward(model, x):
    return model((x.float()*(1/255)).unsqueeze(-1)).squeeze(-1)


def pool(yhat, truth):
    result = []
    for threshold in THRESHOLDS:
        p, t = yhat >= threshold, truth >= threshold
        hits = (p&t).sum((-2,-1))
        result.append(torch.stack((hits,t.sum((-2,-1))-hits,p.sum((-2,-1))-hits),-1))
    return torch.stack(result,1)


def lr_factor(i, n, warm, ratio):
    if i <= warm:
        return i/warm
    return ratio+(1-ratio)*(1+math.cos(math.pi*(i-warm)/(n-warm)))/2


def main():
    start = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ["config","pilot","out"]:
        cli.add_argument("--"+key, type=Path, required=True)
    a = cli.parse_args()
    a.out.mkdir(parents=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model, cfg = model_for(a.config)
    model.cuda()
    data = json.loads((a.pilot/"manifest.json").read_text())["splits"]
    if len(data["train"]) != 576 or len(data["dev"]) != 32:
        raise ValueError("Wrong pilot labels")
    x, y = load(a.pilot, "train", data["train"])
    vx, vy = load(a.pilot, "dev", data["dev"])
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["wd"])
    micro, batch = cfg["micro_batch_size"], cfg["total_batch_size"]
    steps = cfg["max_epochs"] * (len(x)//batch)
    warm = round(steps*cfg["warmup_percentage"])
    history = []
    run = dict(seed=0, config=sha(a.config), program=sha(Path(__file__)), manifest=sha(a.pilot/"manifest.json"),
               torch=str(torch.__version__), device=torch.cuda.get_device_name(),
               numpy=np.__version__, parameters=sum(p.numel() for p in model.parameters()),
               float32_matmul=torch.get_float32_matmul_precision(), optimizer=cfg, epochs=history)
    i, best, chosen = 0, -1, 0
    for epoch in range(1,cfg["max_epochs"]+1):
        model.train()
        train_loss = torch.zeros((),device="cuda")
        for indices in rng.permutation(len(x)).reshape(-1,batch):
            rate = cfg["lr"]*lr_factor(i,steps,warm,cfg["min_lr_ratio"])
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad(set_to_none=True)
            for ids in torch.as_tensor(indices,device="cuda").split(micro):
                loss = torch.nn.functional.mse_loss(forward(model,x[ids]), y[ids].float()*(1/255))
                loss = loss * (micro/batch)
                loss.backward()
                train_loss += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_val"],error_if_nonfinite=True)
            opt.step()
            i += 1
            if i == 1:
                print("First step",float(train_loss),torch.cuda.max_memory_allocated(),time.monotonic()-start,flush=True)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([forward(model, xx)*255 for xx in vx.split(micro)])
            nums = pool(pred,vy).sum(0).cpu().numpy()
            dev = metrics(nums, float((pred.double()-vy).square().sum()), len(vx))
        if dev["score"] > best:
            torch.save(model.state_dict(),a.out/"best.pt")
            best, chosen = dev["score"], epoch
        result = dict(epoch=epoch, training_mse=float(train_loss)/(len(x)//batch), lr=rate,
                      dev_CSI_M=dev["score"], dev_mse=dev["mse"], elapsed_s=round(time.monotonic()-start,2))
        history.append(result)
        run.update(chosen=chosen, max_bytes=torch.cuda.max_memory_allocated())
        dump(a.out/"training.json",run)
        print(result,flush=True)
        if epoch-chosen >= cfg["early_stop_patience"]:
            break
    run.update(best_checkpoint=sha(a.out/"best.pt"))
    dump(a.out/"training.json",run)


if __name__ == "__main__":
    main()
