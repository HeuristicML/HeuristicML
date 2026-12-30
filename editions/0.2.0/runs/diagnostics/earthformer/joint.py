"""Independent post hoc neural control with the forest's seven regression targets."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from train import model_for, load, forward, pool, lr_factor, dump, sha, metrics, THRESHOLDS
from evaluate import read

# Frozen before training. Source: rain-01/solution/radar.py, thresholds() and finish().
CUTS = [[.423,.438,.333,.250,.231,.155], [.423,.431,.320,.239,.215,.127],
        [.423,.425,.313,.232,.208,.112], [.423,.419,.307,.225,.198,.105],
        [.423,.413,.304,.224,.192,.105], [.423,.409,.303,.224,.192,.114]] + (
        [[.421,.400,.301,.224,.192,.121]]*3 + [[.421,.399,.299,.224,.195,.123]]*3)
WEIGHTS = [1.,1.,1.5,2.,3.,7.,.000055]
SYSTEMS = ["joint_mean","joint_half","joint_rule"]


def network(path):
    model, cfg = model_for(path)
    layer = model.dec_final_proj
    if layer.out_features != 1:
        raise ValueError("Unexpected upstream projection")
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        head = nn.Linear(layer.in_features,7)
        head.weight[-1].copy_(layer.weight[0])
        head.bias[-1].copy_(layer.bias[0])
    model.dec_final_proj = head
    return model, cfg


class Decisions:
    def __init__(self):
        self.t = torch.tensor(THRESHOLDS,device="cuda")
        self.limits = torch.tensor([0,*THRESHOLDS,256],device="cuda")
        self.cuts = torch.tensor(CUTS,device="cuda")[None,:,None,None,:]
        self.idx = torch.arange(1,7,device="cuda",dtype=torch.int32)
        self.w = torch.tensor(WEIGHTS[:6],device="cuda")

    def loss(self, output, y):
        # The seventh channel predicts VIL/255. The other six regress 0/1 events.
        true = (y[...,None]>=self.t).float()
        binary = ((output[...,:6]-true).square()*self.w).sum(-1)
        continuous = (255*output[...,6]-y).square()*WEIGHTS[6]
        return (binary+continuous).mean()

    def forecasts(self, output):
        center = (255*output[...,6]).clamp(0,255).round()
        prob = output[...,:6].clamp(0,1)
        yield center
        for cuts in (0.5,self.cuts):
            band = ((prob>cuts)*self.idx).amax(-1)
            yield center.clamp(self.limits[band], self.limits[band+1]-1)


@torch.inference_mode()
def validation(model, rules, x, y):
    model.eval()
    scores = {}
    nums = [[],[],[]]
    loss = [[],[],[]]
    for vx,vy in zip(x.split(2),y.split(2)):
        for k,arr in enumerate(rules.forecasts(forward(model,vx))):
            nums[k].append(pool(arr,vy).sum(0))
            loss[k].append((arr.double()-vy).square().sum())
    for k, name in enumerate(SYSTEMS):
        record = metrics(sum(nums[k]).cpu().numpy(),float(sum(loss[k])),len(y))
        scores[name] = {i:record[i] for i in ("score","mse")}
    return scores


def train(config, datasets, out):
    start = time.monotonic()
    pilot = datasets/"pilot"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model,cfg = network(config)
    model.cuda()
    rules = Decisions()
    data = read(pilot/"manifest.json")["splits"]
    if len(data["train"])!=576 or len(data["dev"])!=32:
        raise ValueError("Wrong labels")
    x,y = load(pilot,"train",data["train"])
    vx,vy = load(pilot,"dev",data["dev"])
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["wd"])
    micro,batch = cfg["micro_batch_size"],cfg["total_batch_size"]
    steps = cfg["max_epochs"]*(len(x)//batch)
    warm = round(steps*cfg["warmup_percentage"])
    run = dict(config=sha(config), manifest=sha(pilot/"manifest.json"), program=sha(Path(__file__)),
               seed=0,weights=WEIGHTS, cuts=CUTS, torch=str(torch.__version__), numpy=np.__version__,
               device=torch.cuda.get_device_name(), optimizer=cfg, epochs=[],
               parameters=sum(v.numel() for v in model.parameters()))
    i,best,chosen = 0,-1,0
    for epoch in range(1,cfg["max_epochs"]+1):
        model.train()
        epoch_loss = torch.zeros((),device="cuda")
        for ids in rng.permutation(len(x)).reshape(-1,batch):
            rate=cfg["lr"]*lr_factor(i,steps,warm,cfg["min_lr_ratio"])
            opt.param_groups[0]["lr"]=rate
            opt.zero_grad(set_to_none=True)
            for idx in torch.as_tensor(ids,device="cuda").split(micro):
                loss=rules.loss(forward(model,x[idx]),y[idx])*(micro/batch)
                loss.backward()
                epoch_loss+=loss.detach()
            nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip_val"],error_if_nonfinite=True)
            opt.step()
            i+=1
            if i==1:
                print("First step",float(epoch_loss),torch.cuda.max_memory_allocated(),flush=True)
        val=validation(model,rules,vx,vy)
        if val["joint_rule"]["score"]>best:
            torch.save(model.state_dict(),out/"best.pt")
            best,chosen=val["joint_rule"]["score"],epoch
        record=dict(epoch=epoch,training_loss=float(epoch_loss)/(len(x)//batch),lr=rate,
                    dev=val,elapsed_s=round(time.monotonic()-start,2))
        run["epochs"].append(record)
        run.update(chosen=chosen,max_bytes=torch.cuda.max_memory_allocated())
        dump(out/"training.json",run)
        print(record,flush=True)
        if epoch-chosen>=cfg["early_stop_patience"]:
            break
    run.update(best_checkpoint=sha(out/"best.pt"))
    dump(out/"training.json",run)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("config","datasets","out"):
        cli.add_argument("--"+k,required=True,type=Path)
    a=cli.parse_args()
    a.out.mkdir(parents=True)
    train(**vars(a))
