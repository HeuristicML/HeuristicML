"""Fit the SEVIR seven-output control. This process reads no test arrays."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

import einops
import numpy as np
import torch
import yaml

from calibrate import calibrate, forecast
from protocol import (DRAWS, EPOCHS, HISTORICAL, READOUTS, RUNS, choose, labels,
                      sha, sources, verify_fit)
sys.path.insert(0, str(HISTORICAL))
from joint import CUTS, WEIGHTS, Decisions, network
from train import THRESHOLDS, dump, forward, load, lr_factor, metrics, pool


def environment():
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, einops=einops.__version__, yaml=yaml.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device=torch.cuda.get_device_name(), precision=torch.get_float32_matmul_precision())


def forecasts(rules, output, cuts):
    yield from zip(READOUTS[:3], rules.forecasts(output))
    yield 'calibrated', forecast(output, THRESHOLDS, cuts)


@torch.inference_mode()
def validate(model, rules, x, y):
    model.eval()
    output = torch.cat([forward(model, x0) for x0 in x.split(2)])
    if not output.isfinite().all():
        raise FloatingPointError('Invalid development prediction')
    cuts = calibrate(output[..., :6], y, THRESHOLDS)
    dev = {}
    for name, pred in forecasts(rules, output, cuts):
        totals = sum(pool(p, t).sum(0) for p, t in zip(pred.split(2), y.split(2)))
        sse = float((pred.double() - y).square().sum())
        stat = metrics(totals.cpu().numpy(), sse, len(y))
        dev[name] = {k: stat[k] for k in ('score', 'mse')}
    return dev, cuts


def train(run, dataset, config, out):
    start = time.monotonic()
    splits = labels(dataset, run)
    out.mkdir(parents=True)
    seed = int(run[1])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, cfg = network(config)
    model.cuda()
    rules = Decisions()
    x, y = load(dataset, 'train', splits['train'])
    vx, vy = load(dataset, 'dev', splits['dev'])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    micro, batch = cfg['micro_batch_size'], cfg['total_batch_size']
    if (micro, batch, cfg['max_epochs']) != (2, 32, EPOCHS):
        raise ValueError('Incorrect training budget')
    steps = EPOCHS * (len(x) // batch)
    warm = round(steps * cfg['warmup_percentage'])
    history = []
    info = dict(run=run, seed=seed, manifest=DRAWS[run[0]], config=sha(config), sources=sources(),
                environment=environment(), optimizer={**cfg, 'early_stop': False},
                weights=WEIGHTS, rule_cuts=CUTS, epochs=history,
                parameters=sum(p.numel() for p in model.parameters()),
                initialized_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    print(run, info['manifest'], info['environment'], flush=True)
    i, saved = 0, set()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = torch.zeros((), device='cuda')
        for ids in rng.permutation(len(x)).reshape(-1, batch):
            rate = cfg['lr'] * lr_factor(i, steps, warm, cfg['min_lr_ratio'])
            opt.param_groups[0]['lr'] = rate
            opt.zero_grad(set_to_none=True)
            for idx in torch.as_tensor(ids, device='cuda').split(micro):
                loss = rules.loss(forward(model, x[idx]), y[idx]) * (micro / batch)
                loss.backward()
                epoch_loss += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip_val'],
                                           error_if_nonfinite=True)
            opt.step()
            i += 1
            if i == 1:
                print('First update', float(epoch_loss), torch.cuda.max_memory_allocated(), flush=True)
        dev, cuts = validate(model, rules, vx, vy)
        row = dict(epoch=epoch, training_loss=float(epoch_loss) / (len(x) // batch),
                   lr=rate, dev=dev, cuts=cuts, elapsed_s=round(time.monotonic() - start, 2))
        history.append(row)
        chosen = choose(history)
        needed = set(chosen.values())
        if epoch in needed:
            torch.save(model.state_dict(), out / f'epoch-{epoch}.pt')
        for old in saved - needed:
            (out / f'epoch-{old}.pt').unlink()
        saved = needed
        info.update(updates=i, chosen=chosen, max_bytes=torch.cuda.max_memory_allocated())
        dump(out / 'progress.json', info)
        print(run, epoch, row['elapsed_s'], row['training_loss'], dev, chosen, flush=True)
    info.update(checkpoints={str(e): sha(out / f'epoch-{e}.pt') for e in sorted(saved)},
                elapsed_s=round(time.monotonic() - start, 2))
    verify_fit(info)
    dump(out / 'training.json', info)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', required=True, choices=RUNS)
    for key in ('dataset', 'config', 'out'):
        cli.add_argument('--' + key, required=True, type=Path)
    train(**vars(cli.parse_args()))
