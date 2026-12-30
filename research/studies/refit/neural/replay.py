"""Dev-only diagnosis of constructing the module under torch.inference_mode."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from fit import (Decisions, THRESHOLDS, dump, environment, forecast, forward, load,
                 metrics, network, pool, validate)
from grade import load_epoch
from protocol import labels, read, sha, verify_fit


@torch.inference_mode()
def frozen(model, x, y, cuts):
    logits = torch.cat([forward(model, batch) for batch in x.split(2)])
    pred = forecast(logits, THRESHOLDS, cuts)
    nums = sum(pool(p, t).sum(0) for p, t in zip(pred.split(2), y.split(2)))
    record = metrics(nums.cpu().numpy(), float((pred.double() - y).square().sum()), len(y))
    return {key: record[key] for key in ('score', 'mse')}


def diagnose(dataset, config, out):
    info = read(out / 'training.json')
    verify_fit(info)
    splits = labels(dataset, info['run'])
    if sha(config) != info['config'] or environment() != info['environment']:
        raise ValueError('Different replay environment')
    x, y = load(dataset, 'dev', splits['dev'])
    rules = Decisions()
    record = dict(run=info['run'], program=sha(__file__), training=sha(out / 'training.json'),
                  seed=info['seed'], batch_size=2, dev_windows=len(x), modes={})
    for name, enabled in [('inference_construction', True), ('ordinary_construction', False)]:
        torch.manual_seed(info['seed'])
        with torch.inference_mode(enabled):
            model, _ = network(config)
            model.cuda().eval()
        results = {}
        for key in info['checkpoints']:
            epoch = int(key)
            with torch.inference_mode(enabled):
                load_epoch(out, epoch, info, model)
            state = torch.load(out / f'epoch-{epoch}.pt', map_location='cpu', weights_only=True)
            for param, value in model.state_dict().items():
                if not torch.equal(value.cpu(), state[param]):
                    raise ValueError('Weight mismatch')
            dev, cuts = validate(model, rules, x, y)
            ref = info['epochs'][epoch - 1]
            fixed = frozen(model, x, y, ref['cuts'])
            delta = np.abs(np.asarray(cuts) - ref['cuts'])
            diff = {s: {metric: dev[s][metric] - ref['dev'][s][metric] for metric in dev[s]}
                    for s in dev}
            diff['frozen'] = {k: v - ref['dev']['calibrated'][k] for k, v in fixed.items()}
            results[key] = dict(max_abs_cut_delta=round(float(delta.max()), 3),
                                changed_cuts=int(np.count_nonzero(delta)), delta=diff)
            print(info['run'], name, epoch, results[key], flush=True)
        record['modes'][name] = results
        del model
    dump(out / 'replay.json', record)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('dataset', 'config', 'out'):
        cli.add_argument('--' + name, required=True, type=Path)
    diagnose(**vars(cli.parse_args()))
