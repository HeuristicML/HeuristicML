"""Grade frozen independent and same-checkpoint readouts on the 256 pilot windows."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

from fit import (CUTS, WEIGHTS, Decisions, dump, environment, forecasts, forward, load,
                 metrics, network, pool, validate)
from protocol import (ON_RULE, READOUTS, TEST_EVENTS, labels, read, sha, verify_fit)
from score import counts


def assignments(chosen):
    """Map one forward pass at a selected epoch to all applicable measurements."""
    jobs = defaultdict(dict)
    for name in READOUTS:
        jobs[chosen[name]][name] = name
    for name in ON_RULE:
        jobs[chosen['rule']][name] = name.removeprefix('rule_epoch_')
    return jobs


def load_epoch(out, epoch, info, model):
    path = out / f'epoch-{epoch}.pt'
    if sha(path) != info['checkpoints'][str(epoch)]:
        raise ValueError('Checkpoint changed')
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    model.eval()


def summarize(pred, truth):
    arr = pred.to(torch.uint8)
    if not torch.equal(arr.float(), pred):
        raise ValueError('Forecast outside the expected integer code range')
    result = []
    # Use the benchmark NumPy scorer on *every* forecast. Cross-check on device.
    gpu_counts = pool(arr, truth).cpu().numpy()
    for p, y, reference in zip(arr.cpu().numpy(), truth.cpu().numpy(), gpu_counts):
        nums = counts(p, y)
        np.testing.assert_array_equal(nums, reference)
        sse = np.square(p.astype(np.int32) - y).sum(dtype=np.int64)
        result.append((nums, sse))
    return result


def grade(dataset, config, out):
    start = time.monotonic()
    if (out / 'metrics.json').exists() or (out / 'events.npz').exists():
        raise FileExistsError('A grade already exists')
    info = read(out / 'training.json')
    verify_fit(info)
    splits = labels(dataset, info['run'])
    if (sha(config) != info['config'] or WEIGHTS != info['weights']
            or CUTS != info['rule_cuts'] or environment() != info['environment']):
        raise ValueError('Evaluation settings differ from fitting')
    # Match fit.py. Construct ordinary parameters and scope inference mode to
    # prediction. Constructing the module under inference mode changed dev
    # values in the first replay, which the exact check caught before testing.
    model, _ = network(config)
    model.cuda().eval()
    rules = Decisions()
    jobs = assignments(info['chosen'])
    dev_x, dev_y = load(dataset, 'dev', splits['dev'])
    for epoch in sorted(jobs):
        load_epoch(out, epoch, info, model)
        dev, cuts = validate(model, rules, dev_x, dev_y)
        record = info['epochs'][epoch - 1]
        if record['dev'] != dev or record['cuts'] != cuts:
            raise ValueError(f'Failed development replay at epoch {epoch}')
    result = dict(run=info['run'], manifest=info['manifest'], training=sha(out / 'training.json'),
                  program=sha(Path(__file__)), chosen=info['chosen'], events_sha256=TEST_EVENTS,
                  dev_replayed=sorted(jobs), systems={},
                  test_started_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    test = sorted(splits['test'], key=lambda r: r['id'])
    ids = [r['id'] for r in test]
    if len(set(ids)) != 256:
        raise ValueError('Repeated test event')
    x, y = load(dataset, 'test', test)
    data = {}
    for epoch, names in sorted(jobs.items()):
        load_epoch(out, epoch, info, model)
        cuts = info['epochs'][epoch - 1]['cuts']
        stats = defaultdict(list)
        for xx, yy in zip(x.split(2), y.split(2)):
            with torch.inference_mode():
                output = forward(model, xx)
            if not output.isfinite().all():
                raise FloatingPointError('Invalid test prediction')
            for name, pred in forecasts(rules, output, cuts):
                if name in names.values():
                    stats[name].extend(summarize(pred, yy))
        for label, name in names.items():
            nums, sse = map(np.asarray, zip(*stats[name]))
            if len(nums) != len(ids):
                raise ValueError('Incomplete coverage')
            data[label] = np.column_stack((nums.sum(2).reshape(len(ids), 18), sse))
            result['systems'][label] = metrics(nums.sum(0), sse.sum(), len(nums))
            print(info['run'], epoch, label, result['systems'][label]['score'], flush=True)
    np.savez_compressed(out / 'events.npz', ids=ids, **data)
    result.update(events=sha(out / 'events.npz'), elapsed_s=round(time.monotonic() - start, 2))
    dump(out / 'metrics.json', result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('dataset', 'config', 'out'):
        cli.add_argument('--' + key, required=True, type=Path)
    grade(**vars(cli.parse_args()))
