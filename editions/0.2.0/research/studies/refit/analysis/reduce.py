"""Recount the seven CPU replays from uint8 forecasts without calling the native scorer."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

import numpy as np

from audit import EVENTS, MANIFESTS, N, PLAN, array, check, data_root, digest, read, sha


THRESHOLDS = (16, 74, 133, 160, 181, 219)
PIXELS = 12 * 384**2
SCORER = 'afd8af1fd70a6826907b9806eec43ed1681f314f8d15fb9e9a8cbee58af569fc'
SOURCE = '80940ac3e169a6d681ecca8c4ae5c0c8fded3b561a3b4058a93e6a12df9c542d'
FLOW = 'f84e049605c863a951d067334c9a42218ba476222d620f27de8a13f21369de9f'
ARCHIVED = 'a5de745f04a48d1c81dd0407bd0331ce3e77bbc04d3853bcc447f2f111c50dde'
TRIALS = {'A192': 'rain-01', 'repeat': 'rain-repeat', 'flow': 'rain-base',
          **{k: 'rain-refit' + k for k in ('B64', 'B192', 'C64', 'C192')}}


def counts(pred, truth):
    """A hit at cutoff c occurs if and only if min(forecast, truth) >= c."""
    def survival(a):
        h = np.stack([np.bincount(frame.ravel(), minlength=256) for frame in a])
        return h[:, ::-1].cumsum(1)[:, ::-1][:, THRESHOLDS].T

    hits = survival(np.minimum(pred, truth))
    hmf = np.stack([hits, survival(truth) - hits, survival(pred) - hits], axis=2)
    sse = np.square(pred.astype(np.int32) - truth).sum(dtype=np.int64)
    return hmf, sse


def score(parts, n=N):
    """Last axis holds six hit/miss/false alarm triples and a raw squared-error sum."""
    nums = parts[..., :-1].reshape(*parts.shape[:-1], 6, 3)
    csi = nums[..., 0] / (nums.sum(-1) + 1e-4)
    mse = parts[..., -1] / (255**2 * n * PIXELS)
    return np.stack([csi.mean(-1), mse], axis=-1)


def check_metrics(parts, stats):
    check(stats['metric'] == 'CSI-M' and stats['n'] == N, 'Wrong test scope')
    total = parts.sum(0)
    native = np.asarray(stats['counts_by_threshold_lead_hmf'])
    check(native.shape == (6, 12, 3), 'Wrong count shape')
    np.testing.assert_array_equal(native.sum(1).ravel(), total[:-1])
    check(stats['sse_vil'] == total[-1], 'Squared error mismatch')
    np.testing.assert_allclose(score(total), [stats['score'], stats['mse']], rtol=1e-12)
    hmf = total[:-1].reshape(6, 3)
    np.testing.assert_allclose(hmf[:, 0] / (hmf.sum(1) + 1e-4),
                               [stats['csi'][str(t)] for t in THRESHOLDS], rtol=1e-12)


def check_receipt(key, trial, draw):
    run = read(trial / 'run.json')
    check(run['status'] == 'scored' and run['task'] == 'rain', f'{key} is not a scored replay')
    check(run['manifest_sha256'] == sha(trial / 'manifest.json') == MANIFESTS[draw],
          'Different replay manifest')
    check(run['evaluator_sha256']['score.py'] == SCORER, 'Unexpected scorer')
    check(digest(run['source_sha256']) == (FLOW if key == 'flow' else SOURCE), 'Source changed')
    check([q['phase'] for q in run['steps']] == ['solve', 'score'], 'Wrong stage order')
    for step, kind, seconds in zip(run['steps'], ('solver_image', 'judge_image'), (3600, 1800)):
        check(step['exit'] == 0 and not step['timeout'] and not step['oom'], 'Unsuccessful stage')
        check(step['cpus'] == 4 and step['memory'] == '16g' and step['limit_s'] == seconds
              and step['image'] == run[kind], 'Replay budget or image mismatch')
    return run


def reduce_trial(key, data, results, out):
    draw = key if key in MANIFESTS else 'A192'
    root, trial = data_root(data, draw), results / TRIALS[key]
    run = check_receipt(key, trial, draw)
    check(sha(root / 'manifest.json') == MANIFESTS[draw], 'Changed data manifest')
    rows = sorted(read(root / 'manifest.json')['splits']['test'], key=lambda r: r['id'])
    ids = [r['id'] for r in rows]
    check(len(rows) == len(set(ids)) == N, 'Expected distinct events')
    hashes = read(trial / 'predictions.sha256.json')
    check({r['name'] for r in rows} == set(hashes) == {p.name for p in (trial / 'predictions').iterdir()},
          'Wrong prediction set')
    stats = read(trial / 'metrics.json')
    check(stats['split'] == 'test' and stats['events_sha256'] == EVENTS
          and stats['scale'] == 'pilot' and stats['fold'] == 0, 'Wrong test sample')
    by_lead = np.zeros((6, 12, 3), np.int64)
    parts = np.empty((N, 19), np.int64)
    for i, row in enumerate(rows):
        name = row['name']
        pred = trial / 'predictions' / name
        check(sha(pred) == hashes[name], 'Prediction changed')
        hmf, sse = counts(array(pred, 12), array(root / 'private' / name, 12))
        by_lead += hmf
        parts[i, :-1], parts[i, -1] = hmf.sum(1).ravel(), sse
    np.testing.assert_array_equal(by_lead, stats['counts_by_threshold_lead_hmf'])
    check_metrics(parts, stats)
    solve = run['steps'][0]
    receipt = dict(trial=TRIALS[key], manifest_sha256=MANIFESTS[draw],
                   run_sha256=sha(trial / 'run.json'), metrics_sha256=sha(trial / 'metrics.json'),
                   predictions_sha256=digest(hashes), solver_image=run['solver_image'],
                   judge_image=run['judge_image'], solve_wall_s=solve['elapsed_s'],
                   solve_cpu_s=solve['usage'].get('cpu_s'))
    if key != 'flow':
        log = re.search(r'Training forest \((\d+), 351\) (\d+)', solve['output'])
        check(log and int(log[2]) == 64, 'Unexpected forest size')
        receipt.update(training_rows=int(log[1]), trees=int(log[2]))
    path = out / (key + '.npz')
    np.savez_compressed(path, ids=ids, parts=parts)
    receipt['events_file_sha256'] = sha(path)
    (out / (key + '.json')).write_text(json.dumps(receipt, indent=2) + '\n')
    print(key, 'verified', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for field in ('data', 'results', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--trials', nargs='+', choices=TRIALS, default=list(TRIALS))
    args = parser.parse_args()
    audit = read(args.out / 'audit.json')
    check(audit['plan_sha256'] == PLAN and audit['manifests'] == MANIFESTS
          and audit['events_sha256'] == EVENTS, 'Unexpected input audit')
    for key in args.trials:
        reduce_trial(key, args.data, args.results, args.out)
