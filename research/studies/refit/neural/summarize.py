"""Verify public aggregate receipts, optionally recomputing paired event intervals."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

from protocol import HERE, ON_RULE, READOUTS, ROOT, RUNS, TEST_EVENTS, read, sha, verify_fit
sys.path.insert(0, str(ROOT / 'tasks/rain'))
from score import EPS, SHAPE, metrics

N, REPS, SEED = 256, 4000, 20261230
SYSTEMS = READOUTS + ON_RULE
CONTRASTS = [('calibrated', 'rule'), ('rule', 'mean'),
             ('rule_epoch_calibrated', 'rule'), ('rule', 'rule_epoch_mean')]


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_architecture():
    audit = read(HERE / 'architecture.json')
    need(sha(HERE / 'audit.py') == audit['program'], 'Architecture audit source changed')
    totals = dict(v1=8659677, joint=8659779, depth2=18031189, depth2_first_self=20398513)
    for key, total in totals.items():
        data = audit['counts'][key]
        need(data['total'] == total == sum(data['groups'].values()), 'Parameter mismatch')
    return audit['config']


def check_replay(path, freeze, receipt):
    """Verify the archived pre-test checksum record and dev-only diagnostic."""
    replay = read(path / 'replay.json')
    run = receipt['run']
    need(freeze['plan'] == sha(HERE / 'PLAN.md') and freeze['grade'] == receipt['program']
         and freeze['training'][run] == receipt['training'] == replay['training']
         and datetime.fromisoformat(freeze['checked_utc']) <
         datetime.fromisoformat(receipt['test_started_utc']), 'Invalid pre-test record')
    need(replay['program'] == sha(HERE / 'replay.py') and replay['run'] == run
         and replay['seed'] == int(run[1]) and replay['batch_size'] == 2
         and replay['dev_windows'] == 32, 'Wrong replay settings')
    modes = replay['modes']
    for name in ('inference_construction', 'ordinary_construction'):
        need(set(map(int, modes[name])) == set(receipt['dev_replayed']), 'Missing checkpoint')
    for row in modes['ordinary_construction'].values():
        need(row['changed_cuts'] == row['max_abs_cut_delta'] == 0 and
             all(v == 0 for scores in row['delta'].values() for v in scores.values()),
             'Ordinary construction did not exactly replay development decisions')
    return sha(path / 'replay.json')


def check_receipts(path, run, config):
    info = read(path / 'training.json')
    verify_fit(info)
    receipt = read(path / 'metrics.json')
    need(info['run'] == receipt['run'] == run and info['config'] == config, 'Wrong fit')
    need(receipt['manifest'] == info['manifest'] and receipt['events_sha256'] == TEST_EVENTS,
         'Different pilot labels or test event pool')
    need(receipt['training'] == sha(path / 'training.json')
         and receipt['program'] == sha(HERE / 'grade.py'), 'Training or scoring changed')
    need(receipt['chosen'] == info['chosen']
         and receipt['dev_replayed'] == sorted(set(info['chosen'].values())), 'Changed selection')
    for row in info['epochs']:
        cuts = np.asarray(row['cuts'])
        need(cuts.shape == (12, 6) and np.all((0 <= cuts) & (cuts <= 1)), 'Invalid cut')
        np.testing.assert_allclose(cuts * 1000, np.rint(cuts * 1000), rtol=0, atol=1e-10)
        need(set(row['dev']) == set(READOUTS) and all(
            0 <= d[k] <= 1 for d in row['dev'].values() for k in ('score', 'mse')),
            'Invalid development score')
    need(set(receipt['systems']) == set(SYSTEMS), 'Incomplete grading')
    truth = []
    for stats in receipt['systems'].values():
        hmf = np.asarray(stats['counts_by_threshold_lead_hmf'])
        need(hmf.shape == (6, 12, 3) and hmf.dtype.kind in 'iu'
             and (hmf >= 0).all() and hmf.sum(-1).max() <= N * SHAPE[1] * SHAPE[2],
             'Invalid pooled counts')
        need(0 <= stats['sse_vil'] <= N * np.prod(SHAPE) * 255**2, 'Invalid squared error')
        need(metrics(hmf, stats['sse_vil'], N) == stats, 'Native metrics disagree')
        truth.append(hmf[:, :, :2].sum(-1))
    need(all(np.array_equal(y, truth[0]) for y in truth), 'Different target counts')
    for alt in ON_RULE:
        name = alt.removeprefix('rule_epoch_')
        if info['chosen']['rule'] == info['chosen'][name]:
            need(receipt['systems'][name] == receipt['systems'][alt], 'Same epoch differs')
    return receipt, truth[0]


def score(parts):
    """Each final dimension contains six H/M/F triples followed by raw SSE."""
    hmf = parts[..., :-1].reshape(*parts.shape[:-1], 6, 3)
    csi = hmf[..., 0] / (hmf.sum(-1) + EPS)
    mse = parts[..., -1] / (N * int(np.prod(SHAPE)) * 255**2)
    return np.stack((csi.mean(-1), mse), axis=-1)


def event_bootstrap(path, receipt):
    need(sha(path) == receipt['events'], 'Different event records')
    with np.load(path, allow_pickle=False) as f:
        ids = f['ids'].tolist()
        need(len(ids) == N and sorted(set(ids)) == ids, 'Unsorted or repeated event ID')
        parts = np.stack([f[k] for k in SYSTEMS], axis=1)
    need(parts.shape == (N, len(SYSTEMS), 19) and parts.dtype == np.int64
         and (parts >= 0).all(), 'Invalid event counts')
    target = parts[..., :-1].reshape(N, len(SYSTEMS), 6, 3)[..., :2].sum(-1)
    need((target == target[:, :1]).all(), 'Per-event positive counts changed')
    for name, total in zip(SYSTEMS, parts.sum(0)):
        record = receipt['systems'][name]
        np.testing.assert_array_equal(total[:-1], np.array(
            record['counts_by_threshold_lead_hmf']).sum(1).ravel())
        need(total[-1] == record['sse_vil'], 'Per-event squared errors disagree')
        np.testing.assert_allclose(score(total), [record['score'], record['mse']], rtol=1e-13)
    draws = np.random.default_rng(SEED).integers(N, size=(REPS, N))
    weights = np.stack([np.bincount(row, minlength=N) for row in draws])
    sampled = score((weights @ parts.reshape(N, -1)).reshape(REPS, len(SYSTEMS), 19))
    return ids, target[:, 0], dict(zip(SYSTEMS, sampled.transpose(1, 0, 2)))


def contrasts(values):
    return {a + '_minus_' + b: values[a] - values[b] for a, b in CONTRASTS}


def summarize(records, events=None):
    result = dict(test_events=N, repetitions=REPS, seed=SEED, program=sha(Path(__file__)),
                  architecture=sha(HERE / 'architecture.json'), fits={})
    config = check_architecture()
    freeze = None
    if records == HERE / 'receipts' or (records / 'freeze.json').exists():
        freeze = read(records / 'freeze.json')
        result['freeze'] = sha(records / 'freeze.json')
    for run in RUNS:
        path = records / run
        receipt, truth = check_receipts(path, run, config)
        if run == RUNS[0]:
            base = truth
        np.testing.assert_array_equal(base, truth)
        values = {name: np.array([m['score'], m['mse']])
                  for name, m in receipt['systems'].items()}
        fit = dict(metrics=sha(path / 'metrics.json'), chosen=receipt['chosen'],
                   systems={k: dict(csi_m=float(v[0]), mse=float(v[1])) for k, v in values.items()},
                   differences={k: dict(csi_m=float(v[0]), mse=float(v[1]))
                                for k, v in contrasts(values).items()})
        if freeze:
            fit['replay'] = check_replay(path, freeze, receipt)
        if events:
            ids, target, samples = event_bootstrap(events / run / 'events.npz', receipt)
            if run == RUNS[0]:
                reference = ids, target
            need(ids == reference[0] and np.array_equal(target, reference[1]),
                 'Mismatched test events')
            intervals = {}
            for name, sample in contrasts(samples).items():
                bounds = np.percentile(sample, [2.5, 97.5], axis=0, method='linear').T
                intervals[name] = dict(csi_m=bounds[0].tolist(), mse=bounds[1].tolist())
            fit['paired_event_95pct'] = intervals
        result['fits'][run] = fit
    return result


def verify(result, reference):
    for run in RUNS:
        expected = reference['fits'][run].pop('paired_event_95pct')
        actual = result['fits'][run].pop('paired_event_95pct', None)
        need(set(expected) == set(reference['fits'][run]['differences']), 'Missing interval')
        for key, pair in expected.items():
            need(set(pair) == {'csi_m', 'mse'} and all(
                len(v) == 2 and -1 <= v[0] <= v[1] <= 1 for v in pair.values()), 'Invalid interval')
            if actual is not None:
                for metric, values in pair.items():
                    np.testing.assert_allclose(actual[key][metric], values, rtol=0, atol=1e-14)
    need(result == reference, 'Summary differs from receipts')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--records', type=Path, default=HERE / 'receipts')
    cli.add_argument('--events', type=Path, help='Local root containing RUN/events.npz')
    cli.add_argument('--out', type=Path, help='Write a new summary instead of checking the archive')
    args = cli.parse_args()
    data = summarize(args.records, args.events)
    if args.out:
        if not args.events:
            cli.error('Computing a new summary requires --events')
        with args.out.open('x') as f:
            f.write(json.dumps(data, indent=2, allow_nan=False) + '\n')
    else:
        verify(data, read(HERE / 'summary.json'))
    print('Verified five selections and 35 aggregate grades.'
          + (' Recomputed 20 event intervals for both metrics.' if args.events else
             ' Interval recomputation requires local event records.'))
