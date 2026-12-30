"""Pair SEVIR refits and neural controls. Write aggregate statistics only."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from audit import EVENTS, MANIFESTS, N, PLAN, check, digest, read, sha
from reduce import ARCHIVED, FLOW, PIXELS, SCORER, SOURCE, TRIALS, check_metrics, score


HERE = Path(__file__).resolve().parent
SEED, REPS = 20261230, 4000
ORDERED_IDS = 'ffe518f1212e6dbd1b3d5713d193b1c6f81dc5c788806bc9aa5e13fd440c8eab'
FITS = ('A0', 'A1', 'A2', 'B0', 'C0')
READOUTS = ('calibrated', 'rule')
METRICS = ('csi_m', 'mse')
SOURCES = dict(solver=SOURCE, flow=FLOW, scorer=SCORER, historical_A_forecasts=ARCHIVED)


def validate(ids, parts, target):
    check(digest(ids.tolist()) == ORDERED_IDS, 'Mismatched or reordered events')
    check(parts.shape == (N, 19) and np.issubdtype(parts.dtype, np.integer),
          'Expected integer per-event statistics')
    check(parts.min() >= 0 and parts.max() <= PIXELS * 255**2, 'Invalid counts or error')
    hmf = parts[:, :-1].reshape(N, 6, 3)
    check((hmf.sum(2) <= PIXELS).all(), 'More hits, misses and false alarms than pixels')
    truth = hmf[:, :, 0] + hmf[:, :, 1]
    pred = hmf[:, :, 0] + hmf[:, :, 2]
    for a in (hmf[:, :, 0], truth, pred):
        check((a[:, :-1] >= a[:, 1:]).all(), 'Non-nested thresholds')
    if target is not None:
        np.testing.assert_array_equal(truth, target)
    return truth


def load_inputs(solver, neural, partial):
    data = read(solver / 'audit.json')
    check(data['plan_sha256'] == PLAN and data['manifests'] == MANIFESTS
          and data['events_sha256'] == EVENTS, 'Unexpected draw or event audit')
    receipts, controls, parts, missing = {}, {}, {}, []
    target = None
    for key, name in TRIALS.items():
        path = solver / (key + '.json')
        if partial and not path.exists():
            missing.append(key)
            continue
        item = read(path)
        draw = key if key in MANIFESTS else 'A192'
        check(item['trial'] == name and item['manifest_sha256'] == MANIFESTS[draw],
              'Inconsistent run or manifest')
        path = path.with_suffix('.npz')
        check(sha(path) == item['events_file_sha256'], 'Altered solver counts')
        with np.load(path, allow_pickle=False) as f:
            parts[key] = f['parts']
            target = validate(f['ids'], parts[key], target)
        receipts[key] = item
    check(receipts, 'Expected at least one solver')
    for field in ('solver_image', 'judge_image'):
        check(len({r[field] for r in receipts.values()}) == 1, 'Inconsistent replay images')
    for run in FITS:
        root = neural / run
        if partial and not (root / 'metrics.json').exists():
            missing.append(run)
            continue
        stats = read(root / 'metrics.json')
        training = read(root / 'training.json')
        check(stats['manifest'] == training['manifest'] == MANIFESTS[run[0] + '192']
              and stats['events_sha256'] == EVENTS, 'Wrong neural data')
        check(stats['events'] == sha(root / 'events.npz')
              and stats['training'] == sha(root / 'training.json'), 'Neural receipts changed')
        history = training['epochs']
        check(training['run'] == stats['run'] == run and training['seed'] == int(run[1])
              and [h['epoch'] for h in history] == list(range(1, 101)), 'Wrong fit or budget')
        with np.load(root / 'events.npz', allow_pickle=False) as f:
            for readout in READOUTS:
                best = max(history, key=lambda h: h['dev'][readout]['score'])['epoch']
                check(stats['chosen'][readout] == training['chosen'][readout] == best,
                      'Unexpected development selection')
                key = run + '_' + readout
                parts[key] = f[readout]
                validate(f['ids'], parts[key], target)
                check_metrics(parts[key], stats['systems'][readout])
        controls[run] = dict(metrics_sha256=sha(root / 'metrics.json'),
                             training_sha256=stats['training'], events_file_sha256=stats['events'],
                             epoch={k: stats['chosen'][k] for k in READOUTS})
    return parts, dict(data=data, solver=receipts, neural=controls, missing=missing)


def contrasts(grades):
    """Accept either scalar pairs or whole bootstrap trajectories for each system."""
    result = {}

    def compare(name, left, right, source):
        if left in source and right in source:
            result[name] = source[left] - source[right]

    def average(name, keys):
        if all(k in result for k in keys):
            result[name] = np.mean([result[k] for k in keys], axis=0)

    for left, right in (('repeat', 'A192'), ('A192', 'flow'), ('B192', 'B64'), ('C192', 'C64'),
                        ('C64', 'B64'), ('C192', 'B192'), ('B192', 'A192'), ('C192', 'A192')):
        compare(left + '_minus_' + right, left, right, grades)
    average('BC_mean_192_minus_64', ['B192_minus_B64', 'C192_minus_C64'])
    for readout in READOUTS:
        def gap(run):
            return 'gap_' + readout + '_' + run

        for run in FITS:
            compare(gap(run), run[0] + '192', run + '_' + readout, grades)
        average(gap('A_mean'), [gap(run) for run in ('A0', 'A1', 'A2')])
        average(gap('BC_mean'), [gap(run) for run in ('B0', 'C0')])
        compare(gap('BC_mean_minus_A0'), gap('BC_mean'), gap('A0'), result)
    return result


def bootstrap(parts):
    """Recompute pooled ratios with one shared integer multiplicity per test event."""
    matrix = np.stack(list(parts.values()), axis=1).reshape(N, -1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(N, size=(REPS, N))
    weights = np.stack([np.bincount(row, minlength=N) for row in indices])
    pooled = np.vstack([matrix.sum(axis=0), weights @ matrix])
    values = score(pooled.reshape(REPS + 1, len(parts), 19))
    return {key: values[:, i] for i, key in enumerate(parts)}


def summarize(values):
    result = {}
    for name, samples in values.items():
        bounds = np.percentile(samples[1:], [2.5, 97.5], axis=0, method='linear')
        result[name] = dict(zip(METRICS, np.vstack([samples[0], bounds]).T.tolist()))
    return result


def matches(receipts):
    hashes = {'archive': ARCHIVED, **{k: v['predictions_sha256'] for k, v in receipts.items()}}
    return {a + '_vs_' + b: hashes[a] == hashes[b]
            for a, b in [('A192', 'archive'), ('repeat', 'archive'), ('A192', 'repeat')]
            if a in hashes and b in hashes}


def analyze(solver, neural, partial):
    parts, receipts = load_inputs(solver, neural, partial)
    values = bootstrap(parts)
    return dict(analysis_plan_sha256=sha(HERE / 'PLAN.md'), events=N, draws=REPS, seed=SEED,
                estimate_order=['point', 'event_p025', 'event_p975'],
                sources_sha256=SOURCES,
                **receipts, identical_forecasts=matches(receipts['solver']),
                totals={key: arr.sum(axis=0).tolist() for key, arr in parts.items()},
                grades=summarize(values), contrasts=summarize(contrasts(values)))


def verify(summary, receipts=None):
    """Reconstruct every public point estimate from totals. Intervals need private events."""
    check(summary['analysis_plan_sha256'] == sha(HERE / 'PLAN.md')
          and (summary['events'], summary['draws'], summary['seed']) == (N, REPS, SEED),
          'Inconsistent plan or sampling protocol')
    data = summary['data']
    check(data['plan_sha256'] == PLAN and data['manifests'] == MANIFESTS
          and data['events_sha256'] == EVENTS, 'Wrong data audit')
    check(summary['sources_sha256'] == SOURCES, 'Unexpected source or historical forecasts')
    check(matches(summary['solver']) == summary['identical_forecasts'], 'Wrong repeat result')
    if summary['identical_forecasts'].get('A192_vs_repeat'):
        check(summary['grades']['A192'] == summary['grades']['repeat'], 'Repeat differs')
    present = set(summary['solver']) | set(summary['neural'])
    check(set(summary['solver']) <= set(TRIALS) and set(summary['neural']) <= set(FITS)
          and set(summary['missing']) == (set(TRIALS) | set(FITS)) - present,
          'Inconsistent condition status')
    for key, run in summary['solver'].items():
        draw = key if key in MANIFESTS else 'A192'
        check(run['trial'] == TRIALS[key] and run['manifest_sha256'] == MANIFESTS[draw],
              'Incorrect solver condition')
    keys = set(summary['solver']) | {r + '_' + k for r in summary['neural'] for k in READOUTS}
    check(set(summary['totals']) == keys, 'Missing systems')
    target, grades = None, {}
    for key, values in summary['totals'].items():
        raw = np.array(values)
        check(raw.shape == (19,) and np.issubdtype(raw.dtype, np.integer)
              and raw.min() >= 0 and raw.max() <= N*PIXELS*255**2, 'Invalid totals')
        hmf = raw[:-1].reshape(6, 3)
        truth = hmf[:, :2].sum(1)
        if target is not None:
            np.testing.assert_array_equal(truth, target)
        target = truth
        grades[key] = score(raw)
    if receipts:
        for run, item in summary['neural'].items():
            root = receipts / run
            check(sha(root / 'metrics.json') == item['metrics_sha256']
                  and sha(root / 'training.json') == item['training_sha256'], 'Neural receipt changed')
            stats = read(root / 'metrics.json')
            check(stats['events'] == item['events_file_sha256']
                  and stats['manifest'] == MANIFESTS[run[0] + '192'], 'Neural inputs disagree')
            for name in READOUTS:
                check(item['epoch'][name] == stats['chosen'][name], 'Selection changed')
                raw = np.array(summary['totals'][run + '_' + name])
                check_metrics(raw[None, :], stats['systems'][name])
    for section, expected in [('grades', grades), ('contrasts', contrasts(grades))]:
        actual = summary[section]
        check(actual.keys() == expected.keys(), 'Wrong set of comparisons')
        for key, point in expected.items():
            row = np.array([actual[key][k] for k in METRICS])
            check(row.shape == (2, 3) and np.isfinite(row).all() and (row[:, 1] <= row[:, 2]).all(),
                  'Invalid interval format')
            np.testing.assert_allclose(row[:, 0], point, rtol=1e-12, atol=1e-14)
    print('Checked', len(grades), 'grades and', len(summary['contrasts']), 'contrast estimates')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--check', type=Path, help='Verify public point estimates only')
    parser.add_argument('--receipts', type=Path, help='Also check neural input receipts with --check')
    parser.add_argument('--solver', type=Path, help='Private output from reduce.py')
    parser.add_argument('--neural', type=Path, help='Directory containing A0, A1, A2, B0 and C0')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--partial', action='store_true', help='List missing trials and omit their contrasts')
    args = parser.parse_args()
    if args.check:
        report = read(args.check)
        check(args.partial or not report['missing'], 'Missing runs. Use --partial for a subset.')
        verify(report, args.receipts)
    else:
        if not all((args.solver, args.neural, args.out)):
            parser.error('Specify --solver, --neural and --out')
        result = analyze(args.solver, args.neural, args.partial)
        verify(result)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
