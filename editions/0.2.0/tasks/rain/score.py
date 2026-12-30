"""SEVIR Earthformer CSI-M (mode 0). No participant code runs in this process."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

THRESHOLDS = (16, 74, 133, 160, 181, 219)
SHAPE = (12, 384, 384)
EPS = 1e-4


def load_forecast(path):
    # Read and check the fixed-size numeric array header before allocating data.
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'expected an ordinary file: {path.name}')
    with path.open('rb') as f:
        fmt = np.lib.format
        version = fmt.read_magic(f)
        if version not in ((1, 0), (2, 0)):
            raise ValueError('expected numeric .npy v1 or v2')
        reader = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, fortran, dtype = reader(f)
        if shape != SHAPE or dtype.newbyteorder('=') not in (np.uint8, np.float32, np.float64):
            raise ValueError(f'invalid shape or dtype: {path.name}')
        if path.stat().st_size != f.tell() + np.prod(SHAPE) * dtype.itemsize:
            raise ValueError(f'invalid file length: {path.name}')
        y = np.fromfile(f, dtype=dtype).reshape(SHAPE, order='F' if fortran else 'C')
    if not (0 <= y.min() and y.max() <= 255):
        raise ValueError(f'invalid VIL values: {path.name}')
    return y


def counts(pred, truth):
    """Return exact integer counts, indexed by threshold, lead and hit/miss/false alarm."""
    result = np.empty((len(THRESHOLDS), truth.shape[0], 3), dtype=np.int64)
    for i, threshold in enumerate(THRESHOLDS):
        p, t = pred >= threshold, truth >= threshold
        hits = (p & t).sum(axis=(1, 2))
        result[i, :, 0] = hits
        result[i, :, 1] = t.sum(axis=(1, 2)) - hits
        result[i, :, 2] = p.sum(axis=(1, 2)) - hits
    return result


def csi(nums):
    return nums[..., 0] / (nums.sum(axis=-1) + EPS)


def metrics(nums, sse, n):
    values = csi(nums.sum(axis=1))
    return dict(score=float(values.mean()), metric='CSI-M', n=n,
                csi={str(k): float(v) for k, v in zip(THRESHOLDS, values)},
                csi_m_by_lead_minutes={str(5*i): float(v) for i, v in
                                       enumerate(csi(nums).mean(axis=0), 1)},
                mse=float(sse / (255.0**2 * n * np.prod(SHAPE))),
                sse_vil=float(sse), counts_by_threshold_lead_hmf=nums.tolist())


def example(name, pred, truth, history, nums):
    # Show a complete +5...+60 min forecast along the most intense observed pixel.
    y, x = np.unravel_index(history[-1].argmax(), history[-1].shape)
    return dict(id=name, row=int(y), column=int(x), history=history[:, y, x].tolist(),
                prediction=pred[:, y, x].tolist(), gold=truth[:, y, x].tolist(),
                csi_m=float(csi(nums.sum(axis=1)).mean()),
                mae_vil=float(np.abs(pred.astype(float) - truth).mean()))


def score(root, pred, split='test'):
    manifest = json.loads((root / 'manifest.json').read_text())
    rows = manifest['splits'][split]
    names = {r['name'] for r in rows}
    if not names or len(names) != len(rows) or names != {p.name for p in pred.iterdir()}:
        raise ValueError('provide one .npy forecast per input, with exactly matching filenames')
    target = root / 'private' if split == 'test' else root / 'dev/target'
    totals = np.zeros((len(THRESHOLDS), SHAPE[0], 3), dtype=np.int64)
    sse, examples = 0., []
    for name in sorted(names):
        y = load_forecast(pred / name)
        truth = np.load(target / name, allow_pickle=False)
        if truth.shape != SHAPE or truth.dtype != np.uint8:
            raise ValueError('invalid target')
        nums = counts(y, truth)
        totals += nums
        sse += np.square(y.astype(np.float64) - truth).sum()
        if len(examples) < 4:
            history = np.load(root / split / 'input' / name, allow_pickle=False)
            examples.append(example(name, y, truth, history, nums))
    result = metrics(totals, sse, len(names))
    events = sorted((r['id'], r['event_sha256']) for r in rows)
    result.update(split=split, scale=manifest['scale'], fold=manifest['fold'],
                  events_sha256=sha256(json.dumps(events).encode()).hexdigest())
    return result, examples


def aggregate(paths):
    parts = [json.loads(path.read_text()) for path in paths]
    keys = ('scale', 'n', 'events_sha256')
    if (len(parts) != 3 or {p['fold'] for p in parts} != {0, 1, 2}
            or any(p['split'] != 'test' or p['metric'] != 'CSI-M' for p in parts)
            or len({tuple(p[k] for k in keys) for p in parts}) != 1):
        raise ValueError('expected three distinct test folds for identical SEVIR events')
    nums = np.sum([p['counts_by_threshold_lead_hmf'] for p in parts], axis=0)
    result = metrics(nums, sum(p['sse_vil'] for p in parts), sum(p['n'] for p in parts))
    result.update(split='test', scale=parts[0]['scale'], folds=[0, 1, 2],
                  events_sha256=parts[0]['events_sha256'])
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--root', type=Path)
    cli.add_argument('--pred', type=Path)
    cli.add_argument('--split', choices=('dev', 'test'), default='test')
    cli.add_argument('--aggregate', nargs=3, type=Path, metavar='METRICS_JSON')
    args = cli.parse_args()
    if args.aggregate:
        result = aggregate(args.aggregate)
        examples = []
        for path in args.aggregate:
            samples = path.with_name('examples.json')
            if samples.exists():
                examples.extend(json.loads(samples.read_text())[:2])
    elif args.root and args.pred:
        result, examples = score(args.root, args.pred, args.split)
    else:
        cli.error('specify --root and --pred or --aggregate')
    args.out.mkdir(exist_ok=True, parents=True)
    for key, data in [('metrics', result), ('examples', examples)]:
        (args.out / f'{key}.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print(f"CSI-M {result['score']:.7f}  MSE {result['mse']:.7f}  n={result['n']}")
