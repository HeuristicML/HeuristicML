"""Identity, manifests and selection checks. No Torch or GPU required."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HISTORICAL = ROOT / 'runs/diagnostics/earthformer'
PILOT = '9cfc1f7761da12d1cd613ba05168de9cf29e1efd2d024133882d621d8547d8eb'
DRAWS = {'A': PILOT,
         'B': '4a3a23c021743cef42299d65a490f93d82cb2bea6baf07809fcdb0da2cc1fa4d',
         'C': '52c5063fdd0a8cd8e2033a6c6d9880cf527a9671f3fe82b23825de89c010cc8d'}
TEST_EVENTS = '99981d56ba9d6bced56e8ca1689c507ec1fcb7d752523c21fd87ffdae3413439'
RUNS = ('A0', 'A1', 'A2', 'B0', 'C0')
READOUTS = ('mean', 'half', 'rule', 'calibrated')
ON_RULE = ('rule_epoch_mean', 'rule_epoch_half', 'rule_epoch_calibrated')
EPOCHS = 100


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def sources():
    paths = [HERE / n for n in ('PLAN.md', 'protocol.py', 'fit.py', 'calibrate.py')]
    paths.extend(HISTORICAL / n for n in ('joint.py', 'train.py', 'evaluate.py'))
    paths.append(ROOT / 'tasks/rain/score.py')
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def labels(dataset, run):
    if run not in RUNS or sha(dataset / 'manifest.json') != DRAWS[run[0]]:
        raise ValueError('Unexpected cell or data manifest')
    splits = read(dataset / 'manifest.json')['splits']
    events = sorted((r['id'], r['event_sha256']) for r in splits['test'])
    if (len(splits['train']) != 576 or len(splits['dev']) != 32 or len(events) != 256
            or hashlib.sha256(json.dumps(events).encode()).hexdigest() != TEST_EVENTS):
        raise ValueError('Unexpected split')
    return splits


def choose(history):
    # max keeps the earliest index for ties.
    return {name: max(history, key=lambda e: e['dev'][name]['score'])['epoch']
            for name in READOUTS}


def verify_fit(info):
    run = info['run']
    if (run not in RUNS or info['seed'] != int(run[1]) or info['manifest'] != DRAWS[run[0]]
            or info['sources'] != sources() or info['parameters'] != 8659779
            or info['updates'] != EPOCHS * 18 or info['epochs'][-1]['epoch'] != EPOCHS
            or [row['epoch'] for row in info['epochs']] != list(range(1, EPOCHS + 1))
            or choose(info['epochs']) != info['chosen']
            or set(info['checkpoints']) != {str(i) for i in info['chosen'].values()}):
        raise ValueError('Incomplete, inconsistent or modified fit')
