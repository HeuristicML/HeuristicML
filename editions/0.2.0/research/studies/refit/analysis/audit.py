"""Verify SEVIR refit manifests and materialized arrays on the evaluation host."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np


PLAN = '85e6d2b9e49baacf8fced6cc7e243a25f904f09994968ec92895c78660c19455'
MANIFESTS = {
    'A192': '9cfc1f7761da12d1cd613ba05168de9cf29e1efd2d024133882d621d8547d8eb',
    'B192': '4a3a23c021743cef42299d65a490f93d82cb2bea6baf07809fcdb0da2cc1fa4d',
    'B64': 'cd37ce2cf994cfa0f6b65be6144524674643b09ae3b816b4f53a430fbc814ac7',
    'C192': '52c5063fdd0a8cd8e2033a6c6d9880cf527a9671f3fe82b23825de89c010cc8d',
    'C64': '348b6c3410ca33caa23a87af9c8dcd11f255a88c8d9ace756171631cc4a18a29',
}
EVENTS = '99981d56ba9d6bced56e8ca1689c507ec1fcb7d752523c21fd87ffdae3413439'
N = 256


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def data_root(data, draw):
    return data / ('rain' if draw == 'A192' else 'rain-refit' + draw)


def array(path, length):
    check(path.is_file() and not path.is_symlink(), 'Expected a regular array')
    a = np.load(path, allow_pickle=False)
    check(a.shape == (length, 384, 384) and a.dtype == np.uint8, 'Expected VIL bytes')
    return a


def check_training(root, records):
    """Undo the three overlapping windows, then hash the original HWT storage order."""
    for i in range(0, len(records), 3):
        block = records[i:i + 3]
        check([r['start'] for r in block] == [0, 12, 24], 'Bad training offsets')
        for key in ('id', 'event_sha256'):
            check(len({r[key] for r in block}) == 1, 'Different events in a triple')
        parts = []
        for r in block:
            x = array(root / 'train/input' / r['name'], 13)
            y = array(root / 'train/target' / r['name'], 12)
            if not parts:
                parts.append(x)
            else:
                check(np.array_equal(x[0], parts[-2][-1]) and np.array_equal(x[1:], parts[-1]),
                      'Inconsistent overlapping training windows')
            parts.append(y)
        raw = np.concatenate(parts).transpose(1, 2, 0).tobytes()
        check(hashlib.sha256(raw).hexdigest() == block[0]['event_sha256'], 'Training bytes changed')


def changed_positions(small, large):
    """rain-01 seeds pixel sampling by lexicographic filename index."""
    order = sorted(r['name'] for r in small)
    positions = {name: i for i, name in enumerate(sorted(r['name'] for r in large))}
    return dict(shared_windows=len(order),
                changed_pixel_seeds=sum(positions[name] != i for i, name in enumerate(order)))


def audit(data):
    plan = data / 'refit-plan.json'
    check(sha(plan) == PLAN and read(plan)['pilot'] == MANIFESTS['A192'], 'Draw plan changed')
    fixed, heldout, unique, train_ids = {}, {}, {'id': set(), 'event_sha256': set()}, []
    nesting = {}
    for draw, fingerprint in MANIFESTS.items():
        root = data_root(data, draw)
        path = root / 'manifest.json'
        check(sha(path) == fingerprint, f'Unexpected manifest for {draw}')
        manifest = read(path)
        group, n = draw[0], int(draw[1:])
        splits = manifest['splits']
        train = splits['train']
        check(len(train) == n * 3, 'Wrong training size')
        if group != 'A':
            check(manifest['refit'] == dict(group=group, n=n, plan_sha256=PLAN), 'Unplanned fit')
            check([r['id'] for r in train[::3]] == read(plan)['event_groups'][group][:n],
                  'Training order differs from draw plan')
        if n == 192:
            fixed[group] = train
            train_ids.extend(r['id'] for r in train[::3])
        else:
            check(train == fixed[group][:3*n], 'Smaller draw is not nested')
            nesting[group] = changed_positions(train, fixed[group])
        for split, size in [('train', n), ('dev', 32), ('test', N)]:
            rows = splits[split]
            names = {r['name'] for r in rows}
            check(len(names) == len(rows) == (size*3 if split == 'train' else size), 'File count')
            if split != 'train':
                check(heldout.setdefault(split, rows) == rows, 'Different evaluation windows')
            if (split == 'train' and n == 192) or (split != 'train' and group == 'A'):
                for key in unique:
                    values = {r[key] for r in rows}
                    check(len(values) == size and unique[key].isdisjoint(values), f'Overlap in {key}')
                    unique[key].update(values)
            target = 'private' if split == 'test' else split + '/target'
            for folder in (split + '/input', target):
                path = root / folder
                check(not path.is_symlink() and {p.name for p in path.iterdir()} == names, 'File set')
                if split != 'train':
                    h = digest({name: sha(path / name) for name in sorted(names)})
                    check(heldout.setdefault(folder, h) == h, 'Held-out arrays changed')
        check_training(root, train)
        print('Verified', draw, flush=True)
    ordered = sorted(train_ids, key=lambda x: hashlib.sha256(f'hlbench-sevir-1/select/{x}'.encode()).digest())
    check(train_ids == ordered, 'Draw order changed')
    test = sorted((r['id'], r['event_sha256']) for r in heldout['test'])
    check(digest(test) == EVENTS, 'Unexpected test events')
    return dict(plan_sha256=PLAN, manifests=MANIFESTS, events_sha256=EVENTS, nesting=nesting,
                arrays_sha256={k: v for k, v in heldout.items() if isinstance(v, str)})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
