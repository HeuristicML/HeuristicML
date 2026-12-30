"""Fetch only the required VIL events, then materialize separate forecast windows."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import os
import shutil
from pathlib import Path
import threading
import time
import zlib

import numpy as np

BASE = 'https://sevir.s3.us-west-2.amazonaws.com/'
CATALOG = '3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57'
# Each pinned HDF5 file has a contiguous uint8 'vil' dataset.
# Keys map to [event count, HDF5 data offset, file size, S3 ETag].
SOURCES = json.loads(Path(__file__).with_name('sources.json').read_text())
EVENT_SIZE = 384 * 384 * 49
PILOT = dict(train=192, dev=32, test=256)
LOCAL = threading.local()


def get(key, start=None, size=None, etag=None):
    import requests
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    headers = {}
    if start is not None:
        end = start + EVENT_SIZE - 1
        headers = {'Range': f'bytes={start}-{end}', 'If-Match': f'"{etag}"'}
    for attempt in range(6):
        try:
            with LOCAL.session.get(BASE + key, headers=headers, timeout=(15, 120), stream=True) as r:
                r.raise_for_status()
                if start is not None:
                    if (r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{size}'
                            or r.headers['ETag'].strip('"') != etag or len(r.content) != EVENT_SIZE):
                        raise ValueError(f'bad SEVIR byte range for {key}')
                return r.content
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def digest(data):
    return sha256(data).hexdigest()


def rank(event_id, purpose):
    return digest(f'hlbench-sevir-1/{purpose}/{event_id}'.encode())


def select(cache, scale):
    catalog = cache / 'CATALOG.csv'
    if not catalog.exists() or digest(catalog.read_bytes()) != CATALOG:
        raw = get('CATALOG.csv')
        if digest(raw) != CATALOG:
            raise ValueError('unexpected SEVIR catalog')
        catalog.write_bytes(raw)
    pools = {name: [] for name in PILOT}
    with catalog.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['img_type'] != 'vil' or float(row['pct_missing']) != 0:
                continue
            t = row['time_utc']
            split = ('train' if t <= '2019-01-01 00:00:00' else
                     'dev' if t <= '2019-06-01 00:00:00' else 'test')
            pools[split].append(row)
    chosen = {}
    for split, rows in pools.items():
        # Match the Earthformer loader's within-split duplicate-ID exclusion.
        counts = Counter(r['id'] for r in rows)
        valid = sorted((r for r in rows if counts[r['id']] == 1),
                       key=lambda r: rank(r['id'], 'select'))
        subset = scale == 'pilot' or (scale == 'full-test' and split != 'test')
        chosen[split] = valid[:PILOT[split]] if subset else valid
    ids = [r['id'] for rows in chosen.values() for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('overlapping split IDs')
    return chosen


def read_event(cache, row):
    filename, i = row['file_name'], int(row['file_index'])
    n, offset, size, etag = SOURCES[filename]
    if not 0 <= i < n:
        raise ValueError('invalid event index')
    path = cache / f'{etag}-{i}.z'
    if path.exists():
        raw = zlib.decompress(path.read_bytes())
    else:
        raw = get('data/' + filename, offset + i * EVENT_SIZE, size, etag)
        tmp = path.with_suffix('.part')
        tmp.write_bytes(zlib.compress(raw, 1))
        tmp.replace(path)
    vil = np.frombuffer(raw, 'u1').reshape(384, 384, 49)
    if vil.min() != float(row['data_min']) or vil.max() != float(row['data_max']):
        raise ValueError(f"VIL extrema mismatch for {row['id']}")
    return vil.transpose(2, 0, 1), digest(raw)


def windows(split, event_id, fold, scale='pilot'):
    if split == 'train' or (split == 'dev' and scale == 'full'):
        return [0, 12, 24]
    # Three isolated runs cover each original test window exactly once.
    first = int(rank(event_id, 'window'), 16) % 3
    return [12 * ((first + (fold if split == 'test' else 0)) % 3)]


def materialize(root, split, rows, cache, args):
    def process(row):
        vil, sha = read_event(cache, row)
        if args.cache_only:
            return []
        result = []
        for start in windows(split, row['id'], args.fold, args.scale):
            name = rank(row['id'], f'file-{start}')[:24] + '.npy'
            target = root / 'private' if split == 'test' else root / split / 'target'
            np.save(root / split / 'input' / name, np.ascontiguousarray(vil[start:start+13]))
            np.save(target / name, np.ascontiguousarray(vil[start+13:start+25]))
            result.append(dict(name=name, id=row['id'], start=start,
                               file=row['file_name'], index=int(row['file_index']),
                               event_sha256=sha))
        return result

    records = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(process, rows), 1):
            records.extend(result)
            if i % 16 == 0 or i == len(rows):
                print(split, i, '/', len(rows), flush=True)
    if not args.cache_only:
        names = {r['name'] for r in records}
        target = root / 'private' if split == 'test' else root / split / 'target'
        for directory in [root / split / 'input', target]:
            if names != {p.name for p in directory.iterdir()} or len(names) != len(records):
                raise ValueError('use an empty root for a different fold or scale')
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--cache', type=Path)
    p.add_argument('--scale', choices=('pilot', 'full-test', 'full'), required=True)
    p.add_argument('--fold', choices=(0, 1, 2), type=int, default=0,
                   help='one isolated test mount per fold, repeat for full coverage')
    p.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--cache-only', action='store_true')
    mode.add_argument('--reuse-labeled', type=Path, help='hardlink labeled splits from a prepared fold')
    args = p.parse_args()
    root = args.root
    cache = args.cache or root.parent / 'rain-cache'
    cache.mkdir(parents=True, exist_ok=True)
    chosen = select(cache, args.scale)
    print('events:', {s: len(v) for s, v in chosen.items()}, flush=True)
    manifest = dict(dataset='SEVIR VIL', url=BASE, catalog_sha256=CATALOG,
                    scale=args.scale, fold=args.fold, splits={})
    for split, rows in chosen.items():
        if args.reuse_labeled and split != 'test':
            other = args.reuse_labeled
            prior = json.loads((other / 'manifest.json').read_text())
            if prior['catalog_sha256'] != CATALOG or (prior['scale'] == 'full') != (args.scale == 'full'):
                raise ValueError('expected the same labeled splits and catalog for --reuse-labeled')
            shutil.copytree(other / split, root / split, copy_function=os.link)
            manifest['splits'][split] = prior['splits'][split]
            continue
        if not args.cache_only:
            (root / split / 'input').mkdir(parents=True, exist_ok=True)
            target = root / 'private' if split == 'test' else root / split / 'target'
            target.mkdir(parents=True, exist_ok=True)
        manifest['splits'][split] = materialize(root, split, rows, cache, args)
    if not args.cache_only:
        (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
