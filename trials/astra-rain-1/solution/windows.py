"""Construct further supervised examples from overlapping training histories."""
from concurrent.futures import ThreadPoolExecutor
import glob
import os
import zlib
import numpy as np


def files(root):
    return sorted(glob.glob(os.path.join(root, 'input', '*.npy')))


def target(f):
    return os.path.join(os.path.dirname(os.path.dirname(f)), 'target', os.path.basename(f))


def keys(f):
    a = np.ascontiguousarray(np.load(f))
    y = np.ascontiguousarray(np.load(target(f)))
    return zlib.crc32(a), zlib.crc32(y, zlib.crc32(a[-1]))


def match(files):
    # Link ONLY train windows that have a verified exact 13-frame overlap.
    with ThreadPoolExecutor(4) as pool:
        ks = list(pool.map(keys, files))
    ix = {k[0]: f for f, k in zip(files, ks)}
    nxt = {}
    for f, (c, h) in zip(files, ks):
        g = ix.get(h)
        if g is not None and g != f and h != c:
            a = np.load(g)
            if np.array_equal(a[0], np.load(f)[-1]) and np.array_equal(a[1:], np.load(target(f))):
                nxt[f] = g
    return nxt


def groups(files, aug):
    # Keep all windows of an event together when fitting the supervised
    # projections. Each element is (window, next window, offset).
    links = match(files)
    out, seen = [], set()

    def add(f):
        rows = []
        while f is not None and f not in seen:
            seen.add(f)
            g = links.get(f)
            rows.append((f, None, 0))
            if g is not None:
                for dt in aug:
                    rows.append((f, g, dt))
            f = g
        if rows:
            out.append(rows)

    ends = set(links.values())
    for f in files:
        if f not in ends:
            add(f)
    for f in files:
        add(f)
    return out


def pair(rec):
    f, g, dt = rec
    if g is None:
        return np.ascontiguousarray(np.load(f)), np.load(target(f))
    a = np.concatenate([np.load(f)[dt:], np.load(target(f)), np.load(target(g))[:dt]])
    return a[:13], a[13:]
