"""Grow and evaluate a multiresponse random forest. No boosting.
Each tree gets its own sample without replacement. Targets are six
exceedance indicators and intensity. For inference use compact nodes
and fixed-depth traversal (leaf pointers point back to the same leaf).
"""
import numpy as np
from ctypes import CDLL, c_void_p as ptr, c_int as ci
from concurrent.futures import ThreadPoolExecutor
import time

lib = CDLL('./libforest.so')
lib.fit_tree.argtypes = [ci,ptr,ptr,ptr,ci,ci,ci,ci,ci,ci,ptr,ptr,ptr,ci,ptr]
lib.fit_tree.restype = ci
lib.predict.argtypes = [ci, ptr, ci, ci, ptr, ptr, ptr, ptr, ci]
lib.predict.restype = None


def forest(X, y, trees=64, seed=612, nrows=350000, depth=17, leaf=64, mtry=20, cost=(1., 1.4, 2., 2.5, 3, 4., 1., 0.), probe=4096, workers=4):
    st = time.time()
    X = np.ascontiguousarray(X, dtype=np.uint8)
    y = np.ascontiguousarray(y, dtype=np.uint8)
    assert len(y) == len(X)
    ct = np.array(cost, 'f')
    assert len(ct) == 8
    def fit(j):
        rng = np.random.default_rng(seed+j)
        d = X.shape[1]
        idx = rng.choice(len(y), size=min(nrows, len(y)), replace=False).astype(np.int32)
        cap = len(idx)*2//leaf+8
        nodes = np.zeros((cap, 4), 'i')
        leaves = np.zeros((cap, 8), 'f')
        imp = np.zeros(d, np.float64)
        nt = lib.fit_tree(d, X.ctypes.data, y.ctypes.data, idx.ctypes.data, len(idx), int(rng.integers(2**31)), leaf, depth, mtry, probe,
                        ct.ctypes.data, nodes.ctypes.data, leaves.ctypes.data, cap, imp.ctypes.data)
        return nodes[:nt], leaves[:nt], imp
    with ThreadPoolExecutor(workers) as pool:
        ns, ls, im = zip(*pool.map(fit, range(trees)))
    offsets = np.cumsum([0]+[len(a) for a in ns], dtype='i')
    imp = np.sum(im, 0)
    print(f'trained {trees} trees ({offsets[-1]} nodes) on {X.shape} in {time.time()-st:.2f}s', flush=True)
    return (np.vstack(ns), np.vstack(ls), offsets), imp/np.maximum(1., imp.sum())


def compact(model):
    ns, ls, offs = model
    nn = np.empty((len(ns), 2), 'i')
    ll = np.zeros_like(ls)
    nn[:, 0] = (ns[:, 1]<<16)+ns[:, 0]
    nn[:, 1] = ns[:, 2]
    for lo, hi in zip(offs, offs[1:]):
        sel = np.flatnonzero(ns[lo:hi, 0] < 0)
        nn[lo+sel, 0] = 256<<16
        nn[lo+sel, 1] = sel
        ll[lo+sel] = ls[lo+ns[lo+sel, 2]]
    return nn, ll, offs


def predict(model, x, depth=17):
    ns, ls, offs = model
    n, d = x.shape
    x = np.ascontiguousarray(x, dtype=np.uint8)
    out = np.zeros((n, 8), 'f')
    lib.predict(d, x.ctypes.data, n, len(offs)-1, offs.ctypes.data, ns.ctypes.data, ls.ctypes.data, out.ctypes.data, depth)
    return out/(len(offs)-1)
