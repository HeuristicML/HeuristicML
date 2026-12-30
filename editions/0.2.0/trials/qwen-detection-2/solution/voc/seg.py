"""Felzenszwalb-Huttenlocher graph segmentation (discrete union-find, no learning)."""
import numpy as np, cv2
from numba import njit

@njit(fastmath=True, cache=False)
def _find(par, i):
    r = i
    while par[r] != r: r = par[r]
    while par[i] != r:
        n = par[i]; par[i] = r; i = n
    return r

@njit(fastmath=True, cache=False)
def _fh(npix, ea, eb, ew, order, scale, min_size):
    par = np.arange(npix); sz = np.ones(npix, np.int32)
    internal = np.zeros(npix)
    thr = np.full(npix, float(scale))
    ne = ea.shape[0]
    for k in range(ne):
        e = order[k]; a = _find(par, ea[e]); b = _find(par, eb[e])
        if a == b: continue
        w = ew[e]
        if w <= min(thr[a], thr[b]):
            if sz[a] < sz[b]: a, b = b, a
            par[b] = a; sz[a] += sz[b]
            if w > internal[a]: internal[a] = w
            thr[a] = internal[a] + scale / sz[a]
    for k in range(ne):
        e = order[k]; a = _find(par, ea[e]); b = _find(par, eb[e])
        if a != b and (sz[a] < min_size or sz[b] < min_size):
            if sz[a] < sz[b]: a, b = b, a
            par[b] = a; sz[a] += sz[b]
    lab = np.empty(npix, np.int32)
    for i in range(npix): lab[i] = _find(par, i)
    return lab

def fh_segment(img, scale=100.0, sigma=0.8, min_size=20):
    if sigma > 0:
        im = cv2.GaussianBlur(img, (0, 0), sigma)
    else:
        im = img
    H, W = im.shape[:2]
    g = im.astype(np.float32)
    d1 = np.abs(g[:, 1:] - g[:, :-1]).max(2).ravel()
    d2 = np.abs(g[1:, :] - g[:-1, :]).max(2).ravel()
    nh = d1.size; nv = d2.size
    ew = np.concatenate([d1, d2])
    yy, xx = np.mgrid[0:H, 0:W]
    idx = (yy * W + xx).astype(np.int64)
    ea = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    eb = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    order = np.argsort(ew, kind='stable')
    lab = _fh(H * W, ea, eb, ew, order, float(scale), int(min_size))
    u, lab = np.unique(lab, return_inverse=True)
    return lab.reshape(H, W).astype(np.int32), len(u)
