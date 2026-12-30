"""Within-mixture speaker identity assignment: discrete 2-means / EM + Viterbi smoothing."""
import numpy as np
from numba import njit


@njit(cache=True)
def _vit2(e0, e1, swpen):
    T = len(e0)
    d0 = e0[0]; d1 = e1[0] + swpen
    back = np.zeros(T, dtype=np.int8)
    for t in range(1, T):
        a = d0 + e0[t]; b = d1 + e0[t] + swpen
        if b < a:
            n0 = b; b0 = 1
        else:
            n0 = a; b0 = 0
        a = d0 + e1[t] + swpen; b = d1 + e1[t]
        if b < a:
            n1 = b; b1 = 1
        else:
            n1 = a; b1 = 0
        back[t] = b0 + 2 * b1
        d0 = n0; d1 = n1
    st = 0 if d0 <= d1 else 1
    out = np.zeros(T, dtype=np.int8); out[-1] = st
    for t in range(T - 1, 0, -1):
        bb = back[t]
        out[t - 1] = (bb & 1) if out[t] == 0 else ((bb >> 1) & 1)
    return out


def kmeans1(y, iters=30, q=(25, 75)):
    c0, c1 = np.percentile(y, q)
    for _ in range(iters):
        lab = (np.abs(y - c1) < np.abs(y - c0)).astype(int)
        if lab.sum() in (0, len(y)):
            break
        c0 = y[lab == 0].mean(); c1 = y[lab == 1].mean()
    return c0, c1


def gmm1(y, iters=40):
    m0, m1 = np.percentile(y, [30, 70])
    v0 = v1 = max(np.var(y) * 0.25, 1e-3)
    w0 = w1 = 0.5
    for _ in range(iters):
        p0 = w0 / np.sqrt(v0) * np.exp(-0.5 * (y - m0) ** 2 / v0)
        p1 = w1 / np.sqrt(v1) * np.exp(-0.5 * (y - m1) ** 2 / v1)
        r = p1 / (p0 + p1 + 1e-12)
        s0 = max((1 - r).sum(), 1.0); s1 = max(r.sum(), 1.0)
        m0 = ((1 - r) * y).sum() / s0; m1 = (r * y).sum() / s1
        v0 = max(((1 - r) * (y - m0) ** 2).sum() / s0, 1e-3)
        v1 = max((r * (y - m1) ** 2).sum() / s1, 1e-3)
        w0 = s0 / len(y); w1 = s1 / len(y)
    return (m0, v0, w0), (m1, v1, w1)


def assign_pitch(ea, eb=None, method='kmeans', swpen=0.5, use_b=False):
    T = len(ea)
    v = ea > 0
    la = np.log(np.maximum(ea, 1.0))
    y = la[v]
    if len(y) < 20:
        return np.zeros(T, dtype=int)
    if method == 'gmm':
        (m0, v0, w0), (m1, v1, w1) = gmm1(y)
        e0 = 0.5 * (la - m0) ** 2 / v0 + 0.5 * np.log(v0) - np.log(w0)
        e1 = 0.5 * (la - m1) ** 2 / v1 + 0.5 * np.log(v1) - np.log(w1)
    else:
        c0, c1 = kmeans1(y)
        e0 = (la - c0) ** 2; e1 = (la - c1) ** 2
    mid = 0.5 * (e0 + e1)
    e0 = np.where(v, e0, mid); e1 = np.where(v, e1, mid)
    if use_b and eb is not None:
        lb = np.log(np.maximum(eb, 1.0)); vb = eb > 0
        if method == 'gmm':
            f0 = 0.5 * (lb - m0) ** 2 / v0 + 0.5 * np.log(v0) - np.log(w0)
            f1 = 0.5 * (lb - m1) ** 2 / v1 + 0.5 * np.log(v1) - np.log(w1)
        else:
            f0 = (lb - c0) ** 2; f1 = (lb - c1) ** 2
        # eb belongs to the opposite speaker: adds evidence
        e0 = np.where(vb, e0 + 0.7 * f1, e0)
        e1 = np.where(vb, e1 + 0.7 * f0, e1)
    return _vit2(np.ascontiguousarray(e0), np.ascontiguousarray(e1), swpen).astype(int)


@njit(cache=True)
def vit2e(e0, e1, c00, c01, c10, c11, sp):
    T = len(e0); d0 = e0[0]; d1 = e1[0] + sp
    back = np.zeros(T, dtype=np.int8)
    for t in range(1, T):
        a = d0 + e0[t] + c00[t]; b = d1 + e0[t] + c10[t] + sp
        if b < a:
            n0 = b; b0 = 1
        else:
            n0 = a; b0 = 0
        a = d0 + e1[t] + c01[t] + sp; b = d1 + e1[t] + c11[t]
        if b < a:
            n1 = b; b1 = 1
        else:
            n1 = a; b1 = 0
        back[t] = b0 + 2 * b1; d0 = n0; d1 = n1
    st = 0 if d0 <= d1 else 1
    out = np.zeros(T, dtype=np.int8); out[-1] = st
    for t in range(T - 1, 0, -1):
        bb = back[t]; out[t - 1] = (bb & 1) if out[t] == 0 else ((bb >> 1) & 1)
    return out
