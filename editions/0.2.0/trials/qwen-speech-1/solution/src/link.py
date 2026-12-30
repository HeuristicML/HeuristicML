"""Whole-utterance identity linking of per-frame candidate pairs (2-state Viterbi, discrete)."""
import numpy as np
from numba import njit

NB = 12
BANDS = None


def band_edges(nf=129, sr=8000, nfft=256, nb=NB):
    f = np.linspace(np.log(90.0), np.log(sr / 2 * 0.98), nb + 1)
    f = np.exp(f)
    idx = np.clip(np.round(f / (sr / nfft)).astype(int), 0, nf - 1)
    return idx


def descriptors(X, ma, mb, fa, fb):
    mag2 = np.abs(X) ** 2
    ea = band_edges(mag2.shape[0])
    E = []
    for m in (ma, mb):
        p = mag2 * (m ** 2)
        v = np.array([np.log(p[ea[i]:max(ea[i + 1], ea[i] + 1)].sum(0) + 1e-10) for i in range(NB)])
        v = v - v.mean(0)
        E.append(v)
    return E  # list of (NB,T)


@njit(cache=True)
def _vit2(cost0, cost1, swpen):
    T = cost0.shape[0]
    d0 = 0.0; d1 = swpen
    back = np.zeros(T, dtype=np.int32)
    for t in range(1, T):
        a0 = d0 + cost0[t]; a1 = d1 + cost0[t] + swpen
        if a1 < a0:
            n0 = a1; back[t] = 1
        else:
            n0 = a0; back[t] = 0
        b0 = d0 + cost1[t] + swpen; b1 = d1 + cost1[t]
        if b1 < b0:
            n1 = b1
        else:
            n1 = b0
        d0 = n0; d1 = n1
    state = 0 if d0 <= d1 else 1
    out = np.zeros(T, dtype=np.int32)
    out[T - 1] = state
    for t in range(T - 1, 0, -1):
        out[t - 1] = back[t] if out[t] == 0 else 1 - back[t]
    # back[t] stores previous state when current=0 ; rebuild properly below
    return out


def link(E, fa, fb, sa, sb, wenv=1.0, wpit=6.0, swpen=0.35):
    """E: [Ea,Eb] each (NB,T). returns swap flags (T,)"""
    Ea, Eb = E
    T = Ea.shape[1]
    # cost of no-swap vs swap between t-1 and t
    d_aa = ((Ea[:, 1:] - Ea[:, :-1]) ** 2).sum(0) + ((Eb[:, 1:] - Eb[:, :-1]) ** 2).sum(0)
    d_ab = ((Ea[:, 1:] - Eb[:, :-1]) ** 2).sum(0) + ((Eb[:, 1:] - Ea[:, :-1]) ** 2).sum(0)
    la = np.log(np.maximum(fa, 1.0)); lb = np.log(np.maximum(fb, 1.0))
    va = fa > 0; vb = fb > 0
    def pd(p, q, vp, vq):
        both = vp & vq
        d = np.where(both, np.minimum((p - q) ** 2, 0.25), 0.02)
        return d
    p_aa = pd(la[1:], la[:-1], va[1:], va[:-1]) + pd(lb[1:], lb[:-1], vb[1:], vb[:-1])
    p_ab = pd(la[1:], lb[:-1], va[1:], vb[:-1]) + pd(lb[1:], la[:-1], vb[1:], va[:-1])
    c0 = wenv * d_aa + wpit * p_aa
    c1 = wenv * d_ab + wpit * p_ab
    c0 = np.concatenate([[0.0], c0]); c1 = np.concatenate([[0.0], c1])
    # simple 2-state viterbi in python (T ~ 1500, cheap)
    d0 = 0.0; d1 = swpen
    back = np.zeros(T, dtype=np.int8)
    for t in range(1, T):
        n0 = min(d0 + c0[t], d1 + c0[t] + swpen)
        b0 = 0 if d0 + c0[t] <= d1 + c0[t] + swpen else 1
        n1 = min(d0 + c1[t] + swpen, d1 + c1[t])
        b1 = 0 if d0 + c1[t] + swpen <= d1 + c1[t] else 1
        back[t] = b0 if True else 0
        # store both
        back[t] = b0 * 1 + b1 * 2
        d0, d1 = n0, n1
    st = 0 if d0 <= d1 else 1
    out = np.zeros(T, dtype=np.int8); out[-1] = st
    for t in range(T - 1, 0, -1):
        b = back[t]
        prev = (b & 1) if out[t] == 0 else ((b >> 1) & 1)
        out[t - 1] = prev
    return out
