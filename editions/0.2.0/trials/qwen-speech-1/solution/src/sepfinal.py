"""Final separation pipeline.

Pitch-conditioned TF mask regression (bagged impurity trees) + within-mixture
speaker identity from a discrete 2-means split of the log-pitch distribution,
refined by a 2-state Viterbi (discrete search) using pitch-cluster emissions and
energy-weighted mask continuity.  Everything is computed from the single supplied
mixture; no cross-mixture state, no filenames, no order information.
"""
import numpy as np
from core import stft, istft
import pitch as P
from features import build_features
from ident import kmeans1, vit2e

PNFFT = 512
WP = 3.0
WM = 100.0
SP = 0.3


def separate(x, model, ret_extra=False):
    X = stft(x); mag = np.abs(X); T = mag.shape[1]
    m5 = np.abs(stft(x, nfft=PNFFT))
    ea, qa, _ = P.track_pitch(m5, PNFFT, pos=True)
    ea = ea[:T]; qa = qa[:T]
    la = np.log(np.maximum(ea, 1.0)); v = ea > 0
    if v.sum() > 20:
        u0, u1 = kmeans1(la[v])
    else:
        u0, u1 = 4.5, 5.2
    z = np.zeros_like(ea); zs = np.zeros_like(qa)
    F, _ = build_features(mag, ea, z, qa, zs)
    M = np.clip(model.predict(F).reshape(mag.shape), 0.0, 1.0)
    e0 = WP * (la - u0) ** 2; e1 = WP * (la - u1) ** 2
    mid = 0.5 * (e0 + e1)
    e0 = np.where(v, e0, mid); e1 = np.where(v, e1, mid)
    w = mag ** 2
    w = w / np.maximum(w.sum(0, keepdims=True), 1e-9)
    d00 = (w[:, 1:] * (M[:, 1:] - M[:, :-1]) ** 2).sum(0)
    d01 = (w[:, 1:] * (M[:, 1:] - (1 - M[:, :-1])) ** 2).sum(0)
    c00 = np.concatenate([[0.0], WM * d00]); c11 = c00.copy()
    c01 = np.concatenate([[0.0], WM * d01]); c10 = c01.copy()
    sw = vit2e(np.ascontiguousarray(e0), np.ascontiguousarray(e1),
               np.ascontiguousarray(c00), np.ascontiguousarray(c01),
               np.ascontiguousarray(c10), np.ascontiguousarray(c11), SP).astype(int)
    M = np.where(sw[None, :] > 0, 1 - M, M)
    e1 = istft(X * M, length=len(x)); e2 = istft(X * (1 - M), length=len(x))
    if ret_extra:
        return e1, e2, dict(M=M, ea=ea)
    return e1, e2
