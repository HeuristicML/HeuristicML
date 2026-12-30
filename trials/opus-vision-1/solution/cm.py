"""Cross-modal closed-form learning: kernel ridge with leave-one-out predictions + canonical directions."""
import numpy as np, scipy.linalg as sl, time
f4 = np.float32
def center(K, tr, te):
    Kt = K[np.ix_(tr, tr)].astype(np.float64) if len(tr) < 1 else K[np.ix_(tr, tr)]
    m = Kt.mean(0, dtype=np.float64); g = m.mean(); A = (Kt - m[None] - m[:, None] + g).astype(f4)
    Ks = K[np.ix_(te, tr)]; B = (Ks - m[None] - Ks.mean(1, keepdims=True, dtype=np.float64) + g).astype(f4)
    return A, B
def topeig(C, d, it=6, seed=0):
    Q = np.random.RandomState(seed).randn(len(C), d + 40).astype(C.dtype)
    for _ in range(it): Q, _r = np.linalg.qr(C @ Q)
    e, V = np.linalg.eigh(Q.T @ C @ Q); o = np.argsort(-e)[:d]; return e[o], Q @ V[:, o]
class TextSpace:
    """regularised whitening of sparse caption features"""
    def __init__(s, X, lam, scale):
        s.scale = scale.astype(f4); X = s._pre(X); n = X.shape[0]; s.mean = np.asarray(X.mean(0)).ravel().astype(f4)
        C = np.asarray((X.T @ X).todense(), np.float64) / n - np.outer(s.mean, s.mean); C = (C + C.T) / 2
        e, V = np.linalg.eigh(C); s.tr = e.mean(); keep = e > 1e-9; s.P = (V[:, keep] / np.sqrt(e[keep] + lam * e.mean())).astype(f4); s.ev = e
    def _pre(s, X):
        X = X.multiply(s.scale[None]).tocsr(); n = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); import scipy.sparse as sp
        return sp.diags((1 / np.maximum(n, 1e-6)).astype(f4)) @ X
    def __call__(s, X): return (s._pre(X) @ s.P - s.mean @ s.P).astype(f4)
