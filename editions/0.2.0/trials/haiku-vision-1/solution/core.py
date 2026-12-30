import os, re, json, time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.stem import PorterStemmer

PS = PorterStemmer()
_stc = {}
TOK = re.compile(r"[a-z]+")
def stem(w):
    r = _stc.get(w)
    if r is None:
        r = PS.stem(w); _stc[w] = r
    return r
def analyze(s, bigram=False):
    toks = [stem(w) for w in TOK.findall(s.lower())]
    if bigram:
        return toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
    return toks

def load_caps(split):
    caps = json.load(open(f"/data/{split}/input/captions.json"))
    own = np.array(json.load(open(f"/data/{split}/owners.json")), dtype=np.int64)
    return caps, own

def recalls(S, own):
    """S: (n_img, n_cap) scores; own: owner image index of each caption. Returns dict of 6 recalls (%)."""
    n_img, n_cap = S.shape
    order = np.argsort(-S, axis=1, kind="stable")
    pos = np.empty_like(order)
    pos[np.arange(n_img)[:, None], order] = np.arange(n_cap)[None, :]
    M = np.zeros((n_img, n_cap), bool)
    M[own, np.arange(n_cap)] = True
    best = np.where(M, pos, 10**9).min(1)
    orderT = np.argsort(-S, axis=0, kind="stable")
    posT = np.empty_like(orderT)
    posT[orderT, np.arange(n_cap)[None, :]] = np.arange(n_img)[:, None]
    rT = posT[own, np.arange(n_cap)]
    out = {}
    for K in (1, 5, 10):
        out[f"i2t_r{K}"] = 100.0 * np.mean(best < K)
        out[f"t2i_r{K}"] = 100.0 * np.mean(rT < K)
    out["mean"] = np.mean(list(out.values()))
    return out

def fmt(r):
    return " ".join(f"{k}={v:.2f}" for k, v in r.items())

def sinkhorn_log(S, tau, iters, rowsum=5.0, colsum=1.0):
    """Log-domain Sinkhorn with image marginals (rowsum) and caption marginals (colsum); returns scores."""
    L = S / tau
    u = np.zeros(S.shape[0]); v = np.zeros(S.shape[1])
    for _ in range(iters):
        u = np.log(rowsum) - logsumexp(L + v[None, :], axis=1)
        v = np.log(colsum) - logsumexp(L + u[:, None], axis=0)
    return L + u[:, None] + v[None, :]

def zs(S):
    return (S - S.mean()) / (S.std() + 1e-12)

def krr_fit_predict(K_tr, Y, K_te_tr, lam):
    n = K_tr.shape[0]
    A = K_tr.astype(np.float64).copy()
    A[np.diag_indices(n)] += lam
    c = cho_factor(A, lower=True, check_finite=False)
    alpha = cho_solve(c, Y, check_finite=False)
    return K_te_tr.astype(np.float64) @ alpha

def l2rows(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)

def center_l2(X, mu=None):
    if mu is None:
        mu = X.mean(0)
    return l2rows(X - mu)
