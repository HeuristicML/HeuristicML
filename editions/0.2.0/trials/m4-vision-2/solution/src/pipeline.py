"""Shared pipeline pieces: kernels, embeddings, fitting, post-processing."""
import os, json, time
import numpy as np
from scipy import sparse
from model import *


def log(*a):
    print("[%.0fs]" % (time.time() - T0), *a, flush=True)


T0 = time.time()


def load_feats(path):
    z = np.load(path)
    return {k: z[k].astype(np.float32) for k in z.files}


def normalize_groups(F, spec):
    """spec: {group: (weight, gamma, mode)}; mode 'l2' or 'std' (standardise then l2)."""
    out = {}
    for g, (w, gam, mode) in spec.items():
        X = F[g]
        if mode == "std":
            X = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
        nrm = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        out[g] = (X / nrm).astype(np.float32)
    return out


def kernels(Fa, Fb, spec, spec_stats=None):
    """Sum_g w_g * exp(gamma_g*(Xa Xb^T - 1)). spec_stats holds per-group centring stats for 'std' mode."""
    K = None
    for g, (w, gam, mode) in spec.items():
        Xa = Fa[g]; Xb = Fb[g]
        if mode == "std":
            mu, sd = spec_stats[g]
            Xa = (Xa - mu) / sd
            Xb = (Xb - mu) / sd
            Xa = Xa / np.maximum(np.linalg.norm(Xa, axis=1, keepdims=True), 1e-9)
            Xb = Xb / np.maximum(np.linalg.norm(Xb, axis=1, keepdims=True), 1e-9)
        G = Xa @ Xb.T
        if gam > 0:
            G = np.exp(gam * (G - 1.0))
        G *= w
        K = G if K is None else K + G
    return K


def group_stats(F, spec):
    st = {}
    for g, (w, gam, mode) in spec.items():
        if mode == "std":
            X = F[g]
            st[g] = (X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-6)
    return st


# ------------------------------------------------------------ post-processing
def csls(S, k=10, beta=1.0):
    """Cross-domain similarity local scaling: 2S - r_row - r_col (hubness reduction)."""
    n, m = S.shape
    kk = min(k, m - 1)
    r_row = np.sort(S, axis=1)[:, -kk:].mean(1, keepdims=True)
    kk2 = min(k, n - 1)
    r_col = np.sort(S, axis=0)[-kk2:].mean(0, keepdims=True)
    return 2 * S - beta * (r_row + r_col)


def sinkhorn(S, tau=0.05, n_iter=50, row_marg=5.0, col_marg=1.0):
    """Entropy-regularised balanced transport: scale exp(S/tau) to row/col marginals."""
    P = np.exp((S - S.max(1, keepdims=True)) / tau)
    for _ in range(n_iter):
        P *= (row_marg / P.sum(1, keepdims=True))
        P *= (col_marg / P.sum(0, keepdims=True))
    return P


def query_expansion(S, k=5, alpha=1.0, axis=1):
    """One-pass pseudo-relevance feedback: blend each row with its top-k row profiles."""
    out = S.copy()
    idx = np.argsort(-S, axis=axis)[:, :k]
    for i in range(S.shape[0]):
        out[i] = S[i] + alpha * S[idx[i]].mean(0)
    return out
