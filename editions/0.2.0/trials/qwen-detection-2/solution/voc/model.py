"""Linear classifiers by regularised least squares, solved with a single symmetric
eigendecomposition of the shared Gram matrix (direct linear algebra, no iterative
gradient / coordinate optimisation anywhere)."""
import numpy as np

def standardize_fit(X):
    mu = X.mean(0)
    var = X.var(0)
    floor = 0.02 * float(var.mean()) + 1e-8
    sd = np.sqrt(var + floor)
    return mu.astype(np.float32), sd.astype(np.float32)

def apply_std(X, mu, sd):
    return (X - mu) / sd

class RidgeBank:
    def __init__(self, alphas=(1.0,), bias=True):
        self.alphas = alphas; self.bias = bias

    def fit(self, X, Y, mu=None, sd=None):
        """Y in {+1,-1,0}; returns dict of weight matrices per alpha."""
        Yp = np.maximum(Y, 0).astype(np.float32)
        Yn = np.maximum(-Y, 0).astype(np.float32)
        d0 = X.shape[1] + (1 if self.bias else 0)
        G = np.zeros((d0, d0), np.float64)
        Bp = np.zeros((d0, Y.shape[1]), np.float64); Bn = np.zeros_like(Bp)
        self.n = len(X)
        for i in range(0, len(X), 20000):
            Xc = X[i:i + 20000]
            if mu is not None:
                Xc = (Xc - mu) / sd
            if self.bias:
                Xc = np.concatenate([Xc, np.ones((len(Xc), 1), np.float32)], 1)
            G += (Xc.T @ Xc).astype(np.float64)
            Bp += (Xc.T @ Yp[i:i + 20000]).astype(np.float64)
            Bn += (Xc.T @ Yn[i:i + 20000]).astype(np.float64)
        npos = Yp.sum(0); nneg = Yn.sum(0)
        beta = npos / np.maximum(nneg, 1)
        B = Bp - Bn * beta[None, :]
        d = G.shape[0]
        G[np.diag_indices(d)] += 1e-6 * np.trace(G) / d
        e, V = np.linalg.eigh(G)
        e = np.maximum(e, 0)
        VB = V.T @ B
        out = {}
        for a in self.alphas:
            lam = a * len(X)
            W = V @ (VB / (e + lam)[:, None])
            out[a] = W.astype(np.float32)
        self.eig = (e, V)
        self.stats = (npos, nneg)
        self.B = B; self.beta = beta
        return out

    def solve_more(self, alphas, B=None):
        e, V = self.eig
        if B is None: B = self.B
        VB = V.T @ B
        return {a: (V @ (VB / (e + a * self.n)[:, None])).astype(np.float32) for a in alphas}

def fit_bbox(X, T, mu, sd, alpha=1.0):
    X = np.asarray(X, np.float32)
    d = X.shape[1] + 1
    G = np.zeros((d, d), np.float64); B = np.zeros((d, T.shape[1]), np.float64)
    for i in range(0, len(X), 20000):
        Xc = (X[i:i + 20000] - mu) / sd
        Xc = np.concatenate([Xc, np.ones((len(Xc), 1), np.float32)], 1)
        G += (Xc.T @ Xc).astype(np.float64)
        B += (Xc.T @ T[i:i + 20000]).astype(np.float64)
    G[np.diag_indices(d)] += alpha * len(X)
    W = np.linalg.solve(G, B)
    return W.astype(np.float32)

def apply_bbox(boxes, delta):
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 1); h = np.maximum(boxes[:, 3] - boxes[:, 1], 1)
    d = np.clip(delta, -2.0, 2.0)
    x1 = boxes[:, 0] + d[:, 0] * w; y1 = boxes[:, 1] + d[:, 1] * h
    w2 = w * np.exp(np.clip(d[:, 2], -0.7, 0.7)); h2 = h * np.exp(np.clip(d[:, 3], -0.7, 0.7))
    return np.stack([x1, y1, x1 + w2, y1 + h2], 1).astype(np.float32)
