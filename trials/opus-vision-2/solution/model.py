"""Cross-modal scoring with closed-form estimators: kernel ridge regression (Cholesky) between pictures and caption latent spaces."""
import numpy as np, scipy.linalg as sl, scipy.sparse as sp
from scipy.special import logsumexp
import text as T
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
std = lambda S: ((S - S.mean()) / S.std()).astype(np.float32)

def center(K, n):
    m = K[:, :n].mean(1); K = K - m[:, None] - m[None] + m[:n].mean()
    return (K / np.trace(K[:n, :n]) * n).astype(np.float32)

def rbf(K, c, n):
    d = np.diag(K); D = np.maximum(d[:, None] + d[None] - 2 * K, 0)
    return np.exp(-D / (c * np.median(D[:1500, :1500])))

def combine(Ks, n, width=1.0):
    """Ks: iterable of (weight, gram)"""
    S = 0
    for w, K in Ks:
        S = S + w * center(K, n)
    return center(rbf(center(S, n), width, n), n)

def smoother(K, n, lam):
    """K_test,train (K_train + lam I)^-1"""
    G = K[:n, :n].astype(np.float32).copy(); G[np.arange(n), np.arange(n)] += lam
    c = sl.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
    return sl.cho_solve(c, K[:n, n:].astype(np.float32), check_finite=False).T.astype(np.float32)

def sinkhorn(a, it=30):
    """iterative proportional fitting: one picture per caption, m/n captions per picture. a: log-affinities"""
    n, m = a.shape; P = np.asarray(a, np.float32).copy()
    for _ in range(it):
        P -= logsumexp(P, axis=1, keepdims=True) - np.log(m / n); P -= logsumexp(P, axis=0, keepdims=True)
    return P

def components(K, n, caps_tr, own_tr, caps_te, log=print):
    """standardised picture/caption score matrices of several closed-form models and caption/caption similarities"""
    toks = [T.toks(c) for c in caps_tr], [T.toks(c) for c in caps_te]; N = len(caps_tr)
    A1 = smoother(K, n, 0.1)
    G1 = sp.csr_matrix((np.ones(N, np.float32), (own_tr, np.arange(N))), shape=(n, N))
    g = sp.csr_matrix((1.0 / np.bincount(own_tr)[own_tr], (own_tr, np.arange(N))), shape=(n, N), dtype=np.float32)
    column_std = lambda S: std((S - S.mean()) / S.std(0, keepdims=True))
    out, sim = {}, {}
    spaces = (('u', toks, dict(mindf=3, maxv=4000), 4.0),
              ('ub', tuple([T.bigrams(t) for t in x] for x in toks), dict(mindf=8, maxv=4500), 6.0),
              ('ch', tuple([T.char_grams(c) for c in x] for x in (caps_tr, caps_te)), dict(mindf=8, maxv=4500), 6.0))
    for name, (Gtr, Gte), kw, lam in spaces:
        voc = T.Vocab(Gtr, **kw); X = voc(Gtr); Y = voc(Gte)
        mean, P, psi = T.latent_space(X, own_tr, lam)
        Zt = (X @ P - mean @ P).astype(np.float32); Zd = (Y @ P - mean @ P).astype(np.float32)
        w = ((1 + psi) ** -0.25).astype(np.float32)
        out[name] = std(unit(A1 @ (g @ Zt) * w) @ unit(Zd * w).T)          # picture -> caption latent space
        r = np.sqrt(psi / (1 + 2 * psi)).astype(np.float32); a = unit(Zd * r)
        if name != 'ch':
            sim[name] = a @ a.T
            Q = T_regress(X, G1, Y)                                         # caption -> weights on the fitted pictures
            out['rev_' + name] = column_std(K[n:, :n] @ Q.T)
        if name == 'u':                                                     # non-linear caption kernel
            B = unit(Zt * r)
            Km = np.concatenate([g @ np.exp(2.0 * (B @ a[i:i + 1000].T - 1)) for i in range(0, len(a), 1000)], 1)
            out['exp2'] = column_std(A1 @ (Km - Km.mean(0, keepdims=True)))
        log('text space', name, Zt.shape)
    return out, sim

def T_regress(X, G1, Y, lam=60.0):
    C = np.asarray((X.T @ X).todense())
    R = sl.cho_solve(sl.cho_factor(C + lam * np.eye(len(C)), lower=True), np.asarray((G1 @ X).T.todense()))
    Q = np.asarray(Y @ R); Q -= Q.mean(1, keepdims=True)
    return Q.astype(np.float32)

WEIGHTS = dict(u=1.0, ub=1.0, ch=0.8, rev_u=0.5, rev_ub=0.45, exp2=0.6)
def blend(out, weights=WEIGHTS):
    return std(sum(w * out[k] for k, w in weights.items()))
