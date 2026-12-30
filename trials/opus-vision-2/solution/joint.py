"""Joint inference on the fixed gallery: every caption belongs to one picture and every picture owns q captions.
Metropolis-Hastings sampling over assignments, Rao-Blackwellised marginals, diversified lists per picture and a discrete search that
merges the per-picture and per-caption rankings in one score matrix.  Nothing is trained here."""
import ctypes
import numpy as np
from features import build
from model import sinkhorn
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p); _l = ctypes.c_long; _d = ctypes.c_double
LIB = build('joint')

def sample(S, T, burn=150, nsamp=8, thin=10, chains=32, beta0=0.15, seed=1, L=64, nth=4):
    """S: pictures x captions log-affinities, T: captions x captions log-affinities; returns sampled assignments"""
    n, m = S.shape; Sj = np.ascontiguousarray(S.T, np.float32); T = np.array(T, np.float32, order='C'); np.fill_diagonal(T, 0)
    Q = np.exp(Sj - Sj.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True); Q = np.ascontiguousarray(Q, np.float32)
    Qc = np.ascontiguousarray(np.cumsum(Q, 1), np.float32)
    X = T.copy(); np.fill_diagonal(X, -1e9)
    nb = np.argpartition(-X, L, axis=1)[:, :L]; v = np.take_along_axis(X, nb, 1); v = np.exp(v - v.max(1, keepdims=True)); v /= v.sum(1, keepdims=True)
    R = np.zeros((m, m), np.float32); np.put_along_axis(R, nb, v.astype(np.float32), 1)
    nbc = np.ascontiguousarray(np.cumsum(v, 1), np.float32); nb = np.ascontiguousarray(nb, np.int32)
    out = np.empty((chains * nsamp, m), np.int16); E = np.zeros(chains); A = np.zeros(chains)
    LIB.joint_sample(_p(Sj), _p(T), _l(n), _l(m), _p(Qc), _p(Q), _p(nb), _p(nbc), _p(R), _l(L), _d(beta0), _l(burn), _l(nsamp), _l(thin),
                     _l(chains), _l(seed), ctypes.c_int(nth), _p(out), _p(E), _p(A))
    return out

def conditional_marginals(S, T, smp, nth=4):
    n, m = S.shape; Sj = np.ascontiguousarray(S.T, np.float32); T = np.ascontiguousarray(T, np.float32); P = np.zeros((m, n), np.float32)
    LIB.rb_marginals(_p(Sj), _p(T), _p(smp), _l(len(smp)), _l(n), _l(m), ctypes.c_int(nth), _p(P))
    return P.T

def coassignment(smp, n):
    ns, m = smp.shape; q = m // n; C = np.zeros((m, m), np.float32)
    for s in smp:
        g = np.argsort(s, kind='stable').reshape(n, q)
        for a in range(q):
            for b in range(q):
                if a != b:
                    C[g[:, a], g[:, b]] += 1
    return C / ns

def diverse_lists(P, C, K=10, cand=60):
    """greedy list per picture: a caption counts as much as it can add to the probability that at least one listed caption is correct"""
    n = len(P); out = np.zeros((n, K), int); top = np.argpartition(-P, cand, axis=1)[:, :cand]
    for i in range(n):
        c = top[i]; p = P[i, c].astype(float); Q = 1 - np.minimum(C[np.ix_(c, c)], 1)
        for k in range(K):
            b = p.argmax(); out[i, k] = c[b]; p *= Q[b]; p[b] = -1
    return out

def tier_gain(vals, P, wr=(3, 2, 2, 2, 2, 1, 1, 1, 1, 1)):
    o = np.argpartition(-vals, 10, axis=0)[:10]; s = np.argsort(-np.take_along_axis(vals, o, 0), axis=0, kind='stable'); o = np.take_along_axis(o, s, 0)
    return (np.take_along_axis(P, o, 0) * np.array(wr)[:, None]).sum(0)

def merge(B, P, picks, sweeps=2, levels=9, tiny=1e-4):
    """The list of each picture is enforced; the level separating listed and other captions of a row is searched so that the expected
    caption -> picture recall (under P) stays maximal."""
    n, m = B.shape; X = B.copy(); K = picks.shape[1]; info = []
    for i in range(n):
        p = picks[i]; b = B[i]; U = np.where(b >= b[p].min())[0]; rest = U[~np.isin(U, p)]
        info.append((p, rest[np.argsort(-b[rest], kind='stable')]))
    def values(i, th):
        p, rest = info[i]; b = B[i]
        vp = np.sort(np.maximum(b[p], th))[::-1] + tiny * (K + 1 - np.arange(K)); vr = np.minimum(b[rest], th) - tiny * np.arange(len(rest))
        return np.r_[vp, vr].astype(np.float32)
    for i in range(n):
        p, rest = info[i]; X[i, np.r_[p, rest]] = values(i, np.median(B[i][rest]) if len(rest) else -1e9)
    for _ in range(sweeps):
        for i in range(n):
            p, rest = info[i]
            if len(rest) == 0:
                continue
            ths = np.unique(np.r_[np.quantile(B[i][rest], np.linspace(0, 1, levels)), B[i][p].min()]); c = np.r_[p, rest]
            V = X[:, c]; Pc = P[:, c]; best = None
            for th in ths:
                v = values(i, th); V[i] = v; g = tier_gain(V, Pc).sum()
                if best is None or g > best[0] + 1e-9:
                    best = (g, v)
            X[i, c] = best[1]
    return X

def infer(S, T, b1=2.2, b2=4.0, g=0.2, log=print, **kw):
    """S: standardised picture/caption scores, T: caption/caption cosine similarities"""
    n = len(S); L0 = sinkhorn(S * b1)
    smp = sample(b1 * S, b2 * T, **kw); log('sampled', smp.shape)
    P = conditional_marginals(b1 * S, b2 * T, smp); C = coassignment(smp, n)
    B = sinkhorn(g * np.log(P + 1e-7) + (1 - g) * np.log(np.exp(L0) + 1e-7), 10); P = np.exp(B)
    X = merge(B, P, diverse_lists(P, C)); log('merged')
    return X
