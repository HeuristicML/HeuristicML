"""Closed-form cross-modal model. Several caption representations are each predicted from the image kernel by ridge regression;
canonical directions and held-out calibration turn the predictions into match scores. Episodes (folds of the labelled images and
finally the unlabelled gallery) are processed identically so that a bagged tree ensemble can be fitted on held-out episodes."""
import time, ctypes
import numpy as np, scipy.linalg as sl, scipy.sparse as sp
from text import Vocab, recalls, fmt
from cm import center, topeig, TextSpace
from native import build
f4 = np.float32

def factor(K, tr, te, lam):
    A, B = center(K, tr, te); n = len(A); A[np.diag_indices(n)] += lam * float(np.diag(A).mean())
    c, i1 = sl.lapack.spotrf(A, lower=1, overwrite_a=1); I, i2 = sl.lapack.spotri(c, lower=1, overwrite_c=1); assert i1 == 0 and i2 == 0
    I = np.tril(I); return I + np.tril(I, -1).T, B

def smooth(a, w=0.15):
    x = np.log(np.arange(len(a)) + 3.0); K = np.exp(-0.5 * ((x[:, None] - x[None]) / w) ** 2); return (K @ a) / K.sum(1)

def sinkhorn(L, r=5.0, it=50):
    """L captions x images log potentials -> balanced plan with unit caption sums and image sums r"""
    E = np.exp(L - L.max(1, keepdims=True)); b = np.ones(L.shape[1], f4)
    for _ in range(it): a = 1 / (E @ b + 1e-30); b = r / (E.T @ a + 1e-30)
    a = 1 / (E @ b + 1e-30); return a[:, None] * E * b[None]

# ---------------------------------------------------------------- caption representations
def fit_plda(G, lam, d, it=6):
    """G: images x 5 x dims. Directions with large between-image relative to within-image caption covariance"""
    D = G.shape[2]; M = G.mean(1); W = (G - M[:, None]).reshape(-1, D); m = M.mean(0); Sw = (W.T @ W) / (len(M) * 4); M = M - m; Sb = (M.T @ M) / len(M) - Sw / 5
    Sw[np.diag_indices(D)] += lam * np.trace(Sw) / D; L = np.linalg.cholesky(Sw.astype('d')); Li = sl.solve_triangular(L, np.eye(D), lower=True).astype(f4)
    e, U = topeig(Li @ Sb @ Li.T, d, it); return m, (Li.T @ U).astype(f4)

def within_between(G):
    M = G.mean(1); w = ((G - M[:, None]) ** 2).sum((0, 1)) / (len(M) * 4); return w, ((M - M.mean(0)) ** 2).mean(0) - w / 5

def word_vectors(X, G, idf, d=300):
    """positive pointwise mutual information between words of different captions of one image -> eigenvectors; X captions x words, G image x caption indicator"""
    XI = G @ X; C = np.asarray((XI.T @ XI - X.T @ X).todense(), np.float64); s = C.sum(1) + 1e-9
    pmi = np.maximum(np.log(np.maximum(C, 0.0) * s.sum() / (s[:, None] * s[None]) + 0.05), 0); ev, U = topeig(pmi, d, 5); return (U * np.sqrt(np.abs(ev))).astype(f4)

def chargrams(t): return [g for w in t for g in [('^' + w + '$')[i:i + 4] for i in range(max(1, len(w) - 1))]]

class Texts:
    def __init__(s, tl, tg, own, log):
        """tl labelled token lists, tg gallery token lists, own image of each labelled caption"""
        n = len(own) // 5; od = np.argsort(own, kind='stable'); s.caps = od.reshape(n, 5); s.sp = {}; s.n = n; al = [tl[i] for i in od]; s.log = log
        for name, a, b, v in (('base', al, tg, dict(min1=5, min2=20)), ('uni', al, tg, dict(min1=5, min2=10 ** 9)), ('char', [chargrams(t) for t in al], [chargrams(t) for t in tg], dict(min1=15, n=1))):
            V = Vocab(a, **v); X = V.counts(a); T = TextSpace(X, 1.5 if name == 'char' else 1.0, V.idf ** 0.8); s.sp[name] = (T(X), T(V.counts(b))); log('caption space', name, X.shape[1])
        V = Vocab(al, 3, 10 ** 9); s.idf = V.idf; s.X = V.counts(al); s.Xg = V.counts(tg)
    # labelled captions are stored image by image: caption rows of image i are 5i..5i+4
    def rows(s, im): return (np.asarray(im)[:, None] * 5 + np.arange(5)).ravel()
    def episode(s, tr, te):
        """yields (name, labelled features of images tr (n x 5 x D), gallery caption features); te None = unlabelled gallery"""
        for name in ('base', 'uni', 'char'):
            Yl, Yg = s.sp[name]; yield name, Yl, (Yg if te is None else Yl[s.rows(te)])
        Yl, Yg = s.sp['base']; full = len(tr) == s.n; A = Yl if full else Yl[s.rows(tr)]
        m, P = fit_plda(A.reshape(len(tr), 5, -1), 0.6, 700); El = (Yl - m) @ P; w, b = within_between(El[s.rows(tr)].reshape(len(tr), 5, -1)); g = (Yg if te is None else Yl[s.rows(te)]); Eg = (g - m) @ P
        s.E = Eg[:, :600]; q = 1 / np.sqrt(np.maximum(w + b, 1e-6)); yield 'plda', (El * q).astype(f4), (Eg * q).astype(f4)
        r = s.rows(tr); G = sp.csr_matrix((np.ones(len(r), f4), (np.repeat(np.arange(len(tr)), 5), np.arange(len(r)))), shape=(len(tr), len(r)))
        WV = word_vectors(s.X[r], G, s.idf); f = lambda X: X.multiply(s.idf[None].astype(f4)).tocsr() @ WV; nz = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)
        A = nz(f(s.X)); g = nz(f(s.Xg)) if te is None else A[s.rows(te)]; mu = A[r].mean(0); C = (A[r] - mu).T @ (A[r] - mu) / len(r); e, Q = np.linalg.eigh(C.astype('d')); Pm = (Q / np.sqrt(np.maximum(e, 0) + 0.1 * e.mean())).astype(f4)
        yield 'pmi', (A - mu) @ Pm, (g - mu) @ Pm

# ---------------------------------------------------------------- scores
def project(I, B, Y, Yg, d):
    """Y mean caption features of the training images -> held-out style canonical coordinates of gallery images and captions"""
    m = Y.mean(0); al = I @ (Y - m); loo = (Y - m) - al / np.diag(I)[:, None]; e, W = topeig((loo.T @ loo) / len(loo), min(d, Y.shape[1] - 60)); return ((B @ al) @ W).astype(f4), ((Yg - m) @ W).astype(f4)

def moments(Zx, ZY):
    M = ZY.reshape(len(Zx), 5, -1).mean(1); return (M * Zx).mean(0), (Zx ** 2).mean(0), (ZY ** 2).mean(0)

def match(A, B, prof, gx=0.5, gy=0.6):
    b, r2, vy = prof; r2 = np.clip(r2, 0, 0.95); res = vy * (1 - r2); A = A * b; tot = np.sqrt(r2.sum())
    A = A * (tot / np.linalg.norm(A / np.sqrt(res), axis=1, keepdims=True)) ** gx; B = B * (tot / np.linalg.norm(B * np.sqrt(r2 / vy), axis=1, keepdims=True)) ** gy
    return ((A / res) @ B.T).astype(f4)

_mc = None
def sample(S, T, chains=8, burn=200, rec=100, gap=4, t0=3.0, qs=1.0, nn=24, seed=0, nt=4):
    """posterior marginals of balanced caption->image assignments by Metropolis swaps"""
    global _mc
    I16 = np.ctypeslib.ndpointer(np.int16, flags='C'); F = np.ctypeslib.ndpointer(np.float32, flags='C'); I32 = np.ctypeslib.ndpointer(np.int32, flags='C'); i = ctypes.c_int; f = ctypes.c_float
    if _mc is None:
        _mc = build('gibbs.cpp'); _mc.sample_assign.argtypes = [F, F, i, i, I32, i, i, i, i, f, f, i, i, ctypes.c_int64, I16, ctypes.POINTER(ctypes.c_double)]; _mc.marginals.argtypes = [I16, i, i, i, F]
    nI, nC = S.shape; init = np.repeat(np.arange(nI), nC // nI)[np.argsort(np.random.RandomState(seed).rand(nC))].astype(np.int32); out = np.zeros((chains * rec, nC), np.int16); a = ctypes.c_double()
    _mc.sample_assign(np.ascontiguousarray(S, f4), np.ascontiguousarray(T, f4), nI, nC, init, chains, burn, rec, gap, t0, qs, nn, nt, seed + 1, out, ctypes.byref(a))
    P = np.zeros((nI, nC), f4); _mc.marginals(out, len(out), nI, nC, P); return P

def lsm(X, ax): m = X.max(ax, keepdims=True); return X - m - np.log(np.exp(X - m).sum(ax, keepdims=True))
def ranks(X, ax): o = np.argsort(-X, ax); r = np.empty_like(o); np.put_along_axis(r, o, np.arange(X.shape[ax]).reshape((-1, 1) if ax == 0 else (1, -1)), ax); return r
def knn_weights(t, be, k=30):
    W = np.exp(be * (t - 1)); np.fill_diagonal(W, 0); W *= W >= np.partition(W, -k, 1)[:, -k:-k + 1]; return W / W.sum(1, keepdims=True)

def pair_features(S, members, A, nr, seed):
    """evidence for candidate image-caption pairs from the scores, the balanced plan, caption neighbours and sampled assignments"""
    t = A @ A.T; Q = sinkhorn(0.45 * S.T).T; lq = np.log(Q + 1e-9); P1 = sample(0.45 * S, 2.0 * t, seed=seed); P2 = sample(0.6 * S, 3.0 * t, seed=seed + 50)
    rc = ranks(Q, 0); rr = ranks(Q, 1); i, j = np.nonzero((rc < 40) | (rr < 60) | (P2 > 0.02))
    U1 = Q @ knn_weights(t, 12.0).T; U2 = (S * 0.45) @ knn_weights(t, 6.0).T; U2 -= U2.max(0, keepdims=True); R2 = Q ** 1.5; R2 /= R2.sum(1, keepdims=True); RT = R2 @ t - R2
    np.fill_diagonal(t, -1); top = np.partition(t, -4, 1)[:, -4:]; np.fill_diagonal(t, 1)
    fe = [lq, lsm(0.45 * S, 0), lsm(0.45 * S, 1), np.log1p(rc), np.log1p(rr), np.log(P1 + 1e-3), np.log(P2 + 1e-3), np.log(U1 + 1e-5), U2, RT] + [lsm(0.45 * m, 0) for m in members]
    X = np.stack([a[i, j] for a in fe] + [lq.max(0)[j], lq.max(1)[i], nr[j], top.max(1)[j], top.mean(1)[j], np.log(P2.max(0) + 1e-3)[j]], 1).astype(f4)
    return X, i, j, Q, t

def learn_and_rank(G, own, tl, tg, log, nfold=4, lam=0.2, d=512):
    from sklearn.ensemble import RandomForestClassifier
    from decide import row_lists, merge
    n = len(own) // 5; T = Texts(tl, tg, own, log); folds = np.sort(np.random.RandomState(1).permutation(n)[:1000 * nfold].reshape(nfold, -1), 1)
    eps = [(np.setdiff1d(np.arange(n), f), f) for f in folds] + [(np.arange(n), None)]; Z = [{} for _ in eps]; E = []
    for k, (tr, te) in enumerate(eps):
        I, B = factor(G, tr, np.arange(n, len(G)) if te is None else te, lam)
        for name, Yl, Yg in T.episode(tr, te): Z[k][name] = project(I, B, Yl.reshape(n, 5, -1).mean(1)[tr], Yg, d)
        E.append(T.E); log('episode', k, 'done')
    names = list(Z[0]); S = [dict() for _ in eps]
    for m in names:
        c, v, vy = [np.mean([moments(*Z[k][m])[q] for k in range(nfold)], 0) for q in range(3)]; prof = (smooth(c) / smooth(v), smooth(c) ** 2 / smooth(v) / smooth(vy), smooth(vy))
        for k in range(len(eps)): S[k][m] = match(*Z[k][m], prof)
    w, b = [smooth(np.mean([within_between(E[k].reshape(-1, 5, E[k].shape[1]))[q] for k in range(nfold)], 0)) for q in range(2)]; sc = np.sqrt(np.maximum(b, 1e-4) / w / (w + np.maximum(b, 1e-4)))
    data = []; truth = np.repeat(np.arange(1000), 5)
    for k in range(len(eps)):
        M = [S[k][m] for m in names]; avg = sum(M) / len(M); A = E[k] * sc; nr = np.linalg.norm(A, axis=1); A = (A / nr[:, None]).astype(f4); pf = pair_features(avg, M, A, nr, k); data.append(pf)
        if k < nfold: log('held-out fold', k, 'balanced plan', fmt(recalls(pf[3], truth)))
    X = np.concatenate([x[0] for x in data[:-1]]); y = np.concatenate([truth[x[2]] == x[1] for x in data[:-1]]); log('pairs', X.shape, 'positive rate %.4f' % y.mean())
    rf = RandomForestClassifier(150, min_samples_leaf=40, max_features=5, max_samples=0.25, n_jobs=4, random_state=0).fit(X, y); log('trees fitted')
    X, i, j, Q, t = data[-1]; P = np.full(Q.shape, 1e-6); P[i, j] = rf.predict_proba(X)[:, 1]; P += 1e-3 * Q
    L = row_lists(np.sqrt(P * Q), t, 1.5); M, info = merge(P, L); log('merge', info); return M, P, Q
