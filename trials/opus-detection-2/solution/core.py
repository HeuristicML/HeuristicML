"""Shared helpers: numerics (direct solves), window sampling, NMS, evaluation, stage-2 features."""
import os, time, pickle, threading, ctypes, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from scipy.linalg import blas, lapack
from common import *
from ssmod import run_ss
import fmod
from fmod import P
EX = ThreadPoolExecutor(4)
T0 = float(os.environ.get('START_TIME', time.time()))
def now(): return time.time() - T0
def log(*a): print('[%.0fs]' % now(), *a, flush=True)
LP = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libpost.so'))

def imread(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: raise IOError(p)
    return im
def props(path):
    q = run_ss(imread(path), ks=(50., 150.)); q['boxes'] = q['boxes'][:4000]
    return q

def class_iou(boxes0, ann):
    b, c, d = ann; n = len(boxes0); Y = np.zeros((n, 20), np.float32); ign = np.zeros((n, 20), bool)
    if len(b) == 0: return Y, ign, None
    I = iou_mat(boxes0.astype(np.float32) + 1, b)
    for j in range(len(b)):
        if d[j]: ign[:, c[j]] |= I[:, j] >= 0.3
        else: np.maximum(Y[:, c[j]], I[:, j], out=Y[:, c[j]])
    return Y, ign, I

def sample_windows(pr, ann, rng, npos, npart, nbg):
    b4 = pr['boxes'][:, :4]; Y, ign, I = class_iou(b4, ann); mx = Y.max(1); sel = []
    if I is not None:
        for j in range(I.shape[1]):
            if ann[2][j]: continue
            c = np.where((I[:, j] >= 0.5) & (Y[:, ann[1][j]] <= I[:, j] + 1e-6))[0]
            if len(c) == 0: continue
            o = c[np.argsort(-I[c, j])]; top = o[:2]; rest = o[2:]
            if len(rest) > npos - 2: rest = rng.choice(rest, npos - 2, replace=False)
            sel += [top, rest]
    ok = ~(ign.any(1) & (mx < 0.5))
    part = np.where((mx >= 0.1) & (mx < 0.5) & ok)[0]; bg = np.where((mx < 0.1) & ok)[0]
    if len(part) > npart: part = rng.choice(part, npart, replace=False)
    if len(bg) > nbg: bg = rng.choice(bg, nbg, replace=False)
    s = np.unique(np.concatenate(sel + [part, bg])).astype(int)
    return s, Y, ign, I

def syrk(A, X): return blas.ssyrk(1.0, X.T, trans=0, beta=1.0, c=A, overwrite_c=1, lower=1)
def solve_in(G, b, lam):
    """Direct Cholesky solve of (G + diag(lam)) W = b; G is overwritten (lower triangle stored)."""
    i = np.arange(len(G)); G[i, i] += lam
    L, info = lapack.spotrf(G, lower=1, overwrite_a=1, clean=0)
    if info: raise RuntimeError('cholesky failed %d' % info)
    W, info = lapack.spotrs(L, np.asfortranarray(b, np.float32), lower=1); return np.ascontiguousarray(W)
def bbox_targets(b, g):
    w = b[:, 2] - b[:, 0] + 1.; h = b[:, 3] - b[:, 1] + 1.; cx = b[:, 0] + w / 2; cy = b[:, 1] + h / 2
    W = g[:, 2] - g[:, 0] + 1.; H = g[:, 3] - g[:, 1] + 1.; gx = g[:, 0] + W / 2; gy = g[:, 1] + H / 2
    return np.stack([(gx - cx) / w, (gy - cy) / h, np.log(W / w), np.log(H / h)], 1).astype(np.float32)
def bbox_apply(b, t, W, H):
    w = b[:, 2] - b[:, 0] + 1; h = b[:, 3] - b[:, 1] + 1; cx = b[:, 0] + w / 2 + t[:, 0] * w; cy = b[:, 1] + h / 2 + t[:, 1] * h
    nw = w * np.exp(np.clip(t[:, 2], -.5, .5)); nh = h * np.exp(np.clip(t[:, 3], -.5, .5))
    x0 = np.clip(cx - nw / 2, 0, W - 2); y0 = np.clip(cy - nh / 2, 0, H - 2)
    return np.stack([x0, y0, np.maximum(np.minimum(cx + nw / 2 - 1, W - 1), x0 + 1), np.maximum(np.minimum(cy + nh / 2 - 1, H - 1), y0 + 1)], 1)

def nmsc(boxes, S, c, thr=0.4, maxin=400, maxk=30):
    k = np.empty(maxk, np.int32)
    n = LP.nms_c(len(boxes), P(boxes), ctypes.c_void_p(S.ctypes.data + 4 * c), S.shape[1], ctypes.c_float(thr), maxin, maxk, P(k))
    return k[:n].copy()

def kmeans(X, K, seed=0, it=25):
    r = np.random.RandomState(seed); mu = X[r.choice(len(X), K, replace=len(X) < K)].copy()
    for _ in range(it):
        a = ((X * X).sum(1)[:, None] - 2 * X @ mu.T + (mu * mu).sum(1)[None]).argmin(1)
        for k in range(K):
            m = a == k
            mu[k] = X[m].mean(0) if m.any() else X[r.randint(len(X))]
    return a

def ap11(scores, tp, npos):
    o = np.argsort(-scores, kind='stable'); t = tp[o]; t = t[t >= 0]
    ctp = np.cumsum(t); n = np.arange(1, len(t) + 1); rec = ctp / max(npos, 1); pre = ctp / n
    return 100 * np.mean([pre[rec >= r * 0.1 - 1e-12].max() if (rec >= r * 0.1 - 1e-12).any() else 0 for r in range(11)])
def match(bx, sc, ann, c):
    b, cl, d = ann; m = cl == c; t = np.zeros(len(sc))
    if m.any() and len(sc):
        I = iou_mat(bx.astype(np.float32), b[m]); dd = d[m]; j = I.argmax(1); v = I[np.arange(len(sc)), j]; used = set()
        for k in np.argsort(-sc, kind='stable'):
            if v[k] >= 0.5:
                if dd[j[k]]: t[k] = -1
                elif j[k] not in used: used.add(j[k]); t[k] = 1
    return t
def eval_dets(dets, anns):
    aps = []
    for c in range(20):
        npos = sum(int(((anns[i][1] == c) & (anns[i][2] == 0)).sum()) for i, _, _ in dets[c])
        S = np.concatenate([s for _, _, s in dets[c]]); T = np.concatenate([match(b, s, anns[i], c) for i, b, s in dets[c]])
        aps.append(ap11(S, T, npos) if len(S) and npos else 0.0)
    return np.array(aps)

# ---------------------------------------------------------------- stage 2
def presence(anns):
    Y = np.zeros((len(anns), 20), np.float32)
    for i, (b, c, d) in enumerate(anns):
        for cc, dd in zip(c, d): Y[i, cc] = max(Y[i, cc], 0.5 if dd else 1.0)
    return Y
def krr_context(FI, Y2, fold2, FT, lam=0.1, gam=2.0):
    """Closed-form kernel ridge on whole-image descriptors: out-of-fold training scores and test scores."""
    N2 = len(FI); K = FI @ FI.T; sc = np.trace(K) / N2; mu = Y2.mean(0); d1 = np.diag(K).copy() / sc
    K = np.exp(-gam * ((d1[:, None] + d1[None]) / 2 - K / sc)).astype(np.float32); dt = (FT * FT).sum(1) / sc
    Kt = np.exp(-gam * ((dt[:, None] + d1[None]) / 2 - (FT @ FI.T) / sc)).astype(np.float32); out = np.zeros_like(Y2)
    for f in np.unique(fold2):
        tr = np.where(fold2 != f)[0]; te = np.where(fold2 == f)[0]
        a = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr), dtype=np.float32), Y2[tr] - mu); out[te] = K[np.ix_(te, tr)] @ a
    a = np.linalg.solve(K + lam * np.eye(N2, dtype=np.float32), Y2 - mu)
    return out + mu, Kt @ a + mu

def score_stats(R, key, no):
    """per-class location / scale of every stage-1 output from out-of-fold training candidates"""
    A = np.concatenate([R[i]['S'][::5, :no] for i in key]).astype(np.float32); mu = np.quantile(A, .97, axis=0); return mu.astype(np.float32), (np.quantile(A, .997, axis=0) - mu + 1e-6).astype(np.float32)
def normed(r, st, NCLS):
    Z = (r['S'][:, :len(st[0])].astype(np.float32) - st[0]) / st[1]; cl = []; o = 120
    for K in NCLS: cl.append(Z[:, o:o + 20 * K].reshape(len(Z), 20, K)); o += 20 * K
    A = (2 * Z[:, :20] + Z[:, 20:40] + sum(x.max(2) for x in cl)) / (3 + len(cl)); return Z, cl, np.ascontiguousarray(A, np.float32)
def presence_model(C1, M1, Y, C2, M2, fd, lam=30.):
    """image-level class presence by ridge regression on context scores and window maxima (out-of-fold for training images)"""
    A = np.concatenate([C1, M1], 1); B = np.concatenate([C2, M2], 1)
    def ridge(A, Y, B):
        m = A.mean(0); s = A.std(0) + 1e-6; Z = (A - m) / s; ym = Y.mean(0); return ((B - m) / s) @ np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y - ym)) + ym
    P1 = np.zeros_like(C1)
    for f in np.unique(fd): P1[fd == f] = ridge(A[fd != f], Y[fd != f], A[fd == f])
    return P1.astype(np.float32), ridge(A, Y, B).astype(np.float32)
def survivors(r, cx, st, NCLS, pm=None, thr=.3, mk=15):
    """class-wise NMS on the averaged stage-1 score, then descriptive features for each surviving window"""
    b = np.ascontiguousarray(r['b'], np.float32); n = len(b); W, H = r['size']; Z, cl, A = normed(r, st, NCLS); n0 = r.get('n0', n)
    w = b[:, 2] - b[:, 0] + 1; h = b[:, 3] - b[:, 1] + 1
    geo = np.stack([np.log(w / W), np.log(h / H), np.log(w / h), np.log(w * h / (W * H)), (b[:, 0] + w / 2) / W, (b[:, 1] + h / 2) / H, np.log(w), np.log(h), b[:, 0] / W, b[:, 1] / H, b[:, 2] / W, b[:, 3] / H, np.arange(n) >= n0], 1)
    St = np.ascontiguousarray(A.T * .2); cf = np.empty((n, 20, 6), np.float32); LP.ctx_feats(n, 20, P(b), P(St), P(cf)); mx = A.max(0)
    srt = np.sort(A, 1); oth = np.where(A >= srt[:, -1:], srt[:, -2:-1], srt[:, -1:]); out = []
    for c in range(20):
        q = nmsc(b, A, c, thr, 400, mk); s = A[q, c]; m = len(q)
        X = np.concatenate([s[:, None], Z[q][:, [c, 20 + c, 40 + c, 60 + c, 80 + c, 100 + c]]] + [np.sort(x[q, c], 1)[:, ::-1][:, :2] for x in cl] + [np.full((m, 1), mx[c]), oth[q, c][:, None], (s - oth[q, c])[:, None], cf[q, c],
                            (s - s.mean())[:, None], (s[:1].repeat(m) - s)[:, None], (np.r_[s[min(1, m - 1)], s[:1].repeat(m - 1)] - s)[:, None], np.full((m, 1), cx[c]), np.arange(m)[:, None], geo[q],
                            np.sort(np.delete(mx, c))[::-1][None, :2].repeat(m, 0), np.full((m, 1), cx[c] - np.delete(cx, c).max()), np.full((m, 1), pm[c]), np.full((m, 1), pm[c] - np.delete(pm, c).max())], 1).astype(np.float32)
        out.append((q, X))
    return out
def fit_trees(Z, Y, I, s0, nimg, nb=8, nt=20, top=8000, mf=.4, leaf=8, wcap=3., seed=0):
    """Impurity-based extremely randomised trees, bagged over images, shared by all classes."""
    from sklearn.ensemble import ExtraTreesClassifier
    sel = [(lambda o: o[Y[c][o] >= 0])(np.argsort(-s0[c], kind='stable')[:top]) for c in range(20)]
    XX = np.concatenate([Z[c][sel[c]] for c in range(20)]); YY = np.concatenate([Y[c][sel[c]] for c in range(20)]) == 1; II = np.concatenate([I[c][sel[c]] for c in range(20)])
    CC = np.concatenate([np.full(len(sel[c]), c) for c in range(20)]); np_ = np.maximum(1, np.bincount(CC[YY], minlength=20)); w = np.minimum(np.median(np_) * 1.5 / np_, wcap)[CC]
    r = np.random.RandomState(seed); M = []
    for b in range(nb):
        q = (r.rand(nimg) < .6)[II]
        M.append(ExtraTreesClassifier(nt, max_features=mf, min_samples_leaf=leaf, n_jobs=4, random_state=seed * 1000 + b).fit(XX[q], YY[q], sample_weight=w[q]))
    return M
def fit_class_trees(X, Y, s0, top=5000, nt=120, seed=0):
    from sklearn.ensemble import ExtraTreesClassifier
    o = np.argsort(-s0, kind='stable')[:top]; o = o[Y[o] >= 0]; y = Y[o] == 1
    if y.sum() < 3: return None
    return ExtraTreesClassifier(nt, max_features=.4, min_samples_leaf=8, n_jobs=4, random_state=seed).fit(X[o], y, sample_weight=1 + 4 * y)
def fit_lda(Z, Y, s0, top=6000, lam=.3):
    o = np.argsort(-s0, kind='stable')[:top]; o = o[Y[o] >= 0]; y = Y[o] == 1; X = Z[o]; m, sd = X.mean(0), X.std(0) + 1e-6; A = (X - m) / sd
    w = np.where(y, .5 / max(1, y.sum()), .5 / max(1, (~y).sum())); mu = (w[:, None] * A).sum(0); G = ((A - mu) * w[:, None]).T @ (A - mu) + lam * np.eye(A.shape[1])
    return m, sd, mu, np.linalg.solve(G, ((A - mu) * w[:, None]).T @ (y - .5))
