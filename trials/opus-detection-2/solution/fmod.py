import ctypes, numpy as np, cv2, os, time
from ssmod import P
cv2.setNumThreads(0)
_d = os.path.dirname(os.path.abspath(__file__))
LF = ctypes.CDLL(os.path.join(_d, 'libfeats.so'))
SCALES = [1.41421, 1.0, 0.7071, 0.5, 0.35355, 0.25, 0.17678]

def pyramid(bgr):
    H, W = bgr.shape[:2]; b = []; l = []
    for s in SCALES:
        w, h = max(24, int(round(W * s))), max(24, int(round(H * s)))
        im = bgr if s == 1.0 else cv2.resize(b[-1] if s < 0.5 else bgr, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        b.append(np.ascontiguousarray(im)); l.append(cv2.cvtColor(im, cv2.COLOR_BGR2LAB))
    return b, l

def _ptrs(arrs):
    return (ctypes.c_void_p * len(arrs))(*[a.ctypes.data for a in arrs])

def desc_sample(bgr, maxn, seed):
    b, l = pyramid(bgr)
    Ws = np.array([x.shape[1] for x in b], np.int32); Hs = np.array([x.shape[0] for x in b], np.int32)
    s = np.empty((maxn, 128), np.float32); c = np.empty((maxn, 96), np.float32)
    n = LF.desc_sample(len(b), _ptrs(b), _ptrs(l), P(Ws), P(Hs), maxn, ctypes.c_uint(seed), P(s), P(c))
    return s[:n], c[:n]

def feat_run(bgr, pr, boxes, F, flip=False, reuse=False):
    """boxes: n x 6 int32 (x0,y0,x1,y1,hier,node), F: n x D float32 C-contiguous view"""
    if flip: bgr = cv2.flip(bgr, 1)
    b, l = ([bgr] * len(SCALES),) * 2 if reuse else pyramid(bgr)   # reuse: same thread, same image as the previous call
    Ws = np.array([x.shape[1] for x in b], np.int32); Hs = np.array([x.shape[0] for x in b], np.int32)
    boxes = np.ascontiguousarray(boxes, np.int32); lab = pr['lab']; mer = np.ascontiguousarray(pr['mer'])
    assert F.dtype == np.float32 and F.shape[0] >= len(boxes)
    LF.feat_run(len(b), _ptrs(b), _ptrs(l), P(Ws), P(Hs), bgr.shape[1], bgr.shape[0], int(flip), P(lab), lab.shape[2], lab.shape[1], lab.shape[0],
                P(pr['nl']), P(pr['nm']), P(mer), len(boxes), P(boxes), P(F), F.strides[0] // 4, int(reuse))

def layout():
    o = np.zeros(9, np.int32); LF.feat_layout(P(o)); return o

def pca(X, d):
    m = X.mean(0); Z = X - m; C = (Z.T @ Z) / len(Z)
    w, V = np.linalg.eigh(C.astype(np.float64)); V = V[:, ::-1][:, :d]
    return np.ascontiguousarray(V.astype(np.float32)), m.astype(np.float32), w[::-1]

def gmm_em(X, K, iters=25, seed=0):
    """Diagonal-covariance GMM by k-means initialisation and exact EM updates."""
    rng = np.random.RandomState(seed); N, D = X.shape
    mu = X[rng.choice(N, K, replace=False)].copy()
    x2 = (X * X).sum(1)
    for it in range(12):
        d = x2[:, None] - 2 * X @ mu.T + (mu * mu).sum(1)[None]
        a = d.argmin(1); cnt = np.bincount(a, minlength=K).astype(np.float32)
        for k in range(D): pass
        S = np.zeros((K, D), np.float32)
        R = np.zeros((N, K), np.float32); R[np.arange(N), a] = 1
        S = R.T @ X
        bad = cnt < 10
        mu = S / np.maximum(cnt, 1)[:, None]
        if bad.any(): mu[bad] = X[rng.choice(N, bad.sum(), replace=False)]
    gv = X.var(0); w = np.maximum(cnt, 1) / N
    var = np.maximum((R.T @ (X * X)) / np.maximum(cnt, 1)[:, None] - mu * mu, 0.02 * gv)
    X2 = X * X
    for it in range(iters):
        l = np.log(w) - 0.5 * np.log(var).sum(1) - 0.5 * (mu * mu / var).sum(1) + X @ (mu / var).T - 0.5 * X2 @ (1 / var).T
        l -= l.max(1, keepdims=True); np.exp(l, out=l); l /= l.sum(1, keepdims=True)
        n = l.sum(0) + 1e-3
        mu = (l.T @ X) / n[:, None]; var = np.maximum((l.T @ X2) / n[:, None] - mu * mu, 0.02 * gv); w = n / n.sum()
    return w.astype(np.float32), mu.astype(np.float32), var.astype(np.float32)

def set_dict(D):
    for i in (0, 1):
        V, m = D['pca'][i]; LF.set_pca(i, V.shape[0], V.shape[1], P(V), P(m))
    for i in range(3):
        w, mu, var, uv = D['gmm'][i]
        w = np.ascontiguousarray(w); mu = np.ascontiguousarray(mu); var = np.ascontiguousarray(var)
        LF.set_gmm(i, len(w), mu.shape[1], P(w), P(mu), P(var), int(uv))
    LF.set_opts(D['spm'], D['hogn'], ctypes.c_float(D['levpow']), int(D.get('reg', 0)))
    return layout()

def learn_dict(images, d1=32, d2=24, K=(64, 16, 32), var=(1, 0, 1), spm=4, hogn=8, levpow=1.0, per=200, ex=None, seed=0):
    f = lambda t: desc_sample(t[1](), per, t[0] + 1)
    R = list(ex.map(f, list(enumerate(images)))) if ex else [f(t) for t in enumerate(images)]
    S = np.concatenate([r[0] for r in R]); C = np.concatenate([r[1] for r in R])
    V1, m1, w1 = pca(S, d1); V2, m2, w2 = pca(C, d2)
    y1 = (S - m1) @ V1; y2 = (C - m2) @ V2
    g = [gmm_em(y1, K[0], seed=seed), gmm_em(y1, K[1], seed=seed + 1), gmm_em(y2, K[2], seed=seed + 2)]
    return dict(pca=[(V1, m1), (V2, m2)], gmm=[g[i] + (var[i],) for i in range(3)], spm=spm, hogn=hogn, levpow=levpow,
                info=(w1[:d1].sum() / w1.sum(), w2[:d2].sum() / w2.sum(), len(S)))
