"""Dense multi-scale local descriptors -> flip-symmetric PCA -> EM Gaussian mixture -> pooled 0/1/2-order GMM statistics."""
import os, sys, ctypes, time
from native import build
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
F = np.ctypeslib.ndpointer(np.float32, flags='C'); I = np.ctypeslib.ndpointer(np.int32, flags='C'); i = ctypes.c_int; f = ctypes.c_float
_lib = None
def lib():
    global _lib
    if _lib is None:
        L = build('feat.cpp')
        L.orient_maps.argtypes = [F, i, i, F]; L.color_maps.argtypes = [F, i, i, F]; L.tri_filter.argtypes = [F, i, i, i, F]
        L.sample_desc.argtypes = [F, i, i, i, i, i, i, i, F, F]; L.norm_root.argtypes = [F, i, i, f]; L.norm_color.argtypes = [F, i, i]
        L.gmm_stats.argtypes = [F, i, i, F, i, I, F, F, F]
        G = np.ctypeslib.ndpointer(np.float64, flags='C')
        L.em_accum.argtypes = [F, F, i, i, i, i, i, G, G, G, G]
        _lib = L
    return _lib

SCALES = [1.0, 0.7071, 0.5, 0.3536, 0.25]
# kind, cell size, cells per side, stride, pca dims, image scales, colour weight in joint descriptors
CHANNELS = {
 'sift':  dict(kind='sift',  c=6, n=4, stride=4, dim=80, sc=(0, 1, 2, 3, 4)),
 'lcs':   dict(kind='lcs',   c=6, n=4, stride=4, dim=64, sc=(0, 1, 2, 3, 4)),
 'csift': dict(kind='csift', c=6, n=4, stride=6, dim=80, sc=(0, 1, 2, 3, 4)),
 'part':  dict(kind='joint', c=6, n=7, stride=6, dim=96, sc=(0, 1, 2, 3, 4), cw=0.12),
 'fine':  dict(kind='joint', c=3, n=4, stride=4, dim=80, sc=(0, 1), cw=0.25),
 'mid':   dict(kind='joint', c=6, n=4, stride=5, dim=80, sc=(0, 1, 2, 3, 4), cw=0.25),
 'scene': dict(kind='joint', c=6, n=10, stride=3, dim=96, sc=(2, 3, 4), cw=0.10),
}
def load(path):
    im = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    m = max(im.shape[:2])
    if m > 500:
        r = 500.0 / m; im = cv2.resize(im, (int(round(im.shape[1] * r)), int(round(im.shape[0] * r))), interpolation=cv2.INTER_AREA)
    return im.astype(np.float32) / 255.0

def _omap(ch, c):
    L = lib(); H, W = ch.shape; m = np.empty((H, W, 8), np.float32); L.orient_maps(np.ascontiguousarray(ch), H, W, m)
    o = np.empty_like(m); L.tri_filter(m, H, W, c, o); return o
def _cmap(im, c):
    L = lib(); H, W = im.shape[:2]; m = np.empty((H, W, 8), np.float32); L.color_maps(np.ascontiguousarray(im), H, W, m)
    o = np.empty_like(m); L.tri_filter(m, H, W, c, o); return o
def _sample(m, c, n, nb, stride):
    L = lib(); H, W = m.shape[:2]; cap = (H // stride + 1) * (W // stride + 1)
    d = np.empty((cap, n * n * nb), np.float32); p = np.empty((cap, 2), np.float32)
    k = L.sample_desc(m, H, W, c, n, n, nb, stride, d, p); return d[:k], p[:k]

def describe(im, names):
    """returns {name: (desc, pos(x,y,scale))}"""
    L = lib(); out = {k: ([], []) for k in names}
    need = set(s for k in names for s in CHANNELS[k]['sc'])
    for si, s in enumerate(SCALES):
        if si not in need: continue
        sm = im if s == 1.0 else cv2.resize(im, (max(8, int(round(im.shape[1] * s))), max(8, int(round(im.shape[0] * s)))), interpolation=cv2.INTER_AREA)
        lum = sm @ np.array([0.299, 0.587, 0.114], np.float32)
        cache = {}
        def om(which, c):
            if (which, c) not in cache:
                ch = lum if which == 'l' else ((sm[..., 0] - sm[..., 1]) * 0.7071 if which == 'o1' else (sm[..., 0] + sm[..., 1] - 2 * sm[..., 2]) * 0.4082)
                cache[which, c] = _omap(ch, c)
            return cache[which, c]
        def cm(c):
            if ('c', c) not in cache: cache['c', c] = _cmap(sm, c)
            return cache['c', c]
        for k in names:
            q = CHANNELS[k]; c, n, st = q['c'], q['n'], q['stride']
            if si not in q['sc'] or min(sm.shape[:2]) < c * n + 2: continue
            if q['kind'] == 'sift':
                d, p = _sample(om('l', c), c, n, 8, st); L.norm_root(d, len(d), d.shape[1], 0.01)
            elif q['kind'] == 'lcs':
                d, p = _sample(cm(c), c, n, 6, st); L.norm_color(d, len(d), n * n)
            elif q['kind'] == 'csift':
                a, p = _sample(om('o1', c), c, n, 8, st); L.norm_root(a, len(a), a.shape[1], 0.01)
                b, p = _sample(om('o2', c), c, n, 8, st); L.norm_root(b, len(b), b.shape[1], 0.01); d = np.concatenate([a, b], 1)
            elif q['kind'] == 'joint':
                a, p = _sample(om('l', c), c, n, 8, st); L.norm_root(a, len(a), a.shape[1], 0.01)
                b, p = _sample(cm(c), c, n, 6, st); L.norm_color(b, len(b), n * n); d = np.concatenate([a, b * q['cw']], 1)
            out[k][0].append(d); out[k][1].append(np.concatenate([p, np.full((len(p), 1), si, np.float32)], 1))
    return {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in out.items()}

def flip_perm(name):
    q = CHANNELS[name]; n = q['n']
    def ori(off): return [off + (y * n + (n - 1 - x)) * 8 + ((4 - o) % 8) for y in range(n) for x in range(n) for o in range(8)]
    def col(off): return [off + (y * n + (n - 1 - x)) * 6 + o for y in range(n) for x in range(n) for o in range(6)]
    return np.array({'sift': lambda: ori(0), 'lcs': lambda: col(0), 'csift': lambda: ori(0) + ori(n * n * 8), 'joint': lambda: ori(0) + col(n * n * 8)}[q['kind']]())

def _sample_job(a):
    path, names, m, seed = a; r = np.random.RandomState(seed); D = describe(load(path), names); o = {}
    for k, (d, p) in D.items():
        ix = r.choice(len(d), min(m, len(d)), replace=False); o[k] = (d[ix].copy(), p[ix].copy())
    return o

def coords(p):
    return np.stack([np.abs(p[:, 0] - 0.5) * 2 - 0.5, p[:, 1] - 0.5, (p[:, 2] - 1.5) / 4.0], 1).astype(np.float32)

def em_gmm(X, K, iters=30, seed=0, log=None, nt=4, BL=8192):
    """diagonal Gaussian mixture by Lloyd initialisation followed by closed-form EM updates"""
    r = np.random.RandomState(seed); X = np.ascontiguousarray(X, np.float32); N, D = X.shape; L = lib(); f4 = lambda a: np.ascontiguousarray(a, np.float32)
    def estep(A, B, c, hard):
        n = np.zeros(K); S1 = np.zeros((K, D)); S2 = np.zeros((K, D)); ll = np.zeros(1); A = f4(A.T); c = f4(c); B = None if B is None else f4(B.T)
        for a in range(0, N, BL):
            x = X[a:a + BL]; lp = x @ A
            if B is not None: lp += (x * x) @ B
            lp += c; L.em_accum(x, lp, len(x), D, K, hard, nt, n, S1, S2, ll)
        return n, S1, S2, ll[0] / N
    mu = X[r.choice(N, K, replace=False)].astype(np.float64); gv = X.var(0).astype(np.float64) + 1e-6
    for t in range(12):
        n, S1, S2, ll = estep(mu, None, -0.5 * (mu * mu).sum(1), 1)
        e = n < 5; mu = S1 / np.maximum(n, 1)[:, None]; v = S2 / np.maximum(n, 1)[:, None] - mu ** 2
        if e.any(): mu[e] = X[r.choice(N, e.sum(), replace=False)]; v[e] = gv
    w = np.maximum(n, 1) / np.maximum(n, 1).sum(); v = np.maximum(v, 0.05 * gv)
    for t in range(iters):
        n, S1, S2, ll = estep(mu / v, -0.5 / v, np.log(w) - 0.5 * (np.log(v).sum(1) + (mu * mu / v).sum(1)), 0)
        m = n + 1e-3; mu = S1 / m[:, None]; v = np.maximum(S2 / m[:, None] - mu ** 2, 0.01 * gv); w = m / m.sum()
    if log: log('gmm loglik %.3f' % ll)
    return dict(w=w.astype(np.float32), mu=mu.astype(np.float32), v=v.astype(np.float32))

def fit_codebooks(paths, names, K, pool, nimg=600, per=300, seed=0, log=print):
    r = np.random.RandomState(seed); ix = r.choice(len(paths), min(nimg, len(paths)), replace=False)
    S = pool.map(_sample_job, [(paths[j], names, per, seed * 100003 + int(j)) for j in ix], chunksize=8)
    M = {}
    for k in names:
        X = np.concatenate([s[k][0] for s in S]); p = coords(np.concatenate([s[k][1] for s in S])); pm = flip_perm(k)
        mean = X.mean(0, dtype=np.float64); mean = ((mean + mean[pm]) / 2).astype(np.float32); Z = X - mean
        C = (Z.T @ Z).astype(np.float64) / len(Z); C = (C + C[np.ix_(pm, pm)]) / 2
        ev, V = np.linalg.eigh(C); d = CHANNELS[k]['dim']; V = V[:, ::-1][:, :d]; ev = ev[::-1]
        sg = np.sign((V * V[pm]).sum(0)); od = np.argsort(-sg, kind='stable'); V = V[:, od].astype(np.float32); ns = int((sg > 0).sum()); Y = Z @ V
        sc = float(np.sqrt(ev[:d].mean())); lam = sc * 1.0 / 0.29  # coordinate scale comparable to an average component
        Y = np.concatenate([p * lam, Y], 1); ns += 3; sg = np.where(np.arange(Y.shape[1]) < ns, 1, -1).astype(np.float32)  # mirror-symmetric components first
        Y = np.concatenate([Y, Y * sg]).astype(np.float32)
        t = time.time(); g = em_gmm(Y, K, seed=seed, log=log)
        log('%s N=%d D=%d kept var %.3f, gmm %.1fs' % (k, len(Y), Y.shape[1], ev[:d].sum() / ev.sum(), time.time() - t))
        A = g['mu'] / g['v']; B = -0.5 / g['v']; c = np.log(g['w']) - 0.5 * (np.log(g['v']).sum(1) + (g['mu'] ** 2 / g['v']).sum(1))
        M[k] = dict(mean=mean, V=V, ns=ns, lam=lam, As=np.ascontiguousarray(A[:, :ns].T, np.float32), Aa=np.ascontiguousarray(A[:, ns:].T, np.float32), B=np.ascontiguousarray(B.T, np.float32), c=c.astype(np.float32), **g)
    return M

def encode(im, M, names):
    """signed-root normalised first and second order mixture statistics, pooled over an image and its mirror image"""
    L = lib(); D = describe(im, names); out = {}
    for k in names:
        m = M[k]; d, p = D[k]; K = len(m['w']); ns = m['ns']; dim = m['mu'].shape[1]; N = len(d); BL = 1024
        reg = np.zeros(BL, np.int32); C = coords(p) * m['lam']; mu, v, w = m['mu'], m['v'], m['w'][:, None]
        s0 = np.zeros(K, np.float32); s1 = np.zeros((K, dim), np.float32); s2 = np.zeros((K, dim), np.float32)
        x_ = np.empty((BL, dim), np.float32); lp_ = np.empty((3, BL, K), np.float32)
        for a in range(0, N, BL):
            n = min(BL, N - a); x = x_[:n]; x[:, :3] = C[a:a + n]; x[:, 3:] = (d[a:a + n] - m['mean']) @ m['V']; q, s, t = lp_[0, :n], lp_[1, :n], lp_[2, :n]
            np.dot(x * x, m['B'], out=q); q += m['c']; np.dot(x[:, :ns], m['As'], out=s); q += s; np.dot(x[:, ns:], m['Aa'], out=t)
            np.add(q, t, out=s); L.gmm_stats(x, n, dim, s, K, reg, s0, s1, s2)
            np.subtract(q, t, out=s); x[:, ns:] *= -1; L.gmm_stats(x, n, dim, s, K, reg, s0, s1, s2)
        n = max(s0.sum(), 1.0); s0 = s0[:, None]
        u = (s1 - mu * s0) / (np.sqrt(v * w) * n); z = (s2 - 2 * mu * s1 + (mu * mu - v) * s0) / (v * np.sqrt(2 * w) * n)
        x = np.concatenate([u, z], 1).ravel(); out[k] = (np.sign(x) * np.sqrt(np.abs(x))).astype(np.float16)
    return out

def fv_kernel(X, K, blk=1000):
    """linear kernel of component-wise (intra) normalised statistics; X float16 N x 2KD"""
    N = len(X); Z = np.empty(X.shape, np.float32); nb = np.empty((N, K, 2, 1), np.float32)
    for a in range(0, N, blk):
        z = X[a:a + blk].astype(np.float32).reshape(-1, K, 2, X.shape[1] // (2 * K)); nb[a:a + blk] = np.sqrt((z * z).sum(3, keepdims=True)); Z[a:a + blk] = z.reshape(len(z), -1)
    e = 0.1 * nb.mean((0, 1), keepdims=True)
    for a in range(0, N, blk):
        z = Z[a:a + blk].reshape(-1, K, 2, X.shape[1] // (2 * K)); z /= nb[a:a + blk] + e; z = z.reshape(len(z), -1); z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9; Z[a:a + blk] = z
    return Z @ Z.T

_G = {}
def _enc_init(M, names, bufs):
    from threadpoolctl import threadpool_limits
    _G['tl'] = threadpool_limits(1); cv2.setNumThreads(1); _G['M'] = M; _G['names'] = names; _G['mm'] = bufs
def _enc_job(a):
    j, path = a; o = encode(load(path), _G['M'], _G['names'])
    for k, v in o.items(): _G['mm'][k][j] = v
    return j
