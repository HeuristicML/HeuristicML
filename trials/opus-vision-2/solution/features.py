"""Hand-crafted picture representations.
Dense local descriptors (gradient histograms, colour statistics, colour gradients, LBP, self-similarity, normalised colour patches)
are summarised by the first/second order deviations from a Gaussian mixture (Fisher vectors).  Codebooks: PCA (eigenproblem) + GMM (EM).
A few global descriptors complete the set.  No neural networks, no gradient-based fitting."""
import os, sys, time, mmap, ctypes
import numpy as np, cv2
import scipy.fft as sfft
from multiprocessing import get_context
from threadpoolctl import threadpool_limits
cv2.setNumThreads(1)
AREA, CELL, STEP = 100000, 6, 4
SCALES = (1.0, 0.7071, 0.5, 0.35355, 0.25)
OFFS = np.array((-9, -3, 3, 9), np.int64)
TRI = (np.minimum(np.arange(1, 12), np.arange(11, 0, -1)) / 36.0).astype(np.float32)
NREG = 5  # whole, 3 horizontal strips, centre
CFG = dict(sift=(256, 62), lcs=(256, 62), csift=(256, 62), lbp=(256, 62), ssim=(256, 30), patch=(256, 62),
           bighog=(256, 62), bigcol=(256, 62), clbp=(256, 62))
BIG = np.array([-21, -15, -9, -3, 3, 9, 15, 21], np.int64)   # 8x8 cells: whole-object templates
FIRST_SCALE = dict(bighog=1, bigcol=1, clbp=1)
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
_l = ctypes.c_long

def build(name):
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, name + '.cpp')
    d = os.environ.get('BUILD_DIR', '/output')
    so = os.path.join(d, 'lib%s_%d.so' % (name, int(os.path.getmtime(src))))
    if not os.path.exists(so):
        r = os.system('g++ -O3 -march=native -mprefer-vector-width=512 -ffast-math -fopenmp -shared -fPIC -o %s.tmp %s && mv %s.tmp %s' % (so, src, so, so))
        if r:
            os.system('g++ -O3 -ffast-math -fopenmp -shared -fPIC -o %s.tmp %s && mv %s.tmp %s' % (so, src, so, so))
    return ctypes.CDLL(so)
LIB = build('native')

def load(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    s = (AREA / (h * w)) ** 0.5
    im = cv2.resize(im, (max(48, round(w * s)), max(48, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return im.astype(np.float32) / 255.0

def to_lab(x):
    lab = cv2.cvtColor(x, cv2.COLOR_BGR2Lab)
    lab[..., 0] /= 100.0
    lab[..., 1:] /= 80.0
    return lab

def ori_maps(ch):
    ch = np.ascontiguousarray(ch, np.float32)
    m = np.empty(ch.shape + (8,), np.float32)
    LIB.ori8(_p(ch), _l(ch.shape[0]), _l(ch.shape[1]), _p(m))
    return cv2.sepFilter2D(m, -1, TRI, TRI, borderType=cv2.BORDER_REFLECT_101)

def grid(H, W, b=11):
    ys = np.arange(b, H - b, STEP); xs = np.arange(b, W - b, STEP)
    return (ys + (H - b - 1 - ys[-1]) // 2).astype(np.int64), (xs + (W - b - 1 - xs[-1]) // 2).astype(np.int64)

def sample(maps, ys, xs, off=OFFS):
    c = maps.shape[2]; k = len(off)
    out = np.empty((len(ys) * len(xs), k * k * c), np.float32)
    maps = np.ascontiguousarray(maps, np.float32)
    LIB.sample_grid(_p(maps), _l(maps.shape[1]), _l(c), _p(ys), _l(len(ys)), _p(xs), _l(len(xs)), _p(off), _l(k), _p(out))
    return out

# ---- uniform LBP tables and mirror permutations (used to average every representation over left/right reflection)
def _umap():
    m = np.full(256, 58, np.uint8); k = 0; inv = {}
    for c in range(256):
        b = [(c >> i) & 1 for i in range(8)]
        if sum(b[i] != b[(i + 1) % 8] for i in range(8)) <= 2:
            m[c] = k; inv[k] = c; k += 1
    return m, inv
UMAP, UINV = _umap()
SHIFTS = [(int(np.rint(round(r * np.sin(2 * np.pi * k / n), 6))), int(np.rint(round(r * np.cos(2 * np.pi * k / n), 6)))) for r, n in ((3, 8), (6.5, 12), (11, 16)) for k in range(n)]
POFF = np.array([-10, -7, -4, -1, 1, 4, 7, 10], np.int64)

def perms():
    P = {}
    mir = [2, 1, 0, 7, 6, 5, 4, 3]
    mc = lambda c: sum(((c >> i) & 1) << mir[i] for i in range(8))
    cell = np.arange(16).reshape(4, 4)[:, ::-1].ravel()
    oq = np.array([(4 - k) % 8 for k in range(8)])
    P['sift'] = (cell[:, None] * 8 + oq[None]).ravel()
    P['csift'] = np.concatenate([P['sift'], P['sift'] + 128])
    P['lcs'] = (cell[:, None] * 6 + np.arange(6)[None]).ravel()
    lm = np.array([UMAP[mc(UINV[k])] if k in UINV else 58 for k in range(59)])
    P['lbp'] = (np.array([1, 0, 3, 2])[:, None] * 59 + lm[None]).ravel()
    P['ssim'] = np.array([min(range(len(SHIFTS)), key=lambda i: abs(SHIFTS[i][0] - a) + abs(SHIFTS[i][1] + b)) for a, b in SHIFTS])
    c8 = np.arange(64).reshape(8, 8)[:, ::-1].ravel()
    P['patch'] = P['bigcol'] = (c8[:, None] * 3 + np.arange(3)[None]).ravel()
    P['bighog'] = (c8[:, None] * 8 + oq[None]).ravel()
    P['clbp'] = np.concatenate([P['lbp'], P['lbp'] + 236])
    return P
PERM = perms()

def descriptors(im, types):
    H0, W0 = im.shape[:2]
    res = {t: [] for t in types}; pos = {t: [] for t in types}
    for si, s in enumerate(SCALES):
        h, w = round(H0 * s), round(W0 * s)
        if min(h, w) < 28:
            continue
        x = im if s == 1.0 else cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        lab = to_lab(x)
        ys, xs = grid(h, w)
        yy, xx = np.meshgrid(ys / h - 0.5, xs / w - 0.5, indexing='ij')
        pp = np.stack([yy.ravel(), xx.ravel()], 1).astype(np.float32)
        n = len(ys) * len(xs)
        for t in types:
            if si >= FIRST_SCALE.get(t, 0) and not t.startswith('big'):
                pos[t].append(pp)
        if 'sift' in types or 'csift' in types or ('bighog' in types and si >= 1):
            om = ori_maps(lab[..., 0])
        if 'sift' in types or 'csift' in types:
            dl = sample(om, ys, xs); sl = dl.sum(1, keepdims=True)
        if ('bighog' in types or 'bigcol' in types) and si >= 1 and min(h, w) >= 52:
            yb, xb = grid(h, w, 23)
            yy, xx = np.meshgrid(yb / h - 0.5, xb / w - 0.5, indexing='ij'); pb = np.stack([yy.ravel(), xx.ravel()], 1).astype(np.float32)
            if 'bighog' in types:
                d = sample(om, yb, xb, BIG); res['bighog'].append(np.sqrt(d / (d.sum(1, keepdims=True) + 0.6))); pos['bighog'].append(pb)
            if 'bigcol' in types:
                d = sample(cv2.blur(lab, (CELL, CELL), borderType=cv2.BORDER_REFLECT_101), yb, xb, BIG); res['bigcol'].append(d); pos['bigcol'].append(pb)
        if 'clbp' in types and si >= 1:
            o = np.empty((2, n, 236), np.float32)
            for k in (0, 1):
                g = np.ascontiguousarray(lab[..., k + 1])
                LIB.lbp_local(_p(g), _l(h), _l(w), _p(UMAP), ctypes.c_float(0.006), _p(ys), _l(len(ys)), _p(xs), _l(len(xs)), _l(12), _p(o[k]))
            res['clbp'].append(np.sqrt(np.concatenate([o[0], o[1]], 1) / 288.0))
        if 'sift' in types:
            res['sift'].append(np.sqrt(dl / (sl + 0.15)))
        if 'csift' in types:
            d = np.concatenate([sample(ori_maps(lab[..., 1]), ys, xs), sample(ori_maps(lab[..., 2]), ys, xs)], 1)
            res['csift'].append(np.sqrt(d / (d.sum(1, keepdims=True) + 0.3 * sl + 0.15)))
        if 'lcs' in types:
            m = cv2.blur(lab, (CELL, CELL), borderType=cv2.BORDER_REFLECT_101)
            m2 = cv2.blur(lab * lab, (CELL, CELL), borderType=cv2.BORDER_REFLECT_101)
            res['lcs'].append(sample(np.concatenate([m, np.sqrt(np.maximum(m2 - m * m, 0))], 2), ys, xs))
        if 'lbp' in types:
            g = np.ascontiguousarray(lab[..., 0]); o = np.empty((n, 236), np.float32)
            LIB.lbp_local(_p(g), _l(h), _l(w), _p(UMAP), ctypes.c_float(0.008), _p(ys), _l(len(ys)), _p(xs), _l(len(xs)), _l(12), _p(o))
            res['lbp'].append(np.sqrt(o / 144.0))
        if 'ssim' in types:
            R = 11; y = lab * np.array([1, 1.5, 1.5], np.float32); pad = cv2.copyMakeBorder(y, R, R, R, R, cv2.BORDER_REFLECT_101)
            o = np.empty((n, len(SHIFTS)), np.float32); one = np.ones((1, 3), np.float32)
            for k, (dy, dx) in enumerate(SHIFTS):
                e = y - pad[R + dy:R + dy + h, R + dx:R + dx + w]
                e = cv2.blur(cv2.transform(e * e, one), (5, 5))
                o[:, k] = e[ys][:, xs].ravel()
            o /= 0.6 * o.mean(1, keepdims=True) + 0.004
            res['ssim'].append(np.exp(-o))
        if 'patch' in types:
            y = cv2.blur(lab, (3, 3), borderType=cv2.BORDER_REFLECT_101)
            o = sample(y, ys, xs, POFF).reshape(n, 64, 3)
            o = o - o.mean(1, keepdims=True)
            sd = np.sqrt((o * o).mean(1))
            o[..., 0] /= (sd[:, 0:1] + 0.02)
            o[..., 1:] /= (np.sqrt(sd[:, 1] ** 2 + sd[:, 2] ** 2) + 0.3 * sd[:, 0] + 0.02)[:, None, None]
            res['patch'].append(o.reshape(n, 192))
    return {t: np.concatenate(v) for t, v in res.items()}, {t: np.concatenate(v) for t, v in pos.items()}

# ---------------- PCA + GMM (EM)
def fit_pca(X, d):
    mu = X.mean(0)
    w, V = np.linalg.eigh(np.cov((X - mu).T))
    return mu.astype(np.float32), V[:, ::-1][:, :d].astype(np.float32)

def kmeans(X, K, it, rng):
    C = X[rng.choice(len(X), K, replace=False)].copy()
    for _ in range(it):
        lab = np.concatenate([((C * C).sum(1)[None] - 2 * X[a:a + 50000] @ C.T).argmin(1) for a in range(0, len(X), 50000)])
        n = np.bincount(lab, minlength=K)
        S = np.stack([np.bincount(lab, weights=X[:, j], minlength=K) for j in range(X.shape[1])], 1)
        C = np.where(n[:, None] > 0, S / np.maximum(n, 1)[:, None], X[rng.choice(len(X), K)]).astype(np.float32)
    return C, lab

def prep(g):
    g = {k: np.ascontiguousarray(v, np.float32) for k, v in g.items()}
    g['logc'] = np.ascontiguousarray(np.log(g['w']) - 0.5 * np.log(g['var']).sum(1), np.float32)
    g['iv'] = np.ascontiguousarray(1 / g['var'], np.float32)
    g['lin'] = np.ascontiguousarray(np.concatenate([g['mu'] * g['iv'], -0.5 * g['iv']], 1).T, np.float32)
    g['c0'] = np.ascontiguousarray(g['logc'] - 0.5 * (g['mu'] ** 2 * g['iv']).sum(1), np.float32)
    return g

def fit_gmm(X, K, it, seed=0, nth=4):
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, np.float32); D = X.shape[1]
    sub = X[rng.choice(len(X), min(len(X), 60000), replace=False)]
    C, lab = kmeans(sub, K, 10, rng)
    n = np.maximum(np.bincount(lab, minlength=K), 1); gv = X.var(0)
    var = np.stack([np.bincount(lab, weights=(sub[:, j] - C[lab, j]) ** 2, minlength=K) for j in range(D)], 1) / n[:, None]
    g = prep(dict(w=n / n.sum(), mu=C, var=np.maximum(var, 0.01 * gv)))
    for i in range(it):
        s0 = np.zeros((1, K)); s1 = np.zeros((1, K, D)); s2 = np.zeros((1, K, D)); ll = ctypes.c_double()
        LIB.gmm_stats(_p(X), _l(len(X)), _l(D), None, _l(1), _p(g['logc']), _p(g['mu']), _p(g['iv']), _l(K), _p(s0), _p(s1), _p(s2), ctypes.byref(ll), ctypes.c_int(nth))
        z = np.maximum(s0[0], 1.0); mu = s1[0] / z[:, None]
        g = prep(dict(w=z / z.sum(), mu=mu, var=np.maximum(s2[0] / z[:, None] - mu * mu, 0.01 * gv)))
    return g

def fisher(X, pos, g):
    r = np.minimum(((pos[:, 0] + 0.5) * 3).astype(np.int64), 2)
    c = (np.abs(pos[:, 1]) < 0.22) & (np.abs(pos[:, 0]) < 0.33)
    cell = np.ascontiguousarray(r * 2 + c, np.int32)
    K, D = g['mu'].shape
    X = np.ascontiguousarray(X, np.float32)
    L = np.concatenate([X, X * X], 1) @ g['lin']
    out = np.empty((NREG, 2 * K * D), np.float32)
    LIB.fisher5(_p(X), _l(len(X)), _l(D), _p(cell), _p(L), _p(g['c0']), _p(g['mu']), _p(g['iv']), _p(g['w']), _l(K), _p(out))
    return out

# ---------------- global descriptors
def gabor_bank(n=128):
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing='ij')
    r = np.hypot(fx, fy); th = np.arctan2(fy, fx); B = []
    for f0 in (0.35, 0.19, 0.1, 0.055):
        for k in range(8):
            d = np.angle(np.exp(1j * (th - k * np.pi / 8)))
            B.append(np.exp(-0.5 * (np.log(np.maximum(r, 1e-6) / f0) / 0.45) ** 2) * np.exp(-0.5 * (d / 0.3) ** 2))
    B = np.array(B, np.float32); B[:, 0, 0] = 0
    return B
_gab = gabor_bank()

def global_feats(im):
    out = {}; lab = to_lab(im)
    sm = cv2.resize(lab, (128, 128), interpolation=cv2.INTER_AREA)
    L = np.log1p(sm[..., 0] * 10)
    mu = cv2.GaussianBlur(L, (0, 0), 12); sd = np.sqrt(cv2.GaussianBlur((L - mu) ** 2, (0, 0), 12))
    g = []
    for ch in ((L - mu) / (0.2 + sd), sm[..., 1], sm[..., 2]):
        R = np.abs(sfft.ifft2(sfft.fft2(ch.astype(np.float32))[None] * _gab))
        g.append(R.reshape(32, 4, 32, 4, 32).mean((2, 4)).ravel())
    out['gistL'] = g[0]; out['gistC'] = np.concatenate(g[1:])
    out['tiny'] = cv2.resize(lab, (12, 12), interpolation=cv2.INTER_AREA).ravel()
    q = cv2.resize(lab, (120, 120), interpolation=cv2.INTER_AREA)
    l = np.clip((q[..., 0] * 5).astype(int), 0, 4)
    rad = np.hypot(q[..., 1], q[..., 2]); hue = np.arctan2(q[..., 2], q[..., 1])
    hb = ((hue + np.pi) / (2 * np.pi) * 12).astype(int) % 12
    sb = np.digitize(rad, [0.08, 0.2, 0.45])
    code = np.where(sb == 0, 0, 1 + (sb - 1) * 12 + hb) * 5 + l; nb = 37 * 5
    H = lambda c: np.sqrt(np.bincount(c.ravel(), minlength=nb) / c.size)
    out['chist'] = np.concatenate([H(code)] + [0.6 * H(code[i * 40:i * 40 + 40]) for i in range(3)] + [0.6 * H(code[30:90, 35:85])]).astype(np.float32)
    hs = []
    for n in (160, 80):
        y = cv2.resize(lab[..., 0], (n + 2, n + 2), interpolation=cv2.INTER_AREA); c = y[1:-1, 1:-1]
        code = np.zeros(c.shape, np.int64)
        for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
            code |= (y[1 + dy:n + 1 + dy, 1 + dx:n + 1 + dx] > c + 0.01).astype(np.int64) << k
        hs.append(np.sqrt(np.bincount(code.ravel(), minlength=256) / code.size)); m = n // 2
        for a in range(2):
            for b in range(2):
                z = code[a * m:a * m + m, b * m:b * m + m]
                hs.append(0.5 * np.sqrt(np.bincount(z.ravel(), minlength=256) / z.size))
    out['glbp'] = np.concatenate(hs).astype(np.float32)
    M = cv2.blur(ori_maps(cv2.resize(lab[..., 0], (80, 80), interpolation=cv2.INTER_AREA)), (3, 3))[4::8, 4::8]
    e = np.sqrt((M ** 2).sum(2)); e = cv2.blur(e, (3, 3)) + 0.02
    out['phog'] = np.sqrt(M / e[..., None]).ravel()
    return out
GLOBALS = ('gistL', 'gistC', 'tiny', 'chist', 'glbp', 'phog')

# ---------------- parallel driver
_S = {}
def shared(shape, dtype):
    return np.frombuffer(mmap.mmap(-1, int(np.prod(shape)) * np.dtype(dtype).itemsize), dtype=dtype).reshape(shape)

def _sample(a):
    i, p, types = a
    with threadpool_limits(1):
        im = load(p)
        if i % 2:
            im = im[:, ::-1].copy()
        D, pos = descriptors(im, types)
        r = {t: np.random.default_rng(1000 + i).choice(len(pos[t]), 250, replace=len(pos[t]) < 250) for t in types}
        return {t: D[t][r[t]] for t in types}, {t: pos[t][r[t]] for t in types}

def _work(a):
    i, p = a
    with threadpool_limits(1):
        im = load(p); D, pos = descriptors(im, _S['types'])
        for t in _S['types']:
            po = pos[t]; fpos = po * np.array([1, -1], np.float32)
            mu, V, ps, g = _S['cb'][t]
            f = fisher(np.concatenate([(D[t] - mu) @ V, po * ps], 1), po, g)
            f += fisher(np.concatenate([(D[t][:, PERM[t]] - mu) @ V, fpos * ps], 1), fpos, g)
            _S['fv'][t][i] = 0.5 * f
        if _S['gl'] is not None:
            a = global_feats(im); b = global_feats(im[:, ::-1].copy())
            for k in GLOBALS:
                _S['gl'][k][i] = 0.5 * (a[k] + b[k])
    return i

def extract(paths, ntrain, types, with_globals, nproc=4, nsamp=1500, log=print):
    """Fisher vectors (float16, averaged over reflection) of all pictures; codebooks use training pictures only"""
    ctx = get_context('fork')
    sel = np.linspace(0, ntrain - 1, min(nsamp, ntrain)).astype(int)
    with ctx.Pool(nproc) as pool:
        R = pool.map(_sample, [(int(i), paths[i], types) for i in sel], chunksize=8)
    cb = {}
    for s, t in enumerate(types):
        K, dp = CFG[t]
        X = np.concatenate([r[0][t] for r in R]); mu, V = fit_pca(X, dp); Z = (X - mu) @ V; pos = np.concatenate([r[1][t] for r in R])
        ps = float(np.sqrt(Z.var(0).mean()) * 3)
        cb[t] = (mu, V, ps, fit_gmm(np.concatenate([Z, pos * ps], 1), K, 15, seed=s, nth=nproc))
    log('codebooks', types)
    del R
    N = len(paths); _S.update(cb=cb, types=types, gl=None)
    _S['fv'] = {t: shared((N, NREG, 2 * CFG[t][0] * (CFG[t][1] + 2)), np.float16) for t in types}
    if with_globals:
        g0 = global_feats(load(paths[0])); _S['gl'] = {k: shared((N, len(g0[k])), np.float32) for k in GLOBALS}
    with ctx.Pool(nproc) as pool:
        for c, i in enumerate(pool.imap_unordered(_work, list(enumerate(paths)), chunksize=8)):
            if c % 1000 == 0:
                log('pictures', c)
    fv, gl = _S['fv'], _S['gl']
    _S.clear()
    return fv, gl

def fv_grams(fv, log=print):
    """Gram matrices: whole picture, mean of the strips, centre"""
    G = []
    for r in range(NREG):
        X = np.asarray(fv[:, r]).astype(np.float32); G.append(X @ X.T); del X
    return {'w': G[0], 's': (G[1] + G[2] + G[3]) / 3, 'c': G[4]}

def global_kernel(X, k, ntrain):
    if k.startswith('gist'):
        X = np.sqrt(X)
    X = X - X[:ntrain].mean(0)
    if k in ('gistL', 'gistC', 'tiny', 'phog'):
        X = X / (X[:ntrain].std(0) + 1e-3 * X[:ntrain].std())
    n = (X * X).sum(1); D = np.maximum(n[:, None] + n[None] - 2 * X @ X.T, 0)
    return np.exp(-D / np.median(D[:2000, :2000])).astype(np.float32)
