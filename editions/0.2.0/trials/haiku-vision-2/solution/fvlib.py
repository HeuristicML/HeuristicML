import numpy as np, cv2

SCALES = ((4, 5), (8, 8), (16, 16))  # (cell size c, grid step); patch side = 4c


def local_feats(bgr):
    """Dense multi-scale SIFT-like (RootSIFT) + Lab patch color stats + positions."""
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx) % (2 * np.pi)
    p = ang * (8.0 / (2 * np.pi))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chans = np.empty((8, H, W), np.float32)
    for k in range(8):
        d = np.abs(p - k)
        d = np.minimum(d, 8 - d)
        chans[k] = mag * np.maximum(0.0, 1.0 - d)
    sifts, cols, poss = [], [], []
    for c, step in SCALES:
        P = 4 * c
        ys = np.arange(0, H - P + 1, step)
        xs = np.arange(0, W - P + 1, step)
        ny, nx = len(ys), len(xs)
        bs = np.stack([cv2.boxFilter(chans[k], -1, (c, c), anchor=(0, 0), normalize=False,
                                     borderType=cv2.BORDER_CONSTANT) for k in range(8)])
        cells = np.empty((ny, nx, 4, 4, 8), np.float32)
        for a in range(4):
            for b in range(4):
                cells[:, :, a, b, :] = bs[:, ys[:, None] + a * c, xs[None, :] + b * c].transpose(1, 2, 0)
        d = np.maximum(cells.reshape(ny * nx, 128), 0.0)
        d /= (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
        np.minimum(d, 0.2, out=d)
        d /= (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
        d /= (d.sum(axis=1, keepdims=True) + 1e-6)
        d = np.sqrt(d).astype(np.float32)  # RootSIFT
        m = np.stack([cv2.boxFilter(lab[:, :, ch], -1, (P, P), anchor=(0, 0), normalize=True,
                                    borderType=cv2.BORDER_CONSTANT) for ch in range(3)], -1)
        m2 = np.stack([cv2.boxFilter(lab[:, :, ch] ** 2, -1, (P, P), anchor=(0, 0), normalize=True,
                                     borderType=cv2.BORDER_CONSTANT) for ch in range(3)], -1)
        sd = np.sqrt(np.maximum(m2 - m * m, 0.0))
        col = np.concatenate([m, sd], -1)[ys][:, xs].reshape(ny * nx, 6)
        yy, xx = np.meshgrid(ys + P / 2.0, xs + P / 2.0, indexing='ij')
        pos = np.stack([yy.ravel() / H, xx.ravel() / W], 1).astype(np.float32)
        sifts.append(d)
        cols.append(col.astype(np.float32))
        poss.append(pos)
    return np.concatenate(sifts), np.concatenate(cols), np.concatenate(poss)


def gmm_loglik(X, mu, var, logw, X2=None):
    # X: n x D, mu/var: K x D; returns n x K log joint
    if X2 is None:
        X2 = X * X
    iv = 1.0 / var
    ll = -0.5 * (X2 @ iv.T - 2.0 * X @ (mu * iv).T + np.sum(mu * mu * iv, 1)[None, :])
    ll += -0.5 * np.sum(np.log(2 * np.pi * var), 1)[None, :] + logw[None, :]
    return ll


def fit_gmm(X, K, iters=40, seed=0, kmeans_iters=15):
    rng = np.random.default_rng(seed)
    N, D = X.shape
    # k-means++-like init on a subsample with Lloyd iterations (hard EM)
    idx = rng.choice(N, K, replace=False)
    C = X[idx].copy()
    for _ in range(kmeans_iters):
        d2 = (X * X).sum(1)[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :]
        a = np.argmin(d2, 1)
        cnt = np.bincount(a, minlength=K).astype(np.float32)
        for k in range(K):
            if cnt[k] > 0:
                C[k] = X[a == k].mean(0)
            else:
                C[k] = X[rng.integers(N)]
    a = np.argmin((X * X).sum(1)[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :], 1)
    mu = C.copy()
    var = np.ones((K, D), np.float32)
    w = np.ones(K, np.float32) / K
    for k in range(K):
        sel = X[a == k]
        if len(sel) > 2:
            var[k] = sel.var(0) + 1e-3
        w[k] = max(len(sel), 1) / N
    w /= w.sum()
    X2 = X * X
    reg = 1e-4 * np.var(X, 0).mean()
    prev = -np.inf
    for it in range(iters):
        ll = gmm_loglik(X, mu, var, np.log(w).astype(np.float32), X2)
        mx = ll.max(1, keepdims=True)
        lse = mx + np.log(np.exp(ll - mx).sum(1, keepdims=True))
        g = np.exp(ll - lse).astype(np.float32)
        tot = float(lse.sum())
        Nk = g.sum(0) + 1e-6
        mu = (g.T @ X) / Nk[:, None]
        var = (g.T @ X2) / Nk[:, None] - mu * mu + reg
        var = np.maximum(var, 1e-4)
        w = Nk / Nk.sum()
        if it > 0 and abs(tot - prev) / (abs(prev) + 1e-9) < 1e-6:
            break
        prev = tot
    return dict(mu=mu.astype(np.float32), var=var.astype(np.float32), w=w.astype(np.float32), ll=tot / N)


def fv_encode(X, gmm, mask=None):
    """Improved Fisher vector (grad wrt means and variances), power + L2 normalized."""
    mu, var, w = gmm['mu'], gmm['var'], gmm['w']
    logw = np.log(w + 1e-12).astype(np.float32)
    if mask is not None:
        X = X[mask]
    n = X.shape[0]
    if n == 0:
        return np.zeros(2 * mu.shape[0] * mu.shape[1], np.float32)
    ll = gmm_loglik(X, mu, var, logw)
    ll -= ll.max(1, keepdims=True)
    g = np.exp(ll)
    g /= g.sum(1, keepdims=True)
    S0 = g.sum(0)
    S1 = g.T @ X
    S2 = g.T @ (X * X)
    sig = np.sqrt(var)
    Gmu = (S1 - S0[:, None] * mu) / sig / (n * np.sqrt(w)[:, None] + 1e-12)
    Gsig = (S2 - 2 * mu * S1 + mu * mu * S0[:, None]) / var - S0[:, None]
    Gsig = Gsig / (n * np.sqrt(2 * w)[:, None] + 1e-12)
    f = np.concatenate([Gmu.ravel(), Gsig.ravel()]).astype(np.float32)
    f = np.sign(f) * np.sqrt(np.abs(f))
    f /= (np.linalg.norm(f) + 1e-12)
    return f
