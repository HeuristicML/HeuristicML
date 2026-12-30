"""Hand-crafted image descriptors (no neural networks, no gradient descent).

Groups
  sift : dense rootSIFT -> PCA(64, whitened) -> diagonal-covariance Fisher vector
  color: soft colour-vocabulary histogram (k-means codebook in Lab) over a spatial pyramid
  gist : Gabor magnitude responses pooled on an 8x8 grid
  hog  : OpenCV HOG on a 128x128 thumbnail
  lbp  : uniform local binary patterns over a spatial pyramid
  tiny : 32x32 Lab thumbnail
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import cv2
from numba import njit

cv2.setNumThreads(1)

GLOBAL = {}


def load_img(path, max_side=500):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError("cannot read image")
    h, w = im.shape[:2]
    s = max_side / max(h, w)
    if s < 1.0:
        im = cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return im


_KP_CACHE = {}


def grid_keypoints(h, w, step, sizes):
    key = (h, w, step, sizes)
    kps = _KP_CACHE.get(key)
    if kps is None:
        kps = []
        for sz in sizes:
            for y in range(sz // 2, h - sz // 2 + 1, step):
                for x in range(sz // 2, w - sz // 2 + 1, step):
                    kps.append(cv2.KeyPoint(float(x), float(y), float(sz), 0.0))
        _KP_CACHE[key] = kps
    return kps


@njit(fastmath=True, cache=True)
def _dsift(mag, ori, ys, xs, gwin, out):
    H, W = mag.shape
    k2pi = 8.0 / (2.0 * np.pi)
    for k in range(len(ys)):
        cy = ys[k]
        cx = xs[k]
        for b in range(128):
            out[k, b] = 0.0
        for dy in range(-8, 8):
            py = cy + dy
            if py < 0 or py >= H:
                continue
            fy = (dy + 0.5) / 4.0 - 2.0
            y0 = int(np.floor(fy))
            wy = fy - y0
            for dx in range(-8, 8):
                px = cx + dx
                if px < 0 or px >= W:
                    continue
                m = mag[py, px] * gwin[dy + 8, dx + 8]
                ob = ori[py, px] * k2pi
                o0 = int(np.floor(ob))
                wo = ob - o0
                o1 = o0 + 1
                if o1 > 7:
                    o1 = 0
                if o0 > 7:
                    o0 = 0
                fx = (dx + 0.5) / 4.0 - 2.0
                x0 = int(np.floor(fx))
                wx = fx - x0
                for ii in range(2):
                    cxi = x0 + ii
                    if cxi < 0 or cxi > 3:
                        continue
                    w1 = wx if ii == 1 else 1.0 - wx
                    for jj in range(2):
                        cyi = y0 + jj
                        if cyi < 0 or cyi > 3:
                            continue
                        w = m * w1 * (wy if jj == 1 else 1.0 - wy)
                        base = (cyi * 4 + cxi) * 8
                        out[k, base + o0] += w * (1.0 - wo)
                        out[k, base + o1] += w * wo


_GWIN = None


def _grad(gray, sigma):
    g = cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ori = np.arctan2(gy, gx)
    ori[ori < 0] += 2 * np.pi
    return mag, ori


def dense_rootsift(gray, step=8):
    """Upright dense SIFT-like descriptors at 3 scales (16/32/64 px patches)."""
    global _GWIN
    if _GWIN is None:
        d = np.arange(-8, 8) + 0.5
        _GWIN = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
    outs = []
    for sc in (1, 2, 4):
        g = gray if sc == 1 else cv2.resize(gray, (gray.shape[1] // sc, gray.shape[0] // sc),
                                            interpolation=cv2.INTER_AREA)
        mag, ori = _grad(g, 1.6)
        h, w = g.shape
        st = step // sc
        ys = np.arange(8, h - 8, st, dtype=np.int64)
        xs = np.arange(8, w - 8, st, dtype=np.int64)
        if len(ys) == 0 or len(xs) == 0:
            continue
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        yy = yy.ravel()
        xx = xx.ravel()
        out = np.zeros((len(yy), 128), np.float32)
        _dsift(mag, ori, yy, xx, _GWIN, out)
        outs.append(out)
    desc = np.concatenate(outs)
    desc /= (desc.sum(axis=1, keepdims=True) + 1e-12)
    return np.sqrt(desc).astype(np.float32)


def to_lab(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)


# ---------------------------------------------------------------- codebooks
def raw_sample(path, rng_seed, need_sift=True):
    """Pass-1 worker: returns subsampled rootSIFT descriptors and Lab pixels."""
    rng = np.random.RandomState(rng_seed)
    im = load_img(path)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    desc = dense_rootsift(gray) if need_sift else np.zeros((0, 128), np.float32)
    if len(desc) > 1200:
        desc = desc[rng.choice(len(desc), 1200, replace=False)]
    lab = to_lab(cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA)).reshape(-1, 3)
    lab = lab[rng.choice(len(lab), 600, replace=False)]
    return desc, lab


def _raw_sample_job(a):
    return raw_sample(a[0], a[1], a[2])


def fit_codebooks(paths, out, n_sample=300, seed=0, n_gmm=64, n_col=96, need_sift=True):
    from multiprocessing import Pool
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(paths), min(n_sample, len(paths)), replace=False)
    jobs = [(paths[i], int(rng.randint(1 << 30)), need_sift) for i in idx]
    t0 = time.time()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        with Pool(4) as p:
            res = p.map(_raw_sample_job, jobs, chunksize=4)
    D = np.concatenate([r[0] for r in res])
    L = np.concatenate([r[1] for r in res])
    print("sampled", D.shape, L.shape, "%.1fs" % (time.time() - t0), flush=True)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        if need_sift:
            pca = PCA(n_components=64, whiten=True, random_state=seed).fit(D)
            Dp = pca.transform(D).astype(np.float32)
            if len(Dp) > 250000:
                Dp = Dp[rng.choice(len(Dp), 250000, replace=False)]
            gmm = GaussianMixture(n_components=n_gmm, covariance_type="diag", max_iter=40,
                                  n_init=1, random_state=seed, init_params="kmeans").fit(Dp)
            pca_m, pca_c, pca_v = pca.mean_, pca.components_, pca.explained_variance_
            gw, gm, gv = gmm.weights_, gmm.means_, gmm.covariances_
        else:
            pca_m = np.zeros(128, np.float32); pca_c = np.zeros((1, 128), np.float32); pca_v = np.ones(1, np.float32)
            gw = np.ones(1, np.float32); gm = np.zeros((1, 64), np.float32); gv = np.ones((1, 64), np.float32)
        print("gmm done %.1fs" % (time.time() - t0), flush=True)
        km = KMeans(n_clusters=n_col, n_init=3, random_state=seed, max_iter=60).fit(L)
    np.savez(out, pca_mean=pca_m.astype(np.float32), pca_comp=pca_c.astype(np.float32),
             pca_var=pca_v.astype(np.float32),
             gmm_w=gw.astype(np.float32), gmm_m=gm.astype(np.float32),
             gmm_v=gv.astype(np.float32),
             col_c=km.cluster_centers_.astype(np.float32), col_s=np.float32(12.0),
             col_c2=KMeans(n_clusters=192, n_init=2, random_state=seed + 1, max_iter=50).fit(L).cluster_centers_.astype(np.float32),
             col_c3=KMeans(n_clusters=48, n_init=2, random_state=seed + 2, max_iter=50).fit(L).cluster_centers_.astype(np.float32),
             col_c32=KMeans(n_clusters=32, n_init=2, random_state=seed + 3, max_iter=50).fit(L).cluster_centers_.astype(np.float32))
    print("codebooks saved %.1fs" % (time.time() - t0), flush=True)


# ---------------------------------------------------------------- descriptors
def fisher(desc, cb):
    D = (desc - cb["pca_mean"]) @ cb["pca_comp"].T
    w, m, v = cb["gmm_w"], cb["gmm_m"], cb["gmm_v"]
    iv = 1.0 / v
    lp = (D * D) @ iv.T - 2.0 * D @ (m * iv).T + (m * m * iv).sum(1)[None, :]
    lp = np.log(w)[None, :] - 0.5 * (np.log(v).sum(1)[None, :] + lp)
    lp -= lp.max(1, keepdims=True)
    r = np.exp(lp)
    r /= r.sum(1, keepdims=True)
    n = float(len(D))
    rsum = r.sum(0)
    rD = r.T @ D
    rD2 = r.T @ (D * D)
    mu = rD - rsum[:, None] * m
    mu /= (n * np.sqrt(w))[:, None]
    var = (rD2 - 2 * m * rD + rsum[:, None] * (m * m - v)) / v
    var /= (n * np.sqrt(2 * w))[:, None]
    fv = np.concatenate([mu.ravel(), var.ravel()])
    fv = np.sign(fv) * np.sqrt(np.abs(fv))
    return (fv / (np.linalg.norm(fv) + 1e-12)).astype(np.float32)


def _pool_cells(W, h, w, levels):
    """W: h*w x K weights. Returns concatenated per-cell sums."""
    out = []
    for g in levels:
        ys = np.minimum((np.arange(h) * g) // h, g - 1)
        xs = np.minimum((np.arange(w) * g) // w, g - 1)
        cell = (ys[:, None] * g + xs[None, :]).ravel()
        ind = np.zeros((g * g, h * w), np.float32)
        ind[cell, np.arange(h * w)] = 1.0
        out.append(ind @ W)
    return np.concatenate([o.ravel() for o in out])


def color_hist(lab, cb, levels=(1, 2, 4)):
    h, w = lab.shape[:2]
    x = lab.reshape(-1, 3)
    c = cb["col_c"]
    d2 = ((x[:, None, :] - c[None, :, :]) ** 2).sum(2)
    Wt = np.exp(-d2 / (2 * float(cb["col_s"]) ** 2)).astype(np.float32)
    Wt /= Wt.sum(1, keepdims=True)
    f = _pool_cells(Wt, h, w, levels)
    f = np.sqrt(f)
    return (f / (np.linalg.norm(f) + 1e-12)).astype(np.float32)


def _gabor_kernels():
    ks = []
    for lam in (4.0, 8.0, 16.0):
        sig = 0.56 * lam
        ksz = int(2 * int(3 * sig) + 1)
        for o in range(8):
            th = o * np.pi / 8
            kr = cv2.getGaborKernel((ksz, ksz), sig, th, lam, 0.5, 0, ktype=cv2.CV_32F)
            ki = cv2.getGaborKernel((ksz, ksz), sig, th, lam, 0.5, np.pi / 2, ktype=cv2.CV_32F)
            ks.append((kr, ki))
    return ks


def gist(gray128):
    g = gray128.astype(np.float32) / 255.0
    feats = []
    for kr, ki in GLOBAL["gabors"]:
        m = cv2.filter2D(g, cv2.CV_32F, kr) ** 2 + cv2.filter2D(g, cv2.CV_32F, ki) ** 2
        feats.append(cv2.resize(np.sqrt(m), (8, 8), interpolation=cv2.INTER_AREA).ravel())
    f = np.concatenate(feats)
    return (f / (np.linalg.norm(f) + 1e-12)).astype(np.float32)


_HOG = None


def hog(gray128):
    global _HOG
    if _HOG is None:
        _HOG = cv2.HOGDescriptor((128, 128), (16, 16), (8, 8), (8, 8), 9)
    f = _HOG.compute(gray128).ravel()
    f = np.sqrt(f)
    return (f / (np.linalg.norm(f) + 1e-12)).astype(np.float32)


_UNIFORM = None


def _uniform_lut():
    global _UNIFORM
    if _UNIFORM is None:
        lut = np.zeros(256, np.int32)
        idx = 0
        for v in range(256):
            b = [(v >> i) & 1 for i in range(8)]
            tr = sum(b[i] != b[(i + 1) % 8] for i in range(8))
            if tr <= 2:
                lut[v] = idx
                idx += 1
            else:
                lut[v] = 58
        _UNIFORM = lut
    return _UNIFORM


def lbp(gray, levels=(1, 2, 4)):
    g = cv2.resize(gray, (192, 192), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (3, 3), 0.8).astype(np.int32)
    c = g[1:-1, 1:-1]
    code = np.zeros(c.shape, np.int32)
    for dy, dx in ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)):
        code = (code << 1) | (g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c)
    p = _uniform_lut()[code]
    h, w = p.shape
    out = []
    for gsz in levels:
        ys = np.minimum((np.arange(h) * gsz) // h, gsz - 1)
        xs = np.minimum((np.arange(w) * gsz) // w, gsz - 1)
        cell = (ys[:, None] * gsz + xs[None, :]).ravel() * 59 + p.ravel()
        out.append(np.bincount(cell, minlength=gsz * gsz * 59).astype(np.float32))
    f = np.concatenate(out)
    f = np.sqrt(f / (f.sum() + 1e-12))
    return (f / (np.linalg.norm(f) + 1e-12)).astype(np.float32)


def tiny(lab128):
    f = cv2.resize(lab128, (32, 32), interpolation=cv2.INTER_AREA).ravel()
    f = (f - np.array([128.0, 128.0, 128.0], np.float32).repeat(1024)) / np.array([64.0, 32.0, 32.0], np.float32).repeat(1024)
    return f.astype(np.float32)


def _soft_assign(x, c, sigma):
    d2 = ((x[:, None, :] - c[None, :, :]) ** 2).sum(2)
    W = np.exp(-d2 / (2.0 * sigma * sigma)).astype(np.float32)
    W /= W.sum(1, keepdims=True)
    return W


def _cell_ind(h, w, levels):
    inds = []
    for g in levels:
        ys = np.minimum((np.arange(h) * g) // h, g - 1)
        xs = np.minimum((np.arange(w) * g) // w, g - 1)
        cell = (ys[:, None] * g + xs[None, :]).ravel()
        ind = np.zeros((g * g, h * w), np.float32)
        ind[cell, np.arange(h * w)] = 1.0
        inds.append(ind)
    return np.concatenate(inds)


def color_hist2(lab, cb, levels=(1, 2, 4)):
    h, w = lab.shape[:2]
    W = _soft_assign(lab.reshape(-1, 3), cb["col_c2"], 10.0)
    f = (_cell_ind(h, w, levels) @ W).ravel()
    f = np.sqrt(f)
    return (f / (np.linalg.norm(f) + 1e-12)).astype(np.float32)


def coltex(lab, gray, cb, levels=(1, 2, 4)):
    """Joint colour(48) x texture(16 LBP P=4 codes) vocabulary over a spatial pyramid."""
    g = cv2.GaussianBlur(gray, (3, 3), 0.8).astype(np.int32)
    c = g[1:-1, 1:-1]
    code = np.zeros(c.shape, np.int32)
    for k, (dy, dx) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
        code |= (g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c) << k
    tex = code.ravel()
    x = lab[1:-1, 1:-1].reshape(-1, 3)
    W = _soft_assign(x, cb["col_c3"], 12.0)
    h, w = c.shape
    ind = _cell_ind(h, w, levels)
    out = np.concatenate([((ind * (tex == t)[None, :]) @ W).ravel() for t in range(16)])
    out = np.sqrt(out)
    return (out / (np.linalg.norm(out) + 1e-12)).astype(np.float32)


def _lbp_code(g, r):
    c = g[r:-r, r:-r]
    code = np.zeros(c.shape, np.int32)
    for dy, dx in ((0, r), (r, r), (r, 0), (r, -r), (0, -r), (-r, -r), (-r, 0), (-r, r)):
        code = (code << 1) | (g[r + dy:g.shape[0] - r + dy, r + dx:g.shape[1] - r + dx] >= c)
    return _uniform_lut()[code]


def lbp2(gray, lab, levels=(1, 2, 4)):
    """Multi-radius LBP on luminance plus LBP on the two chroma channels."""
    g = cv2.GaussianBlur(gray, (3, 3), 0.8).astype(np.int32)
    maps = [_lbp_code(g, r) for r in (1, 2, 4)]
    for ch in (1, 2):
        gg = cv2.GaussianBlur(lab[:, :, ch], (3, 3), 0.8).astype(np.int32)
        maps.append(_lbp_code(gg, 2))
    outs = []
    for p in maps:
        h, w = p.shape
        for gsz in levels:
            ys = np.minimum((np.arange(h) * gsz) // h, gsz - 1)
            xs = np.minimum((np.arange(w) * gsz) // w, gsz - 1)
            cell = (ys[:, None] * gsz + xs[None, :]).ravel() * 59 + p.ravel()
            outs.append(np.bincount(cell, minlength=gsz * gsz * 59).astype(np.float32))
    f = np.concatenate(outs)
    f = np.sqrt(f / (f.sum() + 1e-12))
    return (f / (np.linalg.norm(f) + 1e-12)).astype(np.float32)


def correlogram(lab, cb, dists=(1, 3, 7)):
    """Colour correlogram with a 32-colour codebook on a 48x48 thumbnail."""
    h, w = lab.shape[:2]
    x = lab.reshape(-1, 3)
    c = cb["col_c32"]
    idx = (((x[:, None, :] - c[None, :, :]) ** 2).sum(2)).argmin(1).reshape(h, w)
    outs = []
    for d in dists:
        acc = np.zeros(32 * 32, np.float32)
        for dx, dy in ((d, 0), (0, d), (d, d), (d, -d)):
            a = idx[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            b = idx[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            acc += np.bincount((a * 32 + b).ravel(), minlength=1024)
            acc += np.bincount((b * 32 + a).ravel(), minlength=1024)
        outs.append(acc)
    f = np.concatenate(outs)
    f = np.sqrt(f / (f.sum() + 1e-12))
    return (f / (np.linalg.norm(f) + 1e-12)).astype(np.float32)


def load_cb(path):
    cb = dict(np.load(path))
    GLOBAL["cb"] = cb
    GLOBAL["gabors"] = _gabor_kernels()
    return cb


ALL_GROUPS = ("sift", "color", "gist", "hog", "lbp", "tiny", "color2", "coltex", "lbp2", "corr")


def extract_one(path):
    want = GLOBAL.get("groups", ALL_GROUPS)
    im = load_img(path)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    out = {}
    if "sift" in want:
        out["sift"] = fisher(dense_rootsift(gray), GLOBAL["cb"])
    t = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
    g128 = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
    l128 = to_lab(t)
    l72 = cv2.resize(l128, (72, 72), interpolation=cv2.INTER_AREA)
    g72 = cv2.cvtColor(cv2.resize(t, (72, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if "color" in want:
        out["color"] = color_hist(l72, GLOBAL["cb"])
    if "gist" in want:
        out["gist"] = gist(g128)
    if "hog" in want:
        out["hog"] = hog(g128)
    if "lbp" in want:
        out["lbp"] = lbp(gray)
    if "tiny" in want:
        out["tiny"] = tiny(l128)
    if "color2" in want:
        out["color2"] = color_hist2(l72, GLOBAL["cb"])
    if "coltex" in want:
        out["coltex"] = coltex(l72, g72, GLOBAL["cb"])
    if "lbp2" in want:
        out["lbp2"] = lbp2(g72, l72)
    if "corr" in want:
        out["corr"] = correlogram(cv2.resize(l128, (48, 48), interpolation=cv2.INTER_AREA), GLOBAL["cb"])
    return out


def _job(a):
    return a[0], extract_one(a[1])


def extract_all(img_dir, cb_path, out, limit=None):
    from multiprocessing import Pool
    load_cb(cb_path)
    if os.environ.get("FEAT_GROUPS"):
        GLOBAL["groups"] = set(os.environ["FEAT_GROUPS"].split(","))
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if limit:
        files = files[:limit]
    paths = [os.path.join(img_dir, f) for f in files]
    t0 = time.time()
    res = [None] * len(paths)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
      with Pool(4) as p:
        for i, (idx, d) in enumerate(p.imap_unordered(_job, list(enumerate(paths)), chunksize=8)):
            res[idx] = d
            if (i + 1) % 1000 == 0:
                print("  %d/%d %.1fs" % (i + 1, len(paths), time.time() - t0), flush=True)
    names = list(res[0].keys())
    arrs = {k: np.stack([r[k] for r in res]) for k in names}
    np.savez(out, **arrs)
    print("saved", out, {k: v.shape for k, v in arrs.items()}, "%.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "codebook":
        # codebook <out> <img_dir> [<img_dir> ...]
        out = sys.argv[2]
        paths = []
        for d in sys.argv[3:]:
            paths += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".png")]
        fit_codebooks(paths, out)
    elif cmd == "extract":
        # extract <img_dir> <cb> <out> [limit]
        extract_all(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif cmd == "time":
        load_cb(sys.argv[2])
        t0 = time.time()
        for f in sorted(os.listdir(sys.argv[3]))[:20]:
            d = extract_one(os.path.join(sys.argv[3], f))
        print("per image %.3fs" % ((time.time() - t0) / 20), {k: v.shape for k, v in d.items()})
