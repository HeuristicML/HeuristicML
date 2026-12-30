import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, time
import numpy as np
import cv2
from multiprocessing import get_context

RS = 320          # images resized to RS x RS
GRID = 8          # dense grid step
BINS = (4, 6, 8)  # SIFT spatial bin sizes (window = 4*bin px)
NPCA = 64
K_SIFT = 256
K_COL = 64
GIST_L = (3.0, 6.0, 12.0, 24.0)
GIST_T = 8
cv2.setNumThreads(1)
G = {}  # globals inherited by fork workers

def load_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        im = np.full((RS, RS, 3), 127, np.uint8)
    return cv2.resize(im, (RS, RS), interpolation=cv2.INTER_AREA)

_C = np.arange(GRID // 2, RS, GRID)
_PAD = 16
def dense_sift(gray):
    g = gray.astype(np.float32)
    gx = cv2.filter2D(g, cv2.CV_32F, np.array([[-0.5, 0.0, 0.5]], np.float32), borderType=cv2.BORDER_REFLECT)
    gy = cv2.filter2D(g, cv2.CV_32F, np.array([[-0.5], [0.0], [0.5]], np.float32), borderType=cv2.BORDER_REFLECT)
    m = np.sqrt(gx * gx + gy * gy)
    th = np.arctan2(gy, gx)
    C = np.empty((8,) + g.shape, np.float32)
    for o in range(8):
        c0 = -np.pi + 2 * np.pi * o / 8
        d = np.angle(np.exp(1j * (th - c0)))
        C[o] = m * np.maximum(0.0, 1 - np.abs(d) / (2 * np.pi / 8))
    outs = []
    for b in BINS:
        tri = np.array([1 - abs(t) / b for t in range(-(b - 1), b)], np.float32)
        S = np.stack([cv2.sepFilter2D(C[o], cv2.CV_32F, tri, tri, borderType=cv2.BORDER_REFLECT) for o in range(8)])
        S = np.pad(S, ((0, 0), (_PAD, _PAD), (_PAD, _PAD)), mode="reflect")
        off = np.array([(i - 1.5) * b for i in range(4)])
        off = np.round(off).astype(int)
        rows = _PAD + _C[None, :] + off[:, None]       # 4 x 40
        cols = _PAD + _C[None, :] + off[:, None]
        # index: S[o, rows[i,y], cols[j,x]] -> (8,4,4,40,40)
        D = S[:, rows[:, None, :, None], cols[None, :, None, :]]
        D = np.transpose(D, (3, 4, 1, 2, 0)).reshape(-1, 128)  # (1600,128) order [i,j,o]
        outs.append(D)
    D = np.concatenate(outs, 0)
    D /= (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
    np.minimum(D, 0.2, out=D)
    D /= (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
    return D.astype(np.float32)

def color_desc(lab):
    feats = []
    for ch in range(3):
        x = lab[:, :, ch]
        mu = cv2.blur(x, (16, 16))
        ex2 = cv2.blur(x * x, (16, 16))
        sd = np.sqrt(np.maximum(ex2 - mu * mu, 0))
        feats.append(mu[np.ix_(_C, _C)] / 255.0)
        feats.append(sd[np.ix_(_C, _C)] / 255.0)
    yy, xx = np.meshgrid(_C / RS, _C / RS, indexing="ij")
    feats.append(xx); feats.append(yy)
    return np.stack([f.ravel() for f in feats], 1).astype(np.float32)

def gist_feat(gray):
    g = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = []
    for lam in GIST_L:
        sig = 0.56 * lam
        ks = int(min(61, 2 * np.ceil(3 * sig) + 1))
        for t in range(GIST_T):
            th = np.pi * t / GIST_T
            k = cv2.getGaborKernel((ks, ks), sig, th, lam, 0.5, 0)
            r = np.abs(cv2.filter2D(g, cv2.CV_32F, k))
            out.append(r.reshape(4, 32, 4, 32).mean(axis=(1, 3)).ravel())
    return np.concatenate(out).astype(np.float32)

def posteriors(X, w, mu, var):
    X = X.astype(np.float32)
    D = X.shape[1]
    iv = (1.0 / var).astype(np.float32)
    const = (-0.5 * (np.sum(np.log(var), 1) + D * np.log(2 * np.pi) + np.sum(mu * mu * iv, 1))
             + np.log(w)).astype(np.float32)
    ll = -0.5 * ((X * X) @ iv.T) + X @ (mu * iv).T + const[None, :]
    ll -= ll.max(1, keepdims=True)
    g = np.exp(ll)
    g /= g.sum(1, keepdims=True)
    return g

def bow_pyramid(g, cells):
    # soft-assignment histograms: global + 4 quadrants, each L1-normalized then sqrt
    out = []
    H = [g.sum(0)] + [g[cells == c].sum(0) for c in range(4)]
    for h in H:
        h = h / max(h.sum(), 1e-12)
        out.append(np.sqrt(h))
    return np.concatenate(out).astype(np.float32)

def fisher(X, w, mu, var, want_bow=False, cells=None):
    X = X.astype(np.float32)
    n, D = X.shape
    g = posteriors(X, w, mu, var).astype(np.float64)
    bow = bow_pyramid(g, cells) if want_bow else None
    Xd = X.astype(np.float64)
    S0 = g.sum(0)
    S1 = g.T @ Xd
    S2 = g.T @ (Xd * Xd)
    Gmu = (S1 - mu * S0[:, None]) / np.sqrt(var) / (n * np.sqrt(w))[:, None]
    Gsig = ((S2 - 2 * mu * S1 + mu * mu * S0[:, None]) / var - S0[:, None]) / (n * np.sqrt(2 * w))[:, None]
    f = np.concatenate([Gmu.ravel(), Gsig.ravel()])
    f = np.sign(f) * np.sqrt(np.abs(f))
    f /= (np.linalg.norm(f) + 1e-12)
    if want_bow:
        return f.astype(np.float32), bow
    return f.astype(np.float32)

_yy, _xx = np.divmod(np.arange(1600), 40)
_cell1 = 2 * (_C[_yy] >= RS // 2) + (_C[_xx] >= RS // 2)
POS_CELL = np.concatenate([_cell1 for _ in BINS]).astype(np.int64)  # 4800: 0..3 quadrant

def _lbp_table():
    tab = np.full(256, 58, np.int64); k = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if trans <= 2:
            tab[code] = k; k += 1
    return tab
LBP_TAB = _lbp_table()

def lbp_grid(gray):
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros(c.shape, np.int64)
    H_, W_ = g.shape
    for k, (dy, dx) in enumerate(offs):
        n = g[1 + dy:H_ - 1 + dy, 1 + dx:W_ - 1 + dx]
        code |= (n >= c).astype(np.int64) << k
    bins = LBP_TAB[code]
    yy, xx = np.mgrid[1:H_ - 1, 1:W_ - 1]
    cell = (yy * 4 // H_) * 4 + (xx * 4 // W_)
    H = np.bincount((cell * 59 + bins).ravel(), minlength=16 * 59).reshape(16, 59).astype(np.float64)
    H /= np.maximum(H.sum(1, keepdims=True), 1)
    return np.sqrt(H).ravel().astype(np.float32)

def hsv_grid(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h = np.minimum(hsv[:, :, 0].astype(np.int64) * 16 // 180, 15)
    s = np.minimum(hsv[:, :, 1].astype(np.int64) * 4 // 256, 3)
    b = h * 4 + s
    yy, xx = np.mgrid[0:RS, 0:RS]
    cell = (yy * 4 // RS) * 4 + (xx * 4 // RS)
    H = np.bincount((cell * 64 + b).ravel(), minlength=16 * 64).reshape(16, 64).astype(np.float64)
    H /= np.maximum(H.sum(1, keepdims=True), 1)
    return np.sqrt(H).ravel().astype(np.float32)

def img_basics(path):
    im = load_rgb(path)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    return im, gray, lab

def block_feats(path):
    im, gray, lab = img_basics(path)
    d = dense_sift(gray)
    dp = (d - G["pmean"]) @ G["P"]
    f_sift, f_bow = fisher(dp, *G["sift_gmm"], want_bow=True, cells=POS_CELL)
    f_col = fisher(color_desc(lab), *G["col_gmm"])
    f_gist = gist_feat(gray)
    f_tiny = cv2.resize(lab, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    f_lbp = lbp_grid(gray)
    f_hsv = hsv_grid(im)
    return f_sift, f_col, f_gist, f_tiny, f_bow, f_lbp, f_hsv

BLOCKS = ["sift", "col", "gist", "tiny", "bow", "lbp", "hsv"]
BDIM = {"sift": 2 * K_SIFT * NPCA, "col": 2 * K_COL * 8, "gist": 512, "tiny": 768, "bow": 5 * K_SIFT, "lbp": 16 * 59, "hsv": 16 * 64}

def _init_worker():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass

def fit_models(train_paths, n_img=2000, n_desc=100, seed=0):
    from sklearn.mixture import GaussianMixture
    rs = np.random.RandomState(seed)
    sel = rs.choice(len(train_paths), min(n_img, len(train_paths)), replace=False)
    samp_sift, samp_col = [], []
    for idx in sel:
        im, gray, lab = img_basics(train_paths[idx])
        d = dense_sift(gray)
        samp_sift.append(d[rs.choice(d.shape[0], n_desc, replace=False)])
        cd = color_desc(lab)
        samp_col.append(cd[rs.choice(cd.shape[0], n_desc, replace=False)])
    S = np.concatenate(samp_sift).astype(np.float64)
    pmean = S.mean(0)
    C = np.cov((S - pmean).T)
    ev, evec = np.linalg.eigh(C)
    P = evec[:, ::-1][:, :NPCA]
    G["pmean"] = pmean.astype(np.float32); G["P"] = P.astype(np.float32)
    Sp = (S - pmean) @ P
    gm = GaussianMixture(K_SIFT, covariance_type="diag", max_iter=40, tol=1e-3, reg_covar=1e-3,
                         random_state=seed, init_params="kmeans")
    gm.fit(Sp)
    G["sift_gmm"] = (gm.weights_.astype(np.float64), gm.means_.astype(np.float64), gm.covariances_.astype(np.float64))
    Cc = np.concatenate(samp_col).astype(np.float64)
    gc = GaussianMixture(K_COL, covariance_type="diag", max_iter=40, tol=1e-3, reg_covar=1e-4,
                         random_state=seed, init_params="kmeans")
    gc.fit(Cc)
    G["col_gmm"] = (gc.weights_.astype(np.float64), gc.means_.astype(np.float64), gc.covariances_.astype(np.float64))

def extract(paths, procs=4):
    ctx = get_context("fork")
    n = len(paths)
    F = [np.zeros((n, BDIM[b]), np.float32) for b in BLOCKS]
    with ctx.Pool(procs, initializer=_init_worker) as pool:
        for i, res in enumerate(pool.imap(block_feats, paths, chunksize=8)):
            for j, a in enumerate(res):
                F[j][i] = a
    return F

def list_paths(d):
    n = len([f for f in os.listdir(os.path.join(d, "images")) if f.endswith(".png")])
    return [os.path.join(d, "images", "%04d.png" % i) for i in range(n)]

if __name__ == "__main__":
    tr = list_paths("/data/train/input")
    t = time.time()
    fit_models(tr, n_img=40, n_desc=100)
    print("fit small", time.time() - t, flush=True)
    t = time.time()
    for p in tr[:20]:
        r = block_feats(p)
    print("per-image ms", (time.time() - t) / 20 * 1000, [x.shape for x in r], flush=True)
    im, gray, lab = img_basics(tr[0])
    d = dense_sift(gray); print("desc", d.shape, float(np.linalg.norm(d, axis=1).mean()))
