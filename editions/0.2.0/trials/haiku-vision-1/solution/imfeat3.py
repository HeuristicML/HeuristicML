import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, cv2
from multiprocessing import get_context
import imfeat2 as M
RS = M.RS; _C = M._C; G = M.G

def color2_desc(lab):
    feats = []
    for w in (16, 32):
        for ch in range(3):
            x = lab[:, :, ch]
            mu = cv2.blur(x, (w, w)); ex2 = cv2.blur(x * x, (w, w))
            sd = np.sqrt(np.maximum(ex2 - mu * mu, 0))
            feats.append(mu[np.ix_(_C, _C)] / 255.0); feats.append(sd[np.ix_(_C, _C)] / 255.0)
    yy, xx = np.meshgrid(_C / RS, _C / RS, indexing="ij")
    feats.append(xx); feats.append(yy)
    return np.stack([f.ravel() for f in feats], 1).astype(np.float32)  # (1600, 14)

def hsv8_grid(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h = np.minimum(hsv[:, :, 0].astype(np.int64) * 16 // 180, 15)
    s = np.minimum(hsv[:, :, 1].astype(np.int64) * 4 // 256, 3)
    b = h * 4 + s
    yy, xx = np.mgrid[0:RS, 0:RS]
    cell = (yy * 8 // RS) * 8 + (xx * 8 // RS)
    H = np.bincount((cell * 64 + b).ravel(), minlength=64 * 64).reshape(64, 64).astype(np.float64)
    H /= np.maximum(H.sum(1, keepdims=True), 1)
    return np.sqrt(H).ravel().astype(np.float32)

def block_feats3(path):
    im, gray, lab = M.img_basics(path)
    return M.fisher(color2_desc(lab), *G["col2_gmm"]), hsv8_grid(im)

def fit_col2(paths, n_img=2000, n_desc=100, seed=0):
    from sklearn.mixture import GaussianMixture
    rs = np.random.RandomState(seed)
    sel = rs.choice(len(paths), min(n_img, len(paths)), replace=False)
    samp = []
    for idx in sel:
        im, gray, lab = M.img_basics(paths[idx])
        cd = color2_desc(lab)
        samp.append(cd[rs.choice(cd.shape[0], n_desc, replace=False)])
    S = np.concatenate(samp).astype(np.float64)
    gc = GaussianMixture(128, covariance_type="diag", max_iter=40, tol=1e-3, reg_covar=1e-4,
                         random_state=seed, init_params="kmeans")
    gc.fit(S)
    G["col2_gmm"] = (gc.weights_.astype(np.float64), gc.means_.astype(np.float64), gc.covariances_.astype(np.float64))

def extract3(paths, procs=4):
    ctx = get_context("fork")
    n = len(paths)
    A = np.zeros((n, 2 * 128 * 14), np.float32); B = np.zeros((n, 64 * 64), np.float32)
    with ctx.Pool(procs, initializer=M._init_worker) as pool:
        for i, (a, b) in enumerate(pool.imap(block_feats3, paths, chunksize=8)):
            A[i] = a; B[i] = b
    return A, B
