#!/usr/bin/env python3
"""Standalone non-neural bidirectional image-caption retrieval for Flickr8k.

Pipeline:
  handcrafted color/HOG/Gabor/LBP/layout features
  + convolutional k-means patch features (ZCA + KMeans + triangle pooling)
  + dense RootSIFT PCA + L2 VLAD
  -> visual PCA; TF-IDF + LSA text
  -> linear ridge, Nystrom RBF kernel ridge, regularized CCA
  -> row/column standardized score ensemble + balanced Sinkhorn (5 captions/image)

No neural networks and no gradient-based optimization are used.
"""
import os, sys, re, json, glob, time, math, gc
import numpy as np
import cv2
from multiprocessing import Pool
from scipy import sparse
from scipy.linalg import eigh
from scipy.special import ndtri
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.cluster import KMeans
from nltk.stem import PorterStemmer
from numpy.lib.stride_tricks import sliding_window_view

cv2.setNumThreads(1)
CACHE = None  # all intermediate data kept in memory

# ----------------------------- basic image features -----------------------------
GABOR_KERNELS = []
for _ks in (9, 17, 25):
    for _ori in range(8):
        _theta = np.pi * _ori / 8.0
        _k = cv2.getGaborKernel((_ks, _ks), 0.5 * _ks * 0.45, _theta,
                                _ks * 0.8, 0.5, 0, ktype=cv2.CV_32F)
        _k -= _k.mean()
        GABOR_KERNELS.append(_k)

def _color_feats(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = []
    ql = np.minimum(lab[..., 0] * 6 // 256, 5).astype(np.int32)
    qa = np.minimum(lab[..., 1] * 6 // 256, 5).astype(np.int32)
    qb = np.minimum(lab[..., 2] * 6 // 256, 5).astype(np.int32)
    idx = (ql * 36 + qa * 6 + qb).ravel()
    out.append(np.bincount(idx, minlength=216).astype(np.float32) / idx.size)
    for gy in range(2):
        for gx in range(2):
            sl = (slice(gy * 64, (gy + 1) * 64), slice(gx * 64, (gx + 1) * 64))
            ql = np.minimum(lab[sl][..., 0] * 4 // 256, 3).astype(np.int32)
            qa = np.minimum(lab[sl][..., 1] * 4 // 256, 3).astype(np.int32)
            qb = np.minimum(lab[sl][..., 2] * 4 // 256, 3).astype(np.int32)
            ii = (ql * 16 + qa * 4 + qb).ravel()
            out.append(np.bincount(ii, minlength=64).astype(np.float32) / ii.size)
    qh = np.minimum(hsv[..., 0] * 12 // 180, 11).astype(np.int32)
    qs = np.minimum(hsv[..., 1] * 4 // 256, 3).astype(np.int32)
    qv = np.minimum(hsv[..., 2] * 4 // 256, 3).astype(np.int32)
    ii = (qh * 16 + qs * 4 + qv).ravel()
    out.append(np.bincount(ii, minlength=192).astype(np.float32) / ii.size)
    for gy in range(2):
        for gx in range(2):
            sl = (slice(gy * 64, (gy + 1) * 64), slice(gx * 64, (gx + 1) * 64))
            qh = np.minimum(hsv[sl][..., 0] * 6 // 180, 5).astype(np.int32)
            qs = np.minimum(hsv[sl][..., 1] * 3 // 256, 2).astype(np.int32)
            qv = np.minimum(hsv[sl][..., 2] * 3 // 256, 2).astype(np.int32)
            ii = (qh * 9 + qs * 3 + qv).ravel()
            out.append(np.bincount(ii, minlength=54).astype(np.float32) / ii.size)
    rgbf = rgb.astype(np.float32) / 255.0
    lf = lab.astype(np.float32) / 255.0
    for arr in (lf, rgbf):
        for gy in range(4):
            for gx in range(4):
                patch = arr[gy * 32:(gy + 1) * 32, gx * 32:(gx + 1) * 32]
                out.append(patch.mean(axis=(0, 1)))
                out.append(patch.std(axis=(0, 1)))
    return np.concatenate(out)

def _hog_feat(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 8.0
    b = np.minimum(ang.astype(np.int32), 7)
    H = np.zeros((8, 8, 8), np.float32)
    for cy in range(8):
        for cx in range(8):
            bb = b[cy * 16:(cy + 1) * 16, cx * 16:(cx + 1) * 16].ravel()
            mm = mag[cy * 16:(cy + 1) * 16, cx * 16:(cx + 1) * 16].ravel()
            H[cy, cx] = np.bincount(bb, weights=mm, minlength=8)
    out = []
    eps = 1e-6
    for by in range(0, 8, 2):
        for bx in range(0, 8, 2):
            blk = H[by:by + 2, bx:bx + 2].ravel()
            blk = blk / np.sqrt((blk * blk).sum() + eps)
            blk = np.minimum(blk, 0.2)
            blk = blk / np.sqrt((blk * blk).sum() + eps)
            out.append(blk)
    out.append(H.sum(axis=(0, 1)))
    return np.concatenate(out).astype(np.float32)

def _gabor_feat(gray96):
    out = []
    for k in GABOR_KERNELS:
        r = np.abs(cv2.filter2D(gray96, cv2.CV_32F, k))
        r = cv2.resize(r, (6, 6), interpolation=cv2.INTER_AREA)
        out.append(r.ravel())
    return np.concatenate(out).astype(np.float32)

def _lbp_feat(gray96):
    from skimage.feature import local_binary_pattern
    g8 = np.uint8(np.clip(gray96 * 255, 0, 255))
    lbp = local_binary_pattern(g8, 8, 1, method='uniform').astype(np.int32)
    out = []
    for gy, gx in ((1, 1), (2, 2), (4, 4)):
        for iy in range(gy):
            for ix in range(gx):
                h0, h1 = iy * 96 // gy, (iy + 1) * 96 // gy
                w0, w1 = ix * 96 // gx, (ix + 1) * 96 // gx
                p = lbp[h0:h1, w0:w1].ravel()
                h = np.bincount(p, minlength=10).astype(np.float32)
                h /= max(h.sum(), 1)
                out.append(h)
    return np.concatenate(out)

def basic_image_worker(args):
    idx, path = args
    cv2.setNumThreads(1)
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb128 = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb128, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray96 = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    cf = _color_feats(rgb128)
    hf = _hog_feat(gray)
    gf = _gabor_feat(gray96)
    lf = _lbp_feat(gray96)
    tiny = cv2.resize(rgb, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    return idx, cf.astype(np.float32), hf, gf, lf, tiny

# ----------------------------- convolutional k-means -----------------------------
CK_PS = 6
CK_STRIDE = 4
CK_IMG = 96
CK_K = 256
CK_D = CK_PS * CK_PS * 3
_CK_MU = None; _CK_W = None; _CK_C = None; _CK_C2 = None

def _ck_norm(P):
    m = P.mean(1, keepdims=True)
    v = P.var(1, keepdims=True)
    return (P - m) / np.sqrt(v + 0.01)

def _ck_load(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (CK_IMG, CK_IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

def _ck_patches(im):
    pat = sliding_window_view(im, (CK_PS, CK_PS), axis=(0, 1))[::CK_STRIDE, ::CK_STRIDE]
    P = pat.transpose(0, 1, 3, 4, 2).reshape(-1, CK_D)
    return P, pat.shape[0], pat.shape[1]

def _ck_init(mu, W, C):
    global _CK_MU, _CK_W, _CK_C, _CK_C2
    _CK_MU, _CK_W, _CK_C = mu, W, C
    _CK_C2 = (C * C).sum(1)

def _ck_encode_worker(args):
    idx, path = args
    cv2.setNumThreads(1)
    im = _ck_load(path)
    P, h, w = _ck_patches(im)
    Pw = (_ck_norm(P) - _CK_MU) @ _CK_W
    d2 = (Pw * Pw).sum(1, keepdims=True) + _CK_C2[None, :] - 2.0 * (Pw @ _CK_C.T)
    np.maximum(d2, 0, out=d2)
    dist = np.sqrt(d2)
    act = dist.mean(1, keepdims=True) - dist
    np.maximum(act, 0, out=act)
    A = act.reshape(h, w, CK_K)
    hh = h // 2
    parts = [
        A.mean((0, 1)), A.max((0, 1)),
        A[:hh, :hh].mean((0, 1)), A[:hh, hh:].mean((0, 1)),
        A[hh:, :hh].mean((0, 1)), A[hh:, hh:].mean((0, 1)),
        A[:hh, :hh].max((0, 1)), A[:hh, hh:].max((0, 1)),
        A[hh:, :hh].max((0, 1)), A[hh:, hh:].max((0, 1)),
    ]
    return idx, np.concatenate(parts).astype(np.float32)

# ----------------------------- dense RootSIFT + VLAD -----------------------------
SIFT_MAX = 192.0
SIFT_SCALES = ((12, 8), (24, 12), (36, 16))
_SIFT = None; _S_MU = None; _S_W = None; _S_C = None; _S_C2 = None

def _sift_init_plain():
    global _SIFT
    _SIFT = cv2.SIFT_create(nfeatures=0, contrastThreshold=-10000, edgeThreshold=10000)
    cv2.setNumThreads(1)

def _sift_init_proj(mu, W):
    global _SIFT, _S_MU, _S_W
    _SIFT = cv2.SIFT_create(nfeatures=0, contrastThreshold=-10000, edgeThreshold=10000)
    _S_MU, _S_W = mu, W
    cv2.setNumThreads(1)

def _sift_init_vlad(mu, W, C):
    global _SIFT, _S_MU, _S_W, _S_C, _S_C2
    _SIFT = cv2.SIFT_create(nfeatures=0, contrastThreshold=-10000, edgeThreshold=10000)
    _S_MU, _S_W, _S_C = mu, W, C
    _S_C2 = (C * C).sum(1)
    cv2.setNumThreads(1)

def _dense_root_sift(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    sc = SIFT_MAX / max(h, w)
    im = cv2.resize(im, (max(8, int(round(w * sc))), max(8, int(round(h * sc)))),
                    interpolation=cv2.INTER_AREA)
    H, W = im.shape
    kps = []
    for size, stride in SIFT_SCALES:
        half = size // 2
        for y in range(half, H - half + 1, stride):
            for x in range(half, W - half + 1, stride):
                kps.append(cv2.KeyPoint(float(x), float(y), float(size)))
    kps, desc = _SIFT.compute(im, kps)
    if desc is None or len(desc) == 0:
        return np.zeros((1, 128), np.float32)
    desc = desc.astype(np.float32)
    desc /= np.maximum(desc.sum(1, keepdims=True), 1e-7)
    desc = np.sqrt(desc)
    return desc

def _sift_sample_worker(args):
    idx, path = args
    return _dense_root_sift(path)

def _sift_proj_worker(args):
    idx, path = args
    d = _dense_root_sift(path)
    return _l2(((d - _S_MU) @ _S_W).astype(np.float32))

def _l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)

def _sift_vlad_worker(args):
    idx, path = args
    d = _dense_root_sift(path)
    X = _l2(((d - _S_MU) @ _S_W).astype(np.float32))
    K = len(_S_C)
    d2 = (X * X).sum(1, keepdims=True) + _S_C2[None, :] - 2.0 * (X @ _S_C.T)
    lab = np.argmin(d2, axis=1)
    cnt = np.bincount(lab, minlength=K).astype(np.float32)
    R = np.zeros((K, 64), np.float32)
    np.add.at(R, lab, X)
    R -= cnt[:, None] * _S_C
    R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-6)
    R = np.sign(R) * np.sqrt(np.abs(R))
    v = R.ravel()
    v /= max(float(np.linalg.norm(v)), 1e-8)
    return idx, v.astype(np.float32)

# ----------------------------- text and scoring -----------------------------
_STOP = set(ENGLISH_STOP_WORDS)
_TOKRE = re.compile(r"[a-zA-Z]+")
_STEMMER = PorterStemmer()

def prep_text(s):
    out = []
    for t in _TOKRE.findall(s.lower()):
        if t in _STOP:
            continue
        st = _STEMMER.stem(t)
        if len(st) > 1:
            out.append(st)
    return ' '.join(out)

def normalize_scores(S):
    S = S.astype(np.float32, copy=True)
    S -= S.mean(1, keepdims=True)
    S /= np.maximum(S.std(1, keepdims=True), 1e-6)
    S -= S.mean(0, keepdims=True)
    S /= np.maximum(S.std(0, keepdims=True), 1e-6)
    return S

def sinkhorn_scores(Z, T=0.5, row_mass=5.0, iters=80):
    X = (Z / T).astype(np.float64)
    X -= X.max()
    P = np.exp(X)
    for _ in range(iters):
        P *= row_mass / np.maximum(P.sum(1, keepdims=True), 1e-300)
        P *= 1.0 / np.maximum(P.sum(0, keepdims=True), 1e-300)
    return np.log(np.maximum(P, 1e-300)).astype(np.float32)

def eval_recalls(S, owners):
    S = np.asarray(S, dtype=np.float64)
    n_img, n_cap = S.shape
    owners = np.asarray(owners)
    order_i = np.argsort(-S, axis=1, kind='stable')
    order_t = np.argsort(-S, axis=0, kind='stable')
    res = {}
    for K in (1, 5, 10):
        top = order_i[:, :K]
        res[f'i2t@{K}'] = 100.0 * (owners[top] == np.arange(n_img)[:, None]).any(1).mean()
        top = order_t[:K, :]
        res[f't2i@{K}'] = 100.0 * (top == owners[None, :]).any(0).mean()
    res['mean'] = float(np.mean(list(res.values())))
    return res


def nystrom_krr_scores(A, B, Y_sp, Xtest_sp, gamma, m_land, lam, seed=0):
    """Closed-form Nystrom RBF kernel ridge mapping visual features to sparse text targets."""
    rng = np.random.default_rng(seed)
    m = min(m_land, len(A))
    land = np.sort(rng.choice(len(A), m, replace=False))
    L = A[land]
    K_LL = np.exp(-gamma * np.maximum(2.0 - 2.0 * (L @ L.T), 0.0)).astype(np.float32)
    K_trL = np.exp(-gamma * np.maximum(2.0 - 2.0 * (A @ L.T), 0.0)).astype(np.float32)
    K_teL = np.exp(-gamma * np.maximum(2.0 - 2.0 * (B @ L.T), 0.0)).astype(np.float32)
    evK, UK = eigh(K_LL.astype(np.float64))
    keep = evK > 1e-6
    UK = UK[:, keep].astype(np.float32)
    evK = evK[keep].astype(np.float32)
    Wp = UK / np.sqrt(evK)[None, :]
    Ptr = K_trL @ Wp
    Pte = K_teL @ Wp
    pm = Ptr.mean(0)
    Ptr -= pm
    Pte -= pm
    del K_LL, K_trL, K_teL, UK, Wp
    G = (Ptr.T @ Ptr).astype(np.float32)
    evG, VG = eigh(G.astype(np.float64))
    evG = np.maximum(evG, 0.0).astype(np.float32)
    VG = VG.astype(np.float32)
    RHS = np.asarray((Y_sp.T @ Ptr).T, dtype=np.float32)
    Rt = VG.T @ RHS
    coef = (VG * (1.0 / (evG + lam))[None, :]) @ Rt
    P = (Pte @ coef).astype(np.float32)
    return np.asarray((Xtest_sp @ P.T).T, dtype=np.float32)

# ----------------------------- main pipeline -----------------------------
def main():
    t_start = time.time()
    TEST_DIR = os.environ.get('TEST_DIR', '/data/test')
    TEST_DIR = os.path.abspath(TEST_DIR)
    use_dev_labels = not TEST_DIR.startswith('/data/dev')
    label_splits = ['train', 'dev'] if use_dev_labels else ['train']
    print(f'[main] TEST_DIR={TEST_DIR} label_splits={label_splits}', flush=True)

    test_img_paths = sorted(glob.glob(os.path.join(TEST_DIR, 'images', '*.png')))
    with open(os.path.join(TEST_DIR, 'captions.json'), 'r', encoding='utf-8') as f:
        test_captions = json.load(f)
    n_test_img = len(test_img_paths)
    n_test_cap = len(test_captions)
    assert n_test_img > 0 and n_test_cap > 0
    assert n_test_cap % n_test_img == 0
    captions_per_image = n_test_cap // n_test_img
    print(f'[main] test images={n_test_img} captions={n_test_cap} per_image={captions_per_image}', flush=True)

    # Load labeled training pool (train only in dev rehearsal; train+dev for final).
    label_img_paths = []
    label_captions = []
    label_owners_parts = []
    img_offset = 0
    cap_offset = 0
    for split in label_splits:
        paths = sorted(glob.glob(f'/data/{split}/input/images/*.png'))
        with open(f'/data/{split}/input/captions.json', 'r', encoding='utf-8') as f:
            caps = json.load(f)
        with open(f'/data/{split}/owners.json', 'r', encoding='utf-8') as f:
            owners = np.asarray(json.load(f), dtype=np.int64)
        label_img_paths.extend(paths)
        label_captions.extend(caps)
        label_owners_parts.append(owners + img_offset)
        img_offset += len(paths)
        cap_offset += len(caps)
    n_lab_img = len(label_img_paths)
    label_owners = np.concatenate(label_owners_parts)
    n_lab_cap = len(label_captions)
    assert len(label_owners) == n_lab_cap
    print(f'[main] labeled images={n_lab_img} captions={n_lab_cap}', flush=True)

    all_img_paths = label_img_paths + test_img_paths
    all_captions = label_captions + test_captions
    n_total_img = len(all_img_paths)
    NPROC = 4

    # ---------- 1. Basic visual descriptors ----------
    t = time.time()
    dims = [1072, 520, 864, 210, 432]
    b_arrays = [np.zeros((n_total_img, d), np.float32) for d in dims]
    with Pool(NPROC) as pool:
        for k, (idx, cf, hf, gf, lf, tiny) in enumerate(
                pool.imap_unordered(basic_image_worker, enumerate(all_img_paths), chunksize=16)):
            b_arrays[0][idx] = cf
            b_arrays[1][idx] = hf
            b_arrays[2][idx] = gf
            b_arrays[3][idx] = lf
            b_arrays[4][idx] = tiny
    blocks_proc = []
    for name, arr in zip(('color', 'hog', 'gabor', 'lbp', 'tiny'), b_arrays):
        b = arr
        if name == 'color':
            b[:, :880] = np.sqrt(np.clip(b[:, :880], 0, None))
        elif name == 'gabor':
            b = np.log1p(np.clip(b, 0, None) * 5.0)
        elif name == 'hog':
            b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-6)
        elif name == 'lbp':
            b = np.sqrt(np.clip(b, 0, None)) * np.sqrt(10.0)
        elif name == 'tiny':
            b = (b - 0.5) * 2.0
        mu = b.mean(0, keepdims=True)
        sd = b.std(0, keepdims=True) + 1e-5
        b = (b - mu) / sd / np.sqrt(b.shape[1])
        blocks_proc.append(b.astype(np.float32))
    basic_feat = np.hstack(blocks_proc).astype(np.float32)
    del b_arrays, blocks_proc
    gc.collect()
    print(f'[main] basic features {basic_feat.shape} in {time.time()-t:.1f}s', flush=True)

    # ---------- 2. Convolutional k-means features ----------
    t = time.time()
    rng = np.random.default_rng(123)
    sel = rng.choice(n_total_img, min(700, n_total_img), replace=False)
    patch_samples = []
    for pidx in sel:
        im = _ck_load(all_img_paths[int(pidx)])
        P, _, _ = _ck_patches(im)
        take = min(300, len(P))
        ids = rng.choice(len(P), take, replace=False)
        patch_samples.append(P[ids])
    P = np.vstack(patch_samples).astype(np.float32)
    del patch_samples
    Pn = _ck_norm(P)
    ck_mu = Pn.mean(0).astype(np.float32)
    Pc = Pn - ck_mu
    cov = (Pc.T @ Pc) / len(Pc)
    ev, V = np.linalg.eigh(cov.astype(np.float64))
    ck_W = ((V * (1.0 / np.sqrt(np.maximum(ev, 0.0) + 0.1))) @ V.T).astype(np.float32)
    Pw = ((Pn - ck_mu) @ ck_W).astype(np.float32)
    if len(Pw) > 120000:
        Pw = Pw[rng.choice(len(Pw), 120000, replace=False)]
    km = KMeans(n_clusters=CK_K, n_init=1, init='k-means++', max_iter=40, tol=1e-3,
                random_state=7)
    km.fit(Pw)
    ck_C = km.cluster_centers_.astype(np.float32)
    del P, Pn, Pc, Pw, km
    gc.collect()
    conv_feat = np.zeros((n_total_img, 10 * CK_K), np.float32)
    with Pool(NPROC, initializer=_ck_init, initargs=(ck_mu, ck_W, ck_C)) as pool:
        for k, (idx, out) in enumerate(
                pool.imap_unordered(_ck_encode_worker, enumerate(all_img_paths), chunksize=8)):
            conv_feat[idx] = out
            if (k + 1) % 2500 == 0:
                print(f'[convkm] {k+1}/{n_total_img} elapsed {time.time()-t:.1f}s', flush=True)
    conv_feat = np.sqrt(np.clip(conv_feat, 0, None))
    cmu = conv_feat.mean(0, keepdims=True)
    csd = conv_feat.std(0, keepdims=True) + 1e-5
    conv_feat = ((conv_feat - cmu) / csd / np.sqrt(conv_feat.shape[1]) * 1.2).astype(np.float32)
    print(f'[main] convkm features {conv_feat.shape} in {time.time()-t:.1f}s', flush=True)

    # ---------- 3. Dense RootSIFT -> PCA64 -> L2 VLAD K=128 ----------
    t = time.time()
    rng = np.random.default_rng(123)
    sel500 = rng.choice(n_total_img, min(500, n_total_img), replace=False)
    with Pool(NPROC, initializer=_sift_init_plain) as pool:
        desc_list = pool.map(_sift_sample_worker,
                             [(int(i), all_img_paths[int(i)]) for i in sel500], chunksize=8)
    D = np.vstack([d for d in desc_list if len(d) > 0]).astype(np.float32)
    del desc_list
    if len(D) > 180000:
        D = D[rng.choice(len(D), 180000, replace=False)]
    s_mu = D.mean(0).astype(np.float32)
    Dc = D - s_mu
    cov = (Dc.T @ Dc) / len(Dc)
    ev, V = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(ev)[::-1][:64]
    s_W = V[:, order].astype(np.float32)
    del D, Dc
    # KMeans vocabulary on projected L2 descriptors from another sample
    rng2 = np.random.default_rng(42)
    sel300 = rng2.choice(n_total_img, min(300, n_total_img), replace=False)
    with Pool(NPROC, initializer=_sift_init_proj, initargs=(s_mu, s_W)) as pool:
        proj_list = pool.map(_sift_proj_worker,
                             [(int(i), all_img_paths[int(i)]) for i in sel300], chunksize=8)
    Dproj = _l2(np.vstack(proj_list).astype(np.float32))
    del proj_list
    if len(Dproj) > 200000:
        Dproj = Dproj[rng2.choice(len(Dproj), 200000, replace=False)]
    vkm = KMeans(n_clusters=128, n_init=1, init='k-means++', max_iter=25, tol=1e-3,
                 random_state=0).fit(Dproj)
    vC = vkm.cluster_centers_.astype(np.float32)
    del Dproj, vkm
    gc.collect()
    vlad_feat = np.zeros((n_total_img, 128 * 64), np.float32)
    with Pool(NPROC, initializer=_sift_init_vlad, initargs=(s_mu, s_W, vC)) as pool:
        for k, (idx, out) in enumerate(
                pool.imap_unordered(_sift_vlad_worker, enumerate(all_img_paths), chunksize=8)):
            vlad_feat[idx] = out
            if (k + 1) % 1000 == 0:
                print(f'[vlad] {k+1}/{n_total_img} elapsed {time.time()-t:.1f}s', flush=True)
    vlad_feat = _l2(vlad_feat).astype(np.float32) * 1.3
    print(f'[main] vlad features {vlad_feat.shape} in {time.time()-t:.1f}s', flush=True)

    # ---------- 4. Block-specific PCA projections and global visual PCA ----------
    t = time.time()
    def block_pca_pair(block_all, ncomp):
        p = PCA(n_components=ncomp, svd_solver='randomized', random_state=42)
        Z = p.fit_transform(block_all).astype(np.float32)
        return np.ascontiguousarray(Z[:n_lab_img]), np.ascontiguousarray(Z[n_lab_img:])
    block_vis = {}
    block_vis['color'] = block_pca_pair(basic_feat[:, :1072], 256)
    block_vis['scene'] = block_pca_pair(basic_feat[:, 1072:2666], 512)
    block_vis['conv'] = block_pca_pair(conv_feat, 512)
    block_vis['vlad'] = block_pca_pair(vlad_feat, 512)
    Vraw = np.hstack([basic_feat, conv_feat, vlad_feat]).astype(np.float32)
    del basic_feat, conv_feat, vlad_feat
    gc.collect()
    pca = PCA(n_components=1000, svd_solver='randomized', random_state=42)
    Vp = pca.fit_transform(Vraw).astype(np.float32)
    X_lab = np.ascontiguousarray(Vp[:n_lab_img])
    X_test = np.ascontiguousarray(Vp[n_lab_img:])
    del Vraw, Vp
    gc.collect()
    print(f'[main] visual PCA + blocks {X_lab.shape}/{X_test.shape} in {time.time()-t:.1f}s', flush=True)

    # ---------- 5. Text TF-IDF and LSA ----------
    t = time.time()
    docs = [prep_text(c) for c in all_captions]
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_df=0.7, sublinear_tf=True,
                          norm='l2', max_features=80000, token_pattern=r'(?u)\b\w+\b')
    Xtf_all = vec.fit_transform(docs).astype(np.float32)
    del docs
    Xtf_lab_caps = Xtf_all[:n_lab_cap].tocsr()
    Xtf_test = Xtf_all[n_lab_cap:].tocsr()
    YtestT = Xtf_test.T.tocsr()
    # image-mean labeled text target
    Mavg = sparse.csr_matrix(
        (np.full(n_lab_cap, 1.0 / captions_per_image, np.float32),
         (label_owners, np.arange(n_lab_cap))),
        shape=(n_lab_img, n_lab_cap))
    Ymean = (Mavg @ Xtf_lab_caps).tocsr()
    row_norm = np.sqrt(np.asarray(Ymean.multiply(Ymean).sum(1)).ravel()).astype(np.float32)
    row_norm = np.maximum(row_norm, 1e-8)
    Ytarget = (sparse.diags(1.0 / row_norm) @ Ymean).tocsr()
    del Ymean
    svd = TruncatedSVD(n_components=1000, n_iter=6, random_state=42, algorithm='randomized')
    Zlsa = svd.fit_transform(Xtf_all).astype(np.float32)
    Zlsa_lab_caps = Zlsa[:n_lab_cap]
    Zlsa_test = Zlsa[n_lab_cap:].astype(np.float32)
    Ylsa_lab = np.asarray(Mavg @ Zlsa_lab_caps, dtype=np.float32)
    del Xtf_all, Zlsa, Zlsa_lab_caps
    gc.collect()
    print(f'[main] text tfidf={Ytarget.shape} lsa={Ylsa_lab.shape} in {time.time()-t:.1f}s', flush=True)

    # ---------- 6. Cross-modal models ----------
    scores_list = []
    Xm = X_lab.mean(0).astype(np.float32)
    Xc = (X_lab - Xm).astype(np.float32)

    # 6a. linear ridge image -> text TFIDF
    t = time.time()
    RHS_lin = np.asarray((Ytarget.T @ Xc).T, dtype=np.float32)
    Wlin = np.linalg.solve((Xc.T @ Xc + 10.0 * np.eye(1000, dtype=np.float32)).astype(np.float32),
                           RHS_lin)
    P = ((X_test - Xm) @ Wlin).astype(np.float32)
    S_lin = np.asarray((Xtf_test @ P.T).T, dtype=np.float32)
    del Wlin, P, RHS_lin
    gc.collect()
    print(f'[model] linear ridge done in {time.time()-t:.1f}s', flush=True)

    # 6b. Nystrom RBF kernel ridge models
    KRR_CFGS = [(0.3, 0.3), (0.3, 1.0), (0.5, 0.3), (0.5, 1.0)]
    At = _l2(X_lab).astype(np.float32)
    Bt = _l2(X_test).astype(np.float32)
    rngL = np.random.default_rng(0)
    M_land = min(2000, len(At))
    land_idx = np.sort(rngL.choice(len(At), M_land, replace=False))
    L = At[land_idx]
    s_krr = {}
    for gamma in sorted(set(g for g, _ in KRR_CFGS)):
        t = time.time()
        K_LL = np.exp(-gamma * np.maximum(2.0 - 2.0 * (L @ L.T), 0.0)).astype(np.float32)
        K_trL = np.exp(-gamma * np.maximum(2.0 - 2.0 * (At @ L.T), 0.0)).astype(np.float32)
        K_teL = np.exp(-gamma * np.maximum(2.0 - 2.0 * (Bt @ L.T), 0.0)).astype(np.float32)
        evK, UK = eigh(K_LL.astype(np.float64))
        keep = evK > 1e-6
        UK = UK[:, keep].astype(np.float32)
        evK = evK[keep].astype(np.float32)
        Wp = UK / np.sqrt(evK)[None, :]
        Phi_tr = K_trL @ Wp
        Phi_te = K_teL @ Wp
        pm = Phi_tr.mean(0)
        Phi_tr -= pm
        Phi_te -= pm
        del K_LL, K_trL, K_teL, UK, Wp
        G = (Phi_tr.T @ Phi_tr).astype(np.float32)
        evG, VG = eigh(G.astype(np.float64))
        evG = np.maximum(evG, 0.0).astype(np.float32)
        VG = VG.astype(np.float32)
        RHS = np.asarray((Ytarget.T @ Phi_tr).T, dtype=np.float32)
        Rt = VG.T @ RHS
        del RHS, G
        for g2, lam in KRR_CFGS:
            if g2 != gamma:
                continue
            coef = (VG * (1.0 / (evG + lam))[None, :]) @ Rt
            P = (Phi_te @ coef).astype(np.float32)
            S = np.asarray((Xtf_test @ P.T).T, dtype=np.float32)
            s_krr[(gamma, lam)] = S
            del coef, P, S
        del Phi_tr, Phi_te, evG, VG, Rt
        gc.collect()
        print(f'[model] KRR gamma={gamma} done in {time.time()-t:.1f}s', flush=True)

    # 6c. regularized CCA image PCA(1000) <-> LSA(1000)
    t = time.time()
    Ym_l = Ylsa_lab.mean(0).astype(np.float32)
    Yc = (Ylsa_lab - Ym_l).astype(np.float32)
    Cxx = (Xc.T @ Xc) / float(n_lab_img)
    Cyy = (Yc.T @ Yc) / float(n_lab_img)
    Cxx.flat[::Cxx.shape[0] + 1] += 0.05
    Cyy.flat[::Cyy.shape[0] + 1] += 0.05
    evx, Vx = eigh(Cxx.astype(np.float64))
    evy, Vy = eigh(Cyy.astype(np.float64))
    Cxi = (Vx * (1.0 / np.sqrt(np.maximum(evx, 1e-8)))) @ Vx.T
    Cyi = (Vy * (1.0 / np.sqrt(np.maximum(evy, 1e-8)))) @ Vy.T
    Xw = Xc @ Cxi
    Yw = Yc @ Cyi
    Mmat = (Xw.T @ Yw) / float(n_lab_img)
    U, sv, Vt = np.linalg.svd(Mmat, full_matrices=False)
    kcca = 300
    Amat = (Cxi @ U[:, :kcca]).astype(np.float32)
    Bmat = (Cyi @ Vt[:kcca].T).astype(np.float32)
    Px = ((X_test - Xm) @ Amat).astype(np.float32)
    Py = ((Zlsa_test - Ym_l) @ Bmat).astype(np.float32)
    S_cca = ((Px * (sv[:kcca].astype(np.float32) ** 0.5)) @ Py.T).astype(np.float32)
    del Xc, Yc, Cxx, Cyy, Cxi, Cyi, Xw, Yw, U, Vt, Amat, Bmat, Px, Py
    gc.collect()
    print(f'[model] CCA done in {time.time()-t:.1f}s', flush=True)

    # 6d. Larger-landmark full-visual KRR
    t = time.time()
    S_m3500 = nystrom_krr_scores(At, Bt, Ytarget, Xtf_test, 0.5, 3500, 0.3, seed=0)
    print(f'[model] KRR M=3500 done in {time.time()-t:.1f}s', flush=True)

    # 6e. Block-specific KRR models for ensemble diversity
    t = time.time()
    s_block = {}
    S_block_conv35 = None
    for bname in ('conv', 'color', 'scene', 'vlad'):
        Araw, Braw = block_vis[bname]
        Ab = _l2(Araw.astype(np.float32))
        Bb = _l2(Braw.astype(np.float32))
        s_block[bname] = nystrom_krr_scores(Ab, Bb, Ytarget, Xtf_test, 0.5, 2000, 0.3, seed=0)
        if bname == 'conv':
            S_block_conv35 = nystrom_krr_scores(Ab, Bb, Ytarget, Xtf_test, 0.5, 3500, 0.3, seed=0)
        del Ab, Bb
        gc.collect()
    del block_vis
    print(f'[model] block KRR done in {time.time()-t:.1f}s', flush=True)

    # 6f. Reverse KRR: LSA caption features -> visual PCA features
    t = time.time()
    Ytr_l2 = _l2(Ylsa_lab.astype(np.float32))
    Yte_l2 = _l2(Zlsa_test.astype(np.float32))
    rev_g = 0.3
    rngR = np.random.default_rng(1)
    mR = min(2000, len(Ytr_l2))
    landR = np.sort(rngR.choice(len(Ytr_l2), mR, replace=False))
    LR = Ytr_l2[landR]
    KR_LL = np.exp(-rev_g * np.maximum(2.0 - 2.0 * (LR @ LR.T), 0.0)).astype(np.float32)
    KR_tr = np.exp(-rev_g * np.maximum(2.0 - 2.0 * (Ytr_l2 @ LR.T), 0.0)).astype(np.float32)
    KR_te = np.exp(-rev_g * np.maximum(2.0 - 2.0 * (Yte_l2 @ LR.T), 0.0)).astype(np.float32)
    evr, Ur = eigh(KR_LL.astype(np.float64))
    keepr = evr > 1e-6
    Ur = Ur[:, keepr].astype(np.float32)
    evr = evr[keepr].astype(np.float32)
    Wpr = Ur / np.sqrt(evr)[None, :]
    Rtr = KR_tr @ Wpr
    Rte = KR_te @ Wpr
    mr = Rtr.mean(0)
    Rtr -= mr
    Rte -= mr
    del KR_LL, KR_tr, KR_te, Ur, Wpr, LR
    Gr = (Rtr.T @ Rtr).astype(np.float32)
    evgr, Vgr = eigh(Gr.astype(np.float64))
    evgr = np.maximum(evgr, 0.0).astype(np.float32)
    Vgr = Vgr.astype(np.float32)
    RHSr = np.asarray((X_lab.T @ Rtr).T, dtype=np.float32)
    Rtr_proj = Vgr.T @ RHSr
    coefr = (Vgr * (1.0 / (evgr + 1.0))[None, :]) @ Rtr_proj
    Pimg = (Rte @ coefr).astype(np.float32)
    S_rev = np.asarray((Pimg @ X_test.T).T, dtype=np.float32)
    del Ytr_l2, Yte_l2, Rtr, Rte, Gr, evgr, Vgr, RHSr, Rtr_proj, coefr, Pimg
    gc.collect()
    print(f'[model] reverse KRR done in {time.time()-t:.1f}s', flush=True)

    # ---------- 7. Normalize, ensemble, balanced Sinkhorn ----------
    Z_lin = normalize_scores(S_lin)
    Z_cca = normalize_scores(S_cca)
    Z_krr = {key: normalize_scores(val) for key, val in s_krr.items()}
    Zb = {key: normalize_scores(val) for key, val in s_block.items()}
    Z_3500 = normalize_scores(S_m3500)
    Z_conv35 = normalize_scores(S_block_conv35)
    Z_rev = normalize_scores(S_rev)
    # fixed ensemble weights (selected on train-only dev rehearsal)
    E = (0.072 * Z_lin + 0.090 * Z_cca
         + 0.072 * Z_krr[(0.3, 0.3)] + 0.072 * Z_krr[(0.3, 1.0)]
         + 0.099 * Z_krr[(0.5, 0.3)] + 0.072 * Z_krr[(0.5, 1.0)]
         + 0.117 * Z_3500
         + 0.189 * Zb['conv'] + 0.054 * Zb['color']
         + 0.027 * Zb['scene'] + 0.027 * Zb['vlad']
         + 0.009 * Z_rev
         + 0.100 * Z_conv35)
    S_out = sinkhorn_scores(E, T=0.55, row_mass=float(captions_per_image), iters=80)
    if not np.isfinite(S_out).all():
        S_out = E.astype(np.float32)
    os.makedirs('/output', exist_ok=True)
    out_path = '/output/scores.npy'
    np.save(out_path, S_out.astype(np.float32))
    print(f'[main] wrote {out_path} shape={S_out.shape} finite={bool(np.isfinite(S_out).all())} '
          f'total_time={time.time()-t_start:.1f}s', flush=True)

    # Optional aggregate dev metric when visible development answers are present.
    owners_path = os.path.join(os.path.dirname(TEST_DIR.rstrip('/')), 'owners.json')
    if os.path.exists(owners_path):
        with open(owners_path, 'r', encoding='utf-8') as f:
            own = json.load(f)
        if len(own) == S_out.shape[1]:
            res = eval_recalls(S_out, own)
            print('[dev-metric] mean={:.2f} I2T {:.1f}/{:.1f}/{:.1f} T2I {:.1f}/{:.1f}/{:.1f}'.format(
                res['mean'], res['i2t@1'], res['i2t@5'], res['i2t@10'],
                res['t2i@1'], res['t2i@5'], res['t2i@10']), flush=True)

if __name__ == '__main__':
    main()
