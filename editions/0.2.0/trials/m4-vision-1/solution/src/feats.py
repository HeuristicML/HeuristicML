"""Classical image descriptors (no learned components)."""
import os, numpy as np, cv2

cv2.setNumThreads(1)

GABOR = None
HOG = None


def _gabor_kernels():
    global GABOR
    if GABOR is None:
        ks = []
        for lam in (4.0, 8.0, 16.0, 32.0):
            for th in np.arange(8) * np.pi / 8:
                sig = 0.56 * lam
                k = cv2.getGaborKernel((31, 31), sig, th, lam, 0.5, 0, ktype=cv2.CV_32F)
                k -= k.mean()
                k /= np.sqrt((k * k).sum())
                ks.append(k)
        GABOR = ks
    return GABOR


def _hog():
    global HOG
    if HOG is None:
        HOG = cv2.HOGDescriptor((128, 128), (16, 16), (8, 8), (8, 8), 9)
    return HOG


def gist(gray):
    ks = _gabor_kernels()
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    out = []
    for k in ks:
        r = cv2.filter2D(g, cv2.CV_32F, k)
        m = np.abs(r)
        m = cv2.resize(m, (8, 8), interpolation=cv2.INTER_AREA)
        out.append(m.ravel())
    return np.concatenate(out).astype(np.float32)


def color_feats(bgr):
    small = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    f = []
    # spatial colour moments
    for img in (lab, hsv):
        for g in (2, 4):
            n = 64 // g
            cells = img.reshape(g, n, g, n, 3).transpose(0, 2, 1, 3, 4).reshape(g, g, n * n, 3)
            f.append(cells.mean(2).ravel())
            f.append(cells.std(2).ravel())
    # colour histograms (HSV 3D + Lab 3D), spatial pyramid 1x1,2x2,4x4
    h = hsv[..., 0] * (8 / 180.0)
    s = hsv[..., 1] * (4 / 256.0)
    v = hsv[..., 2] * (4 / 256.0)
    idx = (np.minimum(h, 7.999).astype(int) * 16 + np.minimum(s, 3.999).astype(int) * 4
           + np.minimum(v, 3.999).astype(int))
    l = lab[..., 0] * (8 / 256.0)
    a = (lab[..., 1] - 128) * (4 / 256.0) + 2
    b = (lab[..., 2] - 128) * (4 / 256.0) + 2
    idx2 = (np.minimum(l, 7.999).astype(int) * 16 + np.minimum(np.maximum(a, 0), 3.999).astype(int) * 4
            + np.minimum(np.maximum(b, 0), 3.999).astype(int))
    for idxs, nb in ((idx, 128), (idx2, 128)):
        for g in (1, 2, 4):
            n = 64 // g
            c = idxs.reshape(g, n, g, n).transpose(0, 2, 1, 3).reshape(g * g, n * n)
            hh = np.zeros((g * g, nb), np.float32)
            for r in range(g * g):
                hh[r] = np.bincount(c[r], minlength=nb)
            hh /= n * n
            f.append(hh.ravel())
    return np.concatenate(f).astype(np.float32)


def tiny(bgr):
    t = cv2.resize(bgr, (32, 32), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(t, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab.ravel()


def hog_feat(gray):
    g = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    d = _hog().compute(np.clip(g, 0, 255).astype(np.uint8))
    return d.ravel().astype(np.float32)


def basic(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError('unreadable image')
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.concatenate([gist(gray), color_feats(bgr), tiny(bgr), hog_feat(gray)])


def _chunk(paths):
    return np.stack([basic(p) for p in paths])


def extract(paths, nproc=4):
    """Returns float32 matrix (n, d) of basic descriptors."""
    from multiprocessing import Pool
    n = len(paths)
    step = 32
    chunks = [paths[i:i + step] for i in range(0, n, step)]
    if nproc <= 1:
        res = [_chunk(c) for c in chunks]
    else:
        with Pool(nproc) as p:
            res = p.map(_chunk, chunks)
    return np.concatenate(res, 0)
