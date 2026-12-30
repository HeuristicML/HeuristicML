"""Additional classical descriptors: fine colour layout, larger tiny image, higher-resolution HOG."""
import numpy as np, cv2
from feats import _hog

cv2.setNumThreads(1)
_HOG256 = None


def _hog256():
    global _HOG256
    if _HOG256 is None:
        _HOG256 = cv2.HOGDescriptor((256, 256), (32, 32), (16, 16), (16, 16), 9)
    return _HOG256


def color8(bgr):
    small = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = []
    for img, (nh, ns, nv), off in ((hsv, (8, 4, 4), 0.0), (lab, (8, 4, 4), 0.0)):
        c0 = img[..., 0] * (nh / (180.0 if off == 0.0 and img is hsv else 256.0))
        c1 = img[..., 1] * (ns / 256.0) if img is hsv else np.clip((img[..., 1] - 128) * (ns / 256.0) + ns / 2, 0, ns - 0.001)
        c2 = img[..., 2] * (nv / 256.0) if img is hsv else np.clip((img[..., 2] - 128) * (nv / 256.0) + nv / 2, 0, nv - 0.001)
        idx = (c0.astype(int) * ns + c1.astype(int)) * nv + c2.astype(int)
        nb = nh * ns * nv
        for g in (2, 6):
            n = 96 // g
            c = idx[:g * n, :g * n].reshape(g, n, g, n).transpose(0, 2, 1, 3).reshape(g * g, n * n)
            hh = np.zeros((g * g, nb), np.float32)
            for r in range(g * g):
                hh[r] = np.bincount(c[r], minlength=nb)
            hh /= n * n
            out.append(hh.ravel())
    return np.concatenate(out).astype(np.float32)


def tiny64(bgr):
    t = cv2.resize(bgr, (48, 48), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(t, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab.ravel()


def hog256(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return _hog256().compute(g).ravel().astype(np.float32)


def extra(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError('unreadable image')
    return np.concatenate([color8(bgr), tiny64(bgr), hog256(bgr)])


def _chunk(paths):
    return np.stack([extra(p) for p in paths])


def extract2(paths, nproc=4):
    from multiprocessing import Pool
    step = 32
    chunks = [paths[i:i + step] for i in range(0, len(paths), step)]
    with Pool(nproc) as p:
        res = p.map(_chunk, chunks)
    return np.concatenate(res, 0)
