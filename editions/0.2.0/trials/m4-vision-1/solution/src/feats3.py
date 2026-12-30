"""Third group of classical descriptors: 12x12 colour layout, uniform LBP texture, finer GIST."""
import numpy as np, cv2
from feats import _gabor_kernels

cv2.setNumThreads(1)


def _grid_hist(idx, g, n, nb):
    c = idx[:g * n, :g * n].reshape(g, n, g, n).transpose(0, 2, 1, 3).reshape(g * g, n * n)
    hh = np.zeros((g * g, nb), np.float32)
    for r in range(g * g):
        hh[r] = np.bincount(c[r], minlength=nb)
    hh /= n * n
    return hh.ravel()


def color12(bgr):
    small = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    h = np.minimum(hsv[..., 0] * (8 / 180.0), 7.999).astype(int)
    s = np.minimum(hsv[..., 1] * (4 / 256.0), 3.999).astype(int)
    v = np.minimum(hsv[..., 2] * (4 / 256.0), 3.999).astype(int)
    l = np.minimum(lab[..., 0] * (4 / 256.0), 3.999).astype(int)
    a = np.clip((lab[..., 1] - 128) * (4 / 256.0) + 2, 0, 3.999).astype(int)
    b = np.clip((lab[..., 2] - 128) * (4 / 256.0) + 2, 0, 3.999).astype(int)
    return np.concatenate([_grid_hist((h * 4 + s) * 4 + v, 12, 8, 128), _grid_hist((l * 4 + a) * 4 + b, 12, 8, 64)]).astype(np.float32)


def _uniform_table():
    tab = np.zeros(256, np.int64)
    nxt = 1
    for c in range(256):
        bits = [(c >> i) & 1 for i in range(8)]
        trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if trans <= 2:
            tab[c] = nxt
            nxt += 1
    return tab, nxt


_LBP = None


def lbp(bgr):
    global _LBP
    if _LBP is None:
        _LBP = _uniform_table()
    tab, nb = _LBP
    gray = cv2.cvtColor(cv2.resize(bgr, (130, 130), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    c = gray[1:-1, 1:-1]
    code = np.zeros(c.shape, np.uint8)
    k = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            code |= ((gray[1 + dy:gray.shape[0] - 1 + dy, 1 + dx:gray.shape[1] - 1 + dx] >= c).astype(np.uint8) << k)
            k += 1
    return _grid_hist(tab[code], 8, 16, nb).astype(np.float32)


def gist16(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA), (5, 5), 0)
    out = []
    for k in _gabor_kernels():
        m = np.abs(cv2.filter2D(g, cv2.CV_32F, k))
        out.append(cv2.resize(m, (12, 12), interpolation=cv2.INTER_AREA).ravel())
    return np.concatenate(out).astype(np.float32)


def extra3(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError('unreadable image')
    return np.concatenate([color12(bgr), lbp(bgr), gist16(bgr)])


def _chunk(paths):
    return np.stack([extra3(p) for p in paths])


def _lbp_chunk(paths):
    out = []
    for p in paths:
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError('unreadable image')
        out.append(lbp(bgr))
    return np.stack(out)


def extract_lbp(paths, nproc=4):
    from multiprocessing import Pool
    step = 32
    chunks = [paths[i:i + step] for i in range(0, len(paths), step)]
    with Pool(nproc) as p:
        res = p.map(_lbp_chunk, chunks)
    return np.concatenate(res, 0)


def extract3(paths, nproc=4):
    from multiprocessing import Pool
    step = 32
    chunks = [paths[i:i + step] for i in range(0, len(paths), step)]
    with Pool(nproc) as p:
        res = p.map(_chunk, chunks)
    return np.concatenate(res, 0)
