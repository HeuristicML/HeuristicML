"""Numba HOG pyramid (Dalal-Triggs style, 32 dims per cell, uint8 quantised)."""
import numpy as np
import cv2
from numba import njit

CELL = 8
NB = 27  # 18 signed + 9 unsigned
FEAT = 32
QSCALE = 1000.0


def _make_table():
    g = np.arange(-127, 128, dtype=np.float64)
    gx, gy = np.meshgrid(g, g)
    ang = np.arctan2(gy, gx)
    ang[ang < 0] += 2 * np.pi
    bs = ang * (18.0 / (2 * np.pi))
    b0 = np.floor(bs).astype(np.int64)
    b0[b0 >= 18] = 17
    ws = bs - b0
    tab = np.zeros((255 * 255, 2), dtype=np.float32)
    tab[:, 0] = b0.ravel()
    tab[:, 1] = ws.ravel()
    return tab


TAB = _make_table()


@njit(cache=True, fastmath=True)
def _hog_hist(gray, cell, tab):
    """Signed orientation histogram (18 bins), hard cell assignment, soft orientation."""
    H, W = gray.shape
    ncy = H // cell
    ncx = W // cell
    hist = np.zeros((ncy, ncx, 18), dtype=np.float32)
    for y in range(H):
        ym = y - 1 if y > 0 else y
        yp = y + 1 if y < H - 1 else y
        i = y // cell
        for x in range(W):
            xm = x - 1 if x > 0 else x
            xp = x + 1 if x < W - 1 else x
            gx = gray[y, xp] - gray[y, xm]
            gy = gray[yp, x] - gray[ym, x]
            m = np.float32(np.sqrt(gx * gx + gy * gy))
            if m <= 1e-3:
                continue
            qx = int(gx) + 127
            qy = int(gy) + 127
            if qx < 0:
                qx = 0
            elif qx > 254:
                qx = 254
            if qy < 0:
                qy = 0
            elif qy > 254:
                qy = 254
            k = qy * 255 + qx
            b0 = int(tab[k, 0])
            ws = tab[k, 1]
            b1 = b0 + 1
            if b1 >= 18:
                b1 = 0
            hist[i, x // cell, b0] += m * (np.float32(1.0) - ws)
            hist[i, x // cell, b1] += m * ws
    return hist


def _smooth3(a):
    """separable [1 2 1]/4 smoothing over the two spatial axes of (h, w, c)."""
    t = np.empty_like(a)
    t[1:-1] = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]
    t[0] = 0.75 * a[0] + 0.25 * a[1]
    t[-1] = 0.75 * a[-1] + 0.25 * a[-2]
    o = np.empty_like(a)
    o[:, 1:-1] = 0.25 * t[:, :-2] + 0.5 * t[:, 1:-1] + 0.25 * t[:, 2:]
    o[:, 0] = 0.75 * t[:, 0] + 0.25 * t[:, 1]
    o[:, -1] = 0.75 * t[:, -1] + 0.25 * t[:, -2]
    return o


@njit(cache=True, fastmath=True)
def _hog_norm(S, G):
    ncy = S.shape[0]
    ncx = S.shape[1]
    out = np.zeros((ncy, ncx, FEAT), dtype=np.float32)
    for i in range(ncy):
        for j in range(ncx):
            for bi in range(2):
                for bj in range(2):
                    t0 = 0.0
                    t1 = 0.0
                    t2 = 0.0
                    t3 = 0.0
                    for a in range(2):
                        for b in range(2):
                            t0 += G[i + bi + a, j + bj + b, 0]
                            t1 += G[i + bi + a, j + bj + b, 1]
                            t2 += G[i + bi + a, j + bj + b, 2]
                            t3 += G[i + bi + a, j + bj + b, 3]
                    n = np.float32(0.25 / np.sqrt(t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + 1e-4))
                    if n > 10.0:
                        n = np.float32(10.0)
                    for c in range(18):
                        out[i, j, c] += S[i, j, c] * n
                    v = t0 * n
                    if v > 0.2:
                        v = 0.2
                    out[i, j, 27 + bi * 2 + bj] = v
            for c in range(18):
                v = out[i, j, c]
                if v > 0.2:
                    v = 0.2
                out[i, j, c] = v
            for c in range(9):
                out[i, j, 18 + c] = out[i, j, c] + out[i, j, c + 9]
    return out


def hog(gray):
    """gray: float32 (H, W) with H, W multiples of CELL. Returns uint8 (H/8, W/8, 32)."""
    S = _hog_hist(gray, CELL, TAB)
    S = _smooth3(S)
    ncy, ncx = S.shape[:2]
    Sp = np.zeros((ncy + 2, ncx + 2, 18), dtype=np.float32)
    Sp[1:-1, 1:-1] = S
    G = np.empty((ncy + 2, ncx + 2, 4), dtype=np.float32)
    for k in range(4):
        G[:, :, k] = Sp[:, :, 2 * k] + Sp[:, :, 2 * k + 1] + Sp[:, :, 9 + 2 * k] + Sp[:, :, 10 + 2 * k]
    G[:, :, 3] += Sp[:, :, 8] + Sp[:, :, 17]
    out = _hog_norm(S, G)
    np.clip(out * QSCALE, 0, 255, out=out)
    return out.astype(np.uint8)


def level_scale(k, interval, s_top):
    return s_top * 2.0 ** (-k / interval)


def build_pyramid(img, interval, s_top, k_min_cell=5):
    """Returns (flat, base, Hs, Ws, S, PX, PY).
    flat: uint8 (total_cells, 32) concatenation of all levels; level k occupies
    rows base[k] .. base[k] + Hs[k]*Ws[k] in row-major (Hs[k], Ws[k], 32) order.
    S[k]: scale of level k (padded pixel = S[k] * original pixel + pad)."""
    H, W = img.shape[:2]
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    s_min = k_min_cell * CELL / min(H, W)
    K = int(np.floor(interval * np.log2(s_top / s_min))) + 1
    levels = []
    S = np.empty(K, dtype=np.float64)
    PX = np.empty(K, dtype=np.float64)
    PY = np.empty(K, dtype=np.float64)
    for k in range(K):
        s = s_top * 2.0 ** (-k / interval)
        if s > 1.0:
            g = cv2.resize(gray0, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        else:
            g = cv2.resize(gray0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = g.shape
        ncy = int(np.ceil(h / 8.0))
        ncx = int(np.ceil(w / 8.0))
        if (ncy * 8 - h) % 2:
            ncy += 1
        if (ncx * 8 - w) % 2:
            ncx += 1
        py = (ncy * 8 - h) // 2
        px = (ncx * 8 - w) // 2
        g = cv2.copyMakeBorder(g, py, ncy * 8 - h - py, px, ncx * 8 - w - px, cv2.BORDER_REPLICATE)
        levels.append(hog(g))
        S[k] = s
        PX[k] = px
        PY[k] = py
    sizes = np.array([l.shape[0] * l.shape[1] for l in levels], dtype=np.int64)
    base = np.zeros(K, dtype=np.int64)
    base[1:] = np.cumsum(sizes)[:-1]
    flat = np.concatenate([l.reshape(-1, 32) for l in levels])
    Hs = np.array([l.shape[0] for l in levels], dtype=np.int64)
    Ws = np.array([l.shape[1] for l in levels], dtype=np.int64)
    return flat, base, Hs, Ws, S, PX, PY


def flip_pyramid(flat, base, Hs, Ws):
    out = np.empty_like(flat)
    for k in range(len(base)):
        n = Hs[k] * Ws[k]
        lvl = flat[base[k]:base[k] + n].reshape(Hs[k], Ws[k], 32)
        out[base[k]:base[k] + n] = flip_level(lvl).reshape(-1, 32)
    return out


# feature permutation for a horizontal flip
FLIP_PERM = np.array([(9 - b) % 18 for b in range(18)] + [(9 - b) % 9 for b in range(9)] + [28, 27, 30, 29, 31],
                     dtype=np.int64)


def flip_level(f):
    return np.ascontiguousarray(f[:, ::-1][:, :, FLIP_PERM])
