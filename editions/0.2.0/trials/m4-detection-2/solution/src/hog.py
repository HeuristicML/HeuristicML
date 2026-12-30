"""HOG feature maps (own implementation, numpy + OpenCV signal transforms only)."""
import numpy as np
import cv2

cv2.setNumThreads(1)


def grad(img, color=True):
    """img: uint8 HxWx3 -> magnitude, orientation in degrees [0,360)."""
    if color:
        best = None
        bori = None
        for c in range(3):
            ch = np.ascontiguousarray(img[:, :, c])
            gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=1)
            gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=1)
            m = cv2.magnitude(gx, gy)
            o = cv2.phase(gx, gy, angleInDegrees=True)
            if best is None:
                best, bori = m, o
            else:
                mask = m > best
                best = np.where(mask, m, best)
                bori = np.where(mask, o, bori)
        return best * (1.0 / 255.0), bori
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    return cv2.magnitude(gx, gy) * (1.0 / 255.0), cv2.phase(gx, gy, angleInDegrees=True)


try:
    from numba import njit

    @njit(cache=False, fastmath=True)
    def _hist_nb(mag, ori, Hc, Wc, nbins, period):
        H, W = mag.shape
        out = np.zeros((Hc, Wc, nbins), np.float32)
        fy = Hc / H
        fx = Wc / W
        sc = nbins / period
        for y in range(H):
            cy = int(y * fy)
            for x in range(W):
                m = mag[y, x]
                if m <= 0.0:
                    continue
                b = ori[y, x] * sc
                b0 = int(b)
                f = b - b0
                if b0 >= nbins:
                    b0 -= nbins
                b1 = b0 + 1
                if b1 >= nbins:
                    b1 = 0
                cx = int(x * fx)
                out[cy, cx, b0] += m * (1.0 - f)
                out[cy, cx, b1] += m * f
        return out
except Exception:  # pragma: no cover
    _hist_nb = None


def _hist_np(mag, ori, Hc, Wc, nbins, period):
    H, W = mag.shape
    b = ori * (nbins / period)
    b0 = np.floor(b).astype(np.int32)
    f = (b - b0).astype(np.float32)
    b0 %= nbins
    b1 = (b0 + 1) % nbins
    cy = (np.arange(H) * (Hc / H)).astype(np.int32)
    cx = (np.arange(W) * (Wc / W)).astype(np.int32)
    cid = (cy[:, None] * Wc + cx[None, :]).ravel()
    base = cid * nbins
    h0 = np.bincount(base + b0.ravel(), weights=(mag * (1.0 - f)).ravel(), minlength=Hc * Wc * nbins)
    h1 = np.bincount(base + b1.ravel(), weights=(mag * f).ravel(), minlength=Hc * Wc * nbins)
    return (h0 + h1).astype(np.float32).reshape(Hc, Wc, nbins)


def hog_cells(mag, ori, Hc, Wc, nbins, signed):
    period = 360.0 if signed else 180.0
    if _hist_nb is not None:
        return _hist_nb(mag, ori, Hc, Wc, nbins, period)
    return _hist_np(mag, ori, Hc, Wc, nbins, period)


def hog_from_grad(mag, ori, Hc, Wc, nbins=9, signed=False, norm="center", eps=0.02):
    """Feature map (Hc, Wc, C) from precomputed gradient magnitude/orientation."""
    hist = hog_cells(mag, ori, Hc, Wc, nbins, signed)
    en = hist.sum(axis=2)
    cell_e = (hist * hist).sum(axis=2) + en * en
    chans = []
    if norm == "center":
        S = cv2.boxFilter(cell_e, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        N = cv2.boxFilter(np.ones_like(cell_e), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        inv = 1.0 / np.sqrt(S / N + eps)
        chans.append(hist * inv[..., None])
        chans.append((en * inv * (1.0 / 3.0))[..., None])
    else:
        E = np.zeros((Hc + 1, Wc + 1), np.float32)
        E[1:, 1:] = cell_e
        B = np.zeros((Hc + 1, Wc + 1), np.float32)
        B[1:, 1:] = E[1:, 1:] + E[:-1, 1:] + E[1:, :-1] + E[:-1, :-1]
        for ox, oy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            Bs = B[ox:ox + Hc, oy:oy + Wc]
            inv = np.where(Bs > 0, 1.0 / np.sqrt(Bs + eps), 0.0).astype(np.float32)
            chans.append(np.minimum(hist * inv[..., None], 0.2))
            chans.append((en * inv * (1.0 / 3.0))[..., None])
    return np.concatenate(chans, axis=2).astype(np.float32)


def hog_map(img, Hc, Wc, nbins=9, signed=False, norm="center", eps=0.02, color=True):
    """img: uint8. Returns float32 (Hc, Wc, C) feature map with cells of size H/Hc x W/Wc px."""
    mag, ori = grad(img, color)
    return hog_from_grad(mag, ori, Hc, Wc, nbins, signed, norm, eps)


def pyramid_maps(img, cell, scales, nbins=9, signed=False, norm="center", color=True, fine=True, fnorm=None, fnbins=None, fsigned=False):
    """Returns list of (s, coarse_map, fine_map). The fine map (cell/2 px cells) refines the coarse grid exactly."""
    H, W = img.shape[:2]
    bases = {0: img}
    out = []
    for s in scales:
        j = max(0, int(np.floor(np.log2(s) + 0.5)))
        if j not in bases:
            b = bases[j - 1]
            bases[j] = cv2.resize(b, (max(4, b.shape[1] // 2), max(4, b.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        b = bases[j]
        t = s / (2 ** j)
        w = max(2, int(round(W * t)))
        h = max(2, int(round(H * t)))
        im = b if (w == b.shape[1] and h == b.shape[0]) else cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR if w > b.shape[1] else cv2.INTER_AREA)
        Hc = max(1, int(round(H * s / cell)))
        Wc = max(1, int(round(W * s / cell)))
        mag, ori = grad(im, color)
        fc = hog_from_grad(mag, ori, Hc, Wc, nbins, signed, norm)
        ff = hog_from_grad(mag, ori, 2 * Hc, 2 * Wc, fnbins or nbins, fsigned, fnorm or norm) if fine else None
        out.append((s, fc, ff))
    return out


def build_pyramid(img, cell, nbins, signed, norm, scales, color=True, color_ch=False):
    """Returns list of (s, featmap). The feature map at scale s has cells of cell/s original px."""
    H, W = img.shape[:2]
    bases = {0: img}
    out = []
    for s in scales:
        j = max(0, int(np.floor(np.log2(s) + 0.5)))
        if j not in bases:
            b = bases[j - 1]
            bases[j] = cv2.resize(b, (max(4, b.shape[1] // 2), max(4, b.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        b = bases[j]
        t = s / (2 ** j)
        w = max(2, int(round(W * t)))
        h = max(2, int(round(H * t)))
        im = b if (w == b.shape[1] and h == b.shape[0]) else cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR if w > b.shape[1] else cv2.INTER_AREA)
        Hc = max(1, int(round(H * s / cell)))
        Wc = max(1, int(round(W * s / cell)))
        f = hog_map(im, Hc, Wc, nbins, signed, norm, color=color, color_ch=color_ch)
        out.append((s, f))
    return out


def crop_resize(img, box, outW, outH):
    """box: (x0,y0,x1,y1) continuous 0-based. Returns uint8 crop of size outH x outW (box maps to the full crop)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    if x1 - x0 < 1.0:
        x1 = x0 + 1.0
    if y1 - y0 < 1.0:
        y1 = y0 + 1.0
    xa = int(np.floor(x0)); xb = int(np.ceil(x1))
    ya = int(np.floor(y0)); yb = int(np.ceil(y1))
    sx = (xb - xa) / outW
    if sx > 2.5:
        f = 2.5 / sx
        xa2 = max(0, int(np.floor(x0))); xb2 = min(W, int(np.ceil(x1)))
        ya2 = max(0, int(np.floor(y0))); yb2 = min(H, int(np.ceil(y1)))
        if xb2 - xa2 >= 2 and yb2 - ya2 >= 2:
            sub = cv2.resize(img[ya2:yb2, xa2:xb2], (max(2, int(round((xb2 - xa2) * f))), max(2, int(round((yb2 - ya2) * f)))), interpolation=cv2.INTER_AREA)
            x0 = (x0 - xa2) * f; x1 = (x1 - xa2) * f; y0 = (y0 - ya2) * f; y1 = (y1 - ya2) * f
            img = sub; H, W = sub.shape[:2]
            xa = int(np.floor(x0)); xb = int(np.ceil(x1))
            ya = int(np.floor(y0)); yb = int(np.ceil(y1))
    xa = max(0, xa); ya = max(0, ya); xb = min(W, xb); yb = min(H, yb)
    if xb - xa < 1:
        xa = max(0, min(W - 1, xa)); xb = min(W, xa + 1)
    if yb - ya < 1:
        ya = max(0, min(H - 1, ya)); yb = min(H, ya + 1)
    sub = img[ya:yb, xa:xb]
    sx = (xb - xa) / outW
    return cv2.resize(sub, (outW, outH), interpolation=cv2.INTER_AREA if sx > 1.3 else cv2.INTER_LINEAR)
