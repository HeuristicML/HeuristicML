"""Region features via integral images: HOG pyramid + colour histograms + (optional) SIFT BoW.
All transforms are fixed signal processing / empirical counts; vocabulary via Lloyd k-means."""
import numpy as np, cv2

EPS = 1e-6

def _integral(v):
    H, W, C = v.shape
    I = np.zeros((H + 1, W + 1, C), np.float32)
    np.cumsum(np.cumsum(v, axis=0, dtype=np.float32), axis=1, dtype=np.float32, out=I[1:, 1:])
    return I

def hog_cell_maps(img, cell=6, nb_u=9, nb_s=18, native_norm=True):
    g = img.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag2 = gx * gx + gy * gy
    ch = np.argmax(mag2, axis=2)
    H, W = ch.shape
    yy, xx = np.mgrid[0:H, 0:W]
    flat = (yy * W + xx) * 3 + ch
    gx = gx.reshape(-1)[flat].ravel(); gy = gy.reshape(-1)[flat].ravel()
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx) * (180.0 / np.pi)
    au = np.mod(ang, 180.0)
    asg = np.mod(ang, 360.0)
    C = nb_u + nb_s
    npix = H * W
    acc = np.zeros(npix * C, np.float32)
    for (a, nb, off) in ((au, nb_u, 0), (asg, nb_s, nb_u)):
        bw = 180.0 / nb
        v = a / bw - 0.5
        i0 = np.floor(v).astype(np.int64)
        f = (v - i0).astype(np.float32)
        b0 = np.mod(i0, nb) + off; b1 = np.mod(i0 + 1, nb) + off
        base = np.arange(npix, dtype=np.int64) * C
        acc += np.bincount(base + b0, weights=mag * (1 - f), minlength=npix * C).astype(np.float32)
        acc += np.bincount(base + b1, weights=mag * f, minlength=npix * C).astype(np.float32)
    pix = acc.reshape(H, W, C)
    Hc = max(1, H // cell); Wc = max(1, W // cell)
    cells = cv2.resize(pix[:Hc * cell, :Wc * cell], (Wc, Hc), interpolation=cv2.INTER_AREA) * (cell * cell)
    if native_norm:
        e = (cells * cells).sum(2)
        nb = cv2.boxFilter(e, -1, (3, 3), normalize=False, borderType=cv2.BORDER_REFLECT)
        cells /= np.sqrt(nb + 1e-4)[:, :, None]
        np.minimum(cells, 0.2, out=cells)
    return _integral(cells), cell

def color_cell_maps(img, cell=8, nh=8, ns=3, nv=3):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, W = hsv.shape[:2]
    Hc = max(1, H // cell); Wc = max(1, W // cell)
    hb = np.clip(hsv[:, :, 0].astype(np.int32) * nh // 180, 0, nh - 1)
    sb = np.clip(hsv[:, :, 1].astype(np.int32) * ns // 256, 0, ns - 1)
    vb = np.clip(hsv[:, :, 2].astype(np.int32) * nv // 256, 0, nv - 1)
    K = nh * ns * nv
    b = (hb * ns + sb) * nv + vb
    lab = (np.arange(H)[:, None] // cell * Wc + np.arange(W)[None, :] // cell)
    lab = np.clip(lab, 0, Hc * Wc - 1)
    h = np.bincount((lab * K + b).ravel(), minlength=Hc * Wc * K).reshape(Hc, Wc, K).astype(np.float32)
    return _integral(h), cell, K

def pool(I, cell, boxes, g, norm='l2cell', power=1.0):
    """I integral (Hc+1,Wc+1,C); boxes pixel coords; returns (P, g*g*C)."""
    Hc1, Wc1, C = I.shape
    If = I.reshape(-1, C)
    P = len(boxes)
    x0 = boxes[:, 0] / cell; x1 = boxes[:, 2] / cell
    y0 = boxes[:, 1] / cell; y1 = boxes[:, 3] / cell
    fr = np.arange(g, dtype=np.float32)[None, :] / g
    fr1 = np.arange(1, g + 1, dtype=np.float32)[None, :] / g
    ax = np.clip(np.floor(x0[:, None] + (x1 - x0)[:, None] * fr), 0, Wc1 - 2).astype(np.int64)
    bx = np.clip(np.ceil(x0[:, None] + (x1 - x0)[:, None] * fr1), 1, Wc1 - 1).astype(np.int64)
    ay = np.clip(np.floor(y0[:, None] + (y1 - y0)[:, None] * fr), 0, Hc1 - 2).astype(np.int64)
    by = np.clip(np.ceil(y0[:, None] + (y1 - y0)[:, None] * fr1), 1, Hc1 - 1).astype(np.int64)
    bx = np.maximum(bx, ax + 1); by = np.maximum(by, ay + 1)
    area = ((bx - ax)[:, None, :] * (by - ay)[:, :, None]).astype(np.float32)
    out = np.empty((P, g, g, C), np.float32)
    for i in range(g):
        r0 = ay[:, i] * Wc1; r1 = by[:, i] * Wc1
        for j in range(g):
            c0 = ax[:, j]; c1 = bx[:, j]
            v = If[r1 + c1] + If[r0 + c0] - If[r0 + c1] - If[r1 + c0]
            out[:, i, j] = v / area[:, i, j][:, None]
    out = out.reshape(P, g * g, C)
    if power != 1.0:
        np.maximum(out, 0, out=out); out **= power
    if norm == 'l2cell':
        n = np.sqrt((out * out).sum(2, keepdims=True)) + EPS
        out /= n
    elif norm == 'l2':
        v = out.reshape(P, -1)
        v /= (np.sqrt((v * v).sum(1, keepdims=True)) + EPS)
    elif norm == 'l1':
        v = out.reshape(P, -1)
        v /= (v.sum(1, keepdims=True) + EPS)
    return out.reshape(P, -1)

class Featurizer:
    def __init__(self, hog_grids=(6, 3, 1), col_grids=(2, 1), bow_k=0, bow_grids=(2, 1),
                 sift_step=6, sift_sizes=(4, 8), hog_cell=6, col_cell=8, geo=True):
        self.hog_grids = hog_grids; self.col_grids = col_grids
        self.bow_k = bow_k; self.bow_grids = bow_grids
        self.sift_step = sift_step; self.sift_sizes = sift_sizes
        self.hog_cell = hog_cell; self.col_cell = col_cell; self.geo = geo
        self.centers = None; self.pca = None; self.mean = None; self.scale = None
        self._sift = None

    def maps(self, img):
        hi, hc = hog_cell_maps(img, self.hog_cell)
        ci, cc, K = color_cell_maps(img, self.col_cell)
        m = {'hog': (hi, hc), 'col': (ci, cc), 'shape': img.shape[:2]}
        if self.bow_k > 0 and self.centers is not None:
            m['bow'] = self.bow_map(img)
        return m

    def dense_sift(self, img):
        if self._sift is None:
            self._sift = cv2.SIFT_create(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.01,
                                         edgeThreshold=20, sigma=1.6)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = g.shape
        st = self.sift_step
        ys, xs = np.mgrid[st // 2:H - st // 2:st, st // 2:W - st // 2:st]
        pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
        kps = []
        for s in self.sift_sizes:
            for (x, y) in pts:
                kps.append(cv2.KeyPoint(float(x), float(y), float(s), 0.0))
        if not kps:
            return np.zeros((0, 128), np.float32), np.zeros((0, 2), np.float32)
        kps, des = self._sift.compute(g, kps)
        if des is None:
            return np.zeros((0, 128), np.float32), np.zeros((0, 2), np.float32)
        pos = np.array([[k.pt[0], k.pt[1]] for k in kps], np.float32)
        return des, pos

    def bow_map(self, img):
        des, pos = self.dense_sift(img)
        H, W = img.shape[:2]
        st = self.sift_step
        Wg = max(1, W // st); Hg = max(1, H // st)
        K = self.bow_k
        acc = np.zeros((Hg + 1, Wg + 1, K), np.float32)
        if len(des):
            d = des
            if self.pca is not None:
                d = (d - self.pca[0]) @ self.pca[1]
            d = d / (np.sqrt((d * d).sum(1, keepdims=True)) + EPS)
            sim = d @ self.centers.T
            top = np.argpartition(-sim, 2, axis=1)[:, :3]
            w = np.take_along_axis(sim, top, 1)
            w = np.maximum(w, 0) ** 2
            w /= (w.sum(1, keepdims=True) + EPS)
            gx = np.clip((pos[:, 0] / st).astype(np.int64), 0, Wg - 1)
            gy = np.clip((pos[:, 1] / st).astype(np.int64), 0, Hg - 1)
            ci = gy * Wg + gx
            flat = acc.reshape(-1, K)
            for t in range(3):
                np.add.at(flat, (ci, top[:, t]), w[:, t])
        return _integral(acc), st

    def transform(self, img, boxes):
        m = self.maps(img)
        feats = []
        for g in self.hog_grids:
            feats.append(pool(m['hog'][0], m['hog'][1], boxes, g, 'l2cell'))
        for g in self.col_grids:
            f = pool(m['col'][0], m['col'][1], boxes, g, 'none')
            f = np.maximum(f, 0)
            f = np.sqrt(f)
            f /= (np.sqrt((f * f).sum(1, keepdims=True)) + EPS)
            feats.append(f)
        if 'bow' in m:
            for g in self.bow_grids:
                f = pool(m['bow'][0], m['bow'][1], boxes, g, 'none')
                f = np.maximum(f, 0); f = np.sqrt(f)
                f /= (np.sqrt((f * f).sum(1, keepdims=True)) + EPS)
                feats.append(f)
        if self.geo:
            H, W = m['shape']
            w = np.maximum(boxes[:, 2] - boxes[:, 0], 1); h = np.maximum(boxes[:, 3] - boxes[:, 1], 1)
            geo = np.stack([np.log(w / W), np.log(h / H), np.log(w / h),
                            (boxes[:, 0] + boxes[:, 2]) / (2 * W), (boxes[:, 1] + boxes[:, 3]) / (2 * H),
                            w * h / (W * H)], 1).astype(np.float32)
            feats.append(geo)
        return np.concatenate(feats, 1).astype(np.float32)

    def dim(self):
        d = sum(g * g for g in self.hog_grids) * 27
        d += sum(g * g for g in self.col_grids) * 72
        if self.bow_k > 0:
            d += sum(g * g for g in self.bow_grids) * self.bow_k
        if self.geo: d += 6
        return d
