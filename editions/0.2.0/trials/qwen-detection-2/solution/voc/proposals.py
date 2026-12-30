"""Segmentation-based object proposals: graph grouping (selective-search style).
Pure discrete merging + histogram statistics; no learning, no gradients on parameters."""
import numpy as np, cv2
from seg import fh_segment
from numba import njit

NB_C = 25
NB_T = 8

@njit(fastmath=True, cache=False)
def _push(hs, hi, hj, hn, s, i, j):
    if hn >= hs.shape[0]:
        return hn
    k = hn; hn += 1
    while k > 0:
        p = (k - 1) // 2
        if hs[p] <= s: break
        hs[k] = hs[p]; hi[k] = hi[p]; hj[k] = hj[p]; k = p
    hs[k] = s; hi[k] = i; hj[k] = j
    return hn

@njit(fastmath=True, cache=False)
def _pop(hs, hi, hj, hn):
    s = hs[0]; i = hi[0]; j = hj[0]
    hn -= 1
    ls = hs[hn]; li = hi[hn]; lj = hj[hn]
    k = 0
    while True:
        c = 2 * k + 1
        if c >= hn: break
        if c + 1 < hn and hs[c + 1] < hs[c]: c += 1
        if hs[c] >= ls: break
        hs[k] = hs[c]; hi[k] = hi[c]; hj[k] = hj[c]; k = c
    if hn > 0:
        hs[k] = ls; hi[k] = li; hj[k] = lj
    return s, i, j, hn

@njit(fastmath=True, cache=False)
def _bbox(seg, n0, boxes):
    H, W = seg.shape
    for y in range(H):
        for x in range(W):
            l = seg[y, x]
            if x < boxes[l, 0]: boxes[l, 0] = x
            if y < boxes[l, 1]: boxes[l, 1] = y
            if x + 1 > boxes[l, 2]: boxes[l, 2] = x + 1
            if y + 1 > boxes[l, 3]: boxes[l, 3] = y + 1

@njit(fastmath=True, cache=False)
def _group(seg, n0, hc, ht, size, boxes, img_area, nmax):
    H, W = seg.shape
    adj = np.zeros((nmax, nmax), np.bool_)
    for y in range(H):
        for x in range(W - 1):
            a = seg[y, x]; b = seg[y, x + 1]
            if a != b:
                adj[a, b] = True; adj[b, a] = True
    for y in range(H - 1):
        for x in range(W):
            a = seg[y, x]; b = seg[y + 1, x]
            if a != b:
                adj[a, b] = True; adj[b, a] = True
    alive = np.zeros(nmax, np.bool_)
    alive[:n0] = True
    total = 0.0
    for i in range(n0): total += size[i]
    cap = 80 * n0 + 20000
    hs = np.empty(cap); hi = np.empty(cap, np.int64); hj = np.empty(cap, np.int64)
    hn = 0
    DC = hc.shape[1]; DT = ht.shape[1]
    for i in range(n0):
        for j in range(i + 1, nmax):
            if adj[i, j]:
                sc = 0.0
                for d in range(DC):
                    a = hc[i, d]; b = hc[j, d]; sc += a if a < b else b
                st = 0.0
                for d in range(DT):
                    a = ht[i, d]; b = ht[j, d]; st += a if a < b else b
                ss = 1.0 - (size[i] + size[j]) / total
                x1 = min(boxes[i, 0], boxes[j, 0]); y1 = min(boxes[i, 1], boxes[j, 1])
                x2 = max(boxes[i, 2], boxes[j, 2]); y2 = max(boxes[i, 3], boxes[j, 3])
                sf = 1.0 - ((x2 - x1) * (y2 - y1) - size[i] - size[j]) / img_area
                hn = _push(hs, hi, hj, hn, -(sc + st + ss + sf), i, j)
    out = np.empty((nmax, 4))
    nout = 0
    for i in range(n0):
        out[nout] = boxes[i]; nout += 1
    nxt = n0
    while hn > 0 and nxt < nmax:
        ns, i, j, hn = _pop(hs, hi, hj, hn)
        if not alive[i] or not alive[j] or not adj[i, j]:
            continue
        t = nxt; nxt += 1
        si = size[i]; sj = size[j]; st = si + sj
        for d in range(DC): hc[t, d] = (hc[i, d] * si + hc[j, d] * sj) / st
        for d in range(DT): ht[t, d] = (ht[i, d] * si + ht[j, d] * sj) / st
        size[t] = st
        boxes[t, 0] = min(boxes[i, 0], boxes[j, 0]); boxes[t, 1] = min(boxes[i, 1], boxes[j, 1])
        boxes[t, 2] = max(boxes[i, 2], boxes[j, 2]); boxes[t, 3] = max(boxes[i, 3], boxes[j, 3])
        alive[i] = False; alive[j] = False; alive[t] = True
        for k in range(nmax):
            if (adj[i, k] or adj[j, k]) and alive[k] and k != t:
                sc = 0.0
                for d in range(DC):
                    a = hc[t, d]; b = hc[k, d]; sc += a if a < b else b
                stt = 0.0
                for d in range(DT):
                    a = ht[t, d]; b = ht[k, d]; stt += a if a < b else b
                ss = 1.0 - (size[t] + size[k]) / total
                x1 = min(boxes[t, 0], boxes[k, 0]); y1 = min(boxes[t, 1], boxes[k, 1])
                x2 = max(boxes[t, 2], boxes[k, 2]); y2 = max(boxes[t, 3], boxes[k, 3])
                sf = 1.0 - ((x2 - x1) * (y2 - y1) - size[t] - size[k]) / img_area
                hn = _push(hs, hi, hj, hn, -(sc + stt + ss + sf), t, k)
                adj[t, k] = True; adj[k, t] = True
            adj[i, k] = False; adj[k, i] = False; adj[j, k] = False; adj[k, j] = False
        out[nout] = boxes[t]; nout += 1
    return out[:nout]

def _region_stats(seg, n, hsv, texbin):
    lab = seg.ravel()
    size = np.bincount(lab, minlength=n).astype(np.float64)
    hc = np.empty((n, 3 * NB_C)); ht = np.empty((n, 3 * NB_T))
    for c in range(3):
        q = np.clip((hsv[:, :, c].astype(np.int32) * NB_C) // 256, 0, NB_C - 1).ravel()
        hc[:, c * NB_C:(c + 1) * NB_C] = np.bincount(lab * NB_C + q, minlength=n * NB_C).reshape(n, NB_C)
        q = texbin[:, :, c].ravel()
        ht[:, c * NB_T:(c + 1) * NB_T] = np.bincount(lab * NB_T + q, minlength=n * NB_T).reshape(n, NB_T)
    hc /= np.maximum(size[:, None], 1); ht /= np.maximum(size[:, None], 1)
    boxes = np.empty((n, 4)); boxes[:, :2] = 1e9; boxes[:, 2:] = -1e9
    _bbox(seg, n, boxes)
    return hc, ht, size, boxes

def _texture_bins(img):
    g = img.astype(np.float32)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    ang = np.arctan2(gy, gx)
    b = np.floor((ang + np.pi) * (NB_T / (2 * np.pi))).astype(np.int32)
    return np.clip(b, 0, NB_T - 1)

def selective_search(img, cfgs=((60, 0.8, 20), (140, 0.8, 40)), max_boxes=2000, seg_max=320):
    H, W = img.shape[:2]
    s = seg_max / float(max(H, W))
    if s < 1.0:
        small = cv2.resize(img, (max(8, int(round(W * s))), max(8, int(round(H * s)))), interpolation=cv2.INTER_AREA)
    else:
        small = img; s = 1.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    tex = _texture_bins(small)
    out = []
    for (scale, sigma, ms) in cfgs:
        seg, n0 = fh_segment(small, scale=scale, sigma=sigma, min_size=ms)
        if n0 < 2: continue
        nmax = 2 * n0 + 2
        hc = np.zeros((nmax, 3 * NB_C)); ht = np.zeros((nmax, 3 * NB_T))
        size = np.zeros(nmax); boxes = np.zeros((nmax, 4))
        a, b, c, d = _region_stats(seg, n0, hsv, tex)
        hc[:n0] = a; ht[:n0] = b; size[:n0] = c; boxes[:n0] = d
        bx = _group(seg, n0, hc, ht, size, boxes, float(small.shape[0] * small.shape[1]), nmax)
        out.append(bx / s)
    if not out:
        return np.zeros((0, 4), np.float32)
    bx = np.concatenate(out, 0).astype(np.float32)
    bx[:, 0] = np.clip(bx[:, 0], 0, W); bx[:, 1] = np.clip(bx[:, 1], 0, H)
    bx[:, 2] = np.clip(bx[:, 2], 0, W); bx[:, 3] = np.clip(bx[:, 3], 0, H)
    bx = np.unique(bx, axis=0)
    keep = (bx[:, 2] - bx[:, 0] >= 4) & (bx[:, 3] - bx[:, 1] >= 4)
    bx = bx[keep]
    if len(bx) > max_boxes:
        rng = np.random.RandomState(0)
        sel = np.sort(rng.choice(len(bx), max_boxes, replace=False))
        bx = bx[sel]
    return bx
