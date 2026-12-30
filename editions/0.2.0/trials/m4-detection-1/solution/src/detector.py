"""Deformable HOG templates trained by EM (least-squares M-step, direct solves)."""
import os, math, glob, time, tempfile, zlib
import numpy as np
import cv2
from xml.etree import ElementTree as ET
from numba import njit
from scipy.linalg import blas
from hog import build_pyramid, flip_pyramid, FLIP_PERM, CELL, FEAT

CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
           "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
NC = len(CLASSES)
TMAX = 6
PART = 3
NPART = 8

CFG = dict(interval=10, s_top=1.0, ncomp=4, ar_step=1.35, area=25.0, ps=1, gamma=0.15, topT=6, nneg=40, nrand=20,
           lam=10.0, wpos=0.2, wcap=200.0, maxneg=20000, maxpos=8000, jitter=1, shift=0, thr=-0.6, maxdet=150, nms=0.5,
           bgfrac=1.0, passes=3, parts=0, reg_lam=50.0, batch=4096, mine_nms=0.3, ctx=1, ctx_trees=200)


# ---------------------------------------------------------------- kernels
@njit(cache=True, fastmath=True)
def score_windows(pyr, base, Hs, Ws, ks, rys, rxs, Wroot, Wparts, ay, ax, dcost, shift, ps):
    M = ks.shape[0]
    P = Wparts.shape[0]
    h = Wroot.shape[0]
    w = Wroot.shape[1]
    root = np.zeros(M, np.float32)
    part = np.zeros(M, np.float32)
    arg = np.zeros((M, P), np.int8)
    for m in range(M):
        k = ks[m]
        y = rys[m]
        x = rxs[m]
        b0 = base[k]
        Wk = Ws[k]
        s = 0.0
        for i in range(h):
            for j in range(w):
                idx = b0 + (y + i) * Wk + x + j
                for c in range(32):
                    s += pyr[idx, c] * Wroot[i, j, c]
        root[m] = s
        kp = k - shift
        b1 = base[kp]
        H2 = Hs[kp]
        W2 = Ws[kp]
        y0 = ps * y
        x0 = ps * x
        tot = 0.0
        for p in range(P):
            best = -1e30
            bi = 4
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    yy = y0 + ay[p] + dy
                    xx = x0 + ax[p] + dx
                    if yy < 0 or xx < 0 or yy + 3 > H2 or xx + 3 > W2:
                        continue
                    s2 = -dcost[p, dy + 1, dx + 1]
                    for i in range(3):
                        for j in range(3):
                            idx = b1 + (yy + i) * W2 + xx + j
                            for c in range(32):
                                s2 += pyr[idx, c] * Wparts[p, i, j, c]
                    if s2 > best:
                        best = s2
                        bi = (dy + 1) * 3 + dx + 1
            tot += best
            arg[m, p] = bi
        part[m] = tot
    return root, part, arg


@njit(cache=True)
def extract_windows(pyr, base, Hs, Ws, ks, rys, rxs, h, w, ay, ax, arg, shift, ps, out):
    M = ks.shape[0]
    P = ay.shape[0]
    for m in range(M):
        k = ks[m]
        y = rys[m]
        x = rxs[m]
        b0 = base[k]
        Wk = Ws[k]
        q = 0
        for i in range(h):
            for j in range(w):
                idx = b0 + (y + i) * Wk + x + j
                for c in range(32):
                    out[m, q] = pyr[idx, c]
                    q += 1
        kp = k - shift
        b1 = base[kp]
        W2 = Ws[kp]
        for p in range(P):
            dy = arg[m, p] // 3 - 1
            dx = arg[m, p] % 3 - 1
            yy = ps * y + ay[p] + dy
            xx = ps * x + ax[p] + dx
            for i in range(3):
                for j in range(3):
                    idx = b1 + (yy + i) * W2 + xx + j
                    for c in range(32):
                        out[m, q] = pyr[idx, c]
                        q += 1


@njit(cache=True)
def extract_ring(pyr, base, Hs, Ws, ks, rys, rxs, h, w, out):
    M = ks.shape[0]
    for m in range(M):
        k = ks[m]
        y = rys[m]
        x = rxs[m]
        b0 = base[k]
        Hk = Hs[k]
        Wk = Ws[k]
        q = 0
        for i in range(-1, h + 1):
            for j in range(-1, w + 1):
                yy = y + i
                xx = x + j
                if yy < 0 or xx < 0 or yy >= Hk or xx >= Wk:
                    for c in range(32):
                        out[m, q] = 0
                        q += 1
                else:
                    idx = b0 + yy * Wk + xx
                    for c in range(32):
                        out[m, q] = pyr[idx, c]
                        q += 1


@njit(cache=True)
def topk_levels(scores, hws, T):
    Hm, Wm, C = scores.shape
    out_y = np.zeros((C, T), np.int64)
    out_x = np.zeros((C, T), np.int64)
    out_s = np.full((C, T), -1e30, np.float32)
    for c in range(C):
        h = hws[c, 0]
        w = hws[c, 1]
        vh = Hm - (TMAX - h)
        vw = Wm - (TMAX - w)
        for y in range(vh):
            for x in range(vw):
                v = scores[y, x, c]
                if v > out_s[c, T - 1]:
                    p = T - 1
                    while p > 0 and out_s[c, p - 1] < v:
                        out_s[c, p] = out_s[c, p - 1]
                        out_y[c, p] = out_y[c, p - 1]
                        out_x[c, p] = out_x[c, p - 1]
                        p -= 1
                    out_s[c, p] = v
                    out_y[c, p] = y
                    out_x[c, p] = x
    return out_y, out_x, out_s


@njit(cache=True)
def nms_idx(boxes, thr):
    """greedy NMS on boxes sorted by decreasing score; returns True for boxes to keep"""
    n = boxes.shape[0]
    keep = np.ones(n, np.bool_)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(i + 1, n):
            if not keep[j]:
                continue
            w = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0]) + 1
            h = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1]) + 1
            if w > 0 and h > 0:
                inter = w * h
                a = (boxes[i, 2] - boxes[i, 0] + 1) * (boxes[i, 3] - boxes[i, 1] + 1)
                b = (boxes[j, 2] - boxes[j, 0] + 1) * (boxes[j, 3] - boxes[j, 1] + 1)
                if inter / (a + b - inter) > thr:
                    keep[j] = False
    return keep


# ---------------------------------------------------------------- data
def load_split(root):
    """returns {image_id: [(cls_idx, difficult, x1, y1, x2, y2), ...]}, sorted ids"""
    ann = {}
    for p in sorted(glob.glob(os.path.join(root, 'Annotations', '*.xml'))):
        objs = []
        for o in ET.parse(p).findall('object'):
            b = [int(o.findtext('bndbox/' + k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
            objs.append((CLASSES.index(o.findtext('name')), int(o.findtext('difficult')), b[0], b[1], b[2], b[3]))
        ann[os.path.splitext(os.path.basename(p))[0]] = objs
    return ann


def image_path(root, iid):
    return os.path.join(root, 'input', iid + '.jpg')


def open_store(comps, caps, tmpdir):
    store = []
    for ci, cp in enumerate(comps):
        st = {}
        for name, dt, shape in (('pos', np.uint8, (caps[ci, 0], cp['D'])), ('ring', np.uint8, (caps[ci, 0], cp['Dring'])),
                                ('info', np.float32, (caps[ci, 0], 9)), ('neg', np.uint8, (caps[ci, 1], cp['D'])),
                                ('ninfo', np.float32, (caps[ci, 1], 4))):
            st[name] = np.lib.format.open_memmap(os.path.join(tmpdir, 'c%d_%s.npy' % (ci, name)), mode='w+', dtype=dt, shape=shape)
        store.append(st)
    return store


def kmeans1d(x, k, iters=20):
    c = np.percentile(x, np.linspace(100.0 / (2 * k), 100 - 100.0 / (2 * k), k))
    for _ in range(iters):
        a = np.argmin(np.abs(x[:, None] - c[None]), axis=1)
        for j in range(k):
            if (a == j).any():
                c[j] = x[a == j].mean()
    return np.sort(c)


def make_components(ann, cfg, classes=None):
    comps = []
    for c in range(NC):
        if classes is not None and c not in classes:
            continue
        ars = np.array([math.log((o[4] - o[2] + 1.0) / (o[5] - o[3] + 1.0))
                        for objs in ann.values() for o in objs if o[0] == c and not o[1]])
        lo, hi = np.percentile(ars, [5, 95])
        k = int(np.ceil((hi - lo) / np.log(cfg['ar_step'])))
        k = int(min(max(k, 1), cfg['ncomp'], max(1, len(ars) // 80)))
        cen = kmeans1d(ars, k)
        for a in cen:
            ar = math.exp(a)
            h = int(min(max(round(math.sqrt(cfg['area'] / ar)), 3), TMAX))
            w = int(min(max(round(ar * h), 3), TMAX))
            comps.append(dict(cls=c, h=h, w=w, ar=math.log(w / h), npos=0))
    # assign boxes (nearest aspect-ratio component)
    assign = {}
    for iid, objs in ann.items():
        lst = []
        for o in objs:
            if o[1]:
                continue
            best = None
            bd = 1e9
            for ci, cp in enumerate(comps):
                if cp['cls'] != o[0]:
                    continue
                d = abs(math.log((o[4] - o[2] + 1.0) / (o[5] - o[3] + 1.0)) - cp['ar'])
                if d < bd:
                    bd = d
                    best = ci
            if best is not None:
                comps[best]['npos'] += 1
                lst.append((best, o[2:6]))
        assign[iid] = lst
    for cp in comps:
        cp['tol'] = cp.get('maxd', 1e9) + 1e-6
        h, w = cp['h'], cp['w']
        g = np.linspace(0, 2 * h - PART, 3).round().astype(np.int64)
        g = np.unique(g)
        if len(g) < 3:
            g = np.array([0, max(0, (2 * h - PART) // 2), 2 * h - PART])
        gx = np.linspace(0, 2 * w - PART, 3).round().astype(np.int64)
        gx = np.unique(gx)
        if len(gx) < 3:
            gx = np.array([0, max(0, (2 * w - PART) // 2), 2 * w - PART])
        # ps=1: anchors in root cells; ps=2: anchors in part-level cells (root grid doubled)
        if cfg['ps'] == 1:
            ry = np.linspace(0, h - PART, 3).round().astype(np.int64)
            rx = np.linspace(0, w - PART, 3).round().astype(np.int64)
        else:
            ry = g
            rx = gx
        ay, ax = [], []
        if cfg['parts']:
            for i in range(3):
                for j in range(3):
                    if i == 1 and j == 1:
                        continue
                    ay.append(ry[i])
                    ax.append(rx[j])
        cp['ay'] = np.array(ay, np.int64)
        cp['ax'] = np.array(ax, np.int64)
        dy, dx = np.mgrid[-1:2, -1:2]
        cp['dcost'] = np.tile((cfg['gamma'] * (dy ** 2 + dx ** 2)).astype(np.float32), (len(ay), 1, 1))
        cp['D'] = h * w * 32 + len(ay) * PART * PART * 32
        cp['Dring'] = (h + 2) * (w + 2) * 32
    return comps, assign


def init_weights(comps):
    for cp in comps:
        cp['Wroot'] = np.zeros((cp['h'], cp['w'], 32), np.float32)
        cp['Wparts'] = np.zeros((len(cp['ay']), PART, PART, 32), np.float32)
        cp['b'] = 0.0
        cp['Preg'] = None


def pad_matrix(comps):
    C = len(comps)
    Wpad = np.zeros((TMAX * TMAX * 32, C), np.float32)
    for ci, cp in enumerate(comps):
        t = np.zeros((TMAX, TMAX, 32), np.float32)
        t[:cp['h'], :cp['w']] = cp['Wroot']
        Wpad[:, ci] = t.ravel()
    return Wpad


# ---------------------------------------------------------------- geometry
def align_level(box, h, w, pyr, cfg):
    flat, base, Hs, Ws, S, PX, PY = pyr
    K = len(base)
    x1, y1, x2, y2 = box
    bw = x2 - x1 + 1.0
    bh = y2 - y1 + 1.0
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    s = CELL / math.sqrt(bw * bh / (h * w))
    k = int(round(cfg['interval'] * math.log2(cfg['s_top'] / s)))
    k = min(max(k, cfg['shift']), K - 1)
    while k > 0 and (Hs[k] < h or Ws[k] < w):
        k -= 1
    rx = int(round(cx * S[k] / CELL + PX[k] / CELL - w / 2.0))
    ry = int(round(cy * S[k] / CELL + PY[k] / CELL - h / 2.0))
    rx = min(max(rx, 0), int(Ws[k]) - w)
    ry = min(max(ry, 0), int(Hs[k]) - h)
    return k, ry, rx


def win_boxes(ks, rys, rxs, h, w, pyr):
    flat, base, Hs, Ws, S, PX, PY = pyr
    s = S[ks]
    x1 = (rxs * CELL - PX[ks]) / s + 1.0
    x2 = ((rxs + w) * CELL - PX[ks]) / s
    y1 = (rys * CELL - PY[ks]) / s + 1.0
    y2 = ((rys + h) * CELL - PY[ks]) / s
    return np.stack([x1, y1, x2, y2], axis=1)


def iou_max(boxes, gts):
    """boxes (M,4), gts (G,4) -> max IoU per box"""
    if len(gts) == 0:
        return np.zeros(len(boxes))
    out = np.zeros(len(boxes))
    for g in gts:
        w = np.minimum(boxes[:, 2], g[2]) - np.maximum(boxes[:, 0], g[0]) + 1
        h = np.minimum(boxes[:, 3], g[3]) - np.maximum(boxes[:, 1], g[1]) + 1
        inter = np.maximum(w, 0) * np.maximum(h, 0)
        a = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
        b = (g[2] - g[0] + 1) * (g[3] - g[1] + 1)
        out = np.maximum(out, inter / (a + b - inter))
    return out


def S_iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]) + 1
    h = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - w * h)


# ---------------------------------------------------------------- per image
def shortlist(pyr, comps, Wpad, cfg):
    flat, base, Hs, Ws, S, PX, PY = pyr
    K = len(base)
    C = len(comps)
    T = cfg['topT']
    hws = np.array([[c['h'], c['w']] for c in comps], np.int64)
    ks = np.zeros((C, K * T), np.int64)
    ys = np.zeros((C, K * T), np.int64)
    xs = np.zeros((C, K * T), np.int64)
    ss = np.zeros((C, K * T), np.float32)
    for k in range(K):
        H, W = int(Hs[k]), int(Ws[k])
        if H < TMAX or W < TMAX or k < cfg['shift']:
            ss[:, k * T:(k + 1) * T] = -1e30
            continue
        lvl = flat[base[k]:base[k] + H * W].reshape(H, W, 32).astype(np.float32)
        st = (W * 32 * 4, 32 * 4, W * 32 * 4, 32 * 4, 4)
        v = np.lib.stride_tricks.as_strided(lvl, shape=(H - TMAX + 1, W - TMAX + 1, TMAX, TMAX, 32), strides=st)
        sc = np.dot(v.reshape(-1, TMAX * TMAX * 32), Wpad).reshape(H - TMAX + 1, W - TMAX + 1, C)
        oy, ox, os_ = topk_levels(sc, hws, T)
        ks[:, k * T:(k + 1) * T] = k
        ys[:, k * T:(k + 1) * T] = oy
        xs[:, k * T:(k + 1) * T] = ox
        ss[:, k * T:(k + 1) * T] = os_
    return ks, ys, xs, ss


def level_offset(cp, k):
    off = cp.get('off')
    if off is None:
        return 0.0
    return off[np.minimum(k, len(off) - 1)]


def detect_image(pyr, HW, comps, Wpad, cfg):
    K = len(pyr[1])
    ks, ys, xs, ss = shortlist(pyr, comps, Wpad, cfg)
    flat, base, Hs, Ws, S, PX, PY = pyr
    Himg, Wimg = HW
    dets = [[] for _ in range(NC)]
    for ci, cp in enumerate(comps):
        valid = ss[ci] > -1e29
        k = ks[ci][valid]
        y = ys[ci][valid]
        x = xs[ci][valid]
        if len(k) == 0:
            continue
        root, part, arg = score_windows(flat, base, Hs, Ws, k, y, x, cp['Wroot'], cp['Wparts'], cp['ay'], cp['ax'],
                                        cp['dcost'], cfg['shift'], cfg['ps'])
        sc = root + part + cp['b'] - level_offset(cp, k)
        keep = sc > cfg['thr']
        if not keep.any():
            continue
        k, y, x, sc = k[keep], y[keep], x[keep], sc[keep]
        bx = win_boxes(k, y, x, cp['h'], cp['w'], pyr)
        if cp.get('Preg') is not None:
            ring = np.empty((len(k), cp['Dring']), np.uint8)
            extract_ring(flat, base, Hs, Ws, k, y, x, cp['h'], cp['w'], ring)
            t = ring.astype(np.float32) @ cp['Preg']
            ww = bx[:, 2] - bx[:, 0] + 1
            wh = bx[:, 3] - bx[:, 1] + 1
            bx = np.stack([bx[:, 0] + t[:, 0] * ww, bx[:, 1] + t[:, 1] * wh,
                           bx[:, 2] + t[:, 2] * ww, bx[:, 3] + t[:, 3] * wh], axis=1)
        bx[:, 0] = np.clip(bx[:, 0], 1, Wimg)
        bx[:, 2] = np.clip(bx[:, 2], 1, Wimg)
        bx[:, 1] = np.clip(bx[:, 1], 1, Himg)
        bx[:, 3] = np.clip(bx[:, 3], 1, Himg)
        ok = (bx[:, 2] > bx[:, 0]) & (bx[:, 3] > bx[:, 1])
        dets[cp['cls']].append(np.concatenate([sc[ok, None], bx[ok]], axis=1))
    out = {}
    for c in range(NC):
        if not dets[c]:
            continue
        d = np.concatenate(dets[c])
        d = d[np.argsort(-d[:, 0], kind='stable')]
        d = d[nms_idx(d[:, 1:], cfg['nms'])]
        out[c] = d[:cfg['maxdet']]
    return out


G = {}


def worker_init():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def process_chunk(task):
    ids, offs, mode = task
    cfg = G['cfg']
    comps = G['comps']
    res = []
    rng = np.random.default_rng(zlib.crc32(ids[0].encode()) % (2 ** 31))
    for iid in ids:
        img = cv2.imread(G['paths'][iid])
        if img is None:
            continue
        pyr = build_pyramid(img, cfg['interval'], cfg['s_top'])
        if mode == 'test':
            dets = detect_image(pyr, img.shape[:2], comps, G['Wpad'], cfg)
            res.append((iid, dets, img.shape[:2]))
            ann = G['ann'].get(iid)
            if ann:
                flat, base, Hs, Ws, S, PX, PY = pyr
                ks, ys, xs, ss = shortlist(pyr, comps, G['Wpad'], cfg)
                for o in ann:
                    if o[1]:
                        continue
                    for ci, cp in enumerate(comps):
                        if cp['cls'] != o[0]:
                            continue
                        k0, ry0, rx0 = align_level(o[2:6], cp['h'], cp['w'], pyr, cfg)
                        kk = np.array([k0]); yy = np.array([ry0]); xx = np.array([rx0])
                        r_, p_, _ = score_windows(flat, base, Hs, Ws, kk, yy, xx, cp['Wroot'], cp['Wparts'], cp['ay'],
                                                  cp['ax'], cp['dcost'], cfg['shift'], cfg['ps'])
                        sc = float(r_[0] + p_[0] + cp['b'])
                        insl = bool(((ks[ci] == k0) & (np.abs(ys[ci] - ry0) <= 1) & (np.abs(xs[ci] - rx0) <= 1)).any())
                        best = max([S_iou(d[1:], o[2:6]) for d in dets.get(o[0], [])] + [0.0])
                        res.append((None, (o[0], sc, insl, best)))
            continue
        flat, base, Hs, Ws, S, PX, PY = pyr
        K = len(base)
        ann = G['ann'][iid]
        by_cls = {}
        all_cls = {}
        for o in ann:
            all_cls.setdefault(o[0], []).append(o[2:6])
            if not o[1]:
                by_cls.setdefault(o[0], []).append(o[2:6])
        flatf = None
        if mode == 'mine' and by_cls:
            flatf = flip_pyramid(flat, base, Hs, Ws)
        sl = shortlist(pyr, comps, G['Wpad'], cfg) if mode == 'mine' else None
        if sl is not None:
            csum = np.zeros((len(comps), K))
            ccnt = np.zeros((len(comps), K))
            T = cfg['topT']
            v = sl[3][:, ::T]
            m = v > -1e29
            csum[:, :v.shape[1]] = np.where(m, v, 0)
            ccnt[:, :v.shape[1]] = m
            res.append(('cal', csum, ccnt))
            res.append((iid, detect_image(pyr, img.shape[:2], comps, G['Wpad'], cfg), img.shape[:2]))
        Wimg = img.shape[1]
        cnt = np.zeros((len(comps), 2), np.int64)
        for ci, cp in enumerate(comps):
            c = cp['cls']
            st = G['store'][ci]
            po, no = offs[ci]
            boxes = [b for ci2, b in G['assign'].get(iid, []) if ci2 == ci]
            if boxes:
                if flatf is None:
                    flatf = flip_pyramid(flat, base, Hs, Ws)
                for bx in boxes:
                    for flip in (0, 1):
                        bb = (Wimg + 1 - bx[2], bx[1], Wimg + 1 - bx[0], bx[3]) if flip else bx
                        src = flatf if flip else flat
                        k0, ry0, rx0 = align_level(bb, cp['h'], cp['w'], pyr, cfg)
                        cand_k, cand_y, cand_x = [], [], []
                        center = 0
                        for k in (k0 - 1, k0, k0 + 1):
                            if k < 0 or k >= K or Hs[k] < cp['h'] or Ws[k] < cp['w']:
                                continue
                            for dy in (-1, 0, 1):
                                for dx in (-1, 0, 1):
                                    yy = ry0 + dy
                                    xx = rx0 + dx
                                    if yy < 0 or xx < 0 or yy > Hs[k] - cp['h'] or xx > Ws[k] - cp['w']:
                                        continue
                                    if k == k0 and dy == 0 and dx == 0:
                                        center = len(cand_k)
                                    cand_k.append(k)
                                    cand_y.append(yy)
                                    cand_x.append(xx)
                        cand_k = np.array(cand_k, np.int64)
                        cand_y = np.array(cand_y, np.int64)
                        cand_x = np.array(cand_x, np.int64)
                        if mode == 'mine':
                            r_, p_, a_ = score_windows(src, base, Hs, Ws, cand_k, cand_y, cand_x, cp['Wroot'],
                                                       cp['Wparts'], cp['ay'], cp['ax'], cp['dcost'], cfg['shift'], cfg['ps'])
                            arg = a_
                        else:
                            arg = np.full((len(cand_k), len(cp['ay'])), 4, np.int8)
                        if cfg['jitter'] == 1:
                            j = int(np.argmax(r_ + p_)) if mode == 'mine' else center
                            cand_k, cand_y, cand_x, arg = cand_k[j:j + 1], cand_y[j:j + 1], cand_x[j:j + 1], arg[j:j + 1]
                        q = po + cnt[ci, 0]
                        m = min(len(cand_k), st['pos'].shape[0] - q)
                        if m <= 0:
                            continue
                        extract_windows(src, base, Hs, Ws, cand_k[:m], cand_y[:m], cand_x[:m], cp['h'], cp['w'], cp['ay'],
                                        cp['ax'], arg[:m], cfg['shift'], cfg['ps'], st['pos'][q:q + m])
                        extract_ring(src, base, Hs, Ws, cand_k[:m], cand_y[:m], cand_x[:m], cp['h'], cp['w'],
                                     st['ring'][q:q + m])
                        wb = win_boxes(cand_k[:m], cand_y[:m], cand_x[:m], cp['h'], cp['w'], pyr)
                        st['info'][q:q + m] = np.concatenate([wb, np.tile(np.array(bb, np.float32), (m, 1)),
                                                             np.full((m, 1), flip, np.float32)], axis=1)
                        cnt[ci, 0] += m
            if iid not in G['bgset'][c]:
                continue
            if mode == 'init':
                n = cfg['nrand']
                k = rng.integers(cfg['shift'], K, n)
                ok = (Hs[k] >= cp['h']) & (Ws[k] >= cp['w'])
                k = k[ok]
                if len(k) == 0:
                    continue
                y = (rng.random(len(k)) * (Hs[k] - cp['h'] + 1)).astype(np.int64)
                x = (rng.random(len(k)) * (Ws[k] - cp['w'] + 1)).astype(np.int64)
                sc = np.zeros(len(k), np.float32)
                gts = all_cls.get(c, [])
                if gts:
                    good = iou_max(win_boxes(k, y, x, cp['h'], cp['w'], pyr), gts) < 0.2
                    k, y, x = k[good], y[good], x[good]
                    if len(k) == 0:
                        continue
            else:
                ks_, ys_, xs_, ss_ = sl
                valid = ss_[ci] > -1e29
                k = ks_[ci][valid]
                y = ys_[ci][valid]
                x = xs_[ci][valid]
                if len(k) == 0:
                    continue
                r_, p_, a_ = score_windows(flat, base, Hs, Ws, k, y, x, cp['Wroot'], cp['Wparts'], cp['ay'], cp['ax'],
                                           cp['dcost'], cfg['shift'], cfg['ps'])
                sc = r_ + p_ + cp['b'] - level_offset(cp, k)
                order = np.argsort(-sc)
                k, y, x, sc = k[order], y[order], x[order], sc[order]
                keepn = nms_idx(win_boxes(k, y, x, cp['h'], cp['w'], pyr), cfg['mine_nms'])
                k, y, x, sc = k[keepn], y[keepn], x[keepn], sc[keepn]
                gts = all_cls.get(c, [])
                if gts:
                    ov = iou_max(win_boxes(k, y, x, cp['h'], cp['w'], pyr), gts)
                    good = ov < 0.2
                    k, y, x, sc = k[good], y[good], x[good], sc[good]
                n = min(cfg['nneg'], len(k))
                if n == 0:
                    continue
                k, y, x, sc = k[:n], y[:n], x[:n], sc[:n]
            q = no + cnt[ci, 1]
            m = min(len(k), st['neg'].shape[0] - q)
            if m <= 0:
                continue
            arg = np.full((m, len(cp['ay'])), 4, np.int8)
            extract_windows(flat, base, Hs, Ws, k[:m], y[:m], x[:m], cp['h'], cp['w'], cp['ay'], cp['ax'], arg,
                            cfg['shift'], cfg['ps'], st['neg'][q:q + m])
            st['ninfo'][q:q + m] = np.stack([k[:m], y[:m], x[:m], sc[:m]], axis=1)
            cnt[ci, 1] += m
    return res


# ---------------------------------------------------------------- fitting
def fit_component(ci, comps, store, counts, cfg):
    cp = comps[ci]
    st = store[ci]
    npos, nneg = int(counts[ci, 0]), int(counts[ci, 1])
    D = cp['D']
    A = np.zeros((D + 1, D + 1), np.float64)
    bv = np.zeros(D + 1, np.float64)
    if nneg > cfg['maxneg']:
        sc = np.asarray(st['ninfo'][:nneg, 3])
        nneg = cfg['maxneg']
        sel = np.sort(np.argsort(-sc)[:nneg])
        neg = st['neg'][:len(sc)][sel]
    else:
        neg = st['neg'][:nneg]
    wpos = min(cfg['wcap'], cfg['wpos'] * nneg / max(npos, 1))
    if npos > cfg['maxpos']:
        wpos *= npos / cfg['maxpos']
        sel = np.random.default_rng(1).choice(npos, cfg['maxpos'], replace=False)
        sel.sort()
        pos = st['pos'][:npos][sel]
        npos = cfg['maxpos']
    else:
        pos = st['pos'][:npos]
    BS = cfg['batch']
    for arr, n, y, wgt in ((pos, npos, 1.0, wpos), (neg, nneg, -1.0, 1.0)):
        for i in range(0, n, BS):
            m = min(BS, n - i)
            X = np.empty((m, D + 1), np.float32)
            X[:, :D] = arr[i:i + m]
            X[:, :D] *= 0.001
            X[:, D] = 1.0
            Au = blas.ssyrk(wgt, X, trans=1, lower=0)
            A += np.triu(Au)
            bv += wgt * y * X.sum(axis=0, dtype=np.float64)
    A = A + np.triu(A, 1).T
    A[np.diag_indices(D)] += cfg['lam']
    w = np.linalg.solve(A, bv)
    h, w_ = cp['h'], cp['w']
    # scoring kernels multiply raw uint8 features: scale weights by 1/QSCALE
    cp['Wroot'] = (0.001 * w[:h * w_ * 32]).reshape(h, w_, 32).astype(np.float32)
    cp['Wparts'] = (0.001 * w[h * w_ * 32:D]).reshape(len(cp['ay']), PART, PART, 32).astype(np.float32)
    cp['b'] = float(w[D])
    Xp = pos[:min(npos, 2000)].astype(np.float32) * 0.001
    Xn = neg[:min(nneg, 2000)].astype(np.float32) * 0.001
    cp['dbg'] = (float((Xp @ w[:D]).mean() + w[D]), float((Xn @ w[:D]).mean() + w[D]), float(np.abs(w[:D]).mean()))
    return npos, nneg


def fit_regressor(ci, comps, store, counts, cfg):
    cp = comps[ci]
    st = store[ci]
    n = int(counts[ci, 0])
    if n < 20:
        cp['Preg'] = None
        return
    ring = st['ring'][:n]
    info = st['info'][:n]
    h, w = cp['h'], cp['w']
    X = ring.astype(np.float32) * 0.001
    fl = info[:, 8] > 0.5
    if fl.any():
        Xf = X[fl].reshape(-1, h + 2, w + 2, 32)[:, :, ::-1][:, :, :, FLIP_PERM].reshape(-1, cp['Dring'])
        X[fl] = Xf
    ww = info[:, 2] - info[:, 0] + 1
    wh = info[:, 3] - info[:, 1] + 1
    T = np.stack([(info[:, 4] - info[:, 0]) / ww, (info[:, 5] - info[:, 1]) / wh,
                  (info[:, 6] - info[:, 2]) / ww, (info[:, 7] - info[:, 3]) / wh], axis=1)
    T[fl] = T[fl][:, [2, 1, 0, 3]]
    A = (X.T @ X).astype(np.float64)
    A[np.diag_indices(A.shape[0])] += cfg['reg_lam']
    B = (X.T @ T).astype(np.float64)
    cp['Preg'] = (0.001 * np.linalg.solve(A, B)).astype(np.float32)


def run_pass(pool, ids, mode, comps, store, caps, cfg, chunk=12):
    """returns per-component counts (npos, nneg)"""
    chunks = [ids[i:i + chunk] for i in range(0, len(ids), chunk)]
    tasks = []
    poff = np.zeros(len(comps), np.int64)
    noff = np.zeros(len(comps), np.int64)
    for ch in chunks:
        offs = []
        for ci, cp in enumerate(comps):
            offs.append((int(poff[ci]), int(noff[ci])))
            if mode != 'test':
                npos = sum(1 for iid in ch for ci2, b in G['assign'].get(iid, []) if ci2 == ci)
                poff[ci] += 2 * cfg['jitter'] * npos
                noff[ci] += (cfg['nrand'] if mode == 'init' else cfg['nneg']) * sum(1 for iid in ch if iid in G['bgset'][cp['cls']])
        tasks.append((ch, offs, mode))
    res = []
    for r in pool.imap_unordered(process_chunk, tasks):
        res.extend(r)
    return res, np.stack([poff, noff], axis=1)


# ---------------------------------------------------------------- context rescoring
def ctx_feats(dets_by_img, gold=None):
    """dets_by_img: list of (iid, {cls: (n,5) array [score,x1,y1,x2,y2]}, (H, W)).
    gold: {iid: {cls: [(x1,y1,x2,y2,difficult), ...]}} for labels.
    Returns X, y (y None if no gold), refs [(iid, cls, start, end)]."""
    Xs, ys, refs = [], [], []
    q = 0
    for iid, dets, (H, W) in dets_by_img:
        top1 = np.full(NC, -2.0, np.float32)
        for c, d in dets.items():
            if len(d):
                top1[c] = d[0, 0]
        for c, d in dets.items():
            if not len(d):
                continue
            sc = d[:, 0].astype(np.float32)
            bx = d[:, 1:].astype(np.float64)
            area = (bx[:, 2] - bx[:, 0] + 1) * (bx[:, 3] - bx[:, 1] + 1)
            w = np.minimum(bx[:, None, 2], bx[None, :, 2]) - np.maximum(bx[:, None, 0], bx[None, :, 0]) + 1
            h = np.minimum(bx[:, None, 3], bx[None, :, 3]) - np.maximum(bx[:, None, 1], bx[None, :, 1]) + 1
            inter = np.maximum(w, 0) * np.maximum(h, 0)
            iou = inter / (area[:, None] + area[None, :] - inter)
            oth = iou < 0.3
            f = np.empty((len(d), 7 + NC), np.float32)
            f[:, 0] = sc
            f[:, 1] = np.where(oth, sc[None, :], -2.0).max(1)
            f[:, 2] = (oth & (sc[None, :] > sc[:, None] - 0.3)).sum(1)
            f[:, 3] = (bx[:, 2] - bx[:, 0] + 1) / W
            f[:, 4] = (bx[:, 3] - bx[:, 1] + 1) / H
            f[:, 5] = (bx[:, 1] + bx[:, 3]) / 2 / H
            f[:, 6] = (bx[:, 0] + bx[:, 2]) / 2 / W
            f[:, 7:] = top1[None, :]
            Xs.append(f)
            refs.append((iid, c, q, q + len(d)))
            q += len(d)
            if gold is not None:
                g = gold.get(iid, {}).get(c, [])
                n = len(d)
                if g:
                    gb = np.array([b[:4] for b in g], np.float64)
                    gd = np.array([b[4] for b in g], bool)
                    a2 = (gb[:, 2] - gb[:, 0] + 1) * (gb[:, 3] - gb[:, 1] + 1)
                    w2 = np.minimum(bx[:, None, 2], gb[None, :, 2]) - np.maximum(bx[:, None, 0], gb[None, :, 0]) + 1
                    h2 = np.minimum(bx[:, None, 3], gb[None, :, 3]) - np.maximum(bx[:, None, 1], gb[None, :, 1]) + 1
                    inter2 = np.maximum(w2, 0) * np.maximum(h2, 0)
                    iou2 = inter2 / (area[:, None] + a2[None, :] - inter2)
                    ov = iou2.max(1)
                    diff = (iou2[:, gd] >= 0.3).any(1) if gd.any() else np.zeros(n, bool)
                else:
                    ov = np.zeros(n)
                    diff = np.zeros(n, bool)
                ys.append(np.where(ov >= 0.5, 1, np.where(diff | (ov >= 0.3), -1, 0)))
    return np.concatenate(Xs), (np.concatenate(ys) if gold is not None else None), refs
