import os, sys, time, glob
import numpy as np
import cv2
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from numba import njit
import scipy.linalg as sla

CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
           "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
CI = {c: i for i, c in enumerate(CLASSES)}
NC = 20
CELL = 8
FD = 31
SHAPES = [(4, 9), (5, 7), (6, 6), (7, 5), (9, 4)]
COS18 = np.cos(np.arange(18) * np.pi / 9).astype(np.float64)
SIN18 = np.sin(np.arange(18) * np.pi / 9).astype(np.float64)

CFG = dict(U=2.0, ipo=3, n_rand=4, n_hard=8, kpos=4, alpha=1.0, beta=1.0, lam=1e-2, nms=0.4,
           topT=300, K=50, mid_thr=0.3, knee=0.7, neg_thr=0.3, chunk=40, passes=1, flip=1, iters=4, m0_images=500, svm=1, svm_iters=3, calib=1, ncal=200)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, file=sys.stderr, flush=True)


@njit(cache=False)
def fhog_nb(img, cos_t, sin_t, cell):
    H = img.shape[0]
    W = img.shape[1]
    hc = H // cell
    wc = W // cell
    hist = np.zeros((hc + 2, wc + 2, 18), np.float32)
    for y in range(H):
        yp = y + 1
        if yp > H - 1:
            yp = H - 1
        ym = y - 1
        if ym < 0:
            ym = 0
        fy = (y + 0.5) / cell - 0.5
        y0 = int(np.floor(fy))
        wy1 = fy - y0
        wy0 = 1.0 - wy1
        for x in range(W):
            xp = x + 1
            if xp > W - 1:
                xp = W - 1
            xm = x - 1
            if xm < 0:
                xm = 0
            best = -1.0
            bdx = 0.0
            bdy = 0.0
            for c in range(3):
                dx = float(img[y, xp, c]) - float(img[y, xm, c])
                dy = float(img[yp, x, c]) - float(img[ym, x, c])
                v = dx * dx + dy * dy
                if v > best:
                    best = v
                    bdx = dx
                    bdy = dy
            if best <= 0.0:
                continue
            m = np.sqrt(best)
            bo = 0
            bv = -1e30
            for k in range(18):
                d = bdx * cos_t[k] + bdy * sin_t[k]
                if d > bv:
                    bv = d
                    bo = k
            fx = (x + 0.5) / cell - 0.5
            x0 = int(np.floor(fx))
            wx1 = fx - x0
            wx0 = 1.0 - wx1
            for a in range(2):
                ci = y0 + a + 1
                if ci < 0 or ci > hc + 1:
                    continue
                wa = wy0 if a == 0 else wy1
                for b in range(2):
                    cj = x0 + b + 1
                    if cj < 0 or cj > wc + 1:
                        continue
                    wb = wx0 if b == 0 else wx1
                    hist[ci, cj, bo] += m * wa * wb
    norm = np.zeros((hc + 2, wc + 2), np.float32)
    for i in range(hc):
        for j in range(wc):
            s = 0.0
            for k in range(9):
                v = hist[i + 1, j + 1, k] + hist[i + 1, j + 1, k + 9]
                s += v * v
            norm[i + 1, j + 1] = s
    F = np.zeros((hc, wc, 31), np.float32)
    eps = 1e-4
    ns = np.zeros(4, np.float64)
    ins = np.zeros(9, np.float64)
    for i in range(hc):
        for j in range(wc):
            pi = i + 1
            pj = j + 1
            ns[0] = 1.0 / np.sqrt(norm[pi, pj] + norm[pi, pj + 1] + norm[pi + 1, pj] + norm[pi + 1, pj + 1] + eps)
            ns[1] = 1.0 / np.sqrt(norm[pi, pj - 1] + norm[pi, pj] + norm[pi + 1, pj - 1] + norm[pi + 1, pj] + eps)
            ns[2] = 1.0 / np.sqrt(norm[pi - 1, pj] + norm[pi - 1, pj + 1] + norm[pi, pj] + norm[pi, pj + 1] + eps)
            ns[3] = 1.0 / np.sqrt(norm[pi - 1, pj - 1] + norm[pi - 1, pj] + norm[pi, pj - 1] + norm[pi, pj] + eps)
            for k in range(18):
                h = float(hist[pi, pj, k])
                s = 0.0
                for b in range(4):
                    v = h * ns[b]
                    s += min(v, 0.2)
                F[i, j, k] = 0.5 * s
            for k in range(9):
                ins[k] = float(hist[pi, pj, k] + hist[pi, pj, k + 9])
            for k in range(9):
                h = ins[k]
                s = 0.0
                for b in range(4):
                    v = h * ns[b]
                    s += min(v, 0.2)
                F[i, j, 18 + k] = 0.5 * s
            for b in range(4):
                s = 0.0
                for k in range(9):
                    v = ins[k] * ns[b]
                    s += min(v, 0.2)
                F[i, j, 27 + b] = 0.2357 * s
    return F


def pyramid(img, U, ipo):
    H, W = img.shape[:2]
    out = []
    k = 0
    while True:
        s = U * 2.0 ** (-k / ipo)
        h = int(round(H * s))
        w = int(round(W * s))
        if h // CELL < 4 or w // CELL < 4:
            break
        if w != W or h != H:
            interp = cv2.INTER_LINEAR if s >= 1.0 else cv2.INTER_AREA
            im = cv2.resize(img, (w, h), interpolation=interp)
        else:
            im = img
        F = fhog_nb(np.ascontiguousarray(im), COS18, SIN18, CELL)
        out.append((F, w / W, h / H))
        k += 1
    return out


# channel permutation realizing horizontal mirror of FHOG-31 features
PERM = np.zeros(31, np.int64)
for _k in range(18):
    PERM[_k] = (9 - _k) % 18
for _j in range(9):
    PERM[18 + _j] = 18 + (9 - _j) % 9
PERM[27:31] = [28, 27, 30, 29]


def mirror_levels(levels):
    return [(np.ascontiguousarray(F[:, ::-1, :][:, :, PERM]), sx, sy) for (F, sx, sy) in levels]


def windows(levels, Ht, Wt, flip=False):
    B, L, Y, X = [], [], [], []
    for li, (F, sx, sy) in enumerate(levels):
        hc, wc = F.shape[:2]
        Ny = hc - Ht + 1
        Nx = wc - Wt + 1
        if Ny <= 0 or Nx <= 0:
            continue
        ys = np.arange(Ny)
        xs = np.arange(Nx)
        if flip:
            # mirrored feature map: window at column xs covers original columns [wc-xs-Wt, wc-xs)
            x0 = (wc - xs - Wt) * CELL / sx
            x1 = (wc - xs) * CELL / sx
        else:
            x0 = xs * CELL / sx
            x1 = (xs + Wt) * CELL / sx
        y0 = ys * CELL / sy
        y1 = (ys + Ht) * CELL / sy
        X0 = np.broadcast_to(x0[None, :], (Ny, Nx)).ravel()
        X1 = np.broadcast_to(x1[None, :], (Ny, Nx)).ravel()
        Y0 = np.broadcast_to(y0[:, None], (Ny, Nx)).ravel()
        Y1 = np.broadcast_to(y1[:, None], (Ny, Nx)).ravel()
        B.append(np.stack([X0, Y0, X1, Y1], 1))
        L.append(np.full(Ny * Nx, li, np.int32))
        Y.append(np.repeat(ys, Nx).astype(np.int32))
        X.append(np.tile(xs, Ny).astype(np.int32))
    if not B:
        return np.zeros((0, 4)), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32)
    return np.concatenate(B), np.concatenate(L), np.concatenate(Y), np.concatenate(X)


def level_responses(levels, Ht, Wt, Wm):
    """Wm: (D+1, 20) weights, last row bias. Returns concatenated (M,20) in windows() order."""
    Wr = Wm[:-1].reshape(Ht, Wt, FD, NC)
    bias = Wm[-1].astype(np.float32)
    outs = []
    for (F, sx, sy) in levels:
        hc, wc = F.shape[:2]
        Ny = hc - Ht + 1
        Nx = wc - Wt + 1
        if Ny <= 0 or Nx <= 0:
            continue
        Fm = F.reshape(hc * wc, FD)
        R = np.zeros((Ny, Nx, NC), np.float32)
        for i in range(Ht):
            Wi = np.ascontiguousarray(Wr[i].transpose(1, 0, 2)).reshape(FD, Wt * NC).astype(np.float32)
            T = (Fm @ Wi).reshape(hc, wc, Wt, NC)
            for j in range(Wt):
                R += T[i:i + Ny, j:j + Nx, j, :]
        R += bias
        outs.append(R.reshape(-1, NC))
    if not outs:
        return np.zeros((0, NC), np.float32)
    return np.concatenate(outs)


def level_responses_list(levels, Ht, Wt, Wm):
    """Like level_responses but returns list of (level_index, R (Ny*Nx, NC))."""
    Wr = Wm[:-1].reshape(Ht, Wt, FD, NC)
    bias = Wm[-1].astype(np.float32)
    outs = []
    for li, (F, sx, sy) in enumerate(levels):
        hc, wc = F.shape[:2]
        Ny = hc - Ht + 1
        Nx = wc - Wt + 1
        if Ny <= 0 or Nx <= 0:
            continue
        Fm = F.reshape(hc * wc, FD)
        R = np.zeros((Ny, Nx, NC), np.float32)
        for i in range(Ht):
            Wi = np.ascontiguousarray(Wr[i].transpose(1, 0, 2)).reshape(FD, Wt * NC).astype(np.float32)
            T = (Fm @ Wi).reshape(hc, wc, Wt, NC)
            for j in range(Wt):
                R += T[i:i + Ny, j:j + Nx, j, :]
        R += bias
        outs.append((li, R.reshape(-1, NC)))
    return outs


def bg_worker(args):
    """Background score statistics per (shape, level, class) over windows with IoU<neg_thr to all GT."""
    items, models, cfg = args
    acc = {}
    for path, objs in items:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        levels = pyramid(img, cfg['U'], cfg['ipo'])
        gts = objs[:, 2:6]
        for si, (Ht, Wt) in enumerate(SHAPES):
            boxes, lev, yy, xx = windows(levels, Ht, Wt)
            if boxes.shape[0] == 0:
                continue
            io = iou_mat(boxes, gts).max(1)
            neg = io < cfg['neg_thr']
            outs = level_responses_list(levels, Ht, Wt, models[si])
            pos = 0
            for li, R in outs:
                n = R.shape[0]
                m = neg[pos:pos + n]
                pos += n
                if not m.any():
                    continue
                Rn = R[m].astype(np.float64)
                key = (si, li)
                if key not in acc:
                    acc[key] = [np.zeros(NC), np.zeros(NC), 0]
                acc[key][0] += Rn.sum(0)
                acc[key][1] += (Rn ** 2).sum(0)
                acc[key][2] += Rn.shape[0]
    return acc


def calib_from(accs):
    tot = {}
    for acc in accs:
        for k, (s1, s2, n) in acc.items():
            if k not in tot:
                tot[k] = [np.zeros(NC), np.zeros(NC), 0]
            tot[k][0] += s1
            tot[k][1] += s2
            tot[k][2] += n
    calib = {}
    for k, (s1, s2, n) in tot.items():
        if n < 50:
            continue
        mu = s1 / n
        var = np.maximum(s2 / n - mu ** 2, 1e-8)
        calib[k] = (mu.astype(np.float32), np.sqrt(var).astype(np.float32))
    return calib


def iou_mat(a, b):
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.clip(ix1 - ix0, 0, None)
    ih = np.clip(iy1 - iy0, 0, None)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def gather(levels, Ht, Wt, lev, yy, xx):
    n = lev.shape[0]
    out = np.empty((n, Ht * Wt * FD), np.float32)
    ar_h = np.arange(Ht)
    ar_w = np.arange(Wt)
    for li in np.unique(lev):
        m = np.nonzero(lev == li)[0]
        F = levels[li][0]
        ry = yy[m][:, None] + ar_h[None, :]
        rx = xx[m][:, None] + ar_w[None, :]
        P = F[ry[:, :, None], rx[:, None, :]]
        out[m] = P.reshape(m.size, -1)
    return out


def load_records(split_dir):
    recs = []
    for xml in sorted(glob.glob(os.path.join(split_dir, 'Annotations', '*.xml'))):
        stem = os.path.basename(xml)[:-4]
        root = ET.parse(xml).getroot()
        objs = []
        for o in root.findall('object'):
            name = o.findtext('name').strip()
            diff = int(o.findtext('difficult', '0'))
            b = o.find('bndbox')
            xmin, ymin, xmax, ymax = [float(b.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
            objs.append((CI[name], diff, xmin - 1, ymin - 1, xmax, ymax))
        recs.append((os.path.join(split_dir, 'input', stem + '.jpg'), np.array(objs, np.float64).reshape(-1, 6)))
    return recs


def graded(I, cfg):
    lo, hi = cfg['mid_thr'], cfg['knee']
    return 2.0 * np.clip((I - lo) / (hi - lo), 0.0, 1.0) - 1.0


def image_samples(levels, objs, models, rng, cfg, flip=False):
    """Per shape: (XP, TP, XR, XH): graded-target positives, random negatives, hard negatives (mined if models)."""
    out = []
    gts = objs[:, 2:6]
    cls = objs[:, 0].astype(np.int64)
    diff = objs[:, 1]
    lo = cfg['mid_thr']
    for si, (Ht, Wt) in enumerate(SHAPES):
        boxes, lev, yy, xx = windows(levels, Ht, Wt, flip)
        D = Ht * Wt * FD
        if boxes.shape[0] == 0:
            out.append(None)
            continue
        iou = iou_mat(boxes, gts)
        maxall = iou.max(1)
        Imax = np.zeros((boxes.shape[0], NC), np.float64)
        pos_sel = []
        for g in np.nonzero(diff == 0)[0]:
            c = cls[g]
            Imax[:, c] = np.maximum(Imax[:, c], iou[:, g])
            cand = np.nonzero(iou[:, g] >= lo)[0]
            if cand.size == 0:
                continue
            if cand.size > cfg['kpos']:
                cand = cand[np.argsort(-iou[cand, g])[:cfg['kpos']]]
            pos_sel.append(cand)
        if pos_sel:
            psel = np.unique(np.concatenate(pos_sel))
            TP = graded(Imax[psel], cfg).astype(np.float32)
            XP = gather(levels, Ht, Wt, lev[psel], yy[psel], xx[psel])
        else:
            psel = np.zeros(0, np.int64)
            TP = np.zeros((0, NC), np.float32)
            XP = np.zeros((0, D), np.float32)
        neg_elig = np.nonzero(maxall < cfg['neg_thr'])[0]
        hard_idx = np.zeros(0, np.int64)
        rand_idx = np.zeros(0, np.int64)
        if models is not None and not flip:
            R = level_responses(levels, Ht, Wt, models[si])
            smax = R[neg_elig].max(1)
            kh = min(cfg['n_hard'], neg_elig.size)
            if kh > 0:
                top = np.argpartition(-smax, kh - 1)[:kh] if kh < smax.size else np.arange(smax.size)
                hard_idx = neg_elig[top]
        rest = np.setdiff1d(neg_elig, hard_idx) if hard_idx.size else neg_elig
        kr = min(cfg['n_rand'], rest.size)
        if kr > 0:
            rand_idx = rng.choice(rest, size=kr, replace=False)
        if rand_idx.size:
            XR = gather(levels, Ht, Wt, lev[rand_idx], yy[rand_idx], xx[rand_idx])
        else:
            XR = np.zeros((0, D), np.float32)
        if hard_idx.size:
            XH = gather(levels, Ht, Wt, lev[hard_idx], yy[hard_idx], xx[hard_idx])
        else:
            XH = np.zeros((0, D), np.float32)
        out.append((XP, TP, XR, XH))
    return out


def image_samples_reg(levels, objs, cfg, flip=False):
    """Per shape: (X, T) for windows with IoU>=0.5 to their best non-difficult GT; T = (dx, dy, dw, dh)."""
    out = []
    nd = np.nonzero(objs[:, 1] == 0)[0]
    gts = objs[nd, 2:6]
    for si, (Ht, Wt) in enumerate(SHAPES):
        if nd.size == 0:
            out.append(None)
            continue
        boxes, lev, yy, xx = windows(levels, Ht, Wt, flip)
        if boxes.shape[0] == 0:
            out.append(None)
            continue
        iou = iou_mat(boxes, gts)
        best = iou.argmax(1)
        ov = iou.max(1)
        sel_all = []
        for g in range(nd.size):
            cand = np.nonzero((best == g) & (ov >= 0.5))[0]
            if cand.size > cfg.get('reg_per_obj', 8):
                cand = cand[np.argsort(-ov[cand])[:cfg.get('reg_per_obj', 8)]]
            sel_all.append(cand)
        sel = np.concatenate(sel_all) if sel_all else np.zeros(0, np.int64)
        D = Ht * Wt * FD
        if sel.size == 0:
            out.append((np.zeros((0, D), np.float32), np.zeros((0, 4), np.float32)))
            continue
        b = boxes[sel]
        g = gts[best[sel]]
        ww = b[:, 2] - b[:, 0]; wh = b[:, 3] - b[:, 1]
        wx = (b[:, 0] + b[:, 2]) / 2; wy = (b[:, 1] + b[:, 3]) / 2
        gw = g[:, 2] - g[:, 0]; gh = g[:, 3] - g[:, 1]
        gx = (g[:, 0] + g[:, 2]) / 2; gy = (g[:, 1] + g[:, 3]) / 2
        T = np.stack([(gx - wx) / ww, (gy - wy) / wh, np.log(gw / ww), np.log(gh / wh)], 1).astype(np.float32)
        X = gather(levels, Ht, Wt, lev[sel], yy[sel], xx[sel])
        out.append((X, T))
    return out


def collect_chunk(args):
    """Returns per shape float16 arrays: XP, TP (positives), XN, HN (negatives, hard flag)."""
    items, models, cfg, seed0 = args
    NS = len(SHAPES)
    out = [dict(XP=[], TP=[], XN=[], HN=[]) for _ in range(NS)]
    for k, (path, objs) in enumerate(items):
        rng = np.random.default_rng(seed0 + k)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        levels = pyramid(img, cfg['U'], cfg['ipo'])
        variants = [(levels, False)]
        if cfg.get('flip', 0):
            variants.append((mirror_levels(levels), True))
        for lv, fl in variants:
            samp = image_samples(lv, objs, models, rng, cfg, flip=fl)
            for si in range(NS):
                if samp[si] is None:
                    continue
                XP, TP, XR, XH = samp[si]
                out[si]['XP'].append(XP.astype(np.float16))
                out[si]['TP'].append(TP.astype(np.float16))
                out[si]['XN'].append(XR.astype(np.float16))
                out[si]['HN'].append(np.zeros(XR.shape[0], np.uint8))
                out[si]['XN'].append(XH.astype(np.float16))
                out[si]['HN'].append(np.ones(XH.shape[0], np.uint8))
    res = []
    for si in range(NS):
        d = dict(XP=np.concatenate(out[si]['XP']) if out[si]['XP'] else None)
        if d['XP'] is None:
            res.append(None)
            continue
        d['TP'] = np.concatenate(out[si]['TP'])
        d['XN'] = np.concatenate(out[si]['XN']) if out[si]['XN'] else np.zeros((0, d['XP'].shape[1]), np.float16)
        d['HN'] = np.concatenate(out[si]['HN']) if out[si]['HN'] else np.zeros(0, np.uint8)
        res.append(d)
    return res


def merge_pools(results):
    NS = len(SHAPES)
    acc = [dict(XP=[], TP=[], XN=[], HN=[]) for _ in range(NS)]
    for res in results:
        for si in range(NS):
            if res[si] is None:
                continue
            for k in acc[si]:
                acc[si][k].append(res[si][k])
    pools = []
    for si in range(NS):
        if not acc[si]['XP']:
            pools.append(None)
            continue
        pools.append(dict(XP=np.concatenate(acc[si]['XP']), TP=np.concatenate(acc[si]['TP']),
                          XN=np.concatenate(acc[si]['XN']), HN=np.concatenate(acc[si]['HN'])))
    return pools


def active_fit(pool, cfg, iters=4, hard_w=None, log_fn=None):
    """Least-squares on margin-violating active set (direct linear solves). Returns (D+1, NC) float32."""
    XP, TP, XN, HN = pool['XP'], pool['TP'], pool['XN'], pool['HN']
    nP, nN = XP.shape[0], XN.shape[0]
    D = XP.shape[1]
    X = np.concatenate([XP, XN]).astype(np.float32)
    X1 = np.hstack([X, np.ones((X.shape[0], 1), np.float32)])
    del X
    T = np.concatenate([TP.astype(np.float32), -np.ones((nN, NC), np.float32)])
    isP = np.zeros(X1.shape[0], bool)
    isP[:nP] = True
    isH = np.zeros(X1.shape[0], bool)
    isH[nP:] = HN.astype(bool)
    w = np.ones(X1.shape[0], np.float64)
    w[isP] = cfg['alpha']
    w[isH] = cfg['beta']
    active = np.ones(X1.shape[0], bool)
    W = None
    for it in range(iters):
        idx = np.nonzero(active)[0]
        XA = X1[idx]
        sw = np.sqrt(w[idx]).astype(np.float32)
        XAw = XA * sw[:, None]
        G = (XAw.T @ XAw).astype(np.float64)
        B = (XA.T @ (T[idx] * w[idx, None].astype(np.float32))).astype(np.float64)
        D1 = G.shape[0]
        lam = cfg['lam'] * np.trace(G) / D1
        A = G + lam * np.eye(D1)
        W = sla.solve(A, B, assume_a='pos').astype(np.float32)
        if it == iters - 1:
            break
        newact = np.zeros(X1.shape[0], bool)
        for s0 in range(0, X1.shape[0], 40000):
            S = X1[s0:s0 + 40000] @ W
            Tb = T[s0:s0 + 40000]
            viol = ((Tb > 0) & (S < 1.0)) | ((Tb <= 0) & (S > -1.0))
            newact[s0:s0 + 40000] = viol.any(1)
        newact |= isP
        if log_fn:
            log_fn('  iter %d active %d -> %d' % (it, active.sum(), newact.sum()))
        if np.array_equal(newact, active):
            break
        active = newact
    return W


def svm_fit(pool, cfg, log_fn=None):
    """Per-class squared-hinge (L2-SVM primal Newton / active set) with direct linear solves.
    Init from least squares on the whole pool."""
    XP, TP, XN, HN = pool['XP'], pool['TP'], pool['XN'], pool['HN']
    nP, nN = XP.shape[0], XN.shape[0]
    X = np.concatenate([XP, XN]).astype(np.float32)
    N = X.shape[0]
    X1 = np.hstack([X, np.ones((N, 1), np.float32)])
    del X
    D1 = X1.shape[1]
    Y = np.concatenate([np.where(TP.astype(np.float32) > 0, 1.0, -1.0).astype(np.float32),
                        -np.ones((nN, NC), np.float32)])
    isP = np.zeros(N, bool); isP[:nP] = True
    isH = np.zeros(N, bool); isH[nP:] = HN.astype(bool)
    a = np.ones(N, np.float64); a[isP] = cfg['alpha']; a[isH] = cfg['beta']
    W0 = active_fit(pool, dict(cfg, iters=1))
    S = X1 @ W0
    W = W0.copy()
    for it in range(cfg['svm_iters']):
        for c in range(NC):
            viol = (Y[:, c] * S[:, c] < 1.0) | isP & (Y[:, c] > 0)
            idx = np.nonzero(viol)[0]
            Xv = X1[idx]
            sa = np.sqrt(a[idx]).astype(np.float32)
            Xw = Xv * sa[:, None]
            G = (Xw.T @ Xw).astype(np.float64)
            b = (Xv.T @ (Y[idx, c] * a[idx].astype(np.float32))).astype(np.float64)
            lam = cfg['lam'] * np.trace(G) / D1
            G[np.diag_indices(D1)] += lam
            wc = sla.solve(G, b, assume_a='pos').astype(np.float32)
            W[:, c] = wc
            S[:, c] = X1 @ wc
        if log_fn:
            nv = [int(((Y[:, c] * S[:, c] < 1.0)).sum()) for c in range(0, NC, 10)]
            log_fn('  svm iter %d violators(sample classes) %s' % (it, nv))
    return W


def fit_models(pools, cfg):
    models = []
    for si in range(len(SHAPES)):
        if pools[si] is None:
            models.append(None)
            continue
        if cfg.get('svm', 0):
            models.append(svm_fit(pools[si], cfg, log_fn=log))
        else:
            models.append(active_fit(pools[si], cfg, iters=cfg['iters'], log_fn=log))
        pools[si] = None if False else pools[si]
    return models


def nms(boxes, scores, thr, K):
    if boxes.shape[0] == 0:
        return np.zeros(0, np.int64)
    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = np.maximum(x1 - x0, 0) * np.maximum(y1 - y0, 0)
    order = np.argsort(-scores)
    supp = np.zeros(order.size, bool)
    keep = []
    for ii in range(order.size):
        i = order[ii] if False else ii
        if supp[i]:
            continue
        keep.append(i)
        if len(keep) >= K:
            break
        rest = np.arange(ii + 1, order.size)
        rest = rest[~supp[rest]]
        if rest.size == 0:
            break
        r = order[rest]
        ix0 = np.maximum(x0[r], x0[i]); iy0 = np.maximum(y0[r], y0[i])
        ix1 = np.minimum(x1[r], x1[i]); iy1 = np.minimum(y1[r], y1[i])
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        ov = inter / (area[r] + area[i] - inter + 1e-9)
        supp[rest[ov > thr]] = True
    return np.array(keep, np.int64)


def detect_worker(args):
    path, models, cfg, calib = args[:4]
    regW = args[4] if len(args) > 4 else None
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    levels = pyramid(img, cfg['U'], cfg['ipo'])
    variants = [(levels, False)]
    if cfg.get('tta', 0):
        variants.append((mirror_levels(levels), True))
    S_list, B_list, META = [], [], []
    for si, (Ht, Wt) in enumerate(SHAPES):
        for vi, (lv, fl) in enumerate(variants):
            outs = level_responses_list(lv, Ht, Wt, models[si])
            if not outs:
                continue
            Bx, L, Y, X = windows(lv, Ht, Wt, fl)
            S_list.append(np.concatenate([R for _, R in outs]))
            B_list.append(Bx)
            META.append((si, vi, L, Y, X))
    res = {}
    if S_list:
        S = np.concatenate(S_list)
        B = np.concatenate(B_list)
        offsets = np.cumsum([0] + [b.shape[0] for b in B_list])[:-1]
        area = np.maximum(B[:, 2] - B[:, 0], 1.0) * np.maximum(B[:, 3] - B[:, 1], 1.0)
        adj = (cfg.get('area_b', 0.0) * np.log(area / 2500.0)).astype(np.float32)
        sels = {}
        for c in range(NC):
            s = S[:, c].astype(np.float64) + adj
            T = min(cfg['topT'], s.size)
            idx = np.argpartition(-s, T - 1)[:T]
            idx = idx[np.argsort(-s[idx])]
            keep = nms(B[idx], s[idx], cfg['nms'], cfg['K'])
            sel = idx[keep]
            sels[c] = (sel, s[sel])
        Bout = B.copy()
        if regW is not None and cfg.get('reg', 0):
            allsel = np.unique(np.concatenate([sels[c][0] for c in range(NC)]))
            bid = np.searchsorted(offsets, allsel, side='right') - 1
            refined = B[allsel].copy()
            for bi in np.unique(bid):
                m = bid == bi
                loc = allsel[m] - offsets[bi]
                si, vi, L, Y, X = META[bi]
                Ht, Wt = SHAPES[si]
                Fe = gather(variants[vi][0], Ht, Wt, L[loc], Y[loc], X[loc])
                X1 = np.hstack([Fe, np.ones((Fe.shape[0], 1), np.float32)])
                d = (X1 @ regW[si]).astype(np.float64)
                d[:, 0] = np.clip(d[:, 0], -0.5, 0.5)
                d[:, 1] = np.clip(d[:, 1], -0.5, 0.5)
                d[:, 2] = np.clip(d[:, 2], -0.4, 0.4)
                d[:, 3] = np.clip(d[:, 3], -0.4, 0.4)
                bb = B[allsel[m]].astype(np.float64)
                ww = bb[:, 2] - bb[:, 0]; wh = bb[:, 3] - bb[:, 1]
                wx = (bb[:, 0] + bb[:, 2]) / 2 + d[:, 0] * ww
                wy = (bb[:, 1] + bb[:, 3]) / 2 + d[:, 1] * wh
                ww2 = ww * np.exp(d[:, 2]); wh2 = wh * np.exp(d[:, 3])
                refined[m] = np.stack([wx - ww2 / 2, wy - wh2 / 2, wx + ww2 / 2, wy + wh2 / 2], 1)
            Bout[allsel] = refined
        Bout[:, [0, 2]] = np.clip(Bout[:, [0, 2]], 0, W)
        Bout[:, [1, 3]] = np.clip(Bout[:, [1, 3]], 0, H)
        for c in range(NC):
            sel, sc = sels[c]
            res[c] = np.column_stack([sc, Bout[sel]])
    else:
        for c in range(NC):
            res[c] = np.zeros((0, 5))
    stem = os.path.basename(path)[:-4]
    return stem, W, H, res


def cand_worker(args):
    """Raw candidate cache: per class top-T windows (no NMS) with shape and level ids."""
    path, models, cfg = args
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    levels = pyramid(img, cfg['U'], cfg['ipo'])
    S_list, B_list, SH_list, LV_list = [], [], [], []
    for si, (Ht, Wt) in enumerate(SHAPES):
        outs = level_responses_list(levels, Ht, Wt, models[si])
        if not outs:
            continue
        Bx = windows(levels, Ht, Wt)
        S_list.append(np.concatenate([R for _, R in outs]))
        LV_list.append(np.concatenate([np.full(R.shape[0], li, np.int32) for li, R in outs]))
        B_list.append(Bx[0])
        SH_list.append(np.full(S_list[-1].shape[0], si, np.int32))
    stem = os.path.basename(path)[:-4]
    res = {}
    if not S_list:
        return stem, W, H, res
    S = np.concatenate(S_list)
    B = np.concatenate(B_list)
    SH = np.concatenate(SH_list)
    LV = np.concatenate(LV_list)
    B[:, [0, 2]] = np.clip(B[:, [0, 2]], 0, W)
    B[:, [1, 3]] = np.clip(B[:, [1, 3]], 0, H)
    T = cfg.get('cand_T', 400)
    for c in range(NC):
        s = S[:, c].astype(np.float64)
        Tt = min(T, s.size)
        idx = np.argpartition(-s, Tt - 1)[:Tt]
        res[c] = np.column_stack([s[idx], B[idx], SH[idx], LV[idx]]).astype(np.float32)
    return stem, W, H, res


def write_outputs(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fh = {c: open(os.path.join(out_dir, 'comp3_det_test_%s.txt' % c), 'w') for c in CLASSES}
    for stem, W, H, res in results:
        for c in range(NC):
            arr = res[c]
            lines = []
            for r in arr:
                x0 = min(max(r[1] + 1, 1.0), float(W))
                y0 = min(max(r[2] + 1, 1.0), float(H))
                x1 = min(max(r[3], 1.0), float(W))
                y1 = min(max(r[4], 1.0), float(H))
                if x1 < x0:
                    x1 = x0
                if y1 < y0:
                    y1 = y0
                lines.append('%s %.7g %.2f %.2f %.2f %.2f\n' % (stem, r[0], x0, y0, x1, y1))
            fh[CLASSES[c]].write(''.join(lines))
    for f in fh.values():
        f.close()


def run_pool(pool_exec, recs, models, cfg, seed):
    chunks = [recs[i:i + cfg['chunk']] for i in range(0, len(recs), cfg['chunk'])]
    tasks = [(ch, models, cfg, seed + 7919 * i) for i, ch in enumerate(chunks)]
    results = list(pool_exec.imap_unordered(collect_chunk, tasks))
    return merge_pools(results)


def main():
    from threadpoolctl import threadpool_limits
    cfg = dict(CFG)
    fit_splits = os.environ.get('FIT_SPLITS', 'train,dev').split(',')
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = os.environ.get('OUT_DIR', '/output')
    ntrain = int(os.environ.get('NTRAIN', '0'))
    ntest = int(os.environ.get('NTEST', '0'))
    for kv in os.environ.get('CFG', '').split(';'):
        if '=' in kv:
            k, v = kv.split('=')
            cfg[k] = type(CFG[k])(float(v)) if not isinstance(CFG[k], str) else v
    log('cfg', cfg)
    recs = []
    for sp in fit_splits:
        recs += load_records(os.path.join('/data', sp))
    if ntrain:
        recs = recs[:ntrain]
    log('fit images', len(recs))
    fhog_nb(np.zeros((32, 32, 3), np.uint8), COS18, SIN18, CELL)
    pool_exec = Pool(4)
    t0 = time.time()
    # stage 0: initial model from a subset with random negatives only
    m0recs = recs[:min(cfg['m0_images'], len(recs))]
    pools = run_pool(pool_exec, m0recs, None, cfg, 1)
    log('stage0 pool', [int(p['XP'].shape[0]) if p else 0 for p in pools], 'neg', [int(p['XN'].shape[0]) if p else 0 for p in pools], 'time %.1f' % (time.time() - t0))
    with threadpool_limits(4):
        models = fit_models(pools, dict(cfg, iters=1))
    log('stage0 solved time %.1f' % (time.time() - t0))
    # stage 1: mine hard negatives with stage-0 model over all fit images
    pools = run_pool(pool_exec, recs, models, cfg, 99991)
    log('stage1 pool', [int(p['XP'].shape[0]) if p else 0 for p in pools], 'neg', [int(p['XN'].shape[0]) if p else 0 for p in pools], 'hard', [int(p['HN'].sum()) if p is not None else 0 for p in pools], 'time %.1f' % (time.time() - t0))
    with threadpool_limits(4):
        models = fit_models(pools, cfg)
    del pools
    log('final models solved time %.1f' % (time.time() - t0))
    test_paths = sorted(glob.glob(os.path.join(test_dir, '*.jpg')))
    if ntest:
        test_paths = test_paths[:ntest]
    log('test images', len(test_paths))
    calib = None
    if cfg.get('calib', 1):
        ncal = int(cfg.get('ncal', 200))
        calr = recs[:ncal]
        chunks = [calr[i:i + 20] for i in range(0, len(calr), 20)]
        accs = list(pool_exec.imap_unordered(bg_worker, [(ch, models, cfg) for ch in chunks]))
        calib = calib_from(accs)
        log('calibration keys', len(calib), 'time %.1f' % (time.time() - t0))
    results = pool_exec.map(detect_worker, [(p, models, cfg, calib) for p in test_paths], chunksize=4)
    log('detect done time %.1f' % (time.time() - t0))
    write_outputs(results, out_dir)
    log('written', out_dir, 'time %.1f' % (time.time() - t0))
    pool_exec.close()


if __name__ == '__main__':
    main()
