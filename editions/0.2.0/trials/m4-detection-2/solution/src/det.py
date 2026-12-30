"""Two-stage detector.
Stage 1: coarse HOG templates (16px cells) -> candidate windows (sliding window over an image pyramid).
Stage 2: fine HOG templates (8px cells, 4x the dimension) rescoring the candidates at 8px precision.
All classifiers are weighted ridge regressions solved by direct linear solves; hard negatives are mined by
discrete search over the training images."""
import numpy as np
import cv2
from hog import pyramid_maps, hog_from_grad, grad
from data import CLASSES

CELL = 16
FCELL = 8
NB = 9
NORM = "center"
FNORM = "center"
FNB = 9
FSIGNED = False
NCH_F = FNB + 1
NCH = NB + 1
STEP = 5
SMIN = 0.22
SMAX = 2.0
MINSIDE = 20.0
AREA = 36
STR = 2
TOP_PER_MAP = 3
N_CAND = 80
N_REFINE = 60
ZSCORE = True
POS_IOU = 0.7
SCALES_PER_POS = 1
GRID = np.arange(-4, 5)


def make_perm(nbins, signed):
    """Channel permutation of a HOG map under a horizontal flip."""
    if signed:
        p = [(nbins // 2 - i) % nbins for i in range(nbins)]
    else:
        p = [(nbins - i) % nbins for i in range(nbins)]
    return np.array(p + [nbins])


PERM = make_perm(NB, False)


def shape_for_ar(ar):
    w = int(round(np.sqrt(AREA * ar))); h = int(round(np.sqrt(AREA / ar)))
    return h, w


SHAPE_DIMS = {k: shape_for_ar(2.0 ** (k / 2.0)) for k in GRID}


def get_components(items, K=3, seed=1):
    """Per class: k-means on log2 aspect ratio, snapped to a grid of template shapes."""
    comps = {}
    for cls in CLASSES:
        ars = []
        for it in items:
            for (name, diff, box) in it["objs"]:
                if name == cls:
                    bw = box[2] - box[0]; bh = box[3] - box[1]
                    ars.append(np.log2(np.clip(bw / max(bh, 1.0), 0.25, 4.0)))
        ars = np.array(ars)
        if len(ars) == 0:
            comps[cls] = [0]
            continue
        k = min(K, max(1, len(ars) // 40))
        cent = np.percentile(ars, np.linspace(15, 85, k)) if k > 1 else np.array([np.median(ars)])
        for _ in range(30):
            d = np.abs(ars[:, None] - cent[None, :])
            a = d.argmin(axis=1)
            for j in range(k):
                if (a == j).any():
                    cent[j] = ars[a == j].mean()
        ks = sorted(set(int(np.clip(np.round(c * 2), -4, 4)) for c in cent))
        comps[cls] = ks
    return comps


def make_model(comps):
    model = {}
    for cls in CLASSES:
        model[cls] = []
        for k in comps[cls]:
            h, w = SHAPE_DIMS[k]
            model[cls].append(dict(k=k, h=h, w=w, D=h * w * NCH, DF=4 * h * w * NCH_F,
                                   tmpl=np.zeros((h, w, NCH), np.float32), bias=-10.0,
                                   fw=np.zeros(4 * h * w * NCH, np.float32), fbias=-10.0))
    return model


def scales_for(H, W):
    smax = min(SMAX, 1.2 * max(H, W) / 64.0)
    n = int(np.floor(np.log(smax / SMIN) / np.log(2.0) * STEP)) + 1
    return SMIN * 2.0 ** (np.arange(n) / float(STEP))


def iou_box(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def nms(boxes, scores, thr):
    """Greedy NMS; boxes is a list of (x0,y0,x1,y1)."""
    B = np.asarray(boxes, np.float64)
    n = len(B)
    if n == 0:
        return []
    x0 = np.maximum(B[:, None, 0], B[None, :, 0]); y0 = np.maximum(B[:, None, 1], B[None, :, 1])
    x1 = np.minimum(B[:, None, 2], B[None, :, 2]); y1 = np.minimum(B[:, None, 3], B[None, :, 3])
    iw = np.maximum(x1 - x0, 0.0); ih = np.maximum(y1 - y0, 0.0)
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    inter = iw * ih
    iou = inter / (area[:, None] + area[None, :] - inter + 1e-12)
    order = np.argsort(-np.asarray(scores, np.float64))
    sup = np.zeros(n, bool)
    keep = []
    for i in order:
        if not sup[i]:
            keep.append(int(i))
            sup |= iou[i] > thr
    return keep


def flip_feature(f):
    """Feature map of the horizontally flipped window."""
    return f[:, ::-1][..., flip_perm(f.shape[2])]


def flip_perm(nch):
    if nch == NCH:
        return PERM
    key = (nch, FNB, FSIGNED, FNORM)
    if key not in G.setdefault("perms", {}):
        p = make_perm(FNB, FSIGNED)
        G["perms"][key] = np.tile(p, nch // len(p))
    return G["perms"][key]


def build_padded(img, ph, pw, color=True):
    H, W = img.shape[:2]
    pyr = pyramid_maps(img, CELL, scales_for(H, W), NB, False, NORM, color=color, fnorm=FNORM, fnbins=FNB, fsigned=FSIGNED)
    return [(s, np.pad(fc, ((ph, ph), (pw, pw), (0, 0))), np.pad(ff, ((2 * ph, 2 * ph), (2 * pw, 2 * pw), (0, 0)))) for (s, fc, ff) in pyr]


def coarse_candidates(img, model, ph, pw, classes=None, color=True, pyr=None):
    """Stage 1. Returns (pyr, {cls: [(score, k, scale_idx, r, c)]}) with r, c in padded coarse cells."""
    H, W = img.shape[:2]
    if pyr is None:
        pyr = build_padded(img, ph, pw, color)
    maxdim = max(H, W)
    out = {}
    for cls in (classes or CLASSES):
        cands = []
        stats = {}
        for k, comp in enumerate(model[cls]):
            h, w, tm, b = comp["h"], comp["w"], comp["tmpl"], comp["bias"]
            if b < -5:
                continue
            ms = min(h, w) * CELL; mxs = max(h, w) * CELL
            for si, (s, fp, _) in enumerate(pyr):
                if fp.shape[0] < h or fp.shape[1] < w:
                    continue
                if ms * s < MINSIDE or mxs * s > 1.5 * maxdim:
                    continue
                sub = fp[::STR, ::STR] if STR > 1 else fp
                if sub.shape[0] < h or sub.shape[1] < w:
                    continue
                sc = cv2.matchTemplate(sub, tm, cv2.TM_CCORR)
                sc += b
                if ZSCORE:
                    mm = float(sc.mean()); sd = float(sc.std()) + 1e-6
                    stats[(k, si)] = (mm, sd)
                    sc = (sc - mm) / sd
                flat = sc.ravel()
                T = min(TOP_PER_MAP, flat.size)
                idx = np.argpartition(flat, -T)[-T:]
                sw = sc.shape[1]
                for i in idx:
                    r, c = divmod(int(i), sw)
                    cands.append((float(flat[i]), k, si, r * STR, c * STR))
        res = []
        if cands:
            cands.sort(key=lambda t: -t[0])
            cands = cands[:N_CAND]
            bx = []
            for (v, k, si, r, c) in cands:
                comp = model[cls][k]; s = pyr[si][0]
                x0 = (c - pw) * CELL / s; y0 = (r - ph) * CELL / s
                bx.append((x0, y0, x0 + comp["w"] * CELL / s, y0 + comp["h"] * CELL / s))
            keep = nms(bx, [t[0] for t in cands], 0.5)[:N_REFINE]
            for i in keep:
                v, k, si, r, c = cands[i]
                comp = model[cls][k]; h, w, tm, b = comp["h"], comp["w"], comp["tmpl"], comp["bias"]
                fp = pyr[si][1]
                best = -1e30; br = r; bc = c
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr = r + dr; cc = c + dc
                        if rr < 0 or cc < 0 or rr + h > fp.shape[0] or cc + w > fp.shape[1]:
                            continue
                        vv = float(fp[rr:rr + h, cc:cc + w].reshape(-1) @ tm.reshape(-1)) + b
                        if vv > best:
                            best, br, bc = vv, rr, cc
                if ZSCORE:
                    mm, sd = stats[(k, si)]
                    best = (best - mm) / sd
                res.append((best, k, si, br, bc))
        out[cls] = res
    return pyr, out


def fine_score(pyr, model, cls, cands, ph, pw, want_feat=False):
    """Stage 2. Returns [(fine_score, k, box, s, coarse_feat, fine_feat)] sorted by score."""
    res = []
    for (v, k, si, r, c) in cands:
        comp = model[cls][k]
        h2, w2 = 2 * comp["h"], 2 * comp["w"]
        wv, b = comp["fw"], comp["fbias"]
        s, fc, ff = pyr[si]
        best = -1e30; br = 2 * r; bc = 2 * c
        if b > -5:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr = 2 * r + dr; cc = 2 * c + dc
                    if rr < 0 or cc < 0 or rr + h2 > ff.shape[0] or cc + w2 > ff.shape[1]:
                        continue
                    vv = float(ff[rr:rr + h2, cc:cc + w2].reshape(-1) @ wv) + b
                    if vv > best:
                        best, br, bc = vv, rr, cc
        else:
            best = -10.0
        x0 = (bc - 2 * pw) * FCELL / s; y0 = (br - 2 * ph) * FCELL / s
        box = (x0, y0, x0 + w2 * FCELL / s, y0 + h2 * FCELL / s)
        f1 = fc[r:r + comp["h"], c:c + comp["w"]].reshape(-1) if want_feat else None
        f2 = ff[br:br + h2, bc:bc + w2].reshape(-1) if want_feat else None
        res.append((best, k, box, s, f1, f2))
    res.sort(key=lambda t: -t[0])
    return res


def detect(img, model, ph, pw, color=True, want_feat=False, classes=None):
    pyr, cands = coarse_candidates(img, model, ph, pw, classes=classes, color=color)
    return {cls: fine_score(pyr, model, cls, cands[cls], ph, pw, want_feat) for cls in (classes or CLASSES)}


def solve_ridge(Xp, Xn, lam_rel=1e-3, pos_weight=1.0):
    """Weighted ridge regression (class-balanced), solved directly (primal or dual, whichever is smaller)."""
    n_p, n_n = len(Xp), len(Xn)
    X = np.vstack([Xp, Xn]).astype(np.float64)
    y = np.concatenate([np.ones(n_p), -np.ones(n_n)])
    w = np.concatenate([np.full(n_p, pos_weight / n_p), np.full(n_n, 1.0 / n_n)])
    mu = (X * w[:, None]).sum(0)
    Xc = X - mu
    n, D = Xc.shape
    if n < D:
        A = Xc * np.sqrt(w)[:, None]
        K = A @ A.T
        lam = lam_rel * np.trace(K)
        K[np.diag_indices_from(K)] += lam
        alpha = np.linalg.solve(K, np.sqrt(w) * y)
        wv = A.T @ alpha
    else:
        G = (Xc * w[:, None]).T @ Xc
        lam = lam_rel * np.trace(G)
        G[np.diag_indices_from(G)] += lam
        wv = np.linalg.solve(G, (Xc * (w * y)[:, None]).sum(0))
    return wv, float(-mu @ wv)


# ---------------- worker-side globals ----------------
G = {}


def _pass0_worker(args):
    """Positive windows (best-IoU pyramid windows at the nearest scales, + flips) and random negatives."""
    idx, seed = args
    it = G["items"][idx]
    img = cv2.imread(it["path"])
    ph, pw = G["pad_h"], G["pad_w"]
    pyr = build_padded(img, ph, pw, G["color"])
    model = G["model"]
    out = []
    for (name, diff, box) in it["objs"]:
        if not model.get(name):
            continue
        ci = CLASSES.index(name)
        bw = box[2] - box[0]; bh = box[3] - box[1]
        lar = np.log2(np.clip(bw / max(bh, 1.0), 0.25, 4.0))
        comps = model[name]
        k = int(np.argmin([abs(lar - c["k"] / 2.0) for c in comps]))
        comp = comps[k]; h, w = comp["h"], comp["w"]
        s0 = np.sqrt(bw * bh / (w * h * CELL * CELL))
        for si, (s, fp, ff) in enumerate(pyr):
            if abs(np.log(s / s0)) > (0.5 + 0.5 * (SCALES_PER_POS - 1)) * np.log(2.0) / STEP:
                continue
            rows = fp.shape[0] - h + 1; cols = fp.shape[1] - w + 1
            if rows < 1 or cols < 1:
                continue
            xs = (np.arange(cols) - pw) * CELL / s; ys = (np.arange(rows) - ph) * CELL / s
            x0 = np.maximum(xs[None, :], box[0]); x1 = np.minimum(xs[None, :] + w * CELL / s, box[2])
            y0 = np.maximum(ys[:, None], box[1]); y1 = np.minimum(ys[:, None] + h * CELL / s, box[3])
            inter = np.maximum(x1 - x0, 0.0) * np.maximum(y1 - y0, 0.0)
            iou = inter / (bw * bh + (w * CELL / s) * (h * CELL / s) - inter)
            r, c = np.unravel_index(int(iou.argmax()), iou.shape)
            if iou[r, c] < POS_IOU:
                continue
            f1 = fp[r:r + h, c:c + w]; f2 = ff[2 * r:2 * r + 2 * h, 2 * c:2 * c + 2 * w]
            out.append((ci, k, 1, f1.reshape(-1), f2.reshape(-1)))
            out.append((ci, k, 1, flip_feature(f1).reshape(-1), flip_feature(f2).reshape(-1)))
    if idx in G["neg_subset"]:
        rng = np.random.RandomState(seed)
        gts = {}
        for (name, diff, box) in it["objs"]:
            gts.setdefault(name, []).append(box)
        for ci, cls in enumerate(CLASSES):
            gb = gts.get(cls, [])
            for k, comp in enumerate(model.get(cls, [])):
                h, w = comp["h"], comp["w"]
                for _ in range(G["n_rand_per"]):
                    si = rng.randint(len(pyr))
                    s, fp, ff = pyr[si]
                    rows = fp.shape[0] - h + 1; cols = fp.shape[1] - w + 1
                    if rows < 1 or cols < 1:
                        continue
                    r = rng.randint(rows); c = rng.randint(cols)
                    x0 = (c - pw) * CELL / s; y0 = (r - ph) * CELL / s
                    bx = (x0, y0, x0 + w * CELL / s, y0 + h * CELL / s)
                    if any(iou_box(bx, g) > 0.3 for g in gb):
                        continue
                    out.append((ci, k, 0, fp[r:r + h, c:c + w].reshape(-1), ff[2 * r:2 * r + 2 * h, 2 * c:2 * c + 2 * w].reshape(-1)))
    return out


def _mine_worker(args):
    idx, seed = args
    it = G["items"][idx]
    img = cv2.imread(it["path"])
    d = detect(img, G["model"], G["pad_h"], G["pad_w"], color=G["color"], want_feat=True)
    out = []
    for ci, cls in enumerate(CLASSES):
        if any(o[0] == cls for o in it["objs"]):
            continue
        for (v, k, box, s, f1, f2) in d[cls][:G["mine_per_image"]]:
            if v > G["mine_thr"]:
                out.append((ci, k, v, f1, f2))
    return out


def _detect_worker(args):
    idx, path = args
    img = cv2.imread(path)
    H, W = img.shape[:2]
    d = detect(img, G["model"], G["pad_h"], G["pad_w"], color=G["color"])
    res = {}
    for cls in CLASSES:
        rows = [(v, box) for (v, k, box, s, _, _) in d[cls]]
        if rows:
            boxes = [r[1] for r in rows]; scores = [r[0] for r in rows]
            keep = nms(boxes, scores, G["nms_thr"])[:G["max_det"]]
            rows = [(scores[i], boxes[i]) for i in keep if scores[i] > G["score_thr"]]
        res[cls] = rows
    return G["items"][idx]["id"], (W, H), res
