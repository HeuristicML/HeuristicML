import os
os.environ.setdefault("MALLOC_MMAP_THRESHOLD_", "33554432")
os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "268435456")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, time, glob, argparse, json, math
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from multiprocessing import get_context
from numpy.lib.stride_tricks import sliding_window_view

cv2.setNumThreads(1)
CLASSES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
CELL = 8
SIZES = [(4, 8), (6, 6), (8, 4)]          # (hc, wc) cells for aspect h/w = 0.5, 1, 2
SIZE_LOGASP = np.log(np.array([0.5, 1.0, 2.0]))
D = 31
FLIP_PERM = np.concatenate([[(8 - o) % 18 for o in range(18)],
                            18 + np.array([(8 - u) % 9 for u in range(9)]), [27, 28, 29, 30]])
G = {}

def log(*a):
    print(*a, file=sys.stderr, flush=True)

def fhog(img):
    """Felzenszwalb-style 31-channel HOG. img: HxWx3 float32. returns (H//8, W//8, 31)."""
    H, W = img.shape[:2]
    Hc, Wc = H // CELL, W // CELL
    gx = np.empty_like(img); gy = np.empty_like(img)
    gx[:, 1:-1] = 0.5 * (img[:, 2:] - img[:, :-2])
    gx[:, 0] = img[:, 1] - img[:, 0]; gx[:, -1] = img[:, -1] - img[:, -2]
    gy[1:-1] = 0.5 * (img[2:] - img[:-2])
    gy[0] = img[1] - img[0]; gy[-1] = img[-1] - img[-2]
    m2 = gx * gx + gy * gy
    idx = m2.argmax(axis=2)
    gxs = np.take_along_axis(gx, idx[..., None], 2)[..., 0]
    gys = np.take_along_axis(gy, idx[..., None], 2)[..., 0]
    mag = np.sqrt(gxs * gxs + gys * gys)
    ang = np.arctan2(gys, gxs)
    ang = np.where(ang < 0, ang + 2 * np.pi, ang)
    ob = np.clip(np.floor(ang * (18.0 / (2 * np.pi))).astype(np.int64), 0, 17)
    j = np.arange(W, dtype=np.float64); i = np.arange(H, dtype=np.float64)
    xp = (j + 0.5) / CELL - 0.5; yp = (i + 0.5) / CELL - 0.5
    x0 = np.floor(xp).astype(np.int64); y0 = np.floor(yp).astype(np.int64)
    wx1 = xp - x0; wy1 = yp - y0
    Hp, Wp = Hc + 2, Wc + 2
    hist = np.zeros(Hp * Wp * 18, np.float64)
    for dy, wy in ((0, 1 - wy1), (1, wy1)):
        yy = np.clip(y0 + dy, -1, Hc) + 1
        for dx, wx in ((0, 1 - wx1), (1, wx1)):
            xx = np.clip(x0 + dx, -1, Wc) + 1
            cell = yy[:, None] * Wp + xx[None, :]
            wgt = mag * (wy[:, None] * wx[None, :])
            hist += np.bincount((cell * 18 + ob).ravel(), weights=wgt.ravel(), minlength=Hp * Wp * 18)
    S = hist.reshape(Hp, Wp, 18).astype(np.float32)
    U = S[..., :9] + S[..., 9:]
    e = (U * U).sum(-1)
    B = e[:-1, :-1] + e[:-1, 1:] + e[1:, :-1] + e[1:, 1:]
    blocks = [B[0:Hc, 0:Wc], B[0:Hc, 1:Wc + 1], B[1:Hc + 1, 0:Wc], B[1:Hc + 1, 1:Wc + 1]]
    Si = S[1:Hc + 1, 1:Wc + 1]; Ui = U[1:Hc + 1, 1:Wc + 1]
    sig = np.zeros((Hc, Wc, 18), np.float32); uns = np.zeros((Hc, Wc, 9), np.float32)
    tex = []
    for Bk in blocks:
        n = (1.0 / np.sqrt(Bk + 1e-3))[..., None].astype(np.float32)
        ns = np.minimum(Si * n, 0.2); nu = np.minimum(Ui * n, 0.2)
        sig += ns; uns += nu
        tex.append(0.2357 * nu.sum(-1))
    out = np.empty((Hc, Wc, D), np.float32)
    out[..., :18] = 0.5 * sig; out[..., 18:27] = 0.5 * uns
    out[..., 27:] = np.stack(tex, -1)
    return out

def flip_feat(F):
    return np.ascontiguousarray(F[:, ::-1][:, :, FLIP_PERM])

def pyramid(img, scales, pad=0):
    H, W = img.shape[:2]
    levels = []
    for f in scales:
        h = int(round(H * f)); w = int(round(W * f))
        if h < 2 * CELL or w < 2 * CELL:
            continue
        if abs(f - 1.0) < 1e-9:
            im = img
        else:
            im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        F = fhog(im.astype(np.float32))
        if pad:
            F = np.pad(F, ((pad, pad), (pad, pad), (0, 0)))
        levels.append((f, F))
    return levels

PAD = 256
def warp_feats(img_pad, box, hc, wc):
    """box in original coords (continuous). Warp box+1cell context to (hc+2,wc+2) cells, return inner hc x wc."""
    x1, y1, x2, y2 = box
    mx = (x2 - x1) / wc; my = (y2 - y1) / hc
    X1 = x1 - mx + PAD; X2 = x2 + mx + PAD
    Y1 = y1 - my + PAD; Y2 = y2 + my + PAD
    ix1, ix2 = int(math.floor(X1)), int(math.ceil(X2))
    iy1, iy2 = int(math.floor(Y1)), int(math.ceil(Y2))
    crop = img_pad[iy1:iy2, ix1:ix2]
    th, tw = CELL * (hc + 2), CELL * (wc + 2)
    if crop.shape[0] < 2 or crop.shape[1] < 2:
        return None
    im = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA if crop.shape[0] > th else cv2.INTER_LINEAR)
    F = fhog(im.astype(np.float32))
    return F[1:-1, 1:-1]

def window_box(f, y, x, hc, wc):
    return (x * CELL / f, y * CELL / f, (x + wc) * CELL / f, (y + hc) * CELL / f)

def iou_1toN(b, B):
    ix1 = np.maximum(b[0], B[:, 0]); iy1 = np.maximum(b[1], B[:, 1])
    ix2 = np.minimum(b[2], B[:, 2]); iy2 = np.minimum(b[3], B[:, 3])
    iw = np.maximum(ix2 - ix1, 0); ih = np.maximum(iy2 - iy1, 0)
    inter = iw * ih
    a = (b[2] - b[0]) * (b[3] - b[1]); A = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / np.maximum(a + A - inter, 1e-9)

def load_split(split, limit=None):
    recs = []
    files = sorted(glob.glob(f"/data/{split}/Annotations/*.xml"))
    if limit:
        files = files[:limit]
    for xf in files:
        iid = os.path.basename(xf)[:-4]
        root = ET.parse(xf).getroot()
        bx, cl, df = [], [], []
        for o in root.findall("object"):
            name = (o.findtext("name") or "").strip()
            if name not in CLASSES:
                continue
            d = int(o.findtext("difficult") or 0)
            xmin, ymin, xmax, ymax = [float(o.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            bx.append([xmin - 1, ymin - 1, xmax, ymax]); cl.append(CLASSES.index(name)); df.append(d)
        recs.append(dict(id=iid, path=f"/data/{split}/input/{iid}.jpg",
                         boxes=np.array(bx, float).reshape(-1, 4), cls=np.array(cl, int), diff=np.array(df, bool)))
    return recs

# ---------------- training workers ----------------
def train_worker(arg):
    idx, rec = arg
    img = cv2.imread(rec["path"])
    rng = np.random.default_rng(1000 + idx)
    img_pad = cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    pos = {}
    tgt = {}
    jit = G.get("jit", 0)
    for b, c, d in zip(rec["boxes"], rec["cls"], rec["diff"]):
        if d:
            continue
        x1, y1, x2, y2 = b
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            continue
        k = int(np.argmin(np.abs(np.log(bh / bw) - SIZE_LOGASP)))
        hc, wc = SIZES[k]
        boxes_j = [b]
        for _ in range(jit):
            cx, cy = (x1 + x2) / 2 + rng.uniform(-0.08, 0.08) * bw, (y1 + y2) / 2 + rng.uniform(-0.08, 0.08) * bh
            sw, sh = bw * rng.uniform(0.9, 1.1), bh * rng.uniform(0.9, 1.1)
            boxes_j.append(np.array([cx - sw / 2, cy - sh / 2, cx + sw / 2, cy + sh / 2]))
        for bj in boxes_j:
            F = warp_feats(img_pad, bj, hc, wc)
            if F is None:
                continue
            jw, jh = bj[2] - bj[0], bj[3] - bj[1]
            tx = ((x1 + x2) / 2 - (bj[0] + bj[2]) / 2) / jw
            ty = ((y1 + y2) / 2 - (bj[1] + bj[3]) / 2) / jh
            tw = math.log(bw / jw); th = math.log(bh / jh)
            lst = pos.setdefault(int(c) * 3 + k, [])
            lst.append(F.transpose(2, 0, 1).ravel())
            lst.append(flip_feat(F).transpose(2, 0, 1).ravel())
            tl = tgt.setdefault(int(c) * 3 + k, [])
            tl.append([tx, ty, tw, th]); tl.append([-tx, ty, tw, th])
    levels = pyramid(img, G["scales"])
    bgst = {}
    for k, (hc, wc) in enumerate(SIZES):
        valid = [i for i, (f, F) in enumerate(levels) if F.shape[0] >= hc and F.shape[1] >= wc]
        if not valid:
            continue
        cnts = np.array([(levels[i][1].shape[0] - hc + 1) * (levels[i][1].shape[1] - wc + 1) for i in valid], float)
        probs = cnts / cnts.sum()
        Xs = []
        got, tries = 0, 0
        while got < G["bg_per_img"] and tries < 6 * G["bg_per_img"]:
            tries += 1
            i = valid[rng.choice(len(valid), p=probs)]
            f, F = levels[i]
            y = int(rng.integers(F.shape[0] - hc + 1)); x = int(rng.integers(F.shape[1] - wc + 1))
            if len(rec["boxes"]) and iou_1toN(np.array(window_box(f, y, x, hc, wc)), rec["boxes"]).max() > 0.3:
                continue
            Xs.append(F[y:y + hc, x:x + wc].transpose(2, 0, 1).ravel())
            got += 1
        if Xs:
            X = np.asarray(Xs, np.float64)
            bgst[k] = (len(X), X.sum(0), X.T @ X)
    pos = {t: np.asarray(v, np.float32) for t, v in pos.items()}
    tgt = {t: np.asarray(v, np.float64) for t, v in tgt.items()}
    return pos, bgst, tgt

def train_chunk(chunk):
    """chunk: list of (idx, rec); aggregates positives, regression targets and background statistics."""
    pos_acc, bg_acc, tgt_acc = {}, {}, {}
    for idx, rec in chunk:
        pos, bgst, tgt = train_worker((idx, rec))
        for t, v in pos.items():
            pos_acc.setdefault(t, []).append(v)
        for t, v in tgt.items():
            tgt_acc.setdefault(t, []).append(v)
        for k, (n, s, M) in bgst.items():
            if k in bg_acc:
                a = bg_acc[k]; bg_acc[k] = (a[0] + n, a[1] + s, a[2] + M)
            else:
                bg_acc[k] = (n, s, M)
    pos_acc = {t: np.concatenate(v, 0) for t, v in pos_acc.items()}
    tgt_acc = {t: np.concatenate(v, 0) for t, v in tgt_acc.items()}
    return (pos_acc, tgt_acc), bg_acc

def merge_train(parts):
    pos_all, bg_all, tgt_all = {}, {}, {}
    for (pos, tgt), bg in parts:
        for t, v in pos.items():
            pos_all.setdefault(t, []).append(v)
        for t, v in tgt.items():
            tgt_all.setdefault(t, []).append(v)
        for k, (n, s, M) in bg.items():
            if k in bg_all:
                a = bg_all[k]; bg_all[k] = (a[0] + n, a[1] + s, a[2] + M)
            else:
                bg_all[k] = (n, s, M)
    pos_all = {t: np.concatenate(v, 0) for t, v in pos_all.items()}
    tgt_all = {t: np.concatenate(v, 0) for t, v in tgt_all.items()}
    return (pos_all, tgt_all), bg_all

# ---------------- model ----------------
EIG_EPS = 1e-3
def fit_lda(pos_all, bg_all, hn, lam_rel, eps=None):
    """Closed-form LDA per template restricted to the background-variance subspace.
    bg_all: k -> (n, sum, M) random background statistics; hn: tid -> (n, sum, M) hard negatives."""
    eps = EIG_EPS if eps is None else eps
    models = {}
    bgst = {}
    proj = {}
    for k in range(3):
        n, s, M = bg_all[k]
        mb = s / n
        Sb = M / n - np.outer(mb, mb)
        ev, EV = np.linalg.eigh(Sb)
        keep = ev > eps * ev.max()
        proj[k] = EV[:, keep]
        bgst[k] = (n, mb, M / n)
    for c in range(len(CLASSES)):
        for k in range(3):
            t = c * 3 + k
            if t not in pos_all or len(pos_all[t]) < 3:
                continue
            nb, mb, Mb = bgst[k]
            d = mb.shape[0]
            if t in hn and hn[t][0] > 0:
                nh, sh, Mh = hn[t]
            else:
                nh, sh, Mh = 0, np.zeros(d), np.zeros((d, d))
            nn = nb + nh
            mn = (nb * mb + sh) / nn
            Mn = (nb * Mb + Mh) / nn
            Sn = Mn - np.outer(mn, mn)
            Xp = pos_all[t].astype(np.float64)
            mp = Xp.mean(0)
            Xc = Xp - mp
            Sp = Xc.T @ Xc / len(Xp)
            npn = len(Xp)
            Sw = (npn * Sp + nn * Sn) / (npn + nn)
            Q = proj[k]
            Swq = Q.T @ Sw @ Q
            Swq = Swq + lam_rel * np.trace(Swq) / Q.shape[1] * np.eye(Q.shape[1])
            wq = np.linalg.solve(Swq, Q.T @ (mp - mn))
            w = Q @ wq
            sd = math.sqrt(max(float(w @ Sn @ w), 1e-12))
            models[t] = dict(w=w / sd, b=-float(w @ mn) / sd, k=k)
    return models

def fit_ridge(pos_all, bg_all, hn, lam_rel, wneg=1.0):
    """Closed-form least-squares classifier with bias. Sample-weighted: positives weight 1,
    negatives (background + hard) weight wneg * n_pos / n_neg (balanced)."""
    models = {}
    bgst = {k: bg_all[k] for k in range(3)}
    for c in range(len(CLASSES)):
        for k in range(3):
            t = c * 3 + k
            if t not in pos_all or len(pos_all[t]) < 3:
                continue
            nb, sb, Mb = bgst[k]
            d = sb.shape[0]
            nh, sh, Mh = hn.get(t, (0, np.zeros(d), np.zeros((d, d))))
            Xp = pos_all[t].astype(np.float64)
            npz = len(Xp); sp = Xp.sum(0); Mp = Xp.T @ Xp
            nn = nb + nh; sn = sb + sh; Mn = Mb + Mh
            wn = wneg * npz / nn
            A = np.zeros((d + 1, d + 1)); bvec = np.zeros(d + 1)
            A[:d, :d] = Mp + wn * Mn
            A[:d, d] = sp + wn * sn; A[d, :d] = A[:d, d]
            A[d, d] = npz + wn * nn
            bvec[:d] = sp - wn * sn; bvec[d] = npz - wn * nn
            tr = np.trace(A[:d, :d]) / d
            A[:d, :d] += lam_rel * tr * np.eye(d)
            theta = np.linalg.solve(A, bvec)
            w, beta = theta[:d], theta[d]
            mu_n = sn / nn
            Sn = Mn / nn - np.outer(mu_n, mu_n)
            sd = math.sqrt(max(float(w @ Sn @ w), 1e-12))
            models[t] = dict(w=w / sd, b=(beta - float(w @ mu_n)) / sd, k=k)
    return models

def scale_prior(recs, margin=1.5, lo_q=2, hi_q=98):
    """per template t: allowed pyramid scale range [fmin, fmax] from training box sizes."""
    hs = {}
    for r in recs:
        for b, c, d in zip(r["boxes"], r["cls"], r["diff"]):
            if d:
                continue
            bw, bh = b[2] - b[0], b[3] - b[1]
            if bw < 2 or bh < 2:
                continue
            k = int(np.argmin(np.abs(np.log(bh / bw) - SIZE_LOGASP)))
            hs.setdefault(int(c) * 3 + k, []).append(math.sqrt(bw * bh))
    prior = {}
    for t, v in hs.items():
        hc, wc = SIZES[t % 3]
        v = np.asarray(v)
        s_lo, s_hi = np.percentile(v, lo_q), np.percentile(v, hi_q)
        base = CELL * math.sqrt(hc * wc)
        prior[t] = (base / (s_hi * margin), base / (s_lo / margin))
    return prior

def fit_bbox_reg(pos_all, tgt_all, lam_rel=0.1, cap=8000):
    reg = {}
    rng = np.random.default_rng(0)
    for t, T in tgt_all.items():
        if t not in pos_all or len(T) < 20:
            continue
        X = pos_all[t]
        if len(X) > cap:
            sel = rng.choice(len(X), cap, replace=False)
            X = X[sel]; T = T[sel]
        X = X.astype(np.float32)
        mu = X.mean(0, dtype=np.float64); tm = T.mean(0)
        Xc = (X - mu.astype(np.float32))
        Tc = T - tm
        A = (Xc.T @ Xc).astype(np.float64)
        A = A + lam_rel * np.trace(A) / A.shape[0] * np.eye(A.shape[0])
        W = np.linalg.solve(A, (Xc.T.astype(np.float64) @ Tc))
        reg[t] = (W.astype(np.float32), mu.astype(np.float32), (tm - mu @ W).astype(np.float64))
    return reg

def build_bank(models, calib=None, prior=None, scales=None):
    """Stack templates by size. returns dict k -> (Wmat (d,T) float32, bias (T,), tids, calib).
    calib: optional dict k -> {round(f): (mu (T,), sd (T,))} per-level score standardisation."""
    bank = {}
    for k in range(3):
        tids = sorted(t for t in models if models[t]["k"] == k)
        if not tids:
            continue
        Wm = np.stack([models[t]["w"] for t in tids], 1).astype(np.float32)
        bias = np.array([models[t]["b"] for t in tids], np.float32)
        cal = calib.get(k) if calib else None
        allow = None
        if prior is not None and scales is not None:
            allow = {}
            for f in scales:
                m = np.array([(t not in prior) or (prior[t][0] <= f <= prior[t][1]) for t in tids])
                if not m.all():
                    allow[round(f, 9)] = np.where(~m)[0]
        bank[k] = (Wm, bias, np.array(tids), cal, allow)
    return bank

def calib_image(img, bank, scales):
    """per size, per level: sums of raw scores over all windows -> (n, sum, sumsq) per template."""
    out = {}
    levels = pyramid(img, scales)
    for k, (Wm, bias, tids, _, _) in bank.items():
        hc, wc = SIZES[k]
        d = {}
        for f, F in levels:
            if F.shape[0] < hc or F.shape[1] < wc:
                continue
            P = sliding_window_view(F, (hc, wc), axis=(0, 1)).reshape(-1, Wm.shape[0])
            Z = (P @ Wm).astype(np.float64)
            d[round(f, 9)] = (Z.shape[0], Z.sum(0), (Z * Z).sum(0))
        out[k] = d
    return out

def calib_chunk(args):
    chunk, bank, scales = args
    acc = {}
    for idx, rec in chunk:
        img = cv2.imread(rec["path"])
        st = calib_image(img, bank, scales)
        for k, d in st.items():
            for f, (n, s, q) in d.items():
                key = (k, f)
                if key in acc:
                    a = acc[key]; acc[key] = (a[0] + n, a[1] + s, a[2] + q)
                else:
                    acc[key] = (n, s, q)
    return acc

def merge_calib(parts):
    tot = {}
    for part in parts:
        for key, (n, s, q) in part.items():
            if key in tot:
                a = tot[key]; tot[key] = (a[0] + n, a[1] + s, a[2] + q)
            else:
                tot[key] = (n, s, q)
    cal = {}
    for (k, f), (n, s, q) in tot.items():
        mu = s / n
        var = np.maximum(q / n - mu * mu, 1e-12)
        cal.setdefault(k, {})[f] = (mu.astype(np.float32), np.sqrt(var).astype(np.float32))
    return cal

def detect_levels(levels, bank, topk, pad=0):
    """returns arrays: score, tid, f, y, x, k (candidates across levels)."""
    out = []
    for k, (Wm, bias, tids, cal, allow) in bank.items():
        hc, wc = SIZES[k]
        for li, (f, F) in enumerate(levels):
            if F.shape[0] < hc or F.shape[1] < wc:
                continue
            Pv = sliding_window_view(F, (hc, wc), axis=(0, 1))
            Ny, Nx = Pv.shape[0], Pv.shape[1]
            P = Pv.reshape(Ny * Nx, -1)
            if cal is not None and round(f, 9) in cal:
                mu, sd = cal[round(f, 9)]
                Z = P @ (Wm / sd) + (bias - mu) / sd
            else:
                Z = P @ Wm + bias
            if allow is not None and round(f, 9) in allow:
                Z[:, allow[round(f, 9)]] = -1e9
            kk = min(topk, Ny * Nx)
            idx = np.argpartition(-Z, kk - 1, axis=0)[:kk]
            vals = np.take_along_axis(Z, idx, 0)
            ti = np.broadcast_to(np.arange(Z.shape[1]), idx.shape)
            yy, xx = np.divmod(idx, Nx)
            yy = yy - pad; xx = xx - pad
            out.append(np.stack([vals.ravel(), tids[ti].ravel().astype(np.float64), np.full(vals.size, f),
                                 yy.ravel().astype(np.float64), xx.ravel().astype(np.float64),
                                 np.full(vals.size, k, np.float64)], 1))
    if not out:
        return np.zeros((0, 6))
    res = np.concatenate(out, 0)
    return res[res[:, 0] > -1e8]

def nms(boxes, scores, thr, maxk):
    order = np.argsort(-scores)
    keep = []
    while order.size and len(keep) < maxk:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ov = iou_1toN(boxes[i], boxes[rest])
        order = rest[ov <= thr]
    return keep

def apply_reg(kb, selk, levels, pad, reg, W, H):
    fmap = {round(f_, 9): F for f_, F in levels}
    out = kb.copy()
    for n in range(len(selk)):
        s, t, f, y, x, k = selk[n]
        t = int(t)
        if t not in reg:
            continue
        hc, wc = SIZES[int(k)]
        F = fmap[round(float(f), 9)]
        y0 = int(y) + pad; x0 = int(x) + pad
        patch = F[y0:y0 + hc, x0:x0 + wc]
        if patch.shape[0] != hc or patch.shape[1] != wc:
            continue
        v = patch.transpose(2, 0, 1).ravel().astype(np.float64)
        Wr, mu, b = reg[t]
        d = (v - mu) @ Wr.astype(np.float64) + b
        bx = kb[n]
        cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        ncx = cx + d[0] * bw; ncy = cy + d[1] * bh
        nw = bw * math.exp(float(np.clip(d[2], -0.5, 0.5))); nh = bh * math.exp(float(np.clip(d[3], -0.5, 0.5)))
        out[n] = [ncx - nw / 2, ncy - nh / 2, ncx + nw / 2, ncy + nh / 2]
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, W)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, H)
    return out

def detect_image(img, bank, models, cfg):
    H, W = img.shape[:2]
    pad = cfg.get("pad", 0)
    levels = pyramid(img, cfg["scales"], pad)
    cand = detect_levels(levels, bank, cfg["topk_level"], pad)
    res = {}
    if cand.shape[0] == 0:
        return res
    for c in range(len(CLASSES)):
        sel = cand[(cand[:, 1] // 3) == c]
        if sel.shape[0] == 0:
            continue
        boxes = np.zeros((sel.shape[0], 4))
        for n, (s, t, f, y, x, k) in enumerate(sel):
            hc, wc = SIZES[int(k)]
            boxes[n] = window_box(f, y, x, hc, wc)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, W)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, H)
        ok = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
        sc = sel[:, 0]
        boxes, sc, sel = boxes[ok], sc[ok], sel[ok]
        if sc.size == 0:
            continue
        keep = nms(boxes, sc, cfg["nms"], cfg["maxdet"])
        kb, ks = boxes[keep], sc[keep]
        if cfg.get("reg"):
            kb = apply_reg(kb, sel[keep], levels, pad, cfg["reg"], W, H)
        res[c] = (kb, ks)
    return res

def img_desc(img):
    """global descriptor: FHOG pooled over full image, 2x2 and 3x3 grids (31*14 dims)."""
    im = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    F = fhog(im.astype(np.float32))
    Hc, Wc = F.shape[:2]
    out = [F.reshape(-1, D).mean(0)]
    for g in (2, 3):
        hs = np.linspace(0, Hc, g + 1).astype(int); ws = np.linspace(0, Wc, g + 1).astype(int)
        for i in range(g):
            for j in range(g):
                out.append(F[hs[i]:hs[i + 1], ws[j]:ws[j + 1]].reshape(-1, D).mean(0))
    return np.concatenate(out).astype(np.float64)

def img_desc2(img):
    """richer global descriptor: FHOG grids 1,2,3,4 plus RGB colour histogram (4^3 bins)."""
    im = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    F = fhog(im.astype(np.float32))
    Hc, Wc = F.shape[:2]
    out = []
    for g in (1, 2, 3, 4):
        hs = np.linspace(0, Hc, g + 1).astype(int); ws = np.linspace(0, Wc, g + 1).astype(int)
        for i in range(g):
            for j in range(g):
                out.append(F[hs[i]:hs[i + 1], ws[j]:ws[j + 1]].reshape(-1, D).mean(0))
    q = (im.reshape(-1, 3) // 64).astype(np.int64)
    code = q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2]
    h = np.bincount(code, minlength=64).astype(np.float64) / len(code)
    out.append(np.sqrt(h))
    return np.concatenate(out).astype(np.float64)

def img_desc3(img, size=(480, 360)):
    """descriptor v3: FHOG mean grids (1..4) and max pooling (1, 2x2) at a larger size, plus colour hist."""
    im = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    F = fhog(im.astype(np.float32))
    Hc, Wc = F.shape[:2]
    out = []
    for g in (1, 2, 3, 4):
        hs = np.linspace(0, Hc, g + 1).astype(int); ws = np.linspace(0, Wc, g + 1).astype(int)
        for i in range(g):
            for j in range(g):
                out.append(F[hs[i]:hs[i + 1], ws[j]:ws[j + 1]].reshape(-1, D).mean(0))
    out.append(F.reshape(-1, D).max(0))
    hs = np.linspace(0, Hc, 3).astype(int); ws = np.linspace(0, Wc, 3).astype(int)
    for i in range(2):
        for j in range(2):
            out.append(F[hs[i]:hs[i + 1], ws[j]:ws[j + 1]].reshape(-1, D).max(0))
    q = (im.reshape(-1, 3) // 64).astype(np.int64)
    code = q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2]
    h = np.bincount(code, minlength=64).astype(np.float64) / len(code)
    out.append(np.sqrt(h))
    return np.concatenate(out).astype(np.float64)

def img_desc3_worker(arg):
    iid, path = arg
    return iid, img_desc3(read_image(path))

def img_desc2_worker(arg):
    iid, path = arg
    return iid, img_desc2(cv2.imread(path))

def img_desc_worker(arg):
    iid, path = arg
    return iid, img_desc(cv2.imread(path))

def img_labels(recs):
    Y = np.full((len(recs), len(CLASSES)), -1.0)
    for i, r in enumerate(recs):
        for c in set(int(x) for x in r["cls"]):
            Y[i, c] = 1.0
    return Y

def fit_img_clf(X, Y, lam):
    """closed-form ridge one-vs-rest on standardised descriptors. returns (mu, sd, W, b, score_mu, score_sd)."""
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Z = (X - mu) / sd
    Za = np.hstack([Z, np.ones((len(Z), 1))])
    A = Za.T @ Za
    A[:-1, :-1] += lam * len(Z) * np.eye(Z.shape[1])
    Th = np.linalg.solve(A, Za.T @ Y)
    S = Za @ Th
    return dict(mu=mu, sd=sd, Th=Th, smu=S.mean(0), ssd=S.std(0) + 1e-9)

def fit_img_lda(X, Y, lam):
    """closed-form per-class LDA (pooled covariance + ridge) on standardised descriptors.
    Scores are standardised with training-set statistics."""
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Z = (X - mu) / sd
    S = Z.T @ Z / len(Z)
    S = S + lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
    Mp = np.zeros((Y.shape[1], Z.shape[1])); Mn = np.zeros_like(Mp)
    for c in range(Y.shape[1]):
        pos = Y[:, c] > 0
        Mp[c] = Z[pos].mean(0); Mn[c] = Z[~pos].mean(0)
    W = np.linalg.solve(S, (Mp - Mn).T)
    St = Z @ W
    return dict(mu=mu, sd=sd, W=W, tmu=St.mean(0), tsd=St.std(0) + 1e-9)

def img_scores_lda(model, X):
    St = ((X - model["mu"]) / model["sd"]) @ model["W"]
    return (St - model["tmu"]) / model["tsd"]

def img_scores(model, X):
    Z = (X - model["mu"]) / model["sd"]
    S = np.hstack([Z, np.ones((len(Z), 1))]) @ model["Th"]
    return (S - model["smu"]) / model["ssd"]

def write_out(outdir, dets, imgsc=None, beta=0.0):
    os.makedirs(outdir, exist_ok=True)
    files = {c: open(os.path.join(outdir, f"comp3_det_test_{name}.txt"), "w") for c, name in enumerate(CLASSES)}
    for iid, res in dets:
        for c, (boxes, sc) in res.items():
            adj = sc + (beta * imgsc[iid][c] if imgsc is not None else 0.0)
            adj = np.nan_to_num(adj, nan=-1e6, posinf=1e6, neginf=-1e6)
            boxes = np.nan_to_num(boxes, nan=0.0, posinf=1e5, neginf=-1e5)
            for b, s in zip(boxes, adj):
                files[c].write(f"{iid} {s:.5f} {b[0]+1:.1f} {b[1]+1:.1f} {b[2]:.1f} {b[3]:.1f}\n")
    for f in files.values():
        f.close()


def iou_matrix(A, B):
    ix1 = np.maximum(A[:, None, 0], B[None, :, 0]); iy1 = np.maximum(A[:, None, 1], B[None, :, 1])
    ix2 = np.minimum(A[:, None, 2], B[None, :, 2]); iy2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)

def mine_chunk(chunk):
    """chunk: list of (idx, rec). returns dict tid -> (n, sum, second moment) of hard negatives."""
    acc = {}
    buf = {}
    SZ = np.array(SIZES)
    for n_img, (idx, rec) in enumerate(chunk):
        img = cv2.imread(rec["path"])
        pad = G["cfg"].get("pad", 0)
        levels = pyramid(img, G["scales"], pad)
        cand = detect_levels(levels, G["bank"], G["cfg"]["topk_level"], pad)
        if cand.shape[0] == 0:
            continue
        cand = cand[np.argsort(-cand[:, 0], kind="stable")]
        k = cand[:, 5].astype(int); f = cand[:, 2]; yy = cand[:, 3].astype(int); xx = cand[:, 4].astype(int)
        hc = SZ[k, 0]; wc = SZ[k, 1]
        bx = np.stack([xx * CELL / f, yy * CELL / f, (xx + wc) * CELL / f, (yy + hc) * CELL / f], 1)
        tid = cand[:, 1].astype(int); cls = tid // 3
        gt = rec["boxes"]; gc = rec["cls"]
        if len(gt):
            io = iou_matrix(bx, gt)
            io[gc[None, :] != cls[:, None]] = 0.0
            bad = io.max(1) >= 0.3
        else:
            bad = np.zeros(cand.shape[0], bool)
        fmap = {round(f_, 9): F for f_, F in levels}
        for t in np.unique(tid):
            sel = np.where((tid == t) & ~bad)[0][:G["hn_per_img"]]
            for n in sel:
                F = fmap[round(float(f[n]), 9)]
                y0 = yy[n] + pad; x0 = xx[n] + pad
                buf.setdefault(int(t), []).append(F[y0:y0 + hc[n], x0:x0 + wc[n]].transpose(2, 0, 1).ravel())
        if n_img % 50 == 49:
            flush(buf, acc)
    flush(buf, acc)
    return acc

def flush(buf, acc):
    for t, lst in buf.items():
        X = np.asarray(lst, np.float64)
        n, s, M = X.shape[0], X.sum(0), X.T @ X
        if t in acc:
            a = acc[t]
            acc[t] = (a[0] + n, a[1] + s, a[2] + M)
        else:
            acc[t] = (n, s, M)
    buf.clear()

def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image
        pil = Image.open(path).convert("RGB")
        img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img

def detect_worker(arg):
    iid, path = arg
    try:
        img = read_image(path)
        res = detect_image(img, G["bank"], G["models"], G["cfg"])
        dsc = img_desc2(img)
    except Exception as ex:  # keep the run alive; this image gets no detections
        log("detect failed for one image:", type(ex).__name__, str(ex)[:200])
        res, dsc = {}, np.zeros(31 * 30 + 64, np.float64)
    if not np.all(np.isfinite(dsc)):
        dsc = np.nan_to_num(dsc)
    return iid, res, dsc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_splits", default="train")
    ap.add_argument("--test_dir", default="/data/test")
    ap.add_argument("--out", default="/output")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--train_limit", type=int, default=0)
    ap.add_argument("--test_limit", type=int, default=0)
    ap.add_argument("--bg_per_img", type=int, default=16)
    ap.add_argument("--jit", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--pad", type=int, default=2)
    ap.add_argument("--topk_level", type=int, default=20)
    ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--maxdet", type=int, default=40)
    ap.add_argument("--img_lam", type=float, default=1.0)
    ap.add_argument("--reg", type=int, default=1)
    ap.add_argument("--reg_lam", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--scale_step", type=int, default=4)
    ap.add_argument("--min_t", type=int, default=-12)
    ap.add_argument("--max_t", type=int, default=4)
    args = ap.parse_args()
    global EIG_EPS
    EIG_EPS = args.eps
    t0 = time.time()
    G["scales"] = [2.0 ** (t / args.scale_step) for t in range(args.min_t, args.max_t + 1)]
    G["bg_per_img"] = args.bg_per_img
    G["jit"] = args.jit
    cfg = dict(scales=G["scales"], topk_level=args.topk_level, nms=args.nms, maxdet=args.maxdet, pad=args.pad)
    recs = []
    for sp in args.train_splits.split(","):
        recs += load_split(sp.strip(), args.train_limit or None)
    log(f"train images {len(recs)} t={time.time()-t0:.1f}")
    ctx = get_context("fork")
    nch = args.nproc * 4
    chunks = [[(j, recs[j]) for j in range(i, len(recs), nch)] for i in range(nch)]
    with ctx.Pool(args.nproc) as pool:
        parts = pool.map(train_chunk, chunks, chunksize=1)
        (pos_all, tgt_all), bg_all = merge_train(parts)
        del parts
        log(f"features done t={time.time()-t0:.1f}")
        models = fit_lda(pos_all, bg_all, {}, args.lam)
        bank = build_bank(models)
        G["bank"], G["models"], G["cfg"] = bank, models, cfg
        if args.reg:
            cfg["reg"] = fit_bbox_reg(pos_all, tgt_all, args.reg_lam)
        del pos_all, tgt_all
        log(f"detector fit done t={time.time()-t0:.1f} templates {len(models)}")
        descs = dict(pool.map(img_desc2_worker, [(r["id"], r["path"]) for r in recs], chunksize=16))
    X = np.stack([descs[r["id"]] for r in recs]); Y = img_labels(recs)
    imodel = fit_img_lda(X, Y, args.img_lam)
    del descs
    log(f"image classifier done t={time.time()-t0:.1f}")
    tests = sorted(glob.glob(os.path.join(args.test_dir, "*.jpg")))
    if args.test_limit:
        tests = tests[:args.test_limit]
    dets, tids, tdesc = [], [], []
    with ctx.Pool(args.nproc) as pool:
        for iid, res, dsc in pool.imap(detect_worker, [(os.path.basename(p)[:-4], p) for p in tests], chunksize=8):
            dets.append((iid, res)); tdesc.append(dsc)
    log(f"detect done {len(tests)} images t={time.time()-t0:.1f}")
    if len(tdesc):
        S = np.nan_to_num(img_scores_lda(imodel, np.stack(tdesc)))
    else:
        S = np.zeros((0, len(CLASSES)))
    imgsc = {iid: S[n] for n, (iid, _) in enumerate(dets)}
    write_out(args.out, dets, imgsc, args.beta)
    log(f"written t={time.time()-t0:.1f}")

if __name__ == "__main__":
    main()
