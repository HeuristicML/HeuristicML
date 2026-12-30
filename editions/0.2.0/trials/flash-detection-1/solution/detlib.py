import os, glob, math, time
import numpy as np
import cv2
from hog import grayscale, _hist2, _CELLS
from numpy.lib.stride_tricks import sliding_window_view

CLASSES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
# global shape library: (w_cells, h_cells), aspect w/h
SHAPES = [
    (3,11),   # .273
    (4,10),   # .4
    (5,8),    # .625
    (6,8),    # .75
    (6,6),    # 1.0
    (8,6),    # 1.333
    (8,5),    # 1.6
    (10,5),   # 2.0
    (10,4),   # 2.5
    (12,4),   # 3.0
    (12,3),   # 4.0
]
SHAPE_ARR = np.array(SHAPES, dtype=np.float64)
SHAPE_RATIO = SHAPE_ARR[:,0] / SHAPE_ARR[:,1]
SHAPE_LOG = np.log(SHAPE_RATIO)

def raw_blocks(gray, nbins=9):
    """Returns raw L2-Hys block maps dict c -> (R,C,36) float32."""
    h2 = _hist2(gray, nbins)
    gh, gw, _ = h2.shape
    feats = {}
    for c in _CELLS:
        m = c // 2
        r = gh // m; q = gw // m
        if r < 3 or q < 3:
            continue
        h = h2[:r*m, :q*m].reshape(r, m, q, m, nbins).sum(axis=(1,3)).astype(np.float32)
        v = np.lib.stride_tricks.sliding_window_view(h, (2,2), axis=(0,1))
        v = np.ascontiguousarray(v.transpose(0,1,3,4,2)).reshape(r-1, q-1, 4*nbins)
        n = np.sqrt(np.sum(v*v, axis=2, keepdims=True) + 1e-5)
        v /= n
        np.minimum(v, 0.2, out=v)
        n2 = np.sqrt(np.sum(v*v, axis=2, keepdims=True) + 1e-5)
        v /= n2
        feats[c] = v
    return feats

def project_feats(raw, proj=None, mean=None):
    if proj is None:
        return raw
    out = {}
    for c, v in raw.items():
        sh = v.shape
        z = (v.reshape(-1, sh[2]) - mean) @ proj
        out[c] = z.reshape(sh[0], sh[1], -1).astype(np.float32)
    return out

def extract_image(path, proj=None, mean=None):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    W = im.shape[1]; H = im.shape[0]
    g = grayscale(im)
    raw = raw_blocks(g)
    feats = project_feats(raw, proj, mean)
    return feats, (W,H)

def fit_projection(paths, k=16, max_imgs=80, seed=0):
    rng = np.random.default_rng(seed)
    if len(paths) > max_imgs:
        sel = rng.choice(len(paths), max_imgs, replace=False)
        paths = [paths[i] for i in sel]
    X = []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        raw = raw_blocks(grayscale(im))
        for c, v in raw.items():
            a = v.reshape(-1, 36)
            if len(a) > 300:
                a = a[rng.choice(len(a), 300, replace=False)]
            X.append(a)
    X = np.concatenate(X).astype(np.float64)
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / len(Xc)
    evals, evecs = np.linalg.eigh(cov)
    proj = evecs[:, ::-1][:, :k].astype(np.float32)
    return proj, mean.astype(np.float32)

# ---------- annotations ----------
def parse_annotations(split):
    import xml.etree.ElementTree as ET
    ann = {}
    d = f'/data/{split}/Annotations'
    for f in sorted(os.listdir(d)):
        if not f.endswith('.xml'): continue
        key = f[:-4]
        r = ET.parse(os.path.join(d,f)).getroot()
        sz = r.find('size')
        W = int(sz.find('width').text); H = int(sz.find('height').text)
        objs = []
        for o in r.findall('object'):
            b = o.find('bndbox')
            box = np.array([float(b.findtext('xmin'))-1, float(b.findtext('ymin'))-1,
                            float(b.findtext('xmax')), float(b.findtext('ymax'))], dtype=np.float32)
            objs.append((o.findtext('name'), bool(int(o.findtext('difficult'))), box))
        ann[key] = dict(size=(W,H), objects=objs)
    return ann

def box_iou(a, b):
    # a,b x1,y1,x2,y2 continuous, [x1,x2)
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = ix2-ix1; ih = iy2-iy1
    if iw <= 0 or ih <= 0: return 0.0
    inter = iw*ih
    aa = (a[2]-a[0])*(a[3]-a[1]); ab = (b[2]-b[0])*(b[3]-b[1])
    return inter/(aa+ab-inter+1e-9)

# ---------- components ----------
def build_components(ann, ncomp=2, qs=(0.2,0.8)):
    comps = {}
    for cls in CLASSES:
        ars = []
        for rec in ann.values():
            for name, diff, box in rec['objects']:
                if name == cls and not diff:
                    w = max(1.0, box[2]-box[0]); h = max(1.0, box[3]-box[1])
                    ars.append(math.log(w/h))
        if not ars:
            ars = [0.0]
        qvals = np.quantile(ars, qs if ncomp == 2 else np.linspace(qs[0], qs[1], ncomp))
        chosen = []
        for lv in qvals:
            idx = int(np.argmin(np.abs(SHAPE_LOG - lv)))
            if idx not in chosen: chosen.append(idx)
        # if duplicates, add closest alternative to median if needed
        if len(chosen) < ncomp:
            for idx in np.argsort(np.abs(SHAPE_LOG - np.median(ars))):
                if int(idx) not in chosen:
                    chosen.append(int(idx)); break
        comps[cls] = chosen[:ncomp]
    return comps

# ---------- positive extraction ----------
def best_positive_candidate(feats, size, box, wcell, hcell, stride=1):
    """Find best grid window representing box for given shape. Returns (c, py, px, iou, score)."""
    W,H = size
    x1,y1,x2,y2 = box
    bw = max(1.0, x2-x1); bh = max(1.0, y2-y1)
    best = None
    for c, v in feats.items():
        R,C,_ = v.shape
        hb = hcell-1; wb = wcell-1
        maxpy = R-hb; maxpx = C-wb
        if maxpy < 0 or maxpx < 0: continue
        # scale discrepancy penalty
        scale_pen = abs(math.log((wcell*c)/bw)) + abs(math.log((hcell*c)/bh))
        if scale_pen > 1.6: continue
        cx = x1 / c; cy = y1 / c
        py_lo = int(math.floor(cy)) - (stride + 1); py_hi = int(math.floor(cy)) + (stride + 2)
        px_lo = int(math.floor(cx)) - (stride + 1); px_hi = int(math.floor(cx)) + (stride + 2)
        for py0 in range(py_lo, py_hi + 1):
            py = int(round(py0 / stride)) * stride
            if py < 0: py = 0
            elif py > maxpy: py = (maxpy // stride) * stride
            for px0 in range(px_lo, px_hi + 1):
                px = int(round(px0 / stride)) * stride
                if px < 0: px = 0
                elif px > maxpx: px = (maxpx // stride) * stride
                cand = (px*c, py*c, (px+wcell)*c, (py+hcell)*c)
                iou = box_iou(cand, box)
                key = (iou, -scale_pen)
                if best is None or key > best[0]:
                    best = (key, (c, py, px, iou, scale_pen))
    if best is None: return None
    return best[1]

def get_patch(v, py, px, wcell, hcell):
    hb = hcell-1; wb = wcell-1
    return v[py:py+hb, px:px+wb, :].reshape(-1)

# ---------- scan ----------
def scan_image_candidates(feats, class_filters, stride=2, per_map=6):
    """
    class_filters: dict cls -> list of dict(shape=(w,h), w=vector, comp_idx)
    Returns dict cls -> list candidates dict(score,c,py,px,shape,comp_idx,box)
    """
    # group filters by shape
    shape_groups = {}
    for cls, fl in class_filters.items():
        for fi,f in enumerate(fl):
            shape_groups.setdefault(f['shape'], []).append((cls, fi, f['w']))
    results = {}
    for c, v in feats.items():
        R,C,k = v.shape
        for shape, items in shape_groups.items():
            wcell,hcell = shape
            hb = hcell-1; wb = wcell-1
            if R < hb or C < wb: continue
            P = sliding_window_view(v, (hb,wb), axis=(0,1))
            # shape (PR,PC,k,hb,wb)
            P = P[::stride, ::stride]
            pr, pc = P.shape[0], P.shape[1]
            if pr == 0 or pc == 0: continue
            patches = np.ascontiguousarray(P.transpose(0,1,3,4,2)).reshape(pr*pc, -1)
            Wmat = np.stack([x[2] for x in items], axis=1).astype(np.float32)
            S = patches @ Wmat  # pr*pc x nf
            for jj,(cls,fi,wv) in enumerate(items):
                sj = S[:, jj]
                m = min(per_map, sj.size)
                idx = np.argpartition(sj, -m)[-m:]
                for ind in idx:
                    val = float(sj[ind])
                    ir = int(ind)//pc; ic = int(ind)%pc
                    py = ir*stride; px = ic*stride
                    box = (px*c, py*c, (px+wcell)*c, (py+hcell)*c)
                    results.setdefault(cls, []).append(dict(score=val, c=c, py=py, px=px,
                                                             shape=shape, comp_idx=fi,
                                                             box=box))
    return results

def nms_candidates(cands, iou_thr=0.4, max_keep=60):
    cands = sorted(cands, key=lambda d: -d['score'])
    kept = []
    for d in cands:
        ok = True
        for k in kept:
            if box_iou(d['box'], k['box']) >= iou_thr:
                ok = False; break
        if ok:
            kept.append(d)
            if len(kept) >= max_keep: break
    return kept

# ---------- ridge ----------
def solve_ridge(X, y, sw, lam):
    # X n x d, bias appended
    n,d = X.shape
    Xa = np.empty((n,d+1), dtype=np.float64)
    Xa[:,:d] = X
    Xa[:,d] = 1.0
    # weighted normal equations
    s = np.sqrt(sw).astype(np.float64)
    A = Xa * s[:,None]
    b = y.astype(np.float64) * s
    G = A.T @ A
    reg = np.eye(d+1, dtype=np.float64) * lam
    reg[d,d] = 1e-8  # unregularized bias
    G += reg
    rhs = A.T @ b
    theta = np.linalg.solve(G, rhs)
    return theta[:d].astype(np.float32), float(theta[d])

def train_initial_from_pos(pos_dict, lam=10.0, ncomp_map=None):
    filters = {}
    for cls, comp_list in pos_dict.items():
        fl=[]
        for ci,X in enumerate(comp_list):
            if len(X)==0:
                # zero filter
                fl.append(dict(comp_idx=ci, w=np.zeros(1,dtype=np.float32), b=0.0))
                continue
            X = np.asarray(X, dtype=np.float32)
            # regularized positive-only template: ridge to +1, moderate x scaling
            y = np.ones(len(X), dtype=np.float32)
            sw = np.ones(len(X), dtype=np.float32)
            w,b = solve_ridge(X, y, sw, lam)
            fl.append(dict(comp_idx=ci, w=w, b=b))
        filters[cls]=fl
    return filters

def train_ridge_component(Xpos, Xneg, lam=10.0, pos_weight=None):
    X = np.concatenate([Xpos, Xneg], axis=0)
    npos=len(Xpos); nneg=len(Xneg)
    y = np.empty(len(X), dtype=np.float32); y[:npos]=1.0; y[npos:]=-1.0
    if pos_weight is None:
        # balance total positive and negative weight
        pos_weight = max(1.0, nneg / max(1,npos))
    sw = np.ones(len(X), dtype=np.float32); sw[:npos] = pos_weight
    w,b = solve_ridge(X, y, sw, lam)
    return w,b
