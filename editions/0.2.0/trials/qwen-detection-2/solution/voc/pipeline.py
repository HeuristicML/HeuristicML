import os, sys, time, glob, numpy as np, cv2
from common import CLASSES, NC, load_ann, iou_mat, nms
from proposals import selective_search
from features import Featurizer

CFG = dict(
    prop_cfgs=((40, 0.8, 15), (100, 0.8, 30), (200, 0.8, 60)),
    seg_max=400, max_boxes=2200,
    hog_grids=(6, 3, 1), col_grids=(2, 1), bow_k=0, bow_grids=(2, 1),
    sift_step=6, sift_sizes=(4, 8), geo_scale=0.25,
    pos_thr=0.55, neg_thr=0.25, hard_per_class=3, rand_neg=8, max_neg=45,
    alpha=1.0, nms_thr=0.35, topk=100, bbox_alpha=1.0, use_bbox=True,
    topK=200, forest_trees=25, forest_maxfeat=0.15, forest_leaf=5, pool_neg=60000, hard_frac=0.4,
)
_G = {}

def init_worker(cfg, ann, centers=None):
    cv2.setNumThreads(0)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    _G['cfg'] = cfg
    _G['ann'] = ann
    _G['F'] = Featurizer(hog_grids=cfg['hog_grids'], col_grids=cfg['col_grids'],
                         bow_k=cfg['bow_k'], bow_grids=cfg['bow_grids'],
                         sift_step=cfg['sift_step'], sift_sizes=cfg['sift_sizes'])
    if centers is not None:
        _G['F'].centers = centers

def set_vocab(centers, pca):
    _G['F'].centers = centers; _G['F'].pca = pca

def _features(img, boxes):
    F = _G['F']; cfg = _G['cfg']
    X = F.transform(img, boxes)
    if cfg['geo_scale'] != 1.0 and F.geo:
        X[:, -6:] *= cfg['geo_scale']
    return X

def _prep(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None, None
    cfg = _G['cfg']
    boxes = selective_search(img, cfgs=cfg['prop_cfgs'], seg_max=cfg['seg_max'], max_boxes=cfg['max_boxes'])
    return img, boxes

def train_chunk(args):
    paths, model = args
    cfg = _G['cfg']; ann = _G['ann']
    W = None if model is None else model['W']
    mu = None if model is None else model['mu']; sd = None if model is None else model['sd']
    Xs = []; Ys = []; Ts = []; Ms = []
    rng = np.random.RandomState(12345)
    for p in paths:
        key = os.path.splitext(os.path.basename(p))[0]
        img, boxes = _prep(path=p)
        if img is None or len(boxes) == 0: continue
        a = ann.get(key)
        if a is None or len(a) == 0:
            gt = np.zeros((0, 4), np.float32); cls = np.zeros(0, np.int64); dif = np.zeros(0, bool)
        else:
            gt = a[:, 2:6]; cls = a[:, 0].astype(np.int64); dif = a[:, 1] > 0
        X = _features(img, boxes)
        if mu is not None:
            Xs_ = (X - mu) / sd
        else:
            Xs_ = X
        iou = iou_mat(boxes, gt) if len(gt) else np.zeros((len(boxes), 0), np.float32)
        Y = np.full((len(boxes), NC), -1.0, np.float32)
        posany = np.zeros(len(boxes), bool)
        if len(gt):
            for c in range(NC):
                m = (cls == c)
                if not m.any(): continue
                ic = iou[:, m].max(1)
                pos = (ic >= cfg['pos_thr']) & (~dif[m][np.argmax(iou[:, m], 1)])
                Y[pos, c] = 1.0; posany |= pos
                amb = (ic >= cfg['neg_thr']) & (~pos)
                Y[amb, c] = 0.0
                dd = dif[m]
                if dd.any():
                    idf = iou[:, m][:, dd].max(1)
                    Y[idf >= cfg['neg_thr'], c] = 0.0
        maxiou = iou.max(1) if len(gt) else np.zeros(len(boxes), np.float32)
        negok = (maxiou < cfg['neg_thr'])
        ni = np.nonzero(negok)[0]
        sel = set()
        if len(ni):
            r = rng.choice(ni, min(cfg['rand_neg'], len(ni)), replace=False)
            sel.update(r.tolist())
            if W is not None:
                sc = np.concatenate([Xs_[ni], np.ones((len(ni), 1), np.float32)], 1) @ W
                for c in range(NC):
                    k = min(cfg['hard_per_class'], len(ni))
                    top = np.argpartition(-sc[:, c], k - 1)[:k]
                    sel.update(ni[top].tolist())
        sel = np.array(sorted(sel), np.int64)
        if len(sel) > cfg['max_neg']:
            sel = np.sort(rng.choice(sel, cfg['max_neg'], replace=False))
        pi = np.nonzero(posany)[0]
        keep = np.concatenate([pi, sel])
        Xs.append(X[keep]); Ys.append(Y[keep])
        T = np.zeros((len(keep), 4), np.float32); M = np.zeros(len(keep), bool)
        if len(gt) and len(pi):
            kk = keep[:len(pi)]
            iouk = iou[kk]
            best = np.argmax(iouk, 1)
            g = gt[best]
            bw = np.maximum(kk[:, 2] - kk[:, 0], 1) if False else np.maximum(boxes[kk, 2] - boxes[kk, 0], 1)
            bh = np.maximum(boxes[kk, 3] - boxes[kk, 1], 1)
            T[:len(pi), 0] = (g[:, 0] - boxes[kk, 0]) / bw
            T[:len(pi), 1] = (g[:, 1] - boxes[kk, 1]) / bh
            T[:len(pi), 2] = np.log(np.maximum(g[:, 2] - g[:, 0], 1) / bw)
            T[:len(pi), 3] = np.log(np.maximum(g[:, 3] - g[:, 1], 1) / bh)
            M[:len(pi)] = True
        Ts.append(T); Ms.append(M)
        # ground-truth boxes as extra positives
        if len(gt):
            reg = gt[~dif]
            if len(reg):
                Xg = _features(img, reg)
                Yg = np.full((len(reg), NC), -1.0, np.float32)
                for j, c in enumerate(cls[~dif]):
                    Yg[j, int(c)] = 1.0
                Xs.append(Xg); Ys.append(Yg)
                Ts.append(np.zeros((len(reg), 4), np.float32)); Ms.append(np.zeros(len(reg), bool))
    if not Xs:
        return (np.zeros((0, 1), np.float32), np.zeros((0, NC), np.float32),
                np.zeros((0, 4), np.float32), np.zeros(0, bool))
    return np.concatenate(Xs, 0), np.concatenate(Ys, 0), np.concatenate(Ts, 0), np.concatenate(Ms, 0)

def test_chunk(args):
    paths, model = args
    cfg = _G['cfg']
    W = model['W']; mu = model['mu']; sd = model['sd']; WB = model.get('WB')
    Ws = model.get('Ws'); cache = model.get('cache')
    FS = _G.get('forests')
    out = []
    pend = []
    for p in paths:
        key = os.path.splitext(os.path.basename(p))[0]
        img, boxes = _prep(path=p)
        if img is None: continue
        H, Wd = img.shape[:2]
        if len(boxes) == 0: continue
        X = _features(img, boxes)
        Xs = (X - mu) / sd
        Sb = np.concatenate([Xs, np.ones((len(Xs), 1), np.float32)], 1)
        S = Sb @ W
        delta = Sb @ WB if WB is not None else None
        if cache is not None:
            SS = np.concatenate([Sb @ w for w in Ws], 1) if Ws is not None else S
            np.savez(os.path.join(cache, key + '.npz'), boxes=boxes.astype(np.float32),
                     S=SS.astype(np.float32),
                     delta=(delta if delta is not None else np.zeros((len(boxes), 4), np.float32)).astype(np.float32))
        if WB is not None and cfg['use_bbox']:
            bb = apply_bbox_all(boxes, delta)
        else:
            bb = boxes
        bb[:, 0] = np.clip(bb[:, 0], 0, Wd - 1); bb[:, 1] = np.clip(bb[:, 1], 0, H - 1)
        bb[:, 2] = np.clip(bb[:, 2], 1, Wd); bb[:, 3] = np.clip(bb[:, 3], 1, H)
        if FS is not None:
            pend.append((key, boxes, bb, X, S, delta))
        else:
            for c in range(NC):
                s = S[:, c]
                k = min(cfg['topk'] * 3, len(s))
                idx = np.argpartition(-s, k - 1)[:k]
                idx = idx[np.argsort(-s[idx], kind='stable')]
                keep = nms(bb[idx], s[idx], cfg['nms_thr'])[:cfg['topk']]
                for i in idx[keep]:
                    out.append((key, c, float(s[i]), bb[i, 0], bb[i, 1], bb[i, 2], bb[i, 3]))
    if FS is not None and pend:
        out.extend(_forest_finish(pend, FS, cfg))
    return out

def _forest_finish(pend, FS, cfg):
    from forest import score_batch
    K = cfg['topK']
    Xb = np.concatenate([p[3] for p in pend], 0)
    offs = np.cumsum([0] + [len(p[3]) for p in pend])
    idx_by_class = []; counts = []
    for c in range(NC):
        ii = []; cnt = []
        for j, p in enumerate(pend):
            s = p[4][:, c]
            k = min(K, len(s))
            idx = np.argpartition(-s, k - 1)[:k]
            ii.append(idx + offs[j]); cnt.append(k)
        idx_by_class.append(np.concatenate(ii, 0)); counts.append(cnt)
    sc = score_batch(FS, Xb, idx_by_class)
    out = []
    for c in range(NC):
        start = 0
        for j, p in enumerate(pend):
            k = counts[c][j]
            idx = idx_by_class[c][start:start + k] - offs[j]
            s = sc[c][start:start + k] + 1e-4 * p[4][idx, c]
            start += k
            b = p[2][idx]
            o = np.argsort(-s, kind='stable')
            keep = nms(b[o], s[o], cfg['nms_thr'])[:cfg['topk']]
            for t in keep:
                q = o[t]
                out.append((p[0], c, float(s[q]), b[q, 0], b[q, 1], b[q, 2], b[q, 3]))
    return out

def apply_bbox_all(boxes, delta):
    from model import apply_bbox
    return apply_bbox(boxes, delta)
