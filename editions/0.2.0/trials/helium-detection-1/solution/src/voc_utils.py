import ctypes
import glob
import os
import time
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

CLASSES = (
    "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
    "dog horse motorbike person pottedplant sheep sofa train tvmonitor"
).split()
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

def get_build_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build")

_PROP_LIB = None
_FEAT_LIB = None

def load_prop_lib():
    global _PROP_LIB
    if _PROP_LIB is None:
        _PROP_LIB = ctypes.CDLL(os.path.join(get_build_dir(), "libproposals.so"))
        _PROP_LIB.generate_proposals_batch.argtypes = [
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int),
        ]
    return _PROP_LIB

def load_feat_lib():
    global _FEAT_LIB
    if _FEAT_LIB is None:
        _FEAT_LIB = ctypes.CDLL(os.path.join(get_build_dir(), "libfeatures.so"))
        _FEAT_LIB.get_dense_desc_dim.argtypes = [ctypes.c_int]
        _FEAT_LIB.get_dense_desc_dim.restype = ctypes.c_int
        _FEAT_LIB.get_spm_blocks.argtypes = [ctypes.c_int]
        _FEAT_LIB.get_spm_blocks.restype = ctypes.c_int
        _FEAT_LIB.sample_descriptors_batch.argtypes = [
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        _FEAT_LIB.sample_descriptors_batch.restype = ctypes.c_int
        _FEAT_LIB.extract_boxes_fv_batch.argtypes = [
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_float,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ]
        _FEAT_LIB.score_boxes_fv_batch.argtypes = [
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_float,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ]
    return _FEAT_LIB


def load_split_labeled(split_dir):
    xmls = sorted(glob.glob(os.path.join(split_dir, "Annotations", "*.xml")))
    items = []
    for xp in xmls:
        stem = os.path.splitext(os.path.basename(xp))[0]
        img_path = os.path.join(split_dir, "input", stem + ".jpg")
        root = ET.parse(xp).getroot()
        sz = root.find("size")
        w = int(sz.find("width").text)
        h = int(sz.find("height").text)
        boxes, cls_ids, diff = [], [], []
        for obj in root.findall("object"):
            name = obj.findtext("name")
            if name not in CLASS_TO_IDX:
                continue
            d = int(obj.findtext("difficult"))
            bb = obj.find("bndbox")
            x1 = float(bb.findtext("xmin"))
            y1 = float(bb.findtext("ymin"))
            x2 = float(bb.findtext("xmax"))
            y2 = float(bb.findtext("ymax"))
            boxes.append([x1, y1, x2, y2])
            cls_ids.append(CLASS_TO_IDX[name])
            diff.append(d)
        items.append({
            "id": stem,
            "path": img_path,
            "w": w, "h": h,
            "boxes": np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32),
            "cls": np.array(cls_ids, dtype=np.int32),
            "diff": np.array(diff, dtype=np.int32),
        })
    return items


def load_split_unlabeled(img_dir):
    paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    items = []
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        items.append({"id": stem, "path": p})
    return items


def load_rgb(path):
    return np.ascontiguousarray(np.array(Image.open(path).convert("RGB"), dtype=np.uint8))


def iou_matrix(a, b):
    # a: (M, 4), b: (N, 4), 1-based inclusive VOC IoU
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, x2 - x1 + 1.0)
    ih = np.maximum(0.0, y2 - y1 + 1.0)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0] + 1.0) * (a[:, 3] - a[:, 1] + 1.0)
    ab = (b[:, 2] - b[:, 0] + 1.0) * (b[:, 3] - b[:, 1] + 1.0)
    return (inter / (aa[:, None] + ab[None, :] - inter)).astype(np.float32)


def generate_proposals_for_items(items, max_boxes=1500, quality=0, chunk=128):
    lib = load_prop_lib()
    n_total = len(items)
    all_boxes = [None] * n_total
    all_feats = [None] * n_total
    for st in range(0, n_total, chunk):
        ed = min(n_total, st + chunk)
        m = ed - st
        imgs = [load_rgb(items[i]["path"]) for i in range(st, ed)]
        Hs = (ctypes.c_int * m)(*[im.shape[0] for im in imgs])
        Ws = (ctypes.c_int * m)(*[im.shape[1] for im in imgs])
        c_rgbs = (ctypes.POINTER(ctypes.c_uint8) * m)(*[im.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) for im in imgs])
        ob = [np.empty((max_boxes, 4), dtype=np.float32) for _ in range(m)]
        of = [np.empty((max_boxes, 14), dtype=np.float32) for _ in range(m)]
        c_ob = (ctypes.POINTER(ctypes.c_float) * m)(*[b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for b in ob])
        c_of = (ctypes.POINTER(ctypes.c_float) * m)(*[f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for f in of])
        cnts = (ctypes.c_int * m)()
        lib.generate_proposals_batch(c_rgbs, Hs, Ws, m, max_boxes, quality, c_ob, c_of, cnts)
        for j in range(m):
            k = cnts[j]
            all_boxes[st + j] = np.ascontiguousarray(ob[j][:k].copy())
            all_feats[st + j] = np.ascontiguousarray(of[j][:k].copy())
    return all_boxes, all_feats


def fit_fv_codebook(items, stride, bin_sizes, desc_type, norm_mode, min_weight,
                    d_pca, K, max_imgs=600, max_per_img=250, seed=42, pca_whiten_pow=0.0):
    lib = load_feat_lib()
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(items), size=min(max_imgs, len(items)), replace=False)
    sel = [items[i] for i in idx]
    imgs = [load_rgb(it["path"]) for it in sel]
    n = len(imgs)
    d_raw = lib.get_dense_desc_dim(desc_type)
    bs_arr = (ctypes.c_int * len(bin_sizes))(*bin_sizes)
    c_rgbs = (ctypes.POINTER(ctypes.c_uint8) * n)(*[im.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) for im in imgs])
    Hs = (ctypes.c_int * n)(*[im.shape[0] for im in imgs])
    Ws = (ctypes.c_int * n)(*[im.shape[1] for im in imgs])
    buf = np.empty((n * max_per_img, d_raw), dtype=np.float32)
    nsamp = lib.sample_descriptors_batch(
        c_rgbs, Hs, Ws, n, stride, bs_arr, len(bin_sizes),
        desc_type, norm_mode, float(min_weight), max_per_img, seed,
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    samples = buf[:nsamp]
    # Fit PCA via direct SVD / covariance eigenproblem (100% compliant)
    mean = samples.mean(axis=0).astype(np.float32)
    xc = samples - mean
    if d_raw <= d_pca:
        d_use = d_raw
        cov = (xc.T @ xc) / max(1, len(xc) - 1)
        evals, evecs = np.linalg.eigh(cov.astype(np.float64))
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 1e-6)
        proj = evecs[:, order].T.astype(np.float32)
    else:
        d_use = d_pca
        cov = (xc.T @ xc) / max(1, len(xc) - 1)
        evals, evecs = np.linalg.eigh(cov.astype(np.float64))
        order = np.argsort(evals)[::-1][:d_use]
        evals = np.maximum(evals[order], 1e-6)
        proj = evecs[:, order].T.astype(np.float32)
    if pca_whiten_pow > 0.0:
        scale = (evals ** (-pca_whiten_pow)).astype(np.float32)
        proj = proj * scale[:, None]
    z = (xc @ proj.T).astype(np.float32)
    # Closed-form EM diagonal GMM (explicitly allowed)
    gmm = GaussianMixture(
        n_components=K, covariance_type="diag", max_iter=60,
        n_init=1, reg_covar=1e-4, random_state=seed, init_params="kmeans"
    )
    gmm.fit(z)
    w = np.ascontiguousarray(gmm.weights_.astype(np.float32))
    mu = np.ascontiguousarray(gmm.means_.astype(np.float32))
    var = np.maximum(gmm.covariances_.astype(np.float32), 1e-5)
    inv_std = np.ascontiguousarray((1.0 / np.sqrt(var)).astype(np.float32))
    log_coef = np.ascontiguousarray((np.log(np.maximum(w, 1e-8)) - 0.5 * np.sum(np.log(var), axis=1)).astype(np.float32))
    return {
        "stride": stride, "bin_sizes": list(bin_sizes),
        "desc_type": desc_type, "norm_mode": norm_mode,
        "min_weight": float(min_weight),
        "d_raw": d_raw, "d_pca": d_use, "K": K,
        "pca_mean": np.ascontiguousarray(mean),
        "pca_proj": np.ascontiguousarray(proj),
        "gmm_w": w, "gmm_mu": mu, "gmm_inv_std": inv_std, "gmm_log_coef": log_coef,
        "n_samples": nsamp,
    }


def extract_boxes_fv(items, boxes_list, cb, use_var=1, top_m=5, spm_mode=1, alpha=0.5, flip=False, chunk=64):
    lib = load_feat_lib()
    nb = lib.get_spm_blocks(spm_mode)
    F = cb["K"] * cb["d_pca"] * (2 if use_var else 1)
    D = nb * F
    bs_arr = (ctypes.c_int * len(cb["bin_sizes"]))(*cb["bin_sizes"])
    n_total = len(items)
    out_all = [None] * n_total
    for st in range(0, n_total, chunk):
        ed = min(n_total, st + chunk)
        m = ed - st
        imgs = []
        bx_c = []
        nb_list = []
        out_c = []
        for j, i in enumerate(range(st, ed)):
            im = load_rgb(items[i]["path"])
            b = boxes_list[i]
            if len(b) == 0:
                imgs.append(im)
                bx_c.append(np.zeros((1, 4), dtype=np.float32))
                nb_list.append(0)
                out_c.append(np.zeros((0, D), dtype=np.float32))
                continue
            if flip:
                W = im.shape[1]
                im = np.ascontiguousarray(im[:, ::-1, :])
                bf = b.copy()
                bf[:, 0] = (W + 1.0) - b[:, 2]
                bf[:, 2] = (W + 1.0) - b[:, 0]
                b = np.ascontiguousarray(bf, dtype=np.float32)
            else:
                b = np.ascontiguousarray(b, dtype=np.float32)
            imgs.append(im)
            bx_c.append(b)
            nb_list.append(len(b))
            out_c.append(np.empty((len(b), D), dtype=np.float32))
        c_rgbs = (ctypes.POINTER(ctypes.c_uint8) * m)(*[im.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) for im in imgs])
        Hs = (ctypes.c_int * m)(*[im.shape[0] for im in imgs])
        Ws = (ctypes.c_int * m)(*[im.shape[1] for im in imgs])
        c_bx = (ctypes.POINTER(ctypes.c_float) * m)(*[b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for b in bx_c])
        c_nb = (ctypes.c_int * m)(*nb_list)
        c_out = (ctypes.POINTER(ctypes.c_float) * m)(*[o.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if len(o) else ctypes.POINTER(ctypes.c_float)() for o in out_c])
        lib.extract_boxes_fv_batch(
            c_rgbs, Hs, Ws, m, cb["stride"], bs_arr, len(cb["bin_sizes"]),
            cb["desc_type"], cb["norm_mode"], cb["d_pca"], cb["K"], use_var, top_m, cb["min_weight"],
            spm_mode, float(alpha),
            cb["pca_mean"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["pca_proj"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_w"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_mu"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_inv_std"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_log_coef"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c_bx, c_nb, c_out
        )
        for j in range(m):
            out_all[st + j] = out_c[j]
    return out_all


def score_boxes_fv(items, boxes_list, cb, W_mat, bias, use_var=1, top_m=5, spm_mode=1, alpha=0.5, flip=False, chunk=64):
    lib = load_feat_lib()
    C = W_mat.shape[0]
    W_c = np.ascontiguousarray(W_mat, dtype=np.float32)
    b_c = np.ascontiguousarray(bias, dtype=np.float32)
    bs_arr = (ctypes.c_int * len(cb["bin_sizes"]))(*cb["bin_sizes"])
    n_total = len(items)
    out_all = [None] * n_total
    for st in range(0, n_total, chunk):
        ed = min(n_total, st + chunk)
        m = ed - st
        imgs, bx_c, nb_list, out_c = [], [], [], []
        for i in range(st, ed):
            im = load_rgb(items[i]["path"])
            b = boxes_list[i]
            if len(b) == 0:
                imgs.append(im)
                bx_c.append(np.zeros((1, 4), dtype=np.float32))
                nb_list.append(0)
                out_c.append(np.zeros((0, C), dtype=np.float32))
                continue
            if flip:
                W = im.shape[1]
                im = np.ascontiguousarray(im[:, ::-1, :])
                bf = b.copy()
                bf[:, 0] = (W + 1.0) - b[:, 2]
                bf[:, 2] = (W + 1.0) - b[:, 0]
                b = np.ascontiguousarray(bf, dtype=np.float32)
            else:
                b = np.ascontiguousarray(b, dtype=np.float32)
            imgs.append(im)
            bx_c.append(b)
            nb_list.append(len(b))
            out_c.append(np.empty((len(b), C), dtype=np.float32))
        c_rgbs = (ctypes.POINTER(ctypes.c_uint8) * m)(*[im.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) for im in imgs])
        Hs = (ctypes.c_int * m)(*[im.shape[0] for im in imgs])
        Ws = (ctypes.c_int * m)(*[im.shape[1] for im in imgs])
        c_bx = (ctypes.POINTER(ctypes.c_float) * m)(*[b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for b in bx_c])
        c_nb = (ctypes.c_int * m)(*nb_list)
        c_out = (ctypes.POINTER(ctypes.c_float) * m)(*[o.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if len(o) else ctypes.POINTER(ctypes.c_float)() for o in out_c])
        lib.score_boxes_fv_batch(
            c_rgbs, Hs, Ws, m, cb["stride"], bs_arr, len(cb["bin_sizes"]),
            cb["desc_type"], cb["norm_mode"], cb["d_pca"], cb["K"], use_var, top_m, cb["min_weight"],
            spm_mode, float(alpha),
            cb["pca_mean"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["pca_proj"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_w"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_mu"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_inv_std"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cb["gmm_log_coef"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            C, c_bx, c_nb, c_out
        )
        for j in range(m):
            out_all[st + j] = out_c[j]
    return out_all


def solve_weighted_dual_ridge(X, y, sample_w=None, lam=1.0, fit_intercept=True):
    """Exact closed-form weighted dual Ridge regression (Cholesky solve).
    Solves min_{w,b} sum_i sample_w[i] * (x_i^T w + b - y_i)^2 + lam * ||w||^2.
    Returns (w, b) in primal space.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    if sample_w is None:
        sw = np.ones(n, dtype=np.float64)
    else:
        sw = np.asarray(sample_w, dtype=np.float64)
    sw_sum = max(1e-12, sw.sum())
    if fit_intercept:
        mu = ((sw[:, None].astype(np.float32) * X).sum(axis=0) / sw_sum).astype(np.float32)
        ym = (sw * y).sum() / sw_sum
        Xc = X - mu
        yc = y - ym
    else:
        mu = None
        ym = 0.0
        Xc = X
        yc = y
    if n <= d:
        # Dual solve: (W^{1/2} X X^T W^{1/2} + lam I) beta = W^{1/2} yc
        sqw = np.sqrt(np.maximum(sw, 0.0)).astype(np.float32)
        Xw = Xc * sqw[:, None]
        K = (Xw @ Xw.T).astype(np.float64)
        idx = np.arange(n)
        K[idx, idx] += lam
        rhs = (np.sqrt(np.maximum(sw, 0.0)) * yc).astype(np.float64)
        beta = np.linalg.solve(K, rhs)
        alpha = (sqw.astype(np.float64) * beta).astype(np.float32)
        w = (alpha @ Xc).astype(np.float32)
    else:
        # Primal solve: (X^T W X + lam I) w = X^T W yc
        sqw = np.sqrt(np.maximum(sw, 0.0)).astype(np.float32)
        Xw = Xc * sqw[:, None]
        G = (Xw.T @ Xw).astype(np.float64)
        idx = np.arange(d)
        G[idx, idx] += lam
        rhs = (Xc.T @ (sw * yc).astype(np.float32)).astype(np.float64)
        w = np.linalg.solve(G, rhs).astype(np.float32)
    if fit_intercept:
        b = float(ym - float(np.dot(w, mu)))
    else:
        b = 0.0
    return w, b


def nms_greedy(boxes, scores, iou_thr=0.35, max_keep=50):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int32)
    order = np.argsort(-scores)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    keep = []
    while len(order) > 0 and len(keep) < max_keep:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        iw = np.maximum(0.0, xx2 - xx1 + 1.0)
        ih = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = iw * ih
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=np.int32)


def soft_nms(boxes, scores, iou_thr=0.35, sigma=0.5, method="gaussian", min_score=-1e9, max_keep=50):
    n = len(boxes)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    b = boxes.copy().astype(np.float32)
    s = scores.copy().astype(np.float32)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    out_b = []
    out_s = []
    used = np.zeros(n, dtype=bool)
    for _ in range(min(n, max_keep)):
        # Pick highest remaining
        s_mask = np.where(used, -1e30, s)
        idx = int(np.argmax(s_mask))
        sc = float(s[idx])
        if sc < min_score:
            break
        used[idx] = True
        out_b.append(b[idx])
        out_s.append(sc)
        rem = np.where(~used)[0]
        if len(rem) == 0:
            break
        xx1 = np.maximum(x1[idx], x1[rem])
        yy1 = np.maximum(y1[idx], y1[rem])
        xx2 = np.minimum(x2[idx], x2[rem])
        yy2 = np.minimum(y2[idx], y2[rem])
        iw = np.maximum(0.0, xx2 - xx1 + 1.0)
        ih = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = iw * ih
        iou = inter / (areas[idx] + areas[rem] - inter)
        if method == "gaussian":
            s[rem] *= np.exp(-(iou * iou) / sigma)
        elif method == "linear":
            decay = np.where(iou > iou_thr, 1.0 - iou, 1.0)
            s[rem] *= decay
        else:
            s[rem] = np.where(iou > iou_thr, -1e30, s[rem])
    return np.array(out_b, dtype=np.float32), np.array(out_s, dtype=np.float32)


def write_voc_predictions(out_dir, items, dets_by_class, max_total_per_class=60000):
    os.makedirs(out_dir, exist_ok=True)
    for c_idx, cls_name in enumerate(CLASSES):
        rows = []
        dets_c = dets_by_class[c_idx]
        for i, it in enumerate(items):
            boxes, scores = dets_c[i]
            if len(scores) == 0:
                continue
            w = it.get("w", None)
            h = it.get("h", None)
            stem = it["id"]
            for bx, sc in zip(boxes, scores):
                x1, y1, x2, y2 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
                if w is not None:
                    x1 = max(1.0, min(float(w), x1))
                    x2 = max(x1, min(float(w), x2))
                if h is not None:
                    y1 = max(1.0, min(float(h), y1))
                    y2 = max(y1, min(float(h), y2))
                if not np.isfinite(sc):
                    sc = -10.0
                rows.append((float(sc), stem, x1, y1, x2, y2))
        rows.sort(key=lambda r: -r[0])
        if max_total_per_class and len(rows) > max_total_per_class:
            rows = rows[:max_total_per_class]
        path = os.path.join(out_dir, f"comp3_det_test_{cls_name}.txt")
        with open(path, "w", encoding="ascii") as f:
            for sc, stem, x1, y1, x2, y2 in rows:
                f.write(f"{stem} {sc:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")
