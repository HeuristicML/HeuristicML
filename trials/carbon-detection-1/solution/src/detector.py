import argparse
import ctypes
import glob
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.linalg
from PIL import Image
from threadpoolctl import threadpool_limits

CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)


class NativeVision:
    def __init__(self, build_dir: str):
        self.prop_lib = ctypes.CDLL(os.path.join(build_dir, "libproposals.so"))
        self.prop_lib.extract_proposals.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_float),
        ]
        self.prop_lib.extract_proposals.restype = ctypes.c_int

        self.feat_lib = ctypes.CDLL(os.path.join(build_dir, "libfeatures.so"))
        self.feat_lib.get_template_dim.restype = ctypes.c_int
        self.template_dim = int(self.feat_lib.get_template_dim())

        self.feat_lib.extract_box_templates.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_float),
        ]

    def extract_proposals(self, rgb: np.ndarray, max_props: int = 1800, dedup_iou: float = 0.92) -> np.ndarray:
        H, W, _ = rgb.shape
        out = np.empty((max_props, 4), dtype=np.float32)
        n = self.prop_lib.extract_proposals(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            H, W, max_props, ctypes.c_float(dedup_iou),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out[:n].copy()

    def extract_templates(self, rgb: np.ndarray, boxes: np.ndarray, also_flip: bool = False):
        H, W, _ = rgb.shape
        boxes = np.ascontiguousarray(boxes, dtype=np.float32)
        n = boxes.shape[0]
        feats = np.empty((n, self.template_dim), dtype=np.float32)
        if n == 0:
            return (feats, feats.copy()) if also_flip else feats
        if also_flip:
            feats_flip = np.empty((n, self.template_dim), dtype=np.float32)
            self.feat_lib.extract_box_templates(
                rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), H, W,
                boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n,
                feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1,
                feats_flip.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return feats, feats_flip
        else:
            self.feat_lib.extract_box_templates(
                rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), H, W,
                boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n,
                feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0, None,
            )
            return feats


def load_rgb(path: str) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    return np.ascontiguousarray(np.array(im, dtype=np.uint8))


def parse_voc_xml(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    sz = root.find("size")
    W = int(sz.find("width").text)
    H = int(sz.find("height").text)
    reg_boxes, reg_cls = [], []
    diff_boxes, diff_cls = [], []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLS_TO_IDX:
            continue
        c = CLS_TO_IDX[name]
        diff_el = obj.find("difficult")
        diff = int(diff_el.text) if diff_el is not None else 0
        bb = obj.find("bndbox")
        box = [
            float(bb.find("xmin").text),
            float(bb.find("ymin").text),
            float(bb.find("xmax").text),
            float(bb.find("ymax").text),
        ]
        if diff:
            diff_boxes.append(box)
            diff_cls.append(c)
        else:
            reg_boxes.append(box)
            reg_cls.append(c)
    return {
        "W": W,
        "H": H,
        "reg_boxes": np.array(reg_boxes, dtype=np.float32).reshape(-1, 4),
        "reg_cls": np.array(reg_cls, dtype=np.int32),
        "diff_boxes": np.array(diff_boxes, dtype=np.float32).reshape(-1, 4),
        "diff_cls": np.array(diff_cls, dtype=np.int32),
    }


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0] + 1.0) * (boxes_a[:, 3] - boxes_a[:, 1] + 1.0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0] + 1.0) * (boxes_b[:, 3] - boxes_b[:, 1] + 1.0)
    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1 + 1.0)
    ih = np.maximum(0.0, iy2 - iy1 + 1.0)
    inter = iw * ih
    return inter / np.maximum(1e-6, area_a[:, None] + area_b[None, :] - inter)


def scene_boxes_for_image(H: int, W: int) -> np.ndarray:
    return np.array([
        [1.0, 1.0, float(W), float(H)],
        [1.0, 1.0, float(W), max(8.0, 0.55 * H)],
        [1.0, max(1.0, 0.45 * H), float(W), float(H)],
        [max(1.0, 0.15 * W), max(1.0, 0.15 * H), min(float(W), 0.85 * W), min(float(H), 0.85 * H)],
    ], dtype=np.float32)


def extract_scene_from_templates(fo_scene: np.ndarray, ff_scene: np.ndarray) -> np.ndarray:
    f_sym = 0.5 * (fo_scene + ff_scene)
    desc = f_sym.reshape(-1)
    nrm = np.linalg.norm(desc) + 1e-6
    return (desc / nrm).astype(np.float32)


def voc_ap_11pt(scores: np.ndarray, labels: np.ndarray, n_pos: int) -> float:
    if n_pos <= 0 or scores.shape[0] == 0:
        return 0.0
    order = np.argsort(-scores)
    tp = (labels[order] > 0).astype(np.float64)
    fp = (labels[order] <= 0).astype(np.float64)
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    rec = tp_cum / float(n_pos)
    prec = tp_cum / np.maximum(1e-9, tp_cum + fp_cum)
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 11):
        mask = rec >= t
        p = float(np.max(prec[mask])) if np.any(mask) else 0.0
        ap += p / 11.0
    return ap


def fit_global_scene_classifier(X_scene: np.ndarray, Y_img: np.ndarray, Y_ign: np.ndarray, seed: int = 42):
    """
    Closed-form Dual Kernel Ridge (RBF + Linear kernel on scene descriptor) with 5-fold CV tuning per class.
    Zero gradient descent: purely direct Cholesky solves!
    """
    N, D = X_scene.shape
    # Since X_scene rows are unit L2-normalized, ||x - y||^2 = 2 - 2 x.y!
    S_lin = (X_scene @ X_scene.T).astype(np.float64)
    dist2 = np.maximum(0.0, 2.0 - 2.0 * S_lin)
    # Multi-bandwidth RBF + linear kernel for strong non-linear scene recognition!
    K_all = 0.45 * S_lin + 0.55 * np.exp(-dist2 / 1.1) + 0.08

    rng = np.random.RandomState(seed)
    perm = rng.permutation(N)
    folds = np.array_split(perm, 5)

    lam_grid = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    oof_preds = np.zeros((N, NUM_CLASSES), dtype=np.float32)
    oof_by_lam = {lam: np.zeros((N, NUM_CLASSES), dtype=np.float32) for lam in lam_grid}

    # Map targets to {0, 1} for well-calibrated probability outputs in [0, 1]!
    Y01 = (Y_img > 0).astype(np.float64)

    for fold_idx in range(5):
        va = folds[fold_idx]
        tr_mask = np.ones(N, dtype=bool)
        tr_mask[va] = False
        tr = np.where(tr_mask)[0]

        K_tr = K_all[np.ix_(tr, tr)]
        K_va = K_all[np.ix_(va, tr)]
        Y_tr = Y01[tr]

        for lam in lam_grid:
            A = K_tr + np.eye(len(tr), dtype=np.float64) * lam
            alpha = scipy.linalg.solve(A, Y_tr, assume_a="pos")
            oof_by_lam[lam][va] = (K_va @ alpha).astype(np.float32)

    alpha_models = []
    tr_idx_models = []
    best_lams = []
    img_aps = []

    for c in range(NUM_CLASSES):
        valid = Y_ign[:, c] == 0
        y_c = Y01[valid, c]
        n_pos = int(np.sum(y_c > 0.5))
        best_ap = -1.0
        best_lam = 1.0
        for lam in lam_grid:
            ap = voc_ap_11pt(oof_by_lam[lam][valid, c], y_c, n_pos)
            if ap > best_ap:
                best_ap = ap
                best_lam = lam
        best_lams.append(best_lam)
        img_aps.append(best_ap * 100.0)
        oof_preds[:, c] = oof_by_lam[best_lam][:, c]

        tr_c = np.where(valid)[0]
        A_c = K_all[np.ix_(tr_c, tr_c)] + np.eye(len(tr_c), dtype=np.float64) * best_lam
        alpha_c = scipy.linalg.solve(A_c, Y01[tr_c, c], assume_a="pos").astype(np.float32)
        alpha_models.append(alpha_c)
        tr_idx_models.append(tr_c)

    print(f"[GlobalScene] 5-fold CV image classification mAP: {np.mean(img_aps):.2f}% (median lam={np.median(best_lams)})")
    scene_model = {
        "X_train": X_scene,
        "alphas": alpha_models,
        "tr_indices": tr_idx_models,
    }
    return scene_model, oof_preds


def predict_global_scene_one(scene_model, x_sc: np.ndarray) -> np.ndarray:
    S_lin = scene_model["X_train"] @ x_sc  # (N_train,)
    dist2 = np.maximum(0.0, 2.0 - 2.0 * S_lin)
    k_vec = 0.45 * S_lin + 0.55 * np.exp(-dist2 / 1.1) + 0.08
    out = np.zeros(NUM_CLASSES, dtype=np.float32)
    for c in range(NUM_CLASSES):
        tr_c = scene_model["tr_indices"][c]
        out[c] = float(k_vec[tr_c] @ scene_model["alphas"][c])
    return out


def greedy_nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, max_keep: int) -> np.ndarray:
    if boxes.shape[0] == 0:
        return np.empty(0, dtype=np.int32)
    order = np.argsort(-scores)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    keep = []
    for idx in order:
        if len(keep) >= max_keep:
            break
        if len(keep) > 0:
            k_arr = np.array(keep, dtype=np.int32)
            ix1 = np.maximum(x1[idx], x1[k_arr])
            iy1 = np.maximum(y1[idx], y1[k_arr])
            ix2 = np.minimum(x2[idx], x2[k_arr])
            iy2 = np.minimum(y2[idx], y2[k_arr])
            inter = np.maximum(0.0, ix2 - ix1 + 1.0) * np.maximum(0.0, iy2 - iy1 + 1.0)
            iou = inter / np.maximum(1e-6, areas[idx] + areas[k_arr] - inter)
            if np.any(iou > iou_thr):
                continue
        keep.append(idx)
    return np.array(keep, dtype=np.int32)


def box_voting_nms(boxes: np.ndarray, scores: np.ndarray, nms_thr: float = 0.43, vote_thr: float = 0.65, max_det: int = 25):
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32)
    order = np.argsort(-scores)
    boxes_s = boxes[order].copy()
    scores_s = scores[order].copy()
    N = boxes_s.shape[0]
    suppressed = np.zeros(N, dtype=bool)
    areas = (boxes_s[:, 2] - boxes_s[:, 0] + 1.0) * (boxes_s[:, 3] - boxes_s[:, 1] + 1.0)

    min_s = float(np.min(scores_s))
    out_boxes = []
    out_scores = []

    for i in range(N):
        if suppressed[i]:
            continue
        if len(out_boxes) >= max_det:
            break
        rem = np.where(~suppressed[i:])[0] + i
        ix1 = np.maximum(boxes_s[i, 0], boxes_s[rem, 0])
        iy1 = np.maximum(boxes_s[i, 1], boxes_s[rem, 1])
        ix2 = np.minimum(boxes_s[i, 2], boxes_s[rem, 2])
        iy2 = np.minimum(boxes_s[i, 3], boxes_s[rem, 3])
        inter = np.maximum(0.0, ix2 - ix1 + 1.0) * np.maximum(0.0, iy2 - iy1 + 1.0)
        ious = inter / np.maximum(1e-6, areas[i] + areas[rem] - inter)

        vote_mask = ious >= vote_thr
        vote_idx = rem[vote_mask]
        w = np.maximum(1e-3, scores_s[vote_idx] - min_s + 0.05) ** 2
        voted_box = np.sum(boxes_s[vote_idx] * w[:, None], axis=0) / np.sum(w)

        support_bonus = 0.012 * np.log1p(float(len(vote_idx) - 1))
        out_boxes.append(voted_box)
        out_scores.append(float(scores_s[i]) + support_bonus)

        sup_idx = rem[ious > nms_thr]
        suppressed[sup_idx] = True

    return np.array(out_boxes, dtype=np.float32), np.array(out_scores, dtype=np.float32)


def solve_per_class_weighted_ridge(
    G_base: np.ndarray,
    X_pos_list,
    y_pos_list,
    w_pos_list,
    X_ign_list,
    w_ign_orig_list,
    lam_per_class: np.ndarray,
):
    P = G_base.shape[0]
    W_det = np.zeros((P, NUM_CLASSES), dtype=np.float32)
    diag_idx = np.arange(P)

    for c in range(NUM_CLASSES):
        Gc = G_base.copy()
        if len(X_ign_list[c]) > 0:
            Xi = X_ign_list[c].astype(np.float32)
            wi = np.sqrt(w_ign_orig_list[c].astype(np.float32))[:, None]
            Xiw = Xi * wi
            Gc -= (Xiw.T @ Xiw).astype(np.float64)

        Xp = X_pos_list[c].astype(np.float32)
        yp = y_pos_list[c].astype(np.float64)
        wp = w_pos_list[c].astype(np.float64)

        Xpw = Xp * np.sqrt(wp).astype(np.float32)[:, None]
        Gc += (Xpw.T @ Xpw).astype(np.float64)
        Gc[diag_idx, diag_idx] += float(lam_per_class[c])
        rhs = Xp.T.astype(np.float64) @ (wp * yp)

        beta = scipy.linalg.solve(Gc, rhs, assume_a="pos")
        W_det[:, c] = beta.astype(np.float32)

    return W_det


def apply_bbox_deltas(boxes: np.ndarray, deltas: np.ndarray, H: int, W: int) -> np.ndarray:
    pw = np.maximum(1.0, boxes[:, 2] - boxes[:, 0] + 1.0)
    ph = np.maximum(1.0, boxes[:, 3] - boxes[:, 1] + 1.0)
    pcx = boxes[:, 0] + 0.5 * (pw - 1.0)
    pcy = boxes[:, 1] + 0.5 * (ph - 1.0)

    dx = np.clip(deltas[:, 0], -0.35, 0.35)
    dy = np.clip(deltas[:, 1], -0.35, 0.35)
    dw = np.clip(deltas[:, 2], -0.45, 0.45)
    dh = np.clip(deltas[:, 3], -0.45, 0.45)

    gcx = pcx + dx * pw
    gcy = pcy + dy * ph
    gw = pw * np.exp(dw)
    gh = ph * np.exp(dh)

    x1 = np.clip(gcx - 0.5 * (gw - 1.0), 1.0, float(W - 4))
    y1 = np.clip(gcy - 0.5 * (gh - 1.0), 1.0, float(H - 4))
    x2 = np.clip(gcx + 0.5 * (gw - 1.0), x1 + 4.0, float(W))
    y2 = np.clip(gcy + 0.5 * (gh - 1.0), y1 + 4.0, float(H))
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--build-dir", required=True)
    args = parser.parse_args()

    t_start = time.time()
    np.random.seed(42)
    nv = NativeVision(args.build_dir)
    P = nv.template_dim

    real_test = os.path.realpath(args.test_dir)
    if real_test.startswith("/data/dev") or os.environ.get("VAL_ONLY", "0") == "1":
        train_splits = ["/data/train"]
    else:
        train_splits = ["/data/train", "/data/dev"]
    print(f"[Config] Training splits: {train_splits}, Test dir: {args.test_dir}, Feature dim: {P}")

    records = []
    for sp in train_splits:
        ann_dir = os.path.join(sp, "Annotations")
        inp_dir = os.path.join(sp, "input")
        for fn in sorted(os.listdir(ann_dir)):
            if not fn.endswith(".xml"):
                continue
            stem = fn[:-4]
            img_path = os.path.join(inp_dir, f"{stem}.jpg")
            if not os.path.exists(img_path):
                continue
            ann = parse_voc_xml(os.path.join(ann_dir, fn))
            ann["img_path"] = img_path
            records.append(ann)

    N_train = len(records)
    print(f"[Data] Loaded {N_train} training annotation records.")

    Y_img = np.full((N_train, NUM_CLASSES), -1.0, dtype=np.float32)
    Y_ign = np.zeros((N_train, NUM_CLASSES), dtype=np.int32)
    cls_gt_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for i, rec in enumerate(records):
        present_reg = set(rec["reg_cls"].tolist())
        present_diff = set(rec["diff_cls"].tolist())
        for c in present_reg:
            Y_img[i, c] = 1.0
            cls_gt_counts[c] += int(np.sum(rec["reg_cls"] == c))
        for c in present_diff:
            if c not in present_reg:
                Y_ign[i, c] = 1

    print("[Stage 1] Extracting proposals & scene features on training images...")
    t0 = time.time()

    def extract_train_meta(idx):
        rec = records[idx]
        rgb = load_rgb(rec["img_path"])
        H, W, _ = rgb.shape
        props = nv.extract_proposals(rgb, max_props=1800, dedup_iou=0.92)
        sb = scene_boxes_for_image(H, W)
        fo_s, ff_s = nv.extract_templates(rgb, sb, also_flip=True)
        sc_desc = extract_scene_from_templates(fo_s, ff_s)
        return props, sc_desc

    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=4) as ex:
            meta_res = list(ex.map(extract_train_meta, range(N_train)))

    proposals_all = [r[0] for r in meta_res]
    X_scene = np.vstack([r[1] for r in meta_res])
    print(f"[Stage 1] Done in {time.time() - t0:.1f}s. Mean proposals/img: {np.mean([len(p) for p in proposals_all]):.1f}")

    scene_model, oof_scene = fit_global_scene_classifier(X_scene, Y_img, Y_ign, seed=42)

    print("[Stage 2] Building positive templates, box regression targets, and Pass-1 Gram matrix...")
    t0 = time.time()

    X_pos_list = [[] for _ in range(NUM_CLASSES)]
    y_pos_list = [[] for _ in range(NUM_CLASSES)]
    w_pos_list = [[] for _ in range(NUM_CLASSES)]

    X_reg_orig = [[] for _ in range(NUM_CLASSES)]
    X_reg_flip = [[] for _ in range(NUM_CLASSES)]
    T_reg_list = [[] for _ in range(NUM_CLASSES)]
    W_reg_list = [[] for _ in range(NUM_CLASSES)]

    X_ign_p1 = [[] for _ in range(NUM_CLASSES)]
    w_ign_p1 = [[] for _ in range(NUM_CLASSES)]

    G_base_p1 = np.zeros((P, P), dtype=np.float64)
    NEG_PER_IMG_P1 = 90

    med_cnt = float(np.median(cls_gt_counts))
    pos_cls_mult = np.clip((med_cnt / np.maximum(20.0, cls_gt_counts.astype(np.float64))) ** 0.35, 0.65, 1.8)

    batch_neg_X = []
    BATCH_ROWS = 18000

    def proc_p1_batch(start_i, end_i):
        def worker(i):
            rec = records[i]
            rgb = load_rgb(rec["img_path"])
            props = proposals_all[i]
            reg_b, reg_c = rec["reg_boxes"], rec["reg_cls"]
            dif_b, dif_c = rec["diff_boxes"], rec["diff_cls"]

            n_p = props.shape[0]
            iou_reg = compute_iou_matrix(props, reg_b)
            iou_dif = compute_iou_matrix(props, dif_b)

            max_iou_cls = np.zeros((n_p, NUM_CLASSES), dtype=np.float32)
            best_gt_idx = np.full((n_p, NUM_CLASSES), -1, dtype=np.int32)
            max_dif_cls = np.zeros((n_p, NUM_CLASSES), dtype=np.float32)

            for g_idx in range(len(reg_c)):
                c = reg_c[g_idx]
                col = iou_reg[:, g_idx]
                better = col > max_iou_cls[:, c]
                max_iou_cls[better, c] = col[better]
                best_gt_idx[better, c] = g_idx

            for d_idx in range(len(dif_c)):
                c = dif_c[d_idx]
                max_dif_cls[:, c] = np.maximum(max_dif_cls[:, c], iou_dif[:, d_idx])

            any_pos_mask = np.max(max_iou_cls, axis=1) >= 0.55
            pos_prop_idx = np.where(any_pos_mask)[0]

            rng_i = np.random.RandomState(10007 + i)
            cand_neg_idx = np.where(np.max(max_iou_cls, axis=1) < 0.45)[0]
            if len(cand_neg_idx) > NEG_PER_IMG_P1:
                sel_neg_idx = rng_i.choice(cand_neg_idx, size=NEG_PER_IMG_P1, replace=False)
            else:
                sel_neg_idx = cand_neg_idx

            n_gt = len(reg_b)
            n_pp = len(pos_prop_idx)
            n_sn = len(sel_neg_idx)
            all_b = np.vstack([
                reg_b if n_gt > 0 else np.zeros((0, 4), dtype=np.float32),
                props[pos_prop_idx] if n_pp > 0 else np.zeros((0, 4), dtype=np.float32),
                props[sel_neg_idx] if n_sn > 0 else np.zeros((0, 4), dtype=np.float32),
            ])
            fo, ff = nv.extract_templates(rgb, all_b, also_flip=True)
            return (
                reg_b, reg_c, fo[:n_gt], ff[:n_gt],
                pos_prop_idx, fo[n_gt:n_gt + n_pp], ff[n_gt:n_gt + n_pp],
                sel_neg_idx, fo[n_gt + n_pp:],
                max_iou_cls, best_gt_idx, max_dif_cls, props
            )

        with threadpool_limits(limits=1):
            with ThreadPoolExecutor(max_workers=4) as ex:
                return list(ex.map(worker, range(start_i, end_i)))

    STEP = 200
    for s_i in range(0, N_train, STEP):
        e_i = min(N_train, s_i + STEP)
        chunk_res = proc_p1_batch(s_i, e_i)
        for item in chunk_res:
            (reg_b, reg_c, gt_fo, gt_ff,
             pos_prop_idx, pp_fo, pp_ff,
             sel_neg_idx, sn_fo,
             max_iou_cls, best_gt_idx, max_dif_cls, props) = item

            for g_idx, c in enumerate(reg_c):
                w_gt = 4.5 * pos_cls_mult[c]
                X_pos_list[c].append(gt_fo[g_idx])
                X_pos_list[c].append(gt_ff[g_idx])
                y_pos_list[c].extend([1.0, 1.0])
                w_pos_list[c].extend([w_gt, w_gt])

            for k_local, p_idx in enumerate(pos_prop_idx):
                p_box = props[p_idx]
                pw = max(1.0, p_box[2] - p_box[0] + 1.0)
                ph = max(1.0, p_box[3] - p_box[1] + 1.0)
                pcx = p_box[0] + 0.5 * (pw - 1.0)
                pcy = p_box[1] + 0.5 * (ph - 1.0)

                for c in range(NUM_CLASSES):
                    iou_val = float(max_iou_cls[p_idx, c])
                    if iou_val >= 0.55:
                        g_idx = best_gt_idx[p_idx, c]
                        gb = reg_b[g_idx]
                        gw = max(1.0, gb[2] - gb[0] + 1.0)
                        gh = max(1.0, gb[3] - gb[1] + 1.0)
                        gcx = gb[0] + 0.5 * (gw - 1.0)
                        gcy = gb[1] + 0.5 * (gh - 1.0)
                        tx = (gcx - pcx) / pw
                        ty = (gcy - pcy) / ph
                        tw = np.log(gw / pw)
                        th = np.log(gh / ph)
                        X_reg_orig[c].append(pp_fo[k_local])
                        X_reg_flip[c].append(pp_ff[k_local])
                        T_reg_list[c].append([tx, ty, tw, th])
                        W_reg_list[c].append((iou_val - 0.45) ** 1.5)

                    if iou_val >= 0.60:
                        y_tar = ((iou_val - 0.35) / 0.65) ** 1.15
                        w_p = 1.6 * pos_cls_mult[c]
                        X_pos_list[c].append(pp_fo[k_local])
                        X_pos_list[c].append(pp_ff[k_local])
                        y_pos_list[c].extend([y_tar, y_tar])
                        w_pos_list[c].extend([w_p, w_p])

            if len(sel_neg_idx) > 0:
                batch_neg_X.append(sn_fo)
                for c in range(NUM_CLASSES):
                    ign_mask = (max_dif_cls[sel_neg_idx, c] >= 0.38) | (max_iou_cls[sel_neg_idx, c] >= 0.42)
                    if np.any(ign_mask):
                        X_ign_p1[c].append(sn_fo[ign_mask])
                        w_ign_p1[c].append(np.ones(int(np.sum(ign_mask)), dtype=np.float32))

        if sum(x.shape[0] for x in batch_neg_X) >= BATCH_ROWS:
            Xb = np.vstack(batch_neg_X)
            G_base_p1 += (Xb.T @ Xb).astype(np.float64)
            batch_neg_X.clear()

    if batch_neg_X:
        Xb = np.vstack(batch_neg_X)
        G_base_p1 += (Xb.T @ Xb).astype(np.float64)
        batch_neg_X.clear()

    for c in range(NUM_CLASSES):
        X_pos_list[c] = np.vstack(X_pos_list[c]) if X_pos_list[c] else np.zeros((0, P), dtype=np.float32)
        y_pos_list[c] = np.array(y_pos_list[c], dtype=np.float64)
        w_pos_list[c] = np.array(w_pos_list[c], dtype=np.float64)
        X_ign_p1[c] = np.vstack(X_ign_p1[c]) if X_ign_p1[c] else np.zeros((0, P), dtype=np.float32)
        w_ign_p1[c] = np.concatenate(w_ign_p1[c]) if w_ign_p1[c] else np.zeros(0, dtype=np.float32)

    print(f"[Stage 2] Positives & Pass-1 Gram ready in {time.time() - t0:.1f}s. Solving Pass-1 Cholesky...")
    t0 = time.time()
    lam_p1 = np.full(NUM_CLASSES, 180.0 * (N_train / 2500.0), dtype=np.float64)
    W_det_p1 = solve_per_class_weighted_ridge(
        G_base_p1, X_pos_list, y_pos_list, w_pos_list, X_ign_p1, w_ign_p1, lam_p1
    )
    print(f"[Stage 2] Pass-1 Cholesky solved in {time.time() - t0:.2f}s.")

    print("[Stage 3] Fitting closed-form Ridge Bounding-Box Regressors...")
    t0 = time.time()
    W_bbox = np.zeros((P, 4, NUM_CLASSES), dtype=np.float32)
    diag_p = np.arange(P)
    for c in range(NUM_CLASSES):
        if len(X_reg_orig[c]) < 10:
            continue
        Xo = np.vstack(X_reg_orig[c])
        Xf = np.vstack(X_reg_flip[c])
        To = np.array(T_reg_list[c], dtype=np.float64)
        Tf = To.copy()
        Tf[:, 0] = -Tf[:, 0]
        wo = np.array(W_reg_list[c], dtype=np.float64)

        Xr = np.vstack([Xo, Xf])
        Tr = np.vstack([To, Tf])
        wr = np.concatenate([wo, wo])

        Xrw = Xr * np.sqrt(wr).astype(np.float32)[:, None]
        Gr = (Xrw.T @ Xrw).astype(np.float64)
        lam_reg = max(25.0, 0.08 * float(np.trace(Gr)) / P)
        Gr[diag_p, diag_p] += lam_reg
        rhs_r = Xr.T.astype(np.float64) @ (wr[:, None] * Tr)
        W_bbox[:, :, c] = scipy.linalg.solve(Gr, rhs_r, assume_a="pos").astype(np.float32)
    print(f"[Stage 3] BBox regressors solved in {time.time() - t0:.2f}s.")

    print("[Stage 4] Mining hard negatives across all training images...")
    t0 = time.time()
    G_hard = np.zeros((P, P), dtype=np.float64)
    X_ign_hard = [[] for _ in range(NUM_CLASSES)]
    w_ign_hard = [[] for _ in range(NUM_CLASSES)]

    HARD_W = 2.2
    HARD_PER_IMG = 55
    hard_batch_X = []

    def mine_batch(start_i, end_i):
        def worker(i):
            rec = records[i]
            rgb = load_rgb(rec["img_path"])
            props = proposals_all[i]
            if len(props) == 0:
                return None
            fo = nv.extract_templates(rgb, props, also_flip=False)
            scores = fo @ W_det_p1

            reg_b, reg_c = rec["reg_boxes"], rec["reg_cls"]
            dif_b, dif_c = rec["diff_boxes"], rec["diff_cls"]
            iou_reg = compute_iou_matrix(props, reg_b)
            iou_dif = compute_iou_matrix(props, dif_b)

            n_p = len(props)
            max_iou_cls = np.zeros((n_p, NUM_CLASSES), dtype=np.float32)
            max_dif_cls = np.zeros((n_p, NUM_CLASSES), dtype=np.float32)
            for g_idx, c in enumerate(reg_c):
                max_iou_cls[:, c] = np.maximum(max_iou_cls[:, c], iou_reg[:, g_idx])
            for d_idx, c in enumerate(dif_c):
                max_dif_cls[:, c] = np.maximum(max_dif_cls[:, c], iou_dif[:, d_idx])

            valid_neg = (max_iou_cls < 0.45) & (max_dif_cls < 0.38)
            masked_scores = np.where(valid_neg, scores, -1e9)
            hardest_score = np.max(masked_scores, axis=1)

            cand = np.where(hardest_score > -1e8)[0]
            if len(cand) == 0:
                return None
            keep_local = greedy_nms_indices(props[cand], hardest_score[cand], iou_thr=0.70, max_keep=HARD_PER_IMG)
            sel = cand[keep_local]
            return fo[sel], max_iou_cls[sel], max_dif_cls[sel]

        with threadpool_limits(limits=1):
            with ThreadPoolExecutor(max_workers=4) as ex:
                return list(ex.map(worker, range(start_i, end_i)))

    for s_i in range(0, N_train, STEP):
        e_i = min(N_train, s_i + STEP)
        m_res = mine_batch(s_i, e_i)
        for item in m_res:
            if item is None:
                continue
            fo_h, miou_h, mdif_h = item
            hard_batch_X.append(fo_h)
            for c in range(NUM_CLASSES):
                ign_m = (mdif_h[:, c] >= 0.38) | (miou_h[:, c] >= 0.42)
                if np.any(ign_m):
                    X_ign_hard[c].append(fo_h[ign_m])
                    w_ign_hard[c].append(np.full(int(np.sum(ign_m)), HARD_W, dtype=np.float32))

        if sum(x.shape[0] for x in hard_batch_X) >= BATCH_ROWS:
            Xb = np.vstack(hard_batch_X)
            G_hard += HARD_W * (Xb.T @ Xb).astype(np.float64)
            hard_batch_X.clear()

    if hard_batch_X:
        Xb = np.vstack(hard_batch_X)
        G_hard += HARD_W * (Xb.T @ Xb).astype(np.float64)
        hard_batch_X.clear()

    G_total = G_base_p1 + G_hard
    X_ign_tot = []
    w_ign_tot = []
    for c in range(NUM_CLASSES):
        xs = [X_ign_p1[c]] + X_ign_hard[c]
        ws = [w_ign_p1[c]] + w_ign_hard[c]
        X_ign_tot.append(np.vstack([x for x in xs if len(x) > 0]) if any(len(x) > 0 for x in xs) else np.zeros((0, P), dtype=np.float32))
        w_ign_tot.append(np.concatenate([w for w in ws if len(w) > 0]) if any(len(w) > 0 for w in ws) else np.zeros(0, dtype=np.float32))

    w_pos_p2 = [w * 1.65 for w in w_pos_list]
    lam_p2 = np.full(NUM_CLASSES, 260.0 * (N_train / 2500.0), dtype=np.float64)
    W_det_p2 = solve_per_class_weighted_ridge(
        G_total, X_pos_list, y_pos_list, w_pos_p2, X_ign_tot, w_ign_tot, lam_p2
    )
    print(f"[Stage 4] Hard negative mining & Pass-2 Cholesky done in {time.time() - t0:.1f}s.")

    test_files = sorted(glob.glob(os.path.join(args.test_dir, "*.jpg")))
    print(f"[Stage 5] Running inference on {len(test_files)} test images...")
    t0 = time.time()

    TOP_K_REFINE = 45

    def infer_one(img_path: str):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        rgb = load_rgb(img_path)
        H, W, _ = rgb.shape

        props = nv.extract_proposals(rgb, max_props=1800, dedup_iou=0.92)
        if len(props) == 0:
            return stem, {}

        # Extract scene boxes + proposal boxes in ONE integral image build!
        sb = scene_boxes_for_image(H, W)
        all_init_boxes = np.vstack([sb, props])
        fo_all, ff_all = nv.extract_templates(rgb, all_init_boxes, also_flip=True)

        sc_desc = extract_scene_from_templates(fo_all[:4], ff_all[:4])
        s_img = predict_global_scene_one(scene_model, sc_desc)  # (20,) in ~[0, 1]

        fo = fo_all[4:]
        ff = ff_all[4:]
        f_sym = 0.5 * (fo + ff)
        s_pre = f_sym @ W_det_p2  # (n_p, 20)

        # Gather top-K refined boxes across ALL 20 classes and extract their refined templates in ONE single C++ call!
        ref_boxes_list = []
        cls_slices = []
        pre_scores_sel = []
        offset = 0

        for c in range(NUM_CLASSES):
            sc_c = s_pre[:, c]
            k_sel = min(TOP_K_REFINE, len(sc_c))
            if len(sc_c) > k_sel:
                top_idx = np.argpartition(-sc_c, k_sel)[:k_sel]
            else:
                top_idx = np.arange(len(sc_c))

            b_sel = props[top_idx]
            fo_sel = fo[top_idx]
            ff_sel = ff[top_idx]
            pre_scores_sel.append(sc_c[top_idx])

            Wb_c = W_bbox[:, :, c]
            d_orig = fo_sel @ Wb_c
            d_flip = ff_sel @ Wb_c
            deltas = 0.5 * (d_orig + d_flip)
            deltas[:, 0] = 0.5 * (d_orig[:, 0] - d_flip[:, 0])

            b_ref = apply_bbox_deltas(b_sel, deltas, H, W)
            ref_boxes_list.append(b_ref)
            cls_slices.append((offset, offset + k_sel))
            offset += k_sel

        all_ref_boxes = np.vstack(ref_boxes_list)
        fo_ref_all, ff_ref_all = nv.extract_templates(rgb, all_ref_boxes, also_flip=True)
        f_ref_sym = 0.5 * (fo_ref_all + ff_ref_all)

        per_cls_dets = {}
        for c in range(NUM_CLASSES):
            s0, s1 = cls_slices[c]
            b_ref_c = all_ref_boxes[s0:s1]
            s_post_c = f_ref_sym[s0:s1] @ W_det_p2[:, c]
            s_pre_c = pre_scores_sel[c]

            s_comb = 0.30 * s_pre_c + 0.70 * s_post_c + 0.22 * float(s_img[c])

            keep_m = s_comb > 0.03
            if not np.any(keep_m):
                continue

            v_boxes, v_scores = box_voting_nms(
                b_ref_c[keep_m], s_comb[keep_m], nms_thr=0.43, vote_thr=0.65, max_det=20
            )
            v_boxes[:, 0] = np.clip(v_boxes[:, 0], 1.0, float(W))
            v_boxes[:, 1] = np.clip(v_boxes[:, 1], 1.0, float(H))
            v_boxes[:, 2] = np.clip(v_boxes[:, 2], v_boxes[:, 0], float(W))
            v_boxes[:, 3] = np.clip(v_boxes[:, 3], v_boxes[:, 1], float(H))
            per_cls_dets[c] = (v_boxes, v_scores)

        return stem, per_cls_dets

    all_dets_by_cls = [[] for _ in range(NUM_CLASSES)]
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=4) as ex:
            for stem, det_dict in ex.map(infer_one, test_files):
                for c, (vb, vs) in det_dict.items():
                    for k in range(len(vs)):
                        all_dets_by_cls[c].append((float(vs[k]), stem, vb[k, 0], vb[k, 1], vb[k, 2], vb[k, 3]))

    os.makedirs(args.output_dir, exist_ok=True)
    total_lines = 0
    for c, cname in enumerate(CLASSES):
        out_path = os.path.join(args.output_dir, f"comp3_det_test_{cname}.txt")
        rows = all_dets_by_cls[c]
        rows.sort(key=lambda r: -r[0])
        total_lines += len(rows)
        with open(out_path, "w", encoding="utf-8") as f:
            for sc, stem, x1, y1, x2, y2 in rows:
                f.write(f"{stem} {sc:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")

    print(f"[Stage 5] Inference & writing {total_lines} detections finished in {time.time() - t0:.1f}s.")
    print(f"[Total] Complete pipeline finished in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
