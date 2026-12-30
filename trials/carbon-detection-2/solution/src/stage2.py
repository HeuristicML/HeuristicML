"""Subcategory K-Means mixture templates (reusing pre-factored Cholesky covariance),
98-dim Stage-2 multi-cue + peer-containment context feature builder, unweighted
Bayes-calibrated Extra-Trees + closed-form Cholesky Ridge + Direct Margin 3-way
standardized ensemble, and Box Voting NMS."""

import numpy as np
import scipy.linalg
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

NUM_CLASSES = 20
N_SUB = 3
STAGE2_DIM = 98


def fit_subcategories_with_cholesky(
    X_p: np.ndarray,
    u_p: np.ndarray,
    cho_cf_low: tuple,
    mu_pos_all: np.ndarray,
    mu_neg: np.ndarray,
    w_fallback: np.ndarray,
    b_fallback: float,
    n_sub: int = N_SUB,
    pi_pos: float = 0.20,
    seed: int = 777,
):
    D = mu_neg.shape[0]
    n_p = X_p.shape[0]
    if n_p < n_sub * 7:
        return np.tile(w_fallback[:, None], (1, n_sub)), np.full(n_sub, b_fallback, dtype=np.float32)

    rng = np.random.default_rng(seed)
    proj_rand = rng.standard_normal((2058, 12)).astype(np.float32) * (1.0 / np.sqrt(2058.0))
    app_low = X_p[:, :2058] @ proj_rand
    pose_feat = np.hstack([
        X_p[:, 3059:3061] * 6.0,
        X_p[:, 3055:3059] * 3.0,
        app_low * 1.5,
    ])

    centers = np.empty((n_sub, pose_feat.shape[1]), dtype=np.float32)
    centers[0] = pose_feat[rng.integers(n_p)]
    d2 = np.sum((pose_feat - centers[0]) ** 2, axis=1)
    for k in range(1, n_sub):
        s_d2 = float(d2.sum())
        if s_d2 > 1e-9:
            centers[k] = pose_feat[rng.choice(n_p, p=d2 / s_d2)]
        else:
            centers[k] = pose_feat[rng.integers(n_p)]
        d2 = np.minimum(d2, np.sum((pose_feat - centers[k]) ** 2, axis=1))

    p_norm2 = np.sum(pose_feat ** 2, axis=1, keepdims=True)
    assign = np.zeros(n_p, dtype=np.int32)
    for _ in range(14):
        c_norm2 = np.sum(centers ** 2, axis=1)[None, :]
        assign = np.argmin(p_norm2 + c_norm2 - 2.0 * (pose_feat @ centers.T), axis=1)
        for k in range(n_sub):
            m = assign == k
            if np.sum(m) >= 4:
                centers[k] = pose_feat[m].mean(axis=0)

    pi_neg = 1.0 - pi_pos
    alpha_all = 0.4 + 1.6 * (((u_p.astype(np.float64) - 0.50) / 0.50) ** 1.5)

    diffs = np.zeros((D, n_sub), dtype=np.float32)
    mus_k = np.zeros((n_sub, D), dtype=np.float64)
    for k in range(n_sub):
        m = assign == k
        if np.sum(m) < 5:
            mu_k = mu_pos_all
        else:
            ak = alpha_all[m]
            ak /= ak.sum()
            mu_k = (X_p[m].T @ ak.astype(np.float32)).astype(np.float64)
        mus_k[k] = mu_k
        diffs[:, k] = (2.0 * pi_pos * pi_neg * (mu_k - mu_neg)).astype(np.float32)

    W_sub = scipy.linalg.cho_solve(cho_cf_low, diffs, check_finite=False).astype(np.float32)
    b_sub = np.zeros(n_sub, dtype=np.float32)
    y_bar = pi_pos * 1.0 - pi_neg * 1.0
    for k in range(n_sub):
        mu_bar = pi_pos * mus_k[k] + pi_neg * mu_neg
        b_sub[k] = np.float32(y_bar - float(np.dot(mu_bar, W_sub[:, k])))

    return W_sub, b_sub


def pre_nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.70, max_keep: int = 30) -> np.ndarray:
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int32)
    top_pool = min(boxes.shape[0], max_keep * 5)
    if boxes.shape[0] > top_pool:
        part = np.argpartition(-scores, top_pool)[:top_pool]
        order = part[np.argsort(-scores[part])]
    else:
        order = np.argsort(-scores)

    b_ord = boxes[order]
    x1, y1, x2, y2 = b_ord[:, 0], b_ord[:, 1], b_ord[:, 2], b_ord[:, 3]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)

    keep_ord = []
    suppressed = np.zeros(order.size, dtype=bool)
    for i in range(order.size):
        if suppressed[i]:
            continue
        keep_ord.append(i)
        if len(keep_ord) >= max_keep:
            break
        if i + 1 < order.size:
            rem = np.arange(i + 1, order.size)
            rem = rem[~suppressed[rem]]
            if rem.size == 0:
                continue
            iw = np.minimum(x2[i], x2[rem]) - np.maximum(x1[i], x1[rem]) + 1.0
            ih = np.minimum(y2[i], y2[rem]) - np.maximum(y1[i], y1[rem]) + 1.0
            valid = (iw > 0.0) & (ih > 0.0)
            if np.any(valid):
                vrem = rem[valid]
                inter = iw[valid] * ih[valid]
                iou = inter / (areas[i] + areas[vrem] - inter)
                suppressed[vrem[iou > iou_thresh]] = True

    return order[np.array(keep_ord, dtype=np.int32)]


def build_stage2_features_for_class(
    c: int,
    hog_b: np.ndarray,
    sub_b: np.ndarray,
    fv_b: np.ndarray,
    hog_a_all: np.ndarray,
    sub_a_c: np.ndarray,
    fv_a_all: np.ndarray,
    seg63: np.ndarray,
    g_scene: np.ndarray,
    img_max_comb: np.ndarray,
    dlt: np.ndarray,
    rboxes: np.ndarray,
    prio: np.ndarray,
    log_cons: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    K = rboxes.shape[0]
    if K == 0:
        return np.empty((0, STAGE2_DIM), dtype=np.float32)

    F = np.empty((K, STAGE2_DIM), dtype=np.float32)
    hog_a = hog_a_all[:, c]
    fv_a = fv_a_all[:, c]
    comb_b = 0.50 * hog_b + 0.50 * fv_b
    comb_a_all = 0.50 * hog_a_all + 0.50 * fv_a_all
    comb_a = comb_a_all[:, c]

    sub_max = sub_a_c.max(axis=1)
    sub_min = sub_a_c.min(axis=1)
    sub_mean = sub_a_c.mean(axis=1)
    g_c = float(g_scene[c])

    if K >= 2:
        s_sorted = np.sort(comb_a)
        img_max_c = float(s_sorted[-1])
        img_top2_c = float(s_sorted[-2])
    else:
        img_max_c = float(comb_a[0])
        img_top2_c = -1.2

    other_mask = np.ones(NUM_CLASSES, dtype=bool)
    other_mask[c] = False
    other_max = comb_a_all[:, other_mask].max(axis=1)

    F[:, 0] = hog_b
    F[:, 1] = hog_a
    F[:, 2] = fv_b
    F[:, 3] = fv_a
    F[:, 4] = sub_b
    F[:, 5] = sub_max
    F[:, 6] = sub_min
    F[:, 7] = sub_mean
    F[:, 8] = comb_b
    F[:, 9] = comb_a
    F[:, 10] = hog_a - hog_b
    F[:, 11] = fv_a - fv_b
    F[:, 12] = hog_a * fv_a
    F[:, 13] = g_c
    F[:, 14] = comb_a * g_c
    F[:, 15] = comb_a + 0.35 * g_c
    F[:, 16] = other_max
    F[:, 17] = comb_a - other_max
    F[:, 18] = comb_a - img_max_c
    F[:, 19] = comb_a - img_top2_c

    F[:, 20:40] = comb_a_all
    F[:, 40:60] = g_scene[None, :]
    F[:, 60:80] = img_max_comb[None, :]

    seg_full_c = seg63[:, c + 1]
    seg_core_c = seg63[:, 21 + c + 1]
    seg_ring_c = seg63[:, 42 + c + 1]
    F[:, 80] = seg_full_c
    F[:, 81] = seg_core_c
    F[:, 82] = seg_ring_c
    F[:, 83] = seg_core_c - seg_ring_c
    F[:, 84] = seg63[:, 21]
    F[:, 85] = seg63[:, 21] - seg63[:, 42]

    rbw = np.maximum(1.0, rboxes[:, 2] - rboxes[:, 0] + 1.0)
    rbh = np.maximum(1.0, rboxes[:, 3] - rboxes[:, 1] + 1.0)
    areas = rbw * rbh
    invW = 1.0 / float(width)
    invH = 1.0 / float(height)

    F[:, 86] = prio
    F[:, 87] = log_cons
    F[:, 88] = np.hypot(dlt[:, 0], dlt[:, 1])
    F[:, 89] = np.hypot(dlt[:, 2], dlt[:, 3])
    F[:, 90] = (rboxes[:, 0] - 1.0 + 0.5 * rbw) * invW
    F[:, 91] = (rboxes[:, 1] - 1.0 + 0.5 * rbh) * invH
    F[:, 92] = rbw * invW
    F[:, 93] = rbh * invH
    F[:, 94] = np.log(np.maximum(1e-5, areas * (invW * invH)))
    F[:, 95] = np.tanh(np.log(rbw / rbh))

    # Peer spatial competition with strictly higher-scoring same-class boxes in this image:
    # F[:, 96]: max containment (inter / area_self) inside a stronger same-class box (catches body-part duplicates!)
    # F[:, 97]: max IoU with a stronger same-class box
    if K > 1:
        iw = np.minimum(rboxes[:, None, 2], rboxes[None, :, 2]) - np.maximum(rboxes[:, None, 0], rboxes[None, :, 0]) + 1.0
        ih = np.minimum(rboxes[:, None, 3], rboxes[None, :, 3]) - np.maximum(rboxes[:, None, 1], rboxes[None, :, 1]) + 1.0
        inter = np.maximum(0.0, iw) * np.maximum(0.0, ih)
        stronger = comb_a[None, :] > (comb_a[:, None] + 0.03)
        inter_s = np.where(stronger, inter, 0.0)
        containment = (inter_s / areas[:, None]).max(axis=1)
        union_s = np.maximum(1.0, areas[:, None] + areas[None, :] - inter)
        max_iou_s = (inter_s / union_s).max(axis=1)
        F[:, 96] = containment
        F[:, 97] = max_iou_s
    else:
        F[:, 96] = 0.0
        F[:, 97] = 0.0

    return F


def _direct_linear_combo(X: np.ndarray) -> np.ndarray:
    """Noise-free multi-modal Stage-1 + Global Scene direct margin:
    0.34*hog_a + 0.34*fv_a + 0.12*sub_max_a + 0.20*comb_b + 0.24*g_scene_c"""
    return (
        0.34 * X[:, 1]
        + 0.34 * X[:, 3]
        + 0.12 * X[:, 5]
        + 0.20 * X[:, 8]
        + 0.24 * X[:, 13]
    ).astype(np.float32)


class Stage2ClassModel:
    """Unweighted Bayes-calibrated Extra-Trees (Classifier + IoU Regressor) fused via
    standardized 3-way combination with Direct Multi-Modal Margin and Cholesky Meta-Ridge."""

    def __init__(self, cls_idx: int, workers: int = 4):
        self.cls_idx = cls_idx
        self.workers = workers
        self.et_cls = None
        self.et_reg = None
        self.neg_scale = 1.0

        self.lin_mean = None
        self.lin_std = None
        self.lin_w = None
        self.lin_b = 0.0

        # Standardization statistics for clean 3-way fusion
        self.dir_mu = 0.0
        self.dir_sd = 1.0
        self.meta_mu = 0.0
        self.meta_sd = 1.0
        self.tree_mu = 0.0
        self.tree_sd = 1.0

    def _calib_tree_logscore(self, Xc: np.ndarray) -> np.ndarray:
        p_sub = np.clip(self.et_cls.predict_proba(Xc)[:, 1], 1e-6, 1.0 - 1e-6)
        # Exact Bayes prior correction for negative subsampling factor self.neg_scale!
        p_true = p_sub / (p_sub + self.neg_scale * (1.0 - p_sub))
        q_sub = np.clip(self.et_reg.predict(Xc), 0.0, 1.0)
        q_true = q_sub / (q_sub + self.neg_scale * np.maximum(1e-6, 1.0 - q_sub))
        comb_prob = 0.50 * p_true + 0.50 * q_true
        return np.log(comb_prob + 0.015).astype(np.float32)

    def fit(self, X: np.ndarray, u_reg: np.ndarray, u_diff: np.ndarray):
        valid = ~((u_reg < 0.50) & (u_diff >= 0.45))
        Xv = np.nan_to_num(X[valid], nan=0.0, posinf=5.0, neginf=-5.0)
        uv = u_reg[valid]

        seed_base = 3100 + self.cls_idx * 17
        rng = np.random.default_rng(seed_base)

        pos_idx = np.where(uv >= 0.50)[0]
        neg_idx = np.where(uv < 0.50)[0]
        max_neg = 20000
        if neg_idx.size > max_neg:
            self.neg_scale = float(neg_idx.size) / float(max_neg)
            # Stratified uniform random + top hard negatives
            neg_scores = Xv[neg_idx, 9]
            top_h = 8000
            part = np.argpartition(-neg_scores, top_h)
            hard_n = neg_idx[part[:top_h]]
            rem_pool = neg_idx[part[top_h:]]
            rand_n = rng.choice(rem_pool, size=max_neg - top_h, replace=False)
            sub_idx = np.concatenate([pos_idx, hard_n, rand_n])
            Xv_tree = Xv[sub_idx]
            uv_tree = uv[sub_idx]
        else:
            self.neg_scale = 1.0
            Xv_tree = Xv
            uv_tree = uv

        yt_bin = (uv_tree >= 0.50).astype(np.int32)
        yt_qual = np.where(uv_tree >= 0.50, 0.45 + 0.55 * ((uv_tree - 0.50) / 0.50), 0.0).astype(np.float32)

        # CRITICAL: class_weight=None & min_samples_leaf=16 -> true empirical leaf precision (zero 100x rare-class FP inflation!)
        if int(yt_bin.sum()) >= 8 and int((yt_bin == 0).sum()) >= 20:
            self.et_cls = ExtraTreesClassifier(
                n_estimators=180,
                max_depth=13,
                max_features=14,
                min_samples_leaf=16,
                class_weight=None,
                n_jobs=self.workers,
                random_state=seed_base,
            )
            self.et_cls.fit(Xv_tree, yt_bin)

            self.et_reg = ExtraTreesRegressor(
                n_estimators=180,
                max_depth=13,
                max_features=18,
                min_samples_leaf=16,
                n_jobs=self.workers,
                random_state=seed_base + 1,
            )
            self.et_reg.fit(Xv_tree, yt_qual)

        # Closed-form prior-balanced centered Cholesky Ridge Meta-Combiner on all 98 features
        y_bin = (uv >= 0.50).astype(np.int32)
        y_qual = np.where(uv >= 0.50, 0.45 + 0.55 * ((uv - 0.50) / 0.50), 0.0).astype(np.float32)

        self.lin_mean = Xv.mean(axis=0, dtype=np.float64)
        self.lin_std = np.maximum(1e-3, Xv.std(axis=0, dtype=np.float64))
        Xs = (Xv.astype(np.float64) - self.lin_mean) / self.lin_std

        n_pos = max(1.0, float(np.sum(y_bin == 1)))
        n_neg = max(1.0, float(np.sum(y_bin == 0)))
        # Gentle 0.18 : 0.82 prior balance on 98 low-dim features
        sw = np.where(y_bin == 1, 0.18 / n_pos, 0.82 / n_neg)

        t_lin = np.where(y_bin == 1, 0.5 + 0.5 * y_qual, -1.0).astype(np.float64)
        mu_x = Xs.T @ sw
        mu_t = float(np.dot(sw, t_lin))
        Xsw = Xs * np.sqrt(sw)[:, None]
        C = (Xsw.T @ Xsw) - np.outer(mu_x, mu_x)
        rhs = (Xs.T @ (sw * t_lin)) - mu_x * mu_t
        lam = 0.35 * max(1e-6, float(np.trace(C)) / float(C.shape[0]))
        C[np.diag_indices_from(C)] += lam
        cf, low = scipy.linalg.cho_factor(C, overwrite_a=True, check_finite=False)
        self.lin_w = scipy.linalg.cho_solve((cf, low), rhs, check_finite=False).astype(np.float32)
        self.lin_b = float(mu_t - np.dot(mu_x, self.lin_w))

        # Fit standardization scales on a clean 8,000-row sample so all 3 components combine at equal SNR
        cal_sub = np.linspace(0, Xv.shape[0] - 1, min(Xv.shape[0], 8000), dtype=np.int32)
        X_cal = Xv[cal_sub]
        s_dir = _direct_linear_combo(X_cal)
        self.dir_mu, self.dir_sd = float(s_dir.mean()), max(1e-3, float(s_dir.std()))

        s_meta = (((X_cal.astype(np.float64) - self.lin_mean) / self.lin_std).astype(np.float32) @ self.lin_w + np.float32(self.lin_b))
        self.meta_mu, self.meta_sd = float(s_meta.mean()), max(1e-3, float(s_meta.std()))

        if self.et_cls is not None and self.et_reg is not None:
            s_tree = self._calib_tree_logscore(X_cal)
            self.tree_mu, self.tree_sd = float(s_tree.mean()), max(1e-3, float(s_tree.std()))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        Xc = np.nan_to_num(X, nan=0.0, posinf=5.0, neginf=-5.0)

        z_dir = (_direct_linear_combo(Xc) - self.dir_mu) / self.dir_sd
        Xs = ((Xc.astype(np.float64) - self.lin_mean) / self.lin_std).astype(np.float32)
        z_meta = ((Xs @ self.lin_w + np.float32(self.lin_b)) - self.meta_mu) / self.meta_sd

        if self.et_cls is None or self.et_reg is None:
            return (0.60 * z_dir + 0.40 * z_meta).astype(np.float32)

        z_tree = (self._calib_tree_logscore(Xc) - self.tree_mu) / self.tree_sd
        return (0.36 * z_dir + 0.22 * z_meta + 0.42 * z_tree).astype(np.float32)


def box_voting_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    nms_iou: float = 0.38,
    vote_iou: float = 0.65,
    max_keep: int = 30,
):
    if boxes.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
    order = np.argsort(-scores)
    b_ord = boxes[order].copy()
    s_ord = scores[order].copy()

    s_min = float(s_ord.min())
    v_weights = np.maximum(1e-3, (s_ord - s_min + 0.10)) ** 2

    x1, y1, x2, y2 = b_ord[:, 0], b_ord[:, 1], b_ord[:, 2], b_ord[:, 3]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)

    out_boxes = []
    out_scores = []
    suppressed = np.zeros(b_ord.shape[0], dtype=bool)

    for i in range(b_ord.shape[0]):
        if suppressed[i]:
            continue
        rem = np.arange(i, b_ord.shape[0])
        rem = rem[~suppressed[rem]]
        iw = np.minimum(x2[i], x2[rem]) - np.maximum(x1[i], x1[rem]) + 1.0
        ih = np.minimum(y2[i], y2[rem]) - np.maximum(y1[i], y1[rem]) + 1.0
        ious = np.zeros(rem.size, dtype=np.float32)
        valid = (iw > 0.0) & (ih > 0.0)
        if np.any(valid):
            inter = iw[valid] * ih[valid]
            ious[valid] = inter / (areas[i] + areas[rem[valid]] - inter)

        voters = rem[ious >= vote_iou]
        if voters.size > 1:
            vw = v_weights[voters]
            voted_box = (b_ord[voters] * vw[:, None]).sum(axis=0) / vw.sum()
            voted_box[2] = max(voted_box[0], voted_box[2])
            voted_box[3] = max(voted_box[1], voted_box[3])
        else:
            voted_box = b_ord[i]

        out_boxes.append(voted_box)
        out_scores.append(s_ord[i])
        suppressed[rem[ious > nms_iou]] = True
        suppressed[i] = True

        if len(out_boxes) >= max_keep:
            break

    return np.array(out_boxes, dtype=np.float32), np.array(out_scores, dtype=np.float32)
