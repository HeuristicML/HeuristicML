"""Unsupervised PCA + Diagonal GMM EM codebook, Empirical Segmentation Color LUT,
and Dual Kernel Ridge Global Scene Context Classifier (100% closed-form / non-gradient)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
import scipy.linalg
from threadpoolctl import threadpool_limits


def fit_pca_gmm_codebook(libs, train_items, workers: int = 4, k_gmm: int = 48, d_pca: int = 24):
    """Fit exact PCA (eigh) + discrete K-Means + closed-form Diagonal GMM EM on dense patches."""
    stride_step = max(1, len(train_items) // 1500)
    sub_items = train_items[::stride_step]

    def sample_one(idx_item):
        idx, (img_p, _, _) = idx_item
        rng = np.random.default_rng(4242 + idx)
        rgb = libs.load_rgb(img_p)
        patches = libs.extract_dense_patches(rgb)
        if patches.shape[0] == 0:
            return np.empty((0, libs.fv_raw_dim), dtype=np.float32)
        k = min(patches.shape[0], 80)
        sel = rng.choice(patches.shape[0], size=k, replace=False)
        return patches[sel].copy()

    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=workers) as ex:
            blocks = list(ex.map(sample_one, enumerate(sub_items)))
    X_raw = np.vstack([b for b in blocks if b.shape[0] > 0])

    with threadpool_limits(limits=workers):
        pca_mean = X_raw.mean(axis=0, dtype=np.float64)
        Xc = (X_raw - pca_mean.astype(np.float32)).astype(np.float64)
        cov = (Xc.T @ Xc) / float(max(1, Xc.shape[0]))
        eigvals, eigvecs = scipy.linalg.eigh(cov)
        idx_top = np.argsort(-eigvals)[:d_pca]
        top_vals = np.maximum(1e-6, eigvals[idx_top])
        top_vecs = eigvecs[:, idx_top]
        pca_proj = (top_vecs * (top_vals ** -0.35)[None, :]).T.astype(np.float32).copy()
        pca_mean_f = pca_mean.astype(np.float32).copy()

        Xp = (Xc.astype(np.float32) @ pca_proj.T)
        del X_raw, Xc

        # K-Means++ discrete initialization + 18 exact Lloyd iterations
        rng = np.random.default_rng(202507)
        n_pts = Xp.shape[0]
        centers = np.empty((k_gmm, d_pca), dtype=np.float32)
        centers[0] = Xp[rng.integers(n_pts)]
        d2 = np.sum((Xp - centers[0]) ** 2, axis=1)
        for k in range(1, k_gmm):
            probs = d2 / np.maximum(1e-12, d2.sum())
            centers[k] = Xp[rng.choice(n_pts, p=probs)]
            d2 = np.minimum(d2, np.sum((Xp - centers[k]) ** 2, axis=1))

        x_norm2 = np.sum(Xp ** 2, axis=1, keepdims=True)
        assign = np.zeros(n_pts, dtype=np.int32)
        for _ in range(18):
            c_norm2 = np.sum(centers ** 2, axis=1)[None, :]
            assign = np.argmin(x_norm2 + c_norm2 - 2.0 * (Xp @ centers.T), axis=1)
            for k in range(k_gmm):
                m = assign == k
                if np.any(m):
                    centers[k] = Xp[m].mean(axis=0)
                else:
                    centers[k] = Xp[rng.integers(n_pts)]

        # Closed-form Diagonal GMM EM (15 exact E-M iterations, zero gradient updates)
        Xp64 = Xp.astype(np.float64)
        global_var = np.var(Xp64, axis=0) + 1e-4
        weights = np.zeros(k_gmm, dtype=np.float64)
        means = centers.astype(np.float64)
        variances = np.zeros((k_gmm, d_pca), dtype=np.float64)
        for k in range(k_gmm):
            m = assign == k
            cnt = int(m.sum())
            if cnt > 6:
                weights[k] = cnt / float(n_pts)
                variances[k] = np.var(Xp64[m], axis=0) + 0.05 * global_var
            else:
                weights[k] = 1.0 / k_gmm
                variances[k] = global_var.copy()
        weights /= weights.sum()

        xp_sq = Xp64 ** 2
        for _ in range(15):
            inv_var = 1.0 / np.maximum(1e-5, variances)
            log_c = np.log(np.maximum(1e-8, weights)) - 0.5 * np.sum(
                np.log(2.0 * np.pi * np.maximum(1e-5, variances)), axis=1
            )
            log_prob = log_c[None, :] - 0.5 * (
                xp_sq @ inv_var.T
                - 2.0 * (Xp64 @ (means * inv_var).T)
                + np.sum((means ** 2) * inv_var, axis=1)[None, :]
            )
            resp = np.exp(np.clip(log_prob - np.max(log_prob, axis=1, keepdims=True), -40.0, 0.0))
            resp /= np.sum(resp, axis=1, keepdims=True)

            nk = np.sum(resp, axis=0) + 1e-6
            weights = nk / nk.sum()
            means = (resp.T @ Xp64) / nk[:, None]
            variances = np.maximum(0.03 * global_var[None, :], (resp.T @ xp_sq) / nk[:, None] - means ** 2)

        gmm_w = weights.astype(np.float32).copy()
        gmm_mu = means.astype(np.float32).copy()
        gmm_istd = (1.0 / np.sqrt(variances)).astype(np.float32).copy()
        gmm_logc = (
            np.log(np.maximum(1e-8, weights)) - 0.5 * np.sum(np.log(2.0 * np.pi * variances), axis=1)
        ).astype(np.float32).copy()

    return {
        "pca_mean": pca_mean_f,
        "pca_proj": pca_proj,
        "gmm_w": gmm_w,
        "gmm_mu": gmm_mu,
        "gmm_istd": gmm_istd,
        "gmm_logc": gmm_logc,
    }


def fit_segmentation_color_lut(libs, train_items, cached_anns, num_classes: int = 20, workers: int = 4) -> np.ndarray:
    """Build 32x32x32 quantized RGB empirical log-odds lookup table [32768, 21]
    from SegmentationClass masks (high weight) + inner-box cores vs pure background."""

    def accum_chunk(indices):
        counts = np.zeros((32768, num_classes + 1), dtype=np.float64)
        for idx in indices:
            img_p, _, seg_p = train_items[idx]
            rgb = libs.load_rgb(img_p)
            # Subsample 2x for speed
            rgb_s = rgb[::2, ::2]
            hs, ws = rgb_s.shape[:2]
            q = (
                (rgb_s[:, :, 0].astype(np.int32) >> 3) * 1024
                + (rgb_s[:, :, 1].astype(np.int32) >> 3) * 32
                + (rgb_s[:, :, 2].astype(np.int32) >> 3)
            )

            if seg_p is not None and seg_p.exists():
                mask = np.array(Image.open(seg_p))[::2, ::2]
                if mask.shape[:2] == (hs, ws):
                    for c_val in range(num_classes + 1):
                        m = mask == c_val
                        if np.any(m):
                            np.add.at(counts[:, c_val], q[m], 6.0)
                    continue

            # Fallback weak empirical counts from bounding-box cores vs outside-all-boxes background
            reg_boxes, reg_cls, diff_boxes, _ = cached_anns[idx]
            occ = np.zeros((hs, ws), dtype=bool)
            for b in np.vstack([reg_boxes, diff_boxes]) if (reg_boxes.shape[0] + diff_boxes.shape[0]) > 0 else np.empty((0, 4)):
                x0 = max(0, int((b[0] - 1) // 2))
                y0 = max(0, int((b[1] - 1) // 2))
                x1 = min(ws, int(b[2] // 2) + 1)
                y1 = min(hs, int(b[3] // 2) + 1)
                occ[y0:y1, x0:x1] = True

            bg_q = q[~occ]
            if bg_q.size > 0:
                np.add.at(counts[:, 0], bg_q, 0.35)

            for bi in range(reg_boxes.shape[0]):
                b = reg_boxes[bi]
                c = int(reg_cls[bi]) + 1
                bw = b[2] - b[0] + 1.0
                bh = b[3] - b[1] + 1.0
                cx0 = max(0, int((b[0] - 1 + 0.22 * bw) // 2))
                cy0 = max(0, int((b[1] - 1 + 0.22 * bh) // 2))
                cx1 = min(ws, int((b[2] - 0.22 * bw) // 2) + 1)
                cy1 = min(hs, int((b[3] - 0.22 * bh) // 2) + 1)
                if cx1 > cx0 and cy1 > cy0:
                    np.add.at(counts[:, c], q[cy0:cy1, cx0:cx1].ravel(), 0.70)
        return counts

    chunks = np.array_split(np.arange(len(train_items)), workers * 4)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        tot_counts = sum(ex.map(accum_chunk, [c for c in chunks if c.size > 0]))

    # Dirichlet prior smoothing toward marginal class frequencies
    col_sums = np.maximum(1.0, tot_counts.sum(axis=0))
    priors = col_sums / col_sums.sum()
    smoothed = tot_counts + 30.0 * priors[None, :]
    probs = smoothed / smoothed.sum(axis=1, keepdims=True)  # P(c | q)

    lut = np.zeros((32768, num_classes + 1), dtype=np.float32)
    p_bg = np.clip(probs[:, 0], 1e-4, 1.0 - 1e-4)
    p_bg_prior = float(np.clip(priors[0], 1e-4, 1.0 - 1e-4))
    # Ch 0: prior-normalized generic foreground log-odds
    lut[:, 0] = np.clip(
        np.log((1.0 - p_bg) / p_bg) - np.log((1.0 - p_bg_prior) / p_bg_prior),
        -3.0,
        3.0,
    ).astype(np.float32)

    for c in range(1, num_classes + 1):
        pc = np.clip(probs[:, c], 1e-5, 1.0)
        pc_prior = float(np.clip(priors[c], 1e-5, 1.0))
        # Log-likelihood ratio log( P(rgb | class c) / P(rgb | bg) )
        llr = np.log(pc / pc_prior) - np.log(p_bg / p_bg_prior)
        lut[:, c] = np.clip(llr, -3.5, 3.5).astype(np.float32)

    return np.ascontiguousarray(lut, dtype=np.float32)


def compute_scene_kernel(S: np.ndarray) -> np.ndarray:
    """Hybrid Linear + Exponential-Cosine Kernel on L2-normalized Global SPM-FV + Global HOG."""
    S64 = S.astype(np.float64)
    return 0.45 * S64 + 0.55 * np.exp(1.8 * (S64 - 1.0)) + 0.15


def solve_weighted_krr_class(K_sub: np.ndarray, y_bin: np.ndarray, reg_lam: float = 0.14) -> np.ndarray:
    """Exact Cholesky solve for weighted Kernel Ridge Regression:
    min_a sum_i w_i ((K a)_i - target_i)^2 + reg_lam * a^T K a
    Equivalent symmetric system: (W^{1/2} K W^{1/2} + reg_lam I) u = W^{1/2} target, a = W^{1/2} u / reg_lam?
    Wait: Let's verify exact stationarity of J(a) = (K a - t)^T W (K a - t) + lam a^T K a:
      dJ/da = 2 K W (K a - t) + 2 lam K a = 0  =>  (W K + lam I) a = W t
      Multiply on left by W^{-1/2}: (W^{1/2} K W^{1/2} + lam I) (W^{-1/2} a) = W^{1/2} t!
      So u = cho_solve(W^{1/2} K W^{1/2} + lam I, W^{1/2} t), and a = W^{1/2} u! Exact SPD Cholesky!"""
    n_pos = max(1.0, float(np.sum(y_bin > 0.5)))
    n_neg = max(1.0, float(np.sum(y_bin <= 0.5)))
    w_pos = float(np.clip(np.sqrt(n_neg / (2.5 * n_pos)), 1.0, 4.5))
    sw = np.where(y_bin > 0.5, np.sqrt(w_pos), 1.0).astype(np.float64)
    targets = np.where(y_bin > 0.5, 1.0, -1.0).astype(np.float64)

    A = (K_sub * sw[:, None]) * sw[None, :]
    A[np.diag_indices_from(A)] += reg_lam
    cf, low = scipy.linalg.cho_factor(A, overwrite_a=True, check_finite=False)
    u = scipy.linalg.cho_solve((cf, low), sw * targets, check_finite=False)
    return sw * u


def fit_global_scene_models(X_global: np.ndarray, cached_anns, n_folds: int = 5, num_classes: int = 20):
    """Fit exact 5-fold Out-of-Fold AND full-train Dual Kernel Ridge Global Scene Classifiers."""
    n = X_global.shape[0]
    Y = np.zeros((n, num_classes), dtype=np.float32)
    Diff_only = np.zeros((n, num_classes), dtype=bool)
    for i, (_, reg_cls, _, diff_cls) in enumerate(cached_anns):
        has_r = set(reg_cls.tolist())
        has_d = set(diff_cls.tolist())
        for c in has_r:
            Y[i, c] = 1.0
        for c in has_d - has_r:
            Diff_only[i, c] = True

    S_full = X_global @ X_global.T
    K_full = compute_scene_kernel(S_full)
    folds = np.arange(n) % n_folds

    oof_scores = np.zeros((n, num_classes), dtype=np.float32)
    full_models = []

    for c in range(num_classes):
        valid_c = ~Diff_only[:, c]
        for f in range(n_folds):
            tr_idx = np.where(valid_c & (folds != f))[0]
            va_idx = np.where(folds == f)[0]
            alpha_f = solve_weighted_krr_class(K_full[np.ix_(tr_idx, tr_idx)], Y[tr_idx, c], reg_lam=0.14)
            oof_scores[va_idx, c] = (K_full[np.ix_(va_idx, tr_idx)] @ alpha_f).astype(np.float32)

        tr_all = np.where(valid_c)[0]
        alpha_all = solve_weighted_krr_class(K_full[np.ix_(tr_all, tr_all)], Y[tr_all, c], reg_lam=0.14)
        full_models.append((tr_all, alpha_all.astype(np.float32)))

    return oof_scores, full_models


def predict_global_scene_one(x_vec: np.ndarray, X_train_global: np.ndarray, full_models) -> np.ndarray:
    """Predict 20-class global scene scores for a single L2-normalized test global vector."""
    s = (x_vec[None, :] @ X_train_global.T).ravel()
    k_vec = (0.45 * s + 0.55 * np.exp(1.8 * (s - 1.0)) + 0.15).astype(np.float32)
    out = np.zeros(len(full_models), dtype=np.float32)
    for c, (tr_idx, alpha) in enumerate(full_models):
        out[c] = float(np.dot(k_vec[tr_idx], alpha))
    return out
