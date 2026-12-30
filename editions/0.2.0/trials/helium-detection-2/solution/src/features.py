import math
import numpy as np
import cv2
import cvcore as cvc


def fit_pca(X, n_components, whiten=False):
    """Exact PCA via empirical covariance eigendecomposition (zero gradients)."""
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / max(1, len(X) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1][:n_components]
    vals = np.maximum(eigvals[idx], 1e-8)
    vecs = eigvecs[:, idx]
    if whiten:
        proj = vecs / np.sqrt(vals)[None, :]
    else:
        proj = vecs
    return mean.astype(np.float32), proj.astype(np.float32), vals.astype(np.float32)


def _kmeans_pp_init(X, K, rng):
    N, D = X.shape
    centers = np.empty((K, D), dtype=np.float32)
    idx0 = rng.integers(0, N)
    centers[0] = X[idx0]
    min_d2 = np.sum((X - centers[0]) ** 2, axis=1)
    for k in range(1, K):
        probs = np.maximum(min_d2, 0.0)
        s = float(probs.sum())
        if s <= 1e-12:
            idx = rng.integers(0, N)
        else:
            probs = probs / s
            idx = rng.choice(N, p=probs)
        centers[k] = X[idx]
        d2 = np.sum((X - centers[k]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return centers


def fit_gmm_diag_em(X, K, n_iter=25, reg_var=1e-4, seed=42, batch_init=30000):
    """Pure closed-form diagonal GMM EM (Lloyd k-means++ init + exact M-step)."""
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, dtype=np.float32)
    N, D = X.shape

    # Subsample for k-means++ init
    if N > batch_init:
        sub = X[rng.choice(N, size=batch_init, replace=False)]
    else:
        sub = X
    means = _kmeans_pp_init(sub, K, rng)

    # 8 iterations of exact Lloyd's k-means on sub
    for _ in range(8):
        x2 = np.sum(sub * sub, axis=1, keepdims=True)
        m2 = np.sum(means * means, axis=1)[None, :]
        dist = x2 + m2 - 2.0 * (sub @ means.T)
        lbl = np.argmin(dist, axis=1)
        for k in range(K):
            mk = lbl == k
            if np.any(mk):
                means[k] = sub[mk].mean(axis=0)
            else:
                means[k] = sub[rng.integers(0, len(sub))]

    # Initialize diag variances and weights from hard assignment
    x2 = np.sum(X * X, axis=1, keepdims=True)
    m2 = np.sum(means * means, axis=1)[None, :]
    lbl = np.argmin(x2 + m2 - 2.0 * (X @ means.T), axis=1)
    weights = np.empty(K, dtype=np.float64)
    variances = np.empty((K, D), dtype=np.float64)
    global_var = np.var(X, axis=0).astype(np.float64) + reg_var
    means_d = means.astype(np.float64)
    for k in range(K):
        mk = lbl == k
        cnt = int(np.sum(mk))
        if cnt > 2:
            weights[k] = cnt / float(N)
            means_d[k] = X[mk].mean(axis=0)
            variances[k] = np.var(X[mk], axis=0) + reg_var
        else:
            weights[k] = 1.0 / K
            variances[k] = global_var.copy()
    weights = weights / weights.sum()

    # Exact EM iterations (chunked for low RAM)
    chunk = 25000
    for it in range(n_iter):
        inv_var = 1.0 / variances  # (K, D)
        log_w = np.log(np.maximum(weights, 1e-12)) - 0.5 * np.sum(np.log(variances), axis=1)  # (K,)
        m_iv = means_d * inv_var
        m2_iv = 0.5 * np.sum(means_d * m_iv, axis=1)  # (K,)
        const = log_w - m2_iv  # (K,)

        nk = np.zeros(K, dtype=np.float64)
        sx = np.zeros((K, D), dtype=np.float64)
        sx2 = np.zeros((K, D), dtype=np.float64)

        inv_var_f = inv_var.astype(np.float32)
        m_iv_f = m_iv.astype(np.float32)
        const_f = const.astype(np.float32)

        for start in range(0, N, chunk):
            Xc = X[start:start + chunk]
            # logp = -0.5 * (Xc^2 @ inv_var.T) + Xc @ m_iv.T + const
            ll = -0.5 * ((Xc * Xc) @ inv_var_f.T) + (Xc @ m_iv_f.T) + const_f[None, :]
            ll_max = ll.max(axis=1, keepdims=True)
            exp_ll = np.exp(ll - ll_max)
            resp = exp_ll / (exp_ll.sum(axis=1, keepdims=True) + 1e-12)
            resp_d = resp.astype(np.float64)
            Xc_d = Xc.astype(np.float64)
            nk += resp_d.sum(axis=0)
            sx += resp_d.T @ Xc_d
            sx2 += resp_d.T @ (Xc_d * Xc_d)

        # Closed-form M-step
        for k in range(K):
            if nk[k] > 1.0:
                mk = sx[k] / nk[k]
                vk = sx2[k] / nk[k] - mk * mk
                means_d[k] = mk
                variances[k] = np.maximum(vk, reg_var)
                weights[k] = nk[k] / float(N)
            else:
                weights[k] = 1e-5
                variances[k] = global_var.copy()
                means_d[k] = X[rng.integers(0, N)]
        weights = weights / weights.sum()

    means_out = means_d.astype(np.float32)
    var_out = np.maximum(variances, reg_var).astype(np.float32)
    inv_var_out = (1.0 / var_out).astype(np.float32)
    inv_std_out = (1.0 / np.sqrt(var_out)).astype(np.float32)
    w_out = weights.astype(np.float32)
    sqrt_w_out = np.sqrt(np.maximum(w_out, 1e-12)).astype(np.float32)
    log_const_out = (np.log(np.maximum(w_out, 1e-12)) - 0.5 * np.sum(np.log(var_out), axis=1)).astype(np.float32)
    return {
        "means": means_out,
        "variances": var_out,
        "inv_var": inv_var_out,
        "inv_std": inv_std_out,
        "weights": w_out,
        "sqrt_w": sqrt_w_out,
        "log_const": log_const_out,
    }


def chi2_homogeneous_map(X, n_harm=2, gamma=1.0):
    """Analytic Vedaldi & Zisserman (2012) homogeneous Chi-square kernel map.
    Assumes X >= 0 (L1-normalized histograms or nonnegative features).
    Expands each dimension D -> D * (2*n_harm + 1) closed-form!
    """
    X = np.maximum(np.asarray(X, dtype=np.float32), 0.0)
    # Period L ~ 0.6 / gamma for Chi2 (optimal closed-form approx from VLFeat vl_homkermap)
    L = 0.65 / max(gamma, 1e-4)
    eps = 1e-8
    logx = np.log(X + eps)
    sqrtx = np.sqrt(X)
    feats = [sqrtx * math.sqrt(L)]
    for j in range(1, n_harm + 1):
        omega = j * L
        amp = math.sqrt(2.0 * L / math.cosh(math.pi * omega))
        phase = omega * logx
        feats.append(amp * sqrtx * np.cos(phase))
        feats.append(amp * sqrtx * np.sin(phase))
    return np.concatenate(feats, axis=1).astype(np.float32)


def o2p_logm_features(covs, means):
    """Batched exact Log-Euclidean mapping for SPD covariance matrices [N, 78] (D=12).
    Pure eigendecomposition (`np.linalg.eigh`) -> symmetric matrix log -> scaled upper triangle.
    """
    N = len(covs)
    if N == 0:
        return np.zeros((0, 90), dtype=np.float32)
    D = 12
    tri_r, tri_c = np.triu_indices(D)
    mats = np.empty((N, D, D), dtype=np.float32)
    mats[:, tri_r, tri_c] = covs
    mats[:, tri_c, tri_r] = covs
    # Batched eigendecomposition
    eigvals, eigvecs = np.linalg.eigh(mats)
    log_vals = np.log(np.maximum(eigvals, 1e-4))
    # Reconstruct log(C) = V diag(log_vals) V^T
    log_mats = np.einsum("nik,nk,njk->nij", eigvecs, log_vals, eigvecs)
    # Scale off-diagonals by sqrt(2) for exact Frobenius norm preservation
    out_tri = log_mats[:, tri_r, tri_c]
    off_mask = tri_r != tri_c
    out_tri[:, off_mask] *= math.sqrt(2.0)
    # Signed sqrt normalization + L2 normalization? Keep mild scaling!
    out = np.concatenate([out_tri * 0.25, means * 0.5], axis=1).astype(np.float32)
    return out


def geometry_features(boxes, img_w, img_h, prop_scores=None, prop_counts=None):
    """Rich geometric + spatial location priors per box."""
    N = len(boxes)
    if N == 0:
        return np.zeros((0, 14), dtype=np.float32)
    iw = max(1.0, float(img_w))
    ih = max(1.0, float(img_h))
    x1 = (boxes[:, 0] - 1.0) / iw
    y1 = (boxes[:, 1] - 1.0) / ih
    x2 = boxes[:, 2] / iw
    y2 = boxes[:, 3] / ih
    w = np.maximum(1e-4, x2 - x1)
    h = np.maximum(1e-4, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    area = w * h
    log_ar = np.log(w / h)
    log_area = np.log(area + 1e-5)
    # Touch border indicators (crucial for truncated VOC objects!)
    t_border = ((boxes[:, 0] <= 3.0).astype(np.float32) +
                (boxes[:, 1] <= 3.0).astype(np.float32) +
                (boxes[:, 2] >= iw - 2.0).astype(np.float32) +
                (boxes[:, 3] >= ih - 2.0).astype(np.float32)) * 0.25
    feats = [x1, y1, x2, y2, w, h, cx, cy, area, log_area, log_ar, np.abs(log_ar), t_border,
             (np.abs(cx - 0.5))]
    if prop_scores is not None:
        feats.append(prop_scores)
    if prop_counts is not None:
        feats.append(np.log1p(prop_counts))
    return np.stack(feats, axis=1).astype(np.float32)


def extract_multiscale_sift(rgb, scales=(1.0, 0.707), bin_size=6, stride=6, max_total=5000):
    """Extract dense multi-scale RootSIFT returning descriptors [M, 128] and 1-based coords [M, 2]."""
    H, W, _ = rgb.shape
    ds, xys = [], []
    per_sc = max(1000, int(max_total * 0.7))
    for si, sc in enumerate(scales):
        if sc == 1.0:
            im = rgb
        else:
            nw = max(32, int(round(W * sc)))
            nh = max(32, int(round(H * sc)))
            im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        d, xy = cvc.compute_dense_sift(im, bin_size=bin_size, stride=stride, root_norm=1,
                                       max_pts=per_sc if si == 0 else max(400, max_total - sum(len(z) for z in ds)))
        if len(d) > 0:
            xy = xy.copy()
            xy[:, 0] = (xy[:, 0] - 1.0) / sc + 1.0
            xy[:, 1] = (xy[:, 1] - 1.0) / sc + 1.0
            ds.append(d)
            xys.append(xy)
    if not ds:
        return np.zeros((0, 128), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    return np.vstack(ds), np.vstack(xys)


def extract_multiscale_color(rgb, scales=(1.0, 0.707), bin_size=8, stride=8, cspace=3, max_total=3500):
    """Extract dense multi-scale Opponent/Lab color-gradient+moment descriptors [M, 120]."""
    H, W, _ = rgb.shape
    ds, xys = [], []
    per_sc = max(800, int(max_total * 0.75))
    for si, sc in enumerate(scales):
        if sc == 1.0:
            im = rgb
        else:
            nw = max(32, int(round(W * sc)))
            nh = max(32, int(round(H * sc)))
            im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        d, xy = cvc.compute_dense_color_desc(im, bin_size=bin_size, stride=stride, cspace=cspace,
                                             max_pts=per_sc if si == 0 else max(300, max_total - sum(len(z) for z in ds)))
        if len(d) > 0:
            xy = xy.copy()
            xy[:, 0] = (xy[:, 0] - 1.0) / sc + 1.0
            xy[:, 1] = (xy[:, 1] - 1.0) / sc + 1.0
            ds.append(d)
            xys.append(xy)
    if not ds:
        return np.zeros((0, 120), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    return np.vstack(ds), np.vstack(xys)


def encode_fv_image(desc, xy, pca_mean, pca_proj, gmm, top_m=3):
    """Project dense descriptors and compute top-m GMM soft assignments."""
    if len(desc) == 0:
        D = pca_proj.shape[1]
        return (np.zeros((0, 2), dtype=np.float32),
                np.zeros((0, top_m), dtype=np.int32),
                np.zeros((0, top_m), dtype=np.float32),
                np.zeros((0, D), dtype=np.float32))
    xp = ((desc - pca_mean) @ pca_proj).astype(np.float32, copy=False)
    kidx, q = cvc.gmm_assign_topk(xp, gmm["means"], gmm["inv_var"], gmm["log_const"], top_m=top_m)
    return xy.astype(np.float32, copy=False), kidx, q, xp


def global_fv_vector(xy, kidx, q, xp, gmm, img_w, img_h, pyr_mode=3, order_mode=1):
    """Compute full-image Spatial-Pyramid Improved Fisher Vector (e.g. 1x1 + 1x3 + 2x2)."""
    full_box = np.array([[1.0, 1.0, float(img_w), float(img_h)]], dtype=np.float32)
    return cvc.fv_pool_rois(
        xy, kidx, q, xp, gmm["means"], gmm["inv_std"], gmm["sqrt_w"],
        full_box, pyr_mode=pyr_mode, order_mode=order_mode, include_ring=0, ring_expand=0.0
    )[0]
