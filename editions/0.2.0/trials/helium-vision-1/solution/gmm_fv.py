import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans, KMeans


def fit_pca(X: np.ndarray, n_components: int, whiten: bool = False, seed: int = 42):
    """Exact SVD-based PCA (no gradients)."""
    X = X.astype(np.float64, copy=False)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1][:n_components]
    evals = np.maximum(evals[idx], 1e-8)
    W = evecs[:, idx]
    if whiten:
        W = W / np.sqrt(evals)[None, :]
    return mu.astype(np.float32), W.astype(np.float32), evals.astype(np.float32)


def fit_diag_gmm_em(X: np.ndarray, K: int, n_iter: int = 35, min_cov: float = 1e-4,
                    seed: int = 42, verbose: bool = True):
    """
    Pure exact diagonal-covariance GMM EM using vectorized BLAS matmuls!
    Zero gradients. Exact E-step responsibilities + exact M-step weighted mean/var/weight.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, dtype=np.float32)
    N, D = X.shape

    # Initialize means with k-means++ style greedy/random subset via sklearn KMeans(n_init=1, max_iter=15)
    sub_n = min(N, max(K * 60, 40000))
    sub_idx = rng.choice(N, size=sub_n, replace=False) if N > sub_n else np.arange(N)
    km = KMeans(n_clusters=K, init="k-means++", n_init=1, max_iter=15, random_state=seed, algorithm="lloyd")
    labels = km.fit_predict(X[sub_idx])
    means = km.cluster_centers_.astype(np.float32)
    gvar = np.maximum(X[sub_idx].var(axis=0).astype(np.float32), min_cov)
    variances = np.empty((K, D), dtype=np.float32)
    weights = np.empty(K, dtype=np.float32)
    for k in range(K):
        m = (labels == k)
        c = m.sum()
        weights[k] = (c + 1.0) / (sub_n + K)
        if c >= 10:
            variances[k] = np.maximum(X[sub_idx][m].var(axis=0), min_cov)
        else:
            variances[k] = gvar

    # Iterative exact EM in batches to cap memory
    batch = 50000
    for it in range(n_iter):
        inv_var = 1.0 / np.maximum(variances, min_cov)  # (K, D)
        log_det = np.sum(np.log(np.maximum(variances, min_cov)), axis=1)  # (K,)
        log_w = np.log(np.maximum(weights, 1e-12))
        quad_m = np.sum(means * means * inv_var, axis=1)  # (K,)
        const = log_w - 0.5 * (log_det + quad_m)  # (K,)
        m_inv = (means * inv_var).T  # (D, K)
        inv_v_t = (-0.5 * inv_var).T  # (D, K)

        acc_w = np.zeros(K, dtype=np.float64)
        acc_x = np.zeros((K, D), dtype=np.float64)
        acc_x2 = np.zeros((K, D), dtype=np.float64)
        ll_sum = 0.0

        for s in range(0, N, batch):
            xb = X[s:s + batch]
            xb2 = xb * xb
            # logp = const + xb @ (means/var)^T - 0.5 * xb^2 @ (1/var)^T
            logp = (xb @ m_inv) + (xb2 @ inv_v_t) + const[None, :]
            mx = logp.max(axis=1, keepdims=True)
            ep = np.exp(logp - mx)
            es = ep.sum(axis=1, keepdims=True)
            ll_sum += float((mx + np.log(es)).sum())
            resp = (ep / es).astype(np.float32)  # (B, K)
            acc_w += resp.sum(axis=0, dtype=np.float64)
            acc_x += (resp.T @ xb).astype(np.float64)
            acc_x2 += (resp.T @ xb2).astype(np.float64)

        # M-step
        aw_safe = np.maximum(acc_w, 1e-6)
        weights = (aw_safe / aw_safe.sum()).astype(np.float32)
        means = (acc_x / aw_safe[:, None]).astype(np.float32)
        var_new = (acc_x2 / aw_safe[:, None]) - (means.astype(np.float64) ** 2)
        variances = np.maximum(var_new.astype(np.float32), min_cov)
        # Floor floor relative to global variance to avoid component collapse
        variances = np.maximum(variances, 0.01 * gvar[None, :])
        if verbose and (it in (0, 9, n_iter - 1)):
            print(f"  [GMM EM] iter={it+1}/{n_iter} avg_ll={ll_sum/N:.4f} ({time.time()-t0:.1f}s)", flush=True)

    return {"weights": weights, "means": means, "variances": variances}


def prepare_gmm_params(gmm: dict, min_cov: float = 1e-4):
    w = np.maximum(gmm["weights"].astype(np.float32), 1e-8)
    m = gmm["means"].astype(np.float32)
    v = np.maximum(gmm["variances"].astype(np.float32), min_cov)
    inv_v = 1.0 / v
    inv_s = np.sqrt(inv_v)
    log_det = np.sum(np.log(v), axis=1)
    quad_m = np.sum(m * m * inv_v, axis=1)
    const = np.log(w) - 0.5 * (log_det + quad_m)
    return {
        "w": w, "sqrt_w": np.sqrt(w), "sqrt_2w": np.sqrt(2.0 * w),
        "m": m, "v": v, "inv_v": inv_v, "inv_s": inv_s,
        "m_inv": (m * inv_v).T.astype(np.float32),
        "inv_v_t": (-0.5 * inv_v).T.astype(np.float32),
        "const": const.astype(np.float32),
    }


def encode_fisher_vector(X: np.ndarray, p: dict, top_m: int = 0) -> np.ndarray:
    """
    Encode descriptors X (n_desc, D) into improved Fisher Vector (2*K*D,):
      g_mu[k]  = (1 / (T * sqrt(w_k))) * sum_t r_{tk} * (x_t - m_k) / s_k
      g_sig[k] = (1 / (T * sqrt(2*w_k))) * sum_t r_{tk} * (((x_t - m_k)/s_k)^2 - 1)
    Note: power-norm and L2-norm should be applied AFTER averaging original + flipped FVs!
    """
    K, D = p["m"].shape
    T = X.shape[0]
    if T == 0:
        return np.zeros(2 * K * D, dtype=np.float32)
    X = np.ascontiguousarray(X, dtype=np.float32)
    X2 = X * X
    logp = (X @ p["m_inv"]) + (X2 @ p["inv_v_t"]) + p["const"][None, :]
    mx = logp.max(axis=1, keepdims=True)
    ep = np.exp(logp - mx)
    resp = ep / ep.sum(axis=1, keepdims=True)
    if top_m > 0 and top_m < K:
        # Keep only top_m responsibilities per descriptor (optional sparsity)
        idx = np.argpartition(resp, K - top_m, axis=1)[:, -top_m:]
        mask = np.zeros_like(resp)
        np.put_along_axis(mask, idx, np.take_along_axis(resp, idx, axis=1), axis=1)
        rs = mask.sum(axis=1, keepdims=True) + 1e-12
        resp = mask / rs

    # Sufficient statistics
    S0 = resp.sum(axis=0)  # (K,)
    S1 = resp.T @ X        # (K, D)
    S2 = resp.T @ X2       # (K, D)

    m = p["m"]
    inv_s = p["inv_s"]
    inv_v = p["inv_v"]
    inv_T = 1.0 / float(T)
    g_mu = (S1 - S0[:, None] * m) * inv_s * (inv_T / p["sqrt_w"][:, None])
    # (x - m)^2 / v - 1 = (x^2 - 2*x*m + m^2)/v - 1
    g_sig = ((S2 - 2.0 * S1 * m + S0[:, None] * (m * m)) * inv_v - S0[:, None]) * (inv_T / p["sqrt_2w"][:, None])
    return np.concatenate([g_mu.ravel(), g_sig.ravel()]).astype(np.float32)


def power_l2_norm(V: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Apply signed power normalization + L2 normalization row-wise."""
    out = np.sign(V) * (np.abs(V) ** alpha)
    n = np.linalg.norm(out, axis=1, keepdims=True)
    out /= np.maximum(n, 1e-12)
    return out.astype(np.float32)


def encode_vlad(X: np.ndarray, centers: np.ndarray, soft_tau: float = 0.0) -> np.ndarray:
    """
    Encode descriptors X (T, D) into intra-normalized VLAD (K*D,).
    If soft_tau == 0: hard nearest centroid. Else soft assignment exp(-dist2 / soft_tau).
    """
    K, D = centers.shape
    T = X.shape[0]
    if T == 0:
        return np.zeros(K * D, dtype=np.float32)
    X = np.ascontiguousarray(X, dtype=np.float32)
    c_norm = np.sum(centers * centers, axis=1)[None, :]
    x_norm = np.sum(X * X, axis=1, keepdims=True)
    dist2 = np.maximum(0.0, x_norm + c_norm - 2.0 * (X @ centers.T))
    V = np.zeros((K, D), dtype=np.float32)
    if soft_tau <= 0.0:
        lab = np.argmin(dist2, axis=1)
        np.add.at(V, lab, X)
        cnt = np.bincount(lab, minlength=K).astype(np.float32)
        V -= cnt[:, None] * centers
    else:
        scaled = -dist2 / soft_tau
        scaled -= scaled.max(axis=1, keepdims=True)
        resp = np.exp(scaled)
        resp /= resp.sum(axis=1, keepdims=True)
        cnt = resp.sum(axis=0)
        V = (resp.T @ X) - cnt[:, None] * centers
    # Intra-normalization (Arandjelovic & Zisserman 2013!)
    vn = np.linalg.norm(V, axis=1, keepdims=True)
    V /= np.maximum(vn, 1e-12)
    return V.ravel().astype(np.float32)


def encode_spm_bovw(X: np.ndarray, coords: np.ndarray, centers: np.ndarray, top_m: int = 3) -> np.ndarray:
    """
    Soft top-m BoVW pooled on Spatial Pyramid: 1x1 + 3x1 (top/mid/bot) + 2x2 (symmetrized -> 2 rows x 1)!
    Wait: caller averages orig + flip (or we pass symmetrized coords). Here we do exact 1x1 + 3x1 + 2x2(4 cells).
    Return un-sqrt histogram? No, caller averages orig+flip histograms then sqrt+L2!
    """
    K = centers.shape[0]
    T = X.shape[0]
    n_cells = 1 + 3 + 4  # 8 cells
    if T == 0:
        return np.zeros(n_cells * K, dtype=np.float32)
    c_norm = np.sum(centers * centers, axis=1)[None, :]
    x_norm = np.sum(X * X, axis=1, keepdims=True)
    dist2 = np.maximum(0.0, x_norm + c_norm - 2.0 * (X @ centers.T))
    # Soft assignment over top_m nearest words using local temperature
    idx = np.argpartition(dist2, top_m, axis=1)[:, :top_m]
    d_top = np.take_along_axis(dist2, idx, axis=1)
    # Gaussian soft weight
    scale = np.maximum(d_top.mean(axis=1, keepdims=True), 1e-6)
    w = np.exp(-d_top / scale)
    w /= w.sum(axis=1, keepdims=True)

    # Cell masks
    cx = coords[:, 0]
    cy = coords[:, 1]
    hist = np.zeros((n_cells, K), dtype=np.float32)

    def add_mask(cell_i, mask):
        if not np.any(mask):
            return
        im = idx[mask].ravel()
        wm = w[mask].ravel()
        hist[cell_i] += np.bincount(im, weights=wm, minlength=K)[:K].astype(np.float32)
        s = hist[cell_i].sum()
        if s > 0:
            hist[cell_i] *= (1.0 / s)

    add_mask(0, np.ones(T, dtype=bool))
    add_mask(1, cy < 1.0 / 3.0)
    add_mask(2, (cy >= 1.0 / 3.0) & (cy < 2.0 / 3.0))
    add_mask(3, cy >= 2.0 / 3.0)
    add_mask(4, (cy < 0.5) & (cx < 0.5))
    add_mask(5, (cy < 0.5) & (cx >= 0.5))
    add_mask(6, (cy >= 0.5) & (cx < 0.5))
    add_mask(7, (cy >= 0.5) & (cx >= 0.5))
    return hist.ravel()
