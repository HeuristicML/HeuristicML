import numpy as np
import scipy.linalg
import cvcore as cvc


def solve_ridge_primal(X, Y, lam=1.0, sample_weight=None, fit_intercept=True, dtype=np.float64):
    """Exact closed-form (weighted) Ridge Regression via Cholesky factorization.
    X: [N, D], Y: [N, C] (or [N]). Returns W [C, D], b [C].
    Zero gradient descent!
    """
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    squeeze = Y.ndim == 1
    if squeeze:
        Y = Y[:, None]
    N, D = X.shape
    C = Y.shape[1]

    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float32)
        w = w / (np.mean(w) + 1e-12)
        sw = np.sqrt(w)
        if fit_intercept:
            wsum = float(w.sum()) + 1e-12
            mx = (w @ X) / wsum
            my = (w @ Y) / wsum
            Xc = (X - mx) * sw[:, None]
            Yc = (Y - my) * sw[:, None]
        else:
            mx = np.zeros(D, dtype=np.float32)
            my = np.zeros(C, dtype=np.float32)
            Xc = X * sw[:, None]
            Yc = Y * sw[:, None]
    else:
        if fit_intercept:
            mx = X.mean(axis=0)
            my = Y.mean(axis=0)
            Xc = X - mx
            Yc = Y - my
        else:
            mx = np.zeros(D, dtype=np.float32)
            my = np.zeros(C, dtype=np.float32)
            Xc = X
            Yc = Y

    # Use float32 BLAS gemm for speed when computing Gram, float64 for Cholesky solve!
    G = (Xc.T @ Xc).astype(dtype, copy=False)
    B = (Xc.T @ Yc).astype(dtype, copy=False)
    diag_idx = np.arange(D)
    G[diag_idx, diag_idx] += lam
    cf = scipy.linalg.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
    W_dc = scipy.linalg.cho_solve(cf, B, check_finite=False).astype(np.float32)
    W = W_dc.T  # [C, D]
    b = (my - mx @ W_dc).astype(np.float32)
    if squeeze:
        return W[0], float(b[0])
    return W, b


def solve_ridge_oof(X, Y, folds, lam=1.0, sample_weight=None, fit_intercept=True):
    """Exact K-fold Out-of-Fold Ridge predictions using fast Gram-matrix subtraction!
    Only computes X.T @ X ONCE (split by fold), super fast!
    """
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    squeeze = Y.ndim == 1
    if squeeze:
        Y = Y[:, None]
    N, D = X.shape
    C = Y.shape[1]
    u_folds = np.unique(folds)

    # Augment X with bias column scaled so bias is barely regularized (no mean leak!)
    if fit_intercept:
        bias_scale = 1.0
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float32)
            w = w / (np.mean(w) + 1e-12)
            sw = np.sqrt(w)
        else:
            sw = np.ones(N, dtype=np.float32)
        Xa = np.empty((N, D + 1), dtype=np.float32)
        Xa[:, :D] = X * sw[:, None]
        Xa[:, D] = bias_scale * sw
        Ya = Y * sw[:, None]
    else:
        sw = np.sqrt(np.asarray(sample_weight, dtype=np.float32)) if sample_weight is not None else np.ones(N, dtype=np.float32)
        Xa = X * sw[:, None]
        Ya = Y * sw[:, None]

    Da = Xa.shape[1]
    G_tot = np.zeros((Da, Da), dtype=np.float32)
    B_tot = np.zeros((Da, C), dtype=np.float32)
    for f in u_folds:
        m = folds == f
        Xf = Xa[m]
        Yf = Ya[m]
        G_tot += Xf.T @ Xf
        B_tot += Xf.T @ Yf

    oof = np.zeros((N, C), dtype=np.float32)
    diag = np.arange(D)
    for f in u_folds:
        m = folds == f
        Xf = Xa[m]
        Yf = Ya[m]
        Gm = (G_tot - (Xf.T @ Xf)).astype(np.float64)
        Bm = (B_tot - (Xf.T @ Yf)).astype(np.float64)
        Gm[diag, diag] += lam
        if fit_intercept:
            Gm[D, D] += 1e-4
        cf = scipy.linalg.cho_factor(Gm, lower=True, overwrite_a=True, check_finite=False)
        Wf = scipy.linalg.cho_solve(cf, Bm, check_finite=False).astype(np.float32)
        if fit_intercept:
            oof[m] = X[m] @ Wf[:D] + Wf[D]
        else:
            oof[m] = X[m] @ Wf

    Gfull = G_tot.astype(np.float64)
    Bfull = B_tot.astype(np.float64)
    Gfull[diag, diag] += lam
    if fit_intercept:
        Gfull[D, D] += 1e-4
    cf = scipy.linalg.cho_factor(Gfull, lower=True, overwrite_a=True, check_finite=False)
    Wfull = scipy.linalg.cho_solve(cf, Bfull, check_finite=False).astype(np.float32)
    if fit_intercept:
        W = Wfull[:D].T
        b = Wfull[D]
    else:
        W = Wfull.T
        b = np.zeros(C, dtype=np.float32)
    if squeeze:
        return oof[:, 0], W[0], float(b[0])
    return oof, W, b


def solve_dual_ridge_oof(X, Y, folds, lam=1.0, kernel="linear", gamma=1.0):
    """Exact Dual (Kernel) Ridge Regression with K-fold OOF. Memory O(N^2) — ideal when N << D!"""
    X = np.ascontiguousarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if Y.ndim == 1:
        Y = Y[:, None]
    N, D = X.shape
    C = Y.shape[1]
    u_folds = np.unique(folds)

    if kernel == "linear":
        K = (X @ X.T).astype(np.float64)
    elif kernel == "rbf":
        x2 = np.sum(X * X, axis=1, keepdims=True)
        d2 = np.maximum(0.0, x2 + x2.T - 2.0 * (X @ X.T))
        K = np.exp(-gamma * d2).astype(np.float64)
    elif kernel == "hellinger_rbf":
        K = np.exp(-gamma * np.maximum(0.0, 2.0 - 2.0 * (X @ X.T))).astype(np.float64)
    elif kernel == "poly2":
        K = ((X @ X.T) + 0.5) ** 2
        K = K.astype(np.float64)
    else:
        raise ValueError(kernel)

    # Augment kernel with unregularized bias term (+100.0 approx? Or center per fold!)
    oof = np.zeros((N, C), dtype=np.float32)
    for f in u_folds:
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        Kt = K[np.ix_(tr, tr)].copy()
        Kt[np.arange(len(tr)), np.arange(len(tr))] += lam
        my = Y[tr].mean(axis=0).astype(np.float64)
        # Dual centering (exact intercept): add large constant or solve centered Kt
        Kt += 1.0  # kernelized intercept feature (equiv to bias=1, tiny reg)
        cf = scipy.linalg.cho_factor(Kt, lower=True, overwrite_a=True, check_finite=False)
        alpha = scipy.linalg.cho_solve(cf, Y[tr].astype(np.float64) - my[None, :], check_finite=False)
        Kv = K[np.ix_(va, tr)] + 1.0
        oof[va] = (Kv @ alpha + my[None, :]).astype(np.float32)

    Kf = K.copy()
    Kf[np.arange(N), np.arange(N)] += lam
    my_f = Y.mean(axis=0).astype(np.float64)
    Kf += 1.0
    cf = scipy.linalg.cho_factor(Kf, lower=True, overwrite_a=True, check_finite=False)
    alpha_f = scipy.linalg.cho_solve(cf, Y.astype(np.float64) - my_f[None, :], check_finite=False).astype(np.float32)
    if kernel == "linear":
        W = (alpha_f.T @ X).astype(np.float32)
        b = (alpha_f.sum(axis=0) + my_f.astype(np.float32)).astype(np.float32)
        return oof, {"type": "linear", "W": W, "b": b}
    return oof, {"type": kernel, "gamma": gamma, "alpha": alpha_f, "X_tr": X, "b": (alpha_f.sum(axis=0) + my_f.astype(np.float32))}


def predict_dual_ridge(model, X):
    if model["type"] == "linear":
        return X @ model["W"].T + model["b"]
    X = np.ascontiguousarray(X, dtype=np.float32)
    Xt = model["X_tr"]
    if model["type"] == "rbf":
        x2 = np.sum(X * X, axis=1, keepdims=True)
        t2 = np.sum(Xt * Xt, axis=1)[None, :]
        K = np.exp(-model["gamma"] * np.maximum(0.0, x2 + t2 - 2.0 * (X @ Xt.T)))
    elif model["type"] == "hellinger_rbf":
        K = np.exp(-model["gamma"] * np.maximum(0.0, 2.0 - 2.0 * (X @ Xt.T)))
    elif model["type"] == "poly2":
        K = ((X @ Xt.T) + 0.5) ** 2
    else:
        raise ValueError(model["type"])
    return K @ model["alpha"] + model["b"]


def solve_ridge_multilam_oof(X, Y, folds, lams, sample_weight=None):
    """Exact K-fold OOF for multiple lambdas reusing Gram matrices."""
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if Y.ndim == 1:
        Y = Y[:, None]
    N, D = X.shape
    C = Y.shape[1]
    u_folds = np.unique(folds)
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float32)
        w = w / (np.mean(w) + 1e-12)
        sw = np.sqrt(w)
    else:
        sw = np.ones(N, dtype=np.float32)
    Xa = np.empty((N, D + 1), dtype=np.float32)
    Xa[:, :D] = X * sw[:, None]
    Xa[:, D] = sw
    Ya = Y * sw[:, None]
    Da = D + 1
    G_list, B_list = [], []
    G_tot = np.zeros((Da, Da), dtype=np.float32)
    B_tot = np.zeros((Da, C), dtype=np.float32)
    for f in u_folds:
        m = folds == f
        Gf = Xa[m].T @ Xa[m]
        Bf = Xa[m].T @ Ya[m]
        G_list.append(Gf); B_list.append(Bf)
        G_tot += Gf; B_tot += Bf

    oofs = [np.zeros((N, C), dtype=np.float32) for _ in lams]
    diag = np.arange(D)
    for fi, f in enumerate(u_folds):
        m = folds == f
        Gm_base = (G_tot - G_list[fi]).astype(np.float64)
        Bm = (B_tot - B_list[fi]).astype(np.float64)
        for li, lam in enumerate(lams):
            Gm = Gm_base.copy()
            Gm[diag, diag] += lam
            Gm[D, D] += 1e-4
            cf = scipy.linalg.cho_factor(Gm, lower=True, overwrite_a=True, check_finite=False)
            Wf = scipy.linalg.cho_solve(cf, Bm, check_finite=False).astype(np.float32)
            oofs[li][m] = X[m] @ Wf[:D] + Wf[D]
    return oofs


def encode_bbox_targets(prop_boxes, gt_boxes):
    """Standard R-CNN bounding-box regression targets (dx, dy, dw, dh)."""
    pw = np.maximum(1.0, prop_boxes[:, 2] - prop_boxes[:, 0] + 1.0)
    ph = np.maximum(1.0, prop_boxes[:, 3] - prop_boxes[:, 1] + 1.0)
    px = prop_boxes[:, 0] + 0.5 * pw
    py = prop_boxes[:, 1] + 0.5 * ph

    gw = np.maximum(1.0, gt_boxes[:, 2] - gt_boxes[:, 0] + 1.0)
    gh = np.maximum(1.0, gt_boxes[:, 3] - gt_boxes[:, 1] + 1.0)
    gx = gt_boxes[:, 0] + 0.5 * gw
    gy = gt_boxes[:, 1] + 0.5 * gh

    dx = (gx - px) / pw
    dy = (gy - py) / ph
    dw = np.log(gw / pw)
    dh = np.log(gh / ph)
    return np.stack([dx, dy, dw, dh], axis=1).astype(np.float32)


def decode_bbox_targets(prop_boxes, deltas, img_w, img_h, clip_delta=0.6):
    """Apply predicted (dx, dy, dw, dh) safely clipped to avoid runaway boxes."""
    pw = np.maximum(1.0, prop_boxes[:, 2] - prop_boxes[:, 0] + 1.0)
    ph = np.maximum(1.0, prop_boxes[:, 3] - prop_boxes[:, 1] + 1.0)
    px = prop_boxes[:, 0] + 0.5 * pw
    py = prop_boxes[:, 1] + 0.5 * ph

    d = np.clip(deltas, -clip_delta, clip_delta)
    gx = px + d[:, 0] * pw
    gy = py + d[:, 1] * ph
    gw = pw * np.exp(d[:, 2])
    gh = ph * np.exp(d[:, 3])

    x1 = np.clip(gx - 0.5 * gw, 1.0, float(img_w))
    y1 = np.clip(gy - 0.5 * gh, 1.0, float(img_h))
    x2 = np.clip(gx + 0.5 * gw - 1.0, x1, float(img_w))
    y2 = np.clip(gy + 0.5 * gh - 1.0, y1, float(img_h))
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)


def compute_nystrom_features(X, landmarks, kernel="rbf", gamma=1.0, degree=2, c0=1.0):
    """Exact Nyström kernel feature map via eigendecomposition (zero gradients!)."""
    def _kmat(A, B):
        if kernel == "rbf":
            a2 = np.sum(A * A, axis=1, keepdims=True)
            b2 = np.sum(B * B, axis=1)[None, :]
            d2 = np.maximum(0.0, a2 + b2 - 2.0 * (A @ B.T))
            return np.exp(-gamma * d2)
        elif kernel == "laplacian":
            # Fast approximate L1 via chunking if needed
            out = np.empty((len(A), len(B)), dtype=np.float32)
            for i in range(0, len(A), 512):
                out[i:i + 512] = np.exp(-gamma * np.sum(np.abs(A[i:i + 512, None, :] - B[None, :, :]), axis=2))
            return out
        elif kernel == "poly":
            return (gamma * (A @ B.T) + c0) ** degree
        elif kernel == "hellinger_rbf":
            return np.exp(-gamma * np.maximum(0.0, 2.0 - 2.0 * (A @ B.T)))
        raise ValueError(kernel)

    K_mm = _kmat(landmarks, landmarks).astype(np.float64)
    K_mm = 0.5 * (K_mm + K_mm.T)
    vals, vecs = np.linalg.eigh(K_mm)
    idx = vals > 1e-6 * max(float(vals.max()), 1.0)
    vals = vals[idx]
    vecs = vecs[:, idx]
    proj = (vecs / np.sqrt(vals)[None, :]).astype(np.float32)
    K_nm = _kmat(X, landmarks).astype(np.float32)
    return K_nm @ proj, proj
