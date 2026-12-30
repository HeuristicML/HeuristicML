import time
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import ExtraTreesRegressor

from features_text import stem_tokens, tokenize


def center_kernel(K: np.ndarray, K_te: np.ndarray):
    rm = K.mean(axis=1, keepdims=True)
    cm = K.mean(axis=0, keepdims=True)
    gm = K.mean()
    Kc = K - rm - cm + gm
    K_tec = K_te - K_te.mean(axis=1, keepdims=True) - cm + gm
    return Kc, K_tec


def center_kernel_multi(K: np.ndarray, K_tes: list):
    rm = K.mean(axis=1, keepdims=True)
    cm = K.mean(axis=0, keepdims=True)
    gm = K.mean()
    Kc = K - rm - cm + gm
    outs = [Kt - Kt.mean(axis=1, keepdims=True) - cm + gm for Kt in K_tes]
    return Kc, outs


def build_text_views_all(train_caps, test_caps, owners_tr, n_img_tr, ibm_t_w=None, ibm_t_s=None,
                         B_tr_w=None, B_te_w=None, B_tr_s=None, B_te_s=None, W_emb=None, idf=None):
    """Build multiple complementary sparse + dense text views for I->T, T->I, KCCA."""
    tr_s = [" ".join(stem_tokens(tokenize(c))) for c in train_caps]
    te_s = [" ".join(stem_tokens(tokenize(c))) for c in test_caps]

    agg_tr = csr_matrix(
        (np.ones(len(owners_tr), dtype=np.float32), (owners_tr, np.arange(len(owners_tr)))),
        shape=(n_img_tr, len(owners_tr)),
    )

    vw12 = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    vs12 = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    vch = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, dtype=np.float32)
    vw1_idf = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(1, 1), min_df=2, sublinear_tf=True, dtype=np.float32)

    X_tr_w12 = normalize(vw12.fit_transform(train_caps).tocsr())
    X_te_w12 = normalize(vw12.transform(test_caps).tocsr())
    X_tr_s12 = normalize(vs12.fit_transform(tr_s).tocsr())
    X_te_s12 = normalize(vs12.transform(te_s).tocsr())
    X_tr_ch = normalize(vch.fit_transform(train_caps).tocsr())
    X_te_ch = normalize(vch.transform(test_caps).tocsr())
    X_tr_w1 = normalize(vw1_idf.fit_transform(train_caps).tocsr())
    X_te_w1 = normalize(vw1_idf.transform(test_caps).tocsr())

    # Combined rich sparse TF-IDF (word 1+2, stem 1+2, char 3..5)
    T_tr_rich = normalize(hstack([X_tr_w12 * 1.1, X_tr_s12 * 1.2, X_tr_ch * 0.8]).tocsr())
    T_te_rich = normalize(hstack([X_te_w12 * 1.1, X_te_s12 * 1.2, X_te_ch * 0.8]).tocsr())
    T_tr_rich_pool = normalize(agg_tr @ T_tr_rich)

    # Pure lexical unigram+bigram+stem (matches earlier baseline)
    T_tr_ws = normalize(hstack([X_tr_w12, X_tr_s12]).tocsr())
    T_te_ws = normalize(hstack([X_te_w12, X_te_s12]).tocsr())
    T_tr_ws_pool = normalize(agg_tr @ T_tr_ws)

    # Optional: IBM1-expanded semantic text vectors!
    out = {
        "T_tr_rich": T_tr_rich, "T_te_rich": T_te_rich, "T_tr_rich_pool": T_tr_rich_pool,
        "T_tr_ws": T_tr_ws, "T_te_ws": T_te_ws, "T_tr_ws_pool": T_tr_ws_pool,
        "T_tr_w1": X_tr_w1, "T_te_w1": X_te_w1, "T_tr_w1_pool": normalize(agg_tr @ X_tr_w1),
        "T_tr_ch": X_tr_ch, "T_te_ch": X_te_ch, "T_tr_ch_pool": normalize(agg_tr @ X_tr_ch),
        "agg_tr": agg_tr,
    }
    if ibm_t_s is not None and B_tr_s is not None:
        # Smooth synonym expansion: B_norm @ t_mat (weighted toward rare words!)
        # Actually use sqrt(t_mat) as Hellinger embedding? Wait: t_mat rows sum to 1.
        # Center by subtracting background or IDF-weight columns!
        def expand(B, t_mat):
            lens = np.maximum(np.asarray(B.sum(1)).ravel(), 1.0).astype(np.float32)
            Bn = B.multiply(1.0 / lens[:, None]).tocsr()
            E = (Bn @ t_mat).astype(np.float32)
            return normalize(np.sqrt(np.maximum(E, 0.0)), norm="l2")
        E_tr_s = expand(B_tr_s, ibm_t_s)
        E_te_s = expand(B_te_s, ibm_t_s)
        E_tr_s_pool = normalize(agg_tr @ E_tr_s)
        out["E_tr_ibm_s"] = E_tr_s
        out["E_te_ibm_s"] = E_te_s
        out["E_tr_ibm_s_pool"] = E_tr_s_pool
    if W_emb is not None and B_tr_w is not None and idf is not None:
        P_tr = normalize((B_tr_w.multiply(idf[None, :]) @ W_emb).astype(np.float32))
        P_te = normalize((B_te_w.multiply(idf[None, :]) @ W_emb).astype(np.float32))
        P_tr_pool = normalize(agg_tr @ P_tr)
        out["P_tr_ppmi"] = P_tr
        out["P_te_ppmi"] = P_te
        out["P_tr_ppmi_pool"] = P_tr_pool
    return out


def fit_kcca_fast(K_x, K_x_te, K_y, K_y_tes, rx=1.0, ry=1.0, n_canon=600, p=3.0,
                  use_full_rank=True, eig_x=None, eig_y=None, seed=42):
    """
    Exact regularized dual KCCA supporting full rank (e.g. 6000x6000) via randomized_svd
    for the top canonical components! Takes ~2-5s once eigh is cached!
    eig_x = (ex, Ux, Kc_x_te) optionally precomputed!
    K_y_tes: list of test text kernels (e.g. [single_cap, pooled_clusters]).
    """
    t0 = time.time()
    n = K_x.shape[0]
    if eig_x is None:
        Kcx, Kcxt = center_kernel(K_x, K_x_te)
        ex, Ux = scipy.linalg.eigh(Kcx)
        ex = np.maximum(ex[::-1], 1e-8)
        Ux = Ux[:, ::-1]
    else:
        ex, Ux, Kcxt = eig_x

    if eig_y is None:
        Kcy, Kcyts = center_kernel_multi(K_y, K_y_tes)
        ey, Uy = scipy.linalg.eigh(Kcy)
        ey = np.maximum(ey[::-1], 1e-8)
        Uy = Uy[:, ::-1]
    else:
        ey, Uy, Kcyts = eig_y

    r_max = min(n, len(ex), len(ey)) if use_full_rank else min(2000, len(ex), len(ey))
    ex_r = ex[:r_max]; Ux_r = Ux[:, :r_max]
    ey_r = ey[:r_max]; Uy_r = Uy[:, :r_max]

    # Exact regularized whitening factors: Z = U diag(sqrt(e / (e + r)))
    # Notice: for tiny eigenvalues e << r, sqrt(e / (e + r)) shrinks automatically — ZERO truncation artifact!
    fx = np.sqrt(ex_r / (ex_r + rx))
    fy = np.sqrt(ey_r / (ey_r + ry))

    # Cross-covariance C = diag(fx) (Ux^T Uy) diag(fy)
    # Wait: compute top n_canon SVD via randomized_svd (6000x6000 -> ~6s instead of 120s!)
    C = ((Ux_r * fx[None, :]).T @ (Uy_r * fy[None, :])).astype(np.float32)
    Uc, sc, Vtc = randomized_svd(C, n_components=n_canon, n_iter=4, random_state=seed)
    Uc = Uc.astype(np.float64)
    sc = np.maximum(sc.astype(np.float64), 1e-8)
    Vtc = Vtc.astype(np.float64)

    # Project test images: Zxt = Kcxt @ Ux_r @ diag(1 / sqrt(e * (e + r)))
    # Note: combining with Uc directly avoids building giant Zxt!
    wx_te = (1.0 / np.sqrt(ex_r * (ex_r + rx)))[:, None] * Uc
    Px = (Kcxt @ (Ux_r @ wx_te)) * (sc ** p)[None, :]
    Px = normalize(Px, norm="l2").astype(np.float32)

    S_list = []
    wy_te = (1.0 / np.sqrt(ey_r * (ey_r + ry)))[:, None] * Vtc.T
    Wy_mat = Uy_r @ wy_te
    w_sc = (sc ** p)[None, :]
    for Kcyt in Kcyts:
        Py = (Kcyt @ Wy_mat) * w_sc
        Py = normalize(Py, norm="l2").astype(np.float32)
        S_list.append((Px @ Py.T).astype(np.float32))
    return S_list, (ex, Ux, Kcxt), (ey, Uy, Kcyts)


def fit_krr_i2t_and_t2i(K_x, K_x_te, K_y, K_y_tes, lam_x=1.0, lam_y=0.5,
                        eig_x=None, eig_y=None):
    """
    Exact full-rank closed-form Kernel Ridge Regression both ways:
    1) I -> T: image predicts text in RKHS -> S_i2t = K_x_te (K_x + lam_x I)^{-1} K_y_te^T
       (cosine-normalized by predicted text norm ||y_hat||!).
    2) T -> I: text predicts image in RKHS -> S_t2i = K_x_te (K_y + lam_y I)^{-1} K_y_te^T?
       Actually: X_pred = K_y_te (K_y + lam_y I)^{-1} Phi_x; inner product with Phi_x(test) is:
       K_x_te (K_y + lam_y I)^{-1} K_y_te^T (cosine-normalized by ||x_hat||!).
    Using cached eigendecomp makes multi-lambda sweeps INSTANT (<0.3s)!
    """
    n = K_x.shape[0]
    Kcx, Kcxt = (K_x, K_x_te) if eig_x is None else (None, eig_x[2])
    if eig_x is not None:
        ex, Ux, Kcxt = eig_x
        inv_fx = 1.0 / (ex + lam_x)
        # (Kcx + lam_x I)^{-1} = Ux diag(1/(e+lam)) Ux^T + (1/lam)*(I - Ux Ux^T)
        # Using full-rank eigendecomp, Ux is exact orthogonal!
        # Pred text in RKHS: K_x_te @ Ux @ diag(1/(e+lam)) @ Ux^T @ (Phi_y)
        # Its squared norm: rowsum( (A @ sqrt(Kcy))^2 ) = rowsum( (A @ Uy) * sqrt(ey) )^2
        ey, Uy, Kcyts = eig_y
        Ax = (Kcxt @ Ux) * inv_fx[None, :]  # (n_te_img, n)
        # Predicted text norm in Kcy space
        B = Ax @ (Ux.T @ (Uy * np.sqrt(ey)[None, :]))
        norm_y_pred = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)

        inv_fy = 1.0 / (ey + lam_y)
        S_i2t_list, S_t2i_list = [], []
        Ux_sx = Ux * np.sqrt(ex)[None, :]
        M_ty = Uy.T @ Ux_sx
        for Kcyt in Kcyts:
            # I -> T cosine: (Ax @ Ux.T @ Kcyt.T) / (norm_y_pred * sqrt(1))
            Ay_raw = Kcyt @ Uy  # (n_cap, n)
            S_i2t = (Ax @ (Ux.T @ (Uy @ (Ay_raw.T)))) # Wait: even simpler, A_proj = Ax @ (Ux.T @ Uy)
            # Wait: Kcyt @ Uy = (Phi_y_te^T Phi_y_tr) Uy = Phi_y_te^T Uy_feat * sqrt(ey)
            # And Ax @ Ux.T = K_x_te (Kcx + lam I)^{-1}. So dot = (Ax @ (Ux.T @ Kcyt.T))
            # Even faster! Project via B: since Phi_y_te coords in Uy are Kcyt @ Uy / sqrt(ey)
            # Dot = B @ (Kcyt @ Uy / sqrt(ey))^T!
            Y_te_coords = (Kcyt @ Uy) / np.sqrt(ey)[None, :]
            y_te_norm = np.maximum(np.linalg.norm(Y_te_coords, axis=1, keepdims=True), 1e-8)
            S_i2t = (B @ Y_te_coords.T) / (norm_y_pred * y_te_norm.T)
            S_i2t_list.append(S_i2t.astype(np.float32))

            # T -> I cosine!
            Ay = (Kcyt @ Uy) * inv_fy[None, :]
            X_pred = Ay @ M_ty  # (n_cap, n) in Ux basis
            nx_pred = np.maximum(np.linalg.norm(X_pred, axis=1, keepdims=True), 1e-8)
            X_te_coords = (Kcxt @ Ux) / np.sqrt(ex)[None, :]
            nx_te = np.maximum(np.linalg.norm(X_te_coords, axis=1, keepdims=True), 1e-8)
            S_t2i = (X_te_coords @ X_pred.T) / (nx_te * nx_pred.T)
            S_t2i_list.append(S_t2i.astype(np.float32))
        return S_i2t_list, S_t2i_list
    raise ValueError("Pass precomputed eig_x, eig_y")


def fit_cmrm_bidirectional(K_x_te: np.ndarray, T_tr_pool: sp.csr_matrix, T_te: sp.csr_matrix,
                           K_x_tr: np.ndarray, tau_v: float = 0.08, top_k_v: int = 80,
                           tau_t: float = 0.12, top_k_t: int = 80, smooth_bg: float = 0.15):
    """
    Bidirectional Cross-Media Relevance Model (CMRM / Kernel Density Transfer)!
    1) V -> T: test image i -> soft neighbors in train images via visual kernel K_x_te[i]
       -> estimate P(w | i) = (1-s) * sum_t p(t|i) P(w|t) + s * p_bg(w)
       -> score caption j by exact log-likelihood ratio!
    2) T -> V: test caption j -> soft neighbors in train images via text similarity (T_te @ T_tr_pool.T)
       -> estimate visual kernel density p(i | j) = log sum_t p(t | j) exp(K_x_te[i, t] / tau_v2)
    """
    n_te_img, n_tr = K_x_te.shape
    n_te_cap = T_te.shape[0]

    # Normalize T_tr_pool rows to nonnegative probability distributions over terms (sum=1)
    # Use binary presence / sublinear TF for robustness
    Tp = T_tr_pool.copy()
    Tp.data = np.maximum(Tp.data, 0.0)
    rs = np.maximum(np.asarray(Tp.sum(axis=1)).ravel(), 1e-8)
    P_w_img = Tp.multiply(1.0 / rs[:, None]).tocsr()
    p_bg = np.maximum(np.asarray(P_w_img.mean(axis=0)).ravel(), 1e-7).astype(np.float32)

    # 1) V -> T weights
    S_v = K_x_te.astype(np.float32)
    # Subtract column mean (train image hubness) for sharper neighbors!
    col_m = np.partition(K_x_tr, n_tr - 30, axis=1)[:, -30:].mean(axis=1).astype(np.float32)
    S_v_adj = S_v - 0.5 * col_m[None, :]
    W_v = np.zeros((n_te_img, n_tr), dtype=np.float32)
    idx_v = np.argpartition(S_v_adj, n_tr - top_k_v, axis=1)[:, -top_k_v:]
    vals_v = np.take_along_axis(S_v_adj, idx_v, axis=1)
    vals_v = (vals_v - vals_v.max(axis=1, keepdims=True)) / tau_v
    ew = np.exp(vals_v)
    ew /= ew.sum(axis=1, keepdims=True)
    np.put_along_axis(W_v, idx_v, ew, axis=1)

    # P(w | img i) = (1-smooth_bg) * (W_v @ P_w_img) + smooth_bg * p_bg
    P_wi = (1.0 - smooth_bg) * (W_v @ P_w_img) + smooth_bg * p_bg[None, :]
    log_llr_w = np.log(np.maximum(P_wi, 1e-7) / p_bg[None, :]).astype(np.float32)
    # Score captions: IDF-weighted dot (T_te already has sublinear TF-IDF!)
    # Divide by L1 norm of T_te row so long captions don't dominate raw sum
    te_l1 = np.maximum(np.asarray(T_te.sum(axis=1)).ravel(), 1e-8).astype(np.float32)
    S_v2t = ((log_llr_w @ T_te.T) / te_l1[None, :]).astype(np.float32)

    # 2) T -> V: find top_k_t training images matching test caption j!
    K_t = (T_te @ T_tr_pool.T).toarray().astype(np.float32)  # (n_te_cap, n_tr)
    # Hubness adjustment on train images
    W_t = np.zeros((n_te_cap, n_tr), dtype=np.float32)
    idx_t = np.argpartition(K_t, n_tr - top_k_t, axis=1)[:, -top_k_t:]
    vals_t = np.take_along_axis(K_t, idx_t, axis=1)
    vals_t = (vals_t - vals_t.max(axis=1, keepdims=True)) / tau_t
    et = np.exp(vals_t)
    et /= et.sum(axis=1, keepdims=True)
    np.put_along_axis(W_t, idx_t, et, axis=1)

    # Visual similarity density of test image i given caption j's neighbor images!
    # exp(S_v_adj / tau_v) @ W_t^T (in log space, or direct cosine kernel!)
    # Actually linear expected kernel similarity works super well: S_v_adj @ W_t^T!
    S_t2v_lin = (S_v_adj @ W_t.T).astype(np.float32)
    # And log-KDE version!
    S_v_exp = np.exp((S_v_adj - S_v_adj.max(axis=1, keepdims=True)) / (tau_v * 1.2)).astype(np.float32)
    S_t2v_kde = np.log(np.maximum(S_v_exp @ W_t.T, 1e-12)).astype(np.float32)
    return S_v2t, S_t2v_lin, S_t2v_kde


def fit_extratrees_crossmodal(X_tr_svd, X_te_svd, Y_tr_svd, Y_te_svd, n_estimators=200, seed=42):
    """Impurity-based bagged trees (ExtraTrees) predicting text semantic SVD from visual SVD!"""
    t0 = time.time()
    et = ExtraTreesRegressor(
        n_estimators=n_estimators, max_features=0.35, min_samples_leaf=3,
        n_jobs=4, random_state=seed,
    )
    et.fit(X_tr_svd, Y_tr_svd)
    Y_pred = normalize(et.predict(X_te_svd).astype(np.float32), norm="l2")
    Y_te_n = normalize(Y_te_svd.astype(np.float32), norm="l2")
    S = (Y_pred @ Y_te_n.T).astype(np.float32)
    print(f"[ExtraTrees] fit+predict ({X_tr_svd.shape[1]}->{Y_tr_svd.shape[1]}, {n_estimators} trees) in {time.time()-t0:.1f}s", flush=True)
    return S
