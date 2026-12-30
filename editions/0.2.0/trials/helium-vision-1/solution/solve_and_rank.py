import gc
import json
import os
import time
from collections import Counter
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd

from features_text import build_vocab_and_bow, build_cooc_ppmi_and_llr, train_ibm1_cross_caption, stem_tokens
from models_crossmodal import build_text_views_all
from joint_inference import greedy_init_size5, optimize_joint_swaps, sa_optimize_size5, smart_mcmc_perm_marginals
from metrics import compute_recalls, format_metrics, compute_csls, cluster_purity_stats


KERNEL_WEIGHTS = {
    "cs": 1.0,
    "dsift_fv": 1.1,
    "dsift_bovw": 0.6,
    "csift_fv": 2.0,
    "lcs_fv": 1.7,
    "lcs_bovw": 0.8,
    "cn": 0.5,
    "lab_glob": 2.2,
    "lab_sfg": 2.5,
    "lab_sbg": 1.5,
    "lab_top": 0.4,
    "lab_mid": 0.8,
    "lab_bot": 0.5,
    "lab_cen": 1.0,
    "lab_bor": 0.6,
    "lab_bovw": 0.8,
    "pfv_glob": 1.5,
    "pfv_sfg": 1.5,
    "pfv_top": 0.3,
    "pfv_mid": 0.6,
    "pfv_bot": 0.4,
    "gab_glob": 1.5,
    "gab_sfg": 1.6,
    "gab_top": 0.3,
    "gab_mid": 0.6,
    "gab_bot": 0.4,
}


def to_csr_v(tl, v):
    r, c, d = [], [], []
    for i, ts in enumerate(tl):
        for w in set(ts):
            wi = v.get(w)
            if wi is not None:
                r.append(i); c.append(wi); d.append(1.0)
    return sp.csr_matrix((np.array(d, np.float32), (r, c)), shape=(len(tl), len(v)))


def ibm1_bern(B, t_mat, pb, null_prob=0.15):
    lens = np.maximum(np.asarray(B.sum(1)).ravel(), 1.0).astype(np.float32)
    Bn = B.multiply(1.0 / lens[:, None]).tocsr()
    M = (Bn @ t_mat).astype(np.float32)
    p_same = np.clip(null_prob * pb[None, :] + (1.0 - null_prob) * M, 1e-7, 1.0 - 1e-7)
    p_diff = np.clip(pb[None, :], 1e-7, 1.0 - 1e-7)
    log_pos = np.log(p_same / p_diff).astype(np.float32)
    log_neg = np.log((1.0 - p_same) / (1.0 - p_diff)).astype(np.float32)
    LLR = log_neg.sum(axis=1, keepdims=True) + ((log_pos - log_neg) @ B.T).astype(np.float32)
    S = 0.5 * (LLR + LLR.T)
    np.fill_diagonal(S, 0.0)
    return S


def ibm_expand_sqrt(B, t_mat):
    lens = np.maximum(np.asarray(B.sum(1)).ravel(), 1.0).astype(np.float32)
    E = (B.multiply(1.0 / lens[:, None]).tocsr() @ t_mat).astype(np.float32)
    return normalize(np.sqrt(np.maximum(E, 0.0)), norm="l2")


def ibm_expand_lift(B, t_mat, pb, null_p=0.15):
    lens = np.maximum(np.asarray(B.sum(1)).ravel(), 1.0).astype(np.float32)
    M = (B.multiply(1.0 / lens[:, None]).tocsr() @ t_mat).astype(np.float32)
    L = np.maximum(0.0, np.log((null_p * pb[None, :] + (1.0 - null_p) * M) / np.maximum(pb[None, :], 1e-7)))
    return normalize(L.astype(np.float32), norm="l2")


def build_qe_mat(S_mat: np.ndarray, top_k: int = 4, tau: float = 2.0, self_w: float = 0.5):
    N = S_mat.shape[0]
    Sc = S_mat.copy()
    np.fill_diagonal(Sc, -1e9)
    idx = np.argpartition(Sc, N - top_k, axis=1)[:, -top_k:]
    vals = np.take_along_axis(Sc, idx, axis=1)
    vals = (vals - vals.max(axis=1, keepdims=True)) / tau
    ew = np.exp(vals)
    ew /= ew.sum(axis=1, keepdims=True)
    rows = np.concatenate([np.arange(N), np.repeat(np.arange(N), top_k)])
    cols = np.concatenate([np.arange(N), idx.ravel()])
    data = np.concatenate([
        np.full(N, self_w, np.float32),
        (ew * (1.0 - self_w)).ravel().astype(np.float32),
    ])
    return sp.csr_matrix((data, (rows, cols)), shape=(N, N))



def sym_top_eig(Kc: np.ndarray, r_top: int, seed: int = 42):
    """Fast, hang-free top-r symmetric PSD eigendecomposition via deterministic randomized SVD."""
    n = Kc.shape[0]
    r = min(r_top, n)
    if n <= 2000:
        ev, U = scipy.linalg.eigh(Kc, overwrite_a=False)
        ev = np.maximum(ev[::-1][:r], 1e-7).astype(np.float32)
        U = np.ascontiguousarray(U[:, ::-1][:, :r], dtype=np.float32)
        return ev, U
    U, s, _ = randomized_svd(Kc, n_components=r, n_oversamples=24, n_iter=2, random_state=seed)
    U = np.ascontiguousarray(U, dtype=np.float32)
    # Exact Rayleigh quotient to guard against any negative singular value sign from tiny negative eigenvalues
    rq = np.sum(U * (Kc @ U), axis=0)
    idx = np.argsort(rq)[::-1]
    ev = np.maximum(rq[idx], 1e-7).astype(np.float32)
    U = np.ascontiguousarray(U[:, idx], dtype=np.float32)
    return ev, U

def znorm(X: np.ndarray) -> np.ndarray:
    return (X - X.mean()) / (X.std() + 1e-8)


def apply_bidirectional_diversification(S_base: np.ndarray, clusters: np.ndarray,
                                      k_ref: int = 10, alpha_col: float = 0.75,
                                      K_div: int = 10) -> np.ndarray:
    """
    1) Column max-margin hubness shift (100% T2I invariant!): subtracts alpha_col * mean(top-k_ref of col j).
    2) Per-row cluster diversification: lifts the best caption of each of row i's top-K_div distinct clusters
       above duplicate captions, strictly capped below col_top1[j] so T2I R@1 is 100% preserved!
    """
    n_img, n_cap = S_base.shape
    kr = min(k_ref, n_img)
    col_ref = np.partition(S_base, n_img - kr, axis=0)[-kr:, :].mean(axis=0, keepdims=True)
    S_t = S_base - alpha_col * col_ref

    # Best caption per cluster in each row i
    sub = S_t[:, clusters]  # (n_img, n_cl, 5)
    ord_s = np.argsort(-sub, axis=2)
    bv = np.take_along_axis(sub, ord_s[:, :, :1], axis=2)[:, :, 0]
    bj = clusters[np.arange(clusters.shape[0])[None, :], ord_s[:, :, 0]]
    co = np.argsort(-bv, axis=1)

    ct1 = np.argmax(S_t, axis=0)
    cap_v = S_t[ct1, np.arange(n_cap)]
    rm = S_t.max(axis=1)
    S_out = S_t.copy()
    kd = min(K_div, clusters.shape[0])
    for i in range(n_img):
        for r, j in enumerate(bj[i, co[i, :kd]]):
            targ = rm[i] + 1e-3 * (kd - r)
            if S_t[i, j] < cap_v[j]:
                targ = min(targ, cap_v[j] - 1e-4 * (r + 1))
            S_out[i, j] = max(S_out[i, j], targ)
    return S_out.astype(np.float32)


def solve(train_caps, train_owners, n_img_tr, test_caps, gram_dir, eval_owners=None,
          tr_idx=None, te_idx=None, gram_te_suffix="de"):
    """
    tr_idx / te_idx optionally slice train/test from a larger cached Gram (for internal CV!).
    """
    t0 = time.time()
    n_te_cap = len(test_caps)

    # 1. Text vocab, PPMI-SVD, and IBM1 EM (exact, zero gradients!)
    vocab, tr_toks, te_toks, B_tr, B_te, _, _, idf, p_bg = build_vocab_and_bow(train_caps, test_caps, min_df=2)
    tr_st = [stem_tokens(t) for t in tr_toks]
    te_st = [stem_tokens(t) for t in te_toks]
    df_s = Counter()
    for ts in tr_st:
        df_s.update(set(ts))
    vs = {w: i for i, w in enumerate(sorted(w for w, c in df_s.items() if c >= 2))}
    Bs_tr = to_csr_v(tr_st, vs)
    Bs_te = to_csr_v(te_st, vs)
    pbs = (np.asarray(Bs_tr.sum(0)).ravel() + 1.0) / (len(train_caps) + 2.0)
    idf_s = np.log((len(train_caps) + 1.0) / (np.asarray(Bs_tr.sum(0)).ravel() + 1.0)) + 1.0

    cooc_w = build_cooc_ppmi_and_llr(B_tr, train_owners, n_img_tr, idf, svd_dim=300)
    cooc_s = build_cooc_ppmi_and_llr(Bs_tr, train_owners, n_img_tr, idf_s, svd_dim=300)
    t_w, pb_w = train_ibm1_cross_caption(B_tr, train_owners, n_img_tr, p_bg, n_iter=15, null_prob=0.15)
    t_s, pb_s = train_ibm1_cross_caption(Bs_tr, train_owners, n_img_tr, pbs, n_iter=15, null_prob=0.15)

    # 2. Build strong caption-caption similarity matrix S_tt_txt (purely unsupervised on test gallery!)
    S_ibm_w = ibm1_bern(B_te, t_w, pb_w, 0.15)
    S_ibm_s = ibm1_bern(Bs_te, t_s, pb_s, 0.15)

    all_w = sorted(set(w for ts in tr_toks for w in ts) | set(w for ts in te_toks for w in ts))
    va = {w: i for i, w in enumerate(all_w)}
    df_tr_a = Counter()
    for ts in tr_toks:
        df_tr_a.update(set(ts))
    p_tr_a = np.array([(df_tr_a.get(w, 0) + 0.5) / (len(train_caps) + 1.0) for w in all_w], dtype=np.float32)
    Ba_te = to_csr_v(te_toks, va)
    w_a = np.log((100.0 * p_tr_a + 1.0) / (100.0 * p_tr_a)).astype(np.float32)
    S_dm = (Ba_te.multiply(w_a[None, :]) @ Ba_te.T).toarray().astype(np.float32)
    np.fill_diagonal(S_dm, 0.0)

    tr_sb = [[f"{ts[i]}_{ts[i+1]}" for i in range(len(ts) - 1)] for ts in tr_st]
    te_sb = [[f"{ts[i]}_{ts[i+1]}" for i in range(len(ts) - 1)] for ts in te_st]
    all_sb = sorted(set(w for ts in tr_sb for w in ts) & set(w for ts in te_sb for w in ts))
    vsb = {w: i for i, w in enumerate(all_sb)}
    df_sb_tr = Counter()
    for ts in tr_sb:
        df_sb_tr.update(set(ts))
    p_sb_tr = np.array([(df_sb_tr.get(w, 0) + 0.5) / (len(train_caps) + 1.0) for w in all_sb], dtype=np.float32)
    Bsb_te = to_csr_v(te_sb, vsb)
    w_sb = np.log((100.0 * p_sb_tr + 1.0) / (100.0 * p_sb_tr)).astype(np.float32)
    S_sb = (Bsb_te.multiply(w_sb[None, :]) @ Bsb_te.T).toarray().astype(np.float32)
    np.fill_diagonal(S_sb, 0.0)

    vch = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, dtype=np.float32)
    vch.fit(train_caps)
    T_ch_te = normalize(vch.transform(test_caps).tocsr())
    S_ch = (T_ch_te @ T_ch_te.T).toarray().astype(np.float32)
    np.fill_diagonal(S_ch, 0.0)

    S_tt_base = 0.50 * S_ibm_w + 0.50 * S_ibm_s + 0.40 * S_dm + 0.15 * S_sb + 4.0 * S_ch
    del S_ibm_w, S_ibm_s, S_dm, S_sb, S_ch
    k_csls_tt = min(20, n_te_cap - 1)
    rm20 = np.partition(S_tt_base, n_te_cap - k_csls_tt, axis=1)[:, -k_csls_tt:].mean(axis=1, keepdims=True)
    S_tt_c = S_tt_base - 0.5 * rm20 - 0.5 * rm20.T
    np.fill_diagonal(S_tt_c, 0.0)

    Sm = S_tt_c.copy()
    np.fill_diagonal(Sm, -1e9)
    P_soft = np.exp((Sm - Sm.max(axis=1, keepdims=True)) / 3.0)
    P_soft /= P_soft.sum(axis=1, keepdims=True)
    P_n = normalize(P_soft, norm="l2").astype(np.float32)
    S_2nd = (P_n @ P_n.T).astype(np.float32)
    np.fill_diagonal(S_2nd, 0.0)
    S_tt_txt = (S_tt_c + 12.0 * S_2nd).astype(np.float32)
    np.fill_diagonal(S_tt_txt, 0.0)
    del S_tt_base, S_tt_c, Sm, P_soft, P_n, S_2nd; gc.collect()
    print(f"[solve] S_tt_txt ready ({time.time()-t0:.1f}s)", flush=True)

    # 3. Text representations for cross-modal models
    agg_tr = sp.csr_matrix(
        (np.ones(len(train_owners), np.float32), (train_owners, np.arange(len(train_owners)))),
        shape=(n_img_tr, len(train_owners)),
    )
    tviews = build_text_views_all(train_caps, test_caps, train_owners, n_img_tr)
    F_tr_list = [
        tviews["T_tr_rich_pool"],
        normalize(agg_tr @ ibm_expand_sqrt(B_tr, t_w)),
        normalize(agg_tr @ ibm_expand_sqrt(Bs_tr, t_s)),
        normalize(agg_tr @ ibm_expand_lift(Bs_tr, t_s, pb_s)),
        normalize(agg_tr @ normalize((B_tr.multiply(idf[None, :]) @ cooc_w["W_emb"]).astype(np.float32))),
        normalize(agg_tr @ normalize((Bs_tr.multiply(idf_s[None, :]) @ cooc_s["W_emb"]).astype(np.float32))),
    ]
    F_te_list = [
        tviews["T_te_rich"],
        ibm_expand_sqrt(B_te, t_w),
        ibm_expand_sqrt(Bs_te, t_s),
        ibm_expand_lift(Bs_te, t_s, pb_s),
        normalize((B_te.multiply(idf[None, :]) @ cooc_w["W_emb"]).astype(np.float32)),
        normalize((Bs_te.multiply(idf_s[None, :]) @ cooc_s["W_emb"]).astype(np.float32)),
    ]
    # Two complementary semantic text kernel weightings for ensemble diversity!
    W_sem_A = [0.35, 0.15, 0.15, 0.15, 0.10, 0.10]  # balanced rich + IBM + lift + PPMI
    W_sem_B = [0.30, 0.25, 0.25, 0.00, 0.10, 0.10]  # heavier IBM1 sqrt + PPMI

    # Precompute component train Gram matrices (6 x float32)
    G_y_parts = []
    for Ft in F_tr_list:
        G = (Ft @ Ft.T).toarray() if sp.issparse(Ft) else (Ft @ Ft.T)
        G_y_parts.append(G.astype(np.float32))

    # 4. Load fused visual kernel K_x (single fused file if produced by extract_all.py, else sum individual files)
    fused_tr_p = os.path.join(gram_dir, "K_fused_tr.npy")
    fused_te_p = os.path.join(gram_dir, "K_fused_te.npy")
    if tr_idx is None and os.path.exists(fused_tr_p) and os.path.exists(fused_te_p):
        K_x = np.load(fused_tr_p).astype(np.float32, copy=False)
        K_x_te = np.load(fused_te_p).astype(np.float32, copy=False)
        n_te_img = K_x_te.shape[0]
        print(f"[solve] loaded K_fused (n_tr={n_img_tr}, n_te={n_te_img}) ({time.time()-t0:.1f}s)", flush=True)
    else:
        avail = {k: w for k, w in KERNEL_WEIGHTS.items() if os.path.exists(os.path.join(gram_dir, f"K_{k}_tr.npy"))}
        assert len(avail) >= 1, f"No Gram matrices found in {gram_dir}"
        ws = sum(avail.values())
        n_te_img = None
        K_x = None
        K_x_te = None
        for k, w in avail.items():
            Ktr_k = np.load(os.path.join(gram_dir, f"K_{k}_tr.npy"))
            if tr_idx is not None:
                Kte_k = Ktr_k[np.ix_(te_idx, tr_idx)]
                Ktr_k = Ktr_k[np.ix_(tr_idx, tr_idx)]
            else:
                p_te = os.path.join(gram_dir, f"K_{k}_{gram_te_suffix}.npy")
                if not os.path.exists(p_te):
                    p_te = os.path.join(gram_dir, f"K_{k}_te.npy")
                Kte_k = np.load(p_te)
            if K_x is None:
                n_te_img = Kte_k.shape[0]
                K_x = np.zeros((n_img_tr, n_img_tr), dtype=np.float32)
                K_x_te = np.zeros((n_te_img, n_img_tr), dtype=np.float32)
            K_x += np.float32(w / ws) * Ktr_k
            K_x_te += np.float32(w / ws) * Kte_k
        print(f"[solve] fused {len(avail)} visual kernels (n_tr={n_img_tr}, n_te={n_te_img}) ({time.time()-t0:.1f}s)", flush=True)

    # Eigendecompose K_x once!
    rm_x = K_x.mean(1, keepdims=True); cm_x = K_x.mean(0, keepdims=True); gm_x = K_x.mean()
    Kcx = (K_x - rm_x - cm_x + gm_x).astype(np.float32)
    Kcxt = (K_x_te - K_x_te.mean(1, keepdims=True) - cm_x + gm_x).astype(np.float32)
    ex, Ux = sym_top_eig(Kcx, 3000, seed=42)
    del Kcx, K_x, K_x_te; gc.collect()

    # Build reusable scorer for both text views (semA & semB)!
    def fit_text_view(W_sem, configs_kcca, lx_krr=0.6, ly_krr=3.0, seed=42):
        Ky = sum(np.float32(w) * G for w, G in zip(W_sem, G_y_parts) if w > 0.0)
        cm_y = Ky.mean(0, keepdims=True); rm_y = Ky.mean(1, keepdims=True); gm_y = Ky.mean()
        ey, Uy = sym_top_eig((Ky - rm_y - cm_y + gm_y).astype(np.float32), 3000, seed=seed)
        del Ky

        r = min(3000, len(ex), len(ey))
        G_xy = (Ux[:, :r].T @ Uy[:, :r]).astype(np.float32)
        Gf = (Ux.T @ Uy).astype(np.float32)

        kcca_projs = []
        for (rx, ry, p, nc, wt) in configs_kcca:
            fx = np.sqrt(ex[:r] / (ex[:r] + rx)).astype(np.float32)
            fy = np.sqrt(ey[:r] / (ey[:r] + ry)).astype(np.float32)
            Uc, sc, Vtc = randomized_svd((G_xy * fx[:, None]) * fy[None, :], n_components=nc, n_oversamples=20, n_iter=3, random_state=seed)
            sc = np.maximum(sc.astype(np.float32), 1e-7)
            w_sc = (sc ** p)[None, :]
            Wx = (Ux[:, :r] * (1.0 / np.sqrt(ex[:r] * (ex[:r] + rx)))[None, :]) @ Uc.astype(np.float32)
            Px = normalize((Kcxt @ Wx) * w_sc).astype(np.float32)
            Wy = (Uy[:, :r] * (1.0 / np.sqrt(ey[:r] * (ey[:r] + ry)))[None, :]) @ Vtc.T.astype(np.float32)
            kcca_projs.append((wt, Px, Wy, w_sc))

        sq_ey = np.sqrt(ey).astype(np.float32)
        sq_ex = np.sqrt(ex).astype(np.float32)
        B_i2t = ((Kcxt @ Ux) * (1.0 / (ex + lx_krr)).astype(np.float32)[None, :]) @ (Gf * sq_ey[None, :])
        B_i2t_n = np.maximum(np.linalg.norm(B_i2t, axis=1, keepdims=True), 1e-8)
        X_te_c = (Kcxt @ Ux) / sq_ex[None, :]
        n_xt = np.maximum(np.linalg.norm(X_te_c, axis=1, keepdims=True), 1e-8)
        Gt_sx = (Gf.T * sq_ex[None, :]).astype(np.float32)
        inv_fy = (1.0 / (ey + ly_krr)).astype(np.float32)[None, :]

        def score_agg(agg_mat):
            Ky_te = None
            for w, Ft, Fd in zip(W_sem, F_tr_list, F_te_list):
                if w <= 0.0:
                    continue
                Fq = Fd if agg_mat is None else normalize(agg_mat @ Fd)
                Kt = (Fq @ Ft.T).toarray() if sp.issparse(Fq) else (Fq @ Ft.T)
                if Ky_te is None:
                    Ky_te = np.float32(w) * Kt.astype(np.float32)
                else:
                    Ky_te += np.float32(w) * Kt.astype(np.float32)
            Kcyt = (Ky_te - Ky_te.mean(1, keepdims=True) - cm_y + gm_y).astype(np.float32)

            S_acc = None
            for (wt, Px, Wy, w_sc) in kcca_projs:
                Py = normalize((Kcyt @ Wy) * w_sc).astype(np.float32)
                Sk = znorm(Px @ Py.T)
                S_acc = (wt * Sk) if S_acc is None else (S_acc + wt * Sk)

            proj = Kcyt @ Uy
            Yt_c = proj / sq_ey[None, :]
            n_yt = np.maximum(np.linalg.norm(Yt_c, axis=1, keepdims=True), 1e-8)
            S_i2t = znorm((B_i2t @ Yt_c.T) / (B_i2t_n * n_yt.T))

            Xp = (proj * inv_fy) @ Gt_sx
            n_xp = np.maximum(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-8)
            S_t2i = znorm((X_te_c @ Xp.T) / (n_xt * n_xp.T))
            return (S_acc + 0.22 * S_i2t + 0.13 * S_t2i).astype(np.float32)

        return score_agg

    scorer_A = fit_text_view(
        W_sem_A,
        [(1.0, 0.8, 3.0, 900, 0.35), (0.8, 0.6, 3.5, 900, 0.30)],
        lx_krr=0.6, ly_krr=3.0, seed=42
    )
    scorer_B = fit_text_view(
        W_sem_B,
        [(1.0, 0.8, 3.0, 900, 0.40), (1.3, 1.0, 3.0, 900, 0.25)],
        lx_krr=0.6, ly_krr=3.0, seed=101
    )
    del G_y_parts, Ux, ex; gc.collect()

    def score_both(agg_mat):
        return (0.60 * znorm(scorer_A(agg_mat)) + 0.40 * znorm(scorer_B(agg_mat))).astype(np.float32)

    S_indiv = score_both(None)
    S_indiv_c = compute_csls(S_indiv, 10, 10, 0.5, 0.5)
    if eval_owners is not None:
        print(f"[solve] INDIV S_ens+CSLS: {format_metrics(compute_recalls(S_indiv_c, eval_owners))}", flush=True)

    # 5. Size-5 clustering on strong text-only S_tt_txt + SA escape + alternating joint Hungarian refinement!
    # Start from text-only greedy + 2-opt + SA (higher purity than noisy visual term!)
    a0 = greedy_init_size5(S_tt_txt)
    assign, clusters, sum_in, _ = optimize_joint_swaps(S_tt_txt, S_indiv_c, a0, 0.0, 40, 60)
    assign, clusters, sum_in = sa_optimize_size5(S_tt_txt, S_indiv_c, assign.copy(), 0.0, n_steps=800000, t_start=3.0, t_end=0.05, seed=42)
    assign, clusters, sum_in, _ = optimize_joint_swaps(S_tt_txt, S_indiv_c, assign, 0.0, 40, 60)
    if eval_owners is not None:
        st = cluster_purity_stats(assign, eval_owners)
        print(f"[solve] text-only+SA cluster: purity={100*st['mean_purity']:.2f} ex5={st['exact_5_of_5']} F1={100*st['pair_f1']:.2f}", flush=True)

    # Alternating joint Hungarian alignment on POOLED 5-caption clusters + mild joint 2-opt swaps
    n_cl = n_te_img
    for rnd in range(3):
        agg_c = sp.csr_matrix((np.ones(n_te_cap, np.float32), (assign, np.arange(n_te_cap))), shape=(n_cl, n_te_cap))
        M_pool = score_both(agg_c)
        M_match = 0.75 * compute_csls(M_pool, 10, 10, 0.5, 0.5) + 0.25 * M_pool
        r_ind, c_ind = linear_sum_assignment(-M_match)
        old_to_img = np.empty(n_cl, dtype=np.int32)
        old_to_img[c_ind] = r_ind
        assign = old_to_img[assign].astype(np.int32)
        alpha_it = 0.8 if rnd < 2 else 1.2
        assign, clusters, sum_in, nsw = optimize_joint_swaps(S_tt_txt, S_indiv_c, assign, alpha_it=alpha_it, n_iters=25, L_nbr=60)
        if eval_owners is not None:
            st = cluster_purity_stats(assign, eval_owners)
            print(f"[solve] joint rnd {rnd+1} (swaps={nsw}): purity={100*st['mean_purity']:.2f} ex5={st['exact_5_of_5']} F1={100*st['pair_f1']:.2f}", flush=True)

    # Final pooled cluster cross-modal matrix!
    agg_c = sp.csr_matrix((np.ones(n_te_cap, np.float32), (assign, np.arange(n_te_cap))), shape=(n_cl, n_te_cap))
    M_pool = score_both(agg_c)
    M_pool_c = compute_csls(M_pool, 10, 10, 0.5, 0.5)

    # 6. Soft Text Query Expansion (dual scales averaged for smoothness!)
    Q1 = build_qe_mat(S_tt_txt, top_k=4, tau=2.0, self_w=0.50)
    Q2 = build_qe_mat(S_tt_txt, top_k=6, tau=2.8, self_w=0.45)
    S_qe1_c = compute_csls(score_both(Q1), 10, 10, 0.5, 0.5)
    S_qe2_c = compute_csls(score_both(Q2), 10, 10, 0.5, 0.5)
    S_qe_c = 0.6 * znorm(S_qe1_c) + 0.4 * znorm(S_qe2_c)
    if eval_owners is not None:
        print(f"[solve] SOFT_QE: {format_metrics(compute_recalls(S_qe_c, eval_owners))}", flush=True)

    # 7. Combine Individual + Soft-QE + Pooled-Cluster!
    S_base = 0.15 * znorm(S_indiv_c) + 0.50 * znorm(S_qe_c) + 0.35 * znorm(M_pool_c[:, assign])
    if eval_owners is not None:
        print(f"[solve] S_base (no div): {format_metrics(compute_recalls(S_base, eval_owners))}", flush=True)

    # 8. Column max-margin hubness shift + col-top1-safe per-row cluster diversification!
    S_final = apply_bidirectional_diversification(S_base, clusters, k_ref=10, alpha_col=0.75, K_div=10)
    if eval_owners is not None:
        print(f"[solve] FINAL (top10, a=0.75, col_cap): {format_metrics(compute_recalls(S_final, eval_owners))}", flush=True)
    print(f"[solve] total solve time: {time.time()-t0:.1f}s", flush=True)
    return S_final.astype(np.float32)


def main():
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    use_dev = os.environ.get("USE_DEV", "1") == "1"
    gram_dir = os.environ["GRAM_DIR"]
    out_dir = os.environ.get("OUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)

    train_caps = json.load(open("/data/train/input/captions.json"))
    train_owners = np.array(json.load(open("/data/train/owners.json")), dtype=np.int64)
    n_img_tr = int(train_owners.max()) + 1

    if use_dev and os.path.exists("/data/dev/owners.json"):
        dev_caps = json.load(open("/data/dev/input/captions.json"))
        dev_owners = np.array(json.load(open("/data/dev/owners.json")), dtype=np.int64)
        n_dev = int(dev_owners.max()) + 1
        train_caps = train_caps + dev_caps
        train_owners = np.concatenate([train_owners, dev_owners + n_img_tr])
        n_img_tr += n_dev
        print(f"[solve] combined train+dev: {n_img_tr} images, {len(train_caps)} captions", flush=True)

    test_caps = json.load(open(os.path.join(test_dir, "captions.json")))
    eval_owners = None
    if os.environ.get("EVAL_OWNERS"):
        eval_owners = np.array(json.load(open(os.environ["EVAL_OWNERS"])), dtype=np.int64)

    suf = os.environ.get("GRAM_TE_SUFFIX", "te")
    scores = solve(train_caps, train_owners, n_img_tr, test_caps, gram_dir, eval_owners=eval_owners, gram_te_suffix=suf)
    assert scores.shape == (len(test_caps) // 5, len(test_caps)), f"Bad shape {scores.shape}"
    assert np.all(np.isfinite(scores)), "Non-finite scores!"
    out_path = os.path.join(out_dir, "scores.npy")
    np.save(out_path, scores.astype(np.float32))
    print(f"[solve] saved {out_path} shape={scores.shape} dtype={scores.dtype}", flush=True)


if __name__ == "__main__":
    main()
