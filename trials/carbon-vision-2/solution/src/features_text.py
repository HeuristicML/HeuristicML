import re
import numpy as np
from scipy import linalg, sparse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.utils.extmath import randomized_svd

TOKEN_RE = re.compile(r"(?u)\b[a-zA-Z0-9]+\b")


def skipgram_analyzer(doc: str) -> list[str]:
    toks = TOKEN_RE.findall(doc.lower())
    n = len(toks)
    out = []
    for i in range(n):
        if i + 2 < n:
            out.append(f"{toks[i]}__{toks[i+2]}")
        if i + 3 < n:
            out.append(f"{toks[i]}__{toks[i+3]}")
    return out


def group_text(
    x_sparse: sparse.csr_matrix, owners: np.ndarray, n_images: int
) -> sparse.csr_matrix:
    n_caps = x_sparse.shape[0]
    p_mat = sparse.csr_matrix(
        (np.ones(n_caps, dtype=np.float32), (owners.astype(np.int32), np.arange(n_caps, dtype=np.int32))),
        shape=(n_images, n_caps),
    )
    grouped = p_mat @ x_sparse
    norms = np.sqrt(np.asarray(grouped.multiply(grouped).sum(axis=1)).ravel()) + 1e-8
    return (sparse.diags(1.0 / norms) @ grouped).tocsr()


def build_raw_text_matrices(tr_caps: list[str], te_caps: list[str]):
    vec_w = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9]+\b",
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vec_c = TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vec_sk = TfidfVectorizer(
        analyzer=skipgram_analyzer,
        min_df=3,
        max_df=0.90,
        sublinear_tf=True,
        dtype=np.float32,
    )

    xw_tr, xw_te = vec_w.fit_transform(tr_caps), vec_w.transform(te_caps)
    xc_tr, xc_te = vec_c.fit_transform(tr_caps), vec_c.transform(te_caps)
    xsk_tr, xsk_te = vec_sk.fit_transform(tr_caps), vec_sk.transform(te_caps)

    x_all_tr = sparse.hstack([np.sqrt(0.55) * xw_tr, np.sqrt(0.30) * xc_tr, np.sqrt(0.15) * xsk_tr]).tocsr()
    x_all_te = sparse.hstack([np.sqrt(0.55) * xw_te, np.sqrt(0.30) * xc_te, np.sqrt(0.15) * xsk_te]).tocsr()
    return x_all_tr, x_all_te


def build_multiview_text_kernels_and_bm25(
    tr_caps: list[str],
    te_caps: list[str],
    tr_owners: np.ndarray,
    n_tr: int,
    x_all_tr: sparse.csr_matrix,
    x_all_te: sparse.csr_matrix,
    kt_raw_tr: np.ndarray,
    kt_raw_te: np.ndarray,
    ki_tr: np.ndarray,
    center_fn,
):
    # 1. Excess Visual-R^2 per n-gram on training data
    u_vis, s_vis, _ = randomized_svd(ki_tr, n_components=420, n_iter=3, random_state=42)
    s_vis = np.maximum(s_vis, 0.0)
    shrink2 = s_vis / (s_vis + 1.0)
    null_r2 = float(np.sum(shrink2) / (n_tr - 1.0))
    u_vis_w = (u_vis * np.sqrt(shrink2)[None, :]).astype(np.float32)

    p_owner = sparse.csr_matrix(
        (np.full(len(tr_owners), 0.2, dtype=np.float32), (tr_owners, np.arange(len(tr_owners)))),
        shape=(n_tr, len(tr_owners)),
    )
    y_img_ng = (p_owner @ x_all_tr).tocsc()
    col_var = np.maximum(
        np.asarray(y_img_ng.multiply(y_img_ng).mean(axis=0)).ravel()
        - np.asarray(y_img_ng.mean(axis=0)).ravel() ** 2,
        1e-8,
    )
    raw_r2 = np.sum((u_vis_w.T @ y_img_ng) ** 2, axis=0) / (n_tr * col_var)
    excess_r2 = np.maximum(0.0, raw_r2 - null_r2)
    df_ng = np.asarray((y_img_ng > 0).sum(axis=0)).ravel()
    prior_ex = float(np.median(excess_r2[df_ng >= 10]))
    eb_ex_r2 = (df_ng * excess_r2 + 4.0 * prior_ex) / (df_ng + 4.0)
    vis_w_ng = (0.10 + np.power(np.maximum(eb_ex_r2, 0.0), 0.55)).astype(np.float32)

    xv_tr = x_all_tr @ sparse.diags(vis_w_ng)
    xv_te = x_all_te @ sparse.diags(vis_w_ng)
    xv_tr = sparse.diags(1.0 / (np.sqrt(np.asarray(xv_tr.multiply(xv_tr).sum(axis=1)).ravel()) + 1e-8)) @ xv_tr
    xv_te = sparse.diags(1.0 / (np.sqrt(np.asarray(xv_te.multiply(xv_te).sum(axis=1)).ravel()) + 1e-8)) @ xv_te
    gv_tr = group_text(xv_tr, tr_owners, n_tr)

    # 2. Paraphrase-Invariant PLDA Subspace across 5-caption owner groups
    d_pca = 1300
    _, _, vt_svd = randomized_svd(gv_tr, n_components=d_pca, n_iter=2, random_state=42)
    v_basis = vt_svd.T
    z_tr_ind = (xv_tr @ v_basis).astype(np.float32)
    z_te_ind = (xv_te @ v_basis).astype(np.float32)
    z_tr_mean = (p_owner @ z_tr_ind).astype(np.float64)
    g_mu = z_tr_mean.mean(axis=0, keepdims=True)
    sb = ((z_tr_mean - g_mu).T @ (z_tr_mean - g_mu)) / n_tr
    diff_w = z_tr_ind.astype(np.float64) - z_tr_mean[tr_owners]
    sw = (diff_w.T @ diff_w) / len(tr_owners)
    lda_evals, lda_evecs = linalg.eigh(sb, sw + 1e-4 * np.eye(d_pca))
    lda_evals = np.maximum(lda_evals[::-1], 0.0)
    lda_evecs = lda_evecs[:, ::-1]
    plda_w = np.sqrt(lda_evals[:950] / (0.15 + lda_evals[:950]))
    proj_plda = (lda_evecs[:, :950] * plda_w[None, :]).astype(np.float32)
    g_mu32 = g_mu.astype(np.float32)

    e_tr_grp = (z_tr_mean.astype(np.float32) - g_mu32) @ proj_plda
    e_tr_grp /= (np.linalg.norm(e_tr_grp, axis=1, keepdims=True) + 1e-8)
    e_te_cap = (z_te_ind - g_mu32) @ proj_plda
    e_te_cap /= (np.linalg.norm(e_te_cap, axis=1, keepdims=True) + 1e-8)

    # 3. Cross-Caption Same-Image Word-Word Shifted PPMI + SVD Distributional Embeddings
    cvec = CountVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9]+\b",
        min_df=3,
        max_df=0.85,
        binary=True,
        dtype=np.float32,
    )
    bw_tr = cvec.fit_transform(tr_caps)
    bw_te = cvec.transform(te_caps)
    b_img_w = (p_owner * 5.0) @ bw_tr
    cooc = (b_img_w.T @ b_img_w).toarray().astype(np.float32)
    p_i = np.sum(cooc, axis=1, keepdims=True) + 1e-8
    p_j_sm = np.sum(np.power(cooc, 0.75), axis=0, keepdims=True) + 1e-8
    sppmi = np.maximum(
        0.0,
        np.log(np.maximum(cooc * np.sum(p_j_sm) / (p_i @ p_j_sm), 1e-8)) - np.float32(np.log(1.5)),
    )
    u_w, s_w, _ = randomized_svd(sppmi, n_components=320, n_iter=2, random_state=42)
    idf_w = np.log((n_tr + 1.0) / (np.asarray((b_img_w > 0).sum(axis=0)).ravel() + 1.0)) + 1.0
    y_cw = b_img_w.tocsc()
    cv_w = np.maximum(
        np.asarray(y_cw.multiply(y_cw).mean(axis=0)).ravel()
        - np.asarray(y_cw.mean(axis=0)).ravel() ** 2,
        1e-8,
    )
    ex_w = np.maximum(0.0, np.sum((u_vis_w.T @ y_cw) ** 2, axis=0) / (n_tr * cv_w) - null_r2)
    w_emb = sparse.diags((idf_w * (0.12 + np.power(ex_w, 0.5))).astype(np.float32)) @ (
        u_w * np.sqrt(s_w)[None, :]
    )
    sppmi_tr_grp = p_owner @ (bw_tr @ w_emb)
    sppmi_te_cap = bw_te @ w_emb
    sppmi_tr_grp /= (np.linalg.norm(sppmi_tr_grp, axis=1, keepdims=True) + 1e-8)
    sppmi_te_cap /= (np.linalg.norm(sppmi_te_cap, axis=1, keepdims=True) + 1e-8)

    kt_vis_tr, kt_vis_te = center_fn((gv_tr @ gv_tr.T).toarray(), (xv_te @ gv_tr.T).toarray())
    kt_plda_tr, kt_plda_te = center_fn(e_tr_grp @ e_tr_grp.T, e_te_cap @ e_tr_grp.T)
    kt_sppmi_tr, kt_sppmi_te = center_fn(sppmi_tr_grp @ sppmi_tr_grp.T, sppmi_te_cap @ sppmi_tr_grp.T)

    kt_comb_tr = (0.15 * kt_raw_tr + 0.40 * kt_vis_tr + 0.30 * kt_plda_tr + 0.15 * kt_sppmi_tr).astype(np.float32)
    kt_comb_te = (0.15 * kt_raw_te + 0.40 * kt_vis_te + 0.30 * kt_plda_te + 0.15 * kt_sppmi_te).astype(np.float32)
    dt_all = np.float32(np.trace(kt_comb_tr) / n_tr)
    kt_comb_tr /= dt_all
    kt_comb_te /= dt_all

    # 4. BM25 Excess-R^2 Visual Concept Matrix
    cnt_vec = CountVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9]+\b",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.85,
        dtype=np.float32,
    )
    cw_tr = cnt_vec.fit_transform(tr_caps).tocsr()
    cw_te = cnt_vec.transform(te_caps).tocsr()
    dl_tr = np.asarray(cw_tr.sum(axis=1)).ravel()
    dl_te = np.asarray(cw_te.sum(axis=1)).ravel()
    avgdl = float(np.mean(dl_tr))

    def to_bm25(mat, dl):
        mat = mat.tocoo()
        denom = mat.data + 1.2 * (1.0 - 0.45 + 0.45 * (dl[mat.row] / avgdl))
        return sparse.csr_matrix((mat.data * 2.2 / (denom + 1e-8), (mat.row, mat.col)), shape=mat.shape)

    bm_tr = to_bm25(cw_tr, dl_tr)
    bm_te = to_bm25(cw_te, dl_te)
    df_bm = np.asarray(((p_owner * 5.0 @ (cw_tr > 0)) > 0).sum(axis=0)).ravel()
    idf_bm = np.log((n_tr - df_bm + 0.5) / (df_bm + 0.5) + 1.0).astype(np.float32)
    y_bm = (p_owner @ bm_tr).tocsc()
    cv_b = np.maximum(
        np.asarray(y_bm.multiply(y_bm).mean(axis=0)).ravel()
        - np.asarray(y_bm.mean(axis=0)).ravel() ** 2,
        1e-8,
    )
    ex_b = np.maximum(0.0, np.sum((u_vis_w.T @ y_bm) ** 2, axis=0) / (n_tr * cv_b) - null_r2)
    bm_w = sparse.diags((idf_bm * (0.08 + np.power(ex_b, 0.55))).astype(np.float32))
    k_bm_tr_te = ((p_owner @ bm_tr @ bm_w) @ (bm_te @ bm_w).T).toarray().astype(np.float32)
    k_bm_tr_te -= k_bm_tr_te.mean(axis=0, keepdims=True)

    # 5. Test-gallery caption-caption paraphrase similarity matrix (PLDA + Vis-TFIDF)
    sim_tt = (0.30 * (xv_te @ xv_te.T).toarray() + 0.70 * (e_te_cap @ e_te_cap.T)).astype(np.float32)
    np.fill_diagonal(sim_tt, 0.0)

    return kt_comb_tr, kt_comb_te, k_bm_tr_te, sim_tt
