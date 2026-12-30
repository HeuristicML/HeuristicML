import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import bellman_ford, csgraph_from_dense


def zscore_matrix(S: np.ndarray) -> np.ndarray:
    m = float(np.mean(S, dtype=np.float64))
    sd = float(np.std(S, dtype=np.float64)) + 1e-8
    return ((S - m) / sd).astype(np.float32)


def dual_log_softmax_norm(
    S: np.ndarray, temp_row: float = 1.0, temp_col: float = 0.45, w_row: float = 0.60, w_col: float = 0.60
) -> np.ndarray:
    """
    Asymmetric Dual Log-Sum-Exp hubness suppression tailored for 5-captions-per-image
    row marginals (smooth temp_row=1.0) vs 1-image-per-caption column marginals (sharp temp_col=0.45).
    """
    Z = zscore_matrix(S)
    Zr = Z / float(temp_row)
    mr = np.max(Zr, axis=1, keepdims=True)
    lse_r = float(temp_row) * (mr + np.log(np.mean(np.exp(Zr - mr), axis=1, keepdims=True)))

    Zc = Z / float(temp_col)
    mc = np.max(Zc, axis=0, keepdims=True)
    lse_c = float(temp_col) * (mc + np.log(np.mean(np.exp(Zc - mc), axis=0, keepdims=True)))
    return (Z - float(w_row) * lse_r - float(w_col) * lse_c).astype(np.float32)


def build_topk_affinity(K: np.ndarray, top_k: int = 6, temp_scale: float = 0.48) -> sp.csr_matrix:
    """Row-normalized sparse top-k neighbor transition matrix (zero diagonal)."""
    n = K.shape[0]
    K_work = K.copy()
    np.fill_diagonal(K_work, -1e9)
    k = min(top_k, n - 1)
    idx = np.argpartition(K_work, -k, axis=1)[:, -k:]
    sims = np.take_along_axis(K_work, idx, axis=1)

    s_max = np.max(sims, axis=1, keepdims=True)
    s_std = np.std(sims, axis=1, keepdims=True) + 1e-4
    w = np.exp(np.clip((sims - s_max) / (temp_scale * s_std), -20.0, 0.0))
    w *= (sims > 0.0).astype(np.float32)
    w_sum = np.sum(w, axis=1, keepdims=True)
    w = np.where(w_sum > 1e-8, w / np.maximum(w_sum, 1e-8), 0.0)

    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = idx.ravel().astype(np.int32)
    return sp.csr_matrix((w.ravel().astype(np.float32), (rows, cols)), shape=(n, n))


def solve_bipartite_vickrey_gallery(S_in: np.ndarray, blend_csls: float = 0.0) -> np.ndarray:
    """
    Exact discrete combinatorial 5-to-1 bipartite matching (linear_sum_assignment)
    + Exact Bellman-Ford Hungarian dual shadow prices + Two-sided Multi-Unit Vickrey Margin.
    100% discrete graph search, zero gradient updates.
    """
    n_img, n_cap = S_in.shape
    if n_cap % n_img != 0:
        return S_in
    cap_mult = n_cap // n_img

    S = zscore_matrix(S_in).astype(np.float64)
    S_rep = np.repeat(-S, cap_mult, axis=0)
    ri, ci = linear_sum_assignment(S_rep)
    assigned_img = np.empty(n_cap, dtype=np.int32)
    assigned_img[ci] = ri // cap_mult

    order_by_img = np.argsort(assigned_img, kind="stable")
    S_grouped = S[:, order_by_img].reshape(n_img, n_img, cap_mult)
    S_diag = S_grouped[np.arange(n_img), np.arange(n_img), :]
    W_ki = np.min(S_diag[None, :, :] - S_grouped, axis=2)
    W_ki += 1e-11
    np.fill_diagonal(W_ki, 0.0)

    graph = np.full((n_img + 1, n_img + 1), np.inf, dtype=np.float64)
    graph[0, 1:] = 0.0
    graph[1:, 1:] = W_ki

    try:
        u = bellman_ford(csgraph_from_dense(graph, null_value=np.inf), directed=True, indices=0)[1:]
        if not np.all(np.isfinite(u)):
            raise ValueError("Non-finite dual potential")
    except Exception:
        bonus = np.zeros_like(S)
        bonus[assigned_img, np.arange(n_cap)] = 2.5
        return (S + bonus).astype(np.float32)

    v = S[assigned_img, np.arange(n_cap)] - u[assigned_img]

    phi = S - u[:, None]
    part_col = np.partition(phi, -2, axis=0)
    c_max1 = part_col[-1, :]
    c_max2 = part_col[-2, :]
    is_win = np.zeros((n_img, n_cap), dtype=bool)
    is_win[assigned_img, np.arange(n_cap)] = True
    col_thresh = np.where(is_win, c_max2[None, :], c_max1[None, :])
    vickrey_col = phi - col_thresh

    psi = S - v[None, :]
    k6 = cap_mult + 1
    part_row = np.partition(psi, -k6, axis=1)
    r_5th = part_row[:, -cap_mult]
    r_6th = part_row[:, -k6]
    row_thresh = np.where(is_win, r_6th[:, None], r_5th[:, None])
    vickrey_row = psi - row_thresh

    S_vickrey = 0.55 * vickrey_col + 0.45 * vickrey_row + float(blend_csls) * S
    return S_vickrey.astype(np.float32)


def joint_gallery_inference(
    model_scores: dict,
    K_CC_test: np.ndarray,
    alpha_cc: float = 0.22,
    k_cc: int = 6,
    vickrey_weight: float = 0.55,
) -> np.ndarray:
    """
    Full 5-Family Joint Gallery Inference Pipeline:
    1. Per-family Asymmetric Dual Log-Sum-Exp hubness calibration before cross-family fusion
    2. Sibling-Caption Paraphrase Linear Query Expansion over W_CC (preserving distinct images)
    3. 5-Family Multi-View Combinatorial Consensus Bipartite Matching + Two-Sided Vickrey Margins
    """
    f1 = zscore_matrix(
        dual_log_softmax_norm(
            0.53 * zscore_matrix(model_scores["kcca_macro"]) + 0.47 * zscore_matrix(model_scores["kcca_fine"])
        )
    )
    f2 = zscore_matrix(dual_log_softmax_norm(model_scores["kcca_rms_txt"]))
    f3 = zscore_matrix(dual_log_softmax_norm(model_scores["kcca_fv_spec"]))
    f4 = zscore_matrix(
        dual_log_softmax_norm(
            0.72 * zscore_matrix(model_scores["cca_30k"]) + 0.28 * zscore_matrix(model_scores["primal_ridge"])
        )
    )
    f5 = zscore_matrix(
        dual_log_softmax_norm(
            0.67 * zscore_matrix(model_scores["concept_ridge"]) + 0.33 * zscore_matrix(model_scores["i2t_ridge"])
        )
    )

    S_fam = zscore_matrix(0.28 * f1 + 0.23 * f2 + 0.09 * f3 + 0.28 * f4 + 0.12 * f5)

    if alpha_cc > 0 and K_CC_test is not None:
        W_cc = build_topk_affinity(K_CC_test, top_k=k_cc, temp_scale=0.48)
        qe_term = zscore_matrix((S_fam @ W_cc.T).astype(np.float32))
    else:
        qe_term = np.zeros_like(S_fam)

    Sd = zscore_matrix(
        dual_log_softmax_norm(S_fam + float(alpha_cc) * qe_term, temp_row=1.0, temp_col=0.45, w_row=0.55, w_col=0.55)
    )

    # 5 diverse family consensus views for discrete 5-to-1 optimal bipartite matching
    qe_sub = 0.20 * qe_term
    views = [
        Sd,
        zscore_matrix(dual_log_softmax_norm(f1 + qe_sub)),
        zscore_matrix(dual_log_softmax_norm(0.72 * f2 + 0.28 * f3 + qe_sub)),
        zscore_matrix(dual_log_softmax_norm(f4 + qe_sub)),
        zscore_matrix(dual_log_softmax_norm(0.65 * f5 + 0.35 * f4 + qe_sub)),
    ]

    vickrey_sum = np.zeros_like(Sd)
    for vw in views:
        vickrey_sum += zscore_matrix(solve_bipartite_vickrey_gallery(vw, blend_csls=0.0))
    Sv_consensus = zscore_matrix(vickrey_sum / float(len(views)))

    lam = float(vickrey_weight)
    return ((1.0 - lam) * Sd + lam * Sv_consensus).astype(np.float32)
