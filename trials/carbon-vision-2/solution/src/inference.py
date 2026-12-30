import numpy as np
from scipy import sparse
from scipy.special import logsumexp


def zscore_normalize(s: np.ndarray) -> np.ndarray:
    return (s - s.mean()) / (s.std() + 1e-8)


def csls_hubness_reduction(s: np.ndarray, k_i2t: int = 15, k_t2i: int = 5) -> np.ndarray:
    n_img, n_cap = s.shape
    ki = min(k_i2t, n_cap)
    kt = min(k_t2i, n_img)
    row_topk = np.partition(s, n_cap - ki, axis=1)[:, n_cap - ki:]
    r_i = row_topk.mean(axis=1, keepdims=True)
    col_topk = np.partition(s, n_img - kt, axis=0)[n_img - kt:, :]
    r_t = col_topk.mean(axis=0, keepdims=True)
    return 2.0 * s - r_i - r_t


def closed_gallery_coherence_and_bracket_mmr(
    s_ens: np.ndarray,
    sim_tt: np.ndarray,
) -> np.ndarray:
    n_img, n_cap = s_ens.shape

    # 1. Multi-scale CSLS hubness reduction
    sc1 = zscore_normalize(csls_hubness_reduction(s_ens, k_i2t=10, k_t2i=4))
    sc2 = zscore_normalize(csls_hubness_reduction(s_ens, k_i2t=20, k_t2i=7))
    sz = zscore_normalize(0.5 * sc1 + 0.5 * sc2)

    lp_r0 = 5.0 * sz - logsumexp(5.0 * sz, axis=1, keepdims=True)
    lp_c0 = 5.0 * sz - logsumexp(5.0 * sz, axis=0, keepdims=True)
    s_sym = 0.40 * sz + 0.60 * (0.5 * zscore_normalize(lp_r0) + 0.5 * zscore_normalize(lp_c0))

    # 2. Directional Bayesian Posterior Paraphrase Coherence for T2I column posterior
    k_coh = min(8, max(1, n_cap - 1))
    sim_pos = np.maximum(0.0, sim_tt - 0.18) ** 1.5
    top_k = np.argpartition(-sim_pos, k_coh, axis=1)[:, :k_coh]
    r_idx = np.repeat(np.arange(n_cap), k_coh)
    c_idx = top_k.ravel()
    w_coh = sparse.csr_matrix((sim_pos[r_idx, c_idx], (r_idx, c_idx)), shape=(n_cap, n_cap))
    w_coh_sym = 0.5 * (w_coh + w_coh.T)

    p_row = np.exp(7.0 * sz - logsumexp(7.0 * sz, axis=1, keepdims=True))
    coh = np.log((p_row @ w_coh_sym) + 1e-5)
    s_col_in = s_sym + 0.14 * zscore_normalize(coh) + 0.22 * zscore_normalize(s_sym @ w_coh_sym)
    s_col_csls = zscore_normalize(csls_hubness_reduction(s_col_in, k_i2t=15, k_t2i=5))
    lp_col_coh = 5.0 * s_col_csls - logsumexp(5.0 * s_col_csls, axis=0, keepdims=True)

    s_dir = 0.32 * sz + 0.68 * (0.45 * zscore_normalize(lp_r0) + 0.55 * zscore_normalize(lp_col_coh))

    if n_img <= 10 or n_cap <= 15:
        return s_dir

    # 3. Top-1-Preserving Column-Aligned Subtractive Bracket-MMR (exact T2I recall invariance + I2T diversification)
    cols_idx = np.arange(n_cap)
    c_ord0 = np.argsort(-s_dir, axis=0, kind="stable")
    top10_cmean = s_dir[c_ord0[:10], cols_idx].mean(axis=0, keepdims=True)
    s_m = s_dir - 0.20 * top10_cmean

    tau1 = 0.5 * (s_m[c_ord0[0], cols_idx] + s_m[c_ord0[1], cols_idx])
    tau5 = 0.5 * (s_m[c_ord0[4], cols_idx] + s_m[c_ord0[5], cols_idx])
    tau10 = 0.5 * (s_m[c_ord0[9], cols_idx] + s_m[c_ord0[10], cols_idx])
    eps = 1e-4

    low = np.full((n_img, n_cap), -1e9, dtype=np.float64)
    high = np.full((n_img, n_cap), 1e9, dtype=np.float64)
    low[c_ord0[0], cols_idx] = tau1 + eps
    for r in range(1, 5):
        low[c_ord0[r], cols_idx] = tau5 + eps
        high[c_ord0[r], cols_idx] = tau1 - eps
    for r in range(5, 10):
        low[c_ord0[r], cols_idx] = tau10 + eps
        high[c_ord0[r], cols_idx] = tau5 - eps
    for r in range(10, n_img):
        high[c_ord0[r], cols_idx] = tau10 - eps
    low = np.minimum(low, s_m)
    high = np.maximum(high, s_m)

    orig_top1 = np.argmax(s_dir, axis=1)
    s_out = s_m.copy()
    row_std = s_m.std(axis=1) + 1e-8
    pool_m = min(65, n_cap)
    lam_mmr = 1.65
    sim_thr = 0.265

    for i in range(n_img):
        t1 = int(orig_top1[i])
        row_max_m = float(np.max(s_m[i]))
        if high[i, t1] > row_max_m + 2.0 * eps:
            s_out[i, t1] = min(high[i, t1], row_max_m + 1e-3)

        cand = np.argpartition(-s_out[i], pool_m - 1)[:pool_m]
        cand = cand[np.argsort(-s_out[i, cand], kind="stable")]
        base_v = s_out[i, cand].copy()
        rem = list(cand)
        max_sim = np.zeros(len(rem), dtype=np.float64)
        r_sd = row_std[i]

        for _ in range(pool_m):
            bi = -1
            bv = -1e18
            for idx_r, cid_v in enumerate(rem):
                if cid_v < 0:
                    continue
                pen = lam_mmr * r_sd * max(0.0, max_sim[idx_r] - sim_thr)
                eff_val = max(low[i, cid_v], base_v[idx_r] - pen)
                if eff_val > bv:
                    bv = eff_val
                    bi = idx_r
            pick = rem[bi]
            s_out[i, pick] = bv
            rem[bi] = -1
            max_sim = np.maximum(max_sim, sim_tt[pick, [c if c >= 0 else 0 for c in rem]])

    return s_out
