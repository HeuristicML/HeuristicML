import numpy as np
from scipy import linalg
from sklearn.utils.extmath import randomized_svd


def center_kernels(k_tr: np.ndarray, k_te_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    col_mean = k_tr.mean(axis=0, keepdims=True)
    row_mean = k_tr.mean(axis=1, keepdims=True)
    grand_mean = k_tr.mean()
    k_tr_c = k_tr - col_mean - row_mean + grand_mean
    te_row_mean = k_te_tr.mean(axis=1, keepdims=True)
    k_te_c = k_te_tr - col_mean - te_row_mean + grand_mean
    return k_tr_c.astype(np.float32), k_te_c.astype(np.float32)


def solve_cka_mkl_weights(
    kc_tr_d: dict[str, np.ndarray],
    target_k_tr: np.ndarray,
    reg_ratio: float = 0.08,
) -> dict[str, float]:
    streams = list(kc_tr_d.keys())
    m_len = len(streams)
    n_tr = target_k_tr.shape[0]
    off_mask = ~np.eye(n_tr, dtype=bool)
    t_off = target_k_tr[off_mask].astype(np.float64)

    mm = np.zeros((m_len, m_len), dtype=np.float64)
    yy = np.zeros(m_len, dtype=np.float64)
    for i, si in enumerate(streams):
        ki_o = kc_tr_d[si][off_mask].astype(np.float64)
        yy[i] = np.dot(ki_o, t_off)
        for j in range(i, m_len):
            val = np.dot(ki_o, kc_tr_d[streams[j]][off_mask].astype(np.float64))
            mm[i, j] = mm[j, i] = val

    m_reg = mm + reg_ratio * np.diag(mm).mean() * np.eye(m_len)
    best_obj = -1e18
    best_w = np.full(m_len, 1.0 / m_len, dtype=np.float64)
    for mask_int in range(1, 1 << m_len):
        idx = [b for b in range(m_len) if (mask_int >> b) & 1]
        w_sub = linalg.solve(m_reg[np.ix_(idx, idx)], yy[idx], assume_a="pos")
        if np.all(w_sub >= 0):
            obj = 2.0 * np.dot(yy[idx], w_sub) - np.dot(w_sub, m_reg[np.ix_(idx, idx)] @ w_sub)
            if obj > best_obj:
                best_obj = obj
                best_w = np.zeros(m_len, dtype=np.float64)
                best_w[idx] = w_sub

    best_w /= (best_w.sum() + 1e-12)
    return {s: float(best_w[i]) for i, s in enumerate(streams)}


def combine_visual_kernels(
    kc_tr_d: dict[str, np.ndarray],
    kc_te_d: dict[str, np.ndarray],
    weights: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    n_tr = next(iter(kc_tr_d.values())).shape[0]
    ki_tr = sum(np.float32(w) * kc_tr_d[s] for s, w in weights.items() if w > 0)
    ki_te = sum(np.float32(w) * kc_te_d[s] for s, w in weights.items() if w > 0)
    d_scale = np.float32(np.trace(ki_tr) / n_tr)
    return ki_tr / d_scale, ki_te / d_scale


def solve_dual_ridge_pair(
    ki_tr: np.ndarray,
    ki_te: np.ndarray,
    kt_tr: np.ndarray,
    kt_te: np.ndarray,
    reg_i: float = 0.9,
    reg_t: float = 1.2,
):
    n_tr = ki_tr.shape[0]
    ci, li = linalg.cho_factor(
        ki_tr + np.float32(reg_i) * np.eye(n_tr, dtype=np.float32), lower=True, check_finite=False
    )
    ct, lt = linalg.cho_factor(
        kt_tr + np.float32(reg_t) * np.eye(n_tr, dtype=np.float32), lower=True, check_finite=False
    )
    s_i2t = (ki_te @ linalg.cho_solve((ci, li), kt_te.T, check_finite=False)).astype(np.float64)
    s_t2i = (kt_te @ linalg.cho_solve((ct, lt), ki_te.T, check_finite=False)).T.astype(np.float64)
    return s_i2t, s_t2i, (ci, li), (ct, lt)


def solve_full_kcca(
    ki_tr: np.ndarray,
    ki_te: np.ndarray,
    kt_tr: np.ndarray,
    kt_te: np.ndarray,
    kappa_i: float = 2.0,
    kappa_t: float = 1.8,
    n_components: int = 650,
    eig_power: float = 0.70,
) -> np.ndarray:
    n_tr = ki_tr.shape[0]
    ci, li = linalg.cho_factor(
        ki_tr + np.float32(kappa_i) * np.eye(n_tr, dtype=np.float32), lower=True, check_finite=False
    )
    ct, lt = linalg.cho_factor(
        kt_tr + np.float32(kappa_t) * np.eye(n_tr, dtype=np.float32), lower=True, check_finite=False
    )
    bi = linalg.cho_solve((ci, li), ki_tr, check_finite=False)
    bt = linalg.cho_solve((ct, lt), kt_tr, check_finite=False).T

    r = min(n_components, n_tr - 1)
    ur, sv, vtr = randomized_svd(bi @ bt, n_components=r, n_iter=3, random_state=42)
    wr = np.power(np.maximum(sv, 1e-8), eig_power)

    alpha = linalg.cho_solve((ci, li), ur, check_finite=False) * wr[None, :]
    beta = linalg.cho_solve((ct, lt), vtr.T, check_finite=False) * wr[None, :]

    ei = ki_te @ alpha
    et = kt_te @ beta
    ei /= (np.linalg.norm(ei, axis=1, keepdims=True) + 1e-8)
    et /= (np.linalg.norm(et, axis=1, keepdims=True) + 1e-8)
    return (ei @ et.T).astype(np.float64)
