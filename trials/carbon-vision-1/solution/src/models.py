import numpy as np
import scipy.linalg
import scipy.sparse as sp


def _l2_rows(x: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(nrm, 1e-12)).astype(np.float32)


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    d2 = a2 + b2 - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


class ModalityKernelBuilder:
    """
    Builds unit-diagonal positive-definite Cosine + Laplace (Matern-1/2) + Gaussian RBF kernels
    across the 9 visual modalities, plus a local-object Fisher+Composition specialist kernel.
    """

    def __init__(self, weights: dict = None, fv_spec_weights: dict = None):
        self.weights = weights or {
            "fv_patch": 0.28,
            "fv_sift": 0.20,
            "comp_meta": 0.13,
            "color": 0.12,
            "lbp": 0.10,
            "gist": 0.07,
            "spatial_tmpl": 0.05,
            "correlogram": 0.03,
            "hog": 0.02,
        }
        self.fv_spec_weights = fv_spec_weights or {
            "fv_patch": 0.50,
            "fv_sift": 0.36,
            "comp_meta": 0.14,
        }
        self.col_means = {}
        self.col_stds = {}
        self.gammas = {}
        self.train_normed = {}

    def _prep_modality(self, name: str, arr: np.ndarray, is_train: bool) -> np.ndarray:
        if name in ("comp_meta", "spatial_tmpl"):
            arr_f = arr.astype(np.float32)
            if is_train:
                self.col_means[name] = np.mean(arr_f, axis=0, keepdims=True)
                self.col_stds[name] = np.std(arr_f, axis=0, keepdims=True) + 1e-5
            z = np.clip((arr_f - self.col_means[name]) / self.col_stds[name], -4.5, 4.5)
            return _l2_rows(z)
        return _l2_rows(arr)

    def fit_compute_train_kernels(self, vis_train: dict) -> tuple:
        rng = np.random.default_rng(42)
        n_tr = next(iter(vis_train.values())).shape[0]
        sub_n = min(n_tr, 1100)
        sub_idx = rng.choice(n_tr, size=sub_n, replace=False)

        K_full = np.zeros((n_tr, n_tr), dtype=np.float32)
        K_spec = np.zeros((n_tr, n_tr), dtype=np.float32)
        w_sum = 0.0
        w_spec_sum = 0.0

        for name, w in self.weights.items():
            if name not in vis_train or w <= 0:
                continue
            X = self._prep_modality(name, vis_train[name], is_train=True)
            self.train_normed[name] = X

            d_sub = np.sqrt(np.maximum(_sq_dists(X[sub_idx], X[sub_idx]), 0.0))
            med = float(np.median(d_sub[d_sub > 1e-5]))
            gamma = 1.0 / max(med, 1e-4)
            self.gammas[name] = gamma

            cos_k = X @ X.T
            d = np.sqrt(np.maximum(2.0 - 2.0 * cos_k, 0.0))
            K_mod = 0.25 * cos_k + 0.50 * np.exp(-gamma * d) + 0.25 * np.exp(-(gamma ** 2) * (d ** 2))

            K_full += float(w) * K_mod
            w_sum += float(w)

            if name in self.fv_spec_weights:
                ws = float(self.fv_spec_weights[name])
                K_spec += ws * K_mod
                w_spec_sum += ws

        K_full /= max(w_sum, 1e-8)
        K_spec /= max(w_spec_sum, 1e-8)
        return 0.5 * (K_full + K_full.T), 0.5 * (K_spec + K_spec.T)

    def compute_test_kernels(self, vis_test: dict) -> tuple:
        n_te = next(iter(vis_test.values())).shape[0]
        n_tr = next(iter(self.train_normed.values())).shape[0]
        K_full_te = np.zeros((n_te, n_tr), dtype=np.float32)
        K_spec_te = np.zeros((n_te, n_tr), dtype=np.float32)
        w_sum = 0.0
        w_spec_sum = 0.0

        for name, w in self.weights.items():
            if name not in vis_test or name not in self.train_normed or w <= 0:
                continue
            X_te = self._prep_modality(name, vis_test[name], is_train=False)
            X_tr = self.train_normed[name]
            gamma = self.gammas[name]

            cos_te = X_te @ X_tr.T
            d_te = np.sqrt(np.maximum(2.0 - 2.0 * cos_te, 0.0))
            K_mod = 0.25 * cos_te + 0.50 * np.exp(-gamma * d_te) + 0.25 * np.exp(-(gamma ** 2) * (d_te ** 2))

            K_full_te += float(w) * K_mod
            w_sum += float(w)
            if name in self.fv_spec_weights:
                ws = float(self.fv_spec_weights[name])
                K_spec_te += ws * K_mod
                w_spec_sum += ws

        K_full_te /= max(w_sum, 1e-8)
        K_spec_te /= max(w_spec_sum, 1e-8)
        return K_full_te, K_spec_te


def build_text_kernels(tr_txt: dict, te_txt: dict = None):
    """
    Build both Mean-Pooled and RMS-Pooled Cross-Modal Text Kernels (from multi-granularity TF-IDF + BM25),
    plus Test Caption-Caption Paraphrase Affinity Kernel K_CC.
    """
    if te_txt is None:
        cc_m = (tr_txt["comb_img"] @ tr_txt["comb_img"].T).toarray().astype(np.float32)
        cb_m = (tr_txt["bm25_img"] @ tr_txt["bm25_img"].T).toarray().astype(np.float32)
        K_Ym = 0.45 * cc_m + 0.35 * cb_m + 0.20 * np.exp(-0.85 * np.sqrt(np.maximum(2.0 - 2.0 * cc_m, 0.0)))

        cc_r = (tr_txt["comb_img_rms"] @ tr_txt["comb_img_rms"].T).toarray().astype(np.float32)
        cb_r = (tr_txt["bm25_img_rms"] @ tr_txt["bm25_img_rms"].T).toarray().astype(np.float32)
        K_Yr = 0.45 * cc_r + 0.35 * cb_r + 0.20 * np.exp(-0.85 * np.sqrt(np.maximum(2.0 - 2.0 * cc_r, 0.0)))
        return 0.5 * (K_Ym + K_Ym.T), 0.5 * (K_Yr + K_Yr.T)
    else:
        cc_m = (te_txt["comb"] @ tr_txt["comb_img"].T).toarray().astype(np.float32)
        cb_m = (te_txt["bm25"] @ tr_txt["bm25_img"].T).toarray().astype(np.float32)
        K_Ym_te = 0.45 * cc_m + 0.35 * cb_m + 0.20 * np.exp(-0.85 * np.sqrt(np.maximum(2.0 - 2.0 * cc_m, 0.0)))

        cc_r = (te_txt["comb"] @ tr_txt["comb_img_rms"].T).toarray().astype(np.float32)
        cb_r = (te_txt["bm25"] @ tr_txt["bm25_img_rms"].T).toarray().astype(np.float32)
        K_Yr_te = 0.45 * cc_r + 0.35 * cb_r + 0.20 * np.exp(-0.85 * np.sqrt(np.maximum(2.0 - 2.0 * cc_r, 0.0)))

        cc_sib = te_txt["sib_caps"] @ te_txt["sib_caps"].T
        cc_comb = (te_txt["comb"] @ te_txt["comb"].T).toarray().astype(np.float32)
        cc_bm = (te_txt["bm25"] @ te_txt["bm25"].T).toarray().astype(np.float32)
        K_CC = 0.65 * cc_sib + 0.20 * cc_comb + 0.15 * cc_bm
        return K_Ym_te, K_Yr_te, K_CC


class KernelCenterer:
    def __init__(self):
        self.col_mean = None
        self.total_mean = 0.0

    def fit_transform(self, K: np.ndarray) -> np.ndarray:
        self.col_mean = np.mean(K, axis=0, dtype=np.float64).astype(np.float32)
        self.total_mean = float(np.mean(self.col_mean, dtype=np.float64))
        Kc = K - self.col_mean[None, :] - self.col_mean[:, None] + self.total_mean
        return 0.5 * (Kc + Kc.T)

    def transform(self, K_test: np.ndarray) -> np.ndarray:
        row_mean = np.mean(K_test, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
        return K_test - self.col_mean[None, :] - row_mean + self.total_mean


def _top_eigh(Kc: np.ndarray, max_eigs: int):
    vals, vecs = scipy.linalg.eigh(Kc.astype(np.float64), driver="evd")
    idx = np.argsort(vals)[::-1]
    vals, vecs = vals[idx], vecs[:, idx]
    keep = np.where(vals > 1e-5)[0][:max_eigs]
    return vals[keep].astype(np.float32), vecs[:, keep].astype(np.float32)


def _fit_dual_kcca(Lx, Vx, Ly, Vy, C_xy, kx: float, ky: float, n_comp: int, power: float):
    dx = np.sqrt(Lx.astype(np.float64) / (Lx.astype(np.float64) + kx))
    dy = np.sqrt(Ly.astype(np.float64) / (Ly.astype(np.float64) + ky))
    M = (dx[:, None] * C_xy) * dy[None, :]
    P, sigma, Qt = scipy.linalg.svd(M, full_matrices=False)
    r = min(n_comp, len(sigma))
    P_r = P[:, :r].astype(np.float32)
    Q_r = Qt[:r, :].T.astype(np.float32)
    sig_p = (np.clip(sigma[:r], 0.0, 1.0) ** power).astype(np.float32)

    inv_x = (1.0 / np.sqrt(Lx * (Lx + float(kx)))).astype(np.float32)
    inv_y = (1.0 / np.sqrt(Ly * (Ly + float(ky)))).astype(np.float32)
    Bx = (Vx * inv_x[None, :]) @ (P_r * sig_p[None, :])
    By = (Vy * inv_y[None, :]) @ (Q_r * sig_p[None, :])
    return Bx, By


class CrossModalRetrievalSuite:
    """
    5-Family Diverse Exact Statistical Cross-Modal Ensemble (zero neural nets, zero gradient descent):
    - Family 1: Multi-Scale Mean-Text Dual KCCA (kcca_macro + kcca_fine)
    - Family 2: RMS-Pooled-Text Dual KCCA (kcca_rms_txt — preserves 1-of-5 secondary attributes)
    - Family 3: Local Fisher+Composition Specialist Dual KCCA (kcca_fv_spec)
    - Family 4: 30,000-Pair Individual-Caption Exact CCA (cca_30k) + 30k-Caption Primal Ridge (primal_ridge)
    - Family 5: Concave Concept Log-Odds Kernel Ridge (concept_ridge) + Dual I2T Ridge (i2t_ridge)
    """

    def __init__(self, max_eigs: int = 2800):
        self.max_eigs = max_eigs
        self.cx = KernelCenterer()
        self.cx_fv = KernelCenterer()
        self.cy_m = KernelCenterer()
        self.cy_r = KernelCenterer()

        self.Vx = None
        self.Lx = None
        self.Vym = None
        self.Lym = None

        self.kcca_mean_models = []
        self.kcca_rms_proj = None
        self.kcca_fv_proj = None

        self.Bx_30k = None
        self.Wy_30k = None
        self.W_primal = None
        self.kpca_te_proj = None
        self.mu_comb = None

        self.i2t_inv_reg = None
        self.tr_txt = None
        self.P_ub_c = None
        self.P_ub_std = None
        self.idf_ub = None
        self.Y_kp_tr = None
        self.Y_kp_te_proj = None

    def fit(
        self,
        K_X: np.ndarray,
        K_X_fv: np.ndarray,
        K_Ym: np.ndarray,
        K_Yr: np.ndarray,
        tr_txt: dict,
        cho_L_comb,
        uni_idf: np.ndarray,
        bi_idf: np.ndarray,
    ):
        self.tr_txt = tr_txt
        N = K_X.shape[0]
        scale = float(N) / 6000.0

        Kc_X = self.cx.fit_transform(K_X)
        Kc_Xfv = self.cx_fv.fit_transform(K_X_fv)
        Kc_Ym = self.cy_m.fit_transform(K_Ym)
        Kc_Yr = self.cy_r.fit_transform(K_Yr)

        self.Lx, self.Vx = _top_eigh(Kc_X, self.max_eigs)
        Lxf, Vxf = _top_eigh(Kc_Xfv, min(2600, self.max_eigs))
        self.Lym, self.Vym = _top_eigh(Kc_Ym, self.max_eigs)
        Lyr, Vyr = _top_eigh(Kc_Yr, min(2600, self.max_eigs))

        # Family 1: Mean-Text KCCA (Fine + Macro)
        C_xm = (self.Vx.T @ self.Vym).astype(np.float64)
        self.kcca_mean_models = []
        for name, kx, ky, r_c, pw in [
            ("kcca_fine", 0.55 * scale, 1.25 * scale, 1300, 2.7),
            ("kcca_macro", 1.30 * scale, 2.40 * scale, 1000, 2.2),
        ]:
            Bx, By = _fit_dual_kcca(self.Lx, self.Vx, self.Lym, self.Vym, C_xm, kx, ky, r_c, pw)
            self.kcca_mean_models.append((name, Bx, By))

        # Family 2: RMS-Pooled Text KCCA
        C_xr = (self.Vx.T @ Vyr).astype(np.float64)
        self.kcca_rms_proj = _fit_dual_kcca(
            self.Lx, self.Vx, Lyr, Vyr, C_xr, 0.85 * scale, 1.40 * scale, 1200, 2.5
        )

        # Family 3: Local Fisher+Composition Specialist KCCA
        C_fvm = (Vxf.T @ self.Vym).astype(np.float64)
        self.kcca_fv_proj = _fit_dual_kcca(
            Lxf, Vxf, self.Lym, self.Vym, C_fvm, 0.75 * scale, 1.50 * scale, 1200, 2.5
        )

        # Family 4: 30,000-Pair Individual-Caption Exact CCA + 30k-Caption Primal Ridge
        P_avg = tr_txt["owner_avg_mat"]
        Y_all = tr_txt["comb"]
        n_caps = Y_all.shape[0]
        caps_per_img = float(n_caps) / float(N)
        Y_bar = (P_avg @ Y_all).toarray().astype(np.float32)
        self.mu_comb = np.asarray(Y_all.mean(axis=0)).ravel().astype(np.float32)
        Y_bar_c = Y_bar - self.mu_comb[None, :]

        rx_30 = min(1800, len(self.Lx))
        Lx_r, Vx_r = self.Lx[:rx_30], self.Vx[:, :rx_30]
        kx_30 = 0.50 * scale
        X_w_tr = Vx_r * np.sqrt(Lx_r / (caps_per_img * (Lx_r + kx_30)))[None, :]
        C_yx_30k = caps_per_img * (Y_bar_c.T @ X_w_tr)
        L_cho = cho_L_comb[0]
        M_30k = scipy.linalg.solve_triangular(L_cho, C_yx_30k, lower=True, check_finite=False)
        Uy, sig30, Vxt = scipy.linalg.svd(M_30k.astype(np.float64), full_matrices=False)
        r30 = min(1200, len(sig30))
        sw30 = (np.clip(sig30[:r30], 0.0, 1.0) ** 2.4).astype(np.float32)
        self.Wy_30k = scipy.linalg.solve_triangular(
            L_cho, Uy[:, :r30].astype(np.float32) * sw30[None, :], lower=True, trans="T", check_finite=False
        )
        self.Bx_30k = (Vx_r * (1.0 / np.sqrt(caps_per_img * Lx_r * (Lx_r + kx_30)))[None, :]) @ (
            Vxt[:r30, :].T.astype(np.float32) * sw30[None, :]
        )

        r_kp = min(1400, len(self.Lx))
        kpow = 0.20
        X_kp_tr = self.Vx[:, :r_kp] * (self.Lx[:r_kp] ** kpow)[None, :]
        self.kpca_te_proj = self.Vx[:, :r_kp] * (self.Lx[:r_kp] ** (kpow - 1.0))[None, :]
        self.W_primal = scipy.linalg.cho_solve(
            cho_L_comb, caps_per_img * (Y_bar_c.T @ X_kp_tr), check_finite=False
        ).astype(np.float32)

        # Family 5: Concave Concept Log-Odds Kernel Ridge + Dual I2T Ridge
        reg_kr = 0.65 * scale
        self.i2t_inv_reg = (1.0 / (self.Lx + float(reg_kr))).astype(np.float32)

        U_bi_tr = sp.hstack([tr_txt["uni_bin"], tr_txt["bi_bin"]], format="csr")
        P_ub_img = np.sqrt((P_avg @ U_bi_tr).toarray().astype(np.float32))
        self.P_ub_c = (P_ub_img - np.mean(P_ub_img, axis=0, keepdims=True)).astype(np.float32)
        self.P_ub_std = (np.std(P_ub_img, axis=0, keepdims=True) + 0.04).astype(np.float32)
        self.idf_ub = np.concatenate([uni_idf, 0.85 * bi_idf]).astype(np.float32)

        r_yk = min(1200, len(self.Lym))
        self.Y_kp_tr = self.Vym[:, :r_yk] * (self.Lym[:r_yk] ** 0.30)[None, :]
        self.Y_kp_te_proj = self.Vym[:, :r_yk] * (self.Lym[:r_yk] ** -0.70)[None, :]
        return self

    def predict_individual_models(
        self,
        K_X_te: np.ndarray,
        K_Xfv_te: np.ndarray,
        K_Ym_te: np.ndarray,
        K_Yr_te: np.ndarray,
        te_txt: dict,
    ) -> dict:
        Kc_X_te = self.cx.transform(K_X_te)
        Kc_Xfv_te = self.cx_fv.transform(K_Xfv_te)
        Kc_Ym_te = self.cy_m.transform(K_Ym_te)
        Kc_Yr_te = self.cy_r.transform(K_Yr_te)

        scores = {}

        # Family 1
        for name, Bx, By in self.kcca_mean_models:
            scores[name] = _l2_rows(Kc_X_te @ Bx) @ _l2_rows(Kc_Ym_te @ By).T

        # Family 2
        Bx_r, By_r = self.kcca_rms_proj
        scores["kcca_rms_txt"] = _l2_rows(Kc_X_te @ Bx_r) @ _l2_rows(Kc_Yr_te @ By_r).T

        # Family 3
        Bx_f, By_f = self.kcca_fv_proj
        scores["kcca_fv_spec"] = _l2_rows(Kc_Xfv_te @ Bx_f) @ _l2_rows(Kc_Ym_te @ By_f).T

        # Family 4
        Y_te_c = te_txt["comb"]
        zx_30 = _l2_rows(Kc_X_te @ self.Bx_30k)
        zy_30 = _l2_rows((Y_te_c @ self.Wy_30k) - (self.mu_comb @ self.Wy_30k)[None, :])
        scores["cca_30k"] = zx_30 @ zy_30.T

        X_kp_te = _l2_rows(Kc_X_te @ self.kpca_te_proj)
        pred_kp = _l2_rows((Y_te_c @ self.W_primal) - (self.mu_comb @ self.W_primal)[None, :])
        scores["primal_ridge"] = X_kp_te @ pred_kp.T

        # Family 5
        alpha_kr = ((Kc_X_te @ self.Vx) * self.i2t_inv_reg[None, :]) @ self.Vx.T
        pred_z = (alpha_kr @ self.P_ub_c) / self.P_ub_std
        U_bi_te = sp.hstack([te_txt["uni_bin"], te_txt["bi_bin"]], format="csr")
        cap_l = np.asarray(U_bi_te.sum(axis=1)).ravel().astype(np.float32)
        len_w = 1.0 / (np.power(np.maximum(cap_l, 1.0), 0.72) + 1.5)
        U_w = sp.diags(len_w) @ U_bi_te @ sp.diags(self.idf_ub)
        scores["concept_ridge"] = (pred_z @ U_w.T).astype(np.float32)

        s_i2t_sp = (_l2_rows((alpha_kr @ self.tr_txt["comb_img"]).astype(np.float32)) @ Y_te_c.T).astype(np.float32)
        Y_kp_te = _l2_rows(Kc_Ym_te @ self.Y_kp_te_proj)
        s_i2t_kp = _l2_rows(alpha_kr @ self.Y_kp_tr) @ Y_kp_te.T
        scores["i2t_ridge"] = 0.50 * s_i2t_sp + 0.50 * s_i2t_kp

        return scores
