import numpy as np
from scipy.linalg import eigh, solve
from sklearn.ensemble import ExtraTreesRegressor
from c_backend import export_sklearn_forest, eval_exported_forest
from dsp_features import FREQS, N_MELS


class PhonemeUBM:
    def __init__(self, n_states=24, seed=42):
        self.n_states = n_states
        self.seed = seed
        self.pi = None
        self.mu_low = None
        self.var_low = None
        self.mu_full = None

    def fit(self, cep_frames):
        U = np.asarray(cep_frames, dtype=np.float64)
        rng = np.random.RandomState(self.seed)
        if len(U) > 55000:
            U = U[rng.choice(len(U), 55000, replace=False)]
        K = min(self.n_states, max(2, len(U) // 40))
        self.n_states = K

        U_low = U[:, :6]
        centers = U_low[rng.choice(len(U_low), K, replace=False)].copy()
        lbl = np.zeros(len(U_low), dtype=np.int32)
        for _ in range(12):
            d2 = np.sum((U_low[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_lbl = np.argmin(d2, axis=1)
            if np.array_equal(new_lbl, lbl):
                break
            lbl = new_lbl
            for k in range(K):
                mask = lbl == k
                if np.any(mask):
                    centers[k] = U_low[mask].mean(axis=0)

        pi = np.zeros(K, dtype=np.float64)
        mu_low = centers.copy()
        var_low = np.ones((K, 6), dtype=np.float64)
        mu_full = np.zeros((K, U.shape[1]), dtype=np.float64)
        for k in range(K):
            Uk = U[lbl == k]
            if len(Uk) < 3:
                pi[k] = 1.0 / len(U)
                var_low[k] = np.var(U_low, axis=0) + 0.1
                mu_full[k] = np.mean(U, axis=0)
            else:
                pi[k] = len(Uk) / float(len(U))
                var_low[k] = np.var(Uk[:, :6], axis=0) + 0.08
                mu_full[k] = np.mean(Uk, axis=0)
        pi /= np.sum(pi)

        for _ in range(6):
            log_p = np.log(pi[None, :] + 1e-15) - 0.5 * np.sum(
                np.log(2.0 * np.pi * var_low[None, :, :])
                + ((U_low[:, None, :] - mu_low[None, :, :]) ** 2) / var_low[None, :, :],
                axis=2,
            )
            log_p -= np.max(log_p, axis=1, keepdims=True)
            resp = np.exp(log_p)
            resp /= np.sum(resp, axis=1, keepdims=True)
            nk = np.sum(resp, axis=0) + 1e-6
            pi = nk / np.sum(nk)
            mu_low = (resp.T @ U_low) / nk[:, None]
            for k in range(K):
                diff = U_low - mu_low[k]
                var_low[k] = np.sum(resp[:, k : k + 1] * (diff * diff), axis=0) / nk[k] + 0.05
            mu_full = (resp.T @ U) / nk[:, None]

        self.pi = pi
        self.mu_low = mu_low
        self.var_low = var_low
        self.mu_full = mu_full
        return self

    def phoneme_residual(self, cep_seq):
        U_low = cep_seq[:, :6]
        log_p = np.log(self.pi[None, :] + 1e-15) - 0.5 * np.sum(
            np.log(2.0 * np.pi * self.var_low[None, :, :])
            + ((U_low[:, None, :] - self.mu_low[None, :, :]) ** 2) / self.var_low[None, :, :],
            axis=2,
        )
        log_p -= np.max(log_p, axis=1, keepdims=True)
        resp = np.exp(log_p)
        resp /= np.sum(resp, axis=1, keepdims=True)
        return cep_seq - (resp @ self.mu_full)


FRAME_VT_IDX = np.arange(0, 80)
VT_IDX = np.arange(0, 99)
SPK_GLOBAL_IDX = np.concatenate([np.arange(0, 99), np.arange(101, 104)])


class FisherPLDASpeakerModel:
    def __init__(self, reg=0.07):
        self.reg = reg
        self.mu = None
        self.sd = None
        self.W_full = None
        self.W_vt = None
        self.W_fvt = None

    @staticmethod
    def _solve_subspace(X_data, labels, reg):
        N, D = X_data.shape
        K = int(labels.max()) + 1
        g_mean = X_data.mean(axis=0)
        S_B = np.zeros((D, D), dtype=np.float64)
        S_W = np.zeros((D, D), dtype=np.float64)
        for k in range(K):
            Xk = X_data[labels == k]
            if len(Xk) < 2:
                continue
            mk = Xk.mean(axis=0)
            dm = (mk - g_mean)[:, None]
            S_B += len(Xk) * (dm @ dm.T)
            Xc = Xk - mk
            S_W += Xc.T @ Xc
        S_B /= max(1, N)
        S_W /= max(1, N)
        S_W_reg = S_W + reg * (np.trace(S_W) / D + 1e-6) * np.eye(D)
        evals, evecs = eigh(S_B, S_W_reg)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(0.0, evals[order])
        evecs = evecs[:, order]
        snr_w = np.sqrt(evals / (1.0 + evals))
        return evecs * snr_w[None, :]

    def fit(self, X_feats, spk_labels):
        _, y_idx = np.unique(spk_labels, return_inverse=True)
        self.mu = np.mean(X_feats, axis=0)
        self.sd = np.std(X_feats, axis=0) + 1e-6
        Xn = (X_feats - self.mu) / self.sd
        self.W_full = self._solve_subspace(Xn[:, SPK_GLOBAL_IDX], y_idx, self.reg)
        self.W_vt = self._solve_subspace(Xn[:, VT_IDX], y_idx, self.reg)
        self.W_fvt = self._solve_subspace(Xn[:, FRAME_VT_IDX], y_idx, self.reg)
        return self

    def transform(self, X_feats):
        Xn = (X_feats - self.mu) / self.sd
        z_full = Xn[:, SPK_GLOBAL_IDX] @ self.W_full
        z_vt = Xn[:, VT_IDX] @ self.W_vt
        z_fvt = Xn[:, FRAME_VT_IDX] @ self.W_fvt
        return z_full, z_vt, z_fvt

    def transform_frame_vt(self, X_80):
        Xn = (X_80 - self.mu[FRAME_VT_IDX]) / self.sd[FRAME_VT_IDX]
        return Xn @ self.W_fvt


def build_pairwise_features(z_full, z_vt, energies, mel_templates, meta, anc_profiles=None):
    """
    Build 27-dim pairwise tracklet features including SEEVOC Fisher-PLDA, Utterance Pitch Dispersion,
    and Sturim-Reynolds Anchor-Speaker Phoneme-Codebook profile similarities.
    """
    M = len(z_full)
    if M < 2:
        return [], np.zeros((0, 27), dtype=np.float64)

    w_arr = energies ** 0.65
    w_arr /= (np.sum(w_arr) + 1e-12)

    zf_bar = np.sum(z_full * w_arr[:, None], axis=0, keepdims=True)
    zfc = z_full - zf_bar
    zfc_n = zfc / (np.linalg.norm(zfc, axis=1, keepdims=True) + 1e-8)
    zf_n = z_full / (np.linalg.norm(z_full, axis=1, keepdims=True) + 1e-8)

    zvt_bar = np.sum(z_vt * w_arr[:, None], axis=0, keepdims=True)
    zvtc = z_vt - zvt_bar
    zvtc_n = zvtc / (np.linalg.norm(zvtc, axis=1, keepdims=True) + 1e-8)
    zvt_n = z_vt / (np.linalg.norm(z_vt, axis=1, keepdims=True) + 1e-8)

    if anc_profiles is not None and len(anc_profiles) == M and anc_profiles.shape[1] > 0:
        anc_bar = np.sum(anc_profiles * w_arr[:, None], axis=0, keepdims=True)
        ancc = anc_profiles - anc_bar
        ancc_n = ancc / (np.linalg.norm(ancc, axis=1, keepdims=True) + 1e-8)
        anc_n = anc_profiles / (np.linalg.norm(anc_profiles, axis=1, keepdims=True) + 1e-8)
    else:
        ancc = np.zeros((M, 1), dtype=np.float64)
        ancc_n = np.zeros((M, 1), dtype=np.float64)
        anc_n = np.zeros((M, 1), dtype=np.float64)

    lf0s = np.array([m["lf0_med"] for m in meta], dtype=np.float64)
    lf0_bar = float(np.sum(lf0s * w_arr))
    lf0_std_utt = float(np.sqrt(np.sum(((lf0s - lf0_bar) ** 2) * w_arr)))
    lf0_z = (lf0s - lf0_bar) / (lf0_std_utt + 0.05)

    rles = np.array([m["rel_log_e"] for m in meta], dtype=np.float64)
    rle_bar = float(np.sum(rles * w_arr))
    rle_std_utt = float(np.sqrt(np.sum(((rles - rle_bar) ** 2) * w_arr)))
    rle_z = (rles - rle_bar) / (rle_std_utt + 0.25)

    log_mel_t = np.log(mel_templates + 1e-8)
    log_mel_t -= np.mean(log_mel_t, axis=1, keepdims=True)
    log_mel_n = log_mel_t / (np.linalg.norm(log_mel_t, axis=1, keepdims=True) + 1e-8)

    pairs = []
    rows = []
    inv_anc_d = 1.0 / max(1.0, float(ancc.shape[1]))
    for i in range(M):
        mi = meta[i]
        for j in range(i + 1, M):
            mj = meta[j]
            pairs.append((i, j))

            dot_fc = float(np.dot(zfc[i], zfc[j]))
            cos_fc = float(np.dot(zfc_n[i], zfc_n[j]))
            cos_f = float(np.dot(zf_n[i], zf_n[j]))
            l2_f = float(np.linalg.norm(z_full[i] - z_full[j]))

            dot_vtc = float(np.dot(zvtc[i], zvtc[j]))
            cos_vtc = float(np.dot(zvtc_n[i], zvtc_n[j]))
            cos_vt = float(np.dot(zvt_n[i], zvt_n[j]))
            l2_vt = float(np.linalg.norm(z_vt[i] - z_vt[j]))

            dlf0 = abs(mi["lf0_med"] - mj["lf0_med"])
            dlf0_sq = dlf0 * dlf0
            is_oct = 1.0 if abs(dlf0 - 0.693147) < 0.11 else 0.0

            drel_e = abs(mi["rel_log_e"] - mj["rel_log_e"])
            drel_e_sq = drel_e * drel_e

            if mi["t_end"] < mj["t_start"]:
                gap = float(mj["t_start"] - mi["t_end"])
                bnd_df0 = abs(mj["lf0_start"] - mi["lf0_end"])
            elif mj["t_end"] < mi["t_start"]:
                gap = float(mi["t_start"] - mj["t_end"])
                bnd_df0 = abs(mi["lf0_start"] - mj["lf0_end"])
            else:
                gap = 0.0
                bnd_df0 = dlf0

            prox = np.exp(-gap / 18.0)
            cont_score = prox * np.exp(-bnd_df0 / 0.12)

            ov_cnt = len(mi["frame_set"].intersection(mj["frame_set"]))
            ov_frac = float(ov_cnt / max(1, min(mi["len"], mj["len"])))

            mel_cos = float(np.dot(log_mel_n[i], log_mel_n[j]))
            min_len = float(np.log1p(min(mi["len"], mj["len"])))
            max_ov_r = max(mi["ov_ratio"], mj["ov_ratio"])

            prod_lf0_z = float(np.clip(lf0_z[i] * lf0_z[j], -4.0, 4.0))
            diff_lf0_z = float(abs(lf0_z[i] - lf0_z[j]))
            prod_rle_z = float(np.clip(rle_z[i] * rle_z[j], -4.0, 4.0))

            anc_dot_c = float(np.dot(ancc[i], ancc[j]) * inv_anc_d)
            anc_cos_c = float(np.dot(ancc_n[i], ancc_n[j]))
            anc_cos_r = float(np.dot(anc_n[i], anc_n[j]))

            rows.append([
                dot_fc, cos_fc, cos_f, l2_f,
                dot_vtc, cos_vtc, cos_vt, l2_vt,
                dlf0, dlf0_sq, is_oct,
                drel_e, drel_e_sq,
                prox, bnd_df0, cont_score,
                ov_frac, mel_cos, min_len, max_ov_r,
                lf0_std_utt, prod_lf0_z, diff_lf0_z, prod_rle_z,
                anc_dot_c, anc_cos_c, anc_cos_r,
            ])

    return pairs, np.asarray(rows, dtype=np.float64)


class PairwiseAffinityModel:
    def __init__(self, seed=42):
        self.seed = seed
        self.mu = None
        self.sd = None
        self.ridge_w = None
        self.ridge_b = 0.0
        self.packed_forest = None

    def fit(self, X_pairs, y_signed, sample_weight=None):
        rng = np.random.RandomState(self.seed)
        if sample_weight is None:
            sample_weight = np.ones(len(X_pairs), dtype=np.float64)
        else:
            sample_weight = sample_weight.copy()

        same_gen_pair = X_pairs[:, 20] < 0.17
        sample_weight[same_gen_pair] *= 1.85

        if len(X_pairs) > 160000:
            idx = rng.choice(len(X_pairs), 160000, replace=False)
            X_pairs = X_pairs[idx]
            y_signed = y_signed[idx]
            sample_weight = sample_weight[idx]

        self.mu = np.mean(X_pairs, axis=0)
        self.sd = np.std(X_pairs, axis=0) + 1e-6
        Xn = (X_pairs - self.mu) / self.sd

        N, D = Xn.shape
        Xb = np.hstack([Xn, np.ones((N, 1), dtype=np.float64)])
        sw = sample_weight / (np.mean(sample_weight) + 1e-12)
        Xw = Xb * sw[:, None]
        G = Xw.T @ Xb
        reg = 30.0 * np.eye(D + 1)
        reg[-1, -1] = 1e-4
        theta = solve(G + reg, Xw.T @ y_signed, assume_a="pos")
        self.ridge_w = theta[:-1]
        self.ridge_b = float(theta[-1])

        forest = ExtraTreesRegressor(
            n_estimators=112,
            max_depth=14,
            min_samples_leaf=18,
            criterion="squared_error",
            n_jobs=4,
            random_state=self.seed,
        )
        forest.fit(Xn, y_signed, sample_weight=sw)
        self.packed_forest = export_sklearn_forest(forest)
        return self

    def predict(self, X_pairs):
        if len(X_pairs) == 0:
            return np.zeros(0, dtype=np.float64)
        Xn = (X_pairs - self.mu) / self.sd
        p_ridge = Xn @ self.ridge_w + self.ridge_b
        p_tree = eval_exported_forest(Xn, self.packed_forest)
        return np.clip(0.25 * p_ridge + 0.75 * p_tree, -1.0, 1.0)


class FrameDominanceModel:
    def __init__(self, n_anti=14, seed=42):
        self.n_anti = n_anti
        self.seed = seed
        self.mu = None
        self.sd = None
        self.ridge_w = None
        self.packed_forest = None

    def _swap_features(self, F):
        F_sw = F.copy()
        F_sw[:, : self.n_anti] = -F_sw[:, : self.n_anti]
        return F_sw

    def fit(self, X_frames, y_pA, sample_weight=None):
        rng = np.random.RandomState(self.seed)
        if len(X_frames) > 100000:
            idx = rng.choice(len(X_frames), 100000, replace=False)
            X_frames = X_frames[idx]
            y_pA = y_pA[idx]
            if sample_weight is not None:
                sample_weight = sample_weight[idx]

        X_sw = self._swap_features(X_frames)
        X_aug = np.vstack([X_frames, X_sw])
        y_aug = np.concatenate([y_pA, 1.0 - y_pA])
        if sample_weight is not None:
            w_aug = np.concatenate([sample_weight, sample_weight])
        else:
            w_aug = np.ones(len(X_aug), dtype=np.float64)

        self.mu = np.mean(X_aug, axis=0)
        self.mu[: self.n_anti] = 0.0
        self.sd = np.std(X_aug, axis=0) + 1e-6
        Xn = (X_aug - self.mu) / self.sd

        Xa = Xn[:, : self.n_anti]
        sw = w_aug / (np.mean(w_aug) + 1e-12)
        Xaw = Xa * sw[:, None]
        self.ridge_w = solve(
            Xaw.T @ Xa + 50.0 * np.eye(self.n_anti),
            Xaw.T @ (y_aug - 0.5),
            assume_a="pos",
        )

        forest = ExtraTreesRegressor(
            n_estimators=96,
            max_depth=14,
            min_samples_leaf=22,
            criterion="squared_error",
            n_jobs=4,
            random_state=self.seed,
        )
        forest.fit(Xn, y_aug, sample_weight=sw)
        self.packed_forest = export_sklearn_forest(forest)
        return self

    def predict(self, X_frames):
        if len(X_frames) == 0:
            return np.full(0, 0.5, dtype=np.float64)
        Xn = (X_frames - self.mu) / self.sd
        X_sw = (self._swap_features(X_frames) - self.mu) / self.sd

        p_ridge = np.clip(0.5 + Xn[:, : self.n_anti] @ self.ridge_w, 0.01, 0.99)
        p_t1 = eval_exported_forest(Xn, self.packed_forest)
        p_t2 = 1.0 - eval_exported_forest(X_sw, self.packed_forest)
        p_tree = 0.5 * (p_t1 + p_t2)
        return np.clip(0.20 * p_ridge + 0.80 * p_tree, 0.005, 0.995)


class CorpusSpeakerBank:
    def __init__(self, k_per_spk=10, max_anchors=256, seed=42):
        self.k_per_spk = k_per_spk
        self.max_anchors = max_anchors
        self.seed = seed
        self.spk_ids = []
        self.z_full_mat = None
        self.z_vt_mat = None
        self.lf0_mean = None
        self.lf0_std = None
        self.codebooks = None
        self.anc_flat_cb = None
        self.anc_flat_sq = None
        self.n_anc = 0

    def fit(self, spk_records):
        rng = np.random.RandomState(self.seed)
        spk_ids, zf_list, zvt_list, lfm_list, lfs_list, cb_list = [], [], [], [], [], []
        K = self.k_per_spk

        for spk_id in sorted(spk_records.keys()):
            rec = spk_records[spk_id]
            if len(rec["mel_frames"]) < K or len(rec["z_full_list"]) == 0:
                continue
            zf = np.mean(rec["z_full_list"], axis=0)
            zvt = np.mean(rec["z_vt_list"], axis=0)
            lf0s = np.asarray(rec["lf0_list"], dtype=np.float64)
            lfm = float(np.median(lf0s)) if len(lf0s) > 0 else np.log(150.0)
            lfs = float(np.clip(np.std(lf0s), 0.12, 0.45)) if len(lf0s) > 3 else 0.25

            M_arr = np.asarray(rec["mel_frames"], dtype=np.float64)
            if len(M_arr) > 1200:
                M_arr = M_arr[rng.choice(len(M_arr), 1200, replace=False)]
            L_arr = np.log(M_arr + 1e-8)
            centers = L_arr[rng.choice(len(L_arr), K, replace=False)].copy()
            lbl = np.zeros(len(L_arr), dtype=np.int32)
            for _ in range(10):
                d2 = np.sum((L_arr[:, None, :] - centers[None, :, :]) ** 2, axis=2)
                new_lbl = np.argmin(d2, axis=1)
                if np.array_equal(new_lbl, lbl):
                    break
                lbl = new_lbl
                for k in range(K):
                    m = lbl == k
                    if np.any(m):
                        centers[k] = L_arr[m].mean(axis=0)

            cb = np.exp(centers)
            cb /= np.sum(cb, axis=1, keepdims=True)
            spk_ids.append(spk_id)
            zf_list.append(zf)
            zvt_list.append(zvt)
            lfm_list.append(lfm)
            lfs_list.append(lfs)
            cb_list.append(cb)

        self.spk_ids = spk_ids
        self.z_full_mat = np.asarray(zf_list, dtype=np.float64)
        self.z_vt_mat = np.asarray(zvt_list, dtype=np.float64)
        self.lf0_mean = np.asarray(lfm_list, dtype=np.float64)
        self.lf0_std = np.asarray(lfs_list, dtype=np.float64)
        self.codebooks = np.asarray(cb_list, dtype=np.float64)

        # Precompute flattened gain-invariant Anchor-Speaker Phoneme Codebooks (capped at max_anchors=256)
        n_tot = len(self.codebooks)
        if n_tot > 0:
            if n_tot <= self.max_anchors:
                anc_cb = self.codebooks
            else:
                a_idx = np.linspace(0, n_tot - 1, self.max_anchors, dtype=int)
                anc_cb = self.codebooks[a_idx]
            self.n_anc = len(anc_cb)
            log_cb = np.log(anc_cb + 1e-8)
            log_cb -= np.mean(log_cb, axis=2, keepdims=True)
            self.anc_flat_cb = np.ascontiguousarray(log_cb.reshape(self.n_anc * K, N_MELS))
            self.anc_flat_sq = np.sum(self.anc_flat_cb ** 2, axis=1)[None, :]
        return self

    def compute_anchor_profiles(self, sub_mels):
        """
        sub_mels: (M, 4, 32) centered log-mel sub-segments per tracklet.
        Returns (M, n_anc) standardized Sturim-Reynolds Anchor-Speaker log-likelihood profile.
        """
        M = len(sub_mels)
        if M == 0 or self.n_anc == 0:
            return np.zeros((M, 1), dtype=np.float64)
        K = self.k_per_spk
        Q_mat = sub_mels.reshape(M * 4, N_MELS)
        q_sq = np.sum(Q_mat ** 2, axis=1, keepdims=True)
        d2 = q_sq + self.anc_flat_sq - 2.0 * (Q_mat @ self.anc_flat_cb.T)  # (4M, n_anc*K)
        d2_spk = np.min(d2.reshape(M, 4, self.n_anc, K), axis=3)  # (M, 4, n_anc)
        ll_spk = -np.mean(d2_spk, axis=1)  # (M, n_anc)
        mu = np.mean(ll_spk, axis=1, keepdims=True)
        sd = np.std(ll_spk, axis=1, keepdims=True) + 1e-6
        return (ll_spk - mu) / sd

    def retrieve_dictionary(self, z_full_hat, z_vt_hat, lf0_hat, anchor_mels, top_spks=3, max_templates=14):
        templates = []
        if len(anchor_mels) > 0:
            anc = np.asarray(anchor_mels, dtype=np.float64)
            if len(anc) <= 7:
                templates.extend(anc)
            else:
                idx = np.linspace(0, len(anc) - 1, 7, dtype=int)
                templates.extend(anc[idx])

        if self.codebooks is not None and len(self.codebooks) > 0 and z_full_hat is not None:
            zf_n = self.z_full_mat / (np.linalg.norm(self.z_full_mat, axis=1, keepdims=True) + 1e-8)
            q_f = z_full_hat / (np.linalg.norm(z_full_hat) + 1e-8)
            zvt_n = self.z_vt_mat / (np.linalg.norm(self.z_vt_mat, axis=1, keepdims=True) + 1e-8)
            q_vt = z_vt_hat / (np.linalg.norm(z_vt_hat) + 1e-8)
            f0_pen = -0.5 * ((self.lf0_mean - lf0_hat) / 0.25) ** 2
            sim = 1.1 * (zf_n @ q_f) + 1.0 * (zvt_n @ q_vt) + 0.35 * f0_pen
            best_idx = np.argsort(sim)[::-1][:top_spks]
            cand = self.codebooks[best_idx].reshape(-1, N_MELS)
            rem = max(4, max_templates - len(templates))
            if len(cand) <= rem:
                templates.extend(cand)
            else:
                idx = np.linspace(0, len(cand) - 1, rem, dtype=int)
                templates.extend(cand[idx])

        arr = np.asarray(templates, dtype=np.float64)
        arr = np.maximum(arr, 1e-8)
        arr /= np.sum(arr, axis=1, keepdims=True)
        return arr


def build_tf_mask_features(phys_a, pw_a, env_a, ha, hb, ifp_a, frame_pA, Px=None):
    T, F = phys_a.shape
    c_phys = phys_a - 0.5
    c_pw = pw_a - 0.5
    c_env = env_a - 0.5
    c_fp = frame_pA[:, None] - 0.5
    d_harm = ha - hb
    s_harm = ha + hb

    phys_t1 = 0.5 * (np.vstack([c_phys[0:1], c_phys[:-1]]) + np.vstack([c_phys[1:], c_phys[-1:]]))
    if T > 6:
        phys_t3 = 0.5 * (np.vstack([c_phys[0:3], c_phys[:-3]]) + np.vstack([c_phys[3:], c_phys[-3:]]))
    else:
        phys_t3 = phys_t1

    phys_f1 = 0.5 * (np.hstack([c_phys[:, 0:1], c_phys[:, :-1]]) + np.hstack([c_phys[:, 1:], c_phys[:, -1:]]))
    phys_f2 = 0.5 * (np.hstack([c_phys[:, 0:2], c_phys[:, :-2]]) + np.hstack([c_phys[:, 2:], c_phys[:, -2:]]))

    hinge_15 = np.maximum(0.0, c_phys - 0.15) - np.maximum(0.0, -c_phys - 0.15)
    hinge_32 = np.maximum(0.0, c_phys - 0.32) - np.maximum(0.0, -c_phys - 0.32)

    c_phys3 = c_phys * c_phys * c_phys
    c_pw3 = c_pw * c_pw * c_pw
    c_env3 = c_env * c_env * c_env
    c_fp3 = c_fp * c_fp * c_fp
    d_harm3 = d_harm * d_harm * d_harm

    solo_gate = 4.0 * (c_fp * c_fp)
    solo_fp = c_fp * solo_gate
    solo_phys = c_phys * solo_gate

    if_gated = ifp_a * np.minimum(1.0, s_harm)
    clash = ha * hb
    clash_env = c_env * clash
    clash_if = ifp_a * clash
    uv_gate = np.maximum(0.0, 1.0 - s_harm)
    uv_env = c_env * uv_gate
    uv_fp = c_fp * uv_gate

    if Px is not None:
        lp = np.log(Px + 1e-12)
        lp_loc = 0.5 * (np.hstack([lp[:, 0:2], lp[:, :-2]]) + np.hstack([lp[:, 2:], lp[:, -2:]]))
        pk_prom = np.clip((lp - lp_loc) / 4.0, 0.0, 1.0)
    else:
        pk_prom = np.minimum(1.0, s_harm)

    feats = np.empty((T, F, 26), dtype=np.float64)
    feats[:, :, 0] = c_phys
    feats[:, :, 1] = c_phys3
    feats[:, :, 2] = hinge_15
    feats[:, :, 3] = hinge_32
    feats[:, :, 4] = phys_t1
    feats[:, :, 5] = phys_t3
    feats[:, :, 6] = phys_f1
    feats[:, :, 7] = phys_f2
    feats[:, :, 8] = solo_phys
    feats[:, :, 9] = c_pw
    feats[:, :, 10] = c_pw3
    feats[:, :, 11] = c_env
    feats[:, :, 12] = c_env3
    feats[:, :, 13] = d_harm
    feats[:, :, 14] = d_harm3
    feats[:, :, 15] = ifp_a
    feats[:, :, 16] = if_gated
    feats[:, :, 17] = clash_env
    feats[:, :, 18] = clash_if
    feats[:, :, 19] = uv_env
    feats[:, :, 20] = uv_fp
    feats[:, :, 21] = c_fp
    feats[:, :, 22] = c_fp3
    feats[:, :, 23] = solo_fp
    feats[:, :, 24] = c_phys * np.minimum(1.0, s_harm)
    feats[:, :, 25] = c_phys * pk_prom
    return feats


class BandedRidgeMaskModel:
    def __init__(self, n_subbands=32, n_bins=513, n_feats=26, reg=1.2):
        self.n_subbands = n_subbands
        self.n_bins = n_bins
        self.reg = reg
        self.edges = np.linspace(0, n_bins, n_subbands + 1, dtype=int)
        self.D = n_feats
        self.G = np.zeros((n_subbands, self.D, self.D), dtype=np.float64)
        self.rhs = np.zeros((n_subbands, self.D), dtype=np.float64)
        self.thetas = None

    def accumulate(self, Phi, Px, target_psm_a):
        utt_tot = float(np.sum(Px) + 1e-12)
        W = Px / utt_tot
        y_cent = target_psm_a - 0.5

        for b in range(self.n_subbands):
            f0, f1 = self.edges[b], self.edges[b + 1]
            phi_b = Phi[:, f0:f1, :].reshape(-1, self.D)
            w_b = W[:, f0:f1].reshape(-1)
            y_b = y_cent[:, f0:f1].reshape(-1)
            phi_w = phi_b * w_b[:, None]
            self.G[b] += phi_w.T @ phi_b
            self.rhs[b] += phi_w.T @ y_b

    def finalize(self):
        self.thetas = np.zeros((self.n_subbands, self.D), dtype=np.float64)
        theta_prior = np.zeros(self.D, dtype=np.float64)
        theta_prior[0] = 1.0
        for b in range(self.n_subbands):
            tr_scale = max(1e-4, np.trace(self.G[b]) / self.D)
            lam = self.reg * 1e-2 * tr_scale + 1e-6
            A = self.G[b] + lam * np.eye(self.D)
            rhs_reg = self.rhs[b] + lam * theta_prior
            self.thetas[b] = solve(A, rhs_reg, assume_a="pos")
        return self

    def predict_mask(self, Phi):
        T, F, _ = Phi.shape
        out = np.empty((T, F), dtype=np.float64)
        for b in range(self.n_subbands):
            f0, f1 = self.edges[b], self.edges[b + 1]
            out[:, f0:f1] = 0.5 + Phi[:, f0:f1, :] @ self.thetas[b]
        return np.clip(out, -0.05, 1.05)


def _map_f0_to_80ms_comb(f0_64, T80):
    t64 = np.clip(np.round(np.arange(T80) * (160.0 / 128.0)).astype(int), 0, max(0, len(f0_64) - 1))
    f80 = f0_64[t64] if len(f0_64) > 0 else np.zeros(T80)
    harm = np.zeros((T80, len(FREQS)), dtype=np.float64)
    v_idx = np.where(f80 > 50.0)[0]
    if len(v_idx) > 0:
        f0v = f80[v_idx, None]
        h_num = np.maximum(1.0, np.floor(FREQS[None, :] / f0v + 0.5))
        d = FREQS[None, :] - h_num * f0v
        h_val = np.exp(-0.5 * (d / 7.5) ** 2)
        h_val[FREQS[None, :] < 0.5 * f0v] = 0.0
        harm[v_idx] = h_val
    return harm


def build_stage2_80ms_features(X80, Ya80, Yb80, f0_a64, f0_b64):
    """
    Build 14-dim antisymmetric Stage-2 80ms (12.5 Hz resolution) STFT consistency &
    harmonic sharpening feature tensor (T80, 513, 14).
    """
    T80, F = X80.shape
    Pa = np.abs(Ya80) ** 2
    Pb = np.abs(Yb80) ** 2
    Px = np.abs(X80) ** 2 + 1e-12

    r_pow = Pa / (Pa + Pb + 1e-12) - 0.5
    r_re = np.clip(np.real(Ya80 * np.conj(X80)) / Px, -0.10, 1.10) - 0.5
    h15 = np.maximum(0.0, r_pow - 0.15) - np.maximum(0.0, -r_pow - 0.15)
    h32 = np.maximum(0.0, r_pow - 0.32) - np.maximum(0.0, -r_pow - 0.32)

    fa = np.sum(Pa, axis=1, keepdims=True)
    fb = np.sum(Pb, axis=1, keepdims=True)
    r_fr = fa / (fa + fb + 1e-12) - 0.5

    rt1 = 0.5 * (np.vstack([r_pow[0:1], r_pow[:-1]]) + np.vstack([r_pow[1:], r_pow[-1:]]))
    if T80 > 4:
        rt2 = 0.5 * (np.vstack([r_pow[0:2], r_pow[:-2]]) + np.vstack([r_pow[2:], r_pow[-2:]]))
    else:
        rt2 = rt1
    rf1 = 0.5 * (np.hstack([r_pow[:, 0:1], r_pow[:, :-1]]) + np.hstack([r_pow[:, 1:], r_pow[:, -1:]]))
    rf2 = 0.5 * (np.hstack([r_pow[:, 0:2], r_pow[:, :-2]]) + np.hstack([r_pow[:, 2:], r_pow[:, -2:]]))

    ha80 = _map_f0_to_80ms_comb(f0_a64, T80)
    hb80 = _map_f0_to_80ms_comb(f0_b64, T80)

    out = np.empty((T80, F, 14), dtype=np.float64)
    out[:, :, 0] = r_re
    out[:, :, 1] = r_pow
    out[:, :, 2] = r_pow * r_pow * r_pow
    out[:, :, 3] = h15
    out[:, :, 4] = h32
    out[:, :, 5] = rt1
    out[:, :, 6] = rt2
    out[:, :, 7] = rf1
    out[:, :, 8] = rf2
    out[:, :, 9] = r_fr
    out[:, :, 10] = r_fr * r_fr * r_fr
    out[:, :, 11] = r_pow * (4.0 * r_fr * r_fr)
    out[:, :, 12] = ha80 - hb80
    out[:, :, 13] = r_pow * np.minimum(1.0, ha80 + hb80)
    return out
