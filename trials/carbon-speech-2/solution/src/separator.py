import numpy as np
from scipy.fftpack import dct
from scipy.linalg import eigh
from scipy.ndimage import uniform_filter1d

from c_backend import (
    compute_harmonic_tf_cues_v2,
    factorial_envelope_posterior,
    viterbi_pitch_1d,
)
from dsp_features import (
    DF,
    F0_GRID,
    H_MASK,
    H_PEEL,
    LOG_F0_GRID,
    MEL_CENTERS,
    MEL_FB,
    MEL_TO_BIN,
    N_BINS,
    N_MELS,
    N_PITCH,
    SEEVOC_FREQS,
    W_COMB,
    comb_salience,
    compute_inst_freq,
    compute_whitened_harmonic_spec,
    extract_tracklet_features,
    extract_tracklet_submels,
    extract_tracklets,
    fast_istft,
    fast_istft80,
    fast_stft,
    fast_stft80,
    refine_f0_subhz,
)
from models import (
    build_pairwise_features,
    build_stage2_80ms_features,
    build_tf_mask_features,
)

_MEL32_TO_SEEVOC36 = np.zeros((len(SEEVOC_FREQS), N_MELS), dtype=np.float64)
for _k, _tf in enumerate(SEEVOC_FREQS):
    if _tf <= MEL_CENTERS[0]:
        _MEL32_TO_SEEVOC36[_k, 0] = 1.0
    elif _tf >= MEL_CENTERS[-1]:
        _MEL32_TO_SEEVOC36[_k, -1] = 1.0
    else:
        _p = int(np.searchsorted(MEL_CENTERS, _tf) - 1)
        _a = (_tf - MEL_CENTERS[_p]) / (MEL_CENTERS[_p + 1] - MEL_CENTERS[_p] + 1e-12)
        _MEL32_TO_SEEVOC36[_k, _p] = 1.0 - _a
        _MEL32_TO_SEEVOC36[_k, _p + 1] = _a


def _partition_signed_graph(W_mat, weights):
    M = W_mat.shape[0]
    if M == 1:
        return np.array([1.0], dtype=np.float64)
    if M == 2:
        return np.array([1.0, -1.0], dtype=np.float64)

    W_sym = 0.5 * (W_mat + W_mat.T)
    np.fill_diagonal(W_sym, 0.0)
    w_norm_s = weights / (np.sum(weights) + 1e-12)
    min_share = 0.07 if M >= 4 else 0.0

    inits = []
    _, evecs = eigh(W_sym)
    for col in (-1, -2, -3):
        if abs(col) <= M:
            v = evecs[:, col]
            inits.append(np.where(v >= 0.0, 1.0, -1.0))
            med = np.median(v)
            inits.append(np.where(v >= med, 1.0, -1.0))

    d_abs = np.sqrt(np.sum(np.abs(W_sym), axis=1) + 1e-8)
    W_norm = W_sym / np.outer(d_abs, d_abs)
    _, evecs_n = eigh(W_norm)
    for col in (-1, -2):
        if abs(col) <= M:
            v = evecs_n[:, col]
            inits.append(np.where(v >= 0.0, 1.0, -1.0))
            inits.append(np.where(v >= np.median(v), 1.0, -1.0))

    top_i = int(np.argmax(w_norm_s))
    opp_scores = W_sym[top_i].copy()
    opp_scores[top_i] = 1e9
    top_j = int(np.argmin(opp_scores))
    y_seed = np.where(W_sym[:, top_i] >= W_sym[:, top_j], 1.0, -1.0)
    y_seed[top_i] = 1.0
    y_seed[top_j] = -1.0
    inits.append(y_seed)

    best_y = None
    best_obj = -1e30

    for y0 in inits:
        y = y0.copy()
        if np.all(y > 0) or np.all(y < 0):
            y[top_i] = 1.0
            y[top_j] = -1.0

        for _ in range(35):
            improved = False
            n_pos = int(np.sum(y > 0))
            pos_share = float(np.sum(w_norm_s[y > 0]))
            for i in range(M):
                wi = float(w_norm_s[i])
                if y[i] > 0:
                    if n_pos <= 1 or (pos_share - wi) < min_share:
                        continue
                else:
                    if (M - n_pos) <= 1 or ((1.0 - pos_share) - wi) < min_share:
                        continue
                field = float(np.dot(W_sym[i], y))
                if y[i] * field < -1e-12:
                    y[i] = -y[i]
                    if y[i] > 0:
                        n_pos += 1
                        pos_share += wi
                    else:
                        n_pos -= 1
                        pos_share -= wi
                    improved = True
            if not improved:
                break

        if M <= 45:
            for _ in range(8):
                improved2 = False
                fields = W_sym @ y
                pos_idx = np.where(y > 0)[0]
                neg_idx = np.where(y < 0)[0]
                pos_share = float(np.sum(w_norm_s[pos_idx]))
                for i in pos_idx:
                    for j in neg_idx:
                        new_ps = pos_share - float(w_norm_s[i]) + float(w_norm_s[j])
                        if new_ps < min_share or (1.0 - new_ps) < min_share:
                            continue
                        delta = -4.0 * fields[i] + 4.0 * fields[j] + 8.0 * W_sym[i, j]
                        if delta > 1e-10:
                            y[i] = -1.0
                            y[j] = 1.0
                            fields = W_sym @ y
                            improved2 = True
                            break
                    if improved2:
                        break
                if not improved2:
                    break

        obj = float(y @ W_sym @ y)
        if obj > best_obj:
            best_obj = obj
            best_y = y.copy()

    if np.sum(weights[best_y > 0]) < np.sum(weights[best_y < 0]):
        best_y = -best_y
    return best_y


def _fallback_two_speaker_templates(P_mel, fe):
    T = len(P_mel)
    act = fe > 1e-3 * (np.max(fe) + 1e-12)
    idx = np.where(act)[0]
    norm_mel = P_mel / (np.sum(P_mel, axis=1, keepdims=True) + 1e-12)
    if len(idx) < 4:
        m0 = np.mean(norm_mel, axis=0) + 1e-8
        m0 /= np.sum(m0)
        return m0[None, :], m0[None, :], np.full(T, 0.5)
    L = np.log(norm_mel[idx] + 1e-8)
    Lc = L - np.mean(L, axis=0, keepdims=True)
    _, vecs = eigh(Lc.T @ Lc)
    proj = Lc @ vecs[:, -1]
    gA = idx[proj >= 0.0]
    gB = idx[proj < 0.0]
    if len(gA) == 0 or len(gB) == 0:
        gA = idx[::2]
        gB = idx[1::2]
    dA = norm_mel[gA][:8]
    dB = norm_mel[gB][:8]
    pA = np.full(T, 0.5, dtype=np.float64)
    pA[gA] = 0.80
    pA[gB] = 0.20
    return dA, dB, uniform_filter1d(pA, size=3, mode="nearest")


def _compute_frame_vt_80(P_mel, phoneme_ubm):
    mel_lp = np.log(P_mel + 1e-10)
    env_36 = mel_lp @ _MEL32_TO_SEEVOC36.T
    cep = dct(env_36, type=2, norm="ortho", axis=1)[:, 1:23]
    res_cep = phoneme_ubm.phoneme_residual(cep) if phoneme_ubm is not None else cep
    env_cent = env_36 - np.mean(env_36, axis=1, keepdims=True)
    return np.hstack([res_cep, cep, env_cent])


def extract_stage1_to_viterbi(x, bundle):
    phoneme_ubm = bundle["phoneme_ubm"]
    plda_model = bundle["plda_model"]
    pair_model = bundle["pair_model"]
    spk_bank = bundle["spk_bank"]

    X = fast_stft(x)
    Px = np.abs(X) ** 2
    T = X.shape[0]
    fe = np.sum(Px, axis=1)
    emax = float(np.max(fe) + 1e-12)
    utt_mean_fe = float(np.mean(fe) + 1e-10)
    inst_freq = compute_inst_freq(X)
    Wx = compute_whitened_harmonic_spec(Px, inst_freq=inst_freq)

    P_mel = Px @ MEL_FB.T
    mel_tot = np.sum(P_mel, axis=1, keepdims=True) + 1e-12
    norm_mel_obs = P_mel / mel_tot
    obs_log_norm = np.log(norm_mel_obs + 1e-8)

    trks = extract_tracklets(Px, Wx=Wx, inst_freq=inst_freq)
    if len(trks) < 2:
        dict_a, dict_b, frame_pA_init = _fallback_two_speaker_templates(P_mel, fe)
        f0_a = np.zeros(T, dtype=np.float64)
        f0_b = np.zeros(T, dtype=np.float64)
        if len(trks) == 1:
            for t, q in zip(trks[0]["frames"], trks[0]["qs"]):
                f0_a[t] = F0_GRID[q]
        return {
            "X": X,
            "Px": Px,
            "fe": fe,
            "inst_freq": inst_freq,
            "obs_log_norm": obs_log_norm,
            "dict_a": dict_a,
            "dict_b": dict_b,
            "f0_a": f0_a,
            "f0_b": f0_b,
            "F_dom": None,
            "frame_pA_heur": frame_pA_init,
        }

    feats, energies, mel_templates, meta = extract_tracklet_features(
        Px, trks, inst_freq=inst_freq, phoneme_ubm=phoneme_ubm
    )
    sub_mels = extract_tracklet_submels(Px, trks, inst_freq=inst_freq)
    anc_profiles = spk_bank.compute_anchor_profiles(sub_mels)

    z_full, z_vt, z_fvt = plda_model.transform(feats)
    M = len(trks)
    w_trk = energies ** 0.65
    w_trk /= (np.sum(w_trk) + 1e-12)

    pairs, pair_X = build_pairwise_features(
        z_full, z_vt, energies, mel_templates, meta, anc_profiles=anc_profiles
    )
    pred_aff = pair_model.predict(pair_X)

    non_ov_mask = pair_X[:, 16] == 0.0
    if np.any(non_ov_mask):
        pair_w = np.array([w_trk[i] * w_trk[j] for (i, j) in pairs])[non_ov_mask]
        pos_bias = max(0.0, float(np.sum(pred_aff[non_ov_mask] * pair_w) / (np.sum(pair_w) + 1e-12)))
    else:
        pos_bias = 0.0

    # Pitch-dispersion-gated Sturim-Reynolds Anchor similarity bonus
    lf0_std_u = float(pair_X[0, 20])
    anc_w = 0.30 * (1.0 - np.clip((lf0_std_u - 0.14) / 0.15, 0.0, 0.75))

    W_mat = np.zeros((M, M), dtype=np.float64)
    for (i, j), aff, row in zip(pairs, pred_aff, pair_X):
        ov_frac = row[16]
        anc_cos_c = row[25]
        adj_aff = float(aff) - 0.80 * pos_bias + anc_w * anc_cos_c
        base_w = adj_aff * np.sqrt(w_trk[i] * w_trk[j])
        if ov_frac > 0.0:
            pen = -4.8 * ov_frac * max(w_trk[i], w_trk[j]) * min(w_trk[i], w_trk[j]) * M
            val = min(base_w, 0.0) + pen
        else:
            val = base_w
        W_mat[i, j] = val
        W_mat[j, i] = val

    y_part = _partition_signed_graph(W_mat, w_trk)
    idx_a = np.where(y_part > 0)[0]
    idx_b = np.where(y_part < 0)[0]

    sum_ea = float(np.sum(energies[idx_a]) + 1e-12)
    sum_eb = float(np.sum(energies[idx_b]) + 1e-12)
    w_a = energies[idx_a] / sum_ea
    w_b = energies[idx_b] / sum_eb

    zf_a = np.sum(z_full[idx_a] * w_a[:, None], axis=0)
    zvt_a = np.sum(z_vt[idx_a] * w_a[:, None], axis=0)
    zfvt_a = np.sum(z_fvt[idx_a] * w_a[:, None], axis=0)
    lf0_meds_a = np.array([meta[i]["lf0_med"] for i in idx_a])
    lf0_a = float(np.sum(lf0_meds_a * w_a))
    lf0_sd_a = float(np.clip(np.sqrt(np.sum(((lf0_meds_a - lf0_a) ** 2) * w_a) + 0.03), 0.16, 0.42))
    rel_le_a = float(np.sum(np.array([meta[i]["rel_log_e"] for i in idx_a]) * w_a))

    zf_b = np.sum(z_full[idx_b] * w_b[:, None], axis=0)
    zvt_b = np.sum(z_vt[idx_b] * w_b[:, None], axis=0)
    zfvt_b = np.sum(z_fvt[idx_b] * w_b[:, None], axis=0)
    lf0_meds_b = np.array([meta[i]["lf0_med"] for i in idx_b])
    lf0_b = float(np.sum(lf0_meds_b * w_b))
    lf0_sd_b = float(np.clip(np.sqrt(np.sum(((lf0_meds_b - lf0_b) ** 2) * w_b) + 0.03), 0.16, 0.42))
    rel_le_b = float(np.sum(np.array([meta[i]["rel_log_e"] for i in idx_b]) * w_b))

    purity_a = energies[idx_a] * (1.0 - 0.7 * np.array([meta[i]["ov_ratio"] for i in idx_a]))
    ord_a = idx_a[np.argsort(purity_a)[::-1]]
    purity_b = energies[idx_b] * (1.0 - 0.7 * np.array([meta[i]["ov_ratio"] for i in idx_b]))
    ord_b = idx_b[np.argsort(purity_b)[::-1]]

    dict_a = spk_bank.retrieve_dictionary(zf_a, zvt_a, lf0_a, mel_templates[ord_a], top_spks=3, max_templates=14)
    dict_b = spk_bank.retrieve_dictionary(zf_b, zvt_b, lf0_b, mel_templates[ord_b], top_spks=3, max_templates=14)

    anc_q_a = np.full(T, -1, dtype=np.int32)
    anc_sc_a = np.zeros(T, dtype=np.float64)
    for i in idx_a:
        tr = trks[i]
        for t, q, sc in zip(tr["frames"], tr["qs"], tr["scores"]):
            if sc > anc_sc_a[t]:
                anc_sc_a[t] = sc
                anc_q_a[t] = q

    anc_q_b = np.full(T, -1, dtype=np.int32)
    anc_sc_b = np.zeros(T, dtype=np.float64)
    for i in idx_b:
        tr = trks[i]
        for t, q, sc in zip(tr["frames"], tr["qs"], tr["scores"]):
            if sc > anc_sc_b[t]:
                anc_sc_b[t] = sc
                anc_q_b[t] = q

    Wx_sm = uniform_filter1d(Wx, size=3, axis=0, mode="nearest")
    wx_tot = np.sum(Wx_sm, axis=1) + 1e-6
    q_idx = np.arange(N_PITCH)[None, :]
    prior_ll_a = -0.35 * ((LOG_F0_GRID - lf0_a) / lf0_sd_a) ** 2
    prior_ll_b = -0.35 * ((LOG_F0_GRID - lf0_b) / lf0_sd_b) ** 2
    active_frame = fe >= 2.5e-4 * emax

    def _build_obs_ll(Wx_in, prior_ll, my_anc_q, oth_q, oth_expl_frac, is_second_pass=False):
        sal = comb_salience(Wx_in)
        obs = np.zeros((T, N_PITCH + 1), dtype=np.float64)
        base_thr = 0.60 if is_second_pass else 0.75
        obs[:, 0] = base_thr + 0.22 * np.clip(oth_expl_frac - 0.30, 0.0, 0.70)
        obs[~active_frame, 0] = 5.0
        pitched = sal + 0.12 * prior_ll[None, :]
        has_my = my_anc_q >= 0
        if np.any(has_my):
            dq = np.abs(q_idx - my_anc_q[has_my, None])
            pitched[has_my] += 0.42 * np.exp(-0.5 * (dq / 2.5) ** 2)
        has_oth = oth_q >= 0
        if np.any(has_oth):
            oq = oth_q[has_oth, None]
            no_my_anc = (my_anc_q[has_oth] < 0)[:, None]
            pitched[has_oth] -= 1.40 * (np.abs(q_idx - oq) <= 3).astype(np.float64)
            pitched[has_oth] -= 0.45 * ((np.abs(q_idx - (oq + 60)) <= 3) & no_my_anc).astype(np.float64)
            pitched[has_oth] -= 0.40 * ((np.abs(q_idx - (oq + 95)) <= 3) & no_my_anc).astype(np.float64)
            pitched[has_oth] -= 0.35 * ((np.abs(q_idx - (oq - 60)) <= 3) & no_my_anc).astype(np.float64)
        obs[:, 1:] = pitched
        return obs

    Wx_for_a = Wx_sm.copy()
    expl_b_anc = np.zeros(T, dtype=np.float64)
    vb_anc = anc_q_b >= 0
    if np.any(vb_anc):
        peel_b = H_PEEL[anc_q_b[vb_anc]]
        expl_b_anc[vb_anc] = np.sum(Wx_sm[vb_anc] * peel_b, axis=1) / wx_tot[vb_anc]
        Wx_for_a[vb_anc] *= (1.0 - 0.96 * peel_b)
    path_a = viterbi_pitch_1d(_build_obs_ll(Wx_for_a, prior_ll_a, anc_q_a, anc_q_b, expl_b_anc))

    Wx_for_b = Wx_sm.copy()
    expl_a_cur = np.zeros(T, dtype=np.float64)
    va = path_a > 0
    q_a_cur = np.where(va, path_a - 1, -1)
    if np.any(va):
        peel_a = H_PEEL[q_a_cur[va]]
        expl_a_cur[va] = np.sum(Wx_sm[va] * peel_a, axis=1) / wx_tot[va]
        Wx_for_b[va] *= (1.0 - 0.96 * peel_a)
    path_b = viterbi_pitch_1d(_build_obs_ll(Wx_for_b, prior_ll_b, anc_q_b, q_a_cur, expl_a_cur, is_second_pass=True))

    Wx_for_a2 = Wx_sm.copy()
    expl_b_cur = np.zeros(T, dtype=np.float64)
    vb = path_b > 0
    q_b_cur = np.where(vb, path_b - 1, -1)
    if np.any(vb):
        peel_b2 = H_PEEL[q_b_cur[vb]]
        expl_b_cur[vb] = np.sum(Wx_sm[vb] * peel_b2, axis=1) / wx_tot[vb]
        Wx_for_a2[vb] *= (1.0 - 0.96 * peel_b2)
    path_a = viterbi_pitch_1d(_build_obs_ll(Wx_for_a2, prior_ll_a, anc_q_a, q_b_cur, expl_b_cur, is_second_pass=True))

    va = path_a > 0
    vb = path_b > 0
    ma_full = np.zeros((T, N_BINS), dtype=np.float64)
    mb_full = np.zeros((T, N_BINS), dtype=np.float64)
    peel_a_full = np.zeros((T, N_BINS), dtype=np.float64)
    peel_b_full = np.zeros((T, N_BINS), dtype=np.float64)
    if np.any(va):
        ma_full[va] = H_MASK[path_a[va] - 1]
        peel_a_full[va] = H_PEEL[path_a[va] - 1]
    if np.any(vb):
        mb_full[vb] = H_MASK[path_b[vb] - 1]
        peel_b_full[vb] = H_PEEL[path_b[vb] - 1]

    ma_excl = ma_full * (1.0 - 0.95 * peel_b_full)
    mb_excl = mb_full * (1.0 - 0.95 * peel_a_full)
    e_excl_a = np.sum(Px * ma_excl, axis=1)
    e_excl_b = np.sum(Px * mb_excl, axis=1)

    expl_only_a = np.sum(Wx_sm * peel_a_full, axis=1) / wx_tot
    expl_only_b = np.sum(Wx_sm * peel_b_full, axis=1) / wx_tot
    expl_both = np.sum(Wx_sm * np.maximum(peel_a_full, peel_b_full), axis=1) / wx_tot

    both_v = va & vb
    if np.any(both_v):
        drop_b = both_v & (e_excl_b < 0.035 * e_excl_a) & ((expl_both - expl_only_a) < 0.055)
        drop_a = both_v & (~drop_b) & (e_excl_a < 0.035 * e_excl_b) & ((expl_both - expl_only_b) < 0.055)
        if np.any(drop_b):
            path_b[drop_b] = 0
            vb = path_b > 0
            mb_full[drop_b] = 0.0
            peel_b_full[drop_b] = 0.0
        if np.any(drop_a):
            path_a[drop_a] = 0
            va = path_a > 0
            ma_full[drop_a] = 0.0
            peel_a_full[drop_a] = 0.0
        if np.any(drop_a) or np.any(drop_b):
            ma_excl = ma_full * (1.0 - 0.95 * peel_b_full)
            mb_excl = mb_full * (1.0 - 0.95 * peel_a_full)
            e_excl_a = np.sum(Px * ma_excl, axis=1)
            e_excl_b = np.sum(Px * mb_excl, axis=1)
            expl_only_a = np.sum(Wx_sm * peel_a_full, axis=1) / wx_tot
            expl_only_b = np.sum(Wx_sm * peel_b_full, axis=1) / wx_tot
            expl_both = np.sum(Wx_sm * np.maximum(peel_a_full, peel_b_full), axis=1) / wx_tot

    f0_a = refine_f0_subhz(Px, inst_freq, path_a, other_state_path=path_b)
    f0_b = refine_f0_subhz(Px, inst_freq, path_b, other_state_path=path_a)

    eps_f = 1e-3 * fe + 1e-10
    log_excl_ratio = np.clip(np.log((e_excl_a + eps_f) / (e_excl_b + eps_f)), -8.0, 8.0)
    log_excl_sm3 = uniform_filter1d(log_excl_ratio, size=3, mode="nearest")
    log_excl_sm7 = uniform_filter1d(log_excl_ratio, size=7, mode="nearest")

    v_diff = va.astype(np.float64) - vb.astype(np.float64)
    v_diff_sm5 = uniform_filter1d(v_diff, size=5, mode="nearest")

    anc_diff = anc_sc_a - anc_sc_b
    anc_diff_sm5 = uniform_filter1d(anc_diff, size=5, mode="nearest")

    f_vt_80 = _compute_frame_vt_80(P_mel, phoneme_ubm)
    z_frame_fvt = plda_model.transform_frame_vt(f_vt_80)
    z_mid = 0.5 * (zfvt_a + zfvt_b)
    z_dir = zfvt_a - zfvt_b
    vt_llr = np.clip((z_frame_fvt - z_mid[None, :]) @ z_dir, -6.0, 6.0)
    vt_llr_sm5 = uniform_filter1d(vt_llr, size=5, mode="nearest")

    log_da = np.log(dict_a + 1e-8)
    log_db = np.log(dict_b + 1e-8)
    d2_a = np.min(np.sum((obs_log_norm[:, None, :] - log_da[None, :, :]) ** 2, axis=2), axis=1)
    d2_b = np.min(np.sum((obs_log_norm[:, None, :] - log_db[None, :, :]) ** 2, axis=2), axis=1)
    dict_diff = np.clip(0.5 * (d2_b - d2_a), -6.0, 6.0)
    dict_diff_sm5 = uniform_filter1d(dict_diff, size=5, mode="nearest")

    comb_expl_diff = expl_only_a - expl_only_b
    rel_log_fe = np.log((fe + 1e-10) / utt_mean_fe)
    level_match_diff = np.clip(
        -((rel_log_fe - rel_le_a) ** 2) + ((rel_log_fe - rel_le_b) ** 2), -6.0, 6.0
    )
    prior_w_diff = np.full(T, float(np.clip(np.log(sum_ea / sum_eb), -4.0, 4.0)), dtype=np.float64)

    single_purity = np.maximum(expl_only_a, expl_only_b)
    dual_gain = np.maximum(0.0, expl_both - single_purity)
    rel_peak_e = np.clip(np.log((fe + 1e-12) / emax), -12.0, 0.0)
    st_pitch_sep = np.full(T, abs(lf0_a - lf0_b), dtype=np.float64)

    F_dom = np.column_stack([
        log_excl_ratio,
        log_excl_sm3,
        log_excl_sm7,
        v_diff,
        v_diff_sm5,
        anc_diff,
        anc_diff_sm5,
        vt_llr,
        vt_llr_sm5,
        dict_diff,
        dict_diff_sm5,
        comb_expl_diff,
        level_match_diff,
        prior_w_diff,
        single_purity,
        dual_gain,
        rel_peak_e,
        st_pitch_sep,
    ])

    logit_heur = 0.85 * log_excl_sm3 + 0.45 * vt_llr_sm5 + 0.40 * dict_diff_sm5 + 0.50 * v_diff
    frame_pA_heur = 1.0 / (1.0 + np.exp(-np.clip(logit_heur, -6.0, 6.0)))

    return {
        "X": X,
        "Px": Px,
        "fe": fe,
        "inst_freq": inst_freq,
        "obs_log_norm": obs_log_norm,
        "dict_a": dict_a,
        "dict_b": dict_b,
        "f0_a": f0_a,
        "f0_b": f0_b,
        "F_dom": F_dom,
        "frame_pA_heur": frame_pA_heur,
    }


def analyze_mixture_cues(x, bundle):
    st = extract_stage1_to_viterbi(x, bundle)
    X = st["X"]
    Px = st["Px"]
    dom_model = bundle.get("dom_model", None)
    if st["F_dom"] is not None and dom_model is not None:
        frame_pA = dom_model.predict(st["F_dom"])
        frame_pA = np.clip(uniform_filter1d(frame_pA, size=3, mode="nearest"), 0.005, 0.995)
    else:
        frame_pA = st["frame_pA_heur"]

    mel_ratio_a = factorial_envelope_posterior(
        st["obs_log_norm"], frame_pA, st["dict_a"], st["dict_b"], inv_var=1.35, prior_strength=3.5
    )
    env_mask_a = np.clip(mel_ratio_a @ MEL_TO_BIN.T, 0.005, 0.995)

    ha, hb, ifp_a, pw_a, phys_a = compute_harmonic_tf_cues_v2(
        Px, st["f0_a"], st["f0_b"], st["inst_freq"], env_mask_a, frame_pA, df=DF, sigma_hz=9.2
    )

    Phi = build_tf_mask_features(phys_a, pw_a, env_mask_a, ha, hb, ifp_a, frame_pA, Px=Px)
    return X, Px, Phi, phys_a, st["f0_a"], st["f0_b"]


def separate_waveform(x, bundle):
    x = np.asarray(x, dtype=np.float64)
    orig_len = len(x)
    if orig_len == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    if np.max(np.abs(x)) < 1e-9:
        half = (0.5 * x).astype(np.float32)
        return half, half

    X, Px, Phi, phys_a, f0_a, f0_b = analyze_mixture_cues(x, bundle)
    mask_model = bundle.get("mask_model", None)
    if mask_model is not None and mask_model.thetas is not None:
        m_a = mask_model.predict_mask(Phi)
    else:
        m_a = phys_a

    y_a1 = fast_istft(m_a * X, orig_len)
    y_b1 = x - y_a1

    # Stage-2 80ms (12.5 Hz resolution) STFT Consistency Projection & Harmonic Sharpening
    stage2_model = bundle.get("stage2_model", None)
    if stage2_model is not None and stage2_model.thetas is not None and orig_len >= 800:
        X80 = fast_stft80(x)
        Ya80 = fast_stft80(y_a1)
        Yb80 = fast_stft80(y_b1)
        Phi2 = build_stage2_80ms_features(X80, Ya80, Yb80, f0_a, f0_b)
        m80 = stage2_model.predict_mask(Phi2)
        y_a = fast_istft80(m80 * X80, orig_len)
        y_b = x - y_a
    else:
        y_a, y_b = y_a1, y_b1

    if not np.all(np.isfinite(y_a)) or not np.all(np.isfinite(y_b)):
        y_a = np.nan_to_num(y_a, nan=0.0, posinf=0.0, neginf=0.0)
        y_b = x - y_a
    if np.std(y_a) < 1e-8:
        y_a = 0.5 * x + 1e-6 * np.cos(np.arange(orig_len))
    if np.std(y_b) < 1e-8:
        y_b = 0.5 * x - 1e-6 * np.cos(np.arange(orig_len))

    return y_a.astype(np.float32), y_b.astype(np.float32)
