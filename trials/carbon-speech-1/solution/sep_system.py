import os
import glob
import csv
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from scipy.fftpack import dct
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.ndimage import gaussian_filter1d
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

SR = 8000
NPERSEG = 512
NOVERLAP = 384
HOP = NPERSEG - NOVERLAP
NFREQ = NPERSEG // 2 + 1
DF = SR / float(NPERSEG)  # 15.625 Hz

N_BANDS = 32
BAND_SLICES = [
    slice(int(round(b * NFREQ / N_BANDS)), int(round((b + 1) * NFREQ / N_BANDS)))
    for b in range(N_BANDS)
]
N_CUES = 18
N_MODS = 9
N_BASIS = N_CUES * N_MODS  # 162

def si_sdr_np(reference, estimate):
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    s = s - s.mean()
    y = y - y.mean()
    proj = s * (np.sum(s * y) / (np.sum(s * s) + 1e-8))
    return 10.0 * np.log10(np.sum(proj**2) / (np.sum((y - proj)**2) + 1e-8) + 1e-8)

def pair_sisdri_and_perm(x, s1, s2, e0, e1):
    base = 0.5 * (si_sdr_np(s1, x) + si_sdr_np(s2, x))
    p0 = 0.5 * (si_sdr_np(s1, e0) + si_sdr_np(s2, e1))
    p1 = 0.5 * (si_sdr_np(s1, e1) + si_sdr_np(s2, e0))
    return max(p0, p1) - base, (0 if p0 >= p1 else 1)

def build_mel_fb(n_mels=44, fmin=50.0, fmax=3950.0):
    freqs = np.linspace(0.0, SR / 2.0, NFREQ)
    m_min = 2595.0 * np.log10(1.0 + fmin / 700.0)
    m_max = 2595.0 * np.log10(1.0 + fmax / 700.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = 700.0 * (10.0**(m_pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, NFREQ), dtype=np.float64)
    for m in range(n_mels):
        l, c, r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((freqs - l) / (c - l + 1e-8), (r - freqs) / (r - c + 1e-8)))
    return fb / (np.sum(fb, axis=1, keepdims=True) + 1e-8)

def build_pitch_templates(f0_grid):
    freqs = np.arange(NFREQ, dtype=np.float64) * DF
    Q = len(f0_grid)
    score_w = np.zeros((Q, NFREQ), dtype=np.float64)
    pos_w = np.zeros((Q, NFREQ), dtype=np.float64)
    neg_w = np.zeros((Q, NFREQ), dtype=np.float64)
    block_m = np.zeros((Q, NFREQ), dtype=bool)
    comb_lobe = np.zeros((Q, NFREQ), dtype=np.float64)
    chirp_lobe = np.zeros((Q, NFREQ), dtype=np.float64)
    sigma_chirp = 0.78 + 0.48 * (freqs / 3500.0)

    for q, f0 in enumerate(f0_grid):
        max_k = int(3880.0 // f0)
        nk = np.clip(np.round(freqs / f0), 1.0, float(max_k))
        dist_bins = np.abs(freqs - nk * f0) / DF
        valid = (freqs >= 0.75 * f0) & (freqs <= 3900.0)
        comb_lobe[q] = np.where(valid, np.exp(-0.5 * (dist_bins / 0.78)**2), 0.0)
        chirp_lobe[q] = np.where(valid, np.exp(-0.5 * (dist_bins / sigma_chirp)**2), 0.0)
        glide_tol = 2.0 + 0.65 * (freqs / 2000.0)
        block_m[q] = valid & (dist_bins <= glide_tol)
        w_env = np.where(
            (freqs >= 0.8 * f0) & (freqs <= min(3200.0, 18.0 * f0)),
            1.0 / (1.0 + (freqs / 1100.0)**0.75),
            0.0,
        )
        c = np.cos(2.0 * np.pi * freqs / f0)
        score_w[q] = w_env * c
        score_w[q] /= (np.sum(np.abs(score_w[q])) + 1e-8)
        pos_w[q] = w_env * np.maximum(c, 0.0)
        neg_w[q] = w_env * np.maximum(-c, 0.0)

    pos_tot = np.sum(pos_w, axis=1) + 1e-8
    neg_tot = np.sum(neg_w, axis=1) + 1e-8
    return comb_lobe, chirp_lobe, score_w, pos_w, neg_w, pos_tot, neg_tot, block_m

def precompute_complex_hann_dicts(f0_grid):
    dicts = []
    hf_list = []
    bins = np.arange(NFREQ, dtype=np.float64)[:, None]

    def dirichlet(d):
        out = np.ones_like(d, dtype=np.complex128)
        nz = np.abs(d) > 1e-7
        dn = d[nz]
        out[nz] = (1.0 - np.exp(-1j * 2.0 * np.pi * dn)) / (
            NPERSEG * (1.0 - np.exp(-1j * 2.0 * np.pi * dn / NPERSEG))
        )
        return out

    for f0 in f0_grid:
        max_k = min(28, int(3860.0 // f0))
        ks = np.arange(1, max_k + 1, dtype=np.float64)
        betas = ks * (f0 / DF)
        delta = bins - betas[None, :]
        W = np.zeros((NFREQ, max_k), dtype=np.complex128)
        mask = np.abs(delta) <= 3.5
        ds = delta[mask]
        W[mask] = dirichlet(ds) - 0.5 * dirichlet(ds - 1.0) - 0.5 * dirichlet(ds + 1.0)
        dicts.append(W)
        hf_list.append(ks * f0)
    return dicts, hf_list

MEL44 = build_mel_fb(44, fmin=50.0, fmax=3950.0)
MEL44_PINV = MEL44.T / (np.sum(MEL44.T, axis=1, keepdims=True) + 1e-8)
F0_GRID = np.geomspace(68.0, 375.0, 216)
LOG_F0_GRID = np.log(F0_GRID)
GRID_ST = 12.0 * (LOG_F0_GRID - np.log(150.0)) / np.log(2.0)
COMB_M, CHIRP_COMB, SCORE_W, POS_W, NEG_W, POS_TOT, NEG_TOT, BLOCK_M = build_pitch_templates(F0_GRID)
W_CX, HF_CX = precompute_complex_hann_dicts(F0_GRID)

def whitened_log_spec(P):
    L = np.log(P + 1e-10)
    return L - gaussian_filter1d(L, sigma=6.0, axis=0)

def whitened_dynamic_spec(P, rel_floor=0.02):
    P_env = gaussian_filter1d(P, sigma=5.0, axis=0) + 1e-10
    L = np.log(P + rel_floor * P_env)
    return L - gaussian_filter1d(L, sigma=6.0, axis=0)

def compute_glottal_and_ltas_vec(P_mat, q_arr):
    T = P_mat.shape[1]
    f0s = F0_GRID[q_arr]
    b1 = np.clip(np.round(f0s / DF).astype(int), 1, NFREQ - 2)
    b2 = np.clip(np.round(2.0 * f0s / DF).astype(int), 2, NFREQ - 2)
    idx_t = np.arange(T)
    h1 = np.log(np.maximum(P_mat[b1 - 1, idx_t], np.maximum(P_mat[b1, idx_t], P_mat[b1 + 1, idx_t])) + 1e-10)
    h2 = np.log(np.maximum(P_mat[b2 - 1, idx_t], np.maximum(P_mat[b2, idx_t], P_mat[b2 + 1, idx_t])) + 1e-10)
    a3 = np.log(np.mean(P_mat[120:200, :], axis=0) + 1e-10)
    tilt = np.log(np.mean(P_mat[4:45, :], axis=0) + 1e-10) - np.log(np.mean(P_mat[45:130, :], axis=0) + 1e-10)
    glot = np.stack([h1 - h2, h1 - a3, tilt], axis=1)
    sb = np.stack([
        np.log(np.mean(P_mat[3:18, :], axis=0) + 1e-10),
        np.log(np.mean(P_mat[18:45, :], axis=0) + 1e-10),
        np.log(np.mean(P_mat[45:90, :], axis=0) + 1e-10),
        np.log(np.mean(P_mat[90:150, :], axis=0) + 1e-10),
        np.log(np.mean(P_mat[150:230, :], axis=0) + 1e-10),
    ], axis=1)
    sb -= np.mean(sb, axis=1, keepdims=True)
    return np.hstack([glot, sb])  # (T, 8)

def ubm_responsibilities(cep, means, covs, log_weights):
    prec = 1.0 / covs
    log_det = np.sum(np.log(covs), axis=1)
    quad = (cep**2) @ prec.T - 2.0 * (cep @ (means * prec).T) + np.sum((means**2) * prec, axis=1)[None, :]
    log_prob = log_weights[None, :] - 0.5 * (log_det[None, :] + quad)
    log_prob -= np.max(log_prob, axis=1, keepdims=True)
    prob = np.exp(log_prob)
    return prob / (np.sum(prob, axis=1, keepdims=True) + 1e-12)

def detect_frame_pitches_and_feats(P):
    N = P.shape[1]
    E_tot = np.sum(P, axis=0) + 1e-12
    E_max = np.max(E_tot)
    active = E_tot > (E_max * 1e-3)

    W1 = whitened_log_spec(P)
    sc1 = SCORE_W @ W1
    q1 = np.argmax(sc1, axis=0)
    v1 = np.max(sc1, axis=0)

    q1_low = np.argmax(SCORE_W[:, :58] @ W1[:58, :], axis=0)
    q1_mid = np.argmax(SCORE_W[:, 58:165] @ W1[58:165, :], axis=0)
    sub_dis = np.abs(GRID_ST[q1_low] - GRID_ST[q1_mid])

    W_dyn = whitened_dynamic_spec(P, rel_floor=0.02)
    q2 = np.zeros(N, dtype=int)
    v2 = np.full(N, -1.0)
    feats = np.zeros((N, 15), dtype=np.float64)
    log_e_rel = np.log10(E_tot / E_max + 1e-10)

    for t in range(N):
        if not active[t]:
            continue
        q_a = q1[t]
        f1 = F0_GRID[q_a]
        unblk = (~BLOCK_M[q_a]).astype(np.float64)
        w_u = W_dyn[:, t] * unblk
        pa = POS_W @ unblk
        na = NEG_W @ unblk
        st_from_f1 = np.abs(GRID_ST - GRID_ST[q_a])
        vq = (pa >= 0.34 * POS_TOT) & (na >= 0.34 * NEG_TOT) & (st_from_f1 >= 1.15)
        sc2_t = np.where(vq, (POS_W @ w_u) / (pa + 1e-8) - (NEG_W @ w_u) / (na + 1e-8), -1.0)
        q_b = int(np.argmax(sc2_t))
        v_b = float(sc2_t[q_b])
        q2[t] = q_b
        v2[t] = v_b

        f2 = F0_GRID[q_b]
        rat = f2 / f1
        d_half = abs(rat - 0.5)
        d_two = abs(rat - 2.0)
        d_32 = min(abs(rat - 1.5), abs(rat - 2.0 / 3.0))
        d_43 = min(abs(rat - 4.0 / 3.0), abs(rat - 0.75))
        e_ub_low = np.sum(P[4:55, t] * unblk[4:55]) / (np.sum(P[4:55, t]) + 1e-12)
        e_ub_mid = np.sum(P[55:150, t] * unblk[55:150]) / (np.sum(P[55:150, t]) + 1e-12)
        e_ub_hi = np.sum(P[150:245, t] * unblk[150:245]) / (np.sum(P[150:245, t]) + 1e-12)
        e_q2 = np.sum(P[4:175, t] * COMB_M[q_b, 4:175] * unblk[4:175]) / (np.sum(P[4:175, t]) + 1e-12)
        hf_rat = np.sum(P[140:, t]) / E_tot[t]

        feats[t] = [
            v1[t], v_b, e_ub_low, e_ub_mid, e_ub_hi, e_q2,
            sub_dis[t], d_half, d_two, d_32, d_43,
            LOG_F0_GRID[q_a], LOG_F0_GRID[q_b], log_e_rel[t], hf_rat
        ]

    ctx = gaussian_filter1d(feats[:, [0, 1, 2, 5]], sigma=1.2, axis=0)
    full_feats = np.hstack([feats, ctx])
    return active, q1, v1, q2, v2, full_feats

def extract_tracklets_and_descriptors(P, stage1):
    N = P.shape[1]
    active, q1, v1, q2, v2, full_feats = detect_frame_pitches_and_feats(P)
    cand_mask = active & (v1 > 0.19)
    if np.sum(cand_mask) < 6:
        return None

    prob_dual = np.zeros(N, dtype=np.float64)
    prob_solo = np.zeros(N, dtype=np.float64)
    c_idx = np.where(cand_mask)[0]
    prob_dual[c_idx] = stage1['dual_clf'].predict_proba(full_feats[c_idx])[:, 1]
    prob_solo[c_idx] = stage1['solo_clf'].predict_proba(full_feats[c_idx])[:, 1]

    p1_voiced = active & (v1 > 0.20)
    p2_voiced = p1_voiced & (prob_dual >= 0.44)

    active_tracks, finished_tracks = [], []
    for t in range(N):
        cands = []
        if p1_voiced[t]:
            cands.append((q1[t], v1[t], prob_solo[t], 0.0))
        if p2_voiced[t]:
            cands.append((q2[t], max(0.20, v2[t] * 0.5), 0.0, prob_dual[t]))
        used = set()
        new_active = []
        for tr in active_tracks:
            dt = t - tr['frames'][-1]
            if dt > 2:
                finished_tracks.append(tr)
                continue
            best_c, best_dist = -1, 1.65 * dt
            last_st = GRID_ST[tr['qs'][-1]]
            for ci, (cq, _, _, _) in enumerate(cands):
                if ci in used:
                    continue
                dist_st = abs(GRID_ST[cq] - last_st)
                if dist_st <= best_dist:
                    best_dist = dist_st
                    best_c = ci
            if best_c >= 0:
                used.add(best_c)
                cq, csc, csolo, cdual = cands[best_c]
                tr['frames'].append(t)
                tr['qs'].append(cq)
                tr['scores'].append(csc)
                tr['psolo'].append(csolo)
                tr['pdual'].append(cdual)
            new_active.append(tr)
        for ci, (cq, csc, csolo, cdual) in enumerate(cands):
            if ci not in used:
                new_active.append({
                    'frames': [t], 'qs': [cq], 'scores': [csc],
                    'psolo': [csolo], 'pdual': [cdual]
                })
        active_tracks = new_active
    finished_tracks.extend(active_tracks)

    tracks = [tr for tr in finished_tracks if len(tr['frames']) >= 3]
    if len(tracks) < 2:
        return None

    frame_to_tracks = [[] for _ in range(N)]
    for r, tr in enumerate(tracks):
        for fi, t in enumerate(tr['frames']):
            frame_to_tracks[t].append((r, tr['qs'][fi]))

    ubm_means, ubm_covs, ubm_lw = stage1['ubm_means'], stage1['ubm_covs'], stage1['ubm_lw']
    std_inv = 1.0 / np.sqrt(ubm_covs)
    mu_lda, W_lda = stage1['mu_lda'], stage1['W_lda']

    R = len(tracks)
    z_lda_raw = np.zeros((R, W_lda.shape[1]), dtype=np.float64)
    z_lda = np.zeros((R, W_lda.shape[1]), dtype=np.float64)
    z_f0_st = np.zeros(R, dtype=np.float64)
    z_ene = np.zeros(R, dtype=np.float64)
    z_extra = np.zeros((R, 8), dtype=np.float64)
    z_psolo = np.zeros(R, dtype=np.float64)
    z_ts = np.zeros(R, dtype=np.float64)
    z_te = np.zeros(R, dtype=np.float64)
    z_tm = np.zeros(R, dtype=np.float64)
    z_weight = np.zeros(R, dtype=np.float64)
    tr_mel_profiles = np.zeros((R, 44), dtype=np.float64)
    f_idx = np.arange(NFREQ)

    for r, tr in enumerate(tracks):
        L_tr = len(tr['frames'])
        P_r_mat = np.zeros((NFREQ, L_tr), dtype=np.float64)
        q_arr = np.array(tr['qs'], dtype=int)
        wts = np.zeros(L_tr, dtype=np.float64)
        enes = np.zeros(L_tr, dtype=np.float64)
        for fi, t in enumerate(tr['frames']):
            qr = q_arr[fi]
            cm_r = COMB_M[qr]
            other_cm = np.zeros(NFREQ, dtype=np.float64)
            is_solo_f = True
            for ro, qo in frame_to_tracks[t]:
                if ro != r:
                    other_cm = np.maximum(other_cm, COMB_M[qo])
                    is_solo_f = False
            if is_solo_f:
                P_r_mat[:, fi] = P[:, t]
                wts[fi] = (0.6 + 1.8 * tr['psolo'][fi]) * tr['scores'][fi]
            else:
                gb = (cm_r > 0.35) & (other_cm < 0.22)
                if np.sum(gb) >= 4:
                    P_r_mat[:, fi] = np.exp(np.interp(f_idx, np.where(gb)[0], np.log(P[gb, t] + 1e-10)))
                else:
                    P_r_mat[:, fi] = P[:, t] * ((cm_r + 0.05) / (cm_r + other_cm + 0.10))
                wts[fi] = 0.28 * tr['scores'][fi]
            enes[fi] = np.log(np.sum(P_r_mat[:, fi] * cm_r) + 1e-10)

        log_mel = np.log(MEL44 @ P_r_mat + 1e-10)
        ceps = dct(log_mel, type=2, axis=0, norm='ortho')[1:33].T
        exts = compute_glottal_and_ltas_vec(P_r_mat, q_arr)
        post = ubm_responsibilities(ceps, ubm_means, ubm_covs, ubm_lw)
        res = (ceps - post @ ubm_means) * (post @ std_inv)
        wts_n = wts / (np.sum(wts) + 1e-8)
        feat72 = np.concatenate([wts_n @ res, wts_n @ ceps, wts_n @ exts])
        proj = (feat72 - mu_lda) @ W_lda
        z_lda_raw[r] = proj
        z_lda[r] = proj / (np.linalg.norm(proj) + 1e-8)
        z_f0_st[r] = np.median(GRID_ST[q_arr])
        z_ene[r] = np.median(enes)
        z_extra[r] = wts_n @ exts
        z_psolo[r] = np.mean(tr['psolo'])
        z_ts[r] = tr['frames'][0]
        z_te[r] = tr['frames'][-1]
        z_tm[r] = 0.5 * (z_ts[r] + z_te[r])
        z_weight[r] = np.sum(wts)
        tr_mel_profiles[r] = wts_n @ (log_mel.T - np.mean(log_mel.T, axis=1, keepdims=True))

    ov_frames = np.zeros((R, R), dtype=np.float64)
    ov_pdual = np.zeros((R, R), dtype=np.float64)
    for t in range(N):
        occ = frame_to_tracks[t]
        if len(occ) >= 2:
            for ai in range(len(occ)):
                for bi in range(ai + 1, len(occ)):
                    ra, rb = occ[ai][0], occ[bi][0]
                    ov_frames[ra, rb] += 1.0
                    ov_frames[rb, ra] += 1.0
                    ov_pdual[ra, rb] += prob_dual[t]
                    ov_pdual[rb, ra] += prob_dual[t]

    return {
        'N': N, 'active': active, 'q1': q1, 'v1': v1, 'q2': q2, 'v2': v2,
        'prob_dual': prob_dual, 'prob_solo': prob_solo,
        'p1_voiced': p1_voiced, 'p2_voiced': p2_voiced,
        'tracks': tracks, 'frame_to_tracks': frame_to_tracks,
        'z_lda_raw': z_lda_raw, 'z_lda': z_lda, 'z_f0_st': z_f0_st,
        'z_ene': z_ene, 'z_extra': z_extra, 'z_psolo': z_psolo,
        'z_ts': z_ts, 'z_te': z_te, 'z_tm': z_tm,
        'z_weight': z_weight, 'tr_mel_profiles': tr_mel_profiles,
        'ov_frames': ov_frames, 'ov_pdual': ov_pdual,
    }

def build_pairwise_features(desc):
    z_lda, z_lda_raw = desc['z_lda'], desc['z_lda_raw']
    z_f0, z_ene, z_ext = desc['z_f0_st'], desc['z_ene'], desc['z_extra']
    z_psolo, z_w = desc['z_psolo'], desc['z_weight']
    z_ts, z_te, z_tm = desc['z_ts'], desc['z_te'], desc['z_tm']
    mel_p, ov_f, ov_pd, N = desc['tr_mel_profiles'], desc['ov_frames'], desc['ov_pdual'], desc['N']
    R = len(z_w)
    wn = z_w / (np.sum(z_w) + 1e-8)
    z_lda_c = z_lda - (wn @ z_lda)[None, :]
    z_lda_cn = z_lda_c / (np.linalg.norm(z_lda_c, axis=1, keepdims=True) + 1e-8)

    f0_m = np.sum(wn * z_f0)
    f0_std = np.sqrt(np.sum(wn * (z_f0 - f0_m)**2) + 1e-6)
    best_ovar, otsu_gap = 0.0, 0.0
    for q_pct in (20, 35, 50, 65, 80):
        th = np.percentile(z_f0, q_pct)
        lo, hi = (z_f0 <= th), (z_f0 > th)
        if np.any(lo) and np.any(hi):
            w_lo, w_hi = np.sum(wn[lo]), np.sum(wn[hi])
            if min(w_lo, w_hi) >= 0.10:
                g = abs(np.sum(wn[hi] * z_f0[hi]) / w_hi - np.sum(wn[lo] * z_f0[lo]) / w_lo)
                if w_lo * w_hi * (g**2) > best_ovar:
                    best_ovar = w_lo * w_hi * (g**2)
                    otsu_gap = g

    ene_m = np.sum(wn * z_ene)
    ene_std = np.sqrt(np.sum(wn * (z_ene - ene_m)**2) + 1e-6)
    mel_cn = mel_p - (wn @ mel_p)[None, :]
    mel_cn /= (np.linalg.norm(mel_cn, axis=1, keepdims=True) + 1e-8)

    ii, jj = np.triu_indices(R, k=1)
    if len(ii) == 0:
        return ii, jj, np.zeros((0, 21), dtype=np.float64), otsu_gap, f0_std

    cos_raw = np.sum(z_lda[ii] * z_lda[jj], axis=1)
    cos_cent = np.sum(z_lda_cn[ii] * z_lda_cn[jj], axis=1)
    l2_raw = np.linalg.norm(z_lda_raw[ii] - z_lda_raw[jj], axis=1)
    mel_cos = np.sum(mel_cn[ii] * mel_cn[jj], axis=1)
    glot_diff = np.linalg.norm(z_ext[ii, :3] - z_ext[jj, :3], axis=1)
    sb_diff = np.linalg.norm(z_ext[ii, 3:] - z_ext[jj, 3:], axis=1)

    f0_diff = np.abs(z_f0[ii] - z_f0[jj])
    f0_prod_cent = ((z_f0[ii] - f0_m) * (z_f0[jj] - f0_m)) / (f0_std**2 + 1.0)
    ene_diff = np.abs(z_ene[ii] - z_ene[jj])
    ene_prod_cent = ((z_ene[ii] - ene_m) * (z_ene[jj] - ene_m)) / (ene_std**2 + 0.5)

    t_gap = np.maximum(0.0, np.maximum(z_ts[jj] - z_te[ii], z_ts[ii] - z_te[jj]))
    t_mid_diff = np.abs(z_tm[ii] - z_tm[jj]) / max(1.0, float(N))
    f0_jump_gap = np.where(t_gap <= 12, f0_diff / (1.0 + 0.15 * t_gap), 10.0)

    pair_X = np.column_stack([
        cos_raw, cos_cent, l2_raw, mel_cos, glot_diff, sb_diff,
        f0_diff, f0_diff / (f0_std + 1.0), f0_prod_cent,
        np.full(len(ii), f0_std), np.full(len(ii), otsu_gap),
        ene_diff, ene_prod_cent, np.full(len(ii), ene_std),
        np.log1p(t_gap), t_mid_diff, f0_jump_gap,
        ov_f[ii, jj], ov_pd[ii, jj], np.minimum(z_psolo[ii], z_psolo[jj]),
        np.log1p(np.minimum(z_w[ii], z_w[jj]))
    ])
    return ii, jj, pair_X, otsu_gap, f0_std

def refine_continuous_f0_and_bridge(P, f_q, other_fq):
    N = len(f_q)
    fq_b = f_q.copy()
    t = 0
    while t < N:
        if fq_b[t] >= 0:
            t_end = t + 1
            while t_end < N and fq_b[t_end] == -1 and (t_end - t) <= 5:
                t_end += 1
            if t_end < N and fq_b[t_end] >= 0 and 1 < (t_end - t) <= 5:
                if abs(GRID_ST[fq_b[t_end]] - GRID_ST[fq_b[t]]) <= 2.8:
                    for tm in range(t + 1, t_end):
                        alpha = (tm - t) / float(t_end - t)
                        st_interp = (1.0 - alpha) * GRID_ST[fq_b[t]] + alpha * GRID_ST[fq_b[t_end]]
                        q_cand = int(np.argmin(np.abs(GRID_ST - st_interp)))
                        if other_fq[tm] == -1 or abs(GRID_ST[q_cand] - GRID_ST[other_fq[tm]]) >= 1.0:
                            fq_b[tm] = q_cand
            t = t_end
        else:
            t += 1

    L_w = whitened_log_spec(P)
    f0_hz = np.zeros(N, dtype=np.float64)
    mults = 2.0 ** (np.linspace(-0.16, 0.16, 7) / 12.0)
    f_idx = np.arange(NFREQ, dtype=np.float64)

    for t in range(N):
        q = fq_b[t]
        if q < 0:
            continue
        f_base = F0_GRID[q]
        ks = np.arange(1, min(20, int(3600.0 // f_base) + 1), dtype=np.float64)
        wt = 1.0 / (1.0 + 0.08 * ks)
        if other_fq[t] >= 0:
            f_oth = F0_GRID[other_fq[t]]
            hf_base = ks * f_base
            nk_o = np.maximum(1.0, np.round(hf_base / f_oth))
            wt = np.where(np.abs(hf_base - nk_o * f_oth) < 1.5 * DF, 0.2, 1.0) * wt
        cands = f_base * mults
        bins_p = (cands[:, None] * ks[None, :]) / DF
        bins_v = (cands[:, None] * (ks[None, :] - 0.5)) / DF
        vp = np.interp(bins_p.ravel(), f_idx, L_w[:, t]).reshape(7, -1)
        vv = np.interp(bins_v.ravel(), f_idx, L_w[:, t]).reshape(7, -1)
        sc = (vp - vv) @ wt
        f0_hz[t] = cands[int(np.argmax(sc))]
    return fq_b, f0_hz

def compute_inst_freq_hz(X):
    F, N = X.shape
    bins = np.arange(F, dtype=np.float64)[:, None]
    f_inst = bins * DF * np.ones((1, N))
    if N > 1:
        expected_adv = np.exp(-1j * 2.0 * np.pi * bins * (HOP / float(NPERSEG)))
        prod = X[:, 1:] * np.conj(X[:, :-1]) * expected_adv
        dphi = np.angle(prod)
        f_inst[:, 1:] = (bins + (NPERSEG / (2.0 * np.pi * HOP)) * dphi) * DF
        f_inst[:, 0] = f_inst[:, 1]
    return f_inst

def continuous_comb(f0_hz_arr, freqs_hz):
    F = len(freqs_hz)
    N = len(f0_hz_arr)
    out = np.zeros((F, N), dtype=np.float64)
    sigma_f = 0.76 + 0.45 * (freqs_hz / 3500.0)
    for t in range(N):
        f0 = f0_hz_arr[t]
        if f0 <= 0.0:
            continue
        max_k = int(3900.0 // f0)
        if max_k < 1:
            continue
        nk = np.clip(np.round(freqs_hz / f0), 1.0, float(max_k))
        dist_bins = np.abs(freqs_hz - nk * f0) / DF
        valid = (freqs_hz >= 0.75 * f0) & (freqs_hz <= 3920.0)
        out[valid, t] = np.exp(-0.5 * (dist_bins[valid] / sigma_f[valid])**2)
    return out

def compute_complex_harm_cue(X, P, f0_0_hz, f0_1_hz, spec0, spec1, act0_s):
    F, N = X.shape
    g_cx = np.zeros((F, N), dtype=np.float64)
    S0_quad = np.zeros_like(X)
    f_idx = np.arange(F, dtype=np.float64)
    denom_s = 0.5 * spec0 + 0.5 * spec1 + 1e-12

    for t in range(N):
        h0 = f0_0_hz[t] > 0.0
        h1 = f0_1_hz[t] > 0.0
        if h0 and h1:
            q0 = int(np.argmin(np.abs(F0_GRID - f0_0_hz[t])))
            q1 = int(np.argmin(np.abs(F0_GRID - f0_1_hz[t])))
            if q0 == q1:
                g_cx[:, t] = act0_s[t] - 0.5
                continue
            W0, hf0 = W_CX[q0], HF_CX[q0]
            W1, hf1 = W_CX[q1], HF_CX[q1]
            K0, K1 = W0.shape[1], W1.shape[1]
            A = np.hstack([W0, W1])
            p_smooth = gaussian_filter1d(P[:, t], sigma=4.0)
            e0 = p_smooth * (spec0 / denom_s)
            e1 = p_smooth * (spec1 / denom_s)
            pr0 = 2.5 * np.interp(hf0 / DF, f_idx, e0) + 1e-10
            pr1 = 2.5 * np.interp(hf1 / DF, f_idx, e1) + 1e-10
            sig_n = 0.12 * p_smooth + 1e-10
            AW = A.conj().T * (1.0 / sig_n)[None, :]
            H = AW @ A
            H[np.arange(K0 + K1), np.arange(K0 + K1)] += 1.0 / np.concatenate([pr0, pr1])
            c_hat = np.linalg.solve(H, AW @ X[:, t])
            S0_h = W0 @ c_hat[:K0]
            S1_h = W1 @ c_hat[K0:]
            diff_h = 0.5 * (S0_h - S1_h)
            proj_re = np.real(diff_h * np.conj(X[:, t])) / (P[:, t] + 1e-12)
            g_cx[:, t] = np.clip(proj_re, -0.5, 0.5)
            S0_quad[:, t] = diff_h - proj_re * X[:, t]
        else:
            g_cx[:, t] = act0_s[t] - 0.5
    return g_cx, S0_quad

def build_full_tf_representation(X, P, desc, stage1, pair_clf):
    tracks = desc['tracks']
    R = len(tracks)
    z_weight = desc['z_weight']
    N = desc['N']
    ii, jj, pX, otsu_gap, f0_std = build_pairwise_features(desc)
    if len(ii) == 0:
        return None

    p_same = pair_clf.predict_proba(pX)[:, 1]
    signed_edge = (2.0 * p_same - 1.0) * np.sqrt(z_weight[ii] * z_weight[jj]) - 3.5 * desc['ov_pdual'][ii, jj]
    W_mat = np.zeros((R, R), dtype=np.float64)
    W_mat[ii, jj] = signed_edge
    W_mat[jj, ii] = signed_edge

    deg = np.sum(np.abs(W_mat), axis=1) + 1e-6
    Disq = 1.0 / np.sqrt(deg)
    _, evecs = eigh(W_mat * np.outer(Disq, Disq))
    inits = []
    for k_ev in (-1, -2, -3):
        if abs(k_ev) <= R:
            v = evecs[:, k_ev] * Disq
            inits.extend([(v >= 0.0).astype(int), (v >= np.median(v)).astype(int)])

    def signed_cut_obj(c_bin):
        m0, m1 = (c_bin == 0), (c_bin == 1)
        if not np.any(m0) or not np.any(m1):
            return -1e18
        W0, W1 = np.sum(z_weight[m0]), np.sum(z_weight[m1])
        if min(W0, W1) < 0.05 * (W0 + W1):
            return -1e18
        y_pm = np.where(c_bin == 0, 1.0, -1.0)
        return 0.5 * float(y_pm @ W_mat @ y_pm)

    best_sc, best_c = -1e18, np.zeros(R, dtype=int)
    for c0 in inits:
        c = c0.copy()
        if np.all(c == 0) or np.all(c == 1):
            c[::2] = 0
            c[1::2] = 1
        sc = signed_cut_obj(c)
        for _ in range(30):
            imp = False
            for r in range(R):
                c[r] ^= 1
                sn = signed_cut_obj(c)
                if sn > sc + 1e-7:
                    sc = sn
                    imp = True
                else:
                    c[r] ^= 1
            if not imp:
                break
        if sc > best_sc:
            best_sc = sc
            best_c = c.copy()

    spk0_idx, spk1_idx = np.where(best_c == 0)[0], np.where(best_c == 1)[0]
    if len(spk0_idx) == 0 or len(spk1_idx) == 0:
        return None

    y_pm = np.where(best_c == 0, 1.0, -1.0)
    graph_conf = float(y_pm @ W_mat @ y_pm) / (np.sum(np.abs(W_mat)) + 1e-6)
    W0_cl = np.sum(z_weight[spk0_idx])
    W1_cl = np.sum(z_weight[spk1_idx])
    bal_ratio = 4.0 * W0_cl * W1_cl / ((W0_cl + W1_cl)**2 + 1e-8)
    trk_p0 = 1.0 / (1.0 + np.exp(-np.clip(3.2 * (W_mat @ y_pm) / (np.mean(deg) + 1e-6), -4.0, 4.0)))

    mel_prof_0 = np.average(desc['tr_mel_profiles'][spk0_idx], 0, weights=z_weight[spk0_idx] + 1e-6)
    mel_prof_1 = np.average(desc['tr_mel_profiles'][spk1_idx], 0, weights=z_weight[spk1_idx] + 1e-6)
    mu_lda_0 = np.average(desc['z_lda'][spk0_idx], 0, weights=z_weight[spk0_idx] + 1e-6)
    mu_lda_1 = np.average(desc['z_lda'][spk1_idx], 0, weights=z_weight[spk1_idx] + 1e-6)
    mu_lda_0 /= (np.linalg.norm(mu_lda_0) + 1e-8)
    mu_lda_1 /= (np.linalg.norm(mu_lda_1) + 1e-8)
    mu_raw_0 = np.average(desc['z_lda_raw'][spk0_idx], 0, weights=z_weight[spk0_idx] + 1e-6)
    mu_raw_1 = np.average(desc['z_lda_raw'][spk1_idx], 0, weights=z_weight[spk1_idx] + 1e-6)
    lda_cos_sep = 1.0 - float(np.dot(mu_lda_0, mu_lda_1))
    lda_l2_sep = float(np.linalg.norm(mu_raw_0 - mu_raw_1))

    f0_st_0 = np.average(desc['z_f0_st'][spk0_idx], weights=z_weight[spk0_idx] + 1e-6)
    f0_st_1 = np.average(desc['z_f0_st'][spk1_idx], weights=z_weight[spk1_idx] + 1e-6)
    pitch_sep_st = abs(f0_st_0 - f0_st_1)
    ene_sep = abs(
        np.average(desc['z_ene'][spk0_idx], weights=z_weight[spk0_idx] + 1e-6)
        - np.average(desc['z_ene'][spk1_idx], weights=z_weight[spk1_idx] + 1e-6)
    )

    f_q0 = np.full(N, -1, dtype=int)
    f_q1 = np.full(N, -1, dtype=int)
    f_trkp0 = np.full(N, 0.5, dtype=np.float64)
    for r, tr in enumerate(tracks):
        spk = best_c[r]
        for fi, t in enumerate(tr['frames']):
            if spk == 0 and f_q0[t] == -1:
                f_q0[t] = tr['qs'][fi]
                f_trkp0[t] = trk_p0[r]
            elif spk == 1 and f_q1[t] == -1:
                f_q1[t] = tr['qs'][fi]
                f_trkp0[t] = trk_p0[r]

    prob_dual, prob_solo, q2 = desc['prob_dual'], desc['prob_solo'], desc['q2']
    for t in range(N):
        if desc['p1_voiced'][t] and 0.25 <= prob_dual[t] < 0.44 and prob_solo[t] < 0.35:
            qb = q2[t]
            if f_q0[t] >= 0 and f_q1[t] == -1 and abs(GRID_ST[qb] - f0_st_1) < 3.0 and abs(GRID_ST[qb] - GRID_ST[f_q0[t]]) >= 1.2:
                f_q1[t] = qb
            elif f_q1[t] >= 0 and f_q0[t] == -1 and abs(GRID_ST[qb] - f0_st_0) < 3.0 and abs(GRID_ST[qb] - GRID_ST[f_q1[t]]) >= 1.2:
                f_q0[t] = qb

    spec0 = np.exp(MEL44_PINV @ mel_prof_0); spec0 /= np.mean(spec0)
    spec1 = np.exp(MEL44_PINV @ mel_prof_1); spec1 /= np.mean(spec1)
    ubm_means, ubm_covs, ubm_lw = stage1['ubm_means'], stage1['ubm_covs'], stage1['ubm_lw']
    std_inv = 1.0 / np.sqrt(ubm_covs)
    log_mel_all = np.log(MEL44 @ P + 1e-10)
    cep_all = dct(log_mel_all, type=2, axis=0, norm='ortho')[1:33].T
    ext_all = compute_glottal_and_ltas_vec(P, desc['q1'])
    post_all = ubm_responsibilities(cep_all, ubm_means, ubm_covs, ubm_lw)
    res_all = (cep_all - post_all @ ubm_means) * (post_all @ std_inv)

    p_timbre0 = np.zeros(N, dtype=np.float64)
    act0_prior = np.zeros(N, dtype=np.float64)
    for t in range(N):
        st, ed = max(0, t - 2), min(N, t + 3)
        feat72 = np.concatenate([np.mean(res_all[st:ed], 0), np.mean(cep_all[st:ed], 0), np.mean(ext_all[st:ed], 0)])
        zt = (feat72 - stage1['mu_lda']) @ stage1['W_lda']
        zt /= (np.linalg.norm(zt) + 1e-8)
        pt = 1.0 / (1.0 + np.exp(-3.8 * (np.dot(zt, mu_lda_0) - np.dot(zt, mu_lda_1))))
        p_timbre0[t] = pt
        h0, h1 = (f_q0[t] >= 0), (f_q1[t] >= 0)
        if h0 and not h1:
            act0_prior[t] = 0.72 + 0.23 * prob_solo[t]
        elif h1 and not h0:
            act0_prior[t] = 1.0 - (0.72 + 0.23 * prob_solo[t])
        elif h0 and h1:
            act0_prior[t] = 0.50
        else:
            act0_prior[t] = pt

    act0_s = gaussian_filter1d(act0_prior, sigma=1.4)
    act1_s = 1.0 - act0_s
    freqs_hz = np.arange(NFREQ, dtype=np.float64) * DF
    hf_blend = np.clip((freqs_hz - 2200.0) / 1500.0, 0.05, 0.45)
    freq_idx = np.arange(NFREQ)

    P0_hat, P1_hat = np.zeros_like(P), np.zeros_like(P)
    P0_chirp, P1_chirp = np.zeros_like(P), np.zeros_like(P)
    CM0_mat, CM1_mat = np.zeros_like(P), np.zeros_like(P)
    ENV_rat = np.full_like(P, 0.5)

    for t in range(N):
        h0, h1 = (f_q0[t] >= 0), (f_q1[t] >= 0)
        if h0 and h1:
            cm0, cm1 = COMB_M[f_q0[t]], COMB_M[f_q1[t]]
            ccm0_q, ccm1_q = CHIRP_COMB[f_q0[t]], CHIRP_COMB[f_q1[t]]
            CM0_mat[:, t] = cm0; CM1_mat[:, t] = cm1
            ex0, ex1 = (cm0 > 0.35) & (cm1 < 0.22), (cm1 > 0.35) & (cm0 < 0.22)
            has0, has1 = (np.sum(ex0) >= 4), (np.sum(ex1) >= 4)
            env0 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(ex0)[0], np.log(P[ex0, t])), sigma=3.0)) if has0 else np.mean(P[:, t]) * spec0
            env1 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(ex1)[0], np.log(P[ex1, t])), sigma=3.0)) if has1 else np.mean(P[:, t]) * spec1
            P0_hat[:, t] = env0 * ((1.0 - hf_blend) * cm0 + hf_blend)
            P1_hat[:, t] = env1 * ((1.0 - hf_blend) * cm1 + hf_blend)
            c_env0, c_env1 = env0, env1
            if has0 and not has1:
                p1p = ccm1_q > 0.45
                rem1 = np.maximum(0.08 * P[:, t], P[:, t] - env0 * ccm0_q)
                if np.sum(p1p) >= 3:
                    c_env1 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(p1p)[0], np.log(rem1[p1p] + 1e-10)), sigma=3.0))
            elif has1 and not has0:
                p0p = ccm0_q > 0.45
                rem0 = np.maximum(0.08 * P[:, t], P[:, t] - env1 * ccm1_q)
                if np.sum(p0p) >= 3:
                    c_env0 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(p0p)[0], np.log(rem0[p0p] + 1e-10)), sigma=3.0))
            P0_chirp[:, t] = c_env0 * ((1.0 - hf_blend) * ccm0_q + hf_blend)
            P1_chirp[:, t] = c_env1 * ((1.0 - hf_blend) * ccm1_q + hf_blend)
            ENV_rat[:, t] = c_env0 / (c_env0 + c_env1 + 1e-12)
        elif h0:
            cm0, ccm0_q = COMB_M[f_q0[t]], CHIRP_COMB[f_q0[t]]
            CM0_mat[:, t] = cm0
            ex0 = cm0 > 0.35
            env0 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(ex0)[0], np.log(P[ex0, t])), sigma=3.0))
            P0_v = env0 * ((1.0 - hf_blend) * cm0 + hf_blend)
            res_E = np.maximum(0.0, P[:, t] - P0_v)
            w1 = act1_s[t]
            P0_hat[:, t] = P0_v + (1.0 - w1) * 0.55 * res_E
            P1_hat[:, t] = w1 * (res_E + 0.06 * P[:, t] * spec1)
            P0_cv = env0 * ((1.0 - hf_blend) * ccm0_q + hf_blend)
            res_Ec = np.maximum(0.0, P[:, t] - P0_cv)
            P0_chirp[:, t] = P0_cv + (1.0 - w1) * 0.55 * res_Ec
            P1_chirp[:, t] = w1 * (res_Ec + 0.06 * P[:, t] * spec1)
            ENV_rat[:, t] = env0 / (env0 + w1 * (res_E + 0.1 * P[:, t] * spec1) + 1e-12)
        elif h1:
            cm1, ccm1_q = COMB_M[f_q1[t]], CHIRP_COMB[f_q1[t]]
            CM1_mat[:, t] = cm1
            ex1 = cm1 > 0.35
            env1 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(ex1)[0], np.log(P[ex1, t])), sigma=3.0))
            P1_v = env1 * ((1.0 - hf_blend) * cm1 + hf_blend)
            res_E = np.maximum(0.0, P[:, t] - P1_v)
            w0 = act0_s[t]
            P1_hat[:, t] = P1_v + (1.0 - w0) * 0.55 * res_E
            P0_hat[:, t] = w0 * (res_E + 0.06 * P[:, t] * spec0)
            P1_cv = env1 * ((1.0 - hf_blend) * ccm1_q + hf_blend)
            res_Ec = np.maximum(0.0, P[:, t] - P1_cv)
            P1_chirp[:, t] = P1_cv + (1.0 - w0) * 0.55 * res_Ec
            P0_chirp[:, t] = w0 * (res_Ec + 0.06 * P[:, t] * spec0)
            ENV_rat[:, t] = w0 * (res_E + 0.1 * P[:, t] * spec0) / (env1 + w0 * (res_E + 0.1 * P[:, t] * spec0) + 1e-12)
        else:
            P0_hat[:, t] = act0_s[t] * spec0 * P[:, t]
            P1_hat[:, t] = act1_s[t] * spec1 * P[:, t]
            P0_chirp[:, t] = P0_hat[:, t]
            P1_chirp[:, t] = P1_hat[:, t]
            ENV_rat[:, t] = (act0_s[t] * spec0) / (act0_s[t] * spec0 + act1_s[t] * spec1 + 1e-12)

    # Gap-bridged continuous sub-Hz pitch refinement + instantaneous-frequency + complex harmonic Wiener cues!
    fq0_b, f0_0_hz = refine_continuous_f0_and_bridge(P, f_q0, f_q1)
    _, f0_1_hz = refine_continuous_f0_and_bridge(P, f_q1, fq0_b)
    ccm0 = continuous_comb(f0_0_hz, freqs_hz)
    ccm1 = continuous_comb(f0_1_hz, freqs_hz)

    f_inst = compute_inst_freq_hz(X)
    inst_m0 = np.zeros_like(P)
    inst_m1 = np.zeros_like(P)
    for t in range(N):
        if f0_0_hz[t] > 0.0:
            f0 = f0_0_hz[t]
            nk = np.clip(np.round(freqs_hz / f0), 1.0, float(int(3900 // f0)))
            inst_m0[:, t] = np.exp(-0.5 * ((f_inst[:, t] - nk * f0) / 8.0)**2) * (ccm0[:, t] > 0.15)
        if f0_1_hz[t] > 0.0:
            f1 = f0_1_hz[t]
            nk = np.clip(np.round(freqs_hz / f1), 1.0, float(int(3900 // f1)))
            inst_m1[:, t] = np.exp(-0.5 * ((f_inst[:, t] - nk * f1) / 8.0)**2) * (ccm1[:, t] > 0.15)

    P0_c, P1_c = np.zeros_like(P), np.zeros_like(P)
    for t in range(N):
        h0, h1 = (f0_0_hz[t] > 0.0), (f0_1_hz[t] > 0.0)
        if h0 and h1:
            c0, c1 = ccm0[:, t], ccm1[:, t]
            ex0, ex1 = (c0 > 0.38) & (c1 < 0.20), (c1 > 0.38) & (c0 < 0.20)
            has0, has1 = (np.sum(ex0) >= 4), (np.sum(ex1) >= 4)
            env0 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(ex0)[0], np.log(P[ex0, t])), sigma=2.8)) if has0 else np.mean(P[:, t]) * spec0
            env1 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(ex1)[0], np.log(P[ex1, t])), sigma=2.8)) if has1 else np.mean(P[:, t]) * spec1
            if has0 and not has1:
                p1p = c1 > 0.45; rem1 = np.maximum(0.08 * P[:, t], P[:, t] - env0 * c0)
                if np.sum(p1p) >= 3:
                    env1 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(p1p)[0], np.log(rem1[p1p] + 1e-10)), sigma=2.8))
            elif has1 and not has0:
                p0p = c0 > 0.45; rem0 = np.maximum(0.08 * P[:, t], P[:, t] - env1 * c1)
                if np.sum(p0p) >= 3:
                    env0 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(p0p)[0], np.log(rem0[p0p] + 1e-10)), sigma=2.8))
            P0_c[:, t] = env0 * ((1.0 - hf_blend) * c0 + hf_blend)
            P1_c[:, t] = env1 * ((1.0 - hf_blend) * c1 + hf_blend)
        elif h0:
            c0 = ccm0[:, t]; ex0 = c0 > 0.38
            env0 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(ex0)[0], np.log(P[ex0, t])), sigma=2.8)) if np.sum(ex0) >= 4 else np.mean(P[:, t]) * spec0
            P0_v = env0 * ((1.0 - hf_blend) * c0 + hf_blend); res_E = np.maximum(0.0, P[:, t] - P0_v)
            P0_c[:, t] = P0_v + (1.0 - act1_s[t]) * 0.55 * res_E
            P1_c[:, t] = act1_s[t] * (res_E + 0.06 * P[:, t] * spec1)
        elif h1:
            c1 = ccm1[:, t]; ex1 = c1 > 0.38
            env1 = np.exp(gaussian_filter1d(np.interp(freq_idx, np.where(ex1)[0], np.log(P[ex1, t])), sigma=2.8)) if np.sum(ex1) >= 4 else np.mean(P[:, t]) * spec1
            P1_v = env1 * ((1.0 - hf_blend) * c1 + hf_blend); res_E = np.maximum(0.0, P[:, t] - P1_v)
            P1_c[:, t] = P1_v + (1.0 - act0_s[t]) * 0.55 * res_E
            P0_c[:, t] = act0_s[t] * (res_E + 0.06 * P[:, t] * spec0)
        else:
            P0_c[:, t] = act0_s[t] * spec0 * P[:, t]
            P1_c[:, t] = act1_s[t] * spec1 * P[:, t]

    g_cx, S0_quad = compute_complex_harm_cue(X, P, f0_0_hz, f0_1_hz, spec0, spec1, act0_s)

    g1 = P0_hat / (P0_hat + P1_hat + 1e-12) - 0.5
    P0_6, P1_6 = (P0_hat + 1e-12)**0.65, (P1_hat + 1e-12)**0.65
    g2 = P0_6 / (P0_6 + P1_6) - 0.5
    g3 = P0_chirp / (P0_chirp + P1_chirp + 1e-12) - 0.5
    g4 = gaussian_filter1d(g1, sigma=2.2, axis=1)
    g5 = gaussian_filter1d(g1, sigma=6.5, axis=1)
    g6 = gaussian_filter1d(g1, sigma=5.0, axis=0)
    g7 = 0.5 * (CM0_mat - CM1_mat)
    g8 = ENV_rat - 0.5
    g9 = np.broadcast_to((spec0 / (spec0 + spec1 + 1e-12) - 0.5)[:, None], (NFREQ, N))
    g10 = np.broadcast_to((act0_s - 0.5)[None, :], (NFREQ, N))
    g11 = np.broadcast_to((gaussian_filter1d(p_timbre0, sigma=1.5) - 0.5)[None, :], (NFREQ, N))
    g12 = np.broadcast_to((gaussian_filter1d(f_trkp0, sigma=1.2) - 0.5)[None, :], (NFREQ, N))
    g_cont = P0_c / (P0_c + P1_c + 1e-12) - 0.5
    g_cont_comb = 0.5 * (ccm0 - ccm1)
    g_inst = 0.5 * (inst_m0 - inst_m1)
    g_cub1 = 4.0 * (g1 ** 3)
    g_cubc = 4.0 * (g_cont ** 3)

    G18 = np.stack([
        g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12,
        g_cont, g_cont_comb, g_inst, g_cub1, g_cubc, g_cx
    ], axis=0)

    W_pk = np.tanh(0.45 * whitened_log_spec(P))
    both_v = ((f0_0_hz > 0.0) & (f0_1_hz > 0.0)).astype(np.float64)
    one_v = ((f0_0_hz > 0.0) ^ (f0_1_hz > 0.0)).astype(np.float64)
    none_v = ((f0_0_hz <= 0.0) & (f0_1_hz <= 0.0)).astype(np.float64)

    S_mod = np.stack([
        np.ones((NFREQ, N)),
        np.full((NFREQ, N), np.clip(graph_conf, 0.0, 1.0)),
        np.full((NFREQ, N), np.clip(pitch_sep_st / 5.0, 0.0, 1.0)),
        np.full((NFREQ, N), np.clip(lda_cos_sep, 0.0, 1.5)),
        np.broadcast_to(prob_solo[None, :], (NFREQ, N)),
        np.broadcast_to(both_v[None, :], (NFREQ, N)),
        np.broadcast_to(one_v[None, :], (NFREQ, N)),
        np.broadcast_to(none_v[None, :], (NFREQ, N)),
        W_pk
    ], axis=0)

    act_m = desc['active']
    utt_diag = np.array([
        graph_conf, pitch_sep_st, otsu_gap, f0_std, lda_cos_sep, lda_l2_sep,
        ene_sep, bal_ratio,
        np.mean(prob_solo[act_m]) if np.any(act_m) else 0.0,
        np.mean(prob_dual[act_m]) if np.any(act_m) else 0.0,
        np.mean(both_v), np.mean(one_v), np.std(g1), float(R) / max(1.0, float(N))
    ], dtype=np.float64)

    return G18, S_mod, S0_quad, utt_diag

def eval_band_cholesky_mask(G18, S_mod, bw32):
    N = G18.shape[2]
    M_out = np.empty((NFREQ, N), dtype=np.float64)
    for b, sl in enumerate(BAND_SLICES):
        Gb = G18[:, sl, :].reshape(N_CUES, -1)
        Sb = S_mod[:, sl, :].reshape(N_MODS, -1)
        Phi = (Gb[:, None, :] * Sb[None, :, :]).reshape(N_BASIS, -1).T
        M_out[sl, :] = np.clip(0.5 + (Phi @ bw32[b]).reshape(sl.stop - sl.start, N), 0.01, 0.99)
    return M_out

# ---------------- Parallel Fitting Workers ----------------
_W_STAGE1 = None
_W_PAIR = None
_W_BW = None

def _init_w_s1(s1_mod):
    global _W_STAGE1
    _W_STAGE1 = s1_mod

def _init_w_s2(s1_mod, p_clf, bw=None):
    global _W_STAGE1, _W_PAIR, _W_BW
    _W_STAGE1 = s1_mod
    _W_PAIR = p_clf
    _W_BW = bw

def _clean_utt_worker(args):
    spk, path = args
    if not os.path.exists(path):
        return None
    y, _ = sf.read(path, dtype='float64')
    _, _, Z = stft(y, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    P = np.abs(Z)**2 + 1e-10
    E = np.sum(P, axis=0)
    act = E > (np.max(E) * 3e-3)
    if np.sum(act) < 8:
        return None
    P_act = P[:, act]
    W = whitened_log_spec(P_act)
    sc = SCORE_W @ W
    qb = np.argmax(sc, axis=0)
    voiced = np.max(sc, axis=0) > 0.21
    if np.sum(voiced) < 5:
        return None
    P_v = P_act[:, voiced]
    q_v = qb[voiced]
    lm = np.log(MEL44 @ P_v + 1e-10)
    cep = dct(lm, type=2, axis=0, norm='ortho')[1:33].T
    extra = compute_glottal_and_ltas_vec(P_v, q_v)
    return (spk, cep, extra)

def _mix_sup_worker(triple):
    mix_path, s1_path, s2_path = triple
    x, _ = sf.read(mix_path, dtype='float64')
    s1, _ = sf.read(s1_path, dtype='float64')
    s2, _ = sf.read(s2_path, dtype='float64')
    _, _, X = stft(x, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    _, _, S1 = stft(s1, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    _, _, S2 = stft(s2, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    P = np.abs(X)**2 + 1e-12
    P1 = np.abs(S1)**2 + 1e-12
    P2 = np.abs(S2)**2 + 1e-12
    active, q1, v1, q2, v2, full_feats = detect_frame_pitches_and_feats(P)
    idx = np.where(active & (v1 > 0.18))[0]
    if len(idx) == 0:
        return None
    X_rows = full_feats[idx]
    y_dual = np.zeros(len(idx), dtype=int)
    y_solo = np.zeros(len(idx), dtype=int)
    E1 = np.sum(P1, axis=0) + 1e-12
    E2 = np.sum(P2, axis=0) + 1e-12
    snr_abs = np.abs(10.0 * np.log10(E1 / E2))
    for i, t in enumerate(idx):
        y_solo[i] = 1 if snr_abs[t] >= 10.0 else 0
        if v2[t] > 0.12 and snr_abs[t] < 13.0:
            qa, qb = q1[t], q2[t]
            o1 = 0 if np.sum(P1[:, t] * COMB_M[qa]) >= np.sum(P2[:, t] * COMB_M[qa]) else 1
            unblk = (~BLOCK_M[qa]).astype(np.float64)
            excl2 = COMB_M[qb] * unblk
            o2 = 0 if np.sum(P1[:, t] * excl2) >= np.sum(P2[:, t] * excl2) else 1
            P_other = P2[:, t] if o1 == 0 else P1[:, t]
            e_hit = np.sum(P_other[4:175] * COMB_M[qb, 4:175]) / (np.sum(P_other[4:175]) + 1e-12)
            if o1 != o2 and e_hit > 0.32:
                y_dual[i] = 1
    return (X_rows, y_dual, y_solo)

def _pair_sup_worker(triple):
    mp, s1p, s2p = triple
    x, _ = sf.read(mp, dtype='float64')
    s1, _ = sf.read(s1p, dtype='float64')
    s2, _ = sf.read(s2p, dtype='float64')
    _, _, X = stft(x, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    _, _, S1 = stft(s1, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    _, _, S2 = stft(s2, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    P = np.abs(X)**2 + 1e-12
    P1 = np.abs(S1)**2 + 1e-12
    P2 = np.abs(S2)**2 + 1e-12
    desc = extract_tracklets_and_descriptors(P, _W_STAGE1)
    if desc is None:
        return None
    tracks = desc['tracks']
    R = len(tracks)
    owners = np.zeros(R, dtype=int)
    pur = np.zeros(R, dtype=np.float64)
    for r, tr in enumerate(tracks):
        e1 = sum(np.sum(P1[:, t] * COMB_M[q]) for t, q in zip(tr['frames'], tr['qs'])) + 1e-12
        e2 = sum(np.sum(P2[:, t] * COMB_M[q]) for t, q in zip(tr['frames'], tr['qs'])) + 1e-12
        owners[r] = 0 if e1 >= e2 else 1
        pur[r] = abs(np.log10(e1 / e2))
    ii, jj, pX, _, _ = build_pairwise_features(desc)
    if len(ii) == 0:
        return None
    same = (owners[ii] == owners[jj]).astype(int)
    pw = np.sqrt(desc['z_weight'][ii] * desc['z_weight'][jj]) * np.clip(np.minimum(pur[ii], pur[jj]), 0.2, 2.0)
    if len(ii) > 420:
        rng_l = np.random.default_rng(len(x) + R)
        sel = rng_l.choice(len(ii), size=420, replace=False)
        pX, same, pw = pX[sel], same[sel], pw[sel]
    return (pX, same, pw)

def _gram_and_opt_cal_worker(triple):
    mp, s1p, s2p = triple
    x, _ = sf.read(mp, dtype='float64')
    s1, _ = sf.read(s1p, dtype='float64')
    s2, _ = sf.read(s2p, dtype='float64')
    T_len = len(x)
    _, _, X = stft(x, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    _, _, S1 = stft(s1, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    _, _, S2 = stft(s2, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    P = np.abs(X)**2 + 1e-12
    desc = extract_tracklets_and_descriptors(P, _W_STAGE1)
    if desc is None:
        return None
    res_tf = build_full_tf_representation(X, P, desc, _W_STAGE1, _W_PAIR)
    if res_tf is None:
        return None
    G18, S_mod, S0_quad, utt_diag = res_tf

    M_init = np.clip(0.5 + G18[1], 0.01, 0.99)
    _, e0_i = istft(M_init * X, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    e0_i = e0_i[:T_len] if len(e0_i) >= T_len else np.pad(e0_i, (0, T_len - len(e0_i)))
    _, perm = pair_sisdri_and_perm(x, s1, s2, e0_i, x - e0_i)
    S_tgt = S1 if perm == 0 else S2
    Y_psm = np.clip(np.real(S_tgt * np.conj(X)) / (P + 1e-12), 0.0, 1.0) - 0.5
    W_p = (P ** 0.85) / (np.mean(P ** 0.85) + 1e-12)

    ts = slice(0, P.shape[1], 2)
    gl = np.zeros((N_BANDS, N_BASIS, N_BASIS), dtype=np.float64)
    rl = np.zeros((N_BANDS, N_BASIS), dtype=np.float64)
    for b, sl in enumerate(BAND_SLICES):
        Gb = G18[:, sl, ts].reshape(N_CUES, -1)
        Sb = S_mod[:, sl, ts].reshape(N_MODS, -1)
        Phi = (Gb[:, None, :] * Sb[None, :, :]).reshape(N_BASIS, -1).T
        wb = W_p[sl, ts].reshape(-1)
        Pw = Phi * wb[:, None]
        gl[b] = Pw.T @ Phi
        rl[b] = Pw.T @ Y_psm[sl, ts].reshape(-1)

    cal_pair = None
    if _W_BW is not None:
        M_pred = eval_band_cholesky_mask(G18, S_mod, _W_BW)
        q_scale = 0.30 * np.clip(utt_diag[0] * 1.5, 0.0, 1.0)
        _, e0_p = istft(M_pred * X + q_scale * S0_quad, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
        e0_p = e0_p[:T_len] if len(e0_p) >= T_len else np.pad(e0_p, (0, T_len - len(e0_p)))
        diff_w = e0_p - 0.5 * x
        best_a, best_s = 1.0, -1e9
        for a in np.linspace(0.05, 1.25, 25):
            ea = 0.5 * x + a * diff_w
            sc_a, _ = pair_sisdri_and_perm(x, s1, s2, ea, x - ea)
            if sc_a > best_s:
                best_s = sc_a
                best_a = float(a)
        diag_ext = np.append(utt_diag, [np.std(M_pred), np.mean(np.abs(M_pred - 0.5))])
        cal_pair = (diag_ext, best_a)

    return (gl, rl, cal_pair)

def _cal_only_worker(triple):
    mp, s1p, s2p = triple
    x, _ = sf.read(mp, dtype='float64')
    s1, _ = sf.read(s1p, dtype='float64')
    s2, _ = sf.read(s2p, dtype='float64')
    T_len = len(x)
    _, _, X = stft(x, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    P = np.abs(X)**2 + 1e-12
    desc = extract_tracklets_and_descriptors(P, _W_STAGE1)
    if desc is None:
        return None
    res_tf = build_full_tf_representation(X, P, desc, _W_STAGE1, _W_PAIR)
    if res_tf is None:
        return None
    G18, S_mod, S0_quad, utt_diag = res_tf
    M_pred = eval_band_cholesky_mask(G18, S_mod, _W_BW)
    q_scale = 0.30 * np.clip(utt_diag[0] * 1.5, 0.0, 1.0)
    _, e0_p = istft(M_pred * X + q_scale * S0_quad, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    e0_p = e0_p[:T_len] if len(e0_p) >= T_len else np.pad(e0_p, (0, T_len - len(e0_p)))
    diff_w = e0_p - 0.5 * x
    best_a, best_s = 1.0, -1e9
    for a in np.linspace(0.05, 1.25, 25):
        ea = 0.5 * x + a * diff_w
        sc_a, _ = pair_sisdri_and_perm(x, s1, s2, ea, x - ea)
        if sc_a > best_s:
            best_s = sc_a
            best_a = float(a)
    diag_ext = np.append(utt_diag, [np.std(M_pred), np.mean(np.abs(M_pred - 0.5))])
    return (diag_ext, best_a)

def solve_band_cholesky(Gram, Rhs):
    bw = np.zeros((N_BANDS, N_BASIS), dtype=np.float64)
    for b in range(N_BANDS):
        reg = 2.0e-2 * (np.trace(Gram[b]) / float(N_BASIS) + 1.0)
        cf, lw = cho_factor(Gram[b] + reg * np.eye(N_BASIS), lower=True)
        bw[b] = cho_solve((cf, lw), Rhs[b])
    return bw

def fit_models(train_dirs, n_workers=4):
    spk_utts = {}
    sup_triples = []
    for d in train_dirs:
        ids_path = os.path.join(d, 'ids.csv')
        if os.path.exists(ids_path):
            with open(ids_path, 'r') as f:
                rows = list(csv.reader(f))[1:]
            for r in rows:
                mix_id, u1, u2 = r[0], r[1], r[2]
                fn = mix_id if mix_id.endswith('.wav') else f'{mix_id}.wav'
                mp = os.path.join(d, 'input', fn)
                s1p = os.path.join(d, 's1', fn)
                s2p = os.path.join(d, 's2', fn)
                sup_triples.append((mp, s1p, s2p))
                spk_utts.setdefault(f'{d}_{u1.split("-")[0]}', {})[u1] = s1p
                spk_utts.setdefault(f'{d}_{u2.split("-")[0]}', {})[u2] = s2p
        else:
            for mp in sorted(glob.glob(os.path.join(d, 'input', '*.wav'))):
                bn = os.path.basename(mp)
                s1p, s2p = os.path.join(d, 's1', bn), os.path.join(d, 's2', bn)
                sup_triples.append((mp, s1p, s2p))
                spk_utts.setdefault(f'{d}_{bn}_1', {})[bn + '_1'] = s1p
                spk_utts.setdefault(f'{d}_{bn}_2', {})[bn + '_2'] = s2p

    # Stratified clean speaker selection (scales smoothly from 2,048 pilot mixtures to 64,700+ full mixtures!)
    max_clean_utts = 4800
    selected_clean = []
    spk_keys = sorted(spk_utts.keys())
    spk_lists = [list(spk_utts[k].items()) for k in spk_keys]
    rnd = 0
    while len(selected_clean) < max_clean_utts:
        added = False
        for k, lst in zip(spk_keys, spk_lists):
            if rnd < len(lst):
                selected_clean.append((k, lst[rnd][1]))
                added = True
                if len(selected_clean) >= max_clean_utts:
                    break
        if not added:
            break
        rnd += 1

    rng = np.random.default_rng(42)
    perm_idx = rng.permutation(len(sup_triples))
    shuffled_sup = [sup_triples[i] for i in perm_idx]

    # Disjoint out-of-sample splits sized cleanly for both 2,048 pilot and 64,700 full training sets
    if len(shuffled_sup) <= 2500:
        n1 = int(0.38 * len(shuffled_sup))
        n2 = int(0.28 * len(shuffled_sup))
        split_s1 = shuffled_sup[:n1]
        split_s2a = shuffled_sup[n1:n1 + n2]
        split_s2b = shuffled_sup[n1 + n2:]
    else:
        split_s1 = shuffled_sup[:1050]
        split_s2a = shuffled_sup[1050:1800]
        split_s2b = shuffled_sup[1800:2700]

    # Stage 1: 64-component UBM (closed-form EM) + 72->24 Exact LDA + Dual/Solo Bagged Trees
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        clean_res = [r for r in ex.map(_clean_utt_worker, selected_clean, chunksize=32) if r is not None]
        sup_res_s1 = [r for r in ex.map(_mix_sup_worker, split_s1, chunksize=16) if r is not None]

    all_cep = np.vstack([r[1] for r in clean_res])
    sub_idx = rng.choice(len(all_cep), size=min(80000, len(all_cep)), replace=False)
    ubm = GaussianMixture(n_components=64, covariance_type='diag', max_iter=60, random_state=42)
    ubm.fit(all_cep[sub_idx])
    ubm_lw = np.log(ubm.weights_ + 1e-12)
    std_inv = 1.0 / np.sqrt(ubm.covariances_)

    post_all = ubm_responsibilities(all_cep, ubm.means_, ubm.covariances_, ubm_lw)
    res_all = (all_cep - post_all @ ubm.means_) * (post_all @ std_inv)

    spk_to_id = {}
    X_seg, y_seg = [], []
    off = 0
    for spk, cep, ext in clean_res:
        L = len(cep)
        res_u = res_all[off:off + L]
        off += L
        sid = spk_to_id.setdefault(spk, len(spk_to_id))
        for st in range(0, L - 4, 7):
            ed = min(L, st + 10)
            X_seg.append(np.concatenate([np.mean(res_u[st:ed], 0), np.mean(cep[st:ed], 0), np.mean(ext[st:ed], 0)]))
            y_seg.append(sid)

    X_seg = np.array(X_seg, dtype=np.float64)
    y_seg = np.array(y_seg, dtype=int)
    mu_lda = np.mean(X_seg, axis=0)
    D = X_seg.shape[1]
    Sw = np.zeros((D, D), dtype=np.float64)
    Sb = np.zeros((D, D), dtype=np.float64)
    for c in np.unique(y_seg):
        Xc = X_seg[y_seg == c]
        if len(Xc) < 3:
            continue
        mc = np.mean(Xc, axis=0)
        df = Xc - mc
        Sw += df.T @ df
        dm = (mc - mu_lda)[:, None]
        Sb += len(Xc) * (dm @ dm.T)
    Sw /= max(1, len(X_seg) - len(np.unique(y_seg)))
    Sb /= max(1, len(X_seg))
    Sw += 1.2e-2 * (np.trace(Sw) / D) * np.eye(D)
    evals, evecs = eigh(Sb, Sw)
    order = np.argsort(evals)[::-1][:24]
    lam_lda = np.maximum(evals[order], 1e-4)
    W_lda = evecs[:, order] * np.sqrt(lam_lda / (1.0 + lam_lda))[None, :]

    X_sup = np.vstack([r[0] for r in sup_res_s1])
    y_dual = np.concatenate([r[1] for r in sup_res_s1])
    y_solo = np.concatenate([r[2] for r in sup_res_s1])
    if len(X_sup) > 160000:
        si = rng.choice(len(X_sup), size=160000, replace=False)
        X_sup, y_dual, y_solo = X_sup[si], y_dual[si], y_solo[si]

    dual_clf = ExtraTreesClassifier(
        n_estimators=104, max_depth=18, min_samples_leaf=5,
        bootstrap=True, n_jobs=n_workers, random_state=42
    ).fit(X_sup, y_dual)
    solo_clf = ExtraTreesClassifier(
        n_estimators=104, max_depth=16, min_samples_leaf=6,
        bootstrap=True, n_jobs=n_workers, random_state=43
    ).fit(X_sup, y_solo)
    dual_clf.n_jobs = 1
    solo_clf.n_jobs = 1

    stage1 = {
        'ubm_means': ubm.means_, 'ubm_covs': ubm.covariances_, 'ubm_lw': ubm_lw,
        'mu_lda': mu_lda, 'W_lda': W_lda, 'dual_clf': dual_clf, 'solo_clf': solo_clf,
    }

    # Stage 2A: Pairwise Tracklet Affinity Bagged Tree on disjoint split_s2a
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w_s1, initargs=(stage1,)) as ex:
        p_res = [r for r in ex.map(_pair_sup_worker, split_s2a, chunksize=12) if r is not None]

    pair_clf = ExtraTreesClassifier(
        n_estimators=128, max_depth=18, min_samples_leaf=7,
        bootstrap=True, n_jobs=n_workers, random_state=44
    ).fit(
        np.vstack([r[0] for r in p_res]),
        np.concatenate([r[1] for r in p_res]),
        sample_weight=np.concatenate([r[2] for r in p_res]),
    )
    pair_clf.n_jobs = 1

    # Stage 2B + 2C: 32-Band Direct Cholesky TF-Mask Solve + 2-Block Out-of-Fold Utterance Calibrator!
    mid_b = len(split_s2b) // 2
    block_A = split_s2b[:mid_b]
    block_B = split_s2b[mid_b:]

    Gram_A = np.zeros((N_BANDS, N_BASIS, N_BASIS), dtype=np.float64)
    Rhs_A = np.zeros((N_BANDS, N_BASIS), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w_s2, initargs=(stage1, pair_clf, None)) as ex:
        for rg in ex.map(_gram_and_opt_cal_worker, block_A, chunksize=10):
            if rg is not None:
                Gram_A += rg[0]
                Rhs_A += rg[1]
    bw_A = solve_band_cholesky(Gram_A, Rhs_A)

    Gram_B = np.zeros((N_BANDS, N_BASIS, N_BASIS), dtype=np.float64)
    Rhs_B = np.zeros((N_BANDS, N_BASIS), dtype=np.float64)
    cal_samples = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w_s2, initargs=(stage1, pair_clf, bw_A)) as ex:
        for rg in ex.map(_gram_and_opt_cal_worker, block_B, chunksize=10):
            if rg is not None:
                Gram_B += rg[0]
                Rhs_B += rg[1]
                if rg[2] is not None:
                    cal_samples.append(rg[2])
    bw_B = solve_band_cholesky(Gram_B, Rhs_B)
    bw_final = solve_band_cholesky(Gram_A + Gram_B, Rhs_A + Rhs_B)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w_s2, initargs=(stage1, pair_clf, bw_B)) as ex:
        for cp in ex.map(_cal_only_worker, block_A, chunksize=10):
            if cp is not None:
                cal_samples.append(cp)

    cal_reg = ExtraTreesRegressor(
        n_estimators=128, max_depth=10, min_samples_leaf=5,
        bootstrap=True, n_jobs=n_workers, random_state=45
    ).fit(
        np.array([c[0] for c in cal_samples]),
        np.array([c[1] for c in cal_samples]),
    )
    cal_reg.n_jobs = 1

    return {
        'stage1': stage1,
        'pair_clf': pair_clf,
        'bw32': bw_final,
        'cal_reg': cal_reg,
    }

def separate_waveform(x, model):
    T_len = len(x)
    if T_len < NPERSEG:
        h = np.nan_to_num(0.5 * x, nan=0.0, posinf=0.0, neginf=0.0).astype('<f4')
        return h, h

    _, _, X = stft(x, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    P = np.abs(X)**2 + 1e-12
    desc = extract_tracklets_and_descriptors(P, model['stage1'])
    if desc is None:
        h = np.nan_to_num(0.5 * x, nan=0.0, posinf=0.0, neginf=0.0).astype('<f4')
        return h, h

    res_tf = build_full_tf_representation(X, P, desc, model['stage1'], model['pair_clf'])
    if res_tf is None:
        h = np.nan_to_num(0.5 * x, nan=0.0, posinf=0.0, neginf=0.0).astype('<f4')
        return h, h

    G18, S_mod, S0_quad, utt_diag = res_tf
    M_pred = eval_band_cholesky_mask(G18, S_mod, model['bw32'])
    q_scale = 0.30 * np.clip(utt_diag[0] * 1.5, 0.0, 1.0)
    _, e0_raw = istft(M_pred * X + q_scale * S0_quad, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP)
    e0_raw = e0_raw[:T_len] if len(e0_raw) >= T_len else np.pad(e0_raw, (0, T_len - len(e0_raw)))

    diag_ext = np.append(utt_diag, [np.std(M_pred), np.mean(np.abs(M_pred - 0.5))])[None, :]
    alpha_hat = float(np.clip(model['cal_reg'].predict(diag_ext)[0], 0.05, 1.25))
    e0 = 0.5 * x + alpha_hat * (e0_raw - 0.5 * x)
    e1 = x - e0

    e0 = np.nan_to_num(e0, nan=0.0, posinf=0.0, neginf=0.0).astype('<f4')
    e1 = np.nan_to_num(e1, nan=0.0, posinf=0.0, neginf=0.0).astype('<f4')
    return e0, e1

_GLOBAL_MODEL = None

def _init_infer_worker(model):
    global _GLOBAL_MODEL
    _GLOBAL_MODEL = model

def _infer_one_file(args):
    in_path, out_path = args
    x, _ = sf.read(in_path, dtype='float64')
    if x.ndim > 1:
        x = x[:, 0]
    e0, e1 = separate_waveform(x, _GLOBAL_MODEL)
    np.stack([e0, e1], axis=0).astype('<f4').tofile(out_path)
    return len(x)

def main():
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = '/output'
    os.makedirs(out_dir, exist_ok=True)

    train_dirs = ['/data/train']
    if os.path.exists('/data/dev/s1') and os.path.realpath(test_dir) != os.path.realpath('/data/dev'):
        train_dirs.append('/data/dev')

    t0 = time.time()
    model = fit_models(train_dirs, n_workers=4)
    fit_sec = time.time() - t0
    print(f'[sep_system] Fitted statistical models on {train_dirs} in {fit_sec:.1f}s', flush=True)

    in_files = sorted(glob.glob(os.path.join(test_dir, 'input', '*.wav')))
    tasks = []
    for p in in_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        tasks.append((p, os.path.join(out_dir, f'{stem}.f32')))

    t1 = time.time()
    with ProcessPoolExecutor(max_workers=4, initializer=_init_infer_worker, initargs=(model,)) as ex:
        list(ex.map(_infer_one_file, tasks, chunksize=16))
    inf_sec = time.time() - t1
    print(f'[sep_system] Separated {len(tasks)} mixtures in {inf_sec:.1f}s ({inf_sec / max(1, len(tasks)) * 1000.0:.1f} ms/file)', flush=True)

if __name__ == '__main__':
    main()
