import os, time
import numpy as np
import soundfile as sf
import pandas as pd
from scipy.linalg import eigh
from sklearn.mixture import GaussianMixture
from dsp_utils import SR, periodic_hann, remove_dc, stft_fast, make_mel_fb, make_dct_matrix

N_FFT = 512
HOP = 128
WIN_A = np.sqrt(periodic_hann(N_FFT) + 1e-12)
WIN_H = periodic_hann(N_FFT)
FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
N_MELS_SPK = 24
N_MFCC_SPK = 19  # C1..C19 (exclude C0 energy!)
# Cover 80..3200 Hz (matching our sinusoidal reconstruction range!)
FB_SPK, FB_SPK_AVG, _ = make_mel_fb(N_MELS_SPK, N_FFT, SR, fmin=80.0, fmax=3200.0)
DCT_SPK = make_dct_matrix(N_MFCC_SPK + 1, N_MELS_SPK)[1:, :]  # (19, 24)

def power_to_spk_feat(P_frames, include_tilt=True):
    """P_frames: (F, T) STFT power -> (T, D) energy-normalized timbre features (C1..C19 + tilt)."""
    E = FB_SPK_AVG @ P_frames  # (24, T)
    Y = np.log(E + 1e-10)
    # Remove per-frame mean log-mel energy (loudness invariance!)
    Y_norm = Y - np.mean(Y, axis=0, keepdims=True)
    mfcc = DCT_SPK @ Y_norm  # (19, T)
    if include_tilt:
        # Spectral tilt / band ratios (linearly normalized across mel)
        lo = np.mean(Y_norm[:6], axis=0, keepdims=True)   # ~80-450Hz
        mid = np.mean(Y_norm[6:14], axis=0, keepdims=True) # ~450-1500Hz
        hi = np.mean(Y_norm[14:], axis=0, keepdims=True)   # ~1500-3200Hz
        # Also energy-log (for separate tracking) - NOT put in timbre UBM
        return np.vstack([mfcc, mid - lo, hi - lo, hi - mid]).T.astype(np.float64)
    return mfcc.T.astype(np.float64)

def harm_amps_to_spk_feat(freqs_k, pows_k):
    """Convert single-frame isolated harmonic powers (k*f0, |a_k|^2+|b_k|^2) to (D,) timbre feature!"""
    # Map harmonic powers onto mel bins using triangular interpolation weights (identical to FB_SPK!)
    # Use log-power interpolation? Wait: power interpolation matches STFT power spectrum best!
    # Floor silence at 1e-10 * total
    if len(freqs_k) == 0:
        return np.zeros(N_MFCC_SPK + 3, dtype=np.float64)
    # Build continuous spectrum at STFT bin grid via nearest/linear deposit, or direct mel eval:
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = mel2hz(np.linspace(hz2mel(80.0), hz2mel(3200.0), N_MELS_SPK + 2))
    # Smooth log-power envelope query at mel centers (handles missing/sparse high-f0 harmonics cleanly!)
    centers = pts[1:-1]
    lp = np.log(np.maximum(pows_k, 1e-12 * (np.max(pows_k) + 1e-12)))
    # Gaussian kernel bandwidth scaled with mel width (narrow at low freq, wider at high freq!)
    bws = np.maximum(75.0, 0.38 * (pts[2:] - pts[:-2]))
    diff = (centers[:, None] - freqs_k[None, :]) / bws[:, None]
    W = np.exp(-0.5 * diff * diff)
    den = np.sum(W, axis=1) + 1e-12
    Y = (W @ lp) / den
    Y_norm = Y - np.mean(Y)
    mfcc = DCT_SPK @ Y_norm
    lo = np.mean(Y_norm[:6])
    mid = np.mean(Y_norm[6:14])
    hi = np.mean(Y_norm[14:])
    return np.concatenate([mfcc, [mid - lo, hi - lo, hi - mid]])

def waveform_to_spk_frames_and_f0(s):
    """Extract clean STFT power frames + voiced mask + rough F0 for training speaker modeling."""
    s = remove_dc(s)
    rms = np.sqrt(np.mean(s * s)) + 1e-8
    s = s / rms
    X = stft_fast(s, N_FFT, HOP, WIN_A)
    P = X.real * X.real + X.imag * X.imag
    e_f = np.sum(P, axis=0)
    e_max = np.max(e_f) + 1e-12
    # Voiced frame energy + autocorr F0
    # Compute F0 via FFT autocorr on frames
    pad = N_FFT
    sp = np.pad(s, (pad, pad))
    rem = (len(sp) - N_FFT) % HOP
    if rem:
        sp = np.pad(sp, (0, HOP - rem))
    frames = np.lib.stride_tricks.sliding_window_view(sp, N_FFT)[::HOP] * WIN_H[None, :]
    Sp = np.fft.rfft(frames, n=1024, axis=1)
    ac = np.fft.irfft(Sp * np.conj(Sp), n=1024, axis=1)[:, :130]
    lag_min, lag_max = 21, 123  # 65..380 Hz
    ac0 = ac[:, 0:1] + 1e-12
    sub = ac[:, lag_min:lag_max + 1] / ac0
    pk_idx = np.argmax(sub, axis=1)
    pk_val = sub[np.arange(len(sub)), pk_idx]
    f0 = SR / (lag_min + pk_idx)
    voiced = (pk_val > 0.42) & (e_f > 2e-3 * e_max)
    # Apply 3000 Hz mask to STFT power to match harmonic reconstruction bandwidth!
    P_band = P.copy()
    P_band[FREQS > 3000.0, :] *= 0.0
    feat = power_to_spk_feat(P_band, include_tilt=True)
    log_e = np.log(e_f + 1e-10)
    return feat, np.log(f0), log_e, voiced

def fit_two_cov_plda(X_list, spk_ids, reg_w=0.1, reg_b=0.05):
    """Exact closed-form Two-Covariance / LDA whitening PLDA on unit-normalized or raw vectors.
    Returns mean, whitening proj P, diagonal between-speaker variance psi in whitened space."""
    X = np.asarray(X_list, dtype=np.float64)
    spk_ids = np.asarray(spk_ids)
    uniq = np.unique(spk_ids)
    N, D = X.shape
    mu = np.mean(X, axis=0)
    Xc = X - mu

    # Compute empirical within-speaker and total covariance
    Sw = np.zeros((D, D), dtype=np.float64)
    Sb = np.zeros((D, D), dtype=np.float64)
    n_tot_w = 0
    for s in uniq:
        idx = np.where(spk_ids == s)[0]
        if len(idx) < 2:
            continue
        Xs = Xc[idx]
        ms = np.mean(Xs, axis=0)
        diff = Xs - ms
        Sw += diff.T @ diff
        n_tot_w += (len(idx) - 1)
        Sb += len(idx) * np.outer(ms, ms)
    Sw = Sw / max(1, n_tot_w)
    Sb = Sb / max(1, N)
    # Shrinkage regularization (Ledoit-Wolf style toward diagonal/identity)
    dw = np.mean(np.diag(Sw)) + 1e-8
    Sw = (1.0 - reg_w) * Sw + reg_w * dw * np.eye(D)
    db = np.mean(np.diag(Sb)) + 1e-8
    Sb = (1.0 - reg_b) * Sb + reg_b * db * np.eye(D)

    # Simultaneous diagonalization of (Sb, Sw) via generalized eigenproblem: Sb v = lambda Sw v
    evals, evecs = eigh(Sb, Sw)
    # Sort descending
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    P = evecs[:, order].T  # (D, D): P @ Sw @ P.T = I, P @ Sb @ P.T = diag(evals)
    # Approximate true between-speaker variance psi = max(evals - Sw_bias, 0.01)
    # Actually use exact EM on whitened space for clean (W=diag, B=diag) 2-cov PLDA!
    Xw = (Xc @ P.T)
    # Run 10 exact closed-form EM steps of 2-cov PLDA (Prince & Elder / Ioffe 2006)
    psi = np.maximum(evals, 0.05)
    sig = np.ones(D, dtype=np.float64)
    groups = [Xw[spk_ids == s] for s in uniq]
    for _ in range(12):
        # E-step: posterior of speaker mean y_s ~ N(0, diag(psi)) given n_s obs x_i ~ N(y_s, diag(sig))
        b_num = np.zeros(D)
        w_num = np.zeros(D)
        n_obs = 0
        for Xs in groups:
            ns = len(Xs)
            sum_x = np.sum(Xs, axis=0)
            post_v = 1.0 / (1.0 / psi + ns / sig)
            post_m = post_v * (sum_x / sig)
            b_num += post_m * post_m + post_v
            diff = Xs - post_m[None, :]
            w_num += np.sum(diff * diff, axis=0) + ns * post_v
            n_obs += ns
        psi = np.maximum(b_num / len(groups), 1e-4)
        sig = np.maximum(w_num / max(1, n_obs), 1e-4)
    # Rescale P so within-speaker variance = 1 exactly!
    scale = 1.0 / np.sqrt(sig)
    P_final = P * scale[:, None]
    psi_final = psi / sig
    return {'mu': mu, 'P': P_final, 'psi': psi_final}

def plda_transform(model, X):
    return (X - model['mu']) @ model['P'].T

def plda_llr_matrix(Z, psi):
    """Exact pairwise same-vs-diff PLDA log-likelihood ratio matrix (N, N) for whitened Z (N, D)."""
    # For z1, z2 ~ N(y, I), y ~ N(0, diag(psi)):
    # same: [z1, z2] ~ N(0, [[psi+1, psi], [psi, psi+1]])
    # diff: z1, z2 iid N(0, psi+1)
    # LLR(z1, z2) = sum_d [ c1*(z1^2+z2^2) + c2*z1*z2 + c0 ]
    a = psi + 1.0
    b = psi
    # inv([[a,b],[b,a]]) = 1/(a^2-b^2) * [[a, -b], [-b, a]]
    denom = a * a - b * b
    # Diff term: 0.5*(z1^2 + z2^2)/a ; Same term: 0.5*(a*(z1^2+z2^2) - 2*b*z1*z2)/denom
    # LLR = -Same + Diff + log_det_term
    c1 = 0.5 * (1.0 / a - a / denom)  # negative!
    c2 = b / denom                     # positive!
    c0 = 0.5 * np.log((a * a) / denom)
    Z2 = Z * Z
    diag_term = Z2 @ c1  # (N,)
    cross = (Z * c2[None, :]) @ Z.T  # (N, N)
    return diag_term[:, None] + diag_term[None, :] + cross + np.sum(c0)

def plda_group_loglik(Z_grp, psi):
    """Exact marginal log-likelihood of a group of tracklets sharing 1 speaker (up to constant)."""
    n = Z_grp.shape[0]
    if n == 0:
        return 0.0
    sum_z = np.sum(Z_grp, axis=0)
    sum_z2 = np.sum(Z_grp * Z_grp, axis=0)
    # Cov = I_n + psi * 1 1^T; det = 1 + n * psi; inv = I_n - (psi/(1+n*psi)) 1 1^T
    ll = -0.5 * np.sum(np.log(1.0 + n * psi) + sum_z2 - (psi / (1.0 + n * psi)) * (sum_z * sum_z))
    return float(ll)

def fit_speaker_model(train_dir='/data/train', C_ubm=64, R_ivec=48, max_utts=1200, seed=42):
    t0 = time.time()
    rng = np.random.RandomState(seed)
    df = pd.read_csv(os.path.join(train_dir, 'ids.csv'))
    idx_all = rng.choice(len(df), size=min(max_utts, len(df)), replace=False)

    all_frames = []
    utt_data = []  # (spk, feat_voiced, log_f0_voiced, log_e_voiced)
    for idx in idx_all:
        row = df.iloc[idx]
        f = str(row['filename'])
        if not f.endswith('.wav'): f += '.wav'
        for col in ['s1', 's2']:
            spk = str(row[col]).split('-')[0]
            s, _ = sf.read(os.path.join(train_dir, col, f), dtype='float64')
            feat, lf0, le, vo = waveform_to_spk_frames_and_f0(s)
            if vo.sum() < 15:
                continue
            fv = feat[vo]
            lv = lf0[vo]
            ev = le[vo]
            utt_data.append((spk, fv, lv, ev))
            if len(fv) > 80:
                all_frames.append(fv[rng.choice(len(fv), size=80, replace=False)])
            else:
                all_frames.append(fv)

    X_ubm = np.vstack(all_frames)
    if len(X_ubm) > 120000:
        X_ubm = X_ubm[rng.choice(len(X_ubm), size=120000, replace=False)]
    print(f'SPK_MOD: extracted {len(utt_data)} clean utts, {len(X_ubm)} voiced frames in {time.time()-t0:.1f}s')

    ubm = GaussianMixture(n_components=C_ubm, covariance_type='diag', reg_covar=0.05,
                          max_iter=25, tol=1e-2, random_state=seed, init_params='kmeans')
    ubm.fit(X_ubm)
    mu_u = ubm.means_.astype(np.float64)        # (C, D)
    var_u = np.maximum(ubm.covariances_.astype(np.float64), 0.05)
    inv_std_u = 1.0 / np.sqrt(var_u)
    D = mu_u.shape[1]

    # Compute speaker-level MAP supervectors -> SVD Eigenvoice matrix T!
    spk_N = {}
    spk_F = {}
    # Also compute tracklet-length chunks (length 10..35 frames = 160..560ms!) for PLDA training!
    chunk_stats = []  # (spk, N_c, F_c, mean_lf0, mean_le)
    all_lf0_within, all_lf0_means, all_lf0_spks = [], [], []
    for spk, fv, lv, ev in utt_data:
        gam = ubm.predict_proba(fv)  # (T, C)
        # Chunk into random tracklet lengths (12..30 frames)
        T_v = len(fv)
        pos = 0
        while pos + 8 <= T_v:
            clen = int(rng.randint(10, 32))
            end = min(T_v, pos + clen)
            fc = fv[pos:end]
            gc = gam[pos:end]
            Nc = np.sum(gc, axis=0)  # (C,)
            # F_c = sum_t gamma_{t,c} * (x_t - mu_c) / sqrt(var_c)
            # = (gc.T @ fc - Nc[:,None]*mu_u) * inv_std_u
            Fc = (gc.T @ fc - Nc[:, None] * mu_u) * inv_std_u
            chunk_stats.append((spk, Nc, Fc.ravel(), float(np.median(lv[pos:end])), float(np.mean(ev[pos:end]))))
            pos = end
        # Full-utt stats for eigenvoice subspace T
        Nu = np.sum(gam, axis=0)
        Fu = (gam.T @ fv - Nu[:, None] * mu_u) * inv_std_u
        if spk not in spk_N:
            spk_N[spk] = np.zeros(C_ubm)
            spk_F[spk] = np.zeros((C_ubm, D))
        spk_N[spk] += Nu
        spk_F[spk] += Fu
        all_lf0_means.append(float(np.median(lv)))
        all_lf0_spks.append(spk)

    # Build speaker MAP supervectors
    spks = sorted(spk_N.keys())
    tau_map = 12.0
    S_mat = np.vstack([(spk_F[k] / (spk_N[k][:, None] + tau_map)).ravel() for k in spks])
    # Center
    S_mean = np.mean(S_mat, axis=0)
    S_c = S_mat - S_mean
    # SVD for eigenvoice subspace T: (C*D, R)
    _, _, Vt = np.linalg.svd(S_c, full_matrices=False)
    R = min(R_ivec, Vt.shape[0] - 1)
    T_mat = Vt[:R, :].T.copy()  # (C*D, R), orthonormal columns
    # Scale T_mat to match prior covariance (rough empirical scale factor = rms singular value / sqrt(D))
    T_blocks = T_mat.reshape(C_ubm, D, R)
    # Precompute T_c^T @ T_c for fast exact i-vector linear solve:
    # (I + sum_c N_c * T_c^T T_c) w = sum_c T_c^T F_c
    TT_c = np.einsum('cdr,cds->crs', T_blocks, T_blocks)  # (C, R, R)
    TT_flat = TT_c.reshape(C_ubm, R * R)

    def extract_ivec(Nc, Fc_flat, alpha=0.35):
        # alpha scales precision (like MAP regularization = prior variance!)
        prec = (Nc @ TT_flat).reshape(R, R) * alpha
        prec[np.diag_indices(R)] += 1.0
        rhs = (T_mat.T @ Fc_flat) * alpha
        w = np.linalg.solve(prec, rhs)
        # Length normalize (key trick for Gaussian PLDA!)
        return w / (np.linalg.norm(w) + 1e-8)

    # Extract i-vectors on ALL clean tracklet chunks -> fit PLDA!
    ivecs = np.vstack([extract_ivec(Nc, Fc) for _, Nc, Fc, _, _ in chunk_stats])
    c_spks = np.array([s for s, _, _, _, _ in chunk_stats])
    c_lf0 = np.array([lf for _, _, _, lf, _ in chunk_stats])
    c_le = np.array([le for _, _, _, _, le in chunk_stats])

    # Fit PLDA on i-vectors!
    plda_iv = fit_two_cov_plda(ivecs, c_spks, reg_w=0.05, reg_b=0.05)

    # Also fit 1D empirical within/between variance for log_f0 and log_energy!
    uniq_s = np.unique(c_spks)
    f0_w, f0_m, e_w, e_m = [], [], [], []
    for s in uniq_s:
        m = (c_spks == s)
        if m.sum() >= 2:
            f0_m.append(np.mean(c_lf0[m]))
            f0_w.extend((c_lf0[m] - np.mean(c_lf0[m])).tolist())
            e_m.append(np.mean(c_le[m]))
            e_w.extend((c_le[m] - np.mean(c_le[m])).tolist())
    f0_var_w = float(np.var(f0_w))
    f0_var_b = float(np.var(f0_m))
    e_var_w = float(np.var(e_w))
    e_var_b = float(np.var(e_m))
    # Also fit JOINT (i-vector + log_f0) PLDA!
    f0_std_tot = np.std(c_lf0) + 1e-8
    f0_n = ((c_lf0 - np.mean(c_lf0)) / f0_std_tot)[:, None]

    # Store clean speaker profiles too (mean i-vec + mean f0 + std f0) for optional speaker-bank matching!
    print(f'SPK_MOD ready in {time.time()-t0:.1f}s | chunks={len(ivecs)} spks={len(uniq_s)} R={R}')
    print(f'  log_f0: var_within={f0_var_w:.4f} (std={np.sqrt(f0_var_w):.3f}), var_between={f0_var_b:.4f} (std={np.sqrt(f0_var_b):.3f})')
    print(f'  log_e:  var_within={e_var_w:.4f} (std={np.sqrt(e_var_w):.3f}), var_between={e_var_b:.4f} (std={np.sqrt(e_var_b):.3f})')
    return {
        'ubm': ubm, 'mu_u': mu_u, 'var_u': var_u, 'inv_std_u': inv_std_u,
        'T_mat': T_mat, 'TT_flat': TT_flat, 'R': R, 'C_ubm': C_ubm, 'D': D,
        'plda_iv': plda_iv, 'alpha_ivec': 0.35,
        'f0_mu': float(np.mean(c_lf0)), 'f0_var_w': f0_var_w, 'f0_var_b': f0_var_b,
        'e_var_w': e_var_w, 'e_var_b': e_var_b,
    }

def extract_tracklet_ivec(model, frames_feat):
    """frames_feat: (L, D) -> unit-norm i-vector (R,)."""
    ubm = model['ubm']
    gam = ubm.predict_proba(frames_feat)
    Nc = np.sum(gam, axis=0)
    Fc = ((gam.T @ frames_feat - Nc[:, None] * model['mu_u']) * model['inv_std_u']).ravel()
    R = model['R']
    alpha = model['alpha_ivec']
    prec = (Nc @ model['TT_flat']).reshape(R, R) * alpha
    prec[np.diag_indices(R)] += 1.0
    rhs = (model['T_mat'].T @ Fc) * alpha
    w = np.linalg.solve(prec, rhs)
    return w / (np.linalg.norm(w) + 1e-8)

def verify_eer_on_dev(model, n_utts=300):
    """Evaluate clean 12-30 frame tracklet speaker verification EER on unseen /data/dev speakers!"""
    from sklearn.metrics import roc_auc_score, roc_curve
    df = pd.read_csv('/data/dev/ids.csv')
    rng = np.random.RandomState(123)
    idxs = rng.choice(len(df), size=n_utts, replace=False)
    chunks_iv, chunks_lf0, chunks_spk, chunks_gen = [], [], [], []
    for i in idxs:
        row = df.iloc[i]
        f = str(row['filename'])
        if not f.endswith('.wav'): f += '.wav'
        col = 's1'
        spk = str(row[col]).split('-')[0]
        s, _ = sf.read(f'/data/dev/{col}/{f}', dtype='float64')
        feat, lf0, le, vo = waveform_to_spk_frames_and_f0(s)
        if vo.sum() < 20:
            continue
        fv, lv = feat[vo], lf0[vo]
        # Take 2 chunks per utterance
        for pos in [0, min(len(fv) - 15, 25)]:
            end = min(len(fv), pos + 18)
            if end - pos < 10: continue
            chunks_iv.append(extract_tracklet_ivec(model, fv[pos:end]))
            chunks_lf0.append(float(np.median(lv[pos:end])))
            chunks_spk.append(spk)
            chunks_gen.append(1 if np.median(lv) > np.log(165.0) else 0)
    Z = plda_transform(model['plda_iv'], np.vstack(chunks_iv))
    LLR_iv = plda_llr_matrix(Z, model['plda_iv']['psi'])
    lf0 = np.array(chunks_lf0)
    # 1D Gaussian PLDA LLR for f0
    zf = (lf0 - model['f0_mu']) / np.sqrt(model['f0_var_w'])
    psif = model['f0_var_b'] / model['f0_var_w']
    LLR_f0 = plda_llr_matrix(zf[:, None], np.array([psif]))
    LLR_both = LLR_iv + LLR_f0
    spks = np.array(chunks_spk)
    gens = np.array(chunks_gen)
    triu = np.triu_indices(len(spks), k=1)
    y_same = (spks[triu[0]] == spks[triu[1]]).astype(int)
    same_gen = (gens[triu[0]] == gens[triu[1]])
    def eer(y, sc):
        fpr, tpr, _ = roc_curve(y, sc)
        fnr = 1 - tpr
        i = np.argmin(np.abs(fpr - fnr))
        return 0.5 * (fpr[i] + fnr[i]), roc_auc_score(y, sc)
    for name, M in [('F0_only', LLR_f0), ('iVec_PLDA_only', LLR_iv), ('iVec+F0_PLDA', LLR_both)]:
        s_all = M[triu]
        e_all, a_all = eer(y_same, s_all)
        e_sg, a_sg = eer(y_same[same_gen], s_all[same_gen])
        print(f'  DEV clean tracklet (~280ms) [{name:15s}]: ALL AUC={a_all:.4f} EER={100*e_all:.1f}% | SAME-GENDER AUC={a_sg:.4f} EER={100*e_sg:.1f}%')

if __name__ == '__main__':
    m = fit_speaker_model('/data/train', C_ubm=64, R_ivec=48, max_utts=1024, seed=42)
    verify_eer_on_dev(m, n_utts=300)
