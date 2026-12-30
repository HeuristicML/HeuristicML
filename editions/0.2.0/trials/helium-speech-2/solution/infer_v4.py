import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import time, multiprocessing as mp
import numpy as np
import soundfile as sf
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from track_pipeline import (
    SR, N_FFT, HOP, FREQS, WIN_A, W2, remove_dc, extract_mixture
)
from dsp_utils import periodic_hann, stft_fast, istft_fast
from speaker_plda import (
    waveform_to_spk_frames_and_f0, fit_two_cov_plda, plda_transform, plda_llr_matrix
)
from fgmm_v5_fast import fit_fgmm_v5, infer_fgmm_v5

WIN_S = np.sqrt(periodic_hann(N_FFT))

def _spk_feat_worker(args):
    path, spk = args
    s, _ = sf.read(path, dtype='float64')
    feat, lf0, le, vo = waveform_to_spk_frames_and_f0(s)
    if vo.sum() < 15:
        return None
    return (spk, feat[vo].astype(np.float32), lf0[vo].astype(np.float32))

def fit_clean_spk_fast(train_dir='/data/train', C_ubm=64, R_ivec=48, max_mix=750, seed=42):
    t0 = time.time()
    rng = np.random.RandomState(seed)
    df = pd.read_csv(os.path.join(train_dir, 'ids.csv'))
    idxs = rng.choice(len(df), size=min(max_mix, len(df)), replace=False)
    tasks = []
    for i in idxs:
        row = df.iloc[i]
        f = str(row['filename'])
        if not f.endswith('.wav'): f += '.wav'
        for col in ['s1', 's2']:
            tasks.append((os.path.join(train_dir, col, f), str(row[col]).split('-')[0]))
    ctx = mp.get_context('spawn')
    with ctx.Pool(4) as pool:
        res = pool.map(_spk_feat_worker, tasks, chunksize=16)
    utt_data = [r for r in res if r is not None]
    all_frames = [fv[rng.choice(len(fv), size=80, replace=False)] if len(fv) > 80 else fv
                  for _, fv, _ in utt_data]
    X_ubm = np.vstack(all_frames)
    if len(X_ubm) > 120000:
        X_ubm = X_ubm[rng.choice(len(X_ubm), size=120000, replace=False)]
    ubm = GaussianMixture(n_components=C_ubm, covariance_type='diag', reg_covar=0.05,
                          max_iter=25, tol=1e-2, random_state=seed, init_params='kmeans')
    ubm.fit(X_ubm)
    mu_u = ubm.means_.astype(np.float64)
    var_u = np.maximum(ubm.covariances_.astype(np.float64), 0.05)
    inv_std_u = 1.0 / np.sqrt(var_u)
    D = mu_u.shape[1]

    spk_N = {}; spk_F = {}; chunk_stats = []
    for spk, fv, lv in utt_data:
        fv64 = fv.astype(np.float64)
        gam = ubm.predict_proba(fv64)
        T_v = len(fv64); pos = 0
        while pos + 8 <= T_v:
            clen = int(rng.randint(10, 32))
            end = min(T_v, pos + clen)
            gc = gam[pos:end]; fc = fv64[pos:end]
            Nc = np.sum(gc, axis=0)
            Fc = (gc.T @ fc - Nc[:, None] * mu_u) * inv_std_u
            chunk_stats.append((spk, Nc, Fc.ravel(), float(np.median(lv[pos:end]))))
            pos = end
        Nu = np.sum(gam, axis=0)
        Fu = (gam.T @ fv64 - Nu[:, None] * mu_u) * inv_std_u
        if spk not in spk_N:
            spk_N[spk] = np.zeros(C_ubm); spk_F[spk] = np.zeros((C_ubm, D))
        spk_N[spk] += Nu; spk_F[spk] += Fu

    spks = sorted(spk_N.keys())
    S_mat = np.vstack([(spk_F[k] / (spk_N[k][:, None] + 12.0)).ravel() for k in spks])
    S_c = S_mat - np.mean(S_mat, axis=0)
    _, _, Vt = np.linalg.svd(S_c, full_matrices=False)
    R = min(R_ivec, Vt.shape[0] - 1)
    T_mat = Vt[:R, :].T.copy()
    T_blocks = T_mat.reshape(C_ubm, D, R)
    TT_flat = np.einsum('cdr,cds->crs', T_blocks, T_blocks).reshape(C_ubm, R * R)
    alpha = 0.35

    def ext_iv(Nc, Fc):
        prec = (Nc @ TT_flat).reshape(R, R) * alpha
        prec[np.diag_indices(R)] += 1.0
        w = np.linalg.solve(prec, (T_mat.T @ Fc) * alpha)
        return w / (np.linalg.norm(w) + 1e-8)

    ivecs = np.vstack([ext_iv(Nc, Fc) for _, Nc, Fc, _ in chunk_stats])
    c_spks = np.array([s for s, _, _, _ in chunk_stats])
    c_lf0 = np.array([lf for _, _, _, lf in chunk_stats])
    plda_iv = fit_two_cov_plda(ivecs, c_spks, reg_w=0.05, reg_b=0.05)

    uniq_s = np.unique(c_spks)
    fm = [np.mean(c_lf0[c_spks == s]) for s in uniq_s if (c_spks == s).sum() >= 2]
    f0_var_b = float(np.var(fm))
    print(f'SPK_FAST ready in {time.time()-t0:.1f}s | spks={len(uniq_s)} chunks={len(ivecs)} R={R}', flush=True)
    return {
        'ubm': ubm, 'mu_u': mu_u, 'inv_std_u': inv_std_u,
        'T_mat': T_mat, 'TT_flat': TT_flat, 'R': R, 'alpha': alpha,
        'plda_iv': plda_iv, 'f0_mu': float(np.mean(c_lf0)), 'f0_var_b': f0_var_b,
    }

def extract_rich_streams(xn, spk_mod, fgmm_mod, w_f0=1.0, w_civ=0.5, w_fg=0.5, lam_c=20.0, norm_k=2.0):
    """Returns both HARD & SOFT harmonic diffs, fGMM diff, plus frame- & utterance-level reliability cues!"""
    g1, g2 = infer_fgmm_v5(xn, fgmm_mod, n_sir_pair=2)
    ext = extract_mixture(xn, uv1=0.17, uv2=0.14, n_rounds=2, feat_jump=None)
    trs = ext['tracklets']; M = len(trs); n_fr = ext['n_fr']
    pad, T, f2t = ext['pad'], ext['T'], ext['f2t']
    v1s, v2s = ext['v1s'], ext['v2s']
    f1s, f2s = ext['f1s'], ext['f2s']
    zeros_fr = np.zeros(n_fr, dtype=np.float32)

    if M == 0:
        z = np.zeros_like(xn)
        return z, z, g1 - g2, 0.0, 0.0, 0.0, 0.0, zeros_fr, zeros_fr, zeros_fr, v1s, v2s

    lf0 = np.array([np.median(np.log(tr['f0s'])) for tr in trs])
    lens = np.array([float(len(tr['frames'])) for tr in trs])
    all_f, all_w, slices = [], [], []
    pos = 0
    for tr in trs:
        ft = tr['feats'][:, :22].astype(np.float64)
        iso = np.clip(tr['isos'], 0.0, 1.0)
        rr = np.clip(tr['rrs'], 0.0, 1.5)
        solo = tr['solo']
        fw = np.maximum((0.25 + 0.75 * iso) * (0.4 + 0.6 * solo) / (1.0 + 0.8 * rr), 0.05)
        all_f.append(ft); all_w.append(fw)
        slices.append((pos, pos + len(ft))); pos += len(ft)
    F_cat = np.vstack(all_f); W_cat = np.concatenate(all_w)
    G_cat = spk_mod['ubm'].predict_proba(F_cat) * W_cat[:, None]
    R = spk_mod['R']; mu_u = spk_mod['mu_u']; inv_std_u = spk_mod['inv_std_u']
    T_mat = spk_mod['T_mat']; TT_flat = spk_mod['TT_flat']; alpha = spk_mod['alpha']
    ivecs = np.zeros((M, R))
    for i, (s, e) in enumerate(slices):
        gc = G_cat[s:e]; fc = F_cat[s:e]
        Nc = np.sum(gc, axis=0)
        Fc = ((gc.T @ fc - Nc[:, None] * mu_u) * inv_std_u).ravel()
        prec = (Nc @ TT_flat).reshape(R, R) * alpha
        prec[np.diag_indices(R)] += 1.0
        w = np.linalg.solve(prec, (T_mat.T @ Fc) * alpha)
        ivecs[i] = w / (np.linalg.norm(w) + 1e-8)

    Z_iv = plda_transform(spk_mod['plda_iv'], ivecs)
    L_iv = plda_llr_matrix(Z_iv, spk_mod['plda_iv']['psi'])
    Zf = ((lf0 - spk_mod['f0_mu']) / 0.17)[:, None]
    L_f0 = plda_llr_matrix(Zf, np.array([spk_mod['f0_var_b'] / (0.17 ** 2)]))

    g1p = np.pad(g1, (pad, len(ext['xp']) - pad - T))
    g2p = np.pad(g2, (pad, len(ext['xp']) - pad - T))
    fg_sc = np.zeros(M)
    y1_l = ext['y1']; y2_l = ext['y2']
    for tid, tr in enumerate(trs):
        num = 0.0; den = 1e-10
        for fi, sl in zip(tr['frames'], tr['slots']):
            st = int(fi) * HOP
            y = y1_l[fi] if sl == 0 else y2_l[fi]
            dfg = (g1p[st:st + N_FFT] - g2p[st:st + N_FFT]) * WIN_A
            num += float(np.dot(y, dfg)); den += float(np.dot(y, y))
        fg_sc[tid] = np.clip(num / den, -1.0, 1.0)
    L_fg = np.outer(fg_sc, fg_sc) * 8.0

    C = np.zeros((M, M))
    for t in range(n_fr):
        a, b = f2t[t, 0], f2t[t, 1]
        if a >= 0 and b >= 0 and a != b:
            C[a, b] += 1.0; C[b, a] += 1.0

    wt = np.minimum(lens, 25.0) ** 0.65
    S = np.outer(wt, wt) * (w_f0 * L_f0 + w_civ * L_iv + w_fg * L_fg) - lam_c * C
    np.fill_diagonal(S, 0.0)
    _, evecs = np.linalg.eigh(S)
    inits = [np.where(evecs[:, -1] >= 0, 1.0, -1.0),
             np.where(lf0 >= np.median(lf0), 1.0, -1.0),
             np.where(fg_sc >= 0, 1.0, -1.0)]
    if M >= 3: inits.append(np.where(evecs[:, -2] >= 0, 1.0, -1.0))
    order = np.argsort(-lens)
    bs = inits[0]; bg = S @ bs; bv = -1e30
    for s0 in inits:
        s = s0.copy(); g = S @ s
        for _ in range(25):
            ch = False
            for u in order:
                if s[u] * g[u] < -1e-9:
                    s[u] = -s[u]; g += (2.0 * s[u]) * S[:, u]; ch = True
            if not ch: break
        v = float(s @ g)
        if v > bv: bv = v; bs = s; bg = g

    denom = np.sum(np.abs(S), axis=1) + 1e-8
    nm = np.clip((bs * bg) / denom, 0.0, 1.0)
    beta_soft = np.sign(bs) * np.tanh(nm * norm_k)
    beta_hard = bs

    xp = ext['xp']
    o1h = np.zeros_like(xp); o2h = np.zeros_like(xp)
    o1s = np.zeros_like(xp); o2s = np.zeros_like(xp)
    ws = np.zeros_like(xp)
    fr_nm = np.zeros(n_fr, dtype=np.float32)
    fr_fg_ag = np.zeros(n_fr, dtype=np.float32)
    fr_f0_gap = np.zeros(n_fr, dtype=np.float32)

    for fi in range(n_fr):
        st = fi * HOP; ws[st:st + N_FFT] += W2
        t0i, t1i = f2t[fi, 0], f2t[fi, 1]
        y1 = y1_l[fi]; y2 = y2_l[fi]
        if t0i >= 0 and t1i >= 0:
            bh = 0.5 * (beta_hard[t0i] - beta_hard[t1i])
            bso = 0.5 * (beta_soft[t0i] - beta_soft[t1i])
            fr_nm[fi] = 0.5 * (nm[t0i] + nm[t1i])
            fr_fg_ag[fi] = 0.5 * (bs[t0i] * fg_sc[t0i] + bs[t1i] * fg_sc[t1i])
            if f1s[fi] > 0 and f2s[fi] > 0:
                fr_f0_gap[fi] = abs(np.log(f1s[fi] / f2s[fi]))
        elif t0i >= 0:
            bh = beta_hard[t0i]; bso = beta_soft[t0i]
            fr_nm[fi] = nm[t0i]; fr_fg_ag[fi] = bs[t0i] * fg_sc[t0i]
        elif t1i >= 0:
            bh = -beta_hard[t1i]; bso = -beta_soft[t1i]
            fr_nm[fi] = nm[t1i]; fr_fg_ag[fi] = bs[t1i] * fg_sc[t1i]
        else:
            bh = 0.0; bso = 0.0
        xm = 0.5 * (y1 + y2); dy = 0.5 * (y1 - y2)
        o1h[st:st + N_FFT] += (xm + bh * dy) * WIN_A
        o2h[st:st + N_FFT] += (xm - bh * dy) * WIN_A
        o1s[st:st + N_FFT] += (xm + bso * dy) * WIN_A
        o2s[st:st + N_FFT] += (xm - bso * dy) * WIN_A

    inv_ws = 1.0 / (ws + 1e-12)
    dh_hard = ((o1h - o2h) * inv_ws)[pad:pad + T]
    dh_soft = ((o1s - o2s) * inv_ws)[pad:pad + T]
    dg = g1 - g2
    if float(np.dot(dh_hard, dg)) < 0.0:
        dg = -dg
        fr_fg_ag = -fr_fg_ag

    utt_iqr = float(np.percentile(lf0, 75) - np.percentile(lf0, 25)) if M >= 4 else 0.0
    mean_nm = float(np.sum(lens * nm) / (np.sum(lens) + 1e-8))
    corr_hg = float(np.dot(dh_soft, dg) / (np.linalg.norm(dh_soft) * np.linalg.norm(dg) + 1e-8))
    # Pitch bimodality cue (energy-weighted fraction of tracklets near low/high modes!)
    f0_std = float(np.std(lf0)) if M >= 2 else 0.0
    return dh_hard, dh_soft, dg, utt_iqr, f0_std, mean_nm, corr_hg, fr_nm, fr_fg_ag, fr_f0_gap, v1s, v2s

def build_tf_features_v4(xn, dh_hard, dh_soft, dg, iqr, f0_std, mnm, chg, fr_nm, fr_fg_ag, fr_f0_gap, v1s, v2s):
    X = stft_fast(xn, N_FFT, HOP, WIN_S)
    Dh_h = stft_fast(dh_hard, N_FFT, HOP, WIN_S)
    Dh_s = stft_fast(dh_soft, N_FFT, HOP, WIN_S)
    Dg = stft_fast(dg, N_FFT, HOP, WIN_S)
    P = X.real * X.real + X.imag * X.imag + 1e-10
    dhh = np.clip((Dh_h.real * X.real + Dh_h.imag * X.imag) / P, -1.5, 1.5)
    dhs = np.clip((Dh_s.real * X.real + Dh_s.imag * X.imag) / P, -1.5, 1.5)
    dgt = np.clip((Dg.real * X.real + Dg.imag * X.imag) / P, -1.5, 1.5)
    # Magnitude ratio diffs
    a1h = np.abs(0.5 * (X + Dh_s)); a2h = np.abs(0.5 * (X - Dh_s))
    dhm = (a1h - a2h) / (a1h + a2h + 1e-8)
    F, T = X.shape
    # Temporal 3-frame smoothing + frequency 3-bin smoothing
    dhs_st = dhs.copy(); dgt_st = dgt.copy(); dhh_st = dhh.copy()
    if T >= 3:
        dhs_st[:, 1:-1] = (dhs[:, :-2] + dhs[:, 1:-1] + dhs[:, 2:]) / 3.0
        dhh_st[:, 1:-1] = (dhh[:, :-2] + dhh[:, 1:-1] + dhh[:, 2:]) / 3.0
        dgt_st[:, 1:-1] = (dgt[:, :-2] + dgt[:, 1:-1] + dgt[:, 2:]) / 3.0
    dhs_sf = dhs.copy()
    if F >= 3:
        dhs_sf[1:-1, :] = (dhs[:-2, :] + dhs[1:-1, :] + dhs[2:, :]) / 3.0

    # Local frame agreement between Dh_s and Dg!
    num_c = np.sum(dhs * dgt * P, axis=0)
    den_c = np.sqrt(np.sum(dhs * dhs * P, axis=0) * np.sum(dgt * dgt * P, axis=0)) + 1e-10
    fr_corr = np.broadcast_to((num_c / den_c)[None, :], (F, T))

    freq_n = np.broadcast_to((FREQS[:, None] / 4000.0), (F, T))
    low_f = (freq_n < 0.35).astype(float)
    mid_f = ((freq_n >= 0.35) & (freq_n < 0.65)).astype(float)
    lp_c = np.clip(np.log(P / (np.mean(P) + 1e-12) + 1e-6) + 3.0, 0.0, 8.0)

    t_idx = np.arange(T); s_idx = np.arange(len(v1s))
    vs_2d = np.broadcast_to(np.interp(t_idx, s_idx, v1s.astype(float) + v2s.astype(float))[None, :], (F, T))
    fnm_2d = np.broadcast_to(np.interp(t_idx, s_idx, fr_nm)[None, :], (F, T))
    ffg_2d = np.broadcast_to(np.interp(t_idx, s_idx, fr_fg_ag)[None, :], (F, T))
    fgap_2d = np.broadcast_to(np.interp(t_idx, s_idx, fr_f0_gap)[None, :], (F, T))
    iqr_2d = np.full((F, T), iqr); fstd_2d = np.full((F, T), f0_std)
    mnm_2d = np.full((F, T), mnm); chg_2d = np.full((F, T), chg)

    Xu = np.stack([
        dhh, dhs, dgt, dhm, dhh_st, dhs_st, dgt_st, dhs_sf,
        dhh * fnm_2d, dhh * ffg_2d, dhh * fgap_2d, dhh * fr_corr,
        dhs * iqr_2d, dhs * fstd_2d, dhs * mnm_2d, dhs * chg_2d,
        dhs * low_f, dhs * mid_f, dhs * vs_2d, dhs * lp_c,
        dgt * iqr_2d, dgt * fstd_2d, dgt * mnm_2d, dgt * chg_2d,
        dgt * low_f, dgt * mid_f, dgt * vs_2d, dgt * lp_c,
        dgt * fnm_2d, dgt * fr_corr,
        dhh * np.abs(dhh), dgt * np.abs(dgt),
    ], axis=-1).astype(np.float32)  # 32 antisymmetric features!
    return Xu, X, P

_W_SPK = None; _W_FGMM = None; _W_RIDGE = None; _W_ET = None; _W_RF = None

def _init_train_worker(spk_mod, fgmm_mod):
    global _W_SPK, _W_FGMM
    _W_SPK = spk_mod; _W_FGMM = fgmm_mod

def _train_fusion_worker(args):
    xp_path, s1_path, s2_path, seed_i = args
    x, _ = sf.read(xp_path, dtype='float64')
    s1, _ = sf.read(s1_path, dtype='float64')
    s2, _ = sf.read(s2_path, dtype='float64')
    x_dc = remove_dc(x); s1_dc = remove_dc(s1); s2_dc = remove_dc(s2)
    rng = np.random.RandomState(seed_i)
    T_full = len(x_dc)
    target_T = int(rng.uniform(3.2, 8.5) * SR)
    if T_full > target_T:
        st = int(rng.randint(0, T_full - target_T))
        x_dc = x_dc[st:st + target_T]; s1_dc = s1_dc[st:st + target_T]; s2_dc = s2_dc[st:st + target_T]
    rms = float(np.sqrt(np.mean(x_dc * x_dc))) + 1e-8
    xn = x_dc / rms; s1n = s1_dc / rms; s2n = s2_dc / rms
    dhh, dhs, dg, iqr, fstd, mnm, chg, fnm, ffg, fgap, v1s, v2s = extract_rich_streams(xn, _W_SPK, _W_FGMM)
    Xu, X, P = build_tf_features_v4(xn, dhh, dhs, dg, iqr, fstd, mnm, chg, fnm, ffg, fgap, v1s, v2s)
    S1 = stft_fast(s1n, N_FFT, HOP, WIN_S)
    S2 = stft_fast(s2n, N_FFT, HOP, WIN_S)
    if float(np.dot(s1n - s2n, 0.5 * dhs + 0.5 * dg)) < 0.0:
        S1, S2 = S2, S1
    dt_tf = np.clip(((S1 - S2).real * X.real + (S1 - S2).imag * X.imag) / P, -1.5, 1.5)
    pf = P.ravel(); pf = pf / (pf.sum() + 1e-12)
    n_sel = min(800, len(pf))
    sel = rng.choice(len(pf), size=n_sel, replace=False, p=pf)
    return Xu.reshape(-1, Xu.shape[-1])[sel], dt_tf.ravel()[sel].astype(np.float32)

def fit_fusion_models(train_dir, spk_mod, fgmm_mod, n_mix=320, seed=42):
    t0 = time.time()
    rng = np.random.RandomState(seed)
    df = pd.read_csv(os.path.join(train_dir, 'ids.csv'))
    idxs = rng.choice(len(df), size=min(n_mix, len(df)), replace=False)
    tasks = []
    for k, i in enumerate(idxs):
        row = df.iloc[i]
        f = str(row['filename'])
        if not f.endswith('.wav'): f += '.wav'
        tasks.append((os.path.join(train_dir, 'input', f),
                      os.path.join(train_dir, 's1', f),
                      os.path.join(train_dir, 's2', f),
                      seed * 1000 + k))
    ctx = mp.get_context('spawn')
    with ctx.Pool(4, initializer=_init_train_worker, initargs=(spk_mod, fgmm_mod)) as pool:
        res = pool.map(_train_fusion_worker, tasks, chunksize=4)
    X_tr = np.vstack([r[0] for r in res]); y_tr = np.concatenate([r[1] for r in res])
    X_sym = np.vstack([X_tr, -X_tr]); y_sym = np.concatenate([y_tr, -y_tr])
    ridge = Ridge(alpha=100.0, fit_intercept=False).fit(X_sym, y_sym)
    et = ExtraTreesRegressor(n_estimators=100, max_depth=14, min_samples_leaf=25,
                             n_jobs=4, random_state=seed)
    et.fit(X_sym, y_sym)
    rf = RandomForestRegressor(n_estimators=60, max_depth=13, min_samples_leaf=30,
                               max_features='sqrt', n_jobs=4, random_state=seed + 1)
    rf.fit(X_sym, y_sym)
    print(f'Fusion v4 (Ridge+ET+RF) fitted on {len(X_tr)}x2 bins from {len(tasks)} cropped mixtures in {time.time()-t0:.1f}s', flush=True)
    return ridge, et, rf

def _init_infer_worker(spk_mod, fgmm_mod, ridge, et, rf):
    global _W_SPK, _W_FGMM, _W_RIDGE, _W_ET, _W_RF
    _W_SPK = spk_mod; _W_FGMM = fgmm_mod; _W_RIDGE = ridge; _W_ET = et; _W_RF = rf
    _W_ET.set_params(n_jobs=1)
    _W_RF.set_params(n_jobs=1)

def _infer_worker(args):
    in_path, out_path = args
    x, _ = sf.read(in_path, dtype='float64')
    x_dc = remove_dc(x)
    rms = float(np.sqrt(np.mean(x_dc * x_dc))) + 1e-8
    xn = x_dc / rms
    dhh, dhs, dg, iqr, fstd, mnm, chg, fnm, ffg, fgap, v1s, v2s = extract_rich_streams(xn, _W_SPK, _W_FGMM)
    Xu, X, _ = build_tf_features_v4(xn, dhh, dhs, dg, iqr, fstd, mnm, chg, fnm, ffg, fgap, v1s, v2s)
    F, T, C = Xu.shape
    Xf = Xu.reshape(-1, C)
    dr = _W_RIDGE.predict(Xf)
    de = _W_ET.predict(Xf)
    df_p = _W_RF.predict(Xf)
    d_pred = np.clip(0.35 * dr + 0.40 * de + 0.25 * df_p, -1.5, 1.5).reshape(F, T)
    e1 = istft_fast(0.5 * (1.0 + d_pred) * X, len(xn), N_FFT, HOP, WIN_S) * rms
    e2 = istft_fast(0.5 * (1.0 - d_pred) * X, len(xn), N_FFT, HOP, WIN_S) * rms
    out = np.stack([e1, e2], axis=0).astype('<f4')
    if not np.all(np.isfinite(out)):
        out = np.stack([x, x], axis=0).astype('<f4') * 0.5
    out.tofile(out_path)
    return 1

def main():
    t0 = time.time()
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    in_dir = os.path.join(test_dir, 'input')
    out_dir = '/output'
    os.makedirs(out_dir, exist_ok=True)
    train_dir = '/data/train'

    spk_mod = fit_clean_spk_fast(train_dir, C_ubm=64, R_ivec=48, max_mix=750, seed=42)
    fgmm_mod = fit_fgmm_v5(train_dir, 512, 128, 24, M=128, n_spk_clusters=32,
                           max_utts=1600, max_frames=180000, v_obs=4.0, seed=42)
    ridge, et, rf = fit_fusion_models(train_dir, spk_mod, fgmm_mod, n_mix=320, seed=42)

    files = sorted([f for f in os.listdir(in_dir) if f.endswith('.wav')])
    tasks = [(os.path.join(in_dir, f), os.path.join(out_dir, f[:-4] + '.f32')) for f in files]
    print(f'Separating {len(tasks)} mixtures on 4 workers...', flush=True)
    t_inf = time.time()
    ctx = mp.get_context('spawn')
    done = 0
    with ctx.Pool(4, initializer=_init_infer_worker, initargs=(spk_mod, fgmm_mod, ridge, et, rf)) as pool:
        for _ in pool.imap_unordered(_infer_worker, tasks, chunksize=8):
            done += 1
            if done % 500 == 0 or done == len(tasks):
                print(f'  {done}/{len(tasks)} done ({time.time()-t_inf:.1f}s)', flush=True)
    print(f'Total elapsed: {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
