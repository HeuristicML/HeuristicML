import os, sys, time, pickle, warnings
import numpy as np
import soundfile as sf
from scipy.signal import stft
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import multipitch as MP
import multipitch_v2 as MP2
import spk_cluster as SC

SR = 8000; N_FFT = 512; HOP = 128; N_BINS = 257; BIN_HZ = SR / N_FFT
WIN_ANA = np.sqrt(np.hanning(N_FFT + 1)[:-1])

N_EB = 20
def _make_mel_edges(n=N_EB):
    h2m = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    m2h = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    return m2h(np.linspace(h2m(65.0), h2m(3900.0), n + 1))
EB_EDGES = _make_mel_edges(N_EB)

def extract_seg_fp_v3(Z_mix, segs, f_mat, seg_id):
    P = (np.abs(Z_mix).T ** 2)
    T = P.shape[0]
    n_seg = len(segs)
    env = np.zeros((n_seg, N_EB), dtype=np.float64)
    env_w = np.zeros((n_seg, N_EB), dtype=np.float64)
    meta = []
    for sid, seg in enumerate(segs):
        b_sum = np.zeros(N_EB, dtype=np.float64)
        b_wt = np.zeros(N_EB, dtype=np.float64)
        f0s, ts, ps = [], [], []
        tilt_x, tilt_y, h1h2_vals, h1h3_vals = [], [], [], []
        tot_clean = 0.0; tot_h = 0.0
        for (t, fc, pc) in seg:
            if t < 0 or t >= T or fc <= 0: continue
            ts.append(t); f0s.append(fc); ps.append(pc)
            f_other = 0.0
            for slot in range(2):
                if seg_id[t, slot] >= 0 and seg_id[t, slot] != sid:
                    f_other = f_mat[t, slot]; break
            h1p = -99.0; h2p = -99.0; h3p = -99.0
            for k in range(1, 26):
                fk = k * fc
                if fk >= 3900.0: break
                tot_h += 1.0
                cw = 1.0
                if f_other > 0.0:
                    l = max(1, int(np.round(fk / f_other)))
                    dbin = abs(fk - l * f_other) / BIN_HZ
                    if dbin < 1.05: cw = 0.0
                    elif dbin < 1.85: cw = 0.35
                if cw <= 0.0: continue
                bi = int(np.round(fk / BIN_HZ))
                if bi < 1 or bi >= N_BINS - 1: continue
                pk = P[t, bi] + 0.5 * (P[t, bi - 1] + P[t, bi + 1])
                lp = np.log(pk + 1e-12)
                if k == 1: h1p = lp
                elif k == 2: h2p = lp
                elif k == 3: h3p = lp
                tot_clean += cw
                bd = int(np.searchsorted(EB_EDGES, fk)) - 1
                if 0 <= bd < N_EB:
                    b_sum[bd] += cw * pc * lp
                    b_wt[bd] += cw * pc
                if k <= 14:
                    tilt_x.append(np.log2(fk / 500.0))
                    tilt_y.append(lp)
            if h1p > -25.0 and h2p > -25.0: h1h2_vals.append(h1p - h2p)
            if h1p > -25.0 and h3p > -25.0: h1h3_vals.append(h1p - h3p)
        obs = b_wt > 1e-6
        if np.any(obs):
            ev = np.zeros(N_EB, dtype=np.float64)
            ev[obs] = b_sum[obs] / b_wt[obs]
            mu_e = np.sum(ev[obs] * b_wt[obs]) / np.sum(b_wt[obs])
            ev[obs] -= mu_e
            env[sid] = ev
            env_w[sid] = b_wt
        tilt = 0.0
        if len(tilt_x) >= 4:
            tx = np.array(tilt_x); ty = np.array(tilt_y)
            tx -= tx.mean(); ty -= ty.mean()
            den = np.sum(tx * tx)
            if den > 1e-6: tilt = float(np.sum(tx * ty) / den)
        f0_arr = np.array(f0s) if f0s else np.array([150.0])
        t_arr = np.array(ts) if ts else np.array([0])
        lf = np.log2(f0_arr)
        st_sl = float(lf[min(2, len(lf)-1)] - lf[0]) / max(min(2, len(lf)-1), 1)
        en_sl = float(lf[-1] - lf[max(0, len(lf)-3)]) / max(min(2, len(lf)-1), 1)
        meta.append({
            't0': int(t_arr[0]), 't1': int(t_arr[-1]),
            'dur': len(ts),
            'lf_mean': float(lf.mean()), 'lf_std': float(lf.std()),
            'lf_start': float(lf[0]), 'lf_end': float(lf[-1]),
            'sl_start': float(np.clip(st_sl, -0.05, 0.05)),
            'sl_end': float(np.clip(en_sl, -0.05, 0.05)),
            'tilt': tilt,
            'h1h2': float(np.mean(h1h2_vals)) if h1h2_vals else 0.0,
            'h1h3': float(np.mean(h1h3_vals)) if h1h3_vals else 0.0,
            'clean_frac': tot_clean / max(tot_h, 1.0),
            'mean_p': float(np.mean(ps)) if ps else 0.0,
            't_set': set(ts),
        })
    return env, env_w, meta

def _fit_one_plda(X, y):
    uniq = np.unique(y)
    n_comp = min(16, X.shape[1], max(1, len(uniq) - 1))
    lda = LinearDiscriminantAnalysis(n_components=n_comp, solver='eigen', shrinkage='auto')
    lda.fit(X, y)
    Z = lda.transform(X)
    d = Z.shape[1]
    sp_means = np.array([Z[y == c].mean(0) for c in uniq])
    Sw = np.cov((Z - sp_means[np.searchsorted(uniq, y)]).T)
    Sb = np.cov(sp_means.T)
    if d == 1:
        Sw = np.array([[float(Sw) + 1e-3]])
        Sb = np.array([[float(Sb) + 1e-4]])
    else:
        Sw = Sw + 1e-3 * np.eye(d)
        Sb = Sb + 1e-4 * np.eye(d)
    L = np.linalg.cholesky(Sw)
    Linv = np.linalg.inv(L)
    psi, U = np.linalg.eigh(Linv @ Sb @ Linv.T)
    psi = np.maximum(psi, 1e-4)
    P_proj = U.T @ Linv
    return {'lda': lda, 'P_proj': P_proj, 'psi': psi}

def _plda_project(X, pm):
    return pm['lda'].transform(X) @ pm['P_proj'].T

def _plda_llr_pair(u1, u2, psi):
    rho = psi / (psi + 1.0)
    omr2 = 1.0 - rho * rho
    s_var = (psi + 1.0) * omr2
    c_const = -0.5 * np.log(omr2)
    num = (u1 * u1 + u2 * u2) * (rho * rho) - 2.0 * rho * u1 * u2
    return float(np.sum(c_const - 0.5 * num / s_var))

def _plda_enroll_llr(u, u_bar, n_eff, psi):
    """
    Exact Bayesian Gaussian PLDA LLR comparing:
      H1: u and pooled speaker mean u_bar (average of n_eff segments) share the same speaker!
      H0: independent speakers!
    In diagonalized space: var(u) = psi + 1, var(u_bar) = psi + 1/n_eff, cov(u, u_bar|H1) = psi.
    """
    v1 = psi + 1.0
    v2 = psi + 1.0 / max(n_eff, 1.0)
    c = psi
    det_h1 = v1 * v2 - c * c
    det_h0 = v1 * v2
    # Log N(u, u_bar | H1) - Log N(u, u_bar | H0)
    quad_h1 = (v2 * u * u + v1 * u_bar * u_bar - 2.0 * c * u * u_bar) / det_h1
    quad_h0 = (u * u) / v1 + (u_bar * u_bar) / v2
    return float(np.sum(0.5 * np.log(det_h0 / det_h1) - 0.5 * (quad_h1 - quad_h0)))

def fit_three_plda(train_items, max_spks=400, seed=0):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    spk_paths = {}
    for sd, row in train_items:
        for col, sub in ((1, 's1'), (2, 's2')):
            sp = sd + ':' + row[col].split('-')[0]
            spk_paths.setdefault(sp, []).append(f'{sd}/{sub}/{row[0]}')
    spks = sorted(spk_paths.keys())
    if len(spks) > max_spks:
        spks = [spks[i] for i in np.sort(rng.choice(len(spks), max_spks, replace=False))]
    X_list, y_list, f0_list = [], [], []
    spk_f0_med = {}
    for si, sp in enumerate(spks):
        paths = spk_paths[sp]
        order = np.arange(len(paths)); rng.shuffle(order)
        sp_f0s = []; nc = 0
        for oi in order[:4]:
            x, _ = sf.read(paths[oi], dtype='float64')
            if len(x) < 2048: continue
            xn = x * (0.04 / np.sqrt(np.mean(x*x) + 1e-12))
            _, _, Z = stft(xn, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
            f0, _ = MP.extract_clean_f0_utterance(xn)
            run = []; segs = []
            for t in range(len(f0)):
                if f0[t] > 0:
                    sp_f0s.append(float(f0[t]))
                    run.append((t, float(f0[t]), 1.0))
                    if len(run) >= 8: segs.append(run); run = []
                else:
                    if len(run) >= 5: segs.append(run)
                    run = []
            if not segs: continue
            seg_id = np.full((len(f0), 2), -1, dtype=np.int32)
            env, env_w, meta = extract_seg_fp_v3(Z, segs, np.zeros((len(f0), 2)), seg_id)
            for k in range(len(segs)):
                vec = np.concatenate([env[k], [meta[k]['tilt'], 0.1 * meta[k]['h1h2'], 0.1 * meta[k]['h1h3']]])
                X_list.append(vec); y_list.append(si)
                nc += 1
            if nc >= 45: break
        if sp_f0s:
            spk_f0_med[si] = float(np.median(sp_f0s))
    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)
    pm_all = _fit_one_plda(X, y)
    # Within-gender PLDA: M-only (<160 Hz) and F-only (>=160 Hz)!
    m_spks = {si for si, f in spk_f0_med.items() if f < 160.0}
    f_spks = {si for si, f in spk_f0_med.items() if f >= 160.0}
    m_mask = np.isin(y, list(m_spks))
    f_mask = np.isin(y, list(f_spks))
    pm_m = _fit_one_plda(X[m_mask], y[m_mask]) if len(m_spks) >= 10 else pm_all
    pm_f = _fit_one_plda(X[f_mask], y[f_mask]) if len(f_spks) >= 10 else pm_all
    print(f"Fitted 3-PLDA (all={len(np.unique(y))}, M={len(m_spks)}, F={len(f_spks)}) top_psi all={np.round(pm_all['psi'][::-1][:4],2)} M={np.round(pm_m['psi'][::-1][:4],2)} F={np.round(pm_f['psi'][::-1][:4],2)} in {time.time()-t0:.1f}s")
    return {'all': pm_all, 'M': pm_m, 'F': pm_f}

def pair_features_v3(env, env_w, meta, ov, plda3):
    n = len(meta)
    X_tim = np.hstack([env, np.array([[m['tilt'], 0.1*m['h1h2'], 0.1*m['h1h3']] for m in meta])])
    U_all = _plda_project(X_tim, plda3['all'])
    U_m = _plda_project(X_tim, plda3['M'])
    U_f = _plda_project(X_tim, plda3['F'])
    Un_a = U_all / (np.linalg.norm(U_all, axis=1, keepdims=True) + 1e-8)
    Un_m = U_m / (np.linalg.norm(U_m, axis=1, keepdims=True) + 1e-8)
    Un_f = U_f / (np.linalg.norm(U_f, axis=1, keepdims=True) + 1e-8)

    # Pick dominant gender-appropriate within-gender PLDA for this utterance!
    lf_all = np.array([m['lf_mean'] for m in meta])
    w_all = np.array([m['dur'] for m in meta], dtype=np.float64)
    utt_f0_hz = 2.0 ** float(np.average(lf_all, weights=w_all))
    if utt_f0_hz < 155.0:
        U_wg, Un_wg, psi_wg = U_m, Un_m, plda3['M']['psi']
    else:
        U_wg, Un_wg, psi_wg = U_f, Un_f, plda3['F']['psi']

    utt_lf_std = max(float(np.std(lf_all)), 0.04) if n > 1 else 0.15
    utt_lf_rng = max(float(np.percentile(lf_all, 90) - np.percentile(lf_all, 10)), 0.08) if n > 1 else 0.30
    ov_dlf = [abs(meta[i]['lf_mean'] - meta[j]['lf_mean']) for i in range(n) for j in range(i+1, n) if ov[i, j] > 0]
    med_ov_dlf = float(np.median(ov_dlf)) if ov_dlf else utt_lf_rng

    pi, pj, feats = [], [], []
    for i in range(n):
        mi = meta[i]
        for j in range(i + 1, n):
            if ov[i, j] > 0: continue
            mj = meta[j]
            pi.append(i); pj.append(j)
            sw = np.minimum(env_w[i], env_w[j]); ssum = float(np.sum(sw))
            if ssum > 1e-6:
                diff = env[i] - env[j]
                l1 = float(np.sum(sw * np.abs(diff)) / ssum)
                l2 = float(np.sqrt(np.sum(sw * diff * diff) / ssum))
                ni = np.sqrt(np.sum(sw * env[i] * env[i])) + 1e-8
                nj = np.sqrt(np.sum(sw * env[j] * env[j])) + 1e-8
                cos_e = float(np.sum(sw * env[i] * env[j]) / (ni * nj))
            else:
                l1, l2, cos_e = 2.0, 2.5, 0.0
            plr_a = _plda_llr_pair(U_all[i], U_all[j], plda3['all']['psi'])
            plr_wg = _plda_llr_pair(U_wg[i], U_wg[j], psi_wg)
            cos_a = float(np.dot(Un_a[i], Un_a[j]))
            cos_wg = float(np.dot(Un_wg[i], Un_wg[j]))
            dlf = abs(mi['lf_mean'] - mj['lf_mean'])
            if mi['t1'] <= mj['t0']:
                gap = mj['t0'] - mi['t1']
                ext_i = mi['lf_end'] + mi['sl_end'] * min(gap, 6)
                ext_j = mj['lf_start'] - mj['sl_start'] * min(gap, 6)
                p_cont = min(abs(ext_i - mj['lf_start']), abs(mi['lf_end'] - ext_j))
                p_end = abs(mi['lf_end'] - mj['lf_start'])
            else:
                gap = mi['t0'] - mj['t1']
                ext_j = mj['lf_end'] + mj['sl_end'] * min(gap, 6)
                ext_i = mi['lf_start'] - mi['sl_start'] * min(gap, 6)
                p_cont = min(abs(ext_j - mi['lf_start']), abs(mj['lf_end'] - ext_i))
                p_end = abs(mj['lf_end'] - mi['lf_start'])
            feats.append([
                dlf * 12.0, dlf / utt_lf_std, dlf / med_ov_dlf, med_ov_dlf * 12.0,
                min(mi['lf_mean'], mj['lf_mean']), max(mi['lf_mean'], mj['lf_mean']),
                plr_a, plr_wg, cos_a, cos_wg,
                l1, l2, cos_e,
                abs(mi['tilt'] - mj['tilt']), abs(mi['h1h2'] - mj['h1h2']), abs(mi['h1h3'] - mj['h1h3']),
                np.log1p(max(0, gap)), p_cont * 12.0, p_end * 12.0,
                min(mi['dur'], mj['dur']), min(mi['clean_frac'], mj['clean_frac']),
            ])
    return np.array(pi, dtype=np.int32), np.array(pj, dtype=np.int32), np.array(feats, dtype=np.float32), (U_all, U_wg, psi_wg)

def solve_2partition_cc_em(n, W_mat, ov_mat, meta, U_all, psi_all, U_wg, psi_wg, is_mf_prob=0.0):
    """
    1) Signed spectral Fiedler vector + multi-start 1-flip local search (with hard cannot-link penalty).
    2) Connected-component atomic flip search! Flips simultaneous overlapping pairs (u, v) together
       so cannot-link constraints NEVER trap pairs in the wrong permutation!
    3) Pooled Speaker-Centroid EM Refinement (leave-self-out exact Bayesian PLDA enrollment +
       global F0 Gaussian LLR + graph edges!) — flips both isolated segments AND overlapping pairs!
    """
    if n <= 1:
        return np.ones(n, dtype=np.int8)
    A = W_mat.copy()
    for i in range(n):
        for j in range(i + 1, n):
            if ov_mat[i, j] > 0:
                pen = -30.0 * min(ov_mat[i, j], 6)
                A[i, j] = pen; A[j, i] = pen
    np.fill_diagonal(A, 0.0)

    # Find connected components of the overlap (cannot-link) graph!
    visited = np.zeros(n, dtype=bool)
    comps = []
    for i in range(n):
        if visited[i]: continue
        stack = [i]; comp = []; visited[i] = True
        while stack:
            u = stack.pop(); comp.append(u)
            for v in range(n):
                if not visited[v] and ov_mat[u, v] > 0:
                    visited[v] = True; stack.append(v)
        comps.append(comp)

    def obj(y):
        return 0.5 * float(y @ (A @ y))

    def local_opt(y):
        y = y.copy()
        for _ in range(40):
            improved = False
            # Try single-node flips
            Ay = A @ y
            gains = -2.0 * y * Ay
            bi = int(np.argmax(gains))
            if gains[bi] > 1e-6:
                y[bi] = -y[bi]; improved = True
            else:
                # Try atomic connected-component flips (size >= 2)!
                best_cg = 1e-6; best_c = None
                for c in comps:
                    if len(c) < 2: continue
                    # Compute objective change when flipping ALL nodes in c
                    yc = y.copy()
                    for u in c: yc[u] = -yc[u]
                    cg = obj(yc) - obj(y)
                    if cg > best_cg:
                        best_cg = cg; best_c = c
                if best_c is not None:
                    for u in best_c: y[u] = -y[u]
                    improved = True
            if not improved:
                break
        return y

    evals, evecs = np.linalg.eigh(A)
    best_y = local_opt(np.where(evecs[:, -1] >= 0, 1.0, -1.0))
    best_sc = obj(best_y)
    if n >= 2:
        y2 = local_opt(np.where(evecs[:, -2] >= 0, 1.0, -1.0))
        if obj(y2) > best_sc:
            best_sc = obj(y2); best_y = y2
    rng = np.random.default_rng(0)
    for _ in range(16):
        yr = local_opt(rng.choice([-1.0, 1.0], size=n))
        sc = obj(yr)
        if sc > best_sc:
            best_sc = sc; best_y = yr

    # Step 3: Pooled Speaker-Centroid EM Refinement (leave-self-out PLDA enrollment + F0 Gaussian + graph!)
    # Use clean segment weights w_i = dur_i * (0.3 + clean_frac_i)
    y = best_y.copy()
    wt = np.array([min(m['dur'], 20.0) * (0.25 + m['clean_frac']) for m in meta], dtype=np.float64)
    lf = np.array([m['lf_mean'] for m in meta], dtype=np.float64)
    # Choose within-gender or global PLDA based on pitch spread of the two clusters
    ov_dlf = [abs(lf[i] - lf[j]) * 12.0 for i in range(n) for j in range(i+1, n) if ov_mat[i, j] > 0]
    is_same_g = (np.median(ov_dlf) < 4.5) if ov_dlf else False
    U_use = U_wg if is_same_g else U_all
    psi_use = psi_wg if is_same_g else psi_all

    # Compute leave-self-out pooled score of assigning node u to +1 vs -1
    def node_pool_margin(u, cur_y, exclude_set):
        # Returns (logP(u in +1) - logP(u in -1))
        idx_p = [k for k in range(n) if cur_y[k] > 0 and k not in exclude_set]
        idx_m = [k for k in range(n) if cur_y[k] < 0 and k not in exclude_set]
        if not idx_p or not idx_m:
            return 0.0
        wp = wt[idx_p]; wm = wt[idx_m]
        up = np.average(U_use[idx_p], axis=0, weights=wp)
        um = np.average(U_use[idx_m], axis=0, weights=wm)
        # Effective number of independent segments (~ sum(w)/mean_w, capped softly)
        np_eff = min(8.0, float(np.sum(wp) / 6.0))
        nm_eff = min(8.0, float(np.sum(wm) / 6.0))
        plda_m = _plda_enroll_llr(U_use[u], up, np_eff, psi_use) - _plda_enroll_llr(U_use[u], um, nm_eff, psi_use)
        # Pitch Gaussian margin (within-speaker F0 std ~ 0.16 octaves ≈ 2.0 semitones!)
        fp = float(np.average(lf[idx_p], weights=wp))
        fm = float(np.average(lf[idx_m], weights=wm))
        sig_f = 0.20  # ~2.4 semitones
        f0_m = -0.5 * ((lf[u] - fp) / sig_f) ** 2 + 0.5 * ((lf[u] - fm) / sig_f) ** 2
        # Mild duration weighting + combine with pairwise graph margin (no overlap pen!)
        edge_m = float(np.sum([W_mat[u, k] * cur_y[k] for k in range(n) if k not in exclude_set]))
        # Weight pooled PLDA heavily! (For same-gender, PLDA timbre dominates; for MF, F0 dominates!)
        w_plda = 1.15 if is_same_g else 0.70
        w_f0 = 0.65 if is_same_g else 1.25
        return w_plda * plda_m + w_f0 * f0_m + 0.12 * edge_m

    for _it in range(6):
        n_flips = 0
        for c in comps:
            # Score keeping component c as-is vs flipping ALL nodes in c!
            c_set = set(c)
            m_keep = 0.0
            for u in c:
                # margin prefers +1 if positive, -1 if negative
                m_u = node_pool_margin(u, y, c_set)
                m_keep += y[u] * m_u * (wt[u] / 6.0)
            if m_keep < -0.15:
                for u in c: y[u] = -y[u]
                n_flips += 1
        if n_flips == 0:
            break
    return y.astype(np.int8)

def assign_segments_v3(Z_mix, segs, f_mat, seg_id, cluster_model, canon_by_f0=True):
    n = len(segs)
    if n == 0:
        return np.zeros(0, dtype=np.int8), np.zeros((len(f_mat), 2)), np.zeros((len(f_mat), 2))
    env, env_w, meta = extract_seg_fp_v3(Z_mix, segs, f_mat, seg_id)
    if n == 1:
        y = np.ones(1, dtype=np.int8)
    else:
        ov = SC.compute_overlap_matrix(meta)
        pi, pj, feats, (U_all, U_wg, psi_wg) = pair_features_v3(env, env_w, meta, ov, cluster_model['plda3'])
        W_mat = np.zeros((n, n), dtype=np.float64)
        if len(pi) > 0:
            probs = np.clip(cluster_model['et_aff'].predict_proba(feats)[:, 1], 0.01, 0.99)
            logits = np.log(probs / (1.0 - probs))
            for k in range(len(pi)):
                i, j = pi[k], pj[k]
                wt = np.sqrt(min(meta[i]['dur'], 15.0) * min(meta[j]['dur'], 15.0)) / 5.0
                v = float(np.clip(logits[k], -4.5, 4.5)) * wt
                W_mat[i, j] = v; W_mat[j, i] = v
        y = solve_2partition_cc_em(n, W_mat, ov, meta, U_all, cluster_model['plda3']['all']['psi'], U_wg, psi_wg)
        if canon_by_f0:
            w1 = [meta[k]['dur'] for k in range(n) if y[k] == 1]
            f1 = [meta[k]['lf_mean'] for k in range(n) if y[k] == 1]
            w2 = [meta[k]['dur'] for k in range(n) if y[k] == -1]
            f2 = [meta[k]['lf_mean'] for k in range(n) if y[k] == -1]
            if w1 and w2 and np.average(f1, weights=w1) > np.average(f2, weights=w2):
                y = -y
    n_fr = len(f_mat)
    f_ord = np.zeros((n_fr, 2), dtype=np.float64)
    p_ord = np.zeros((n_fr, 2), dtype=np.float64)
    for sid, seg in enumerate(segs):
        col = 0 if y[sid] == 1 else 1
        for (t, fc, pc) in seg:
            if 0 <= t < n_fr and pc > p_ord[t, col]:
                f_ord[t, col] = fc; p_ord[t, col] = pc
    return y, f_ord, p_ord

_W_MP = None; _W_P3 = None
def _init_aff_v3(mp_m, p3):
    global _W_MP, _W_P3
    mp_m['et1'].n_jobs = 1; mp_m['et2'].n_jobs = 1
    _W_MP = mp_m; _W_P3 = p3

def _aff_w_v3(args):
    sd, fn = args
    m, _ = sf.read(f'{sd}/input/{fn}', dtype='float64')
    s1, _ = sf.read(f'{sd}/s1/{fn}', dtype='float64')
    s2, _ = sf.read(f'{sd}/s2/{fn}', dtype='float64')
    sc = (0.04 * np.sqrt(2.0)) / np.sqrt(np.mean(m*m) + 1e-12)
    mn = m * sc
    f1_t, _ = MP.extract_clean_f0_utterance(s1 * sc)
    f2_t, _ = MP.extract_clean_f0_utterance(s2 * sc)
    segs, f_mat, p_mat, seg_id = MP2.infer_multipitch_one(mn, _W_MP, p1_thr=0.20, p2_thr=0.20)
    if len(segs) < 2: return None
    _, _, Z = stft(mn, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    env, env_w, meta = extract_seg_fp_v3(Z, segs, f_mat, seg_id)
    ov = SC.compute_overlap_matrix(meta)
    true_lbl = np.full(len(segs), -1, dtype=np.int8)
    for sid, seg in enumerate(segs):
        c1 = 0; c2 = 0
        for (t, fc, pc) in seg:
            d1 = abs(fc / f1_t[t] - 1.0) if (t < len(f1_t) and f1_t[t] > 0) else 9.0
            d2 = abs(fc / f2_t[t] - 1.0) if (t < len(f2_t) and f2_t[t] > 0) else 9.0
            if d1 < 0.05 and d1 <= d2: c1 += 1
            elif d2 < 0.05 and d2 < d1: c2 += 1
        if max(c1, c2) >= 2 and max(c1, c2) / max(c1 + c2, 1) >= 0.75:
            true_lbl[sid] = 0 if c1 >= c2 else 1
    pi, pj, feats, _ = pair_features_v3(env, env_w, meta, ov, _W_P3)
    if len(pi) == 0: return None
    keep = (true_lbl[pi] >= 0) & (true_lbl[pj] >= 0)
    if not np.any(keep): return None
    return feats[keep], (true_lbl[pi[keep]] == true_lbl[pj[keep]]).astype(np.int8)

def fit_cluster_v3(train_items, mp_model, plda_pool=None, max_spks=450, max_aff_utts=550, seed=0):
    t0 = time.time()
    p3 = fit_three_plda(plda_pool if plda_pool is not None else train_items, max_spks=max_spks, seed=seed)
    rng = np.random.default_rng(seed)
    order = np.arange(len(train_items))
    if len(order) > max_aff_utts:
        order = np.sort(rng.choice(len(train_items), max_aff_utts, replace=False))
    with ProcessPoolExecutor(max_workers=4, initializer=_init_aff_v3, initargs=(mp_model, p3)) as ex:
        res = list(ex.map(_aff_w_v3, [(train_items[i][0], train_items[i][1][0]) for i in order], chunksize=8))
    Xs = [x[0] for x in res if x is not None]
    Ys = [x[1] for x in res if x is not None]
    X = np.vstack(Xs); y = np.concatenate(Ys)
    if len(X) > 280000:
        sel = rng.choice(len(X), 280000, replace=False)
        X = X[sel]; y = y[sel]
    et_aff = ExtraTreesClassifier(n_estimators=100, max_depth=22, min_samples_leaf=6, max_features=0.5, n_jobs=4, random_state=seed).fit(X, y)
    print(f"Fitted cluster_v3 (X={X.shape}) in {time.time()-t0:.1f}s")
    return {'plda3': p3, 'et_aff': et_aff}

if __name__ == '__main__':
    sys.path.insert(0, '/work')
    import eval_utils
    tr_rows = eval_utils.load_split_rows('/data/train')
    dev_rows = eval_utils.load_split_rows('/data/dev')
    dev_f0 = eval_utils.estimate_speaker_f0_table('/data/dev', dev_rows, '/work/_dev_spk_f0.json')
    idx100 = eval_utils.get_dev_subset_indices(3000, 100, seed=42)
    with open('/work/_mp_v2_pilot.pkl', 'rb') as f: mp_model = pickle.load(f)

    tr_items = [('/data/train', r) for r in tr_rows]
    # OOF w.r.t. mp_model (trained on [0:1000] approx)
    cm3 = fit_cluster_v3(tr_items[1000:1550], mp_model, plda_pool=tr_items, max_spks=251, max_aff_utts=500, seed=0)
    with open('/work/_cm_v3_pilot.pkl', 'wb') as f:
        pickle.dump(cm3, f)

    accs = {'MF': [], 'FF': [], 'MM': []}
    accs_no_em = {'MF': [], 'FF': [], 'MM': []}
    # Compare v3 (3-PLDA + CC-flip + Pooled EM) vs old v2 directly on identical segments!
    with open('/work/_cm_v2_pilot.pkl', 'rb') as f: cm2 = pickle.load(f)
    t0 = time.time()
    for i in idx100:
        r = dev_rows[i]; fn = r[0]
        g1 = 'M' if dev_f0.get(r[1].split('-')[0], 160) < 160 else 'F'
        g2 = 'M' if dev_f0.get(r[2].split('-')[0], 160) < 160 else 'F'
        pt = 'MM' if (g1=='M' and g2=='M') else ('FF' if (g1=='F' and g2=='F') else 'MF')
        m, _ = sf.read(f'/data/dev/input/{fn}', dtype='float64')
        s1, _ = sf.read(f'/data/dev/s1/{fn}', dtype='float64')
        s2, _ = sf.read(f'/data/dev/s2/{fn}', dtype='float64')
        f1_t, _ = MP.extract_clean_f0_utterance(s1)
        f2_t, _ = MP.extract_clean_f0_utterance(s2)
        segs, f_mat, p_mat, seg_id = MP2.infer_multipitch_one(m, mp_model, p1_thr=0.20, p2_thr=0.20)
        _, _, Z = stft(m, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
        _, fo3, _ = assign_segments_v3(Z, segs, f_mat, seg_id, cm3)
        _, fo2, _ = SC.assign_segments_to_speakers(Z, segs, f_mat, seg_id, cm2)
        for fo, store in ((fo2, accs_no_em), (fo3, accs)):
            n_fr = min(len(f1_t), len(fo))
            ha = 0; hb = 0; tp = 0
            for t in range(n_fr):
                for slot in range(2):
                    fp = fo[t, slot]
                    if fp <= 0: continue
                    m1 = (f1_t[t] > 0 and abs(fp / f1_t[t] - 1.0) < 0.05)
                    m2 = (f2_t[t] > 0 and abs(fp / f2_t[t] - 1.0) < 0.05)
                    if m1 or m2: tp += 1
                    if (slot == 0 and m1) or (slot == 1 and m2): ha += 1
                    if (slot == 0 and m2) or (slot == 1 and m1): hb += 1
            if tp > 0: store[pt].append(max(ha, hb) / tp)
    print(f"Compared v2 vs v3 clustering on dev100 in {time.time()-t0:.1f}s:")
    for pt in ['MF', 'FF', 'MM']:
        print(f"  {pt}({len(accs[pt]):2d}): v2={np.mean(accs_no_em[pt]):.3f} -> v3={np.mean(accs[pt]):.3f} (med {np.median(accs[pt]):.3f})")
    print(f"  ALL(100): v2={np.mean(accs_no_em['MF']+accs_no_em['FF']+accs_no_em['MM']):.3f} -> v3={np.mean(accs['MF']+accs['FF']+accs['MM']):.3f}")
