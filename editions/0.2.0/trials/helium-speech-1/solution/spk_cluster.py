import os, sys, time, pickle, warnings
import numpy as np
import numba
import soundfile as sf
from scipy.signal import stft
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multipitch as MP
import multipitch_v2 as MP2

SR = 8000; N_FFT = 512; HOP = 128; N_BINS = 257; BIN_HZ = SR / N_FFT
WIN_ANA = np.sqrt(np.hanning(N_FFT + 1)[:-1])

# 16 log-spaced Mel bands covering 70..3900 Hz for clean harmonic-comb vocal tract fingerprint!
N_EB = 16
def _make_mel_edges():
    h2m = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    m2h = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(h2m(70.0), h2m(3900.0), N_EB + 1)
    return m2h(mels)
EB_EDGES = _make_mel_edges()

def extract_segment_fingerprints(Z_mix, segs, f_mat, seg_id):
    """
    For each voiced segment u, sample ONLY resolved non-colliding harmonic peaks k*f0_u(t)
    from STFT Z_mix (or separated spectrogram!), aggregate into a clean 16-band mean-normalized
    vocal tract envelope + observation weights + pitch/tilt/H1-H2 stats!
    """
    P = (np.abs(Z_mix).T ** 2)  # (T, 257)
    T = P.shape[0]
    n_seg = len(segs)
    env = np.zeros((n_seg, N_EB), dtype=np.float64)
    env_w = np.zeros((n_seg, N_EB), dtype=np.float64)
    meta = []  # dict per seg
    # Fast band lookup for frequency fk
    for sid, seg in enumerate(segs):
        b_sum = np.zeros(N_EB, dtype=np.float64)
        b_wt = np.zeros(N_EB, dtype=np.float64)
        f0s = []; ts = []; ps = []
        tilt_num = 0.0; tilt_den = 0.0; tilt_x = []; tilt_y = []
        h1h2_vals = []
        tot_clean = 0.0; tot_h = 0.0
        for (t, fc, pc) in seg:
            if t < 0 or t >= T or fc <= 0: continue
            ts.append(t); f0s.append(fc); ps.append(pc)
            # Find interfering pitch on same frame (if any)
            f_other = 0.0
            for slot in range(2):
                if seg_id[t, slot] >= 0 and seg_id[t, slot] != sid:
                    f_other = f_mat[t, slot]
                    break
            # Sample harmonics k=1..24
            h1_p = -1.0; h2_p = -1.0
            for k in range(1, 25):
                fk = k * fc
                if fk >= 3900.0: break
                tot_h += 1.0
                # Check distance to nearest harmonic of interfering speaker
                cw = 1.0
                if f_other > 0.0:
                    l = max(1, int(np.round(fk / f_other)))
                    dbin = abs(fk - l * f_other) / BIN_HZ
                    if dbin < 1.1: cw = 0.0
                    elif dbin < 1.9: cw = 0.35
                if cw <= 0.0: continue
                bi = int(np.round(fk / BIN_HZ))
                if bi < 1 or bi >= N_BINS - 1: continue
                # Sum local +-1 bin harmonic power (Hann lobe energy)
                pk = P[t, bi] + 0.5 * (P[t, bi - 1] + P[t, bi + 1])
                lp = np.log(pk + 1e-12)
                if k == 1: h1_p = lp
                elif k == 2: h2_p = lp
                tot_clean += cw
                # Map fk to Mel band
                bd = int(np.searchsorted(EB_EDGES, fk)) - 1
                if 0 <= bd < N_EB:
                    b_sum[bd] += cw * pc * lp
                    b_wt[bd] += cw * pc
                if k <= 12:
                    tilt_x.append(np.log2(fk / 500.0))
                    tilt_y.append(lp)
            if h1_p > -25.0 and h2_p > -25.0:
                h1h2_vals.append(h1_p - h2_p)

        # Normalize envelope mean to 0 over observed bands (gain-invariant timbre!)
        obs = b_wt > 1e-6
        if np.any(obs):
            e_vec = np.zeros(N_EB, dtype=np.float64)
            e_vec[obs] = b_sum[obs] / b_wt[obs]
            mu_e = np.sum(e_vec[obs] * b_wt[obs]) / np.sum(b_wt[obs])
            e_vec[obs] -= mu_e
            # Mild shrink missing bands to 0 (global average)
            env[sid] = e_vec
            env_w[sid] = b_wt
        # Linear slope (spectral tilt)
        tilt = 0.0
        if len(tilt_x) >= 4:
            tx = np.array(tilt_x); ty = np.array(tilt_y)
            tx -= tx.mean(); ty -= ty.mean()
            denom = np.sum(tx * tx)
            if denom > 1e-6:
                tilt = float(np.sum(tx * ty) / denom)
        f0_arr = np.array(f0s) if f0s else np.array([150.0])
        t_arr = np.array(ts) if ts else np.array([0])
        lf = np.log2(f0_arr)
        # Slope at start and end for pitch extrapolation across pauses!
        st_f = float(lf[0]); en_f = float(lf[-1])
        st_sl = float(lf[min(2, len(lf)-1)] - lf[0]) / max(min(2, len(lf)-1), 1)
        en_sl = float(lf[-1] - lf[max(0, len(lf)-3)]) / max(min(2, len(lf)-1), 1)
        meta.append({
            't0': int(t_arr[0]), 't1': int(t_arr[-1]),
            'dur': len(ts),
            'lf_mean': float(lf.mean()),
            'lf_std': float(lf.std()),
            'lf_start': st_f, 'lf_end': en_f,
            'sl_start': float(np.clip(st_sl, -0.05, 0.05)),
            'sl_end': float(np.clip(en_sl, -0.05, 0.05)),
            'tilt': tilt,
            'h1h2': float(np.mean(h1h2_vals)) if h1h2_vals else 0.0,
            'clean_frac': tot_clean / max(tot_h, 1.0),
            'mean_p': float(np.mean(ps)) if ps else 0.0,
            't_set': set(ts),
        })
    return env, env_w, meta

def compute_overlap_matrix(meta):
    n = len(meta)
    ov = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        ti = meta[i]['t_set']
        t0i, t1i = meta[i]['t0'], meta[i]['t1']
        for j in range(i + 1, n):
            if meta[j]['t0'] > t1i or meta[j]['t1'] < t0i:
                continue
            c = len(ti & meta[j]['t_set'])
            if c > 0:
                ov[i, j] = c
                ov[j, i] = c
    return ov

# Train clean-speaker LDA timbre subspace directly on /data/train ids.csv!
# Uses single-speaker clean voiced frames sampled into 150ms chunks -> 16-band env + tilt + h1h2!
def fit_speaker_lda_and_plda(train_rows, max_spks=300, seed=0):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    spk_paths = {}
    for split_dir, row in train_rows:
        for col, sub in ((1, 's1'), (2, 's2')):
            sp = split_dir + ':' + row[col].split('-')[0]
            spk_paths.setdefault(sp, []).append(f'{split_dir}/{sub}/{row[0]}')
    spks = sorted(spk_paths.keys())
    if len(spks) > max_spks:
        spks = [spks[i] for i in np.sort(rng.choice(len(spks), max_spks, replace=False))]

    # Extract 100-300 ms harmonic-sampled clean chunks per speaker
    X_list = []; y_list = []
    # Also compute within/between stats separately for M-only and F-only? Shared LDA across all speakers is awesome!
    for si, sp in enumerate(spks):
        paths = spk_paths[sp]
        order = np.arange(len(paths)); rng.shuffle(order)
        n_chunks = 0
        for oi in order[:4]:
            x, _ = sf.read(paths[oi], dtype='float64')
            if len(x) < 2048: continue
            r = np.sqrt(np.mean(x * x) + 1e-12)
            xn = x * (0.04 / r)
            _, _, Z = stft(xn, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
            f0, _ = MP.extract_clean_f0_utterance(xn)
            # Chunk consecutive voiced runs of length 8 frames (~128ms)
            run = []
            segs = []
            for t in range(len(f0)):
                if f0[t] > 0:
                    run.append((t, float(f0[t]), 1.0))
                    if len(run) >= 8:
                        segs.append(run); run = []
                else:
                    if len(run) >= 5:
                        segs.append(run)
                    run = []
            if not segs: continue
            seg_id = np.full((len(f0), 2), -1, dtype=np.int32)
            f_mat = np.zeros((len(f0), 2))
            env, env_w, meta = extract_segment_fingerprints(Z, segs, f_mat, seg_id)
            for k in range(len(segs)):
                vec = np.concatenate([env[k], [meta[k]['tilt'], 0.1 * meta[k]['h1h2'], 2.0 * meta[k]['lf_mean']]])
                X_list.append(vec); y_list.append(si)
                n_chunks += 1
            if n_chunks >= 45:
                break
    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)
    # Fit TWO closed-form LDAs:
    # 1) Full timbre+pitch LDA (19 dims)
    # 2) Timbre-ONLY LDA (18 dims, NO f0! Crucial for same-pitch MM/FF crossings!!)
    lda_tim = LinearDiscriminantAnalysis(n_components=min(14, len(spks) - 1), solver='eigen', shrinkage='auto')
    lda_tim.fit(X[:, :18], y)
    # Compute speaker centroids & within-speaker covariance for closed-form Gaussian PLDA scoring!
    Z_t = lda_tim.transform(X[:, :18])
    # Whiten within-class covariance & compute between-class diagonal variance psi in eigenbasis!
    # Actually LDA(eigen) already diagonalizes S_w^{-1} S_b! Still compute exact W_cov and B_cov:
    uniq = np.unique(y)
    d = Z_t.shape[1]
    sp_means = np.array([Z_t[y == c].mean(0) for c in uniq])
    Sw = np.cov((Z_t - sp_means[np.searchsorted(uniq, y)]).T) + 1e-3 * np.eye(d)
    Sb = np.cov(sp_means.T) + 1e-4 * np.eye(d)
    # Exact closed-form two-covariance Gaussian PLDA LLR matrix!
    # For same speaker: (z1, z2) ~ N(0, [[Sb+Sw, Sb], [Sb, Sb+Sw]])
    # For diff speaker: (z1, z2) ~ N(0, [[Sb+Sw, 0], [0, Sb+Sw]])
    # Diagonalize simultaneously via generalized eigenproblem Sb v = psi Sw v!
    vals, vecs = np.linalg.eigh(np.linalg.solve(Sw, Sb))
    # Ensure orthonormal in Sw
    # Actually use Cholesky of Sw for exact symmetric generalized eigenproblem:
    L = np.linalg.cholesky(Sw)
    Linv = np.linalg.inv(L)
    S_sym = Linv @ Sb @ Linv.T
    psi, U = np.linalg.eigh(S_sym)
    psi = np.maximum(psi, 1e-4)
    P_proj = U.T @ Linv  # transforms z -> u where Sw = I, Sb = diag(psi)!
    print(f"Fitted speaker timbre LDA+PLDA: spks={len(uniq)}, chunks={len(X)}, d={d}, top_psi={np.round(psi[::-1][:5], 2)}, elapsed={time.time()-t0:.1f}s")
    return {'lda_tim': lda_tim, 'P_proj': P_proj, 'psi': psi, 'mean_tim': X[:, :18].mean(0)}

def plda_llr_pair(u1, u2, psi):
    # Exact closed-form LLR in diagonalized space where Sw=I, Sb=diag(psi)!
    # log N(u1,u2 | same) - log N(u1,u2 | diff)
    # Derived cleanly: for each dim k, var_same = psi+1, cov_same = psi -> rho = psi/(psi+1)
    # Term = 0.5 * sum [ -log(1 - rho^2) - ( (u1^2+u2^2)*rho^2 - 2*rho*u1*u2 ) / ((psi+1)*(1-rho^2)) ]
    rho = psi / (psi + 1.0)
    omr2 = 1.0 - rho * rho
    s_var = (psi + 1.0) * omr2
    c_const = -0.5 * np.log(omr2)
    num = (u1 * u1 + u2 * u2) * (rho * rho) - 2.0 * rho * u1 * u2
    return float(np.sum(c_const - 0.5 * num / s_var))

def pair_features_all(env, env_w, meta, ov, plda_model):
    n = len(meta)
    # Project all segment timbres through timbre LDA+PLDA!
    X_tim = np.hstack([env, np.array([[m['tilt'], 0.1 * m['h1h2']] for m in meta])])
    U = plda_model['lda_tim'].transform(X_tim) @ plda_model['P_proj'].T  # (n, d)
    psi = plda_model['psi']
    U_norm = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-8)

    # Utterance-level pitch stats for relative pitch normalization (makes MF, FF, MM scale-invariant!)
    lf_all = np.array([m['lf_mean'] for m in meta])
    w_all = np.array([m['dur'] for m in meta], dtype=np.float64)
    if len(lf_all) > 1:
        utt_lf_std = max(float(np.std(lf_all)), 0.04)  # >= ~0.5 st
        utt_lf_rng = max(float(np.percentile(lf_all, 90) - np.percentile(lf_all, 10)), 0.08)
    else:
        utt_lf_std = 0.15; utt_lf_rng = 0.30
    # Also compute whether any simultaneous pairs exist and median |Δlf0| of overlapping pairs!
    ov_dlf = []
    for i in range(n):
        for j in range(i + 1, n):
            if ov[i, j] > 0:
                ov_dlf.append(abs(meta[i]['lf_mean'] - meta[j]['lf_mean']))
    med_ov_dlf = float(np.median(ov_dlf)) if ov_dlf else utt_lf_rng

    # Compute pair feature matrix for i < j
    pairs_i, pairs_j, feats = [], [], []
    for i in range(n):
        mi = meta[i]
        for j in range(i + 1, n):
            if ov[i, j] > 0:
                continue  # overlapping segments are HARD cannot-link!
            mj = meta[j]
            pairs_i.append(i); pairs_j.append(j)
            # Clean shared-band envelope similarity
            sw = np.minimum(env_w[i], env_w[j])
            ssum = np.sum(sw)
            if ssum > 1e-6:
                diff = env[i] - env[j]
                l1 = float(np.sum(sw * np.abs(diff)) / ssum)
                l2 = float(np.sqrt(np.sum(sw * diff * diff) / ssum))
                ni = np.sqrt(np.sum(sw * env[i] * env[i])) + 1e-8
                nj = np.sqrt(np.sum(sw * env[j] * env[j])) + 1e-8
                cos_e = float(np.sum(sw * env[i] * env[j]) / (ni * nj))
            else:
                l1 = 2.0; l2 = 2.5; cos_e = 0.0
            plr = plda_llr_pair(U[i], U[j], psi)
            cos_u = float(np.dot(U_norm[i], U_norm[j]))
            dlf = abs(mi['lf_mean'] - mj['lf_mean'])
            # Chronological gap and pitch extrapolation error!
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
                dlf * 12.0,                  # 0: |ΔF0| semitones
                dlf / utt_lf_std,            # 1: relative to utt F0 std!
                dlf / med_ov_dlf,            # 2: relative to typical simultaneous |ΔF0|!
                med_ov_dlf * 12.0,           # 3: utt separation indicator (MF vs FF/MM!)
                min(mi['lf_mean'], mj['lf_mean']),  # 4: low F0
                max(mi['lf_mean'], mj['lf_mean']),  # 5: high F0
                plr,                         # 6: timbre PLDA LLR!
                cos_u,                       # 7: timbre LDA cosine!
                l1, l2, cos_e,               # 8..10: clean harmonic envelope sim!
                abs(mi['tilt'] - mj['tilt']),# 11: spectral tilt diff!
                abs(mi['h1h2'] - mj['h1h2']),# 12: open quotient diff!
                np.log1p(max(0, gap)),       # 13: time gap!
                p_cont * 12.0,               # 14: extrapolated pitch gap (semitones)!
                p_end * 12.0,                # 15: endpoint pitch gap!
                min(mi['dur'], mj['dur']),   # 16: min duration
                min(mi['clean_frac'], mj['clean_frac']),  # 17: min clean harmonic frac
            ])
    return np.array(pairs_i, dtype=np.int32), np.array(pairs_j, dtype=np.int32), np.array(feats, dtype=np.float32)

# Global signed 2-partition solver with HARD cannot-link constraints (overlap penalty!)
def solve_2partition(n, W_mat, ov_mat, node_w=None):
    """
    Maximize sum_{i<j} W_mat[i,j] * y_i * y_j  with y_i in {-1, +1}
    Strongly penalizing y_i == y_j whenever ov_mat[i,j] > 0!
    Uses Fiedler vector init + 20 random restarts + Kernighan-Lin 1-flip local search!
    """
    if n <= 1:
        return np.ones(n, dtype=np.int8)
    # Build effective signed affinity matrix with strong negative weight on overlaps!
    A = W_mat.copy()
    for i in range(n):
        for j in range(i + 1, n):
            if ov_mat[i, j] > 0:
                pen = -25.0 * min(ov_mat[i, j], 6)
                A[i, j] = pen
                A[j, i] = pen
    np.fill_diagonal(A, 0.0)

    def obj(y):
        return 0.5 * float(y @ (A @ y))

    def local_opt(y):
        y = y.copy()
        Ay = A @ y
        for _ in range(50):
            # Delta objective if flipping y[i] -> -y[i] is -2 * y[i] * Ay[i]
            gains = -2.0 * y * Ay
            best_i = int(np.argmax(gains))
            if gains[best_i] <= 1e-7:
                break
            old_yi = y[best_i]
            y[best_i] = -old_yi
            Ay += (-2.0 * old_yi) * A[:, best_i]
        return y

    # Init 0: Signed Laplacian Fiedler vector: D_abs - A (smallest nontrivial, or largest eig of A!)
    evals, evecs = np.linalg.eigh(A)
    y_spec = np.where(evecs[:, -1] >= 0, 1.0, -1.0)
    best_y = local_opt(y_spec)
    best_sc = obj(best_y)

    # Init 1: Also try 2nd largest eigenvector (in case graph has small negative bias)
    if n >= 2:
        y_s2 = np.where(evecs[:, -2] >= 0, 1.0, -1.0)
        y_s2 = local_opt(y_s2)
        sc = obj(y_s2)
        if sc > best_sc:
            best_sc = sc; best_y = y_s2

    # Init 2: Multi-start random greedy (seeded deterministically!)
    rng = np.random.default_rng(0)
    for _ in range(20):
        yr = rng.choice([-1.0, 1.0], size=n)
        yr = local_opt(yr)
        sc = obj(yr)
        if sc > best_sc:
            best_sc = sc; best_y = yr

    # Canonical orientation: speaker +1 has LOWER weighted-mean log F0!
    return best_y.astype(np.int8)

def assign_segments_to_speakers(Z_mix, segs, f_mat, seg_id, cluster_model, canon_by_f0=True):
    n = len(segs)
    if n == 0:
        return np.zeros(0, dtype=np.int8), np.zeros((len(f_mat), 2)), np.zeros((len(f_mat), 2))
    env, env_w, meta = extract_segment_fingerprints(Z_mix, segs, f_mat, seg_id)
    if n == 1:
        y = np.ones(1, dtype=np.int8)
    else:
        ov = compute_overlap_matrix(meta)
        pi, pj, feats = pair_features_all(env, env_w, meta, ov, cluster_model['plda'])
        W_mat = np.zeros((n, n), dtype=np.float64)
        if len(pi) > 0:
            probs = np.clip(cluster_model['et_aff'].predict_proba(feats)[:, 1], 0.01, 0.99)
            logits = np.log(probs / (1.0 - probs))
            # Weight by segment duration confidence so long clean segments anchor short ones!
            for k in range(len(pi)):
                i, j = pi[k], pj[k]
                wt = np.sqrt(min(meta[i]['dur'], 15.0) * min(meta[j]['dur'], 15.0)) / 5.0
                v = float(np.clip(logits[k], -4.5, 4.5)) * wt
                W_mat[i, j] = v
                W_mat[j, i] = v
        y = solve_2partition(n, W_mat, ov)
        if canon_by_f0:
            # Make label +1 (slot 0) be lower weighted-mean log F0!
            w1 = [meta[k]['dur'] for k in range(n) if y[k] == 1]
            f1 = [meta[k]['lf_mean'] for k in range(n) if y[k] == 1]
            w2 = [meta[k]['dur'] for k in range(n) if y[k] == -1]
            f2 = [meta[k]['lf_mean'] for k in range(n) if y[k] == -1]
            if w1 and w2:
                m1 = np.average(f1, weights=w1)
                m2 = np.average(f2, weights=w2)
                if m1 > m2:
                    y = -y
    # Map back to ordered (n_fr, 2): col 0 = speaker A (+1), col 1 = speaker B (-1)
    n_fr = len(f_mat)
    f_ord = np.zeros((n_fr, 2), dtype=np.float64)
    p_ord = np.zeros((n_fr, 2), dtype=np.float64)
    for sid, seg in enumerate(segs):
        col = 0 if y[sid] == 1 else 1
        for (t, fc, pc) in seg:
            if 0 <= t < n_fr:
                if pc > p_ord[t, col]:
                    f_ord[t, col] = fc
                    p_ord[t, col] = pc
    return y, f_ord, p_ord

def _aff_worker(args):
    split_dir, fn, mp_model, plda_model = args
    m, _ = sf.read(f'{split_dir}/input/{fn}', dtype='float64')
    s1, _ = sf.read(f'{split_dir}/s1/{fn}', dtype='float64')
    s2, _ = sf.read(f'{split_dir}/s2/{fn}', dtype='float64')
    sc = (0.04 * np.sqrt(2.0)) / np.sqrt(np.mean(m*m) + 1e-12)
    mn = m * sc
    f1_t, _ = MP.extract_clean_f0_utterance(s1 * sc)
    f2_t, _ = MP.extract_clean_f0_utterance(s2 * sc)
    segs, f_mat, p_mat, seg_id = MP2.infer_multipitch_one(mn, mp_model, p1_thr=0.20, p2_thr=0.20)
    if len(segs) < 2:
        return None
    _, _, Z = stft(mn, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    env, env_w, meta = extract_segment_fingerprints(Z, segs, f_mat, seg_id)
    ov = compute_overlap_matrix(meta)
    # Assign true speaker label (0 or 1) to each segment via ground-truth F0 match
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
    pi, pj, feats = pair_features_all(env, env_w, meta, ov, plda_model)
    if len(pi) == 0:
        return None
    keep = (true_lbl[pi] >= 0) & (true_lbl[pj] >= 0)
    if not np.any(keep):
        return None
    ys = (true_lbl[pi[keep]] == true_lbl[pj[keep]]).astype(np.int8)
    return feats[keep], ys

def fit_cluster_model(train_items, mp_model, max_spks=300, max_aff_utts=500, seed=0):
    t0 = time.time()
    plda = fit_speaker_lda_and_plda(train_items, max_spks=max_spks, seed=seed)
    rng = np.random.default_rng(seed)
    order = np.arange(len(train_items))
    if len(order) > max_aff_utts:
        order = np.sort(rng.choice(len(train_items), max_aff_utts, replace=False))
    # Fork-friendly chunk processing
    global _G_MP, _G_PLDA
    _G_MP = mp_model; _G_PLDA = plda
    def _w(idx):
        sp, r = train_items[idx]
        return _aff_worker((sp, r[0], _G_MP, _G_PLDA))
    # Use sequential? No, ProcessPoolExecutor with fork!
    t1 = time.time()
    # Clean top-level args to avoid pickling mp_model repeatedly -> use initializer!
    with ProcessPoolExecutor(max_workers=4, initializer=_init_aff_w, initargs=(mp_model, plda)) as ex:
        res = list(ex.map(_aff_idx_w, [(train_items[i][0], train_items[i][1][0]) for i in order], chunksize=8))
    Xs, Ys = [], []
    for item in res:
        if item is not None:
            Xs.append(item[0]); Ys.append(item[1])
    X = np.vstack(Xs); y = np.concatenate(Ys)
    # Subsample to 250k pairs balanced across utts if huge
    if len(X) > 250000:
        sel = rng.choice(len(X), 250000, replace=False)
        X = X[sel]; y = y[sel]
    print(f"Extracted affinity pairs in {time.time()-t1:.1f}s: X={X.shape}, same_rate={y.mean():.3f}")
    et_aff = ExtraTreesClassifier(n_estimators=100, max_depth=20, min_samples_leaf=8, max_features=0.5, n_jobs=4, random_state=seed)
    et_aff.fit(X, y)
    print(f"Fitted et_aff in {time.time()-t0:.1f}s total")
    return {'plda': plda, 'et_aff': et_aff}

_W_MP = None; _W_PLDA = None
def _init_aff_w(mp_m, plda_m):
    global _W_MP, _W_PLDA
    mp_m['et1'].n_jobs = 1
    mp_m['et2'].n_jobs = 1
    _W_MP = mp_m; _W_PLDA = plda_m
def _aff_idx_w(args):
    return _aff_worker((args[0], args[1], _W_MP, _W_PLDA))

if __name__ == '__main__':
    sys.path.insert(0, '/work')
    import eval_utils
    tr_rows = eval_utils.load_split_rows('/data/train')
    dev_rows = eval_utils.load_split_rows('/data/dev')
    dev_f0 = eval_utils.estimate_speaker_f0_table('/data/dev', dev_rows, '/work/_dev_spk_f0.json')
    idx100 = eval_utils.get_dev_subset_indices(3000, 100, seed=42)
    with open('/work/_mp_v2_pilot.pkl', 'rb') as f:
        mp_model = pickle.load(f)

    # Fit cluster model strictly on /data/train (note: mp_model used 1000 train utts; pick 500 OTHER train utts for aff!)
    tr_items = [('/data/train', r) for r in tr_rows]
    # Note: pilot train has 2048 rows; use rows[1000:1550] for OOF affinity training!
    cm = fit_cluster_model(tr_items[1000:1600], mp_model, max_spks=251, max_aff_utts=500, seed=0)
    with open('/work/_cm_v2_pilot.pkl', 'wb') as f:
        pickle.dump(cm, f)

    # Evaluate speaker-assignment consistency accuracy on dev100 by MF / FF / MM!
    accs = {'MF': [], 'FF': [], 'MM': []}
    f0_rec_ord = {'MF': [], 'FF': [], 'MM': []}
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
        y, f_ord, p_ord = assign_segments_to_speakers(Z, segs, f_mat, seg_id, cm)
        # Measure utterance-level permutation-best frame-hit accuracy!
        n_fr = min(len(f1_t), len(f_ord))
        hit_a = 0; hit_b = 0; tot_pred_true = 0; tot_true = 0
        for t in range(n_fr):
            if f1_t[t] > 0: tot_true += 1
            if f2_t[t] > 0: tot_true += 1
            for slot in range(2):
                fp = f_ord[t, slot]
                if fp <= 0: continue
                m1 = (f1_t[t] > 0 and abs(fp / f1_t[t] - 1.0) < 0.05)
                m2 = (f2_t[t] > 0 and abs(fp / f2_t[t] - 1.0) < 0.05)
                if m1 or m2: tot_pred_true += 1
                if (slot == 0 and m1) or (slot == 1 and m2): hit_a += 1
                if (slot == 0 and m2) or (slot == 1 and m1): hit_b += 1
        best_h = max(hit_a, hit_b)
        if tot_pred_true > 0:
            accs[pt].append(best_h / tot_pred_true)
        if tot_true > 0:
            f0_rec_ord[pt].append(best_h / tot_true)
    print(f"Evaluated speaker-clustering consistency on dev100 in {time.time()-t0:.1f}s:")
    for pt in ['MF', 'FF', 'MM']:
        print(f"  {pt}({len(accs[pt]):2d}): AssignAcc(of detected TP)={np.mean(accs[pt]):.3f} (med={np.median(accs[pt]):.3f}) | End2End Ordered Recall={np.mean(f0_rec_ord[pt]):.3f}")
    all_a = accs['MF'] + accs['FF'] + accs['MM']
    all_r = f0_rec_ord['MF'] + f0_rec_ord['FF'] + f0_rec_ord['MM']
    print(f"  ALL(100): AssignAcc={np.mean(all_a):.3f} | End2End Ordered Recall={np.mean(all_r):.3f}")
