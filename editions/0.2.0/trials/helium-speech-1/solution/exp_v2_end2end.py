import os, sys, time, pickle, warnings
import numpy as np
import numba
import soundfile as sf
from scipy.signal import stft, istft
from sklearn.ensemble import ExtraTreesRegressor
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multipitch as MP
import multipitch_v2 as MP2
import spk_cluster as SC
import exp_shif_et as SH

SR = 8000; N_FFT = 512; HOP = 128; N_BINS = 257; BIN_HZ = SR / N_FFT
WIN_ANA = np.sqrt(np.hanning(N_FFT + 1)[:-1])

# Compute fast joint 2-pitch harmonic Wiener power ratio at every frame t where voiced!
# Uses exact banded Hann-lobe projection (or joint_two_pitch_ls in time domain!)
@numba.njit(cache=True)
def build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                               f_ord, p_ord, env1_fr, env2_fr, spk1_prof, spk2_prof,
                               ctx24, gmean24, t_idx, f_idx, bin_hz,
                               log_f0_min, log_f0_step, n_f0):
    """
    Symmetric-ready features for predicting M_1(t, f) given speaker 1 track (f_ord[:,0], p_ord[:,0])
    and speaker 2 track (f_ord[:,1], p_ord[:,1])!
    To enforce exact symmetry at inference, we average 0.5 * (f(1, 2) + 1 - f(2, 1))!
    """
    N = t_idx.shape[0]
    T, F = log_mag.shape

    # Precompute utterance speaker pitch medians & active energy ratios
    s1_f = 0.0; s1_w = 0.0; s2_f = 0.0; s2_w = 0.0
    for t in range(T):
        if f_ord[t, 0] > 0.0:
            s1_f += np.log2(f_ord[t, 0]) * p_ord[t, 0]; s1_w += p_ord[t, 0]
        if f_ord[t, 1] > 0.0:
            s2_f += np.log2(f_ord[t, 1]) * p_ord[t, 1]; s2_w += p_ord[t, 1]
    uf1 = 2.0 ** (s1_f / s1_w) if s1_w > 0 else 130.0
    uf2 = 2.0 ** (s2_f / s2_w) if s2_w > 0 else 210.0

    # Frame mean log mag + frame spectral distance to speaker 1 vs speaker 2 global timbre!
    f_mean = np.zeros(T, dtype=np.float32)
    dist_s1 = np.zeros(T, dtype=np.float32)
    dist_s2 = np.zeros(T, dtype=np.float32)
    for t in range(T):
        s = 0.0
        for b in range(F): s += log_mag[t, b]
        f_mean[t] = s / F
        d1 = 0.0; d2 = 0.0
        # ctx24 centered per frame for loudness-invariant timbre match!
        cm = 0.0
        for d in range(24): cm += ctx24[t, d]
        cm /= 24.0
        for d in range(24):
            v = ctx24[t, d] - cm
            a = v - spk1_prof[d]; b = v - spk2_prof[d]
            d1 += a * a; d2 += b * b
        dist_s1[t] = np.sqrt(d1 / 24.0)
        dist_s2[t] = np.sqrt(d2 / 24.0)

    # Precompute neighbor f0/prob (t-1, t+1)
    n_feat = 96
    out = np.zeros((N, n_feat), dtype=np.float32)

    for n in range(N):
        t = t_idx[n]; f = f_idx[n]
        fc = f * bin_hz
        fi = f_inst[t, f]
        if fi < 10.0: fi = fc
        lm = log_mag[t, f]
        c = 0
        # Basic bin coords & local mag (6)
        out[n, c] = fc / 4000.0; c += 1
        out[n, c] = np.log2(max(fc, 15.0) / 100.0); c += 1
        out[n, c] = lm; c += 1
        out[n, c] = lm - f_mean[t]; c += 1
        out[n, c] = (fi - fc) / bin_hz; c += 1
        out[n, c] = np.log1p(df_dt[t, f] / bin_hz); c += 1

        # Freq patch [-3..+3] (6)
        for df in (-3, -2, -1, 1, 2, 3):
            fb = min(F - 1, max(0, f + df))
            out[n, c] = log_mag[t, fb] - lm; c += 1
        # Time patch [-2,-1,+1,+2] (4)
        for dt in (-2, -1, 1, 2):
            tb = min(T - 1, max(0, t + dt))
            out[n, c] = log_mag[tb, f] - lm; c += 1
        # Diag patch (4)
        for dt in (-1, 1):
            tb = min(T - 1, max(0, t + dt))
            for df in (-1, 1):
                fb = min(F - 1, max(0, f + df))
                out[n, c] = log_mag[tb, fb] - lm; c += 1
        # Sub/super harmonics (5)
        for div_k in (2.0, 3.0, 4.0):
            fb = int(np.round((fi / div_k) / bin_hz))
            out[n, c] = (log_mag[t, fb] - lm) if (0 <= fb < F) else -5.0; c += 1
        for mul_k in (2.0, 3.0):
            fb = int(np.round((fi * mul_k) / bin_hz))
            out[n, c] = (log_mag[t, fb] - lm) if (0 <= fb < F) else -5.0; c += 1

        # Tracked speaker 1 & 2 pitch + voicing + EXACT HARMONIC DISTANCE + IF ERROR!
        a = f_ord[t, 0]; b = f_ord[t, 1]
        pa = p_ord[t, 0]; pb = p_ord[t, 1]
        if a > 0.0:
            k1 = max(1, int(np.round(fi / a)))
            d1_fi = abs(fi - k1 * a) / bin_hz
            d1_fc = abs(fc - k1 * a) / bin_hz
            h1 = np.exp(-0.5 * (d1_fi / 0.85) ** 2)
        else:
            k1 = 0; d1_fi = 6.0; d1_fc = 6.0; h1 = 0.0
        if b > 0.0:
            k2 = max(1, int(np.round(fi / b)))
            d2_fi = abs(fi - k2 * b) / bin_hz
            d2_fc = abs(fc - k2 * b) / bin_hz
            h2 = np.exp(-0.5 * (d2_fi / 0.85) ** 2)
        else:
            k2 = 0; d2_fi = 6.0; d2_fc = 6.0; h2 = 0.0

        # Harmonic soft mask prior directly from (f1, p1, f2, p2)!
        p_h1 = (pa + 0.05) * h1 if a > 0.0 else 0.05
        p_h2 = (pb + 0.05) * h2 if b > 0.0 else 0.05
        h_ratio = (p_h1 + 0.02) / (p_h1 + p_h2 + 0.04)

        # Neighbor frame voicing context (t-1, t+1) — crucial across 1-frame dropouts!
        tm1 = max(0, t - 1); tp1 = min(T - 1, t + 1)
        pa_m = p_ord[tm1, 0]; pa_p = p_ord[tp1, 0]
        pb_m = p_ord[tm1, 1]; pb_p = p_ord[tp1, 1]

        # Tracked pitch features (26)
        out[n, c] = a; c += 1
        out[n, c] = b; c += 1
        out[n, c] = pa; c += 1
        out[n, c] = pb; c += 1
        out[n, c] = pa - pb; c += 1
        out[n, c] = 1.0 if a > 0.0 else 0.0; c += 1
        out[n, c] = 1.0 if b > 0.0 else 0.0; c += 1
        out[n, c] = d1_fi; c += 1
        out[n, c] = d2_fi; c += 1
        out[n, c] = d1_fi - d2_fi; c += 1
        out[n, c] = d1_fc - d2_fc; c += 1
        out[n, c] = h1; c += 1
        out[n, c] = h2; c += 1
        out[n, c] = h_ratio; c += 1
        out[n, c] = float(min(k1, 25)); c += 1
        out[n, c] = float(min(k2, 25)); c += 1
        out[n, c] = pa_m + pa_p; c += 1
        out[n, c] = pb_m + pb_p; c += 1
        out[n, c] = (pa_m + pa_p) - (pb_m + pb_p); c += 1
        out[n, c] = np.log2(max(uf1, 65.0) / 150.0); c += 1
        out[n, c] = np.log2(max(uf2, 65.0) / 150.0); c += 1
        out[n, c] = 12.0 * np.log2(max(uf2, 65.0) / max(uf1, 65.0)); c += 1
        # Exact sub-harmonic probing best_f0 relative to uf1, uf2 AND (a, b)!
        best_s = -1e9; best_f0 = 0.0; sec_s = -1e9; best_idx = 0
        for k in range(1, 22):
            cand = fi / k
            if cand < 65.0: break
            if cand > 360.0: continue
            ii = int(np.round((np.log2(cand) - log_f0_min) / log_f0_step))
            ii = min(n_f0 - 1, max(0, ii))
            sv = sal[t, ii]
            if ii > 0 and sal[t, ii - 1] > sv: sv = sal[t, ii - 1]; ib = ii - 1
            else: ib = ii
            if ii + 1 < n_f0 and sal[t, ii + 1] > sv: sv = sal[t, ii + 1]; ib = ii + 1
            if sv > best_s:
                sec_s = best_s; best_s = sv; best_f0 = cand; best_idx = ib
            elif sv > sec_s:
                sec_s = sv
        out[n, c] = best_f0; c += 1
        out[n, c] = best_s - sec_s; c += 1
        out[n, c] = abs(12.0 * np.log2(max(best_f0, 65.0) / max(uf1, 65.0))) - abs(12.0 * np.log2(max(best_f0, 65.0) / max(uf2, 65.0))); c += 1
        out[n, c] = (abs(12.0 * np.log2(max(best_f0, 65.0) / max(a, 65.0))) if a > 0 else 12.0) - (abs(12.0 * np.log2(max(best_f0, 65.0) / max(b, 65.0))) if b > 0 else 12.0); c += 1

        # Speaker clean-envelope match at THIS frequency bin + frame! (CRUCIAL for unvoiced & overlapping harmonics!)
        # Map fc to Mel-like band in 0..23
        bd = int(24.0 * np.log1p(fc / 700.0) / np.log1p(4000.0 / 700.0))
        bd = min(23, max(0, bd))
        e1_b = env1_fr[t, bd]; e2_b = env2_fr[t, bd]
        out[n, c] = e1_b; c += 1
        out[n, c] = e2_b; c += 1
        out[n, c] = e1_b - e2_b; c += 1
        out[n, c] = dist_s1[t]; c += 1
        out[n, c] = dist_s2[t]; c += 1
        out[n, c] = dist_s1[t] - dist_s2[t]; c += 1
        # Bin amplitude vs speaker 1 and speaker 2 expected profile!
        out[n, c] = spk1_prof[bd] - spk2_prof[bd]; c += 1
        # Distance between speaker 1 and 2 harmonic frequencies at this bin's freq!
        if a > 0.0 and b > 0.0:
            out[n, c] = abs(k1 * a - k2 * b) / bin_hz
        else:
            out[n, c] = 5.0
        c += 1
        # Salience at frame's exact tracked f1 and f2
        sal1 = sal[t, min(n_f0-1, max(0, int(np.round((np.log2(a)-log_f0_min)/log_f0_step))))] if a > 0 else -1.0
        sal2 = sal[t, min(n_f0-1, max(0, int(np.round((np.log2(b)-log_f0_min)/log_f0_step))))] if b > 0 else -1.0
        out[n, c] = sal1; c += 1
        out[n, c] = sal2; c += 1
        out[n, c] = sal1 - sal2; c += 1
        # Frame-level spectral context (24 + 8 = 32 -> total 6+6+4+4+5+26+11+32 = 94, +2 = 96!)
        for d in range(24):
            out[n, c] = ctx24[t, d]; c += 1
        for g in range(8):
            ds = (ctx24[t, 3*g] - gmean24[3*g]) + (ctx24[t, 3*g+1] - gmean24[3*g+1]) + (ctx24[t, 3*g+2] - gmean24[3*g+2])
            out[n, c] = ds / 3.0; c += 1
        # 2 extras: peakness & spectral tilt contrast
        out[n, c] = lm - max(log_mag[t, max(0, f-1)], log_mag[t, min(F-1, f+1)]); c += 1
        out[n, c] = (ctx24[t, 0] + ctx24[t, 1] + ctx24[t, 2]) - (ctx24[t, 17] + ctx24[t, 18] + ctx24[t, 19]); c += 1
    return out

def compute_speaker_profiles_from_tracks(Z, f_ord, p_ord, ctx24):
    """
    Build clean mean-normalized 24-band spectral envelope profile for Speaker 1 and Speaker 2
    across the utterance using ONLY resolved non-colliding harmonics of each speaker!
    Plus per-frame smooth harmonic envelope env1_fr[t, 24], env2_fr[t, 24]!
    """
    P = np.abs(Z).T ** 2
    T, F = P.shape
    freqs = np.arange(F) * BIN_HZ
    bds = np.clip((24.0 * np.log1p(freqs / 700.0) / np.log1p(4000.0 / 700.0)).astype(np.int32), 0, 23)

    prof = np.zeros((2, 24), dtype=np.float64)
    pw = np.zeros((2, 24), dtype=np.float64)
    env_fr = np.zeros((2, T, 24), dtype=np.float64)
    env_w = np.zeros((2, T, 24), dtype=np.float64)

    for t in range(T):
        for s in range(2):
            f0 = f_ord[t, s]
            if f0 <= 0: continue
            fo = f_ord[t, 1 - s]
            p0 = p_ord[t, s]
            for k in range(1, 28):
                fk = k * f0
                if fk >= 3950.0: break
                cw = 1.0
                if fo > 0:
                    l = max(1, int(np.round(fk / fo)))
                    db = abs(fk - l * fo) / BIN_HZ
                    if db < 1.1: cw = 0.0
                    elif db < 1.9: cw = 0.3
                if cw <= 0: continue
                bi = int(np.round(fk / BIN_HZ))
                if 1 <= bi < F - 1:
                    lp = np.log(P[t, bi] + 0.5 * (P[t, bi-1] + P[t, bi+1]) + 1e-12)
                    bd = bds[bi]
                    env_fr[s, t, bd] += cw * lp
                    env_w[s, t, bd] += cw
                    prof[s, bd] += cw * p0 * lp
                    pw[s, bd] += cw * p0

    spk_p = np.zeros((2, 24), dtype=np.float32)
    for s in range(2):
        obs = pw[s] > 1e-6
        if np.any(obs):
            v = np.zeros(24)
            v[obs] = prof[s, obs] / pw[s, obs]
            v[obs] -= np.sum(v[obs] * pw[s, obs]) / np.sum(pw[s, obs])
            spk_p[s] = v.astype(np.float32)
    # Fill env_fr per frame (interpolate missing bands from speaker profile + frame mean!)
    out_env = np.zeros((2, T, 24), dtype=np.float32)
    for s in range(2):
        for t in range(T):
            obs = env_w[s, t] > 1e-6
            if np.any(obs):
                v = spk_p[s].copy().astype(np.float64)
                # Shift speaker profile by observed energy offset
                raw = env_fr[s, t, obs] / env_w[s, t, obs]
                off = np.mean(raw - v[obs])
                v = v + off
                v[obs] = raw
                out_env[s, t] = v.astype(np.float32)
            else:
                out_env[s, t] = spk_p[s] - 4.0  # quiet prior when unvoiced
    return out_env[0], out_env[1], spk_p[0], spk_p[1]

_W_MP = None; _W_CM = None
def _init_w(mp_m, cm_m):
    global _W_MP, _W_CM
    mp_m['et1'].n_jobs = 1
    mp_m['et2'].n_jobs = 1
    cm_m['et_aff'].n_jobs = 1
    _W_MP = mp_m; _W_CM = cm_m

def _extract_utt_worker(args):
    split_dir, fn, seed, is_train = args
    rng = np.random.default_rng(seed)
    m, _ = sf.read(f'{split_dir}/input/{fn}', dtype='float64')
    s1, _ = sf.read(f'{split_dir}/s1/{fn}', dtype='float64')
    s2, _ = sf.read(f'{split_dir}/s2/{fn}', dtype='float64')
    Z, sc, mag, log_mag, f_inst, df_dt, sal, usm, usp, ulo, uhi, ctx24, gm24 = SH.prep_utt(m)
    segs, f_mat, p_mat, seg_id = MP2.infer_multipitch_one(m, _W_MP, p1_thr=0.20, p2_thr=0.20)
    y_seg, f_ord, p_ord = SC.assign_segments_to_speakers(Z, segs, f_mat, seg_id, _W_CM)
    n_fr = mag.shape[0]
    if len(f_ord) < n_fr:
        f_ord = np.pad(f_ord, ((0, n_fr - len(f_ord)), (0, 0)))
        p_ord = np.pad(p_ord, ((0, n_fr - len(p_ord)), (0, 0)))
    else:
        f_ord = f_ord[:n_fr]; p_ord = p_ord[:n_fr]
    e1_fr, e2_fr, sp1, sp2 = compute_speaker_profiles_from_tracks(Z, f_ord, p_ord, ctx24)

    if not is_train:
        ti, fi = np.where(mag >= mag.max() * 0.003)
        ft12 = build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                                          f_ord, p_ord, e1_fr, e2_fr, sp1, sp2,
                                          ctx24, gm24, ti, fi, BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)
        ft21 = build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                                          f_ord[:, ::-1].copy(), p_ord[:, ::-1].copy(), e2_fr, e1_fr, sp2, sp1,
                                          ctx24, gm24, ti, fi, BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)
        return fn, n_fr, ti, fi, ft12, ft21, sc

    # Training: align (f_ord[:,0], f_ord[:,1]) to ground truth (s1, s2) using utterance-level optimal permutation!
    f1_t, _ = MP.extract_clean_f0_utterance(s1 * sc)
    f2_t, _ = MP.extract_clean_f0_utterance(s2 * sc)
    nf_m = min(len(f1_t), n_fr)
    ha = 0; hb = 0
    for t in range(nf_m):
        for slot in range(2):
            fp = f_ord[t, slot]
            if fp <= 0: continue
            m1 = (f1_t[t] > 0 and abs(fp / f1_t[t] - 1.0) < 0.05)
            m2 = (f2_t[t] > 0 and abs(fp / f2_t[t] - 1.0) < 0.05)
            if (slot == 0 and m1) or (slot == 1 and m2): ha += 1
            if (slot == 0 and m2) or (slot == 1 and m1): hb += 1
    if hb > ha:
        s_a, s_b = s2, s1
    else:
        s_a, s_b = s1, s2
    _, _, Za = stft(s_a * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    _, _, Zb = stft(s_b * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    Pa = np.abs(Za).T ** 2; Pb = np.abs(Zb).T ** 2
    prob = (mag + 1e-6).ravel(); prob /= prob.sum()
    fi_flat = rng.choice(prob.size, size=320, replace=False, p=prob)
    ti, fi = fi_flat // N_BINS, fi_flat % N_BINS
    ft12 = build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                                      f_ord, p_ord, e1_fr, e2_fr, sp1, sp2,
                                      ctx24, gm24, ti, fi, BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)
    yw = (Pa[ti, fi] / (Pa[ti, fi] + Pb[ti, fi] + 1e-12)).astype(np.float32)
    wt = (mag[ti, fi]).astype(np.float32)
    # Also symmetrize training by randomly swapping (1,2) on half or including flipped copy of 160 bins!
    # Adding exact flipped copy makes trees 100% unbiased between slot 0 and slot 1!
    ft21 = build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                                      f_ord[:, ::-1].copy(), p_ord[:, ::-1].copy(), e2_fr, e1_fr, sp2, sp1,
                                      ctx24, gm24, ti[:160], fi[:160], BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)
    return np.vstack([ft12, ft21]), np.concatenate([yw, 1.0 - yw[:160]]), np.concatenate([wt, wt[:160]])

def main():
    t0 = time.time()
    tr_rows = eval_utils.load_split_rows('/data/train')
    dev_rows = eval_utils.load_split_rows('/data/dev')
    dev_f0 = eval_utils.estimate_speaker_f0_table('/data/dev', dev_rows, '/work/_dev_spk_f0.json')
    idx100 = eval_utils.get_dev_subset_indices(3000, 100, seed=42)

    with open('/work/_mp_v2_pilot.pkl', 'rb') as f: mp_model = pickle.load(f)
    with open('/work/_cm_v2_pilot.pkl', 'rb') as f: cm_model = pickle.load(f)

    # Warm up numba
    dum = SH.prep_utt(np.random.default_rng(0).normal(0, 0.04, 16000))
    _ = build_tracked_bin_features(dum[3], dum[2], dum[4], dum[5], dum[6], dum[7], dum[8],
                                   np.zeros((len(dum[2]), 2)), np.zeros((len(dum[2]), 2)),
                                   np.zeros((len(dum[2]), 24), np.float32), np.zeros((len(dum[2]), 24), np.float32),
                                   np.zeros(24, np.float32), np.zeros(24, np.float32),
                                   dum[11], dum[12], np.array([1]), np.array([5]), BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)

    # Use OOF train split: rows[1600:2048] (448 utts completely unseen by mp_model & cm_model!)
    # Plus 352 from [1000:1600] -> 800 total (still unseen by mp_model!).
    tr_sel = tr_rows[1450:2048]  # 848 utts unseen by mp_model!
    print(f"Extracting SH-IF-ET v2 training data on {len(tr_sel)} OOF train mixtures...")
    tasks = [('/data/train', r[0], k, True) for k, r in enumerate(tr_sel)]
    with ProcessPoolExecutor(max_workers=4, initializer=_init_w, initargs=(mp_model, cm_model)) as ex:
        res = list(ex.map(_extract_utt_worker, tasks, chunksize=8))
    X_tr = np.vstack([x[0] for x in res])
    y_tr = np.concatenate([x[1] for x in res])
    w_tr = np.concatenate([x[2] for x in res])
    w_tr /= w_tr.mean()
    print(f"Built X_tr={X_tr.shape} in {time.time()-t0:.1f}s")

    t1 = time.time()
    et = ExtraTreesRegressor(n_estimators=80, max_depth=26, min_samples_leaf=4, max_features=0.35, n_jobs=4, random_state=0)
    et.fit(X_tr, y_tr, sample_weight=w_tr)
    print(f"Fitted unified symmetric SH-IF-ET v2 in {time.time()-t1:.1f}s")

    # Save trained model
    with open('/work/_shif_v2_pilot.pkl', 'wb') as f:
        pickle.dump(et, f)

    # Evaluate on dev100!
    t2 = time.time()
    dev_tasks = [('/data/dev', dev_rows[i][0], 10000 + int(i), False) for i in idx100]
    with ProcessPoolExecutor(max_workers=4, initializer=_init_w, initargs=(mp_model, cm_model)) as ex:
        dev_feats = list(ex.map(_extract_utt_worker, dev_tasks, chunksize=4))
    t_feat = time.time() - t2

    res_g = {g: {'MF':[], 'FF':[], 'MM':[]} for g in (1.0, 1.3, 1.6, 2.0, 2.5)}
    forac_g = {'MF':[], 'FF':[], 'MM':[]}
    t3 = time.time()
    for i, item in zip(idx100, dev_feats):
        fn, n_fr, ti, fi, ft12, ft21, sc = item
        r = dev_rows[i]
        g1 = 'M' if dev_f0.get(r[1].split('-')[0], 160) < 160 else 'F'
        g2 = 'M' if dev_f0.get(r[2].split('-')[0], 160) < 160 else 'F'
        pt = 'MM' if (g1=='M' and g2=='M') else ('FF' if (g1=='F' and g2=='F') else 'MF')
        m, _ = sf.read(f'/data/dev/input/{fn}', dtype='float64')
        s1, _ = sf.read(f'/data/dev/s1/{fn}', dtype='float64')
        s2, _ = sf.read(f'/data/dev/s2/{fn}', dtype='float64')
        T = len(m)
        _, _, Z = stft(m * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
        # Strictly symmetric prediction!
        p12 = et.predict(ft12)
        p21 = et.predict(ft21)
        pw = np.clip(0.5 * (p12 + (1.0 - p21)), 0.0, 1.0)
        Mb = np.full((n_fr, N_BINS), 0.5, dtype=np.float64)
        Mb[ti, fi] = pw
        for gam in (1.0, 1.3, 1.6, 2.0, 2.5):
            mc = np.clip(Mb, 1e-5, 1.0 - 1e-5)
            mg = (mc ** gam) / (mc ** gam + (1.0 - mc) ** gam) if gam > 1 else mc
            M = mg.T
            _, y1 = istft(M * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
            _, y2 = istft((1.0 - M) * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
            y1, y2 = y1[:T] / sc, y2[:T] / sc
            res_g[gam][pt].append(eval_utils.si_sdri_pair(s1, s2, m, y1, y2)[0])
            if gam == 1.6:
                forac_g[pt].append(eval_utils.frame_oracle_si_sdri(s1, s2, m, y1, y2))

    print(f"dev100 feat_time={t_feat:.1f}s (4c), pred+istft={time.time()-t3:.1f}s (proj 3000 on 4c ~ {(t_feat + (time.time()-t3)*0.4)*30:.0f}s)")
    print("\n[UNIFIED REAL END-TO-END SH-IF-ET v2 (MP2 + PLDA/ET-Cluster + Symmetric 257-bin!)]")
    for gam in (1.0, 1.3, 1.6, 2.0, 2.5):
        d = res_g[gam]; all_s = d['MF'] + d['FF'] + d['MM']
        print(f"  gam={gam:.1f}: ALL={np.mean(all_s):+.3f} | MF={np.mean(d['MF']):+.3f} | FF={np.mean(d['FF']):+.3f} | MM={np.mean(d['MM']):+.3f}")
    fo_all = forac_g['MF'] + forac_g['FF'] + forac_g['MM']
    print(f"  frame_oracle@gam1.6: ALL={np.mean(fo_all):.3f} | MF={np.mean(forac_g['MF']):.3f} | FF={np.mean(forac_g['FF']):.3f} | MM={np.mean(forac_g['MM']):.3f}")

if __name__ == '__main__':
    main()
