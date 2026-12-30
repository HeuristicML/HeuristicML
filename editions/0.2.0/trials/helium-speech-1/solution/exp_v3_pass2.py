import os, sys, time, pickle, warnings
import numpy as np
import numba
import soundfile as sf
from scipy.signal import stft, istft
from sklearn.ensemble import ExtraTreesRegressor
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import multipitch as MP
import multipitch_v2 as MP2
import spk_cluster as SC
import spk_cluster_v3 as SC3
import exp_shif_et as SH
import exp_v2_end2end as E2

SR = 8000; N_FFT = 512; HOP = 128; N_BINS = 257; BIN_HZ = SR / N_FFT
WIN_ANA = np.sqrt(np.hanning(N_FFT + 1)[:-1])

@numba.njit(cache=True)
def build_pass2_features(log_mag, mag, f_inst, df_dt, M1,
                         f1_p1, p1_p1, f1_r, v1_r, f2_r, v2_r,
                         ctx24, spk1_env, spk2_env, fe1_fr, fe2_fr, utt_snr,
                         t_idx, f_idx, bin_hz):
    T, F = log_mag.shape
    N = t_idx.shape[0]

    # Precompute frame-level M1 mean & harmonic-comb mean M1 along f1_r, f2_r!
    fr_m1 = np.zeros(T, dtype=np.float32)
    fr_m1_ew = np.zeros(T, dtype=np.float32)
    hcomb_m1_a = np.full(T, 0.5, dtype=np.float32)
    hcomb_m1_b = np.full(T, 0.5, dtype=np.float32)
    dist1 = np.zeros(T, dtype=np.float32)
    dist2 = np.zeros(T, dtype=np.float32)
    for t in range(T):
        sm = 0.0; sew = 0.0; ew_s = 0.0
        for b in range(F):
            p = mag[t, b] * mag[t, b]
            sm += M1[t, b]
            sew += M1[t, b] * p
            ew_s += p
        fr_m1[t] = sm / F
        fr_m1_ew[t] = sew / (ew_s + 1e-12)
        fa = f1_r[t]; fb = f2_r[t]
        if fa > 0.0:
            hs = 0.0; hw = 0.0
            for k in range(1, 18):
                fk = k * fa
                if fk >= 3900.0: break
                bi = int(np.round(fk / bin_hz))
                if 1 <= bi < F - 1:
                    w = mag[t, bi] + 1e-6
                    hs += M1[t, bi] * w; hw += w
            if hw > 0.0: hcomb_m1_a[t] = hs / hw
        if fb > 0.0:
            hs = 0.0; hw = 0.0
            for k in range(1, 18):
                fk = k * fb
                if fk >= 3900.0: break
                bi = int(np.round(fk / bin_hz))
                if 1 <= bi < F - 1:
                    w = mag[t, bi] + 1e-6
                    hs += (1.0 - M1[t, bi]) * w; hw += w
            if hw > 0.0: hcomb_m1_b[t] = hs / hw
        cm = 0.0
        for d in range(24): cm += ctx24[t, d]
        cm /= 24.0
        d1 = 0.0; d2 = 0.0
        for d in range(24):
            v = ctx24[t, d] - cm
            a = v - spk1_env[d]; b = v - spk2_env[d]
            d1 += a * a; d2 += b * b
        dist1[t] = np.sqrt(d1 / 24.0)
        dist2[t] = np.sqrt(d2 / 24.0)

    # Utterance speaker pitch medians from refined Pass-2 pitches
    s1f = 0.0; s1w = 0.0; s2f = 0.0; s2w = 0.0
    for t in range(T):
        if f1_r[t] > 0.0: s1f += np.log2(f1_r[t]) * v1_r[t]; s1w += v1_r[t]
        if f2_r[t] > 0.0: s2f += np.log2(f2_r[t]) * v2_r[t]; s2w += v2_r[t]
    uf1 = 2.0 ** (s1f / s1w) if s1w > 0 else 130.0
    uf2 = 2.0 ** (s2f / s2w) if s2w > 0 else 210.0

    # Fast band map for 24 Mel bands
    # Feature dim = 64 compact, laser-sharp Pass-2 features!
    n_feat = 64
    out = np.zeros((N, n_feat), dtype=np.float32)

    for n in range(N):
        t = t_idx[n]; f = f_idx[n]
        fc = f * bin_hz
        fi = f_inst[t, f]
        if fi < 10.0: fi = fc
        lm = log_mag[t, f]
        m0 = M1[t, f]
        c = 0
        # 1) Pass-1 mask & 2D local mask patch (14)
        out[n, c] = m0; c += 1
        mc = min(0.999, max(0.001, m0))
        out[n, c] = np.log(mc / (1.0 - mc)); c += 1
        for dt in (-2, -1, 1, 2):
            out[n, c] = M1[min(T-1, max(0, t+dt)), f]; c += 1
        for df in (-3, -2, -1, 1, 2, 3):
            out[n, c] = M1[t, min(F-1, max(0, f+df))]; c += 1
        out[n, c] = 0.25 * (M1[max(0,t-1), max(0,f-1)] + M1[max(0,t-1), min(F-1,f+1)] +
                            M1[min(T-1,t+1), max(0,f-1)] + M1[min(T-1,t+1), min(F-1,f+1)]); c += 1
        out[n, c] = fr_m1_ew[t]; c += 1

        # 2) Frame & harmonic-comb M1 context (7)
        out[n, c] = fr_m1[t]; c += 1
        out[n, c] = fr_m1_ew[max(0, t-1)]; c += 1
        out[n, c] = fr_m1_ew[min(T-1, t+1)]; c += 1
        out[n, c] = hcomb_m1_a[t]; c += 1
        out[n, c] = hcomb_m1_b[t]; c += 1
        out[n, c] = hcomb_m1_a[t] - hcomb_m1_b[t]; c += 1
        out[n, c] = utt_snr; c += 1

        # 3) Local STFT coordinates & IF (7)
        out[n, c] = fc / 4000.0; c += 1
        out[n, c] = np.log2(max(fc, 15.0) / 100.0); c += 1
        out[n, c] = lm; c += 1
        out[n, c] = (fi - fc) / bin_hz; c += 1
        out[n, c] = np.log1p(df_dt[t, f] / bin_hz); c += 1
        out[n, c] = lm - max(log_mag[t, max(0, f-1)], log_mag[t, min(F-1, f+1)]); c += 1
        out[n, c] = 0.5 * (log_mag[max(0,t-1), f] + log_mag[min(T-1,t+1), f]) - lm; c += 1

        # 4) Pass-2 RE-TRACKED pitches from separated y1, y2 directly! (18)
        fa = f1_r[t]; fb = f2_r[t]; va = v1_r[t]; vb = v2_r[t]
        if fa > 0.0:
            ka = max(1, int(np.round(fi / fa)))
            da = abs(fi - ka * fa) / bin_hz
            ha = np.exp(-0.5 * (da / 0.85) ** 2)
        else:
            ka = 0; da = 6.0; ha = 0.0
        if fb > 0.0:
            kb = max(1, int(np.round(fi / fb)))
            db = abs(fi - kb * fb) / bin_hz
            hb = np.exp(-0.5 * (db / 0.85) ** 2)
        else:
            kb = 0; db = 6.0; hb = 0.0
        ph1 = (va + 0.05) * ha if fa > 0.0 else 0.05
        ph2 = (vb + 0.05) * hb if fb > 0.0 else 0.05
        out[n, c] = fa; c += 1
        out[n, c] = fb; c += 1
        out[n, c] = va; c += 1
        out[n, c] = vb; c += 1
        out[n, c] = va - vb; c += 1
        out[n, c] = da; c += 1
        out[n, c] = db; c += 1
        out[n, c] = da - db; c += 1
        out[n, c] = ha; c += 1
        out[n, c] = hb; c += 1
        out[n, c] = (ph1 + 0.02) / (ph1 + ph2 + 0.04); c += 1
        out[n, c] = abs(ka * fa - kb * fb) / bin_hz if (fa > 0 and fb > 0) else 5.0; c += 1
        out[n, c] = 12.0 * np.log2(max(uf2, 65.0) / max(uf1, 65.0)); c += 1
        # Compare Pass-1 & Pass-2 pitch agreement!
        out[n, c] = f1_p1[t, 0]; c += 1
        out[n, c] = f1_p1[t, 1]; c += 1
        out[n, c] = p1_p1[t, 0] - p1_p1[t, 1]; c += 1
        out[n, c] = v1_r[max(0, t-1)] + v1_r[min(T-1, t+1)]; c += 1
        out[n, c] = v2_r[max(0, t-1)] + v2_r[min(T-1, t+1)]; c += 1

        # 5) Harmonic-bin vs Pass-1 mask neighbor consistency at sub/super-harmonics! (5)
        for mult in (0.5, 1.0/3.0, 2.0, 3.0):
            fb_m = int(np.round((fi * mult) / bin_hz))
            out[n, c] = M1[t, fb_m] if (0 <= fb_m < F) else 0.5; c += 1
        # Also M1 weighted by neighbor peak difference
        out[n, c] = log_mag[t, max(0, f-2)] - log_mag[t, min(F-1, f+2)]; c += 1

        # 6) Pass-1 full-spectrum speaker energy & envelope match (13)
        out[n, c] = fe1_fr[t]; c += 1
        out[n, c] = fe2_fr[t]; c += 1
        out[n, c] = fe1_fr[t] - fe2_fr[t]; c += 1
        out[n, c] = dist1[t]; c += 1
        out[n, c] = dist2[t]; c += 1
        out[n, c] = dist1[t] - dist2[t]; c += 1
        bd = min(23, max(0, int(24.0 * np.log1p(fc / 700.0) / np.log1p(4000.0 / 700.0))))
        out[n, c] = spk1_env[bd] - spk2_env[bd]; c += 1
        # Local M1 smoothed along harmonic comb of f1_p1[:,0] / f1_p1[:,1]!
        # + local temporal gradient of M1 & energy
        out[n, c] = M1[min(T-1, t+1), f] - M1[max(0, t-1), f]; c += 1
        out[n, c] = log_mag[min(T-1, t+1), f] - log_mag[max(0, t-1), f]; c += 1
        out[n, c] = 0.5 * (ctx24[t, max(0, bd-1)] + ctx24[t, min(23, bd+1)]); c += 1
        out[n, c] = ctx24[t, bd] - lm; c += 1
        out[n, c] = float(min(ka, 24)); c += 1
        out[n, c] = float(min(kb, 24)); c += 1
    return out

def _run_pass1(mix, mp_m, cm_m, shif_m, gamma=1.0, thr_rel=0.008):
    T = len(mix)
    Z, sc, mag, log_mag, f_inst, df_dt, sal, usm, usp, ulo, uhi, ctx24, gm24 = SH.prep_utt(mix)
    segs, f_mat, p_mat, seg_id = MP2.infer_multipitch_one(mix, mp_m, p1_thr=0.20, p2_thr=0.20)
    _, f_ord, p_ord = SC3.assign_segments_v3(Z, segs, f_mat, seg_id, cm_m)
    n_fr = mag.shape[0]
    if len(f_ord) < n_fr:
        f_ord = np.pad(f_ord, ((0, n_fr - len(f_ord)), (0, 0)))
        p_ord = np.pad(p_ord, ((0, n_fr - len(p_ord)), (0, 0)))
    else:
        f_ord = f_ord[:n_fr]; p_ord = p_ord[:n_fr]
    e1_fr, e2_fr, sp1, sp2 = E2.compute_speaker_profiles_from_tracks(Z, f_ord, p_ord, ctx24)
    ti, fi = np.where(mag >= mag.max() * thr_rel)
    ft12 = E2.build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                                         f_ord, p_ord, e1_fr, e2_fr, sp1, sp2,
                                         ctx24, gm24, ti, fi, BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)
    ft21 = E2.build_tracked_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp,
                                         f_ord[:, ::-1].copy(), p_ord[:, ::-1].copy(), e2_fr, e1_fr, sp2, sp1,
                                         ctx24, gm24, ti, fi, BIN_HZ, SH.LOG_F0_MIN, SH.LOG_F0_STEP, SH.N_F0)
    pw = np.clip(0.5 * (shif_m.predict(ft12) + (1.0 - shif_m.predict(ft21))), 0.0, 1.0)
    M1 = np.full((n_fr, N_BINS), 0.5, dtype=np.float64)
    M1[ti, fi] = pw
    # Reconstruct soft Pass-1 waveforms (use mildly sharpened gamma=1.4 for cleaner pitch re-tracking!)
    mc = np.clip(M1, 1e-5, 1.0 - 1e-5)
    M_sep = (mc ** 1.4) / (mc ** 1.4 + (1.0 - mc) ** 1.4)
    _, y1 = istft(M_sep.T * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
    _, y2 = istft((1.0 - M_sep.T) * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
    y1 = y1[:T] if len(y1) >= T else np.pad(y1, (0, T - len(y1)))
    y2 = y2[:T] if len(y2) >= T else np.pad(y2, (0, T - len(y2)))
    return Z, sc, mag, log_mag, f_inst, df_dt, ctx24, f_ord, p_ord, M1, y1, y2, ti, fi

def _pass2_prep(Z, mag, ctx24, M1, y1, y2):
    # Fast pitch re-tracking directly on separated Pass-1 waveforms y1, y2!
    n_fr = mag.shape[0]
    f1_r, v1_r = MP.extract_clean_f0_utterance(y1)
    f2_r, v2_r = MP.extract_clean_f0_utterance(y2)
    f1_r = f1_r[:n_fr] if len(f1_r) >= n_fr else np.pad(f1_r, (0, n_fr - len(f1_r)))
    v1_r = v1_r[:n_fr] if len(v1_r) >= n_fr else np.pad(v1_r, (0, n_fr - len(v1_r)))
    f2_r = f2_r[:n_fr] if len(f2_r) >= n_fr else np.pad(f2_r, (0, n_fr - len(f2_r)))
    v2_r = v2_r[:n_fr] if len(v2_r) >= n_fr else np.pad(v2_r, (0, n_fr - len(v2_r)))
    # Pass-1 energy per frame & utterance SNR & speaker mean-normalized profiles!
    P = mag * mag
    P1 = (M1 * M1) * P
    P2 = ((1.0 - M1) ** 2) * P
    fe1 = np.log(P1.sum(axis=1) + 1e-12).astype(np.float32)
    fe2 = np.log(P2.sum(axis=1) + 1e-12).astype(np.float32)
    utt_snr = float(np.log((np.mean(y1 * y1) + 1e-12) / (np.mean(y2 * y2) + 1e-12)))
    # Clean speaker 24-band profiles from M1-weighted frames (active frames only!)
    w1 = np.maximum(P1.sum(axis=1), 0.0)
    w2 = np.maximum(P2.sum(axis=1), 0.0)
    c_norm = ctx24 - ctx24.mean(axis=1, keepdims=True)
    sp1 = np.average(c_norm, axis=0, weights=w1 + 1e-9).astype(np.float32)
    sp2 = np.average(c_norm, axis=0, weights=w2 + 1e-9).astype(np.float32)
    return f1_r, v1_r, f2_r, v2_r, sp1, sp2, fe1, fe2, utt_snr

_G = None
def _init_g(mp_m, cm_m, shif_m):
    global _G
    mp_m['et1'].n_jobs = 1; mp_m['et2'].n_jobs = 1
    cm_m['et_aff'].n_jobs = 1; shif_m.n_jobs = 1
    _G = (mp_m, cm_m, shif_m)

def _p2_worker(args):
    sd, fn, seed, is_train = args
    rng = np.random.default_rng(seed)
    mp_m, cm_m, shif_m = _G
    m, _ = sf.read(f'{sd}/input/{fn}', dtype='float64')
    Z, sc, mag, log_mag, f_inst, df_dt, ctx24, f_ord, p_ord, M1, y1, y2, ti_all, fi_all = _run_pass1(m, mp_m, cm_m, shif_m)
    n_fr = mag.shape[0]
    f1_r, v1_r, f2_r, v2_r, sp1, sp2, fe1, fe2, utt_snr = _pass2_prep(Z, mag, ctx24, M1, y1, y2)

    if not is_train:
        ft12 = build_pass2_features(log_mag, mag, f_inst, df_dt, M1.astype(np.float32),
                                    f_ord, p_ord, f1_r, v1_r, f2_r, v2_r,
                                    ctx24, sp1, sp2, fe1, fe2, utt_snr, ti_all, fi_all, BIN_HZ)
        ft21 = build_pass2_features(log_mag, mag, f_inst, df_dt, (1.0 - M1).astype(np.float32),
                                    f_ord[:, ::-1].copy(), p_ord[:, ::-1].copy(), f2_r, v2_r, f1_r, v1_r,
                                    ctx24, sp2, sp1, fe2, fe1, -utt_snr, ti_all, fi_all, BIN_HZ)
        return fn, n_fr, ti_all, fi_all, ft12, ft21, M1, sc, f1_r, v1_r, f2_r, v2_r

    # Training: align (y1, y2) to ground truth (s1, s2) by whole-utterance SI-SDR!
    s1, _ = sf.read(f'{sd}/s1/{fn}', dtype='float64')
    s2, _ = sf.read(f'{sd}/s2/{fn}', dtype='float64')
    T = len(m)
    # Match permutation using dot product (instant!)
    c_keep = np.sum(s1 * y1) / (np.linalg.norm(s1)*np.linalg.norm(y1)+1e-12) + np.sum(s2 * y2) / (np.linalg.norm(s2)*np.linalg.norm(y2)+1e-12)
    c_swap = np.sum(s1 * y2) / (np.linalg.norm(s1)*np.linalg.norm(y2)+1e-12) + np.sum(s2 * y1) / (np.linalg.norm(s2)*np.linalg.norm(y1)+1e-12)
    s_a, s_b = (s2, s1) if c_swap > c_keep else (s1, s2)
    _, _, Za = stft(s_a * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    _, _, Zb = stft(s_b * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    Pa = np.abs(Za).T ** 2; Pb = np.abs(Zb).T ** 2
    prob = (mag + 1e-6).ravel(); prob /= prob.sum()
    fi_flat = rng.choice(prob.size, size=420, replace=False, p=prob)
    ti, fi = fi_flat // N_BINS, fi_flat % N_BINS
    ft12 = build_pass2_features(log_mag, mag, f_inst, df_dt, M1.astype(np.float32),
                                f_ord, p_ord, f1_r, v1_r, f2_r, v2_r,
                                ctx24, sp1, sp2, fe1, fe2, utt_snr, ti, fi, BIN_HZ)
    ft21 = build_pass2_features(log_mag, mag, f_inst, df_dt, (1.0 - M1).astype(np.float32),
                                f_ord[:, ::-1].copy(), p_ord[:, ::-1].copy(), f2_r, v2_r, f1_r, v1_r,
                                ctx24, sp2, sp1, fe2, fe1, -utt_snr, ti[:210], fi[:210], BIN_HZ)
    yw = (Pa[ti, fi] / (Pa[ti, fi] + Pb[ti, fi] + 1e-12)).astype(np.float32)
    wt = mag[ti, fi].astype(np.float32)
    return np.vstack([ft12, ft21]), np.concatenate([yw, 1.0 - yw[:210]]), np.concatenate([wt, wt[:210]])

def main():
    t0 = time.time()
    sys.path.insert(0, '/work')
    import eval_utils
    tr_rows = eval_utils.load_split_rows('/data/train')
    dev_rows = eval_utils.load_split_rows('/data/dev')
    dev_f0 = eval_utils.estimate_speaker_f0_table('/data/dev', dev_rows, '/work/_dev_spk_f0.json')
    idx100 = eval_utils.get_dev_subset_indices(3000, 100, seed=42)

    with open('/work/_mp_v2_pilot.pkl', 'rb') as f: mp_m = pickle.load(f)
    with open('/work/_cm_v3_pilot.pkl', 'rb') as f: cm_m = pickle.load(f)
    with open('/work/_shif_v2_pilot.pkl', 'rb') as f: shif_m = pickle.load(f)

    # Warm up numba
    dum = SH.prep_utt(np.random.default_rng(0).normal(0, 0.04, 16000))
    _ = build_pass2_features(dum[3], dum[2], dum[4], dum[5], np.full_like(dum[2], 0.5, np.float32),
                             np.zeros((len(dum[2]),2)), np.zeros((len(dum[2]),2)),
                             np.zeros(len(dum[2])), np.zeros(len(dum[2])), np.zeros(len(dum[2])), np.zeros(len(dum[2])),
                             dum[11], np.zeros(24, np.float32), np.zeros(24, np.float32),
                             np.zeros(len(dum[2]), np.float32), np.zeros(len(dum[2]), np.float32), 0.0,
                             np.array([1]), np.array([5]), BIN_HZ)

    # Extract Pass-2 training set on 400 mixtures from [1000:1450] (strictly unseen by shif_m!)
    p2_rows = tr_rows[1000:1240]
    tasks = [('/data/train', r[0], k, True) for k, r in enumerate(p2_rows)]
    print(f"Running Pass-1 -> Pass-2 extraction on {len(p2_rows)} train mixtures...")
    with ProcessPoolExecutor(max_workers=4, initializer=_init_g, initargs=(mp_m, cm_m, shif_m)) as ex:
        res = list(ex.map(_p2_worker, tasks, chunksize=6))
    X2 = np.vstack([x[0] for x in res])
    y2 = np.concatenate([x[1] for x in res])
    w2 = np.concatenate([x[2] for x in res]); w2 /= w2.mean()
    print(f"Built Pass-2 X={X2.shape} in {time.time()-t0:.1f}s")

    t1 = time.time()
    et_p2 = ExtraTreesRegressor(n_estimators=80, max_depth=24, min_samples_leaf=6, max_features=0.38, n_jobs=4, random_state=0)
    et_p2.fit(X2, y2, sample_weight=w2)
    print(f"Fitted et_p2 in {time.time()-t1:.1f}s")
    with open('/work/_shif_p2_pilot.pkl', 'wb') as f:
        pickle.dump(et_p2, f)

    # Evaluate Pass-1 (with cm_v3) vs Pass-2 vs blend on dev100!
    t2 = time.time()
    d_tasks = [('/data/dev', dev_rows[i][0], 10000 + int(i), False) for i in idx100]
    with ProcessPoolExecutor(max_workers=4, initializer=_init_g, initargs=(mp_m, cm_m, shif_m)) as ex:
        d_res = list(ex.map(_p2_worker, d_tasks, chunksize=4))
    t_feat = time.time() - t2

    # Check Pass-2 re-tracked pitch recall too!
    n_t = 0; n_h_p2 = 0
    scores = {k: {'MF':[], 'FF':[], 'MM':[]} for k in ('p1_g1.6', 'p2_g1.0', 'p2_g1.3', 'p2_g1.6', 'p2_g2.0', 'blend_g1.5')}
    forac_p2 = {'MF':[], 'FF':[], 'MM':[]}
    for i, item in zip(idx100, d_res):
        fn, n_fr, ti, fi, ft12, ft21, M1, sc, f1_r, v1_r, f2_r, v2_r = item
        r = dev_rows[i]
        g1 = 'M' if dev_f0.get(r[1].split('-')[0], 160) < 160 else 'F'
        g2 = 'M' if dev_f0.get(r[2].split('-')[0], 160) < 160 else 'F'
        pt = 'MM' if (g1=='M' and g2=='M') else ('FF' if (g1=='F' and g2=='F') else 'MF')
        m, _ = sf.read(f'/data/dev/input/{fn}', dtype='float64')
        s1, _ = sf.read(f'/data/dev/s1/{fn}', dtype='float64')
        s2, _ = sf.read(f'/data/dev/s2/{fn}', dtype='float64')
        T = len(m)
        f1_t, _ = MP.extract_clean_f0_utterance(s1)
        f2_t, _ = MP.extract_clean_f0_utterance(s2)
        for t in range(min(len(f1_t), n_fr)):
            for ft_ in (f1_t[t], f2_t[t]):
                if ft_ > 0:
                    n_t += 1
                    if (f1_r[t] > 0 and abs(f1_r[t]/ft_-1) < 0.05) or (f2_r[t] > 0 and abs(f2_r[t]/ft_-1) < 0.05):
                        n_h_p2 += 1

        _, _, Z = stft(m * sc, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
        pw2 = np.clip(0.5 * (et_p2.predict(ft12) + (1.0 - et_p2.predict(ft21))), 0.0, 1.0)
        M2 = np.full((n_fr, N_BINS), 0.5, dtype=np.float64)
        M2[ti, fi] = pw2

        def test(Mk, gam, label, do_fo=False):
            mc = np.clip(Mk, 1e-5, 1.0 - 1e-5)
            mg = (mc ** gam) / (mc ** gam + (1.0 - mc) ** gam) if gam != 1.0 else mc
            _, y1 = istft(mg.T * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
            _, y2 = istft((1.0 - mg.T) * Z, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
            y1, y2 = y1[:T] / sc, y2[:T] / sc
            scores[label][pt].append(eval_utils.si_sdri_pair(s1, s2, m, y1, y2)[0])
            if do_fo: forac_p2[pt].append(eval_utils.frame_oracle_si_sdri(s1, s2, m, y1, y2))

        test(M1, 1.6, 'p1_g1.6')
        test(M2, 1.0, 'p2_g1.0')
        test(M2, 1.3, 'p2_g1.3', do_fo=True)
        test(M2, 1.6, 'p2_g1.6')
        test(M2, 2.0, 'p2_g2.0')
        test(0.3 * M1 + 0.7 * M2, 1.5, 'blend_g1.5')

    print(f"dev100 Pass-2 re-tracked pitch recall(<5%)={n_h_p2/max(n_t,1):.3f} | feat_time={t_feat:.1f}s (4c)")
    for k in ('p1_g1.6', 'p2_g1.0', 'p2_g1.3', 'p2_g1.6', 'p2_g2.0', 'blend_g1.5'):
        d = scores[k]; all_s = d['MF'] + d['FF'] + d['MM']
        print(f"  {k:11s}: ALL={np.mean(all_s):+.3f} | MF={np.mean(d['MF']):+.3f} | FF={np.mean(d['FF']):+.3f} | MM={np.mean(d['MM']):+.3f}")
    fo_all = forac_p2['MF'] + forac_p2['FF'] + forac_p2['MM']
    print(f"  p2 f_oracle: ALL={np.mean(fo_all):.3f} | MF={np.mean(forac_p2['MF']):.3f} | FF={np.mean(forac_p2['FF']):.3f} | MM={np.mean(forac_p2['MM']):.3f}")

if __name__ == '__main__':
    main()
