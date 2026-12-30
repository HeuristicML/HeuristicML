import os, sys, time, warnings
import numpy as np
import numba
import soundfile as sf
from scipy.signal import stft, istft
from sklearn.ensemble import ExtraTreesRegressor
warnings.filterwarnings('ignore')
sys.path.insert(0, '/work')


SR = 8000
N_FFT = 512
HOP = 128
N_BINS = N_FFT // 2 + 1  # 257
BIN_HZ = SR / N_FFT      # 15.625 Hz
WIN = np.sqrt(np.hanning(N_FFT + 1)[:-1])

# Compute Instantaneous Frequency (Hz) via exact STFT phase derivative (signal derivative!)
# For frame hop H and window N_FFT, expected phase advance of bin k is 2*pi*k*H/N_FFT.
def compute_if_hz(Z):
    # Z: (F, T) complex
    F, T = Z.shape
    omega_nom = 2.0 * np.pi * np.arange(F)[:, None] * HOP / N_FFT
    dphi = np.zeros((F, T), dtype=np.float64)
    if T > 1:
        cross = Z[:, 1:] * np.conj(Z[:, :-1])
        dp = np.angle(cross) - omega_nom
        # Wrap to [-pi, pi]
        dp = (dp + np.pi) % (2.0 * np.pi) - np.pi
        dphi[:, 1:] = dp
        dphi[:, 0] = dp[:, 0]
    # Instantaneous frequency in Hz:
    f_inst = (np.arange(F)[:, None] + dphi * (N_FFT / (2.0 * np.pi * HOP))) * BIN_HZ
    # Also compute |d(f_inst)/dt| stability indicator (small for tonal harmonics, large for noise!)
    df_dt = np.zeros((F, T), dtype=np.float64)
    if T > 1:
        df_dt[:, 1:] = np.abs(f_inst[:, 1:] - f_inst[:, :-1])
        df_dt[:, 0] = df_dt[:, 1]
    return np.clip(f_inst, 0.0, SR / 2.0).T, df_dt.T  # (T, F)

# Also compute frame-level harmonic salience curve S(t, f0) on a fine log grid (65..360 Hz, 128 points!)
F0_MIN = 65.0
F0_MAX = 360.0
N_F0 = 128
LOG_F0_MIN = np.log2(F0_MIN)
LOG_F0_STEP = (np.log2(F0_MAX) - LOG_F0_MIN) / (N_F0 - 1)
F0_GRID = 2.0 ** (LOG_F0_MIN + np.arange(N_F0) * LOG_F0_STEP)

# 24 coarse bands for compact global frame context
def _make_mel24(n_fft=512, sr=8000):
    mels = np.linspace(2595.0 * np.log10(1.0 + 40.0 / 700.0), 2595.0 * np.log10(1.0 + 4000.0 / 700.0), 26)
    hzs = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    W = np.zeros((24, n_fft // 2 + 1), dtype=np.float64)
    for b in range(24):
        lo, c, hi = hzs[b], hzs[b + 1], hzs[b + 2]
        W[b] = np.maximum(0.0, np.minimum((freqs - lo) / max(c - lo, 1e-6), (hi - freqs) / max(hi - c, 1e-6)))
        if W[b].sum() < 1e-6:
            W[b, int(np.argmin(np.abs(freqs - c)))] = 1.0
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    return W
W_24 = _make_mel24(N_FFT, SR)
AC_LAGS = np.unique(np.round(np.geomspace(22, 122, 24)).astype(int))  # 65..364 Hz

@numba.njit(cache=True)
def _compute_salience_map(log_mag, mag, f0_grid, bin_hz):
    # log_mag, mag: (T, 257)
    T, F = mag.shape
    nf = f0_grid.shape[0]
    sal = np.zeros((T, nf), dtype=np.float32)
    nyq = (F - 1) * bin_hz - 16.0
    for t in range(T):
        # Compute local median/floor
        row_m = mag[t]
        # Simple mean mag for relative scaling
        msum = 0.0
        for b in range(F):
            msum += row_m[b]
        mfloor = (msum / F) * 0.2 + 1e-8
        for i in range(nf):
            f0 = f0_grid[i]
            h_s = 0.0
            v_s = 0.0
            w_s = 0.0
            for k in range(1, 20):
                fk = k * f0
                if fk >= nyq:
                    break
                bc = fk / bin_hz
                bi = int(np.round(bc))
                if bi < 1 or bi >= F - 1:
                    break
                # Interpolated / local peak magnitude (compressed log1p(m/floor))
                pk = row_m[bi]
                if row_m[bi - 1] > pk: pk = row_m[bi - 1]
                if row_m[bi + 1] > pk: pk = row_m[bi + 1]
                # Valley
                bv = int(np.round((k - 0.5) * f0 / bin_hz))
                vl = row_m[bv]
                if bv >= 1 and row_m[bv - 1] < vl: vl = row_m[bv - 1]
                if bv + 1 < F and row_m[bv + 1] < vl: vl = row_m[bv + 1]
                w = 1.0 / (1.0 + 0.06 * (k - 1))
                # Log-compressed peak prominence -> robust to loud formants!
                h_s += w * np.log1p(pk / mfloor)
                v_s += w * np.log1p(vl / mfloor)
                w_s += w
            if w_s > 0.0:
                sal[t, i] = (h_s - 0.75 * v_s) / (w_s ** 0.45 + 1e-6)
    return sal

@numba.njit(cache=True)
def _extract_bin_features(log_mag, mag, f_inst, df_dt, sal, utt_sal_mean, utt_sal_p85,
                          utt_f0_lo, utt_f0_hi, ctx24, gmean24, t_idx, f_idx, bin_hz,
                          log_f0_min, log_f0_step, n_f0):
    # Extract rich, fixed-length tabular features for list of (t, f) bins!
    N = t_idx.shape[0]
    T, F = log_mag.shape
    # Feature count:
    # 0: freq_hz / 4000
    # 1: log_freq
    # 2: log_mag(t,f)
    # 3: log_mag(t,f) - frame_mean
    # 4: f_inst - f*bin_hz (IF offset in bins)
    # 5: log1p(df_dt / bin_hz) (tonality/stability!)
    # 6..14: local freq patch log_mag(t, f+df) - log_mag(t, f) for df in [-4,-3,-2,-1,+1,+2,+3,+4] (8)
    # 14..19: temporal patch log_mag(t+dt, f) - log_mag(t, f) for dt in [-2,-1,+1,+2] (4)
    # 18..22: diag patch log_mag(t±1, f±1) - log_mag(t, f) (4)
    # 22..29: sub-harmonic & super-harmonic log_mag diffs: f/2, f/3, f/4, f/5, 2f, 3f, 4f (7)
    # 29..41: EXACT SUB-HARMONIC PROBING at f0 = f_inst / k (k=1..12):
    #   best_f0, best_sal, second_f0, second_sal, sal_ratio,
    #   best_f0 - utt_f0_lo, best_f0 - utt_f0_hi,
    #   utt_sal_p85 at best_f0, utt_sal_mean at best_f0,
    #   harm_num k of best_f0, sal at best_f0*2 (octave check!), sal at best_f0/2 (sub-oct check!)
    #   (12) -> actually add sal_lo_peak, sal_hi_peak, utt_f0_lo, utt_f0_hi, log_f0_diff,
    #   best_f0_frame_sal_rel_to_max (18 total!)
    #   + sal_at_frame at 16 coarse pitch bins? No, better: local best sal in [65..160Hz] and [160..360Hz] + argmax!
    # 47..55: frame-level two-band pitch peaks: low_max_sal, low_best_f0, hi_max_sal, hi_best_f0,
    #         sal_diff_hi_lo, utt_f0_lo, utt_f0_hi, utt_f0_gap (8)
    # 55..79: ctx24(t) (24) — spectral envelope context at frame t!
    # 79..87: 8-bin coarse diff (ctx24 - gmean24) averaged by 3 (8)
    # Total = 87 features! Wait let's make exact count clean = 88!
    # Let's index explicitly.
    n_feat = 90
    out = np.zeros((N, n_feat), dtype=np.float32)

    # Precompute frame mean log_mag and frame low/hi pitch peak
    f_mean = np.zeros(T, dtype=np.float32)
    lo_f0_fr = np.zeros(T, dtype=np.float32)
    lo_sal_fr = np.zeros(T, dtype=np.float32)
    hi_f0_fr = np.zeros(T, dtype=np.float32)
    hi_sal_fr = np.zeros(T, dtype=np.float32)
    max_sal_fr = np.zeros(T, dtype=np.float32)
    # Split index around 160 Hz
    split_i = int(np.round((np.log2(160.0) - log_f0_min) / log_f0_step))
    for t in range(T):
        s = 0.0
        for b in range(F):
            s += log_mag[t, b]
        f_mean[t] = s / F
        ml = -1e9; il = 0
        for i in range(0, split_i):
            if sal[t, i] > ml: ml = sal[t, i]; il = i
        mh = -1e9; ih = split_i
        for i in range(split_i, n_f0):
            if sal[t, i] > mh: mh = sal[t, i]; ih = i
        lo_sal_fr[t] = ml
        lo_f0_fr[t] = 2.0 ** (log_f0_min + il * log_f0_step)
        hi_sal_fr[t] = mh
        hi_f0_fr[t] = 2.0 ** (log_f0_min + ih * log_f0_step)
        max_sal_fr[t] = max(ml, mh)

    # Precompute bin distance to frame lo_f0 and hi_f0 harmonics!
    # Also exact sub-harmonic salience of best_f0_for_bin!
    for n in range(N):
        t = t_idx[n]
        f = f_idx[n]
        fc = f * bin_hz
        fi = f_inst[t, f]
        if fi < 10.0:
            fi = fc
        lm = log_mag[t, f]
        c = 0
        out[n, c] = fc / 4000.0; c += 1
        out[n, c] = np.log2(max(fc, 15.0) / 100.0); c += 1
        out[n, c] = lm; c += 1
        out[n, c] = lm - f_mean[t]; c += 1
        out[n, c] = (fi - fc) / bin_hz; c += 1
        out[n, c] = np.log1p(df_dt[t, f] / bin_hz); c += 1

        # Freq patch (8)
        for df in (-4, -3, -2, -1, 1, 2, 3, 4):
            fb = f + df
            if fb < 0: fb = 0
            elif fb >= F: fb = F - 1
            out[n, c] = log_mag[t, fb] - lm; c += 1
        # Time patch (4)
        for dt in (-2, -1, 1, 2):
            tb = t + dt
            if tb < 0: tb = 0
            elif tb >= T: tb = T - 1
            out[n, c] = log_mag[tb, f] - lm; c += 1
        # Diag patch (4)
        for dt in (-1, 1):
            tb = t + dt
            if tb < 0: tb = 0
            elif tb >= T: tb = T - 1
            for df in (-1, 1):
                fb = f + df
                if fb < 0: fb = 0
                elif fb >= F: fb = F - 1
                out[n, c] = log_mag[tb, fb] - lm; c += 1
        # Sub- and super-harmonic energy diffs (7)
        for div_k in (2.0, 3.0, 4.0, 5.0):
            fb = int(np.round((fi / div_k) / bin_hz))
            if 0 <= fb < F:
                out[n, c] = log_mag[t, fb] - lm
            else:
                out[n, c] = -5.0
            c += 1
        for mul_k in (2.0, 3.0, 4.0):
            fb = int(np.round((fi * mul_k) / bin_hz))
            if 0 <= fb < F:
                out[n, c] = log_mag[t, fb] - lm
            else:
                out[n, c] = -5.0
            c += 1

        # EXACT SUB-HARMONIC PROBING using f_inst!
        best_s = -1e9; best_f0 = 0.0; best_k = 0; best_idx = 0
        sec_s = -1e9; sec_f0 = 0.0; sec_idx = 0
        # Also track best sub-harmonic weighted by utt_sal_p85 (prior!)
        best_ps = -1e9; best_pf0 = 0.0
        for k in range(1, 25):
            cand = fi / k
            if cand < 65.0:
                break
            if cand > 360.0:
                continue
            ii = int(np.round((np.log2(cand) - log_f0_min) / log_f0_step))
            if ii < 0: ii = 0
            elif ii >= n_f0: ii = n_f0 - 1
            sv = sal[t, ii]
            if ii > 0 and sal[t, ii - 1] > sv: sv = sal[t, ii - 1]; ii_b = ii - 1
            else: ii_b = ii
            if ii + 1 < n_f0 and sal[t, ii + 1] > sv: sv = sal[t, ii + 1]; ii_b = ii + 1
            if sv > best_s:
                sec_s = best_s; sec_f0 = best_f0; sec_idx = best_idx
                best_s = sv; best_f0 = cand; best_k = k; best_idx = ii_b
            elif sv > sec_s:
                sec_s = sv; sec_f0 = cand; sec_idx = ii_b
            psv = sv + 0.5 * utt_sal_p85[ii_b]
            if psv > best_ps:
                best_ps = psv; best_pf0 = cand

        # Octave / sub-octave salience at best_f0
        sal_oct = 0.0; sal_sub = 0.0; utt_m = 0.0; utt_p = 0.0
        if best_f0 > 0.0:
            utt_m = utt_sal_mean[best_idx]
            utt_p = utt_sal_p85[best_idx]
            if best_f0 * 2.0 <= 360.0:
                io = int(np.round((np.log2(best_f0 * 2.0) - log_f0_min) / log_f0_step))
                if 0 <= io < n_f0: sal_oct = sal[t, io]
            if best_f0 * 0.5 >= 65.0:
                isub = int(np.round((np.log2(best_f0 * 0.5) - log_f0_min) / log_f0_step))
                if 0 <= isub < n_f0: sal_sub = sal[t, isub]

        # Distance of fc & fi to frame lo_f0_fr and hi_f0_fr harmonics!
        kl_fr = max(1, int(np.round(fi / max(lo_f0_fr[t], 1.0))))
        d_lo_fr = abs(fi - kl_fr * lo_f0_fr[t]) / bin_hz
        kh_fr = max(1, int(np.round(fi / max(hi_f0_fr[t], 1.0))))
        d_hi_fr = abs(fi - kh_fr * hi_f0_fr[t]) / bin_hz

        # Salience features (18)
        out[n, c] = best_f0; c += 1
        out[n, c] = best_s; c += 1
        out[n, c] = best_s - max_sal_fr[t]; c += 1
        out[n, c] = sec_f0; c += 1
        out[n, c] = best_s - sec_s; c += 1
        out[n, c] = float(best_k); c += 1
        out[n, c] = sal_oct - best_s; c += 1
        out[n, c] = sal_sub - best_s; c += 1
        out[n, c] = best_pf0; c += 1
        out[n, c] = utt_m; c += 1
        out[n, c] = utt_p; c += 1
        out[n, c] = d_lo_fr; c += 1
        out[n, c] = d_hi_fr; c += 1
        out[n, c] = d_lo_fr - d_hi_fr; c += 1
        out[n, c] = np.log2(max(best_f0, 65.0) / max(utt_f0_lo, 65.0)); c += 1
        out[n, c] = np.log2(max(best_f0, 65.0) / max(utt_f0_hi, 65.0)); c += 1
        # Check exact bin harmonic alignment using frame sal ratios at best_f0 vs 160 Hz boundary
        out[n, c] = abs(np.log2(max(best_f0, 65.0) / max(lo_f0_fr[t], 65.0))); c += 1
        out[n, c] = abs(np.log2(max(best_f0, 65.0) / max(hi_f0_fr[t], 65.0))); c += 1

        # Frame-level pitch stats (8)
        out[n, c] = lo_sal_fr[t]; c += 1
        out[n, c] = lo_f0_fr[t]; c += 1
        out[n, c] = hi_sal_fr[t]; c += 1
        out[n, c] = hi_f0_fr[t]; c += 1
        out[n, c] = hi_sal_fr[t] - lo_sal_fr[t]; c += 1
        out[n, c] = utt_f0_lo; c += 1
        out[n, c] = utt_f0_hi; c += 1
        out[n, c] = np.log2(max(utt_f0_hi, 65.0) / max(utt_f0_lo, 65.0)); c += 1

        # Exact bin spectral envelope context (24 + 8 = 32 -> total 6+8+4+4+7+18+8+32 = 87, plus 3 energy ratios = 90!)
        for d in range(24):
            out[n, c] = ctx24[t, d]; c += 1
        for g in range(8):
            dsum = (ctx24[t, 3*g] - gmean24[3*g]) + (ctx24[t, 3*g+1] - gmean24[3*g+1]) + (ctx24[t, 3*g+2] - gmean24[3*g+2])
            out[n, c] = dsum / 3.0; c += 1
        # 3 extra ratios: bin power vs prev/next frame mean, harmonic peakness
        out[n, c] = log_mag[t, f] - max(log_mag[t, max(0, f-1)], log_mag[t, min(F-1, f+1)]); c += 1
        # Frame spectral centroid proxy (low vs mid-high energy)
        e_lo = ctx24[t, 0] + ctx24[t, 1] + ctx24[t, 2] + ctx24[t, 3]
        e_hi = ctx24[t, 16] + ctx24[t, 17] + ctx24[t, 18] + ctx24[t, 19]
        out[n, c] = e_lo - e_hi; c += 1
        # Local pitch energy ratio: power at best_f0*1 vs best_f0*2
        if best_f0 > 0.0:
            b1 = min(F - 1, max(0, int(np.round(best_f0 / bin_hz))))
            b2 = min(F - 1, max(0, int(np.round(2.0 * best_f0 / bin_hz))))
            out[n, c] = log_mag[t, b1] - log_mag[t, b2]
        else:
            out[n, c] = 0.0
        c += 1
    return out

def prep_utt(m):
    sc = (0.04 * np.sqrt(2.0)) / np.sqrt(np.mean(m * m) + 1e-12)
    _, _, Z = stft(m * sc, fs=SR, window=WIN, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    mag = np.abs(Z).T.astype(np.float64)
    log_mag = np.log(mag + 1e-8)
    f_inst, df_dt = compute_if_hz(Z)
    sal = _compute_salience_map(log_mag, mag, F0_GRID, BIN_HZ)
    P = mag * mag
    ctx24 = np.log(P @ W_24.T + 1e-12).astype(np.float32)
    fe = P.sum(axis=1)
    act = fe > np.percentile(fe, 25)
    if not np.any(act): act = np.ones(len(fe), dtype=bool)
    gmean24 = ctx24[act].mean(axis=0).astype(np.float32)
    sal_act = sal[act]
    utt_sal_mean = sal_act.mean(axis=0).astype(np.float32)
    utt_sal_p85 = np.percentile(sal_act, 85, axis=0).astype(np.float32)
    # Two utterance pitch modes from utt_sal_p85: best peak in [65..160] and [160..360] (or top-2 separated peaks!)
    # Find top-2 peaks separated by >= 2.5 semitones!
    order = np.argsort(utt_sal_p85)[::-1]
    p1 = int(order[0]); p2 = int(order[0])
    lf1 = np.log2(F0_GRID[p1])
    for cand in order[1:]:
        if abs(np.log2(F0_GRID[cand]) - lf1) >= (2.5 / 12.0):
            p2 = int(cand); break
    f_a, f_b = float(F0_GRID[p1]), float(F0_GRID[p2])
    utt_f0_lo, utt_f0_hi = (f_a, f_b) if f_a <= f_b else (f_b, f_a)
    return Z, sc, mag, log_mag, f_inst, df_dt, sal, utt_sal_mean, utt_sal_p85, utt_f0_lo, utt_f0_hi, ctx24, gmean24

def main():
    t0 = time.time()
    tr_rows = eval_utils.load_split_rows('/data/train')
    tr_f0 = eval_utils.estimate_speaker_f0_table('/data/train', tr_rows, '/work/_tr_spk_f0.json')
    dev_rows = eval_utils.load_split_rows('/data/dev')
    dev_f0 = eval_utils.estimate_speaker_f0_table('/data/dev', dev_rows, '/work/_dev_spk_f0.json')
    idx150 = eval_utils.get_dev_subset_indices(3000, 150, seed=42)

    # Warm up numba
    _ = prep_utt(np.random.default_rng(0).normal(0, 0.04, 16000))
    dum = prep_utt(np.random.default_rng(0).normal(0, 0.04, 16000))
    _ = _extract_bin_features(dum[3], dum[2], dum[4], dum[5], dum[6], dum[7], dum[8], dum[9], dum[10], dum[11], dum[12], np.array([1,2]), np.array([5,10]), BIN_HZ, LOG_F0_MIN, LOG_F0_STEP, N_F0)

    # Build energy-weighted T-F bin training set on MF mixtures (400 bins/utt -> ~400k samples -> sample 250k!)
    rng = np.random.default_rng(0)
    X_list, y_w_list, y_psm_list, wt_list = [], [], [], []
    n_mf = 0
    for row in tr_rows:
        sp1, sp2 = row[1].split('-')[0], row[2].split('-')[0]
        f1, f2 = tr_f0.get(sp1, 160.0), tr_f0.get(sp2, 160.0)
        if ('M' if f1 < 160 else 'F') == ('M' if f2 < 160 else 'F'):
            continue
        n_mf += 1
        fn = row[0]
        m, _ = sf.read(f'/data/train/input/{fn}', dtype='float64')
        s_lo, _ = sf.read(f'/data/train/s1/{fn}' if f1 < f2 else f'/data/train/s2/{fn}', dtype='float64')
        s_hi, _ = sf.read(f'/data/train/s2/{fn}' if f1 < f2 else f'/data/train/s1/{fn}', dtype='float64')
        Z, sc, mag, log_mag, f_inst, df_dt, sal, usm, usp, ulo, uhi, ctx24, gm24 = prep_utt(m)
        _, _, Zlo = stft(s_lo * sc, fs=SR, window=WIN, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
        _, _, Zhi = stft(s_hi * sc, fs=SR, window=WIN, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
        Plo = np.abs(Zlo).T ** 2
        Phi = np.abs(Zhi).T ** 2
        Pm = mag * mag
        # Sample 350 bins per utterance proportional to |M|^1.0 (focuses directly on energetic speech bins across ALL freqs!)
        prob = (mag + 1e-6).ravel()
        prob = prob / prob.sum()
        flat_idx = rng.choice(prob.size, size=350, replace=False, p=prob)
        ti = flat_idx // N_BINS
        fi = flat_idx % N_BINS
        feat = _extract_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp, ulo, uhi, ctx24, gm24, ti, fi, BIN_HZ, LOG_F0_MIN, LOG_F0_STEP, N_F0)
        yw = (Plo[ti, fi] / (Plo[ti, fi] + Phi[ti, fi] + 1e-12)).astype(np.float32)
        ypsm = np.clip(np.real(Zlo.T[ti, fi] * np.conj(Z.T[ti, fi])) / (Pm[ti, fi] + 1e-12), 0.0, 1.0).astype(np.float32)
        # Mild energy weight inside selected samples (since sampling already weighted by |M|!)
        wt = (mag[ti, fi] ** 1.0).astype(np.float32)
        X_list.append(feat); y_w_list.append(yw); y_psm_list.append(ypsm); wt_list.append(wt)
        if n_mf % 250 == 0:
            print(f"  extracted {n_mf} MF utts ({time.time()-t0:.1f}s)")

    X_tr = np.vstack(X_list)
    yw_tr = np.concatenate(y_w_list)
    ypsm_tr = np.concatenate(y_psm_list)
    wt_tr = np.concatenate(wt_list)
    wt_tr /= wt_tr.mean()
    print(f"Built SH-IF-ET MF dataset: {n_mf} utts, X={X_tr.shape} in {time.time()-t0:.1f}s")

    # Fit Wiener ET and PSM ET!
    t1 = time.time()
    et_w = ExtraTreesRegressor(n_estimators=80, max_depth=28, min_samples_leaf=4, max_features=0.35, n_jobs=4, random_state=0)
    et_w.fit(X_tr, yw_tr, sample_weight=wt_tr)
    print(f"Fitted et_w (Wiener) in {time.time()-t1:.1f}s")

    t1 = time.time()
    et_p = ExtraTreesRegressor(n_estimators=80, max_depth=28, min_samples_leaf=4, max_features=0.35, n_jobs=4, random_state=1)
    et_p.fit(X_tr, ypsm_tr, sample_weight=wt_tr)
    print(f"Fitted et_p (PSM) in {time.time()-t1:.1f}s")

    # Evaluate on MF (and FF/MM) in dev150!
    def sharpen(m, gam):
        if gam == 1.0: return m
        mc = np.clip(m, 1e-5, 1.0 - 1e-5)
        mg = mc ** gam
        return mg / (mg + (1.0 - mc) ** gam)

    res_w = {g: {'MF':[], 'FF':[], 'MM':[]} for g in (1.0, 1.5, 2.0, 2.8)}
    res_p = {g: {'MF':[], 'FF':[], 'MM':[]} for g in (1.0, 1.5, 2.0)}
    t2 = time.time()
    for i in idx150:
        r = dev_rows[i]; fn = r[0]
        sp1, sp2 = r[1].split('-')[0], r[2].split('-')[0]
        g1 = 'M' if dev_f0.get(sp1, 160) < 160 else 'F'
        g2 = 'M' if dev_f0.get(sp2, 160) < 160 else 'F'
        pt = 'MM' if (g1=='M' and g2=='M') else ('FF' if (g1=='F' and g2=='F') else 'MF')
        m, _ = sf.read(f'/data/dev/input/{fn}', dtype='float64')
        s1, _ = sf.read(f'/data/dev/s1/{fn}', dtype='float64')
        s2, _ = sf.read(f'/data/dev/s2/{fn}', dtype='float64')
        T = len(m)
        Z, sc, mag, log_mag, f_inst, df_dt, sal, usm, usp, ulo, uhi, ctx24, gm24 = prep_utt(m)
        n_fr = mag.shape[0]
        # Predict only on active bins (|M| > 0.002 * max |M| -> retains >99.95% of energy, 2x faster!)
        thr = mag.max() * 0.003
        ti, fi = np.where(mag >= thr)
        feat = _extract_bin_features(log_mag, mag, f_inst, df_dt, sal, usm, usp, ulo, uhi, ctx24, gm24, ti, fi, BIN_HZ, LOG_F0_MIN, LOG_F0_STEP, N_F0)
        pw = np.clip(et_w.predict(feat), 0.0, 1.0)
        pp = np.clip(et_p.predict(feat), 0.0, 1.0)
        Mw_base = np.full((n_fr, N_BINS), 0.5, dtype=np.float64)
        Mw_base[ti, fi] = pw
        Mp_base = np.full((n_fr, N_BINS), 0.5, dtype=np.float64)
        Mp_base[ti, fi] = pp
        for gam in (1.0, 1.5, 2.0, 2.8):
            M = sharpen(Mw_base, gam).T
            _, y1 = istft(M * Z, fs=SR, window=WIN, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
            _, y2 = istft((1.0 - M) * Z, fs=SR, window=WIN, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
            res_w[gam][pt].append(eval_utils.si_sdri_pair(s1, s2, m, y1[:T], y2[:T])[0])
        for gam in (1.0, 1.5, 2.0):
            M = sharpen(Mp_base, gam).T
            _, y1 = istft(M * Z, fs=SR, window=WIN, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
            _, y2 = istft((1.0 - M) * Z, fs=SR, window=WIN, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary=True)
            res_p[gam][pt].append(eval_utils.si_sdri_pair(s1, s2, m, y1[:T], y2[:T])[0])

    print(f"Evaluated 150 dev utts (both Wiener & PSM) in {time.time()-t2:.1f}s")
    print("\n[SH-IF-ET 257-bin Wiener (MF-trained)]")
    for gam in (1.0, 1.5, 2.0, 2.8):
        d = res_w[gam]; all_s = d['MF'] + d['FF'] + d['MM']
        print(f"  gamma={gam:.1f}: ALL={np.mean(all_s):+.3f} | MF={np.mean(d['MF']):+.3f} | FF={np.mean(d['FF']):+.3f} | MM={np.mean(d['MM']):+.3f}")
    print("\n[SH-IF-ET 257-bin PSM (MF-trained)]")
    for gam in (1.0, 1.5, 2.0):
        d = res_p[gam]; all_s = d['MF'] + d['FF'] + d['MM']
        print(f"  gamma={gam:.1f}: ALL={np.mean(all_s):+.3f} | MF={np.mean(d['MF']):+.3f} | FF={np.mean(d['FF']):+.3f} | MM={np.mean(d['MM']):+.3f}")

if __name__ == '__main__':
    main()
