import os, sys, time, warnings
import numpy as np
import numba
import soundfile as sf
from scipy.signal import stft
from sklearn.ensemble import ExtraTreesRegressor
warnings.filterwarnings('ignore')

SR = 8000
N_FFT = 512
HOP = 128
N_ZP = 1024
N_BINS = N_FFT // 2 + 1       # 257
ZP_BINS = N_ZP // 2 + 1       # 513
BIN_HZ = SR / N_FFT           # 15.625 Hz
ZP_BIN_HZ = SR / N_ZP         # 7.8125 Hz
WIN_ANA = np.sqrt(np.hanning(N_FFT + 1)[:-1])
WIN_ZP = np.hanning(N_FFT + 1)[:-1]

F0_MIN = 65.0
F0_MAX = 360.0
N_F0 = 144
LOG_F0_MIN = np.log2(F0_MIN)
LOG_F0_STEP = (np.log2(F0_MAX) - LOG_F0_MIN) / (N_F0 - 1)
F0_GRID = 2.0 ** (LOG_F0_MIN + np.arange(N_F0) * LOG_F0_STEP)

def compute_if_hz(Z, hop=HOP, n_fft=N_FFT, sr=SR):
    # Z: (F, T) complex
    F, T = Z.shape
    bin_hz = sr / n_fft
    omega_nom = 2.0 * np.pi * np.arange(F)[:, None] * hop / n_fft
    dphi = np.zeros((F, T), dtype=np.float64)
    if T > 1:
        cross = Z[:, 1:] * np.conj(Z[:, :-1])
        dp = np.angle(cross) - omega_nom
        dp = (dp + np.pi) % (2.0 * np.pi) - np.pi
        dphi[:, 1:] = dp
        dphi[:, 0] = dp[:, 0]
    f_inst = (np.arange(F)[:, None] + dphi * (n_fft / (2.0 * np.pi * hop))) * bin_hz
    return np.clip(f_inst, 0.0, sr / 2.0).T  # (T, F)

# Also compute clean single-speaker frame F0 for ground-truth training labels
# Uses combined normalized autocorrelation + odd/even octave check + energy gate
@numba.njit(cache=True)
def _clean_f0_single(x_pad, n_frames, sr=8000, n_fft=512, hop=128):
    f0 = np.zeros(n_frames, dtype=np.float64)
    v = np.zeros(n_frames, dtype=np.float64)
    min_lag = sr // 360
    max_lag = sr // 65
    win = np.hanning(n_fft)
    # Peak RMS of utterance for adaptive silence gate
    e_arr = np.zeros(n_frames, dtype=np.float64)
    for t in range(n_frames):
        st = t * hop
        s = 0.0
        for i in range(n_fft):
            val = x_pad[st + i]
            s += val * val
        e_arr[t] = s / n_fft
    e_max = 0.0
    for t in range(n_frames):
        if e_arr[t] > e_max:
            e_max = e_arr[t]
    e_thr = max(e_max * 5e-4, 1e-8)

    fw = np.empty(n_fft, dtype=np.float64)
    ac = np.empty(max_lag + 2, dtype=np.float64)
    for t in range(n_frames):
        if e_arr[t] < e_thr:
            continue
        st = t * hop
        for i in range(n_fft):
            fw[i] = x_pad[st + i] * win[i]
        # Windowed autocorrelation normalization (corrects lag bias!)
        ac0 = 0.0
        for i in range(n_fft):
            ac0 += fw[i] * fw[i]
        if ac0 < 1e-12:
            continue
        best_v = -1.0
        best_lag = 0
        for lag in range(min_lag, max_lag + 1):
            s = 0.0
            for i in range(n_fft - lag):
                s += fw[i] * fw[i + lag]
            # Mild unbiased energy denominator: sqrt(e1*e2) -> YIN-like clarity!
            e1 = 0.0; e2 = 0.0
            for i in range(n_fft - lag):
                e1 += fw[i] * fw[i]
                e2 += fw[i + lag] * fw[i + lag]
            val = s / (np.sqrt(e1 * e2) + 1e-12)
            ac[lag] = val
            if val > best_v:
                best_v = val
                best_lag = lag
        # Prefer shortest lag (highest F0 = avoid sub-harmonic octave drop!) with val >= 0.88 * best_v
        chosen = best_lag
        if best_v > 0.42:
            for lag in range(min_lag, best_lag):
                # Local peak
                if lag > min_lag and lag < max_lag and ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1]:
                    if ac[lag] >= 0.90 * best_v:
                        # Check lag is near integer divisor of best_lag
                        ratio = float(best_lag) / float(lag)
                        if abs(ratio - np.round(ratio)) < 0.08:
                            chosen = lag
                            break
            dk = 0.0
            if chosen > min_lag and chosen < max_lag:
                a = ac[chosen - 1]; b = ac[chosen]; c = ac[chosen + 1]
                denom = a - 2.0 * b + c
                if abs(denom) > 1e-9:
                    dk = max(-0.5, min(0.5, 0.5 * (a - c) / denom))
            f0[t] = sr / (chosen + dk)
            v[t] = ac[chosen]
    return f0, v

def extract_clean_f0_utterance(x):
    pad = N_FFT // 2
    # Match scipy stft boundary='zeros', padded=True frame count
    _, _, Z = stft(x, fs=SR, window=WIN_ANA, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_FFT, boundary='zeros', padded=True)
    n_fr = Z.shape[1]
    xp = np.pad(x, (pad, pad + N_FFT + HOP))
    return _clean_f0_single(xp, n_fr, SR, N_FFT, HOP)

# Fast IF-consistent harmonic salience per frame (uses N_ZP=1024 FFT + f_inst from N_ZP!)
@numba.njit(cache=True)
def compute_salience_if_frame(mag_zp, f_inst_zp, f0_grid, zp_bin_hz, n_harm_max=20):
    nf = f0_grid.shape[0]
    F = mag_zp.shape[0]
    sal_if = np.zeros(nf, dtype=np.float64)
    sal_mag = np.zeros(nf, dtype=np.float64)
    sal_log = np.zeros(nf, dtype=np.float64)
    nyq = (F - 1) * zp_bin_hz - 16.0
    msum = 0.0
    total_p = 0.0
    for b in range(F):
        msum += mag_zp[b]
        total_p += mag_zp[b] * mag_zp[b]
    mfloor = (msum / F) * 0.25 + 1e-8
    if total_p < 1e-10:
        return sal_if, sal_mag, sal_log

    # Note: Hann window of length 512 in 1024 FFT has main lobe half-width ~ +-2.0 zp-bins (+-15.6 Hz)
    for i in range(nf):
        f0 = f0_grid[i]
        h_if = 0.0; h_mag = 0.0; h_log = 0.0; v_log = 0.0; w_s = 0.0; wp_s = 0.0
        for k in range(1, n_harm_max + 1):
            fk = k * f0
            if fk >= nyq:
                break
            bc = fk / zp_bin_hz
            bi = int(np.round(bc))
            if bi < 1 or bi >= F - 1:
                break
            # Find local peak in [bi-2, bi+2] (slightly wider tolerance for high-order harmonics / drift)
            lo = max(0, bi - 2)
            hi = min(F - 1, bi + 2)
            pk = 0.0
            pb = bi
            for b in range(lo, hi + 1):
                if mag_zp[b] > pk:
                    pk = mag_zp[b]; pb = b
            # Valley at (k - 0.5) * f0
            bv = int(np.round((k - 0.5) * f0 / zp_bin_hz))
            vl = mag_zp[bv]
            if bv >= 1 and mag_zp[bv - 1] < vl: vl = mag_zp[bv - 1]
            if bv + 1 < F and mag_zp[bv + 1] < vl: vl = mag_zp[bv + 1]
            # IF consistency: how close is f_inst_zp[pb] to k * f0?
            fi = f_inst_zp[pb]
            bw = 8.0 + 1.5 * k  # slightly wider tolerance at high harmonics
            if_err = (fi - fk) / bw
            if_coh = np.exp(-0.5 * if_err * if_err)
            # Energy weight + decay on higher harmonics
            w = 1.0 / (1.0 + 0.07 * (k - 1))
            lp_pk = np.log1p(pk / mfloor)
            lp_vl = np.log1p(vl / mfloor)
            # Note: penalize peak below valley slightly
            h_if += w * lp_pk * (0.20 + 0.80 * if_coh)
            h_log += w * lp_pk
            v_log += w * lp_vl
            # Power-weighted (strong harmonics in 0-1200 Hz dominate!)
            wp = 1.0 / (1.0 + 0.05 * (k - 1))
            h_mag += wp * pk * pk * (0.25 + 0.75 * if_coh)
            w_s += w
            wp_s += wp
        if w_s > 0.0:
            # Penalize sub-harmonics via divisor w_s ** 0.45 and valley subtraction!
            sal_if[i] = (h_if - 0.65 * v_log) / (w_s ** 0.45 + 1e-6)
            sal_log[i] = (h_log - 0.70 * v_log) / (w_s ** 0.45 + 1e-6)
            sal_mag[i] = h_mag / (total_p * (wp_s ** 0.25) + 1e-12)
    return sal_if, sal_mag, sal_log

# Fast exact harmonic least-squares projection + residual subtraction in TIME DOMAIN!
# Given windowed frame x_w (length N_FFT) and pitch f0, solves regularized normal equations
# for harmonic amplitudes (a_k, b_k) using cosine/sine basis, subtracts exact harmonic component!
@numba.njit(cache=True)
def subtract_harmonics_ls(x_fr, win, f0, sr=8000, max_harm=22, max_freq=3800.0, ridge=1e-3):
    N = x_fr.shape[0]
    K = min(max_harm, int(max_freq / f0))
    if K <= 0:
        return x_fr.copy(), np.zeros(N, dtype=np.float64), 0.0
    M = 2 * K
    xw = x_fr * win
    total_e = 0.0
    for n in range(N):
        total_e += xw[n] * xw[n]
    if total_e < 1e-12:
        return x_fr.copy(), np.zeros(N, dtype=np.float64), 0.0

    # Notice: for Hann/sqrt-Hann window of length 512 (64 ms), harmonics spaced by >= 65 Hz (>= 4.1 bins)
    # are ALMOST ORTHOGONAL (<1% cross-correlation)! So we can solve per-harmonic (2x2) with
    # 1 step of Gauss-Seidel? Even better: direct exact 2K x 2K normal equations for small K<=20
    # OR exact diagonal-scaled (fast!) — wait: 2x2 per harmonic is 20x faster and accurate!
    # Wait: in a single-pitch solve, harmonics are >= 65 Hz apart (>4 bins!). Cross-terms < 0.002!
    # Let's do exact per-harmonic 2x2 solve on xw, synthesize weighted harmonic, subtract!
    # (For TWO simultaneous pitches, we DO solve the FULL joint cross-coupled system!)
    h_sig = np.zeros(N, dtype=np.float64)
    w0 = 2.0 * np.pi * f0 / sr
    half = 0.5 * (N - 1)
    # Weight vector w2 = win^2 for weighted LS (matches STFT window directly!)
    res = x_fr.copy()
    for k in range(1, K + 1):
        wk = k * w0
        cc = 0.0; ss = 0.0; cs = 0.0; yc = 0.0; ys = 0.0
        for n in range(N):
            t = n - half
            c = np.cos(wk * t)
            s = np.sin(wk * t)
            ww = win[n] * win[n]
            xv = x_fr[n] * ww
            cc += c * c * ww
            ss += s * s * ww
            cs += c * s * ww
            yc += xv * c
            ys += xv * s
        cc += ridge; ss += ridge
        det = cc * ss - cs * cs
        if det > 1e-12:
            a = (ss * yc - cs * ys) / det
            b = (-cs * yc + cc * ys) / det
            for n in range(N):
                t = n - half
                val = a * np.cos(wk * t) + b * np.sin(wk * t)
                h_sig[n] += val
                res[n] -= val
    # Energy explained
    h_e = 0.0
    for n in range(N):
        hw = h_sig[n] * win[n]
        h_e += hw * hw
    return res, h_sig, h_e / (total_e + 1e-12)

# Fast Joint 2-pitch harmonic linear solve (computes harmonic power spectra P1(f), P2(f) AND separated time frames!)
@numba.njit(cache=True)
def joint_two_pitch_ls(x_fr, win, f1, f2, sr=8000, max_harm=22, max_freq=3800.0, ridge=1e-2):
    N = x_fr.shape[0]
    K1 = min(max_harm, int(max_freq / f1)) if f1 > 0.0 else 0
    K2 = min(max_harm, int(max_freq / f2)) if f2 > 0.0 else 0
    if K1 == 0 and K2 == 0:
        return np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64), np.zeros(2), np.zeros(2)
    M = 2 * (K1 + K2)
    # Build basis matrix B (N, M) for active harmonics up to max_harm
    # For N=512, M<=88: normal matrix is 88x88 max!
    # Wait: compute normal equations G = B^T diag(w^2) B directly in frequency/time!
    # Note: for a symmetric window w(t), <cos(wa t), sin(wb t)>_w == 0!!
    # So cosine block (K1+K2) and sine block (K1+K2) DECOUPLE EXACTLY (2x half-size = 4x faster!!)!
    Kt = K1 + K2
    freqs = np.empty(Kt, dtype=np.float64)
    for k in range(K1):
        freqs[k] = (k + 1) * f1
    for k in range(K2):
        freqs[K1 + k] = (k + 1) * f2
    w_arr = 2.0 * np.pi * freqs / sr

    # Precompute win^2 and cos/sin
    half = 0.5 * (N - 1)
    # Only build G entries where |fa - fb| < 65 Hz (Hann main lobe width = +-31 Hz, sidelobes tiny!)
    Gc = np.zeros((Kt, Kt), dtype=np.float64)
    Gs = np.zeros((Kt, Kt), dtype=np.float64)
    rc = np.zeros(Kt, dtype=np.float64)
    rs = np.zeros(Kt, dtype=np.float64)
    ww = win * win
    # Compute basis vectors
    C = np.empty((Kt, N), dtype=np.float64)
    S = np.empty((Kt, N), dtype=np.float64)
    for i in range(Kt):
        wi = w_arr[i]
        rci = 0.0; rsi = 0.0
        for n in range(N):
            ang = wi * (n - half)
            cv = np.cos(ang); sv = np.sin(ang)
            C[i, n] = cv; S[i, n] = sv
            xw = x_fr[n] * ww[n]
            rci += xw * cv
            rsi += xw * sv
        rc[i] = rci; rs[i] = rsi
    for i in range(Kt):
        for j in range(i, Kt):
            if i == j or abs(freqs[i] - freqs[j]) < 75.0:
                sc_v = 0.0; ss_v = 0.0
                for n in range(N):
                    sc_v += C[i, n] * C[j, n] * ww[n]
                    ss_v += S[i, n] * S[j, n] * ww[n]
                Gc[i, j] = sc_v; Gc[j, i] = sc_v
                Gs[i, j] = ss_v; Gs[j, i] = ss_v
        # Slightly stronger ridge at high frequencies (prior decays naturally!)
        reg_i = ridge * (1.0 + 0.0005 * freqs[i])
        Gc[i, i] += reg_i
        Gs[i, i] += reg_i
    ac = np.linalg.solve(Gc, rc)
    as_ = np.linalg.solve(Gs, rs)
    h1 = np.zeros(N, dtype=np.float64)
    h2 = np.zeros(N, dtype=np.float64)
    for k in range(K1):
        a = ac[k]; b = as_[k]
        for n in range(N):
            h1[n] += a * C[k, n] + b * S[k, n]
    for k in range(K2):
        a = ac[K1 + k]; b = as_[K1 + k]
        for n in range(N):
            h2[n] += a * C[K1 + k, n] + b * S[K1 + k, n]
    # Compute power of each harmonic for speaker 1 and 2
    e1 = 0.0; e2 = 0.0
    for k in range(K1):
        e1 += ac[k] * ac[k] + as_[k] * as_[k]
    for k in range(K2):
        e2 += ac[K1 + k] * ac[K1 + k] + as_[K1 + k] * as_[K1 + k]
    out_e = np.array([e1, e2])
    return h1, h2, out_e, np.array([float(K1), float(K2)])

# Extract candidate-pitch features for Peak-Pitch Verifier ExtraTrees!
# Returns (n_cand, 28) features for a list of candidate f0 values on a frame!
@numba.njit(cache=True)
def _cand_pitch_features(mag_zp, f_inst_zp, sal_if, sal_mag, sal_log,
                         cands, total_e, zp_bin_hz, f0_grid, log_f0_min, log_f0_step):
    nc = cands.shape[0]
    nf = f0_grid.shape[0]
    F = mag_zp.shape[0]
    nyq = (F - 1) * zp_bin_hz - 16.0
    out = np.zeros((nc, 34), dtype=np.float32)

    # Frame maxes for relative normalization
    mx_if = -1e9; mx_mag = -1e9; mx_log = -1e9
    for i in range(nf):
        if sal_if[i] > mx_if: mx_if = sal_if[i]
        if sal_mag[i] > mx_mag: mx_mag = sal_mag[i]
        if sal_log[i] > mx_log: mx_log = sal_log[i]
    msum = 0.0
    for b in range(F): msum += mag_zp[b]
    mfloor = (msum / F) * 0.2 + 1e-8

    def _lookup(arr, fval):
        if fval < f0_grid[0] or fval > f0_grid[nf - 1]:
            return -1.0
        ii = int(np.round((np.log2(fval) - log_f0_min) / log_f0_step))
        if ii < 0: ii = 0
        elif ii >= nf: ii = nf - 1
        return arr[ii]

    for c in range(nc):
        f0 = cands[c]
        ii = int(np.round((np.log2(f0) - log_f0_min) / log_f0_step))
        if ii < 0: ii = 0
        elif ii >= nf: ii = nf - 1
        s_if = sal_if[ii]; s_mg = sal_mag[ii]; s_lg = sal_log[ii]
        j = 0
        out[c, j] = f0; j += 1
        out[c, j] = s_if; j += 1
        out[c, j] = s_if - mx_if; j += 1
        out[c, j] = s_mg; j += 1
        out[c, j] = s_mg - mx_mag; j += 1
        out[c, j] = s_lg; j += 1
        out[c, j] = s_lg - mx_log; j += 1
        out[c, j] = np.log(total_e + 1e-12); j += 1
        # Octave / sub-octave / fifth salience checks (CRITICAL anti-octave features!)
        out[c, j] = _lookup(sal_if, f0 * 2.0) - s_if; j += 1
        out[c, j] = _lookup(sal_if, f0 * 0.5) - s_if; j += 1
        out[c, j] = _lookup(sal_if, f0 * 3.0) - s_if; j += 1
        out[c, j] = _lookup(sal_if, f0 / 3.0) - s_if; j += 1
        out[c, j] = _lookup(sal_if, f0 * 1.5) - s_if; j += 1
        out[c, j] = _lookup(sal_if, f0 / 1.5) - s_if; j += 1
        out[c, j] = _lookup(sal_mag, f0 * 2.0) - s_mg; j += 1
        out[c, j] = _lookup(sal_mag, f0 * 0.5) - s_mg; j += 1
        # Odd vs Even harmonic energy ratio + first 6 harmonics magnitude & IF error!
        e_odd = 0.0; e_even = 0.0; e_val = 0.0
        n_hit = 0.0; n_tot = 0.0
        for k in range(1, 13):
            fk = k * f0
            if fk >= nyq: break
            n_tot += 1.0
            bc = int(np.round(fk / zp_bin_hz))
            lo = max(0, bc - 2); hi = min(F - 1, bc + 2)
            pk = 0.0; pb = bc
            for b in range(lo, hi + 1):
                if mag_zp[b] > pk: pk = mag_zp[b]; pb = b
            bv = int(np.round((k - 0.5) * f0 / zp_bin_hz))
            vl = mag_zp[bv]
            if bv >= 1 and mag_zp[bv - 1] < vl: vl = mag_zp[bv - 1]
            if bv + 1 < F and mag_zp[bv + 1] < vl: vl = mag_zp[bv + 1]
            if pk > 2.2 * vl: n_hit += 1.0
            if k % 2 == 1: e_odd += pk * pk
            else: e_even += pk * pk
            e_val += vl * vl
            if k <= 6:
                out[c, j] = np.log1p(pk / mfloor) - np.log1p(vl / mfloor); j += 1
                err_hz = abs(f_inst_zp[pb] - fk)
                out[c, j] = min(err_hz / 25.0, 2.0); j += 1
        # Pad if fewer than 6 harmonics fit
        while j < 28:
            out[c, j] = 0.0; j += 1
        out[c, j] = np.log((e_odd + 1e-10) / (e_even + 1e-10)); j += 1
        out[c, j] = np.log((e_odd + e_even + 1e-10) / (e_val + 1e-10)); j += 1
        out[c, j] = n_hit / max(n_tot, 1.0); j += 1
        out[c, j] = float(c); j += 1  # peak rank
        # Energy in f0 itself relative to total_e
        b1 = min(F - 1, max(0, int(np.round(f0 / zp_bin_hz))))
        p1 = max(mag_zp[max(0, b1 - 1)], max(mag_zp[b1], mag_zp[min(F - 1, b1 + 1)]))
        out[c, j] = (p1 * p1) / (total_e + 1e-12); j += 1
        # Local peak sharpness (sal_if[i] - mean(neighbors i±2))
        il = max(0, ii - 2); ir = min(nf - 1, ii + 2)
        out[c, j] = s_if - 0.5 * (sal_if[il] + sal_if[ir]); j += 1
    return out

@numba.njit(cache=True)
def find_top_sal_peaks(sal, f0_grid, max_peaks=8, min_sep_st=1.0):
    nf = sal.shape[0]
    cand_i = []
    cand_v = []
    for i in range(nf):
        l = sal[i - 1] if i > 0 else -1e9
        r = sal[i + 1] if i < nf - 1 else -1e9
        if sal[i] >= l and sal[i] >= r and sal[i] > 0.0:
            cand_i.append(i)
            cand_v.append(sal[i])
    m = len(cand_i)
    used = np.zeros(m, dtype=np.int8)
    out = np.zeros(max_peaks, dtype=np.float64)
    n_out = 0
    min_d = min_sep_st / 12.0
    for _ in range(max_peaks):
        best = -1e9; bi = -1
        for k in range(m):
            if used[k] == 0 and cand_v[k] > best:
                best = cand_v[k]; bi = k
        if bi < 0:
            break
        fval = f0_grid[cand_i[bi]]
        out[n_out] = fval
        n_out += 1
        used[bi] = 1
        lfb = np.log2(fval)
        for k in range(m):
            if used[k] == 0 and abs(np.log2(f0_grid[cand_i[k]]) - lfb) < min_d:
                used[k] = 1
    return out[:n_out]

def frame_stft_zp(x):
    _, _, Z_zp = stft(x, fs=SR, window=WIN_ZP, nperseg=N_FFT, noverlap=N_FFT-HOP, nfft=N_ZP, boundary='zeros', padded=True)
    mag_zp = np.abs(Z_zp).T.astype(np.float64)
    f_inst_zp = compute_if_hz(Z_zp, hop=HOP, n_fft=N_ZP, sr=SR)
    return mag_zp, f_inst_zp

def refine_f0_if(f0_coarse, mag_zp, f_inst_zp):
    # Refine pitch to sub-Hz using weighted harmonic f_inst / k median!
    F = mag_zp.shape[0]
    ests = []
    wts = []
    for k in range(1, 9):
        fk = k * f0_coarse
        if fk >= SR / 2 - 30: break
        bc = int(np.round(fk / ZP_BIN_HZ))
        lo = max(0, bc - 2); hi = min(F - 1, bc + 2)
        pb = lo + int(np.argmax(mag_zp[lo:hi + 1]))
        fi = f_inst_zp[pb]
        if abs(fi - fk) < 0.04 * fk:
            ests.append(fi / k)
            wts.append(float(mag_zp[pb]))
    if not ests:
        return f0_coarse
    # Weighted median
    order = np.argsort(ests)
    wts = np.array(wts)[order]
    ests = np.array(ests)[order]
    cs = np.cumsum(wts)
    idx = int(np.searchsorted(cs, 0.5 * cs[-1]))
    return float(ests[min(idx, len(ests) - 1)])

def test_extract_and_train():
    sys.path.insert(0, '/work')
    import eval_utils
    t0 = time.time()
    tr_rows = eval_utils.load_split_rows('/data/train')
    dev_rows = eval_utils.load_split_rows('/data/dev')
    idx100 = eval_utils.get_dev_subset_indices(3000, 100, seed=42)

    # Warm up numba
    xd = np.random.default_rng(0).normal(0, 0.04, 16000)
    mz, fiz = frame_stft_zp(xd)
    s1_, s2_, s3_ = compute_salience_if_frame(mz[0], fiz[0], F0_GRID, ZP_BIN_HZ)
    cp = find_top_sal_peaks(s1_, F0_GRID, 8, 1.0)
    if len(cp) > 0:
        _ = _cand_pitch_features(mz[0], fiz[0], s1_, s2_, s3_, cp, 1.0, ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP)
        _ = subtract_harmonics_ls(xd[:512], WIN_ANA, cp[0])
    _ = extract_clean_f0_utterance(xd)

    # Train 2-stage Pitch Verifier ExtraTrees on 600 train mixtures (Pass 1 on mix, Pass 2 on residual!)
    rng = np.random.default_rng(0)
    X1_l, y1_l = [], []
    X2_l, y2_l = [], []
    pad = N_FFT // 2
    for ri, row in enumerate(tr_rows[:500]):
        fn = row[0]
        m, _ = sf.read(f'/data/train/input/{fn}', dtype='float64')
        s1, _ = sf.read(f'/data/train/s1/{fn}', dtype='float64')
        s2, _ = sf.read(f'/data/train/s2/{fn}', dtype='float64')
        sc = (0.04 * np.sqrt(2.0)) / np.sqrt(np.mean(m * m) + 1e-12)
        mn = m * sc; s1n = s1 * sc; s2n = s2 * sc
        f1_t, v1_t = extract_clean_f0_utterance(s1n)
        f2_t, v2_t = extract_clean_f0_utterance(s2n)
        mag_zp, fi_zp = frame_stft_zp(mn)
        n_fr = mag_zp.shape[0]
        # Sample 25 frames per mixture
        f_idx = rng.choice(n_fr, min(25, n_fr), replace=False)
        mp = np.pad(mn, (pad, pad + N_FFT + HOP))
        for t in f_idx:
            fr = mp[t * HOP : t * HOP + N_FFT]
            te = float(np.mean((fr * WIN_ANA) ** 2))
            if te < 1e-8: continue
            sal_if, sal_mg, sal_lg = compute_salience_if_frame(mag_zp[t], fi_zp[t], F0_GRID, ZP_BIN_HZ)
            cands = find_top_sal_peaks(sal_if, F0_GRID, 6, 1.0)
            if len(cands) == 0: continue
            ft = _cand_pitch_features(mag_zp[t], fi_zp[t], sal_if, sal_mg, sal_lg, cands, te, ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP)
            # Label 1 if matches either true F0 within 4.5%
            ys = np.zeros(len(cands), dtype=np.float32)
            for ci, fc in enumerate(cands):
                hit = False
                if f1_t[t] > 0 and abs(fc / f1_t[t] - 1.0) < 0.045: hit = True
                if f2_t[t] > 0 and abs(fc / f2_t[t] - 1.0) < 0.045: hit = True
                ys[ci] = 1.0 if hit else 0.0
            X1_l.append(ft); y1_l.append(ys)

            # Residual pass: subtract whichever TRUE pitch matches best (or top cand!)
            # Simulates exact inference where Stage-1 picked best peak and subtracted it!
            # Use oracle best hit during training? No, better use best positive if exists, else top cand!
            pos_idx = np.where(ys > 0.5)[0]
            if len(pos_idx) > 0:
                f_sub = refine_f0_if(cands[pos_idx[0]], mag_zp[t], fi_zp[t])
                # Remaining true F0 is the OTHER one
                if f1_t[t] > 0 and abs(f_sub / f1_t[t] - 1.0) < 0.06:
                    f_rem = f2_t[t]
                else:
                    f_rem = f1_t[t]
                res_fr, _, _ = subtract_harmonics_ls(fr, WIN_ANA, f_sub, SR, 22, 3800.0, 1e-3)
                # Compute ZP FFT of residual frame (fast single 1024-rfft!)
                rw = res_fr * WIN_ZP
                Rz = np.fft.rfft(rw, n=N_ZP)
                rmag = np.abs(Rz)
                # Use mixture f_inst for clean uncolliding bins (since residual phase derivative needs prev frame)
                rsal_if, rsal_mg, rsal_lg = compute_salience_if_frame(rmag, fi_zp[t], F0_GRID, ZP_BIN_HZ)
                # Suppress neighborhood of f_sub
                for ii in range(N_F0):
                    if abs(np.log2(F0_GRID[ii] / f_sub)) < (1.0 / 12.0):
                        rsal_if[ii] = -1e9
                rcands = find_top_sal_peaks(rsal_if, F0_GRID, 5, 1.0)
                if len(rcands) > 0:
                    rte = float(np.mean((res_fr * WIN_ANA) ** 2))
                    rft = _cand_pitch_features(rmag, fi_zp[t], rsal_if, rsal_mg, rsal_lg, rcands, rte, ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP)
                    # Add ratio residual_energy / total_energy? Just keep same feature dim & append te_ratio!
                    r_extra = np.full((len(rcands), 1), rte / (te + 1e-12), dtype=np.float32)
                    rft2 = np.hstack([rft, r_extra])
                    rys = np.array([1.0 if (f_rem > 0 and abs(rc / f_rem - 1.0) < 0.045) else 0.0 for rc in rcands], dtype=np.float32)
                    X2_l.append(rft2); y2_l.append(rys)

    X1 = np.vstack(X1_l); y1 = np.concatenate(y1_l)
    X2 = np.vstack(X2_l); y2 = np.concatenate(y2_l)
    print(f"Built pitch-verifier data: X1={X1.shape} (pos={y1.mean():.3f}), X2={X2.shape} (pos={y2.mean():.3f}) in {time.time()-t0:.1f}s")

    et1 = ExtraTreesRegressor(n_estimators=80, max_depth=20, min_samples_leaf=4, max_features=0.5, n_jobs=4, random_state=0).fit(X1, y1)
    et2 = ExtraTreesRegressor(n_estimators=80, max_depth=20, min_samples_leaf=4, max_features=0.5, n_jobs=4, random_state=1).fit(X2, y2)
    print(f"Fitted et1 & et2 in {time.time()-t0:.1f}s")

    # Benchmark recall / precision / octave error on dev100 (NO temporal smoothing yet!)
    t1 = time.time()
    n_true = 0; n_hit5 = 0; n_oct = 0; n_pred = 0; n_pred_tp = 0
    n_true_both = 0; n_hit_both = 0
    for i in idx100:
        r = dev_rows[i]; fn = r[0]
        m, _ = sf.read(f'/data/dev/input/{fn}', dtype='float64')
        s1, _ = sf.read(f'/data/dev/s1/{fn}', dtype='float64')
        s2, _ = sf.read(f'/data/dev/s2/{fn}', dtype='float64')
        sc = (0.04 * np.sqrt(2.0)) / np.sqrt(np.mean(m * m) + 1e-12)
        mn = m * sc; s1n = s1 * sc; s2n = s2 * sc
        f1_t, _ = extract_clean_f0_utterance(s1n)
        f2_t, _ = extract_clean_f0_utterance(s2n)
        mag_zp, fi_zp = frame_stft_zp(mn)
        mp = np.pad(mn, (pad, pad + N_FFT + HOP))
        n_fr = mag_zp.shape[0]
        # Batch predict Pass 1
        cands_all, ft1_all, off1 = [], [], [0]
        sals_cache = []
        tes = np.zeros(n_fr)
        for t in range(n_fr):
            fr = mp[t * HOP : t * HOP + N_FFT]
            te = float(np.mean((fr * WIN_ANA) ** 2))
            tes[t] = te
            if te < 1e-8:
                cands_all.append(np.zeros(0)); sals_cache.append(None); off1.append(off1[-1]); continue
            s_if, s_mg, s_lg = compute_salience_if_frame(mag_zp[t], fi_zp[t], F0_GRID, ZP_BIN_HZ)
            cs = find_top_sal_peaks(s_if, F0_GRID, 6, 1.0)
            cands_all.append(cs)
            sals_cache.append((s_if, s_mg, s_lg))
            if len(cs) > 0:
                ft1_all.append(_cand_pitch_features(mag_zp[t], fi_zp[t], s_if, s_mg, s_lg, cs, te, ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP))
                off1.append(off1[-1] + len(cs))
            else:
                off1.append(off1[-1])
        p1_all = et1.predict(np.vstack(ft1_all)) if ft1_all else np.zeros(0)

        # Pass 2: subtract top Pass-1 pitch (if prob > 0.35), detect residual pitch!
        pf1 = np.zeros(n_fr); pf2 = np.zeros(n_fr)
        ft2_all, rcands_all, off2 = [], [], [0]
        for t in range(n_fr):
            a, b = off1[t], off1[t + 1]
            if a == b:
                rcands_all.append(np.zeros(0)); off2.append(off2[-1]); continue
            probs = p1_all[a:b]
            best = int(np.argmax(probs))
            if probs[best] < 0.35:
                rcands_all.append(np.zeros(0)); off2.append(off2[-1]); continue
            f_a = refine_f0_if(cands_all[t][best], mag_zp[t], fi_zp[t])
            pf1[t] = f_a
            fr = mp[t * HOP : t * HOP + N_FFT]
            res_fr, _, _ = subtract_harmonics_ls(fr, WIN_ANA, f_a, SR, 22, 3800.0, 1e-3)
            rmag = np.abs(np.fft.rfft(res_fr * WIN_ZP, n=N_ZP))
            rs_if, rs_mg, rs_lg = compute_salience_if_frame(rmag, fi_zp[t], F0_GRID, ZP_BIN_HZ)
            for ii in range(N_F0):
                if abs(np.log2(F0_GRID[ii] / f_a)) < (1.0 / 12.0):
                    rs_if[ii] = -1e9
            rcs = find_top_sal_peaks(rs_if, F0_GRID, 5, 1.0)
            rcands_all.append(rcs)
            if len(rcs) > 0:
                rte = float(np.mean((res_fr * WIN_ANA) ** 2))
                rft = _cand_pitch_features(rmag, fi_zp[t], rs_if, rs_mg, rs_lg, rcs, rte, ZP_BIN_HZ, F0_GRID, LOG_F0_MIN, LOG_F0_STEP)
                r_extra = np.full((len(rcs), 1), rte / (tes[t] + 1e-12), dtype=np.float32)
                ft2_all.append(np.hstack([rft, r_extra]))
                off2.append(off2[-1] + len(rcs))
            else:
                off2.append(off2[-1])
        p2_all = et2.predict(np.vstack(ft2_all)) if ft2_all else np.zeros(0)
        for t in range(n_fr):
            a, b = off2[t], off2[t + 1]
            if a < b:
                probs = p2_all[a:b]
                best = int(np.argmax(probs))
                if probs[best] >= 0.40:
                    pf2[t] = rcands_all[t][best]

        # Score against true f1_t, f2_t!
        for t in range(n_fr):
            trues = [x for x in (f1_t[t], f2_t[t]) if x > 0]
            preds = [x for x in (pf1[t], pf2[t]) if x > 0]
            for ft_ in trues:
                n_true += 1
                err_min = 999.0; oct_e = False
                for fp in preds:
                    rr = fp / ft_
                    err_min = min(err_min, abs(rr - 1.0))
                    if abs(rr - 0.5) < 0.08 or abs(rr - 2.0) < 0.12: oct_e = True
                if err_min < 0.05: n_hit5 += 1
                elif oct_e: n_oct += 1
            for fp in preds:
                n_pred += 1
                if any(abs(fp / ft_ - 1.0) < 0.05 for ft_ in trues):
                    n_pred_tp += 1
            if len(trues) == 2:
                n_true_both += 1
                if len(preds) == 2:
                    d1 = abs(preds[0]/trues[0]-1)<0.05 and abs(preds[1]/trues[1]-1)<0.05
                    d2 = abs(preds[1]/trues[0]-1)<0.05 and abs(preds[0]/trues[1]-1)<0.05
                    if d1 or d2: n_hit_both += 1
    dt = time.time() - t1
    print(f"dev100 multipitch (NO temporal tracking yet!): {dt:.1f}s ({dt/100*1000:.0f}ms/utt)")
    print(f"  Recall(<5%)={n_hit5/n_true:.3f} (vs MVP 0.588!), OctaveErr={n_oct/n_true:.3f} (vs MVP 0.144!), Precision={n_pred_tp/max(n_pred,1):.3f}")
    print(f"  Both-voiced exact-pair hit={n_hit_both/max(n_true_both,1):.3f}")

if __name__ == '__main__':
    test_extract_and_train()
