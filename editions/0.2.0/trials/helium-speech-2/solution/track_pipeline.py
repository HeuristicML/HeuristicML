import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import time
import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment
from dsp_utils import SR, periodic_hann, hann_window_deriv, remove_dc, make_mel_fb, make_dct_matrix

N_FFT = 512
HOP = 128
FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
WIN_H = periodic_hann(N_FFT)
WIN_DH = hann_window_deriv(N_FFT) * SR
WIN_A = np.sqrt(periodic_hann(N_FFT) + 1e-12)
W2 = WIN_A * WIN_A
T_VEC = (np.arange(N_FFT) - N_FFT / 2.0) / SR
T_NORM = T_VEC / (N_FFT / (2.0 * SR))

N_F0 = 128
F0_GRID = 65.0 * (2.0 ** (np.arange(N_F0) * (np.log2(380.0 / 65.0) / (N_F0 - 1))))
LOG_F0_GRID = np.log(F0_GRID)

N_MELS_SPK = 24
N_MFCC_SPK = 19
FB_SPK, FB_SPK_AVG, _ = make_mel_fb(N_MELS_SPK, N_FFT, SR, fmin=80.0, fmax=3400.0)
DCT_SPK = make_dct_matrix(N_MFCC_SPK + 1, N_MELS_SPK)[1:, :]

def pad_audio(x):
    x = remove_dc(x)
    pad = N_FFT
    xp = np.pad(x, (pad, pad), mode='constant')
    rem = (len(xp) - N_FFT) % HOP
    if rem:
        xp = np.pad(xp, (0, HOP - rem), mode='constant')
    return xp, pad, len(x)

def compute_stft_and_if_padded(xp):
    frames = np.lib.stride_tricks.sliding_window_view(xp, N_FFT)[::HOP]
    X = np.fft.rfft(frames * WIN_H[None, :], n=N_FFT, axis=1).T
    X_dh = np.fft.rfft(frames * WIN_DH[None, :], n=N_FFT, axis=1).T
    mag2 = X.real * X.real + X.imag * X.imag + 1e-20
    im_ratio = (X_dh.imag * X.real - X_dh.real * X.imag) / mag2
    f_if = FREQS[:, None] - im_ratio / (2.0 * np.pi)
    df_bin = SR / N_FFT
    f_if = np.where(np.abs(f_if - FREQS[:, None]) < 1.5 * df_bin, f_if, FREQS[:, None])
    return np.sqrt(mag2), f_if

@njit(cache=False, fastmath=True)
def extract_peaks_all(mag, f_if, freqs, max_f=2600.0, max_pk=64):
    F, T = mag.shape
    pk_f = np.zeros((T, max_pk), dtype=np.float64)
    pk_a = np.zeros((T, max_pk), dtype=np.float64)
    pk_n = np.zeros(T, dtype=np.int32)
    e_fr = np.zeros(T, dtype=np.float64)
    e_max = 1e-20
    for t in range(T):
        es = 0.0
        for b in range(F):
            es += mag[b, t] * mag[b, t]
        e_fr[t] = es
        if es > e_max:
            e_max = es
    for t in range(T):
        if e_fr[t] < 3e-5 * e_max:
            continue
        mx = 0.0
        for b in range(2, F - 2):
            if freqs[b] > max_f:
                break
            if mag[b, t] > mx:
                mx = mag[b, t]
        if mx < 1e-10:
            continue
        thr = 0.012 * mx
        n = 0
        for b in range(2, F - 2):
            if freqs[b] > max_f:
                break
            m = mag[b, t]
            if m > thr and m >= mag[b - 1, t] and m >= mag[b + 1, t]:
                fi = f_if[b, t]
                if fi >= 52.0 and fi <= max_f:
                    if n < max_pk:
                        pk_f[t, n] = fi
                        pk_a[t, n] = m ** 0.5
                        n += 1
        pk_n[t] = n
    return pk_f, pk_a, pk_n, e_fr, e_max

@njit(cache=False, fastmath=True)
def score_matrix_from_peaks(pk_f, pk_a, pk_n, mask_f, f0_grid, max_f=2600.0, sigma_if=3.8, peel_sigma=5.5):
    T = pk_f.shape[0]
    C = len(f0_grid)
    S = np.zeros((T, C), dtype=np.float64)
    inv2s = 0.5 / (sigma_if * sigma_if)
    inv2p = 0.5 / (peel_sigma * peel_sigma)
    res_a = np.empty(pk_f.shape[1], dtype=np.float64)
    for t in range(T):
        n = pk_n[t]
        if n == 0:
            continue
        fm = mask_f[t]
        tot_a = 0.0
        for p in range(n):
            a = pk_a[t, p]
            if fm > 0.0:
                fp = pk_f[t, p]
                k = int(fp / fm + 0.5)
                if k >= 1:
                    d = fp - k * fm
                    a = a * (1.0 - np.exp(-d * d * inv2p))
            res_a[p] = a
            tot_a += a
        if tot_a < 1e-8:
            continue
        norm_ta = (tot_a ** 0.5 + 1e-6)
        for ci in range(C):
            f0 = f0_grid[ci]
            if fm > 0.0 and abs(f0 - fm) < 0.032 * fm:
                continue
            k_max = int(max_f // f0)
            if k_max > 22:
                k_max = 22
            sc = 0.0; odd_e = 0.0; even_e = 0.0; n_odd = 0
            for p in range(n):
                ap = res_a[p]
                if ap < 1e-6:
                    continue
                fp = pk_f[t, p]
                k = int(fp / f0 + 0.5)
                if k >= 1 and k <= k_max:
                    d = fp - k * f0
                    if d < 12.0 and d > -12.0:
                        w = np.exp(-d * d * inv2s)
                        val = ap * w / (1.0 + 0.055 * (k - 1))
                        sc += val
                        if w > 0.3:
                            if (k & 1) == 1:
                                odd_e += val; n_odd += 1
                            else:
                                even_e += val
            sc_n = sc / ((k_max ** 0.40) * norm_ta)
            if fm > 0.0 and abs(2.0 * f0 - fm) < 0.055 * fm:
                if odd_e < 0.35 * tot_a or n_odd < 2:
                    sc_n *= 0.25
            elif fm > 0.0 and abs(f0 - 2.0 * fm) < 0.055 * f0:
                sc_n *= 0.90
            else:
                if even_e > 0.0 and odd_e < 0.30 * even_e and n_odd <= 1:
                    sc_n *= 0.55
                elif even_e > 0.0 and odd_e < 0.45 * even_e:
                    sc_n *= 0.78
            S[t, ci] = sc_n
    return S

@njit(cache=False, fastmath=True)
def viterbi_fast(S, log_f0_grid, uv_score=0.17, trans_w=1.8, uv_enter=0.12, uv_exit=0.12, max_step=0.13):
    T, C = S.shape
    N = C + 1
    lo = np.zeros(C, dtype=np.int32)
    hi = np.zeros(C, dtype=np.int32)
    for c in range(C):
        l = c
        while l > 0 and log_f0_grid[c] - log_f0_grid[l - 1] <= max_step:
            l -= 1
        h = c
        while h < C - 1 and log_f0_grid[h + 1] - log_f0_grid[c] <= max_step:
            h += 1
        lo[c] = l; hi[c] = h + 1
    inv_var = trans_w / 0.0025
    pen = np.zeros((C, C), dtype=np.float64)
    for c in range(C):
        for pc in range(lo[c], hi[c]):
            d = abs(log_f0_grid[c] - log_f0_grid[pc])
            pen[c, pc] = -inv_var * (d * d) - 0.12 * d
    dp = np.full((T, N), -1e30, dtype=np.float64)
    bp = np.zeros((T, N), dtype=np.int16)
    for c in range(C):
        dp[0, c] = S[0, c]
    dp[0, C] = uv_score
    for t in range(1, T):
        best_v_val = -1e30; best_v_idx = 0
        for pc in range(C):
            v = dp[t - 1, pc]
            if v > best_v_val:
                best_v_val = v; best_v_idx = pc
        uv_prev = dp[t - 1, C]
        if uv_prev >= best_v_val - uv_enter:
            dp[t, C] = uv_prev + uv_score; bp[t, C] = C
        else:
            dp[t, C] = best_v_val - uv_enter + uv_score; bp[t, C] = best_v_idx
        for c in range(C):
            best_val = uv_prev - uv_exit; best_p = C
            for pc in range(lo[c], hi[c]):
                cand = dp[t - 1, pc] + pen[c, pc]
                if cand > best_val:
                    best_val = cand; best_p = pc
            dp[t, c] = best_val + S[t, c]; bp[t, c] = best_p
    path = np.zeros(T, dtype=np.int32)
    last = 0; bv = dp[T - 1, 0]
    for c in range(1, N):
        if dp[T - 1, c] > bv:
            bv = dp[T - 1, c]; last = c
    path[T - 1] = last
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path

@njit(cache=False, fastmath=True)
def refine_f0_from_peaks(f0_init, pk_f, pk_a, n_pk, other_f0, max_f_score=2600.0):
    f0 = f0_init
    for _ in range(4):
        num = 0.0; den = 0.0
        for p in range(n_pk):
            fp = pk_f[p]
            if other_f0 > 0.0:
                k2 = int(fp / other_f0 + 0.5)
                if k2 >= 1 and abs(fp - k2 * other_f0) < 12.0:
                    continue
            k = int(fp / f0 + 0.5)
            if k >= 1 and fp <= max_f_score:
                d = fp - k * f0
                if abs(d) < 7.0:
                    w = (pk_a[p] ** 2) * np.exp(-0.5 * (d / 2.8) ** 2)
                    num += w * k * fp; den += w * k * k
        if den > 1e-10:
            f_new = num / den
            if abs(f_new - f0) < 0.045 * f0 and f_new >= 60.0 and f_new <= 400.0:
                f0 = f_new
    return f0

@njit(cache=False, fastmath=True)
def build_basis_chirp(f0, df, K, Km, t_vec, t_norm, win_a):
    N = len(t_vec)
    B = np.empty((2 * K + 2 * Km, N), dtype=np.float64)
    two_pi = 6.283185307179586
    for n in range(N):
        tn = t_vec[n]; tnorm = t_norm[n]; w = win_a[n]
        ph1 = two_pi * (f0 * tn + 0.5 * df * tn * tn)
        c1 = np.cos(ph1); s1 = np.sin(ph1)
        cp = 1.0; sp = 0.0
        for k in range(K):
            cn = cp * c1 - sp * s1
            sn = sp * c1 + cp * s1
            cp = cn; sp = sn
            cw = cn * w; sw = sn * w
            B[k, n] = cw; B[K + k, n] = sw
            if k < Km:
                B[2 * K + k, n] = cw * tnorm
                B[2 * K + Km + k, n] = sw * tnorm
    return B

def post_check_octave(f_arr, v_arr, pk_f, pk_a, pk_n, other_f, min_len=2):
    T = len(f_arr)
    f_out = f_arr.copy(); v_out = v_arr.copy()
    t = 0
    while t < T:
        if not v_out[t]:
            t += 1; continue
        s = t
        while t < T and v_out[t] and (t == s or abs(np.log(f_out[t] / f_out[t - 1])) < 0.14):
            t += 1
        e = t
        if e - s < min_len:
            v_out[s:e] = False; f_out[s:e] = 0.0; continue
        odd_s = 0.0; even_s = 0.0
        for fi in range(s, e):
            f0 = f_out[fi]; fm = other_f[fi]
            for p in range(pk_n[fi]):
                fp = pk_f[fi, p]; a = pk_a[fi, p] ** 2
                if fm > 0.0:
                    k2 = int(fp / fm + 0.5)
                    if k2 >= 1 and abs(fp - k2 * fm) < 8.0:
                        continue
                k = int(fp / f0 + 0.5)
                if k >= 1 and abs(fp - k * f0) < 6.0:
                    if (k & 1) == 1: odd_s += a
                    else: even_s += a
        if even_s > 1e-10 and odd_s < 0.14 * even_s:
            if np.median(f_out[s:e]) * 2.0 <= 385.0:
                f_out[s:e] *= 2.0
    return f_out, v_out

def peel_single_track(xp, f_arr, v_arr, max_freq=3200.0, use_am=True):
    n_fr = len(f_arr)
    out = np.zeros_like(xp); ws = np.zeros_like(xp)
    for fi in range(n_fr):
        st = fi * HOP; ws[st:st + N_FFT] += W2
        if not v_arr[fi] or f_arr[fi] <= 0:
            continue
        sw = xp[st:st + N_FFT] * WIN_A
        f0 = f_arr[fi]; K = min(30, int(max_freq // f0))
        if K <= 0: continue
        Km = min(K, 10) if use_am else 0
        B = build_basis_chirp(f0, 0.0, K, Km, T_VEC, T_NORM, WIN_A)
        G = B @ B.T
        G[np.diag_indices_from(G)] += 0.5
        cf = cho_factor(G, lower=True, check_finite=False)
        th = cho_solve(cf, B @ sw, check_finite=False)
        out[st:st + N_FFT] += (B.T @ th) * WIN_A
    return xp - (out / (ws + 1e-12))

def track_peak_peel(xp, uv1=0.17, uv2=0.14, n_rounds=2):
    mag_x, if_x = compute_stft_and_if_padded(xp)
    T = mag_x.shape[1]
    zeros = np.zeros(T, dtype=np.float64)
    pk_fx, pk_ax, pk_nx, _, _ = extract_peaks_all(mag_x, if_x, FREQS)
    S1 = score_matrix_from_peaks(pk_fx, pk_ax, pk_nx, zeros, F0_GRID)
    p1 = viterbi_fast(S1, LOG_F0_GRID, uv_score=uv1, trans_w=1.8, uv_enter=0.12, uv_exit=0.12)
    v1 = (p1 < N_F0)
    f1 = np.where(v1, F0_GRID[np.minimum(p1, N_F0 - 1)], 0.0)
    for t in range(T):
        if v1[t]: f1[t] = refine_f0_from_peaks(f1[t], pk_fx[t], pk_ax[t], pk_nx[t], 0.0)
    f1, v1 = post_check_octave(f1, v1, pk_fx, pk_ax, pk_nx, zeros, min_len=2)

    for rnd in range(n_rounds):
        r2 = peel_single_track(xp, f1, v1, max_freq=3200.0, use_am=True)
        mag_r2, if_r2 = compute_stft_and_if_padded(r2)
        pk_f2, pk_a2, pk_n2, _, _ = extract_peaks_all(mag_r2, if_r2, FREQS)
        S2 = score_matrix_from_peaks(pk_f2, pk_a2, pk_n2, np.where(v1, f1, 0.0), F0_GRID)
        p2 = viterbi_fast(S2, LOG_F0_GRID, uv_score=uv2, trans_w=1.8, uv_enter=0.09, uv_exit=0.09)
        v2 = (p2 < N_F0)
        f2 = np.where(v2, F0_GRID[np.minimum(p2, N_F0 - 1)], 0.0)
        for t in range(T):
            if v2[t]: f2[t] = refine_f0_from_peaks(f2[t], pk_f2[t], pk_a2[t], pk_n2[t], 0.0)
        f2, v2 = post_check_octave(f2, v2, pk_f2, pk_a2, pk_n2, zeros, min_len=2)

        if rnd < n_rounds - 1:
            r1 = peel_single_track(xp, f2, v2, max_freq=3200.0, use_am=True)
            mag_r1, if_r1 = compute_stft_and_if_padded(r1)
            pk_f1, pk_a1, pk_n1, _, _ = extract_peaks_all(mag_r1, if_r1, FREQS)
            S1r = score_matrix_from_peaks(pk_f1, pk_a1, pk_n1, np.where(v2, f2, 0.0), F0_GRID)
            p1r = viterbi_fast(S1r, LOG_F0_GRID, uv_score=uv1, trans_w=1.8, uv_enter=0.10, uv_exit=0.10)
            v1 = (p1r < N_F0)
            f1 = np.where(v1, F0_GRID[np.minimum(p1r, N_F0 - 1)], 0.0)
            for t in range(T):
                if v1[t]: f1[t] = refine_f0_from_peaks(f1[t], pk_f1[t], pk_a1[t], pk_n1[t], 0.0)
            f1, v1 = post_check_octave(f1, v1, pk_f1, pk_a1, pk_n1, zeros, min_len=2)

    for t in range(T):
        if v1[t] and v2[t] and abs(f1[t] - f2[t]) < 0.03 * min(f1[t], f2[t]):
            v2[t] = False; f2[t] = 0.0
    return f1, f2, v1, v2

def smooth_log_env(k_freqs, log_amps, query_freqs, bw=260.0):
    diff = (query_freqs[:, None] - k_freqs[None, :]) / bw
    W = np.exp(-0.5 * diff * diff)
    return (W @ log_amps) / (np.sum(W, axis=1) + 1e-12)

def spk_feat_from_y(y_vec):
    sp = np.fft.rfft(y_vec, n=N_FFT)
    P = sp.real * sp.real + sp.imag * sp.imag
    P[FREQS > 3200.0] = 0.0
    E = FB_SPK_AVG @ P
    Y = np.log(E + 1e-10)
    Yn = Y - np.mean(Y)
    mfcc = DCT_SPK @ Yn
    lo = np.mean(Yn[:6]); mid = np.mean(Yn[6:14]); hi = np.mean(Yn[14:])
    # Also compute spectral centroid (Hz normalized) & harmonic power skew
    p_sub = P[:205] + 1e-15
    cent = float(np.sum(FREQS[:205] * p_sub) / np.sum(p_sub)) / 1000.0
    return np.concatenate([mfcc, [mid - lo, hi - lo, hi - mid, cent]])

def solve_am_chirp_frame_full(sw, f1, f2, v1, v2, df1=0.0, df2=0.0, max_freq=3200.0, k_am_max=12, nv_frac=0.08):
    sw_e = float(np.sum(sw * sw)) + 1e-12
    if not v1 and not v2:
        return 0.5 * sw, 0.5 * sw, 0.0, 0.0, None, None, 0.0, 0.0, 1.0
    K1 = min(32, int(max_freq // f1)) if v1 else 0
    K2 = min(32, int(max_freq // f2)) if v2 else 0
    Km1 = min(K1, k_am_max); Km2 = min(K2, k_am_max)
    B1 = build_basis_chirp(f1, df1, K1, Km1, T_VEC, T_NORM, WIN_A) if (v1 and K1 > 0) else None
    B2 = build_basis_chirp(f2, df2, K2, Km2, T_VEC, T_NORM, WIN_A) if (v2 and K2 > 0) else None
    if B1 is not None and B2 is not None:
        B = np.vstack([B1, B2])
        n1 = B1.shape[0]
    elif B1 is not None:
        B = B1; n1 = B1.shape[0]
    else:
        B = B2; n1 = 0
    G = B @ B.T
    rhs = B @ sw
    diag_idx = np.diag_indices_from(G)
    G0 = G.copy(); G0[diag_idx] += 0.5
    cf = cho_factor(G0, lower=True, check_finite=False)
    theta = cho_solve(cf, rhs, check_finite=False)

    iso1_frac = 1.0; iso2_frac = 1.0
    if B1 is not None and B2 is not None and K1 >= 3 and K2 >= 3:
        f1s = np.arange(1, K1 + 1) * f1
        f2s = np.arange(1, K2 + 1) * f2
        iso1 = np.min(np.abs(f1s[:, None] - f2s[None, :]), axis=1) > 20.0
        iso2 = np.min(np.abs(f2s[:, None] - f1s[None, :]), axis=1) > 20.0
        iso1_frac = float(np.mean(iso1)); iso2_frac = float(np.mean(iso2))
        p1 = theta[:K1] ** 2 + theta[K1:2 * K1] ** 2
        p2 = theta[n1:n1 + K2] ** 2 + theta[n1 + K2:n1 + 2 * K2] ** 2
        sig_e = sw_e / N_FFT
        lp1 = smooth_log_env(f1s[iso1], np.log(p1[iso1] + 1e-10), f1s, 260.0) if iso1.sum() >= 2 else np.full(K1, np.log(np.median(p1) + 1e-10))
        lp2 = smooth_log_env(f2s[iso2], np.log(p2[iso2] + 1e-10), f2s, 260.0) if iso2.sum() >= 2 else np.full(K2, np.log(np.median(p2) + 1e-10))
        nv = max(1e-8, nv_frac * sig_e)
        lam1 = np.clip(nv / np.maximum(np.exp(lp1), 1e-8), 0.02, 500.0)
        lam2 = np.clip(nv / np.maximum(np.exp(lp2), 1e-8), 0.02, 500.0)
        G1 = G.copy()
        lam_all = np.concatenate([lam1, lam1, 4.0 * lam1[:Km1], 4.0 * lam1[:Km1],
                                  lam2, lam2, 4.0 * lam2[:Km2], 4.0 * lam2[:Km2]])
        G1[diag_idx] += lam_all
        cf = cho_factor(G1, lower=True, check_finite=False)
        theta = cho_solve(cf, rhs, check_finite=False)

    if B1 is not None and B2 is not None:
        y1 = B1.T @ theta[:n1]; y2 = B2.T @ theta[n1:]
        res = sw - y1 - y2
        rr = float(np.sum(res * res)) / sw_e
        return y1 + 0.5 * res, y2 + 0.5 * res, float(np.sum(y1 * y1)), float(np.sum(y2 * y2)), spk_feat_from_y(y1), spk_feat_from_y(y2), iso1_frac, iso2_frac, rr
    elif B1 is not None:
        y1 = B1.T @ theta; res = sw - y1
        return y1, res, float(np.sum(y1 * y1)), float(np.sum(res * res)), spk_feat_from_y(y1), None, 1.0, 0.0, float(np.sum(res * res)) / sw_e
    else:
        y2 = B2.T @ theta; res = sw - y2
        return res, y2, float(np.sum(res * res)), float(np.sum(y2 * y2)), None, spk_feat_from_y(y2), 0.0, 1.0, float(np.sum(res * res)) / sw_e

def build_tracklets_and_split(f1s, f2s, v1s, v2s, feats_list=None, max_log_jump=0.055, max_feat_jump=None):
    T = len(f1s)
    f2t = np.full((T, 2), -1, dtype=np.int32)
    tracklets = []
    active = []
    for t in range(T):
        dets = []
        if v1s[t] and f1s[t] > 0:
            dets.append((0, f1s[t], feats_list[t][0] if feats_list is not None else None))
        if v2s[t] and f2s[t] > 0:
            dets.append((1, f2s[t], feats_list[t][1] if feats_list is not None else None))
        active = [a for a in active if t - a[1] <= 1]
        if not dets: continue
        if not active:
            for sl, f0, ft in dets:
                tid = len(tracklets)
                tracklets.append({'frames': [t], 'slots': [sl], 'f0s': [f0]})
                f2t[t, sl] = tid
                active.append([tid, t, f0, 0.0, ft])
            continue
        na, nd = len(active), len(dets)
        C = np.full((na, nd), 10.0, dtype=np.float64)
        for ia, (tid, lt, lf, slp, lft) in enumerate(active):
            pred = lf * np.exp(np.clip(slp, -0.04, 0.04))
            for id_, (sl, f0, ft) in enumerate(dets):
                jump = abs(np.log(f0 / pred))
                if jump <= max_log_jump:
                    f_cost = 0.0
                    if max_feat_jump is not None and lft is not None and ft is not None:
                        fd = float(np.linalg.norm(ft[:13] - lft[:13]))
                        if fd > max_feat_jump: continue
                        f_cost = 0.002 * fd
                    C[ia, id_] = jump + f_cost
        ri, ci = linear_sum_assignment(C)
        matched = set()
        for ia, id_ in zip(ri, ci):
            if C[ia, id_] < 1.0:
                tid, lt, lf, slp, lft = active[ia]
                sl, f0, ft = dets[id_]
                nslp = np.log(f0 / lf)
                slp_u = 0.5 * slp + 0.5 * nslp if len(tracklets[tid]['f0s']) > 1 else nslp
                tracklets[tid]['frames'].append(t); tracklets[tid]['slots'].append(sl); tracklets[tid]['f0s'].append(f0)
                f2t[t, sl] = tid
                active[ia] = [tid, t, f0, slp_u, ft]
                matched.add(id_)
        for id_, (sl, f0, ft) in enumerate(dets):
            if id_ not in matched:
                tid = len(tracklets)
                tracklets.append({'frames': [t], 'slots': [sl], 'f0s': [f0]})
                f2t[t, sl] = tid
                active.append([tid, t, f0, 0.0, ft])
    return tracklets, f2t

def compute_slopes(tracklets, T):
    df_map = np.zeros((T, 2), dtype=np.float64)
    dt_sec = HOP / SR
    for tr in tracklets:
        frs = tr['frames']; f0s = np.array(tr['f0s'], dtype=np.float64); sls = tr['slots']
        L = len(frs)
        if L < 2: continue
        for i in range(L):
            lo = max(0, i - 2); hi = min(L, i + 3)
            ts = np.array(frs[lo:hi], dtype=np.float64) * dt_sec
            ys = f0s[lo:hi]; tc = ts - ts.mean()
            den = float(np.sum(tc * tc))
            if den > 1e-9:
                df_map[frs[i], sls[i]] = float(np.clip(np.sum(tc * (ys - ys.mean())) / den, -500.0, 500.0))
    return df_map

def extract_mixture(x, uv1=0.17, uv2=0.14, n_rounds=2, feat_jump=18.0):
    x_dc = remove_dc(x)
    rms = float(np.sqrt(np.mean(x_dc * x_dc))) + 1e-8
    xn = x_dc / rms
    xp, pad, T = pad_audio(xn)
    f1s, f2s, v1s, v2s = track_peak_peel(xp, uv1=uv1, uv2=uv2, n_rounds=n_rounds)
    n_fr = len(f1s)
    tr0, _ = build_tracklets_and_split(f1s, f2s, v1s, v2s, feats_list=None, max_log_jump=0.06)
    df_map = compute_slopes(tr0, n_fr)

    y1_l = [None] * n_fr; y2_l = [None] * n_fr
    feats_l = [None] * n_fr
    e1s = np.zeros(n_fr); e2s = np.zeros(n_fr)
    iso1s = np.zeros(n_fr); iso2s = np.zeros(n_fr); rrs = np.zeros(n_fr)
    for fi in range(n_fr):
        st = fi * HOP
        sw = xp[st:st + N_FFT] * WIN_A
        y1, y2, e1, e2, ft1, ft2, i1, i2, rr = solve_am_chirp_frame_full(
            sw, f1s[fi], f2s[fi], v1s[fi], v2s[fi], df_map[fi, 0], df_map[fi, 1]
        )
        y1_l[fi] = y1; y2_l[fi] = y2
        e1s[fi] = e1; e2s[fi] = e2
        feats_l[fi] = (ft1, ft2)
        iso1s[fi] = i1; iso2s[fi] = i2; rrs[fi] = rr

    tracklets, f2t = build_tracklets_and_split(f1s, f2s, v1s, v2s, feats_list=feats_l,
                                               max_log_jump=0.055, max_feat_jump=feat_jump)
    for tr in tracklets:
        frs = tr['frames']; sls = tr['slots']
        tr['es'] = np.array([e1s[fi] if sl == 0 else e2s[fi] for fi, sl in zip(frs, sls)])
        tr['feats'] = np.vstack([feats_l[fi][sl] for fi, sl in zip(frs, sls)])
        tr['isos'] = np.array([iso1s[fi] if sl == 0 else iso2s[fi] for fi, sl in zip(frs, sls)])
        tr['solo'] = np.array([1.0 if not (v1s[fi] and v2s[fi]) else 0.0 for fi in frs])
        tr['rrs'] = np.array([rrs[fi] for fi in frs])
    return {
        'rms': rms, 'xp': xp, 'pad': pad, 'T': T, 'n_fr': n_fr,
        'y1': y1_l, 'y2': y2_l, 'f1s': f1s, 'f2s': f2s, 'v1s': v1s, 'v2s': v2s,
        'tracklets': tracklets, 'f2t': f2t
    }

def synthesize_from_labels(ext, lab):
    xp, pad, T, n_fr = ext['xp'], ext['pad'], ext['T'], ext['n_fr']
    f2t = ext['f2t']; y1_l = ext['y1']; y2_l = ext['y2']
    o1 = np.zeros_like(xp); o2 = np.zeros_like(xp); ws = np.zeros_like(xp)
    for fi in range(n_fr):
        st = fi * HOP; ws[st:st + N_FFT] += W2
        t0i, t1i = f2t[fi, 0], f2t[fi, 1]
        y1, y2 = y1_l[fi], y2_l[fi]
        if t0i >= 0:
            if lab[t0i] == 0:
                o1[st:st + N_FFT] += y1 * WIN_A; o2[st:st + N_FFT] += y2 * WIN_A
            else:
                o1[st:st + N_FFT] += y2 * WIN_A; o2[st:st + N_FFT] += y1 * WIN_A
        elif t1i >= 0:
            if lab[t1i] == 0:
                o1[st:st + N_FFT] += y2 * WIN_A; o2[st:st + N_FFT] += y1 * WIN_A
            else:
                o1[st:st + N_FFT] += y1 * WIN_A; o2[st:st + N_FFT] += y2 * WIN_A
        else:
            o1[st:st + N_FFT] += y1 * WIN_A; o2[st:st + N_FFT] += y2 * WIN_A
    return (o1 / (ws + 1e-12))[pad:pad + T] * ext['rms'], (o2 / (ws + 1e-12))[pad:pad + T] * ext['rms']

def _bench_worker(args):
    import soundfile as sf
    from eval_utils import pair_sisdri
    f, feat_jump = args
    x, _ = sf.read(f'/data/dev/input/{f}', dtype='float64')
    s1, _ = sf.read(f'/data/dev/s1/{f}', dtype='float64')
    s2, _ = sf.read(f'/data/dev/s2/{f}', dtype='float64')
    x = remove_dc(x); s1 = remove_dc(s1); s2 = remove_dc(s2)
    ext = extract_mixture(x, uv1=0.17, uv2=0.14, n_rounds=2, feat_jump=feat_jump)
    xp, pad, T = ext['xp'], ext['pad'], ext['T']
    s1p = np.pad(s1 / ext['rms'], (pad, len(xp) - pad - T))
    s2p = np.pad(s2 / ext['rms'], (pad, len(xp) - pad - T))
    lab_o = np.zeros(len(ext['tracklets']), dtype=np.int32)
    n_sw = n_l4 = 0
    for tid, tr in enumerate(ext['tracklets']):
        er0 = er1 = 0.0; c0 = c1 = 0
        for fi, sl in zip(tr['frames'], tr['slots']):
            st = fi * HOP; ys = ext['y1'][fi] if sl == 0 else ext['y2'][fi]
            a = float(np.sum((ys - s1p[st:st+N_FFT]*WIN_A)**2))
            b = float(np.sum((ys - s2p[st:st+N_FFT]*WIN_A)**2))
            er0 += a; er1 += b
            if a <= b: c0 += 1
            else: c1 += 1
        lab_o[tid] = 0 if er0 <= er1 else 1
        if len(tr['frames']) >= 4:
            n_l4 += 1
            if min(c0, c1) >= 2: n_sw += 1
    e1o, e2o = synthesize_from_labels(ext, lab_o)
    return pair_sisdri(s1, s2, e1o, e2o, x), len(ext['tracklets']), n_sw, n_l4

if __name__ == '__main__':
    import multiprocessing as mp
    from eval_utils import report_scores
    meta = np.load('/work/dev_meta.npz')
    fnames, pt, idx = meta['fnames'], meta['pair_type'], meta['sub_idx'][:100]
    ctx = mp.get_context('spawn')
    for fj in [None, 22.0, 15.0]:
        t0 = time.time()
        with ctx.Pool(4) as pool:
            res = pool.map(_bench_worker, [(str(fnames[i]), fj) for i in idx])
        dt = time.time() - t0
        sc = [r[0] for r in res]
        tr_tot = sum(r[1] for r in res); sw_tot = sum(r[2] for r in res); l4_tot = sum(r[3] for r in res)
        print(f'fj={fj}: 100 dev in {dt:.1f}s (~{dt/100:.3f}s/mix -> {30*dt:.0f}s for 3000!) | tr/utt={tr_tot/len(res):.1f} sw={sw_tot}/{l4_tot} ({100*sw_tot/max(1,l4_tot):.1f}%)')
        report_scores(sc, pt[idx], label=f'  TR_ORACLE_fj{fj}')
