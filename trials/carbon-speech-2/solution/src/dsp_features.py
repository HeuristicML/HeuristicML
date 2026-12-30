import numpy as np
from scipy.fftpack import dct
from scipy.ndimage import uniform_filter1d, grey_opening
from c_backend import seevoc_tracklet_frames_c

SR = 8000.0
N_WIN = 512
HOP = 128
N_FFT = 1024
N_BINS = N_FFT // 2 + 1  # 513
DF = SR / N_FFT          # 7.8125 Hz

FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
WIN = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_WIN) / N_WIN))
WIN_SQ = WIN * WIN

N_PITCH = 160
F0_GRID = 65.0 * (2.0 ** (np.arange(N_PITCH) / 60.0))
LOG_F0_GRID = np.log(F0_GRID)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _build_mel_fb(n_mels=32, fmin=60.0, fmax=3950.0):
    m_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    f_pts = _mel_to_hz(m_pts)
    fb = np.zeros((n_mels, N_BINS), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        up = (FREQS - fl) / (fc - fl + 1e-12)
        dn = (fr - FREQS) / (fr - fc + 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    fb_norm = fb / (np.sum(fb, axis=1, keepdims=True) + 1e-12)
    col_sum = np.sum(fb, axis=0, keepdims=True)
    mel_to_bin = np.where(col_sum > 1e-8, fb / np.maximum(col_sum, 1e-8), 0.0).T
    low_empty = np.sum(mel_to_bin, axis=1) < 0.5
    for idx in np.where(low_empty)[0]:
        if FREQS[idx] < fmin + 50.0:
            mel_to_bin[idx] = 0.0
            mel_to_bin[idx, 0] = 1.0
        else:
            mel_to_bin[idx] = 0.0
            mel_to_bin[idx, -1] = 1.0
    return fb_norm, mel_to_bin, f_pts[1:-1]


N_MELS = 32
MEL_FB, MEL_TO_BIN, MEL_CENTERS = _build_mel_fb(N_MELS)

# 36-node Mel frequency grid for C SEEVOC interpolated harmonic vocal-tract envelope
N_SEEVOC = 36
SEEVOC_FREQS = _mel_to_hz(np.linspace(_hz_to_mel(85.0), _hz_to_mel(3780.0), N_SEEVOC))


def _build_pitch_combs():
    w_comb = np.zeros((N_PITCH, N_BINS), dtype=np.float64)
    h_mask = np.zeros((N_PITCH, N_BINS), dtype=np.float64)
    h_peel = np.zeros((N_PITCH, N_BINS), dtype=np.float64)
    c_single = np.zeros((N_PITCH, N_BINS), dtype=np.float64)

    for qi, f0 in enumerate(F0_GRID):
        max_h = min(32, int(3850.0 / f0))
        w_sum_s = 0.0
        for h in range(1, max_h + 1):
            g_pk = np.exp(-0.5 * ((FREQS - h * f0) / 9.5) ** 2)
            if h <= 26:
                wh_k = (f0 + 30.0) / (h * f0 + 280.0)
                w_comb[qi] += wh_k * g_pk
                wh_s = 1.0 / (h ** 0.5)
                w_sum_s += wh_s
                c_single[qi] += wh_s * g_pk
                c_single[qi] -= 0.80 * wh_s * np.exp(-0.5 * ((FREQS - (h - 0.5) * f0) / 9.5) ** 2)
            h_mask[qi] = np.maximum(h_mask[qi], np.exp(-0.5 * ((FREQS - h * f0) / 10.5) ** 2))
            # Tighter peeling width (10.8 + 0.22*h Hz) preserves concurrent same-gender speaker harmonics!
            sig_peel = 10.8 + 0.22 * h
            h_peel[qi] = np.maximum(h_peel[qi], np.exp(-0.5 * ((FREQS - h * f0) / sig_peel) ** 2))
        c_single[qi] /= (w_sum_s + 1e-8)
        for h in (1, 2, 3):
            wh_k = (f0 + 30.0) / (h * f0 + 280.0)
            w_comb[qi] -= 0.25 * wh_k * np.exp(-0.5 * ((FREQS - (h - 0.5) * f0) / 8.5) ** 2)
    return w_comb, h_mask, h_peel, c_single


W_COMB, H_MASK, H_PEEL, C_SINGLE = _build_pitch_combs()
PITCH_BAND_W = ((FREQS >= 55.0) & (FREQS <= 3500.0)).astype(np.float64)
_EXPECTED_DPHI = np.exp(-1j * (2.0 * np.pi * np.arange(N_BINS) * HOP / N_FFT))


def fast_stft(x):
    x = np.asarray(x, dtype=np.float64)
    pad = N_WIN - HOP
    xp = np.pad(x, (pad, pad), mode="constant")
    rem = (len(xp) - N_WIN) % HOP
    if rem != 0:
        xp = np.pad(xp, (0, HOP - rem), mode="constant")
    n_frames = 1 + (len(xp) - N_WIN) // HOP
    strides = (xp.strides[0] * HOP, xp.strides[0])
    frames = np.lib.stride_tricks.as_strided(xp, shape=(n_frames, N_WIN), strides=strides)
    return np.fft.rfft(frames * WIN[None, :], n=N_FFT, axis=1)


def fast_istft(X, orig_len):
    frames = np.fft.irfft(X, n=N_FFT, axis=1)[:, :N_WIN] * WIN[None, :]
    n_frames = frames.shape[0]
    out_len = (n_frames - 1) * HOP + N_WIN
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    for i in range(n_frames):
        s = i * HOP
        y[s : s + N_WIN] += frames[i]
        wsum[s : s + N_WIN] += WIN_SQ
    y /= np.maximum(wsum, 1e-12)
    pad = N_WIN - HOP
    return y[pad : pad + orig_len]


def compute_inst_freq(X):
    T = X.shape[0]
    if T < 2:
        return np.tile(FREQS[None, :], (T, 1))
    z_step = (X[1:] * np.conj(X[:-1])) * _EXPECTED_DPHI[None, :]
    z_cent = np.zeros_like(X)
    z_cent[0] = z_step[0]
    z_cent[-1] = z_step[-1]
    if T > 2:
        z_cent[1:-1] = 0.5 * (z_step[:-1] + z_step[1:])
    dpsi = np.angle(z_cent)
    return FREQS[None, :] + dpsi * (SR / (2.0 * np.pi * HOP))


def refine_f0_subhz(Px, inst_freq, state_path, other_state_path=None):
    T = len(state_path)
    f0_out = np.zeros(T, dtype=np.float64)
    voiced_idx = np.where(state_path > 0)[0]
    if len(voiced_idx) == 0:
        return f0_out

    ts = voiced_idx.astype(np.int32)
    f0_init = F0_GRID[state_path[ts] - 1]
    if other_state_path is not None:
        oth_st = other_state_path[ts]
        oth_f0 = np.where(oth_st > 0, F0_GRID[np.maximum(0, oth_st - 1)], -1.0)
    else:
        oth_f0 = np.full(len(ts), -1.0, dtype=np.float64)

    _, _, f0_ref, _ = seevoc_tracklet_frames_c(Px, inst_freq, DF, ts, f0_init, oth_f0, SEEVOC_FREQS[:2])
    f0_out[ts] = f0_ref
    return f0_out


def compute_whitened_harmonic_spec(Px, inst_freq=None):
    A = Px ** 0.25
    floor = grey_opening(A, size=(1, 9))
    s_env = uniform_filter1d(A, size=27, axis=1, mode="nearest")
    frame_scale = np.percentile(s_env[:, :320], 85, axis=1, keepdims=True)
    utt_scale = float(np.percentile(frame_scale, 80) + 1e-8)
    denom = s_env + 0.18 * frame_scale + 0.04 * utt_scale
    W_amp = np.maximum(0.0, A - floor) / denom

    if inst_freq is not None:
        dif_df = np.empty_like(inst_freq)
        dif_df[:, 1:-1] = 0.5 * np.abs(inst_freq[:, 2:] - inst_freq[:, :-2])
        dif_df[:, 0] = 20.0
        dif_df[:, -1] = 20.0
        dev_center = np.abs(inst_freq - FREQS[None, :])
        sin_coh = np.exp(-0.5 * (dif_df / 6.5) ** 2) * np.exp(
            -0.5 * (np.maximum(0.0, dev_center - 8.0) / 8.0) ** 2
        )
        return W_amp * (0.20 + 0.80 * sin_coh) * PITCH_BAND_W[None, :]

    return W_amp * PITCH_BAND_W[None, :]


def comb_salience(W_in):
    W_zm = (W_in - uniform_filter1d(W_in, size=35, axis=1, mode="nearest")) * PITCH_BAND_W[None, :]
    return W_zm @ W_COMB.T


def extract_tracklets(Px, Wx=None, inst_freq=None):
    T = len(Px)
    fe = np.sum(Px, axis=1)
    emax = np.max(fe) + 1e-12
    if Wx is None:
        Wx = compute_whitened_harmonic_spec(Px, inst_freq=inst_freq)
    Wx_sm = uniform_filter1d(Wx, size=3, axis=0, mode="nearest")

    sal1 = comb_salience(Wx_sm)
    p1 = np.argmax(sal1, axis=1)
    s1 = sal1[np.arange(T), p1]

    res2 = Wx_sm * (1.0 - 0.96 * H_PEEL[p1])
    sal2 = comb_salience(res2)
    q_idx = np.arange(N_PITCH)[None, :]
    sal2[np.abs(q_idx - p1[:, None]) <= 4] = -1e9
    sal2[np.abs(q_idx - (p1[:, None] + 60)) <= 3] *= 0.55
    sal2[np.abs(q_idx - (p1[:, None] - 60)) <= 3] *= 0.55
    sal2[np.abs(q_idx - (p1[:, None] + 95)) <= 3] *= 0.60
    p2 = np.argmax(sal2, axis=1)
    s2 = sal2[np.arange(T), p2]

    has2 = (s2 >= 0.58) & (s2 >= 0.22 * s1)

    if np.any(has2):
        res1_r = Wx_sm[has2] * (1.0 - 0.92 * H_PEEL[p2[has2]])
        sal1_r = comb_salience(res1_r)
        sal1_r[np.abs(q_idx - p2[has2, None]) <= 4] = -1e9
        p1_r = np.argmax(sal1_r, axis=1)
        p1[has2] = p1_r
        s1[has2] = sal1_r[np.arange(len(p1_r)), p1_r]

    cands = [[] for _ in range(T)]
    valid1 = (fe >= 3.8e-4 * emax) & (s1 >= 0.88)
    for t in np.where(valid1)[0]:
        cands[t].append((int(p1[t]), float(s1[t])))
        if has2[t]:
            cands[t].append((int(p2[t]), float(s2[t])))

    active_trks, finished_trks = [], []
    for t in range(T):
        still_open = []
        for tr in active_trks:
            if t - tr["last_t"] > 2:
                finished_trks.append(tr)
            else:
                still_open.append(tr)
        active_trks = still_open
        if not cands[t]:
            continue
        used_c = [False] * len(cands[t])
        active_trks.sort(key=lambda tr: -len(tr["frames"]))
        for tr in active_trks:
            max_dq = 5 * (t - tr["last_t"])
            best_ci, best_d = -1, 999
            for ci, (q, sc) in enumerate(cands[t]):
                d = abs(q - tr["last_q"])
                if not used_c[ci] and d <= max_dq and d < best_d:
                    best_d = d
                    best_ci = ci
            if best_ci >= 0:
                used_c[best_ci] = True
                q, sc = cands[t][best_ci]
                tr["frames"].append(t)
                tr["qs"].append(q)
                tr["scores"].append(sc)
                tr["last_t"] = t
                tr["last_q"] = q
        for ci, (q, sc) in enumerate(cands[t]):
            if not used_c[ci]:
                active_trks.append(
                    {"frames": [t], "qs": [q], "scores": [sc], "last_t": t, "last_q": q}
                )
    finished_trks.extend(active_trks)
    return [tr for tr in finished_trks if len(tr["frames"]) >= 4]


def extract_tracklet_features(Px, trks, inst_freq=None, phoneme_ubm=None):
    """
    C-accelerated SEEVOC True-Harmonic Vocal-Tract Envelope + Formant + Stevens-Hanson Glottal
    + Voice HNR + Pitch tracklet representation (104 dims: 0..99 pitch-free vocal-tract, 99..101 level, 101..104 pitch).
    """
    T = len(Px)
    if inst_freq is None:
        inst_freq = np.tile(FREQS[None, :], (T, 1))
    utt_mean_fe = float(np.mean(np.sum(Px, axis=1)) + 1e-10)
    f_map = [[] for _ in range(T)]
    for ti, tr in enumerate(trks):
        for t, q in zip(tr["frames"], tr["qs"]):
            f_map[t].append((ti, float(F0_GRID[q])))

    feats, energies, mel_templates, meta = [], [], [], []
    for ti, tr in enumerate(trks):
        ts = np.asarray(tr["frames"], dtype=np.int32)
        qs = np.asarray(tr["qs"], dtype=np.int32)
        L_trk = len(ts)
        f0_init = F0_GRID[qs]
        oth_f0 = np.full(L_trk, -1.0, dtype=np.float64)
        ov_frames = 0
        for li in range(L_trk):
            t = int(ts[li])
            for oti, of0 in f_map[t]:
                if oti != ti:
                    oth_f0[li] = of0
                    ov_frames += 1
                    break

        env_lp, frame_e, f0_ref, glot_hnr = seevoc_tracklet_frames_c(
            Px, inst_freq, DF, ts, f0_init, oth_f0, SEEVOC_FREQS
        )
        tot_e = float(np.sum(frame_e) + 1e-12)
        w_fn = frame_e / tot_e

        # Pitch-free Vocal-Tract Cepstra c1..c22 from SEEVOC interpolated harmonic envelope
        cep = dct(env_lp, type=2, norm="ortho", axis=1)[:, 1:23]  # (L, 22)
        res_cep = phoneme_ubm.phoneme_residual(cep) if phoneme_ubm is not None else cep

        mean_res = np.sum(res_cep * w_fn[:, None], axis=0)  # 22
        mean_cep = np.sum(cep * w_fn[:, None], axis=0)      # 22
        env_cent = env_lp - np.mean(env_lp, axis=1, keepdims=True)
        mean_env = np.sum(env_cent * w_fn[:, None], axis=0) # 36
        # 22 + 22 + 36 = 80 frame-compatible VT dims!

        std_cep = np.sqrt(np.sum(((cep - mean_cep[None, :]) ** 2) * w_fn[:, None], axis=0) + 1e-4)[:10]  # 10
        p_lin = np.exp(env_cent - np.max(env_cent, axis=1, keepdims=True))
        f1_hz = np.sum(p_lin[:, 3:13] * SEEVOC_FREQS[None, 3:13], axis=1) / (np.sum(p_lin[:, 3:13], axis=1) + 1e-8)
        f2_hz = np.sum(p_lin[:, 13:25] * SEEVOC_FREQS[None, 13:25], axis=1) / (np.sum(p_lin[:, 13:25], axis=1) + 1e-8)
        f3_hz = np.sum(p_lin[:, 25:35] * SEEVOC_FREQS[None, 25:35], axis=1) / (np.sum(p_lin[:, 25:35], axis=1) + 1e-8)
        formants = np.array([
            np.sum(np.log(f1_hz) * w_fn),
            np.sum(np.log(f2_hz) * w_fn),
            np.sum(np.log(f3_hz) * w_fn),
        ], dtype=np.float64)  # 3
        mean_gh = np.sum(glot_hnr * w_fn[:, None], axis=0)  # 6 -> 80 + 10 + 3 + 6 = 99 pure pitch-free VT dims!

        # Convert SEEVOC envelope to 32-band normalized linear Mel template for factorial dictionary
        avg_lp_36 = np.sum(env_lp * w_fn[:, None], axis=0)
        avg_lp_32 = np.interp(MEL_CENTERS, SEEVOC_FREQS, avg_lp_36)
        avg_lin_mel = np.exp(avg_lp_32 - np.max(avg_lp_32)) + 1e-9
        avg_lin_mel /= np.sum(avg_lin_mel)
        mel_templates.append(avg_lin_mel)

        rel_log_e = float(np.log((np.mean(frame_e) + 1e-10) / utt_mean_fe))
        p80_log_e = float(np.log((np.percentile(frame_e, 80) + 1e-10) / utt_mean_fe))

        lf0 = np.log(f0_ref)
        m_lf0 = float(np.sum(lf0 * w_fn))
        med_lf0 = float(np.median(lf0))
        iqr_lf0 = float(np.percentile(lf0, 80) - np.percentile(lf0, 20))

        fv = np.concatenate([
            mean_res,   # 22
            mean_cep,   # 22
            mean_env,   # 36 -> 0..80 (FRAME_VT_IDX!)
            std_cep,    # 10
            formants,   # 3
            mean_gh,    # 6  -> 0..99 (VT_IDX!)
            [rel_log_e, p80_log_e],    # 99..101 (utterance-local level)
            [m_lf0, med_lf0, iqr_lf0], # 101..104 (pitch)
        ])
        feats.append(fv)
        energies.append(tot_e)
        meta.append({
            "t_start": int(ts[0]),
            "t_end": int(ts[-1]),
            "len": L_trk,
            "lf0_start": float(np.mean(lf0[: min(3, L_trk)])),
            "lf0_end": float(np.mean(lf0[-min(3, L_trk) :])),
            "lf0_med": med_lf0,
            "lf0_iqr": iqr_lf0,
            "rel_log_e": rel_log_e,
            "ov_ratio": float(ov_frames / max(1, L_trk)),
            "frame_set": set(tr["frames"]),
        })

    return np.asarray(feats, dtype=np.float64), np.asarray(energies, dtype=np.float64), np.asarray(mel_templates, dtype=np.float64), meta

N_WIN80 = 640
HOP80 = 160
WIN80 = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_WIN80) / N_WIN80))
WIN80_SQ = WIN80 * WIN80

# Precompute linear interpolation matrix from 36 SEEVOC_FREQS to 32 MEL_CENTERS
SEEVOC36_TO_MEL32 = np.zeros((N_MELS, N_SEEVOC), dtype=np.float64)
for _m, _mf in enumerate(MEL_CENTERS):
    if _mf <= SEEVOC_FREQS[0]:
        SEEVOC36_TO_MEL32[_m, 0] = 1.0
    elif _mf >= SEEVOC_FREQS[-1]:
        SEEVOC36_TO_MEL32[_m, -1] = 1.0
    else:
        _idx = int(np.searchsorted(SEEVOC_FREQS, _mf) - 1)
        _al = (_mf - SEEVOC_FREQS[_idx]) / (SEEVOC_FREQS[_idx + 1] - SEEVOC_FREQS[_idx] + 1e-12)
        SEEVOC36_TO_MEL32[_m, _idx] = 1.0 - _al
        SEEVOC36_TO_MEL32[_m, _idx + 1] = _al


def fast_stft80(x):
    x = np.asarray(x, dtype=np.float64)
    pad = N_WIN80 - HOP80
    xp = np.pad(x, (pad, pad), mode="constant")
    rem = (len(xp) - N_WIN80) % HOP80
    if rem != 0:
        xp = np.pad(xp, (0, HOP80 - rem), mode="constant")
    n_frames = 1 + (len(xp) - N_WIN80) // HOP80
    strides = (xp.strides[0] * HOP80, xp.strides[0])
    frames = np.lib.stride_tricks.as_strided(xp, shape=(n_frames, N_WIN80), strides=strides)
    return np.fft.rfft(frames * WIN80[None, :], n=N_FFT, axis=1)


def fast_istft80(X, orig_len):
    frames = np.fft.irfft(X, n=N_FFT, axis=1)[:, :N_WIN80] * WIN80[None, :]
    n_frames = frames.shape[0]
    out_len = (n_frames - 1) * HOP80 + N_WIN80
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    for i in range(n_frames):
        s = i * HOP80
        y[s : s + N_WIN80] += frames[i]
        wsum[s : s + N_WIN80] += WIN80_SQ
    y /= np.maximum(wsum, 1e-12)
    pad = N_WIN80 - HOP80
    return y[pad : pad + orig_len]


def extract_tracklet_submels(Px, trks, inst_freq=None):
    """
    Extract 4 temporal-quarter centered 32-band SEEVOC log-mel vectors (M, 4, 32)
    per tracklet for ultra-fast Sturim-Reynolds Anchor-Speaker Codebook scoring.
    """
    M = len(trks)
    if M == 0:
        return np.zeros((0, 4, N_MELS), dtype=np.float64)
    T = len(Px)
    if inst_freq is None:
        inst_freq = np.tile(FREQS[None, :], (T, 1))
    f_map = [[] for _ in range(T)]
    for ti, tr in enumerate(trks):
        for t, q in zip(tr["frames"], tr["qs"]):
            f_map[t].append((ti, float(F0_GRID[q])))

    out = np.zeros((M, 4, N_MELS), dtype=np.float64)
    for ti, tr in enumerate(trks):
        ts = np.asarray(tr["frames"], dtype=np.int32)
        qs = np.asarray(tr["qs"], dtype=np.int32)
        L_trk = len(ts)
        oth_f0 = np.full(L_trk, -1.0, dtype=np.float64)
        for li in range(L_trk):
            for oti, of0 in f_map[int(ts[li])]:
                if oti != ti:
                    oth_f0[li] = of0
                    break
        env_lp, frame_e, _, _ = seevoc_tracklet_frames_c(
            Px, inst_freq, DF, ts, F0_GRID[qs], oth_f0, SEEVOC_FREQS
        )
        m32 = env_lp @ SEEVOC36_TO_MEL32.T  # (L, 32)
        m32 -= np.mean(m32, axis=1, keepdims=True)
        edges = np.linspace(0, L_trk, 5, dtype=int)
        for qk in range(4):
            s0, s1 = edges[qk], edges[qk + 1]
            if s1 <= s0:
                s0 = min(qk, L_trk - 1)
                s1 = s0 + 1
            w_sub = frame_e[s0:s1] + 1e-12
            w_sub /= np.sum(w_sub)
            out[ti, qk] = np.sum(m32[s0:s1] * w_sub[:, None], axis=0)
    return out
