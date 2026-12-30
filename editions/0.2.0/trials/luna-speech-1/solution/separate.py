"""Independent pitch/periodicity-guided single-channel speech separator."""
import glob
import os
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from scipy.ndimage import median_filter, gaussian_filter1d

SR = 8000
NFFT = 512
HOP = 80
_ACF_N = 1024
_PITCH = np.arange(65.0, 351.0, 1.0, dtype=np.float32)
_LAGS = np.arange(12, 124)

# Positive, tapered period-comb templates for direct autocorrelation matching.
_COMBS = np.zeros((len(_PITCH), len(_LAGS)), dtype=np.float32)
for _i, _f0 in enumerate(_PITCH):
    for _h in range(1, 9):
        _lag = _h * SR / float(_f0)
        if _lag >= 124:
            break
        _COMBS[_i] += np.exp(-0.5 * ((_LAGS - _lag) / 1.0) ** 2) / (_h ** 0.6)
_COMBS /= np.linalg.norm(_COMBS, axis=1, keepdims=True) + 1e-8


def _stft(x):
    return stft(x, fs=SR, window="hann", nperseg=NFFT,
                noverlap=NFFT - HOP, nfft=NFFT,
                boundary="zeros", padded=True)[2]


def _acf_scores(x, nframes):
    """Framewise normalized autocorrelation plus candidate pitch salience."""
    half = _ACF_N // 2
    xx = np.pad(np.asarray(x, dtype=np.float32), (half, half + HOP))
    frames = np.stack([xx[t * HOP:t * HOP + _ACF_N] for t in range(nframes)], axis=0)
    frames *= np.hanning(_ACF_N).astype(np.float32)[None, :]
    z = np.fft.rfft(frames, n=2 * _ACF_N, axis=1)
    ac = np.fft.irfft(z * np.conj(z), n=2 * _ACF_N, axis=1)[:, :124]
    ac /= ac[:, 0:1] + 1e-9
    periodicity = np.maximum(ac[:, _LAGS], 0.0)
    return periodicity, periodicity @ _COMBS.T


def _pitch_tracks(x, nframes):
    """Greedy first/second periodic tracks, with direct residual comb subtraction."""
    periodicity, scores = _acf_scores(x, nframes)
    first_idx = np.argmax(scores, axis=1)
    first_raw = _PITCH[first_idx]
    first_score = scores[np.arange(nframes), first_idx].astype(np.float32)
    second_raw = np.empty(nframes, dtype=np.float32)
    second_score_best = np.empty(nframes, dtype=np.float32)
    for t in range(nframes):
        atom = _COMBS[first_idx[t]]
        v = periodicity[t]
        amp = max(0.0, float(atom @ v) / (float(atom @ atom) + 1e-9))
        residual = np.maximum(v - amp * atom, 0.0)
        second_score = _COMBS @ residual
        ratio = np.maximum(_PITCH / first_raw[t], first_raw[t] / _PITCH)
        # Avoid attributing the same autocorrelation peaks to an octave / harmonic copy.
        harmonic = np.minimum.reduce([np.abs(ratio - 2.0),
                                      np.abs(ratio - 3.0),
                                      np.abs(ratio - 4.0)]) < 0.07
        second_score[harmonic] = -1e5
        j = int(np.argmax(second_score))
        second_raw[t] = _PITCH[j]
        second_score_best[t] = second_score[j]
    first = median_filter(first_raw, size=3, mode="nearest").astype(np.float32)
    second = median_filter(second_raw, size=3, mode="nearest").astype(np.float32)
    return first, second, first_raw.astype(np.float32), second_raw, first_score, second_score_best


def _two_centres(log_pitch):
    """Robust 1-D two-cluster centres for the dominant pitch observations."""
    c = np.percentile(log_pitch, [25.0, 75.0]).astype(np.float64)
    for _ in range(16):
        lab = np.argmin(np.abs(log_pitch[:, None] - c[None, :]), axis=1)
        for k in range(2):
            if np.any(lab == k):
                c[k] = np.mean(log_pitch[lab == k])
    return c


def _track_identity(log_pitch, centres):
    """Two-state Viterbi smoothing of the dominant-pitch identity over an utterance."""
    n = len(log_pitch)
    emission = -0.5 * ((log_pitch[:, None] - centres[None, :]) / 0.20) ** 2
    dp = np.empty((n, 2), dtype=np.float64)
    back = np.zeros((n, 2), dtype=np.int8)
    dp[0] = emission[0]
    switch_cost = 0.8
    for t in range(1, n):
        for state in range(2):
            prev = dp[t - 1] + np.where(np.arange(2) == state, 0.0, -switch_cost)
            best = int(np.argmax(prev))
            dp[t, state] = prev[best] + emission[t, state]
            back[t, state] = best
    labels = np.empty(n, dtype=np.int8)
    labels[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 1, 0, -1):
        labels[t - 1] = back[t, labels[t]]
    return labels


def _harmonic_map(pitches, nfreq, width=1.1):
    grid = np.arange(nfreq, dtype=np.float32)
    q = np.zeros((nfreq, len(pitches)), dtype=np.float32)
    for t, f0 in enumerate(pitches):
        nh = min(24, int(3900.0 / float(f0)))
        for h in range(1, nh + 1):
            pos = h * float(f0) / (SR / NFFT)
            if pos >= nfreq:
                break
            q[:, t] += np.exp(-0.5 * ((grid - pos) / width) ** 2) / (h ** 0.6)
    return q


def separate(x, return_features=False):
    """Return two complementary, finite float32 waveform estimates for one mix."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = len(x)
    if n == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    X = _stft(x)
    nfreq, nframes = X.shape
    p1, p2, p1_raw, p2_raw, pitch_score, residual_score = _pitch_tracks(x, nframes)
    logp = np.log(np.maximum(p1, 1.0)).astype(np.float64)
    centres = _two_centres(logp)
    labels = _track_identity(logp, centres)
    low = int(np.argmin(centres))

    q1 = _harmonic_map(p1, nfreq)
    q2 = _harmonic_map(p2, nfreq)
    qlow = np.zeros_like(q1)
    qhigh = np.zeros_like(q1)
    qlow[:, labels == low] += q1[:, labels == low]
    qhigh[:, labels != low] += q1[:, labels != low]
    p2low = np.abs(np.log(p2) - centres[low]) <= np.abs(np.log(p2) - centres[1 - low])
    qlow[:, p2low] += q2[:, p2low]
    qhigh[:, ~p2low] += q2[:, ~p2low]

    power = (np.abs(X) ** 2).astype(np.float32)
    normalized = power / (np.sum(power, axis=0, keepdims=True) + 1e-9)
    profiles = np.empty((2, nfreq), dtype=np.float32)
    for k in range(2):
        sel = labels == k
        if np.any(sel):
            profiles[k] = np.mean(normalized[:, sel], axis=1)
        else:
            profiles[k].fill(1.0 / nfreq)
        profiles[k] = gaussian_filter1d(profiles[k], 4.0, mode="nearest")
    env_low = profiles[low] / (profiles[0] + profiles[1] + 1e-9)
    mask = (qlow + env_low[:, None]) / (qlow + qhigh + 1.0 + 1e-9)
    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)

    y1 = istft(mask * X, fs=SR, window="hann", nperseg=NFFT,
               noverlap=NFFT - HOP, nfft=NFFT, boundary=True)[1][:n]
    y2 = istft((1.0 - mask) * X, fs=SR, window="hann", nperseg=NFFT,
               noverlap=NFFT - HOP, nfft=NFFT, boundary=True)[1][:n]
    y1 = np.nan_to_num(y1, copy=False).astype(np.float32)
    y2 = np.nan_to_num(y2, copy=False).astype(np.float32)
    if return_features:
        return y1, y2, _quality_features(x, y1, y2, p1_raw, p2_raw,
                                        pitch_score, residual_score)
    return y1, y2


def _quality_features(x, y1, y2, p1, p2, score1, score2):
    """Unsupervised per-recording confidence features for a small tree calibrator."""
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(y1, dtype=np.float64)
    v = np.asarray(y2, dtype=np.float64)
    e1 = float(np.mean(u * u))
    e2 = float(np.mean(v * v))
    ex = float(np.mean(x * x))
    def corr(a, b):
        return float((a @ b) / (np.sqrt((a @ a) * (b @ b)) + 1e-10))
    f = [np.log((e1 + 1e-12) / (e2 + 1e-12)),
         np.log((e1 + e2 + 1e-12) / (ex + 1e-12)),
         corr(u, v), corr(u, x), corr(v, x),
         np.std(u) / (np.std(x) + 1e-8), np.std(v) / (np.std(x) + 1e-8)]
    for win in (80, 240, 800, 1600):
        n = (len(x) // win) * win
        if n < win * 2:
            f.extend((0.0, 0.0))
        else:
            e_u = np.sqrt(np.mean(u[:n].reshape(-1, win) ** 2, axis=1))
            e_v = np.sqrt(np.mean(v[:n].reshape(-1, win) ** 2, axis=1))
            f.append(float(np.corrcoef(e_u, e_v)[0, 1]) if len(e_u) > 2 else 0.0)
            f.append(float(np.std(e_u - e_v) /
                           (np.std(e_u) + np.std(e_v) + 1e-8)))
    z = np.log(np.maximum(p1, 1.0)).astype(np.float64)
    c = np.percentile(z, [25.0, 75.0])
    for _ in range(12):
        lab0 = np.argmin(np.abs(z[:, None] - c[None, :]), axis=1)
        for k in range(2):
            if np.any(lab0 == k):
                c[k] = np.mean(z[lab0 == k])
    lab0 = np.argmin(np.abs(z[:, None] - c[None, :]), axis=1)
    count = np.bincount(lab0, minlength=2).astype(np.float64) / max(1, len(lab0))
    f.extend((c[1] - c[0], count[0], count[1],
              np.mean(score1), np.std(score1), np.percentile(score1, 10),
              np.percentile(score1, 90), np.mean(lab0[1:] != lab0[:-1]),
              np.std(z), np.mean(p1), np.std(p1),
              np.mean(score2), np.std(score2),
              np.mean(np.abs(np.log(np.maximum(p2, 1.0) / np.maximum(p1, 1.0)))),
              np.std(np.log(np.maximum(p2, 1.0) / np.maximum(p1, 1.0))),
              np.mean((np.maximum(p1, p2) / np.minimum(p1, p2)) > 1.4)))
    return np.nan_to_num(np.asarray(f, dtype=np.float32), nan=0.0,
                         posinf=0.0, neginf=0.0)


def _si_sdr(s, y):
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    s = s - s.mean()
    y = y - y.mean()
    p = s * (np.sum(s * y) / (np.sum(s * s) + 1e-8))
    return 10.0 * np.log10(np.sum(p * p) /
                           (np.sum((y - p) ** 2) + 1e-8) + 1e-8)


def _fit_calibrator(cal_dir="/data/dev"):
    """Fit one non-gradient tree ensemble per mask-shrink strength, using dev labels."""
    paths = sorted(glob.glob(os.path.join(cal_dir, "input", "*.wav")))
    if len(paths) < 100 or not os.path.isdir(os.path.join(cal_dir, "s1")):
        return None
    from sklearn.ensemble import ExtraTreesRegressor
    strengths = np.asarray([0.35, 0.50, 0.65, 0.80, 1.00], dtype=np.float32)
    feats = np.empty((len(paths), 31), dtype=np.float32)
    targets = np.empty((len(paths), len(strengths)), dtype=np.float32)
    for i, path in enumerate(paths):
        x, sr = sf.read(path, dtype="float32")
        if x.ndim > 1:
            x = np.mean(x, axis=1, dtype=np.float32)
        if sr != SR:
            continue
        y1, y2, feat = separate(x, return_features=True)
        feats[i] = feat
        name = os.path.basename(path)
        a, _ = sf.read(os.path.join(cal_dir, "s1", name), dtype="float32")
        b, _ = sf.read(os.path.join(cal_dir, "s2", name), dtype="float32")
        base = 0.5 * (_si_sdr(a, x) + _si_sdr(b, x))
        for j, alpha in enumerate(strengths):
            u = alpha * y1 + (1.0 - alpha) * 0.5 * x
            v = alpha * y2 + (1.0 - alpha) * 0.5 * x
            targets[i, j] = max(0.5 * (_si_sdr(a, u) + _si_sdr(b, v)),
                                0.5 * (_si_sdr(a, v) + _si_sdr(b, u))) - base
    models = []
    for j in range(len(strengths)):
        model = ExtraTreesRegressor(n_estimators=120, max_depth=8,
                                    min_samples_leaf=20, max_features=0.9,
                                    n_jobs=4, random_state=43 + j)
        model.fit(feats, targets[:, j])
        models.append(model)
    return strengths, models


def main():
    test_dir = os.environ.get("TEST_DIR", "/data/test")
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    cal_setting = os.environ.get("CALIBRATE", "/data/dev")
    calibrator = None if cal_setting in ("", "0", "none", "None") else _fit_calibrator(cal_setting)
    files = sorted(glob.glob(os.path.join(test_dir, "input", "*.wav")))
    for path in files:
        x, sr = sf.read(path, dtype="float32")
        if x.ndim > 1:
            x = np.mean(x, axis=1, dtype=np.float32)
        if sr != SR:
            raise ValueError("expected 8 kHz WAV input")
        if calibrator is None:
            y1, y2 = separate(x)
        else:
            strengths, models = calibrator
            y1, y2, feat = separate(x, return_features=True)
            predictions = np.asarray([m.predict(feat[None, :])[0] for m in models])
            predictions = np.r_[0.0, predictions]
            alpha = float(np.r_[0.0, strengths][int(np.argmax(predictions))])
            y1 = alpha * y1 + (1.0 - alpha) * 0.5 * x
            y2 = alpha * y2 + (1.0 - alpha) * 0.5 * x
        base = os.path.splitext(os.path.basename(path))[0]
        np.stack((y1, y2)).astype("<f4", copy=False).tofile(
            os.path.join(out_dir, base + ".f32"))


if __name__ == "__main__":
    main()
