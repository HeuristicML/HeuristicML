"""Core STFT / evaluation utilities. No gradient-based methods anywhere."""
import numpy as np

SR = 8000
NFFT = 256
HOP = 64
WIN = np.sqrt(np.hanning(NFFT + 1)[:-1]).astype(np.float64)


def getwin(nfft):
    return np.sqrt(np.hanning(nfft + 1)[:-1])


def stft(x, nfft=NFFT, hop=HOP, win=None):
    if win is None:
        win = getwin(nfft)
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    pad = nfft // 2
    xp = np.pad(x, (pad, pad + hop))
    nfr = 1 + (len(xp) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfr)[:, None]
    frames = xp[idx] * win
    X = np.fft.rfft(frames, n=nfft, axis=1)
    return X[:nfr].T  # (F, T)


def istft(X, hop=HOP, win=None, length=None, nfft=NFFT):
    if win is None:
        win = getwin(nfft)
    frames = np.fft.irfft(X.T, n=nfft, axis=1) * win
    nfr = frames.shape[0]
    out_len = nfft + hop * (nfr - 1)
    y = np.zeros(out_len)
    wsum = np.zeros(out_len)
    w2 = win ** 2
    for i in range(nfr):
        s = i * hop
        y[s:s + nfft] += frames[i]
        wsum[s:s + nfft] += w2
    y /= np.maximum(wsum, 1e-8)
    pad = nfft // 2
    y = y[pad:]
    if length is not None:
        y = y[:length]
    return y


def si_sdr(ref, est):
    s = np.asarray(ref, dtype=np.float64)
    y = np.asarray(est, dtype=np.float64)
    s = s - s.mean(); y = y - y.mean()
    proj = s * (np.sum(s * y) / (np.sum(s * s) + 1e-8))
    return 10 * np.log10(np.sum(proj ** 2) / (np.sum((y - proj) ** 2) + 1e-8) + 1e-8)


def pair_sisdr(s1, s2, e1, e2):
    a = 0.5 * (si_sdr(s1, e1) + si_sdr(s2, e2))
    b = 0.5 * (si_sdr(s1, e2) + si_sdr(s2, e1))
    return max(a, b)


def evaluate(mix, s1, s2, e1, e2):
    base = 0.5 * (si_sdr(s1, mix) + si_sdr(s2, mix))
    return pair_sisdr(s1, s2, e1, e2) - base
