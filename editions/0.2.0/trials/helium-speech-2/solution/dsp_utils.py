import numpy as np

SR = 8000

def periodic_hann(n):
    return np.hanning(n + 1)[:-1].astype(np.float64)

def remove_dc(x):
    x = np.asarray(x, dtype=np.float64)
    return x - np.mean(x)

def stft_fast(x, n_fft=512, hop=128, win=None):
    """Exact analysis STFT returning (F, T) complex128."""
    if win is None:
        win = np.sqrt(periodic_hann(n_fft) + 0.0)
    pad = n_fft
    xp = np.pad(x, (pad, pad), mode='constant')
    # Ensure exact coverage of end
    rem = (len(xp) - n_fft) % hop
    if rem != 0:
        xp = np.pad(xp, (0, hop - rem), mode='constant')
    frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop]
    X = np.fft.rfft(frames * win[None, :], n=n_fft, axis=1)
    return X.T  # (F, T)

def istft_fast(X, length, n_fft=512, hop=128, win=None):
    """Exact COLA-normalized synthesis iSTFT returning length samples float64."""
    if win is None:
        win = np.sqrt(periodic_hann(n_fft) + 0.0)
    F, T = X.shape
    frames = np.fft.irfft(X.T, n=n_fft, axis=1) * win[None, :]
    out_len = (T - 1) * hop + n_fft
    out = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    w2 = win * win
    for t in range(T):
        st = t * hop
        out[st:st + n_fft] += frames[t]
        wsum[st:st + n_fft] += w2
    mask = wsum > 1e-12
    out[mask] /= wsum[mask]
    pad = n_fft
    return out[pad:pad + length]

def stft_frames_hann(x, n_fft=512, hop=128):
    """Periodic Hann analysis STFT returning (F, T) complex128, win=hann."""
    win = periodic_hann(n_fft)
    return stft_fast(x, n_fft=n_fft, hop=hop, win=win)

def istft_frames_hann(X, length, n_fft=512, hop=128):
    win = periodic_hann(n_fft)
    return istft_fast(X, length=length, n_fft=n_fft, hop=hop, win=win)

def make_mel_fb(n_mels=24, n_fft=512, sr=SR, fmin=50.0, fmax=3950.0):
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((freqs - l) / (c - l + 1e-12),
                                           (r - freqs) / (r - c + 1e-12)))
    fb[0, freqs < pts[1]] = 1.0
    fb[-1, freqs > pts[-2]] = 1.0
    # fb_avg averages power within each mel band; fb_interp maps mel band powers back to bins
    fb_avg = fb / (fb.sum(axis=1, keepdims=True) + 1e-12)
    fb_interp = fb / (fb.sum(axis=0, keepdims=True) + 1e-12)
    return fb, fb_avg, fb_interp

def make_dct_matrix(n_ceps, n_mels):
    n = np.arange(n_mels)
    k = np.arange(n_ceps)[:, None]
    D = np.cos(np.pi * k * (n + 0.5) / n_mels)
    D[0] *= np.sqrt(1.0 / n_mels)
    D[1:] *= np.sqrt(2.0 / n_mels)
    return D

def make_f0_grid(fmin=65.0, fmax=380.0, n_bins=128):
    return fmin * (2.0 ** (np.arange(n_bins) * (np.log2(fmax / fmin) / (n_bins - 1))))

def hann_window_deriv(n):
    """Exact time derivative of periodic Hann window (for frequency reassignment)."""
    idx = np.arange(n, dtype=np.float64)
    return (np.pi / n) * np.sin(2.0 * np.pi * idx / n)
