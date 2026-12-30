import os, glob, numpy as np, soundfile as sf
DATA = '/data'
def read_wav(p):
    x, sr = sf.read(p, dtype='float64')
    assert sr == 8000
    if x.ndim > 1: x = x[:, 0]
    return x
def si_sdr(reference, estimate):
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    s, y = s - s.mean(), y - y.mean()
    projected = s * (np.sum(s*y) / (np.sum(s*s) + 1e-8))
    return 10*np.log10(np.sum(projected**2) / (np.sum((y-projected)**2) + 1e-8) + 1e-8)
def score_pair(s1, s2, mix, e1, e2):
    base = 0.5*(si_sdr(s1, mix) + si_sdr(s2, mix))
    a = 0.5*(si_sdr(s1, e1) + si_sdr(s2, e2))
    b = 0.5*(si_sdr(s2, e1) + si_sdr(s1, e2))
    return max(a, b) - base, base
WIN = None
def stft(x, n_fft=256, hop=128):
    w = np.hanning(n_fft+1)[:-1] if False else np.sqrt(np.hanning(n_fft+2)[1:-1])  # sqrt-hann analysis/synthesis
    pad = n_fft//2
    xp = np.pad(x, (pad, pad + n_fft))
    n = 1 + (len(x) + 2*pad - n_fft + n_fft - 1)//hop
    n = (len(xp) - n_fft)//hop + 1
    idx = np.arange(n_fft)[None, :] + hop*np.arange(n)[:, None]
    frames = xp[idx] * w[None, :]
    return np.fft.rfft(frames, axis=1)  # (T, F)
def istft(S, length, n_fft=256, hop=128):
    w = np.sqrt(np.hanning(n_fft+2)[1:-1])
    T = S.shape[0]
    frames = np.fft.irfft(S, n=n_fft, axis=1) * w[None, :]
    total = n_fft + hop*(T-1)
    out = np.zeros(total)
    norm = np.zeros(total)
    for t in range(T):
        out[t*hop:t*hop+n_fft] += frames[t]
        norm[t*hop:t*hop+n_fft] += w*w
    out = out/np.maximum(norm, 1e-8)
    pad = n_fft//2
    return out[pad:pad+length]
def list_split(split):
    files = sorted(glob.glob(f'{DATA}/{split}/input/*.wav'))
    return [os.path.basename(f)[:-4] for f in files]
def load_item(split, uid):
    mix = read_wav(f'{DATA}/{split}/input/{uid}.wav')
    s1 = read_wav(f'{DATA}/{split}/s1/{uid}.wav')
    s2 = read_wav(f'{DATA}/{split}/s2/{uid}.wav')
    return mix, s1, s2
