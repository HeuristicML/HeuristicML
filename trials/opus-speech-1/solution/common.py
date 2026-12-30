import os, glob, csv
import numpy as np
import soundfile as sf
SR = 8000

def read_wav(p):
    x, sr = sf.read(p, dtype='float32', always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    return x

def si_sdr(reference, estimate):
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    s, y = s - s.mean(), y - y.mean()
    projected = s * (np.sum(s*y) / (np.sum(s*s) + 1e-8))
    return 10*np.log10(np.sum(projected**2) / (np.sum((y-projected)**2) + 1e-8) + 1e-8)

def sisdri(mix, s1, s2, e1, e2):
    base = 0.5*(si_sdr(s1, mix) + si_sdr(s2, mix))
    a = 0.5*(si_sdr(s1, e1) + si_sdr(s2, e2))
    b = 0.5*(si_sdr(s1, e2) + si_sdr(s2, e1))
    return max(a, b) - base

class STFT:
    """Weighted overlap-add STFT with a sqrt-Hann window pair."""
    def __init__(self, win=256, hop=64):
        self.win, self.hop = win, hop
        n = np.arange(win)
        w = np.sqrt(0.5 - 0.5*np.cos(2*np.pi*(n+0.5)/win))
        norm = np.zeros(hop)
        for k in range(0, win, hop):
            norm += (w*w)[k:k+hop]
        self.w = (w/np.sqrt(norm.mean())).astype(np.float32)

    def fwd(self, x):
        win, hop = self.win, self.hop
        pad = win - hop
        T = len(x)
        nf = int(np.ceil((T + pad)/hop))
        buf = np.zeros(pad + nf*hop + win, dtype=np.float32)
        buf[pad:pad+T] = x
        idx = np.arange(nf)[:, None]*hop + np.arange(win)[None]
        return np.fft.rfft(buf[idx]*self.w, axis=1).astype(np.complex64)

    def inv(self, X, T):
        win, hop = self.win, self.hop
        pad = win - hop
        fr = np.fft.irfft(X, n=win, axis=1)*self.w
        nf = len(fr)
        out = np.zeros(pad + nf*hop + win)
        r = win//hop
        for k in range(r):
            seg = fr[:, k*hop:(k+1)*hop]
            out[k*hop:k*hop+nf*hop] += seg.reshape(-1)
        return out[pad:pad+T].astype(np.float32)

def list_ids(root):
    with open(os.path.join(root, 'ids.csv')) as f:
        rows = list(csv.DictReader(f))
    return rows
