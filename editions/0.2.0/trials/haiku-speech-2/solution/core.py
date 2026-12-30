import os, glob, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import soundfile as sf
import numba as nb

FS = 8000
FLOOR = 1e-7
NF = 512
HOP = 128
NB = NF//2 + 1
DF = FS/NF
FMIN, FMAX = 70.0, 400.0
NG = 100
GRID = FMIN*(FMAX/FMIN)**(np.arange(NG)/(NG-1))
HMAX = 10
FCUT = 2000.0


def read_wav(p):
    x, sr = sf.read(p, dtype='float64')
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x


def si_sdr(reference, estimate):
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    s, y = s - s.mean(), y - y.mean()
    projected = s * (np.sum(s*y) / (np.sum(s*s) + 1e-8))
    return 10*np.log10(np.sum(projected**2) / (np.sum((y-projected)**2) + 1e-8) + 1e-8)


class STFT:
    def __init__(self, nfft=NF, hop=HOP):
        self.n = nfft
        self.h = hop
        self.win = 0.5 - 0.5*np.cos(2*np.pi*np.arange(nfft)/nfft)
        self.w2 = self.win**2

    def nframes(self, L):
        n, h = self.n, self.h
        Lp = n + L + n
        extra = (-(Lp - n)) % h
        Lp += extra
        return 1 + (Lp - n)//h

    def fwd(self, x):
        n, h = self.n, self.h
        L = len(x)
        T = self.nframes(L)
        xp = np.zeros(n + h*(T-1) + n)
        xp[n:n+L] = x
        idx = np.arange(n)[None, :] + h*np.arange(T)[:, None]
        return np.fft.rfft(xp[idx]*self.win, axis=1)

    def inv(self, X, L):
        n, h = self.n, self.h
        T = X.shape[0]
        fr = np.fft.irfft(X, n=n, axis=1)*self.win
        Lp = h*(T-1) + n
        y = np.zeros(Lp)
        w = np.zeros(Lp)
        for t in range(T):
            s = h*t
            y[s:s+n] += fr[t]
            w[s:s+n] += self.w2
        y = y/np.maximum(w, 1e-8)
        return y[n:n+L]


def lp_norm(X):
    P = np.abs(X)**2
    LP = np.log(P+1e-9)
    kmax = int(FCUT/DF)
    ref = np.percentile(LP[:, :kmax], 95, axis=1, keepdims=True)
    return LP - ref


def harm_positions():
    pos = np.zeros((NG, HMAX))
    valid = np.zeros((NG, HMAX), bool)
    for h in range(1, HMAX+1):
        pos[:, h-1] = h*GRID/DF
        valid[:, h-1] = (h*GRID <= FCUT)
    subpos = np.zeros((NG, 5))
    for h in range(1, 6):
        subpos[:, h-1] = (h-0.5)*GRID/DF
    return pos, valid, subpos


POS, VALID, SUBPOS = harm_positions()


def interp_at(LPn, pos):
    p = np.clip(pos, 0, NB-1.001)
    i0 = np.floor(p).astype(int)
    w = p - i0
    v0 = LPn[:, i0]
    v1 = LPn[:, i0+1]
    return v0*(1-w)[None] + v1*w[None]


def peak_at(LPn, pos):
    res = None
    for d in (-1, 0, 1):
        p = np.clip(np.round(pos).astype(int)+d, 0, NB-1)
        v = LPn[:, p]
        res = v if res is None else np.maximum(res, v)
    return res


def features(LPn):
    T = LPn.shape[0]
    v = interp_at(LPn, POS)
    mx = peak_at(LPn, POS)
    sub = interp_at(LPn, SUBPOS)
    valid = VALID[None].astype(float)
    v = v*valid
    mx = mx*valid
    nh = valid.sum(2)
    f = []
    f.append(v)
    f.append(mx)
    f.append(sub)
    summ = np.stack([v[:, :, :3].mean(2), mx.sum(2)/np.maximum(nh, 1),
                     np.broadcast_to(np.log(GRID)[None], (T, NG))], 2)
    f.append(summ)
    f.append(np.ones((T, NG, 1)))
    F = np.concatenate(f, axis=2)
    return F.astype(np.float32)


def frame_centers(T):
    return (np.arange(T)*HOP - NF//2).astype(int)


def yin_cmnd(seg, tmin, tmax):
    T, N = seg.shape
    W = N - tmax
    a = seg[:, :W]
    nfft = 1
    while nfft < N + W:
        nfft *= 2
    Fa = np.fft.rfft(a, n=nfft, axis=1)
    Fs = np.fft.rfft(seg, n=nfft, axis=1)
    r = np.fft.irfft(np.conj(Fa)*Fs, n=nfft, axis=1)[:, :tmax+1]
    cs = np.cumsum(seg**2, axis=1)
    E0 = cs[:, W-1]
    Etau = np.zeros((T, tmax+1))
    for tau in range(tmax+1):
        Etau[:, tau] = cs[:, W-1+tau] - (cs[:, tau-1] if tau > 0 else 0.0)
    d = E0[:, None] + Etau - 2*r
    d[:, 0] = 0
    cum = np.cumsum(d, axis=1)
    taus = np.arange(tmax+1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:]*taus[1:][None, :]/np.maximum(cum[:, 1:], 1e-12)
    return d, cmnd


def yin_pick(d, cmnd, tmin, tmax, thr):
    T = d.shape[0]
    tau = np.full(T, -1.0)
    conf = np.zeros(T)
    for t in range(T):
        c = cmnd[t, tmin:tmax+1]
        cand = None
        for i in range(1, len(c)-1):
            if c[i] < thr and c[i] <= c[i-1] and c[i] <= c[i+1]:
                cand = i
                break
        if cand is None:
            i = int(np.argmin(c))
            if c[i] < 0.5:
                cand = i
        if cand is not None:
            i = cand + tmin
            if 1 <= i-tmin and i+1 <= tmax:
                y0, y1, y2 = cmnd[t, i-1], cmnd[t, i], cmnd[t, i+1]
                den = (y0 - 2*y1 + y2)
                off = 0.5*(y0 - y2)/den if abs(den) > 1e-12 else 0.0
                tau[t] = i + np.clip(off, -1, 1)
            else:
                tau[t] = i
            conf[t] = 1 - cmnd[t, int(round(tau[t]))]
    return tau, conf


def yin_at_centers(x, centers, W=320, fmin=70, fmax=400, thr=0.15):
    tmin = int(np.floor(FS/fmax))
    tmax = int(np.ceil(FS/fmin))+1
    PADV = 4096
    xp = np.concatenate([np.zeros(PADV), x, np.zeros(PADV)])
    N = W+tmax
    starts = centers + PADV - W//2
    idx = starts[:, None] + np.arange(N)[None, :]
    seg = xp[idx]
    d, cm = yin_cmnd(seg, tmin, tmax)
    tau, conf = yin_pick(d, cm, tmin, tmax, thr)
    f0 = np.where(tau > 0, FS/np.maximum(tau, 1e-3), 0.0)
    return f0, conf


def true_targets(f1, c1, f2, c2, tol=0.03):
    T = len(f1)
    y = np.zeros((T, NG), np.float32)
    for f, c in ((f1, c1), (f2, c2)):
        vv = (f > 0) & (c > 0.7)
        ratio = np.abs(GRID[None, :]/np.maximum(f[:, None], 1e-3) - 1)
        y += ((ratio < tol) & vv[:, None]).astype(np.float32)
    return np.minimum(y, 1.0)


def pitch_tracks_greedy(S, sep=0.06):
    T = S.shape[0]
    lg = np.log(GRID)
    g1 = np.argmax(S, 1)
    dist = np.abs(lg[None, :]-lg[g1][:, None])
    g2 = np.argmax(np.where(dist > np.log(1+sep), S, -1e9), 1)
    fa = GRID[g1]
    fb = GRID[g2]
    return np.minimum(fa, fb), np.maximum(fa, fb)


def comb_mask(fA, fB, sig_rel=0.01, sig_min=15.0, delta=0.05):
    f = np.arange(NB)*DF

    def comb(f0):
        h = f[None, :]/np.maximum(f0, 1.0)[:, None]
        n = np.maximum(1, np.round(h))
        dev = (h-n)*f0[:, None]
        sig = np.maximum(sig_min, sig_rel*f[None, :])
        return np.exp(-0.5*(dev/sig)**2)
    vA = fA > 0
    vB = fB > 0
    CA = np.where(vA[:, None], comb(fA), 0.0)
    CB = np.where(vB[:, None], comb(fB), 0.0)
    W = (CA+delta)/(CA+CB+2*delta)
    W = np.where((vA | vB)[:, None], W, 0.5)
    return W
