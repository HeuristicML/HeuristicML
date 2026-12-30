"""Pitch salience + discrete Viterbi tracking (signal transforms + discrete search only)."""
import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter1d

SR = 8000
F0MIN, F0MAX, F0STEP = 60.0, 450.0, 1.0
F0S = np.arange(F0MIN, F0MAX + 1e-6, F0STEP)
NC = len(F0S)
NH = 16
_BANKS = {}


def bank(nfft, nh=NH, hdecay=0.5):
    key = (nfft, nh, hdecay)
    if key in _BANKS:
        return _BANKS[key]
    nf = nfft // 2 + 1
    df = SR / nfft
    M = np.zeros((NC, nf), dtype=np.float32)
    for c, f0 in enumerate(F0S):
        ws = 0.0
        for h in range(1, nh + 1):
            pos = h * f0 / df
            if pos > nf - 2:
                break
            i = int(pos); fr = pos - i
            w = 1.0 / (h ** hdecay)
            M[c, i] += w * (1 - fr); M[c, i + 1] += w * fr
            ws += w
        M[c] /= max(ws, 1e-6)
    _BANKS[key] = M
    return M


def whiten(mag, nfft=256, smooth_hz=420.0, pos=False):
    df = SR / nfft
    k = max(3, int(round(smooth_hz / df)) | 1)
    ref = max(np.percentile(mag, 99), 1e-9)
    L = np.log(mag + 1e-4 * ref)
    env = uniform_filter1d(L, size=k, axis=0, mode='nearest')
    W = L - env
    if pos:
        W = np.maximum(W, 0.0)
    return W


def salience(mag, nfft=256, pos=False, hdecay=0.5):
    W = whiten(mag, nfft, pos=pos)
    return bank(nfft, hdecay=hdecay) @ W.astype(np.float32)


@njit(cache=True, nogil=True)
def _viterbi(S, bias, jump, switch, uv, band):
    nc, T = S.shape
    dp = np.zeros(nc + 1)
    back = np.zeros((T, nc + 1), dtype=np.int32)
    for c in range(nc):
        dp[c] = S[c, 0] - bias
    dp[nc] = uv
    for t in range(1, T):
        nd = np.zeros(nc + 1)
        bestv = -1e9; bi = 0
        for c in range(nc):
            if dp[c] > bestv:
                bestv = dp[c]; bi = c
        duv = dp[nc]
        for c in range(nc):
            best = duv - switch; bp = nc
            lo = max(0, c - band); hi = min(nc, c + band + 1)
            for p in range(lo, hi):
                v = dp[p] - jump * abs(p - c)
                if v > best:
                    best = v; bp = p
            v = bestv - 2.0 * switch
            if v > best:
                best = v; bp = bi
            nd[c] = best + S[c, t] - bias
            back[t, c] = bp
        best = duv; bp = nc
        if bestv - switch > best:
            best = bestv - switch; bp = bi
        nd[nc] = best + uv
        back[t, nc] = bp
        dp = nd
    path = np.zeros(T, dtype=np.int32)
    b = 0; bv = -1e9
    for c in range(nc + 1):
        if dp[c] > bv:
            bv = dp[c]; b = c
    path[T - 1] = b
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def track_from_S(S, bias=0.25, jump=0.05, switch=0.45, uv=0.15, band=10):
    S = np.ascontiguousarray(S, dtype=np.float64)
    path = _viterbi(S, bias, jump, switch, uv, band)
    f0 = np.where(path < NC, F0S[np.minimum(path, NC - 1)], 0.0)
    sal = S[np.minimum(path, NC - 1), np.arange(S.shape[1])]
    sal = np.where(path < NC, sal, 0.0)
    return f0, sal


def track_pitch(mag, nfft=256, pos=False, **kw):
    S = salience(mag, nfft, pos=pos)
    f0, sal = track_from_S(S, **kw)
    return f0, sal, S


def residual_salience(mag, f0a, nfft=256, width_hz=22.0, minfrac=0.35, pos=True):
    df = SR / nfft
    nf = nfft // 2 + 1
    freq = np.arange(nf) * df
    W = whiten(mag, nfft, pos=pos)
    f0s = np.where(f0a > 0, f0a, 200.0)
    r = freq[:, None] / f0s[None, :]
    d = np.abs(freq[:, None] - np.round(r) * f0s[None, :])
    cov = ((d < width_hz) & (f0a > 0)[None, :]).astype(np.float32)
    M = bank(nfft)
    num = M @ (W.astype(np.float32) * (1 - cov))
    den = M @ (1 - cov)
    S2 = num / np.maximum(den, 1e-3)
    S2 = np.where(den > minfrac, S2, -1.0)
    return S2


def second_pitch(mag, f0a, nfft=256, width_hz=22.0, **kw):
    S2 = residual_salience(mag, f0a, nfft, width_hz)
    kw.setdefault('uv', 0.0); kw.setdefault('bias', 0.20)
    return track_from_S(S2, **kw)


# ---- joint two-track pitch tracking with mutual exclusion (discrete Viterbi) ----
_LOGR = None


def _pen_matrix(alpha=0.55, sigma=0.055):
    global _LOGR
    lr = np.log(F0S[:, None] / F0S[None, :])
    p = alpha * np.exp(-(lr / sigma) ** 2)
    p += alpha * np.exp(-((np.abs(lr) - np.log(2)) / sigma) ** 2)
    p += 0.5 * alpha * np.exp(-((np.abs(lr) - np.log(3)) / sigma) ** 2)
    P = np.zeros((NC, NC + 1), dtype=np.float64)
    P[:, :NC] = p
    return P


_PEN = None


def two_track(S, iters=2, switch=1.6, jump=0.05, uv=0.15, bias=0.25, alpha=0.55):
    global _PEN
    if _PEN is None:
        _PEN = _pen_matrix(alpha)
    T = S.shape[1]
    fa, sa = track_from_S(S, bias=bias, jump=jump, switch=switch, uv=uv)
    fb = np.zeros(T); sb = np.zeros(T)
    idxa = np.where(fa > 0, np.round((fa - F0MIN) / F0STEP).astype(int), NC)
    for it in range(iters):
        SB = S - _PEN[:, idxa]
        fb, sb = track_from_S(SB, bias=bias, jump=jump, switch=switch, uv=uv)
        idxb = np.where(fb > 0, np.round((fb - F0MIN) / F0STEP).astype(int), NC)
        SA = S - _PEN[:, idxb]
        fa, sa = track_from_S(SA, bias=bias, jump=jump, switch=switch, uv=uv)
        idxa = np.where(fa > 0, np.round((fa - F0MIN) / F0STEP).astype(int), NC)
    return fa, fb, sa, sb
