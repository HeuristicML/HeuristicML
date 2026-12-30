import numpy as np
from common import stft
from pitch import DF, F0G, K
def comb_feats(fidx, C, T, valid):
    # fidx: (T,) grid index; returns comb (T,K) normalized to max 1 per frame, and phase feats
    Cm = C[fidx].copy()
    Cm[~valid] = 0
    return Cm
def build_feats(Y, fa, fb, va, vb, Ca, Cb, KBmax=None):
    """Y complex (T,K); fa,fb: log-f0 (T,) ; va,vb voicing (T,); Ca,Cb (T,K) comb responses.
    returns X (T*K, nf) features."""
    T = Y.shape[0]
    mag = np.abs(Y) + 1e-4
    L = np.log(mag)
    Lmax = L.max()
    Ln = L - Lmax
    En = np.log(np.sum(mag**2, axis=1) + 1e-6)[:, None] - np.log(np.sum(mag**2) + 1e-6)
    k = np.arange(K)[None, :].repeat(T, 0).astype(float)
    feats = []
    feats.append(k)
    feats.append(Ln)
    def sh(A, dt, dk):
        out = np.roll(np.roll(A, dt, axis=0), dk, axis=1)
        if dt > 0: out[:dt] = A[0:1]
        if dt < 0: out[dt:] = A[-1:]
        if dk > 0: out[:, :dk] = out[:, dk:dk+1]
        if dk < 0: out[:, dk:] = out[:, dk-1:dk] if dk < 0 else out[:, dk:]
        return out
    for dt, dk in [(0,-2),(0,-1),(0,1),(0,2),(-1,0),(1,0),(-2,0),(2,0)]:
        feats.append(sh(Ln, dt, dk))
    feats.append(np.repeat(En, K, axis=1))
    feats.append(Ca); feats.append(Cb)
    feats.append(Ca/(Ca+Cb+1e-6)); 
    ph_a = 2*np.pi*k*DF/np.exp(fa)[:,None]; ph_b = 2*np.pi*k*DF/np.exp(fb)[:,None]
    feats += [np.cos(ph_a), np.sin(ph_a), np.cos(ph_b), np.sin(ph_b)]
    feats.append(np.repeat(va[:,None], K, 1)); feats.append(np.repeat(vb[:,None], K, 1))
    feats.append(np.repeat(fa[:,None], K, 1)); feats.append(np.repeat(fb[:,None], K, 1))
    # local energy ratio relative to smoothed neighborhood
    from scipy.ndimage import uniform_filter1d
    sm = uniform_filter1d(mag, size=9, axis=1)
    feats.append(np.log(mag/(sm+1e-6)))
    X = np.stack([f.reshape(-1) for f in feats], axis=1).astype(np.float32)
    return X
