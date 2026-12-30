import numpy as np
from numba import njit
from common import stft, istft
from pitch import viterbi2, make_combs, F0G, G
from feat import build_feats
LAGS = np.arange(23, 115).astype(np.int64)
LOGF_LAG = np.log(8000.0/LAGS.astype(float))
NL = len(LAGS)
W = 384
HOP = 128
K = 129
COMB = make_combs(hmax_hz=1000.0, width=2.5)
LOG_F0G = np.log(F0G)
@njit(cache=False)
def acf_numba(x, hop, T, lags, W):
    maxlag = lags.max()
    pad = W + 2*maxlag + 16
    L = x.shape[0]
    xp = np.zeros(L + 2*pad)
    xp[pad:pad+L] = x
    r = np.zeros((T, lags.shape[0]))
    for t in range(T):
        s0 = t*hop + pad - W//2
        e0 = 1e-9
        for n in range(W):
            e0 += xp[s0+n]*xp[s0+n]
        for j in range(lags.shape[0]):
            tau = lags[j]
            cr = 0.0; e2 = 1e-9
            for n in range(W):
                v = xp[s0+n+tau]
                cr += xp[s0+n]*v
                e2 += v*v
            r[t, j] = cr/np.sqrt(e0*e2)
    return r
def acf_r(x, T):
    return acf_numba(np.asarray(x, float), HOP, T, LAGS, W)
def pair_track(r, beta=10.0, sep=2, pen=3.0, band=3, mu=5.0, use_viterbi=True):
    T = r.shape[0]
    S = beta*(r[:,:,None] + r[:,None,:])
    idx = np.arange(NL)
    close = np.abs(idx[:,None]-idx[None,:]) <= sep
    S[:, close] -= pen*beta
    if use_viterbi:
        pa, pb = viterbi2(S, LOGF_LAG, band, mu)
    else:
        flat = S.reshape(T, -1); best = np.argmax(flat, 1)
        pa = best // NL; pb = best % NL
    return pa, pb
SAL = None
def analyse(mix, cfg):
    Y = stft(mix); T = Y.shape[0]
    r = acf_r(mix, T)
    pa, pb = pair_track(r, **cfg)
    tt = np.arange(T)
    ra = np.maximum(r[tt, pa], 0.0); rb = np.maximum(r[tt, pb], 0.0)
    sal_ext = []
    if SAL is not None:
        from tracker import harm_feats
        F, _, _ = harm_feats(Y)
        p = SAL.predict_proba(F.reshape(-1, F.shape[2]))[:,1].reshape(T, G)
        ga_s = np.argmin(np.abs(np.log(8000.0/LAGS[pa].astype(float))[:,None]-LOG_F0G[None,:]),1)
        gb_s = np.argmin(np.abs(np.log(8000.0/LAGS[pb].astype(float))[:,None]-LOG_F0G[None,:]),1)
        pa_s = p[tt, ga_s]; pb_s = p[tt, gb_s]
        sal_ext = [np.repeat(pa_s[:,None], K, 1).reshape(-1), np.repeat(pb_s[:,None], K, 1).reshape(-1), np.repeat(p.max(1)[:,None], K, 1).reshape(-1)]
    fa = np.log(8000.0/LAGS[pa].astype(float)); fb = np.log(8000.0/LAGS[pb].astype(float))
    ga = np.argmin(np.abs(fa[:,None]-LOG_F0G[None,:]), 1)
    gb = np.argmin(np.abs(fb[:,None]-LOG_F0G[None,:]), 1)
    Ca = COMB[ga]*ra[:,None]; Cb = COMB[gb]*rb[:,None]
    X = build_feats(Y, fa, fb, ra, rb, Ca, Cb)
    ext = np.stack([np.repeat(ra[:,None], K, 1).reshape(-1), np.repeat(rb[:,None], K, 1).reshape(-1)] + sal_ext, 1).astype(np.float32)
    X = np.concatenate([X, ext], 1)
    return Y, T, pa, pb, X
def separate(mix, mask_model, cfg):
    L = len(mix)
    Y, T, pa, pb, X = analyse(mix, cfg)
    m = np.clip(mask_model.predict(X).reshape(Y.shape), -0.2, 1.2)
    return istft(m*Y, L), istft((1-m)*Y, L)
