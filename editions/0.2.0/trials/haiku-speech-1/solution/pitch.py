import numpy as np
from numba import njit
SR = 8000; NFFT = 256; HOP = 128
DF = SR / NFFT  # 31.25 Hz
K = NFFT//2 + 1
FMIN, FMAX_GRID = 70.0, 350.0
GRID_RATIO = 1.02
def make_grid():
    n = int(np.floor(np.log(FMAX_GRID/FMIN)/np.log(GRID_RATIO)))+1
    return FMIN*GRID_RATIO**np.arange(n)
F0G = make_grid()
G = len(F0G)
def make_combs(hmax_hz=1000.0, width=2.5, decay=0.0):
    C = np.zeros((G, K))
    kk = np.arange(K)
    for g, f in enumerate(F0G):
        h = 1
        while h*f <= hmax_hz:
            c = h*f/DF
            d = np.abs(kk - c)
            C[g] += np.maximum(0, 1 - d/width) * (h**(-decay))
            h += 1
        s = C[g].sum()
        if s > 0: C[g] /= s
    return C
@njit(cache=False)
def viterbi1(S, logf, band, mu):
    # S: (T, G) emission scores (higher better); logf: (G,) log f0
    T, Gn = S.shape
    V = S[0].copy()
    bp = np.zeros((T, Gn), np.int32)
    for t in range(1, T):
        Vn = np.empty(Gn)
        for a2 in range(Gn):
            best = -1e300; arg = 0
            lo = max(0, a2-band); hi = min(Gn, a2+band+1)
            for a in range(lo, hi):
                sc = V[a] - mu*abs(logf[a2]-logf[a])
                if sc > best:
                    best = sc; arg = a
            Vn[a2] = best + S[t, a2]
            bp[t, a2] = arg
        V = Vn
    path = np.zeros(T, np.int32)
    path[T-1] = np.argmax(V)
    for t in range(T-1, 0, -1):
        path[t-1] = bp[t, path[t]]
    return path
@njit(cache=False)
def viterbi2(S, logf, band, mu):
    # S: (T, G, G) pair emission; state (a,b). transitions factorized.
    T, Gn, _ = S.shape
    V = S[0].copy()
    bpa = np.zeros((T, Gn, Gn), np.int16)
    bpb = np.zeros((T, Gn, Gn), np.int16)
    for t in range(1, T):
        # step 1: over a
        M1 = np.empty((Gn, Gn)); A1 = np.zeros((Gn, Gn), np.int16)
        for a2 in range(Gn):
            lo = max(0, a2-band); hi = min(Gn, a2+band+1)
            for b in range(Gn):
                best = -1e300; arg = 0
                for a in range(lo, hi):
                    sc = V[a, b] - mu*abs(logf[a2]-logf[a])
                    if sc > best:
                        best = sc; arg = a
                M1[a2, b] = best; A1[a2, b] = arg
        # step 2: over b
        for a2 in range(Gn):
            for b2 in range(Gn):
                lo = max(0, b2-band); hi = min(Gn, b2+band+1)
                best = -1e300; arg = 0
                for b in range(lo, hi):
                    sc = M1[a2, b] - mu*abs(logf[b2]-logf[b])
                    if sc > best:
                        best = sc; arg = b
                V[a2, b2] = best + S[t, a2, b2]
                bpb[t, a2, b2] = arg
                bpa[t, a2, b2] = A1[a2, arg]
    # backtrack
    pa = np.zeros(T, np.int32); pb = np.zeros(T, np.int32)
    best = -1e300; ia = 0; ib = 0
    for a in range(Gn):
        for b in range(Gn):
            if V[a, b] > best:
                best = V[a, b]; ia = a; ib = b
    pa[T-1] = ia; pb[T-1] = ib
    for t in range(T-1, 0, -1):
        na = bpa[t, pa[t], pb[t]]; nb = bpb[t, pa[t], pb[t]]
        pa[t-1] = na; pb[t-1] = nb
    return pa, pb
