"""Estimate local ridge models from empirical moments in lead and VIL bins."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import numpy as np
import scipy.linalg as la
from trees import point

lib = ct.CDLL('./projection.so')
lib.ordered.restype = None
lib.project.restype = None
lib.select_cols.restype = None


def stats(x, y, fs, njobs):
    # Last 8 columns: 6 exceedances, true intensity, and 1.
    n, k = len(x), len(fs)+8

    def chunk(t):
        start, stop = t
        data = np.empty((stop-start, k), np.float32)
        offset = np.empty(193, np.int32)
        lib.ordered(point(x[start:]), point(y[start:]), stop-start, x.shape[1],
                    point(fs), len(fs), point(offset), point(data))
        out = np.empty((192, k, k))
        for i in range(192):
            a = data[offset[i]:offset[i+1]].astype(np.float64)
            out[i] = a.T @ a
        return out

    with ThreadPoolExecutor(njobs) as pool:
        result = np.zeros((192, k, k))
        size = 210000
        # Bound the number of concurrent scratch arrays.
        for j in range(0, n, size*njobs):
            jobs = [(i, min(n, i+size)) for i in range(j, min(n, j+size*njobs), size)]
            for a in pool.map(chunk, jobs):
                result += a
    return result.reshape(12, 16, k, k)


def solve(S, reg, mult, sig, scale, ex):
    f = S.shape[-1]-8
    out = np.zeros((12, 16, f+1, 8), np.float32)
    t, r = np.arange(12)+1, np.arange(16)
    # Gaussian kernels over successive leads and groups of 16 VIL levels.
    # Wider bandwidths at long leads and extremes (less independent data).
    scalev = np.clip((r-4.8)/8, 0, 1)
    tt = t/7
    ww = scale*(t-.3)*(.22+.18*np.minimum(1, tt))
    WT = np.exp(-.5*((t[None, :]-t[:, None])/ww[:, None])**2)
    WZ = np.clip(.42+tt[:, None]*.16+(.16+tt[:, None]*.28)*scalev[None, :]**2, .4, 1.36)*sig
    WZ = np.exp(-.5*((r[None, :, None]-r[None, None, :])/WZ[:, :, None])**2)
    for i in range(12):
        st = (WT[i] @ S.reshape(12, -1)).reshape((16, -1))
        sb = (WZ[i] @ st).reshape((16, f+8, f+8))
        for j, A in enumerate(sb):
            n = A[-1, -1]
            mu = A[-1]/n
            C = A[:f]/n - np.outer(mu[:f], mu)
            B = C[:, :f].copy()
            # Ridge penalty on standardized predictors. 'mult' controls
            # shrinkage by signal family. Fit intercept by centering.
            rd = reg*mult*np.maximum(np.diag(B), 10)
            rd *= (.2+.86*scalev[j]**1.3)*(.55+1.7*min(1.55, tt[i])**2)
            rd *= max(1, min(10, (1e5/n)**.5))**ex
            B.flat[::f+1] += rd
            w = la.solve(B, C[:, f:], assume_a='pos', check_finite=False)
            out[i, j, :f, :] = w
            out[i, j, f, :] = mu[f:] - mu[:f] @ w
    return out


def apply(x, fs, w, njobs):
    out = np.empty((len(x), 8), np.float32)
    assert w.shape == (12, 16, len(fs)+1, 8) and w.dtype == np.float32

    def chunk(i):
        lib.project(point(x[i:]), min(80000, len(x)-i), x.shape[1],
                    point(fs), len(fs), point(w), point(out[i:]))

    if njobs == 1:
        for i in range(0, len(x), 80000):
            chunk(i)
    else:
        with ThreadPoolExecutor(njobs) as pool:
            list(pool.map(chunk, range(0, len(x), 80000)))
    np.clip(out[:, :6], 0., 1., out=out[:, :6])
    return out


def select_cols(x, sel):
    assert x.flags.c_contiguous and x.dtype == np.uint8
    y = np.empty((len(x), len(sel)), np.uint8)
    lib.select_cols(point(x), point(y), len(x), x.shape[1], point(sel), len(sel))
    return y
