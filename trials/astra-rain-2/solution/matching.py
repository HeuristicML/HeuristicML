"""Motion measurements, warping and interpolation.

Coordinates are (x,y); velocities are in full-resolution pixels per frame.
To measure motion we try all translations inside a bounded displacement
window. For each patch this gives a little table of penalized correlation
scores. Find its global maximum then interpolate the peak to subpixel
precision (blocks.cpp). No continuous optimizer is used.

Functions returning stacks of matches use the last axis for vx, vy and
correlation. A weak, low-frequency field derived from tracking adjacent
matches serves as a prior for the other searches. We want a variety of
signals: fine-scale vs. mesoscale, cells vs. broad envelopes of rain, etc.
"""
import numpy as np, cv2 as cv
from functools import lru_cache
from ctypes import CDLL, c_void_p as ptr, c_float as flt, c_int as ci
cv.setNumThreads(1)
lib = CDLL('./blocks.so')
lib.match.argtypes = [ci,ptr,ptr,ptr,ptr,ci,ci,ci,flt,flt,flt]
lib.match.restype = None
W = 384


def rf(a, n=cv.INTER_LINEAR, w=W):
    return cv.resize(a, (w, w), interpolation=n)


def blur(a, sigma, mode=cv.BORDER_REFLECT):
    if sigma < .3:
        return a
    return cv.GaussianBlur(a, (0, 0), sigma, borderType=mode)


def remap(a, grid, mode=cv.BORDER_REPLICATE):
    return cv.remap(a, grid, None, cv.INTER_LINEAR, borderMode=mode)

@lru_cache(None)
def grid(w=W):
    y, x = np.mgrid[:w,:w].astype('f')
    return np.stack([x,y], 2)


def match(a, b, prior=None, step=4, rad=8, r=7, pen=.0025, cc=22, bias=.18):
    w = len(a)
    d = W/w
    if prior is None:
        prior = np.zeros((w//step, w//step, 3), 'f')
    u = np.zeros((w//step, w//step, 3), 'f')
    u[:,:,:2] = prior[:,:,:2]/d
    y = np.empty_like(u)
    assert a.flags.c_contiguous and b.flags.c_contiguous and a.dtype == b.dtype == np.float32
    lib.match(w, a.ctypes.data, b.ctypes.data, u.ctypes.data, y.ctypes.data, step, rad, r, pen, cc, bias)
    y[:,:,:2] *= d
    return y


def smooth(v, w, s):
    z = blur(np.dstack([v*w[:,:, None], w]), s*len(w)/W)
    return z[:,:,:-1]/np.maximum(z[:,:,2:], 1.e-7), z[:,:,2]


def coarse(x):
    raw = []
    for j in range(0, 6):
        z = match(x[j], x[j+1], rad=12, r=7, pen=.001)
        c = (z[:,:, 2].clip(.01, 1))**2
        y, w = smooth(z[:,:,:2], c, 28)
        e = ((z[:,:,:2]-y)**2).sum(2)
        c = c/(1+e*.15)
        y, w = smooth(z[:,:,:2], c, 18)
        raw.append(np.dstack([y, w]))
    g = grid(len(raw[0]))
    # Backtrace and time-average with recency and confidence weights.
    stack = []
    for j, z in enumerate(raw):
        zz = remap(z, g)
        stack.append(zz)
        g = g-zz[:,:,:2]*(len(z)/W)
    a = np.array(stack)
    wt = a[:,:,:,2]*(.83**np.arange(len(a), dtype='f'))[:,None,None]
    w = wt.sum(0)
    v = (a[:,:,:,:2]*wt[:,:,:,None]).sum(0)/(w[:,:,None]+1.e-5)
    big, p = smooth(v, w, 45)
    v += (big-v)*(.03/(w+.035))[:,:, None]
    return v


def down(X, power=1, band=0, w=192):
    # Area resample to reduced grid, latest first, optionally boost high
    # returns and/or apply a low (band<0) or high (band>0) pass filter.
    x = np.stack([rf(f, cv.INTER_AREA, w=w) for f in X[::-1].astype('f')])
    if power != 1:
        x = (x/150.)**power*(150./power)
    if band != 0:
        lo = np.stack([blur(f, band if band > 0 else -band) for f in x])
        x = x-lo if band > 0 else lo
    return x


def getpairs(x, v, times=(1, 2, 3, 4, 6), rad=8, step=3, d=1, pen=1, cc=22, bias=.18):
    v = rf(v, w=len(x[0])//step)
    st = []
    for t in times:
        z = match(x[0], x[t], v*t, rad=rad, step=step, r=max(3, int(min(t+2, 7)*d)), pen=pen*.035/(1+.5*t)**2, cc=cc, bias=bias)
        z[:,:,:2] /= t
        st.append(z)
    return np.array(st)


def combine(v, a, weights=None, ex=2, sz=7, shrink=.18, clip=.02):
    if weights is None:
        weights = [1.]*len(a)
    wm = np.array(weights, dtype='f')
    wt = a[:,:,:, 2].clip(clip, 1)**ex*wm[:, None, None]
    w = wt.sum(0)+1.e-5
    avg = (a[:,:,:,:2]*wt[:,:,:,None]).sum(0)/w[:,:,None]
    vv, c = smooth(avg, w, sz)
    if len(v) != len(c):
        v = rf(v, w=len(c))
    vv += (v-vv)*((shrink+1.e-6)/(shrink+c+.0001))[:,:,None]
    return vv


def flows2(X):
    xx = down(X)
    base = rf(coarse(xx), w=64)
    def get(x, times, **kw):
        return getpairs(x, base, times, **kw)
    A = get(xx, [1, 2, 3], rad=4, step=2, pen=.8)
    B = get(xx, [2, 3, 4, 6], rad=8, step=3, pen=.45)
    C = get(down(X, 2.5), [1, 2, 3, 4, 6], rad=6, step=3, pen=.6)
    D = get(down(X, 1.6, -2), [3,4,6,8], rad=8, step=4, pen=.52)
    E = get(down(X, 1.3, -2, w=96), [5,7,9,12], rad=6, step=2, pen=1.2)
    return (base, A, B, C, D, E)


def aggregate2(ff):
    base, A, B, C, D, E = ff
    return dict(a=rf(combine(base, A, [1.3,1,.55], sz=5, shrink=.22), w=64),
                b=combine(base, B, [.6,.9,1.3,1.25], sz=8),
                c=combine(base, C, [.8,1,1.4,1.8,2.0], sz=6, shrink=.25),
                d=rf(combine(base, D, [.6,.8,1.3,1.5], sz=8), w=64),
                e=rf(combine(base, E, [.7,1,1,1.2], sz=9), w=64))


def initvel(m, t):
    # Longer lags favor larger patterns and longer baseline estimates.
    a, b, c, d, e = [m[k] for k in 'abcde']
    if t <= 1:
        return .72*a+.16*c+.12*b
    if t <= 2:
        return .44*a+.32*c+.2*b+.04*d
    if t <= 3:
        return .15*a+.36*c+.21*b+.22*d+.06*e
    if t <= 5:
        return .31*c+.2*b+.29*d+.2*e
    if t <= 7:
        return .19*c+.19*b+.27*d+.35*e
    return .12*c+.17*b+.22*d+.49*e


def departure(z, t):
    g = grid(len(z))
    s = t*len(z)/W
    # approximate inverse of origin -> origin + t * z(origin) by remapping
    a = remap(z, g-s*z)
    b = remap(z, g-s*a)
    u = remap(z, g-s*b)
    zz = .52*u+.33*b+.15*a
    return grid()-t*rf(zz)


def motion_more(x, ff):
    base = ff[0]
    m = aggregate2(ff)
    z = initvel(m, 3)
    # Restore different scales and lags of motion. Adjacent frames and volumes.
    yp = down(x)
    # high-frequency adjacent-flow average and coherence
    xs = down(x, power=1., band=2.7)
    fast = []
    norm = []
    g = grid(64)
    for j in range(8):
        dsp = base*(j/6.)
        a = match(xs[j], xs[j+1], base, step=3, rad=8, r=4, pen=.011, cc=5.)
        b = match(yp[j], yp[j+1], base, step=3, rad=8, r=4, pen=.009, cc=16.)
        fast.append(remap(a, g-dsp))
        norm.append(remap(b, g-dsp))
    # full resolution echo matching at limited range
    vf = down(x[-4:], power=1.22, w=384)
    fine = getpairs(vf, z, times=[1,2,3], rad=8, step=6, pen=.35, d=1.15, cc=14.)
    # long-baseline matching at various scales
    large1 = down(x, power=1.1, band=-3, w=96)
    large2 = down(x, power=2.9, band=-1.8, w=96)
    rx = down(x, power=4.6, band=-.72, w=192)
    core = getpairs(rx, z, times=[1,2,4,6], rad=8, step=4, pen=.67, cc=13.)
    alpha, beta = [], []
    for xx, rad, out in [(large1, 8, alpha),(large2, 6, beta)]:
        for j, k in [(0, 5),(0, 10),(1, 8),(1, 11),(2, 12),(4, 10)]:
            dt = k-j
            v0 = rf(z, w=48)
            r = match(xx[j], xx[k], v0*dt, step=2, rad=rad, r=8, pen=.032/(dt)**2, cc=7.)
            r[:,:,:2] /= dt
            out.append(remap(r, grid(48)-v0*(j/8.)))
    return tuple(map(np.asarray, [fast,norm,fine,core,alpha,beta]))

lib.raster.argtypes = [ci, ci, ptr, ptr, flt, ptr]
lib.raster.restype = None


def splat(u, velocity, t):
    # Forward advection, preserving sums rather than intensities. Used
    # for computing moments including a measure of flow convergence.
    w = len(u)
    u = np.ascontiguousarray(u, dtype='f')
    velocity = np.ascontiguousarray(velocity, dtype='f')
    if len(velocity) != w:
        velocity = rf(velocity, w=w)
    h = np.zeros_like(u)
    lib.raster(w, u.shape[2] if u.ndim > 2 else 1, u.ctypes.data, velocity.ctypes.data, t, h.ctypes.data)
    return h


def measurements(x):
    ff = flows2(x)
    return ff+motion_more(x, ff)
