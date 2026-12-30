"""SEVIR VIL nowcasting: optical-flow advection + empirical conditional probabilities.
No neural networks / gradient optimisation: Farneback polynomial-expansion flow,
bilinear remap, Gaussian blur, multi-dimensional empirical histograms (counts),
discrete search for decision cut-offs."""
import numpy as np, cv2, os, glob
cv2.setNumThreads(1)
THR = np.array([16, 74, 133, 160, 181, 219], dtype=np.float32)
H = W = 384
_K5 = np.ones((5, 5), np.uint8)
_GRID = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

CFG = dict(lags=(3, 4, 5), ws=91, dis=0.3, blur=0.35, sig_b=5.0, trend_lag=3, members=None, kx=np.ones((9, 9), np.uint8))

def flow_fb(x, cfg=CFG):
    us = [cv2.calcOpticalFlowFarneback(x[12 - l], x[12], None, 0.5, 4, cfg['ws'], 3, 7, 1.5, 0) / np.float32(l) for l in cfg['lags']]
    return sum(us) / np.float32(len(us))

def flow_dis(x):
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    d.setVariationalRefinementIterations(0)
    return sum(d.calc(x[12 - l], x[12], None) / np.float32(l) for l in (1, 2, 3)) / np.float32(3)

def flow_field(x, cfg=CFG):
    u = flow_fb(x, cfg)
    if cfg.get('dis', 0) > 0:
        u = (1 - cfg['dis']) * u + cfg['dis'] * flow_dis(x)
    return u

def adv(img, u, L):
    mx = _GRID[0] - np.float32(L) * u[..., 0]
    my = _GRID[1] - np.float32(L) * u[..., 1]
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def members2(x, cfg):
    w = cfg.get('wdis', 0.3)
    return [(1.0 - w, flow_fb(x, cfg)), (w, flow_dis(x))]

CFG['members'] = members2

def fields(x, cfg=CFG):
    """returns dict of stacked per-lead fields (12,H,W) float32"""
    last = x[12].astype(np.float32)
    tl = cfg['trend_lag']
    old = x[12 - tl].astype(np.float32)
    old2 = x[12 - 2 * tl].astype(np.float32)
    members = cfg.get('members')
    if members is None:
        u = flow_field(x, cfg)
        us = [(1.0, u)]
    else:
        us = members(x, cfg)
    u = sum(w * uk for w, uk in us)
    v = np.empty((12, H, W), np.float32); b = np.empty_like(v); tr = np.empty_like(v); tr2 = np.empty_like(v)
    sp = np.empty_like(v); vr = np.empty_like(v); mx = np.empty_like(v)
    for L in range(1, 13):
        if len(us) == 1:
            a = adv(last, us[0][1], L)
        else:
            parts = [adv(last, uk, L) for _, uk in us]
            a = sum(w * p for (w, _), p in zip(us, parts))
            sp[L - 1] = cv2.GaussianBlur(sum(w * np.abs(p - a) for (w, _), p in zip(us, parts)), (0, 0), 3.0)
        vr[L - 1] = a
        mx[L - 1] = cv2.dilate(a, cfg.get('kx', _K5))
        if cfg['blur'] > 0:
            a = cv2.GaussianBlur(a, (0, 0), cfg['blur'] * L)
        v[L - 1] = a
        b[L - 1] = cv2.GaussianBlur(a, (0, 0), cfg['sig_b'])
        o = cv2.GaussianBlur(adv(old, u, L + tl), (0, 0), cfg['sig_b'])
        tr[L - 1] = np.log1p(b[L - 1]) - np.log1p(o)
        o2 = cv2.GaussianBlur(adv(old2, u, L + 2 * tl), (0, 0), cfg['sig_b'])
        tr2[L - 1] = np.log1p(o) - np.log1p(o2)
    spd = np.sqrt(u[..., 0] ** 2 + u[..., 1] ** 2)
    spd = cv2.GaussianBlur(spd, (0, 0), 6.0)
    out = dict(v=v, b=b, tr=tr, tr2=tr2, spd=spd, pers=np.repeat(last[None], 12, 0), vr=vr, mx=mx)
    if len(us) > 1:
        out['sp'] = sp
    out['dom'] = np.float32(np.log1p(last).mean())
    return out

def members3(x, cfg):
    c2 = dict(cfg); c2['ws'] = 51; c2['lags'] = (2, 3, 4)
    return [(0.5, flow_fb(x, cfg)), (0.2, flow_dis(x)), (0.3, flow_fb(x, c2))]

# ---------------- feature quantisation ----------------
EDGES = dict(
    v=np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48, 56, 64, 74, 85, 96, 110, 125, 133, 145, 160, 170, 181, 190, 200, 210, 219, 230, 255], np.float32),
    b=np.array([0, 3, 6, 10, 15, 22, 32, 45, 60, 80, 105, 135, 170, 215], np.float32),
    tr=np.array([-1.5, -0.6, -0.25, -0.08, 0.08, 0.25, 0.6, 1.5], np.float32),
    spd=np.array([0.0, 0.5, 1.2, 2.5, 1e9], np.float32),
    tr2=np.array([-1.5, -0.6, -0.25, -0.08, 0.08, 0.25, 0.6, 1.5], np.float32),
    sp=np.array([0, 2, 6, 15, 40], np.float32),
    dom=np.array([0.5, 1.0, 1.6, 2.4], np.float32),
    vr=np.array([0, 8, 16, 32, 64, 96, 133, 181, 219], np.float32),
    mx=np.array([0, 8, 16, 32, 64, 96, 133, 181, 219], np.float32),
    pers=np.array([0, 4, 8, 16, 32, 64, 110, 170], np.float32),
)
FEATS = ['v', 'b', 'tr', 'tr2', 'spd', 'dom', 'sp', 'vr', 'mx']
COARSE = ['v']          # prior histogram uses these (+ lead)

def quantise(f, idx=None):
    """returns integer bin codes (12,N) for every feature"""
    out = {}
    for k in FEATS:
        if k not in f:
            continue
        a = f[k]
        if np.ndim(a) == 0:
            a = np.full((12, H * W), a, np.float32)
        elif a.ndim == 2:
            a = np.broadcast_to(a, (12, H, W))
        a = a.reshape(12, -1)
        if idx is not None:
            a = a[:, idx]
        out[k] = np.searchsorted(EDGES[k], a.ravel(), side='right').astype(np.int16).reshape(12, -1)
    return out

def cell_index(q, keys, shp):
    c = q['v'] * 12 + np.arange(12, dtype=np.int32)[:, None]
    for k, s in zip(keys, shp):
        c = c * s + q[k]
    return c

def cell_shapes(keys):
    return [len(EDGES[k]) + 1 for k in keys]

def extract(args):
    """worker: returns quantised features (subsampled) and targets"""
    f, nsub, seed = args
    x = np.load(f)
    idx = None
    if nsub is not None:
        idx = np.random.default_rng(seed).choice(H * W, nsub, replace=False)
    fl = fields(x)
    q = quantise(fl, idx)
    if nsub is None:
        y = None
    else:
        y = np.load(f.replace('/input/', '/target/')).reshape(12, -1)[:, idx]
    return q, y

def extract_full(f):
    x = np.load(f)
    fl = fields(x)
    return quantise(fl, None), fl

class Model:
    def __init__(s, keys=FEATS, m=30.0):
        s.keys = list(keys); s.m = m
        s.shp = cell_shapes(s.keys)
        s.nv = 12 * (len(EDGES['v']) + 1)
        s.ncell = s.nv * int(np.prod(s.shp)) if s.keys else s.nv
    def _tab(s, qs, ys, keys, chunk=24):
        nc = s.nv * int(np.prod(cell_shapes(keys)))
        n = np.zeros(nc); pos = np.zeros((nc, len(THR))); sm = np.zeros(nc)
        for i in range(0, len(qs), chunk):
            c = np.concatenate([cell_index(q, keys, cell_shapes(keys)).ravel() for q in qs[i:i + chunk]]).astype(np.int64)
            y = np.concatenate(ys[i:i + chunk]).astype(np.float64)
            n += np.bincount(c, minlength=nc)
            sm += np.bincount(c, weights=y, minlength=nc)
            for j, t in enumerate(THR):
                pos[:, j] += np.bincount(c, weights=(y >= t), minlength=nc)
        return n, pos, sm / np.maximum(n, 1)
    def fit(s, qs, ys):
        n, pos, mean = s._tab(qs, ys, s.keys)
        if len(s.keys) > 0:
            n0, pos0, _ = s._tab(qs, ys, s.keys[:-1])
            rep = s.ncell // len(n0)
            p0 = np.repeat(pos0 / np.maximum(n0, 1)[:, None], rep, 0)
            p = (pos + s.m * p0) / (n + s.m)[:, None]
        else:
            p = pos / np.maximum(n, 1)[:, None]
        s.p = p.astype(np.float32)
        s.mean = mean.astype(np.float32)
        return s
    def prob(s, q):
        c = cell_index(q, s.keys, s.shp).ravel()
        return s.p[c], s.mean[c]

def fit_cutoffs(ps, ys, ngrid=4000):
    """ps: (n,6) probs, ys: (n,) targets -> cutoffs maximising pooled CSI"""
    cut = np.zeros(6)
    y = np.concatenate(ys)
    for i, t in enumerate(THR):
        p = np.concatenate([a[:, i] for a in ps])
        yy = (y >= t)
        o = np.argsort(p)[::-1]
        p = p[o]; yy = yy[o]
        hh = np.cumsum(yy); pp = np.arange(1, len(p) + 1); tot = yy.sum()
        csi = hh / (pp + tot - hh + 1e-4)
        j = int(np.argmax(csi))
        cut[i] = p[j]
    return cut

def decide(p, mean, cut):
    """p: (n,6). nested decisions -> output values (n,)"""
    d = p >= cut[None, :]
    d = np.minimum.accumulate(d, axis=1)
    lo = np.zeros(len(p), np.float32); hi = np.full(len(p), THR[0] - 1, np.float32)
    for i, t in enumerate(THR):
        nxt = THR[i + 1] - 1 if i + 1 < len(THR) else 255.0
        lo = np.where(d[:, i], t, lo)
        hi = np.where(d[:, i], nxt, hi)
    return np.clip(mean, lo, hi)

class Scorer:
    def __init__(s): s.h = np.zeros(6); s.m = np.zeros(6); s.f = np.zeros(6); s.se = 0.0; s.n = 0
    def add(s, p, y):
        p = p.astype(np.float32); y = y.astype(np.float32)
        s.se += ((p - y) ** 2).sum(); s.n += y.size
        for i, t in enumerate(THR):
            pp = p >= t; yy = y >= t
            s.h[i] += (pp & yy).sum(); s.m[i] += (~pp & yy).sum(); s.f[i] += (pp & ~yy).sum()
    def res(s):
        csi = s.h / (s.h + s.m + s.f + 1e-4)
        return s.se / s.n / 255 ** 2, csi.mean(), np.round(csi, 3)
