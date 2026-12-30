"""Lagrangian feature maps on the t0 grid (uint8 quantised) and per-lead gathering."""
import numpy as np, cv2, math
from motion import motion, refine, parcel
cv2.setNumThreads(1)
THR = [16, 74, 133, 160, 181, 219]
H = 384; h = 192

def _q(x): return np.clip(np.rint(x), 0, 255).astype(np.uint8)
def _qd(x, s=1.0): return np.clip(np.rint(128 + x * s), 0, 255).astype(np.uint8)
def _qf(f): return np.clip(np.rint(255 * np.sqrt(np.maximum(f, 0))), 0, 255).astype(np.uint8)
def _g(x, s): return cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REPLICATE)
def _gl(x, s):
    """blur of large sigma (in half-res px) through a coarser grid"""
    if s <= 5: return _g(x, s)
    f = 2 if s < 12 else 4
    y = cv2.resize(x, (x.shape[1] // f, x.shape[0] // f), interpolation=cv2.INTER_AREA)
    y = _g(y, s / f)
    return cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
def _sd(mask):
    """signed distance in half-res px: >0 inside"""
    m = mask.astype(np.uint8)
    if m.all(): return np.full(m.shape, 200, np.float32)
    if not m.any(): return np.full(m.shape, -200, np.float32)
    return cv2.distanceTransform(m, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
def _qsd(d): return np.clip(np.rint(128 + np.sign(d) * np.sqrt(np.abs(d)) * 9.5), 0, 255).astype(np.uint8)
def _half(x): return cv2.resize(x, (h, h), interpolation=cv2.INTER_AREA)
def _disk(r):
    k = 2 * r + 1; y, x = np.mgrid[-r:r + 1, -r:r + 1]; return ((x * x + y * y) <= r * r + 0.5).astype(np.uint8)
KD = {r: _disk(r) for r in (2, 4, 8)}

NAMES_H = None; NAMES_F = None; NAMES_X = None

def feature_maps(I, v):
    """I: (13,H,H) uint8; v: (2,48,48). returns half (h,h,Fh), full (H,H,Ff)"""
    global NAMES_H, NAMES_F
    fy, fx = np.mgrid[0:H, 0:H].astype(np.float32)
    vX = cv2.remap(v[0], (fx - 3.5) / 8, (fy - 3.5) / 8, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    vY = cv2.remap(v[1], (fx - 3.5) / 8, (fy - 3.5) / 8, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    I0 = I[12]; I0f = I0.astype(np.float32)
    HF = [I0f] + [cv2.remap(I[12 - m], fx - m * vX, fy - m * vY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) for m in range(1, 13)]
    hm = [_half(x) for x in HF]
    F = []; NF = []; A = []; NA = []
    def f(n, x): F.append(x); NF.append(n)
    def a(n, x): A.append(x); NA.append(n)
    # full-res
    f('I0', I0); f('I0b1', _q(_g(I0f, 1.0))); f('Hm3', _q((HF[0] + HF[1] + HF[2]) / 3)); m6 = sum(HF[:7]) / 7; f('Hm7', _q(m6))
    f('Hmax4', _q(np.maximum.reduce(HF[:4]))); f('I0d', cv2.dilate(I0, np.ones((3, 3), np.uint8))); f('I0e', cv2.erode(I0, np.ones((3, 3), np.uint8))); f('H1', _q(_g(HF[1], 0.7)))
    # half-res blurs
    h0 = hm[0]
    B = {s: _gl(h0, s) for s in (1, 2, 4, 8, 16, 32)}
    for s in B: a('b%d' % (2 * s), _q(B[s]))
    h0u = _q(h0)
    for r in (2, 4, 8):
        a('dil%d' % (2 * r), cv2.dilate(h0u, KD[r]))
        if r < 8: a('ero%d' % (2 * r), cv2.erode(h0u, KD[r]))
    for t in (16, 45, 74, 105, 133, 160, 181, 219): a('sd%d' % t, _qsd(_sd(h0 >= t)))
    ex = {t: (h0 >= t).astype(np.float32) for t in (74, 133, 160, 181, 219)}
    for t in (133, 160, 181, 219):
        for s in ((2, 5) if t < 219 else (2, 5)): a('fr%d_%d' % (t, 2 * s), _qf(_g(ex[t], s)))
    for t in (74, 133, 181): a('fr%d_%d' % (t, 30), _qf(_gl(ex[t], 15)))
    hs = [cv2.GaussianBlur(x, (0, 0), 1.5) for x in hm]
    for m in (1, 3, 6, 12): a('h%d_3' % m, _q(hs[m])); a('d%d_3' % m, _qd(hs[0] - hs[m]))
    hb = {m: _gl(hm[m], 5) for m in (0, 1, 3, 6, 12)}
    for m in (1, 3, 6, 12): a('d%d_10' % m, _qd(hb[0] - hb[m], 2))
    hc = {m: _gl(hm[m], 15) for m in (0, 3, 6, 12)}
    for m in (3, 6, 12): a('d%d_30' % m, _qd(hc[0] - hc[m], 4))
    # least squares slope over last 5 and last 9 frames
    for K in (4, 8):
        w = np.arange(K + 1, dtype=np.float32); w = -(w - w.mean()); w /= (w * w).sum()
        sl = sum(w[m] * hm[m] for m in range(K + 1)) * K
        for s, q in ((2, 1), (6, 2)): a('sl%d_%d' % (K, 2 * s), _qd(_gl(sl, s), q))
    m7 = _half(m6); m13 = sum(hm) / 13
    a('m7b2', _q(_g(m7, 1))); a('m7b8', _q(_g(m7, 4))); a('m13b2', _q(_g(m13, 1))); a('m13b8', _q(_g(m13, 4)))
    mx7 = np.maximum.reduce(hm[:7]); mx13 = np.maximum.reduce(hm)
    a('mx7b2', _q(_g(mx7, 1))); a('mx13b4', _q(_g(mx13, 2)))
    st = np.sqrt(np.maximum(sum((x - m7) ** 2 for x in hm[:7]) / 7, 0)); a('st7b4', _q(2 * _g(st, 2)))
    for t in (133, 160, 181, 219): a('pf%d' % t, _qf(_g(sum((x >= t).astype(np.float32) for x in hm[:7]) / 7, 1.5)))
    for s in (3, 8):
        mu = _gl(h0, s); a('sd_%d' % (2 * s), _q(2 * np.sqrt(np.maximum(_gl(h0 * h0, s) - mu * mu, 0))))
    # motion
    vu = cv2.resize(v[0], (h, h), interpolation=cv2.INTER_LINEAR); vv = cv2.resize(v[1], (h, h), interpolation=cv2.INTER_LINEAR)
    sp = np.hypot(vu, vv); a('u', _qd(vu, 8)); a('v', _qd(vv, 8)); a('speed', _q(sp * 16))
    div = cv2.Sobel(vu, cv2.CV_32F, 1, 0) + cv2.Sobel(vv, cv2.CV_32F, 0, 1); a('div', _qd(_g(div, 3), 300))
    a('res1', _q(2 * _gl(np.abs(hm[0] - hm[1]), 6))); a('res4', _q(2 * _gl(np.abs(hm[0] - hm[4]), 6)))
    # displaced samples along / across the motion
    nx = vu / (sp + 0.3); ny = vv / (sp + 0.3)
    yy, xx = np.mgrid[0:h, 0:h].astype(np.float32)
    def sh(X, al, ac): return cv2.remap(X, xx + al * nx - ac * ny, yy + al * ny + ac * nx, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    b4 = B[2]; b10 = hb[0]
    for d in (6, 14):
        X = b4 if d == 6 else b10
        for nm, al, ac in (('f', d, 0), ('b', -d, 0), ('r', 0, d), ('l', 0, -d)): a('sh%d%s' % (2 * d, nm), _q(sh(X, al, ac)))
    # finer / coarser displaced samples and displaced trends
    b2 = B[1]; b16 = B[8]; b32 = B[16]; tr = _gl(sl, 6)
    for d, X, nmx, dirs in ((3, b2, 'n', 'fbrl'), (26, b16, 'm', 'fbrl'), (46, b32, 'w', 'fb')):
        for nm, al, ac in (('f', d, 0), ('b', -d, 0), ('r', 0, d), ('l', 0, -d)):
            if nm in dirs: a('sh%s%s' % (nmx, nm), _q(sh(X, al, ac)))
    for nm, al, ac in (('f', 14, 0), ('b', -14, 0), ('r', 0, 14), ('l', 0, -14)): a('st%s' % nm, _qd(sh(tr, al, ac), 2))
    # nearest-cell properties
    hs1 = _g(h0, 1.0)
    for t in (133, 181):
        m = hs1 >= t
        if m.any():
            _, lb = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_CCOMP)
            fl = lb[m]; n = int(lb.max()) + 1; ar = np.bincount(fl, minlength=n).astype(np.float32)
            mxv = np.zeros(n, np.float32); np.maximum.at(mxv, fl, h0[m]); gr = np.bincount(fl, (h0 - (hm[3] + hm[2]) * 0.5)[m], minlength=n) / np.maximum(ar, 1)
            a('car%d' % t, _q(np.sqrt(ar) * 4)[lb]); a('cmx%d' % t, _q(mxv)[lb]); a('cgr%d' % t, _qd(gr, 1.5)[lb])
        else:
            for nm in ('car', 'cmx'): a('%s%d' % (nm, t), np.zeros((h, h), np.uint8))
            a('cgr%d' % t, np.full((h, h), 128, np.uint8))
    # change of area fractions
    for t in (74, 133, 181):
        e6 = sum((hm[m] >= t).astype(np.float32) for m in (5, 6, 7)) / 3
        for s1 in ((5, 15) if t > 74 else (15,)):
            a('ga%d_%d' % (t, 2 * s1), _qd(np.sqrt(np.maximum(_gl(ex[t], s1), 0)) - np.sqrt(np.maximum(_gl(e6, s1), 0)), 200))
    # structure tensor: anisotropy of the echo and orientation relative to motion
    gx = cv2.Sobel(b4, cv2.CV_32F, 1, 0); gy = cv2.Sobel(b4, cv2.CV_32F, 0, 1)
    jxx = _gl(gx * gx, 8); jyy = _gl(gy * gy, 8); jxy = _gl(gx * gy, 8); den = jxx + jyy + 1.0
    c2 = (jxx - jyy) / den; s2 = 2 * jxy / den; n2c = nx * nx - ny * ny; n2s = 2 * nx * ny
    a('coh', _q(255 * np.hypot(c2, s2))); a('ori', _qd(c2 * n2c + s2 * n2s, 120)); a('orx', _qd(s2 * n2c - c2 * n2s, 120))
    # local verification of past extrapolation
    for m in (3, 8):
        ma = _gl(h0, 12); mb = _gl(hm[m], 12); c = _gl(h0 * hm[m], 12) - ma * mb
        a('cc%d' % m, _qd(c / np.sqrt(np.maximum(_gl(h0 * h0, 12) - ma * ma, 0) * np.maximum(_gl(hm[m] * hm[m], 12) - mb * mb, 0) + 25.0), 120))
    a('eud', _qd(_g(_half(I[10:13].mean(0).astype(np.float32)) - _half(I[4:7].mean(0).astype(np.float32)), 2)))
    # Eulerian mean of raw history
    a('eul', _q(_g(_half(I.mean(0).astype(np.float32)), 2)))
    NAMES_H = NA; NAMES_F = NF
    return np.stack(A, -1), np.stack(F, -1)

EUL = ('b4', 'b16', 'eul', 'eud', 'dil8')
AL = ('b2', 'b8', 'dil8', 'fr181_4')                      # sampled individually along every alternative trajectory
AM = AL + ('b4', 'b16', 'd1_10', 'd3_10', 'sl4_12', 'fr133_10', 'fr219_10', 'dil4')    # averaged over all four trajectories
XN = ['out', 'edge'] + ['a%d_%s' % (k, n) for k in range(3) for n in AL] + ['am_' + n for n in AM] + ['ax_b2', 'an_b2', 'dp0', 'dp1', 'lead']
def flows(I):
    """A: 30 min trajectory fit weighted to recent frames, R: local full-resolution refinement on the last 10 min, C: long smooth fit, D: very smooth"""
    v, q = motion([I], M=6, s1=1.0, a2=0.3, fsm=0.8, tw=np.exp(-np.arange(7) / 2.0)); A = v[0]; q = q[0]
    R = refine(I, A, M=2, s1=0.7, fsm=0.6)
    C = motion([I], M=10, s1=2.5, fsm=2.0, tw=np.exp(-np.arange(11) / 5.0))[0][0]
    w = q + 1e-3; k = 12.0; s = _g(w, k); D = np.stack([_g(A[0] * w, k) / s, _g(A[1] * w, k) / s])
    return A, R, C, D

class Win:
    """all features of one history"""
    def __init__(self, I, fl):
        A, R, C, D = fl; V = (A + R + C) / 3
        self.half, self.full = feature_maps(I, A)
        pA, pR, pC, pD, pV = [parcel(z) for z in (A, R, C, D, V)]
        # main and alternative source positions per lead (half-res destination grid)
        self.main = np.concatenate([pR[:2], pV[2:]])
        self.alt = [np.concatenate([pA[:2], pR[2:]]), pC, pD]
        self.ie = [NAMES_H.index(n) for n in EUL]; self.ia = [NAMES_H.index(n) for n in AM]
        self.eul = self.half[..., self.ie].reshape(h * h, -1).copy(); self.ah = self.half[..., self.ia].reshape(h * h, -1).copy()
        self.half = self.half.reshape(h * h, -1); self.full = self.full.reshape(H * H, -1)
    def src(self, L):
        """integer source pixel of the main trajectory for every full-res pixel"""
        p = self.main[L - 1]; y = np.repeat(np.repeat(p[0], 2, 0), 2, 1); x = np.repeat(np.repeat(p[1], 2, 0), 2, 1); y[1::2] += 1; x[:, 1::2] += 1
        return np.clip(np.rint(y).astype(np.int32), 0, H - 1), np.clip(np.rint(x).astype(np.int32), 0, H - 1)
    def rows(self, L, yi, xi):
        """L=1..12, pixel index arrays -> uint8 matrix"""
        ih = (yi >> 1) * h + (xi >> 1); oy = (yi & 1).astype(np.float32); ox = (xi & 1).astype(np.float32)
        by = self.main[L - 1, 0].ravel()[ih] + oy; bx = self.main[L - 1, 1].ravel()[ih] + ox
        cy = np.clip(np.rint(by).astype(np.int32), 0, H - 1); cx = np.clip(np.rint(bx).astype(np.int32), 0, H - 1)
        out = np.hypot(np.maximum(np.maximum(-by, by - (H - 1)), 0), np.maximum(np.maximum(-bx, bx - (H - 1)), 0))
        edge = np.minimum(np.minimum(cy, H - 1 - cy), np.minimum(cx, H - 1 - cx))
        X0 = self.half[(cy >> 1) * h + (cx >> 1)]; als = []; z = X0[:, self.ia]; m = z.astype(np.uint16); mx = mn = z[:, 0]; dp = []
        for k in range(3):
            fy = self.alt[k][L - 1, 0].ravel()[ih] + oy; fx = self.alt[k][L - 1, 1].ravel()[ih] + ox
            ay = np.clip(np.rint(fy).astype(np.int32), 0, H - 1); ax = np.clip(np.rint(fx).astype(np.int32), 0, H - 1)
            z = self.ah[(ay >> 1) * h + (ax >> 1)]; als.append(z[:, :len(AL)]); m += z; mx = np.maximum(mx, z[:, 0]); mn = np.minimum(mn, z[:, 0])
            if k < 2: dp.append(np.minimum(np.hypot(fy - by, fx - bx) * 6, 255).astype(np.uint8)[:, None])
        m = ((m + 2) >> 2).astype(np.uint8)
        return np.concatenate([X0, self.full[cy * H + cx], self.eul[ih],
                            np.minimum(out * 2, 255).astype(np.uint8)[:, None], np.minimum(edge, 255).astype(np.uint8)[:, None]] + als +
                            [m, mx[:, None], mn[:, None]] + dp + [np.full((len(yi), 1), L * 10, np.uint8)], 1)
def names(): return NAMES_H + NAMES_F + ['e_' + n for n in EUL] + list(XN)
