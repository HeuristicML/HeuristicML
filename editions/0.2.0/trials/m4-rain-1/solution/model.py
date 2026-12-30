"""Nowcast model: semi-Lagrangian advection + nonparametric conditional distribution
(per-lead histogram over forecast-value x neighbourhood-max x neighbourhood-mean x Lagrangian-trend
cells) + CSI-optimal nested decision rule."""
import numpy as np, cv2, os
from core import *

# bin edges for the forecast value and the neighbourhood context features
E1 = np.array([0,1,2,3,4,5,6,8,10,12,14,16,19,22,26,30,35,40,46,52,58,66,74,82,90,100,110,120,133,144,155,165,175,185,195,205,219,232,256], np.float32)
E_MAX = np.array([0,4,8,12,16,22,30,40,52,66,80,95,110,125,140,155,170,185,200,219,256], np.float32)
E_MEAN = np.array([0,1,2,3,4,6,8,10,13,16,20,26,34,45,60,80,110,256], np.float32)
E_TR = np.array([-256,-14,-4,4,14,256], np.float32)
N1, NMAX, NMEAN, NTR = len(E1), len(E_MAX), len(E_MEAN), len(E_TR)
NCON = NMAX * NMEAN * NTR
NCELL = N1 * NCON
# lead-dependent neighbourhood scales: positional error grows with lead time
RL = [2, 2, 2, 3, 3, 4, 4, 4, 6, 6, 8, 8]              # max-filter radius (pixels)
SL = [6, 6, 8, 8, 10, 12, 12, 14, 16, 18, 20, 24]      # Gaussian sigma of the neighbourhood mean
# quantisation of the observed VIL (every CSI threshold is a bin edge); keeps the fit tables small
OQ = np.array([0,2,4,8,12,16,22,30,40,50,60,74,90,105,120,133,146,155,160,170,181,195,208,219,256])
NQ = len(OQ) - 1
OMID = (OQ[:-1] + OQ[1:]) / 2.0
OTHR = np.searchsorted(OQ, THR)   # first bin whose lower edge is the threshold

def cells(A, k):
    """Cell index of every pixel. A: (4,H,W) advected fields for lags 0..3 at lead k (0-based)."""
    a0 = A[0]
    r = RL[k]
    c = np.searchsorted(E1, a0.ravel()).astype(np.int32)
    c = c * NMAX + np.searchsorted(E_MAX, cv2.dilate(a0, np.ones((2 * r + 1, 2 * r + 1), np.uint8)).ravel())
    c = c * NMEAN + np.searchsorted(E_MEAN, cv2.GaussianBlur(a0, (0, 0), SL[k]).ravel())
    c = c * NTR + np.searchsorted(E_TR, (a0 - 0.5 * (A[1] + A[3])).ravel())
    return c

def features(frames):
    J, fl = lagrangian_fields(frames, KL=3)
    return advect_leads(J, fl)

def fit_worker(args):
    d, f = args
    F = features(np.load(os.path.join(d, 'input', f)))
    tg = np.load(os.path.join(d, 'target', f))
    tab = np.zeros((12, NCELL, NQ), np.int32)
    for k in range(12):
        q = np.searchsorted(OQ, tg[k].ravel(), side='right') - 1
        tab[k] = np.bincount(cells(F[k], k) * NQ + q, minlength=NCELL * NQ).reshape(NCELL, NQ)
    return tab

def best_pstar(P, n, npos):
    """Probability cut maximising pooled CSI for one threshold (direct search over sorted cells)."""
    o = np.argsort(-P); P = P[o]; n = n[o]
    hits = np.cumsum(n * P); tot = np.cumsum(n)
    csi = hits / (tot + npos - hits + 1e-4)
    i = int(np.argmax(csi))
    return P[i], csi[i]

def map_from_table(t):
    """t (NC,NQ) counts -> value per cell: conditional mean clipped to the interval implied by the
    nested hit decisions taken at the CSI-optimal probability cuts."""
    t = t.astype(np.float64); n = t.sum(1)
    cm = (t * OMID).sum(1) / np.maximum(n, 1)
    P = np.cumsum(t[:, ::-1], 1)[:, ::-1][:, OTHR] / np.maximum(n[:, None], 1)
    p = np.array([best_pstar(P[:, i], n, t[:, OTHR[i]:].sum())[0] for i in range(6)])
    lo = np.zeros(len(n)); hi = np.full(len(n), 255.0)
    for i in range(6):
        hit = P[:, i] >= p[i]
        lo = np.where(hit, THR[i], lo)
        hi = np.where(~hit, THR[i] - 0.01, hi)
    hi = np.maximum(hi, lo)
    return np.clip(cm, lo, hi), n

def derive_map(tab):
    """tab (12,NCELL,NQ) -> (12,NCELL) float32 output values."""
    out = np.zeros((12, NCELL), np.float32)
    for k in range(12):
        y, n = map_from_table(tab[k])
        # fallback for cells unseen in the fit set: marginal table over the forecast value only
        marg = tab[k].reshape(N1, NCON, NQ).sum(1)
        ym, _ = map_from_table(marg)
        y = np.where(n > 0, y, np.repeat(ym, NCON))
        out[k] = y
    return out

def predict_worker(args):
    d, f, outdir = args
    F = features(np.load(os.path.join(d, 'input', f)))
    pr = np.zeros((12, H, W), np.float32)
    for k in range(12):
        pr[k] = MAP[k][cells(F[k], k)].reshape(H, W)
    np.save(os.path.join(outdir, f), np.clip(pr, 0, 255).astype(np.float32))
    return f
MAP = None
