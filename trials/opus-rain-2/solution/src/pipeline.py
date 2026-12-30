"""SEVIR nowcasting: Lagrangian features + bagged trees whose leaves are solved jointly by ridge regression, CSI-optimal posterior cuts."""
import os, sys, glob, time, gc, resource
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from multiprocessing import get_context
import data as DA, features as F
from motion import parcel
from sample import sample_window, LUT
from forest import Forest, leaf_ridge, set_leaves

T0 = time.time()
LEADS = list(range(1, 13))
TH = [16, 74, 133, 160, 181, 219]
env = lambda k, d: type(d)(os.environ.get(k, d))
OFFS = tuple(int(x) for x in env('OFFS', '0,3,6,9,12,15,18,21,24,27,30,33').split(','))   # window starts inside a 49-frame event (late ones serve short leads only)
OFFS_DEV = tuple(int(x) for x in env('OFFS_DEV', '0,3,6,9').split(','))          # same for single 25-frame events
SCALE = env('SCALE', 0.32)              # pixel sampling rate multiplier
WCAP, WEV = 3.0, 6.0                    # single-window events: window weight min(WCAP, WEV / number of windows available for the lead)
NT = env('NT', 150)
LRS = [dict(ntree=NT, mtry=14, maxdepth=16, sampfrac=0.7, seed=12, rlam=1.0), dict(ntree=NT, mtry=8, maxdepth=16, sampfrac=0.7, seed=77, rlam=1.0),
       dict(ntree=NT, mtry=10, maxdepth=16, sampfrac=0.7, seed=205, rlam=1.0)][:env('NLR', 3)]
LEAF_FRAC = 1 / 560.0                   # minimum leaf count relative to the number of rows
LAMPOW, L0 = 0.65, 20000.0              # threshold weighting exponent, ridge pseudo-count
CUTS = [0.42, 0.385, 0.298, 0.225, 0.197, 0.13]             # posterior cuts (close to J/(1+J)), chosen on held-out events
SMOOTH = [0.0, 1.0, 1.4, 1.7, 2.0, 2.2, 2.7, 3.1, 3.4, 3.7, 4.0, 4.4]   # sigma (px) applied to posterior maps per lead
CMEAN = np.array([3., 38., 98., 145., 170., 197., 229.])
TL = env('TL', 3000.0)                  # planned wall-clock limit used to scale the ensemble down on slow machines
HARD = TL + 400.0                       # after this only plain extrapolation is written
EV = None
def log(*a): print('[%6.0f s]' % (time.time() - T0), *a, flush=True)

def job_train(a):
    e, o, seed = a
    w = np.ascontiguousarray(EV[e][o:o + 25]); av = [L for L in LEADS if 12 + L < len(w)]
    r = sample_window(w, av, np.random.RandomState(seed), SCALE)
    return r + [None] * (12 - len(av))

YH, XH = [z.ravel() for z in np.mgrid[0:384:2, 0:384:2]]
MX, MY = [z.astype(np.float32) for z in np.meshgrid(np.arange(384) / 2.0, np.arange(384) / 2.0)]
def to_full(p, s=0.0):
    p = p.reshape(192, 192, 6)
    if s > 0: p = cv2.GaussianBlur(p, (0, 0), s / 2, borderType=cv2.BORDER_REPLICATE)
    return cv2.remap(p, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def compose(P, cuts=CUTS):
    """posterior exceedance maps (H,W,6) -> field whose thresholding gives the chosen sets; inside a class the value is the posterior mean"""
    cls = np.zeros(P.shape[:2], np.int64)
    for k in range(6): cls = np.where(P[..., k] >= cuts[k], k + 1, cls)
    e = CMEAN[0] + (P * np.diff(CMEAN).astype(np.float32)).sum(-1)
    lo = np.array([0] + TH, np.float32)[cls]; hi = np.array(TH + [255.25], np.float32)[cls] - 0.25
    return np.clip(e, lo, hi).astype(np.float32)

class Model:
    """average of tree ensembles with jointly solved leaf values"""
    def __init__(self, X, y, w, ev, nev, cfgs):
        r = np.array([(w * (y > k)).sum() for k in range(6)]) / w.sum(); lam = (1 / np.maximum(r, 1e-6)) ** LAMPOW; self.m = []; self.P = []
        for c in cfgs:
            f = Forest(minleaf=max(int(len(y) * LEAF_FRAC), 20), **c).fit(X, y, w, ev, lam, nev)
            for l1 in (1e-4, 1e-3, 1e-2):
                try: A = leaf_ridge(f, X, y, w, L0, l1)[0]; set_leaves(f, A); break
                except np.linalg.LinAlgError as ex: log('retry ridge', ex)
            self.m.append(f); self.P.append(int(len(A))); gc.collect()
    def predict(self, X, n=9): m = self.m[:n]; return sum(np.clip(f.predict(X, threads=1), 0, 1) for f in m) / len(m)

MODELS = {}; OUT = None
def extrapolate(I, fl):
    """plain advection of the newest frame (only used if something unexpected happens or time runs out)"""
    s = parcel((fl[0] + fl[1] + fl[2]) / 3)
    return np.stack([cv2.remap(I[12], *[cv2.resize(s[l, c], (384, 384), interpolation=cv2.INTER_LINEAR) for c in (1, 0)], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) for l in range(12)]).astype(np.float32)

def job_forecast(f):
    """worker (forked after fitting): features, posteriors and field of one test event; no OpenMP, no BLAS"""
    I = np.ascontiguousarray(np.load(f)[:13]); out = np.empty((12, 384, 384), np.float32); out[:] = I[12]; ok = 1
    try:
        fl = F.flows(I); el = time.time() - T0
        if el > HARD: out = extrapolate(I, fl); ok = 0
        else:
            W = F.Win(I, fl); r = np.empty_like(out)
            for li, L in enumerate(LEADS): r[li] = compose(to_full(MODELS[L].predict(W.rows(L, YH, XH), 1 if el > HARD - 200 else 9), SMOOTH[li]))
            assert np.isfinite(r).all(); out = r
    except Exception as ex: ok = 0; print('fallback', type(ex).__name__, ex, flush=True)
    np.save(os.path.join(OUT, os.path.basename(f)), out)
    return ok

def main(test_dir, out_dir, use_dev=True):
    global EV, OUT, CMEAN
    W, _ = DA.load_windows('/data/train'); ch = DA.link_events(W); EV = DA.assemble(W, ch); del W
    if use_dev:
        D, _ = DA.load_windows('/data/dev'); EV += [d for d in D]
    sub = np.concatenate([e[::6, ::4, ::4].ravel() for e in EV]); c = LUT[sub]; CMEAN = np.array([sub[c == k].mean() if (c == k).any() else CMEAN[k] for k in range(7)]); del sub, c
    log('events', len(EV), 'class means', CMEAN.round(1))
    tasks = [(e, o, 1000 * e + o) for e in range(len(EV)) for o in (OFFS if len(EV[e]) > 25 else OFFS_DEV) if o + 13 < len(EV[e])]
    single = np.array([len(e) <= 25 for e in EV]); nev = len(EV)
    ctx = get_context('fork')
    with ctx.Pool(4) as pool: R = pool.map(job_train, tasks, chunksize=4)
    log('features of', len(tasks), 'training windows'); EV = None; gc.collect()
    files = sorted(glob.glob(os.path.join(test_dir, 'input', '*.npy'))); OUT = out_dir; cfgs = LRS; tfit = None
    for li, L in enumerate(LEADS):
        if tfit is not None:         # keep the schedule on slow machines
            per = (TL - (time.time() - T0) - 2.0 * len(files)) / (12 - li)
            if per < tfit * 1.02 and len(cfgs) > 1: cfgs = cfgs[:-1]; log('schedule: ensembles', len(cfgs))
            elif per < tfit * 1.02 and cfgs[0]['ntree'] > 60: cfgs = [dict(cfgs[0], ntree=60)]; log('schedule: small ensemble')
        k = [i for i, r in enumerate(R) if r[li] is not None]; t = time.time()
        nw = np.bincount([tasks[i][0] for i in k], minlength=nev); ewt = np.where(single, np.minimum(WCAP, WEV / np.maximum(nw, 1)), 1.0).astype(np.float32)
        X = np.concatenate([R[i][li][0] for i in k]); y = np.concatenate([R[i][li][1] for i in k])
        w = np.concatenate([R[i][li][2] * ewt[tasks[i][0]] for i in k]); ev = np.concatenate([np.full(len(R[i][li][1]), tasks[i][0], np.int32) for i in k])
        for r in R: r[li] = None
        MODELS[L] = Model(X, y, w, ev, nev, cfgs); tfit = time.time() - t; log('lead', L, X.shape, 'P', MODELS[L].P, '%.0f s' % tfit); del X, y, w, ev; gc.collect()
    del R; gc.collect(); bad = 0
    with ctx.Pool(4) as pool:
        for n, ok in enumerate(pool.imap_unordered(job_forecast, files, chunksize=1)):
            bad += not ok
            if n % 32 == 31: log('forecast', n + 1)
    ru = [resource.getrusage(q).ru_maxrss / 1e6 for q in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    log('done', len(files), 'fallbacks', bad, 'peak GB parent/child %.1f %.1f' % tuple(ru))

if __name__ == '__main__':
    main(os.environ.get('TEST_DIR', '/data/test'), '/output', use_dev=os.environ.get('USE_DEV', '1') == '1')
