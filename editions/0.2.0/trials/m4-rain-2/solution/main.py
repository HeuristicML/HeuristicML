"""SEVIR VIL nowcasting entry point.
Fits the empirical conditional-probability tables from the labelled windows in
TRAIN_DIR / DEV_DIR, then forecasts every window in TEST_DIR into OUT_DIR."""
import os, sys, glob, time
import numpy as np
from multiprocessing import Pool
import core
from core import *

TRAIN_DIR = os.environ.get('TRAIN_DIR', '/data/train')
DEV_DIR = os.environ.get('DEV_DIR', '/data/dev')
TEST_DIR = os.environ.get('TEST_DIR', '/data/test')
OUT_DIR = os.environ.get('OUT_DIR', '/output')
NSUB = int(os.environ.get('NSUB', '6000'))
KEYS = os.environ.get('KEYS', 'v,b,mx,tr').split(',')
_model = None; _cut = None

def _pred_worker(f):
    x = np.load(f)
    fl = fields(x)
    if _model is None:
        out = np.clip(np.rint(fl['v']), 0, 255).astype(np.uint8)
    else:
        q = quantise(fl, None)
        p, mean = _model.prob(q)
        out = np.rint(decide(p, mean, _cut)).reshape(12, H, W).astype(np.uint8)
    np.save(os.path.join(OUT_DIR, os.path.basename(f)), out)
    return f

def _init(model, cut):
    global _model, _cut
    _model = model; _cut = cut

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    tests = sorted(glob.glob(os.path.join(TEST_DIR, 'input', '*.npy')))
    tr = sorted(glob.glob(os.path.join(TRAIN_DIR, 'input', '*.npy')))
    dv = sorted(glob.glob(os.path.join(DEV_DIR, 'input', '*.npy')))
    if len(tr) == 0 and len(dv) > 0:
        tr, dv = dv, []
    if len(tr) > 0:
        with Pool(4) as pool:
            R = pool.map(extract, [(f, NSUB, i) for i, f in enumerate(tr + dv)], chunksize=4)
        qs = [r[0] for r in R]; ys = [r[1].ravel() for r in R]
        ntr = len(tr)
        model = Model(KEYS).fit(qs[:ntr], ys[:ntr])
        cut = fit_cutoffs([model.prob(q)[0] for q in qs[ntr:]], ys[ntr:]) if ntr < len(qs) else np.full(6, 0.3)
        del qs, ys, R
        print('fit done', round(time.time() - t0, 1), 'cut', np.round(cut, 3), flush=True)
    else:
        model = None; cut = None
        print('no labelled data found: falling back to plain advection', flush=True)
    if len(tests) > 0:
        with Pool(4, initializer=_init, initargs=(model, cut)) as pool:
            for _ in pool.imap_unordered(_pred_worker, tests, chunksize=2):
                pass
    print('wrote', len(tests), 'forecasts in', round(time.time() - t0, 1), 's', flush=True)

if __name__ == '__main__':
    main()
