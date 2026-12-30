"""Entry point: fit on all supplied labelled windows, then forecast every test input."""
import os, sys, glob, time
import numpy as np
import nowcast as nc


def main():
    t0 = time.time()
    td = os.environ.get('TEST_DIR', '/data/test')
    out = '/output'
    os.makedirs(out, exist_ok=True)
    fit_dirs = os.environ.get('FIT_DIRS', '/data/train,/data/dev').split(',')
    files = []
    for d in fit_dirs:
        d = d.strip()
        if d and os.path.isdir(os.path.join(d, 'input')):
            files += sorted(glob.glob(os.path.join(d, 'input', '*.npy')))
    ns = [np.zeros(nc.NCELL) for _ in nc.VARIANTS]
    hs = [np.zeros((nc.NCELL, 6)) for _ in nc.VARIANTS]
    used = 0
    for i, f in enumerate(files):
        tf = os.path.join(os.path.dirname(os.path.dirname(f)), 'target', os.path.basename(f))
        if not os.path.exists(tf):
            continue
        a = np.load(f); b = np.load(tf)
        if a.shape[0] < 5 or b.shape[0] < nc.NL:
            continue
        nc.accumulate(a, b, ns, hs)
        used += 1
        if i % 100 == 0:
            print('fit %d/%d %.0fs' % (i, len(files), time.time() - t0), flush=True)
    P = None
    if used > 0:
        P = nc.fit_table(np.sum(ns, 0), np.sum(hs, 0))
        print('fitted on %d windows, %.0fs' % (used, time.time() - t0), flush=True)
    fs = sorted(glob.glob(os.path.join(td, 'input', '*.npy')))
    for i, f in enumerate(fs):
        a = np.load(f)
        p = nc.predict(a, P) if P is not None else nc.fallback(a)
        np.save(os.path.join(out, os.path.basename(f)), p)
        if i % 50 == 0:
            print('pred %d/%d %.0fs' % (i, len(fs), time.time() - t0), flush=True)
    print('done %d files, %.0fs' % (len(fs), time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
