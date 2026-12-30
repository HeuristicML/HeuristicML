import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import model
from core import *

def main():
    t0 = time.time()
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = os.environ.get('OUT_DIR', '/output')
    train_dir = os.environ.get('TRAIN_DIR', '/data/train')
    nproc = int(os.environ.get('NPROC', '4'))
    nfit = int(os.environ.get('NFITPROC', '3'))   # fit tables are large; fewer processes for the fit
    FIT_DEADLINE = float(os.environ.get('FIT_DEADLINE', '1800'))
    os.makedirs(out_dir, exist_ok=True)
    MAP = None
    try:
        tr = list_split(train_dir)
        nf = int(os.environ.get('NFIT', '288'))
        step = max(1, len(tr) // nf)
        sel = tr[::step][:nf]
        if len(sel) < 8:
            raise RuntimeError('no training windows found in %s' % train_dir)
        tabs = np.zeros((12, model.NCELL, model.NQ), np.int32)
        with Pool(nfit) as p:
            for part in p.imap_unordered(model.fit_worker, [(train_dir, f) for f in sel], chunksize=1):
                tabs += part
                if time.time() - t0 > FIT_DEADLINE:      # keep a safe margin inside the time budget
                    print('fit deadline reached', flush=True)
                    p.terminate()
                    break
        MAP = model.derive_map(tabs)
        del tabs
        print('fit on %d windows in %.1fs' % (len(sel), time.time() - t0), flush=True)
    except Exception as e:
        print('fit failed, using heuristic remap:', repr(e), flush=True)
        # decision thresholds of the plain advected forecast measured on training data (no labels needed)
        xs = np.array([0, 15.3, 67.5, 119.4, 147.9, 173.4, 216.2, 255.0])
        ys = np.array([0, 16, 74, 133, 160, 181, 219, 255.0])
        # cell index = searchsorted(E1, value) -> bins 1..N1-1 are used, bin 0 is empty
        ym = np.interp((model.E1[:-1] + model.E1[1:]) / 2, xs, ys)
        ym = np.concatenate([[ym[0]], ym])
        MAP = np.tile(np.repeat(ym, model.NCON).astype(np.float32), (12, 1))
    model.MAP = MAP
    files = list_split(test_dir)
    with Pool(nproc) as p:
        for i, f in enumerate(p.imap_unordered(model.predict_worker, [(test_dir, f, out_dir) for f in files], chunksize=1)):
            if (i + 1) % 64 == 0: print('predicted', i + 1, '%.1fs' % (time.time() - t0), flush=True)
    print('done %d files in %.1fs' % (len(files), time.time() - t0), flush=True)

if __name__ == '__main__':
    main()
