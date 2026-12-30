"""Standalone entry point: refit from labelled training data, then separate each test mixture.

No neural networks and no gradient-based optimisation are used anywhere:
  * pitch analysis  : FFT / harmonic interpolation + discrete Viterbi search
  * mask regression : ExtraTrees (impurity splits, closed-form leaf averages)
  * speaker identity: Lloyd 2-means + discrete 2-state Viterbi
"""
import numpy as np, soundfile as sf, glob, os, time, sys
from multiprocessing import Pool
from model import fit
import gen_data
from sepfinal import separate

_MODEL = None


def _init(model):
    global _MODEL
    _MODEL = model
    _MODEL.n_jobs = 1


def _work(path):
    x, sr = sf.read(path)
    n = len(x)
    e1, e2 = separate(x, _MODEL)
    out = np.empty((2, n), dtype='<f4')
    out[0] = np.nan_to_num(e1[:n], nan=0.0, posinf=0.0, neginf=0.0)
    out[1] = np.nan_to_num(e2[:n], nan=0.0, posinf=0.0, neginf=0.0)
    return out


def main():
    t0 = time.time()
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    outdir = os.environ.get('OUT_DIR', '/output')
    os.makedirs(outdir, exist_ok=True)
    ntrain = int(os.environ.get('NTRAIN', '500'))
    tmp = '/tmp/fitdata.npz'
    sys.argv = ['gen_data', 'train', str(ntrain), tmp, 'single_reg']
    gen_data.main()
    d = np.load(tmp)
    model = fit(d['X'], d['y'], nt=50, leaf=15, mf=0.7, seed=0)
    print('fit done %.1fs' % (time.time() - t0), flush=True)
    files = sorted(glob.glob(os.path.join(test_dir, 'input', '*.wav')))
    with Pool(4, initializer=_init, initargs=(model,)) as p:
        for f, out in zip(files, p.imap(_work, files, chunksize=4)):
            b = os.path.splitext(os.path.basename(f))[0]
            out.tofile(os.path.join(outdir, b + '.f32'))
    print('done %d files %.1fs' % (len(files), time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
