"""Per-mixture harmonic-comb + local Gaussian model separator (no training stage).

Each mixture is processed independently:
  1. STFT (32 ms sqrt-Hann window, 8 ms hop, 129 bins).
  2. Whitened harmonic-sum pitch salience over 96 log-spaced F0 candidates
     (65-400 Hz); two pitch candidates per frame by iterative harmonic
     cancellation of the competing candidate.
  3. Speaker identity of the pitch candidates from a within-mixture 2-means
     clustering of their log-F0 values.
  4. Per-speaker Viterbi refinement of the pitch tracks on the residual
     salience (competing harmonics removed), constrained to each speaker's
     F0 cluster range.
  5. Harmonic combs -> local Gaussian model, EM refinement of the two
     spectral envelopes, Wiener masks, iSTFT.
If anything fails for a file, the mixture itself is written to both channels.
"""
import sys, os, glob, traceback
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hs2 import separate
KW = dict(use_vit=True, lam=40.0, thr=1.1, gamma=0.8)
def work(args):
    p, out_dir = args
    x, sr = sf.read(p, dtype='float32')
    if x.ndim > 1:
        x = x.mean(axis=1)
    try:
        if len(x) < 1024 or not np.isfinite(x).all() or np.max(np.abs(x)) <= 0:
            raise ValueError('degenerate input')
        e1, e2 = separate(x.astype(np.float32), **KW)
        e1 = np.nan_to_num(e1); e2 = np.nan_to_num(e2)
        if len(e1) != len(x) or len(e2) != len(x) or not (np.isfinite(e1).all() and np.isfinite(e2).all()):
            raise ValueError('bad output')
    except Exception:
        traceback.print_exc(file=sys.stderr)
        e1, e2 = x, x
    np.stack([e1, e2]).astype('<f4').tofile(os.path.join(out_dir, os.path.basename(p)[:-4] + '.f32'))
    return 1
def main(in_dir, out_dir):
    from joblib import Parallel, delayed
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(in_dir, '*.wav')))
    Parallel(4, batch_size=8)(delayed(work)((p, out_dir)) for p in files)
if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0] if len(a) > 0 else '/data/test/input', a[1] if len(a) > 1 else '/output')
