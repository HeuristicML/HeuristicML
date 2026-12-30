"""Development check: scores /output against a labelled split (dev only)."""
import os, sys, glob, numpy as np
from seplib import read_wav, si_sdr
d = sys.argv[1] if len(sys.argv) > 1 else '/data/dev'
res = []
for f in sorted(glob.glob(d + '/input/*.wav')):
    i = os.path.basename(f)[:-4]
    p = '/output/%s.f32' % i
    if not os.path.exists(p):
        continue
    x = read_wav(f).astype(np.float64); T = len(x)
    y = np.fromfile(p, dtype='<f4').astype(np.float64).reshape(2, -1)
    assert y.shape[1] == T, (y.shape, T)
    s1 = read_wav('%s/s1/%s.wav' % (d, i)).astype(np.float64); s2 = read_wav('%s/s2/%s.wav' % (d, i)).astype(np.float64)
    b1 = si_sdr(s1, x); b2 = si_sdr(s2, x)
    a = si_sdr(s1, y[0]) + si_sdr(s2, y[1]); b = si_sdr(s1, y[1]) + si_sdr(s2, y[0])
    res.append((max(a, b) - b1 - b2) / 2)
res = np.array(res)
print('n=%d mean SI-SDRi %.4f +- %.4f (sd %.3f, frac>0 %.3f)' % (len(res), res.mean(), res.std() / np.sqrt(len(res)), res.std(), (res > 0).mean()))
