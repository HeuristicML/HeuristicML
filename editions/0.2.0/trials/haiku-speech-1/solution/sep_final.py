import numpy as np
from scipy.ndimage import uniform_filter
from common import istft
from acfsys import analyse
CFG = dict(beta=10.0, sep=2, pen=3.0, band=3, mu=5.0, use_viterbi=False)
SMOOTH_T = 5
SIG_K = 10.0
def separate_with(mix, mask_model, cfg=CFG):
    L = len(mix)
    Y, T, pa, pb, X = analyse(mix, cfg)
    m0 = mask_model.predict(X).reshape(Y.shape)
    c = np.clip(m0, 0.0, 1.0)
    if SMOOTH_T > 1:
        c = uniform_filter(c, size=(SMOOTH_T, 1), mode='nearest')
    m = 1.0/(1.0+np.exp(-SIG_K*(c-0.5)))
    return istft(m*Y, L), istft((1-m)*Y, L)
