import numpy as np
from scipy.ndimage import median_filter
def acf_pitch(x, hop=128, win=384, fmin=70, fmax=350, sr=8000):
    # normalized autocorrelation pitch per frame (oracle on clean source)
    x = np.asarray(x, float)
    pad = np.pad(x, (win, win+400))
    lmin = int(sr/fmax); lmax = int(sr/fmin)
    T = 1 + (len(x)-1)//hop
    f0 = np.zeros(T); vuv = np.zeros(T)
    for t in range(T):
        c = t*hop + win
        seg = pad[c - win//2 : c + win//2]   # center at t*hop (pad offset)
        if len(seg) < win: continue
        e0 = np.dot(seg, seg) + 1e-9
        best = -1; bl = 0
        r = []
        for L in range(lmin, lmax+1):
            s2 = pad[c - win//2 + L : c + win//2 + L]
            r.append(np.dot(seg, s2) / np.sqrt(e0 * (np.dot(s2, s2)+1e-9)))
        r = np.array(r)
        # pick the first strong peak (avoid octave-down)
        i = np.argmax(r)
        best = r[i]; bl = lmin + i
        f0[t] = sr/bl
        vuv[t] = best
    f0[vuv < 0.6] = 0
    return f0, vuv
