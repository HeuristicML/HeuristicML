import numpy as np, cv2, time
from numba import njit, prange

@njit(parallel=True, fastmath=True, cache=True)
def _hist2(gray, nbins=9):
    H, W = gray.shape
    gh = (H + 1) // 2
    gw = (W + 1) // 2
    out = np.zeros((gh, gw, nbins), dtype=np.float32)
    for y in prange(1, H - 1):
        cy = y >> 1
        for x in range(1, W - 1):
            dx = gray[y, x+1] - gray[y, x-1]
            dy = gray[y+1, x] - gray[y-1, x]
            mag = np.sqrt(dx*dx + dy*dy)
            if mag > 1e-8:
                ang = np.arctan2(dy, dx)
                if ang < 0.0:
                    ang += np.pi
                elif ang >= np.pi:
                    ang -= np.pi
                pos = ang * (nbins / np.pi) - 0.5
                b0 = int(np.floor(pos))
                fr = pos - b0
                cx = x >> 1
                b0m = b0 % nbins
                b1 = b0 + 1
                if b1 >= nbins:
                    b1 -= nbins
                out[cy, cx, b0m] += mag * (1.0 - fr)
                out[cy, cx, b1] += mag * fr
    return out

_CELLS = [4,6,8,10,12,16,20,24,32,40,48,64,80,96,128]

def grayscale(path_or_img):
    if isinstance(path_or_img, str):
        im = cv2.imread(path_or_img, cv2.IMREAD_COLOR)
    else:
        im = path_or_img
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # slight smoothing and sqrt gamma compression
    g = cv2.GaussianBlur(g, (3,3), 0.7)
    g = np.sqrt(np.maximum(g, 0.0))
    return g

def pyramid_features(path_or_img, cells=_CELLS, nbins=9):
    g = grayscale(path_or_img)
    h2 = _hist2(g, nbins)
    gh, gw, _ = h2.shape
    feats = {}
    for c in cells:
        m = c // 2
        r = gh // m; q = gw // m
        if r < 3 or q < 3:
            continue
        h = h2[:r*m, :q*m].reshape(r, m, q, m, nbins).sum(axis=(1,3)).astype(np.float32)
        # sliding 2x2 cell blocks
        v = np.lib.stride_tricks.sliding_window_view(h, (2,2), axis=(0,1))
        # v shape (r-1,q-1,nbins,2,2) likely
        v = np.ascontiguousarray(v.transpose(0,1,3,4,2)).reshape(r-1, q-1, 4*nbins)
        # L2-Hys block normalization
        n = np.sqrt(np.sum(v*v, axis=2, keepdims=True) + 1e-5)
        v = v / n
        np.minimum(v, 0.2, out=v)
        n2 = np.sqrt(np.sum(v*v, axis=2, keepdims=True) + 1e-5)
        v /= n2
        feats[c] = v
    return feats, (g.shape[1], g.shape[0])

if __name__ == '__main__':
    import glob
    fs = sorted(glob.glob('/data/train/input/*.jpg'))[:5]
    t=time.time()
    for f in fs:
        feats,sz=pyramid_features(f)
    print('time per img', (time.time()-t)/len(fs))
    for c,v in list(feats.items())[:5]: print(c, v.shape)
