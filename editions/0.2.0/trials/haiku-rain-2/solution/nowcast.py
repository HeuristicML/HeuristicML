import os, sys, glob, time
import numpy as np
import cv2
from scipy import ndimage as ndi
from multiprocessing import Pool
from sklearn.ensemble import RandomForestRegressor

TRAIN_DIR = os.environ.get('TRAIN_DIR', '/data/train')
TEST_DIR = os.environ.get('TEST_DIR', '/data/test')
OUT_DIR = os.environ.get('OUT_DIR', '/output')
THR = [16, 74, 133, 160, 181, 219]
LEVEL_VAL = np.array([0, 16, 74, 133, 160, 181, 219], np.float32)
THETA = np.array([0.422, 0.3955, 0.2537, 0.1803, 0.1597, 0.0826], np.float32)
SIG = 2.5
N_TREES = 50
MF = 0.3
MSL = 20
SEED = 0

# ---------- optical flow and advection (direct solves, no gradient descent) ----------
def warp_sample(img, mx, my):
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def fb(a, b, ws=31):
    # OpenCV Farneback: polynomial expansion + per-pixel 2x2 solves
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, ws, 3, 5, 1.2, 0)

def vel(X, lags, sm=2.0, ws=31):
    acc = np.zeros((384, 384, 2), np.float32)
    for s in lags:
        u = fb(X[12], X[12 - s], ws=ws)
        acc += -u / s
    v = acc / len(lags)
    if sm > 0:
        v = cv2.GaussianBlur(v, (0, 0), sm)
    return v[..., 0].copy(), v[..., 1].copy()

def trace_back(vx, vy, steps, bx, by):
    out = []
    px, py = bx.copy(), by.copy()
    for k in range(steps):
        vxx = warp_sample(vx, px, py)
        vyy = warp_sample(vy, px, py)
        px = px - vxx
        py = py - vyy
        out.append((px.copy(), py.copy()))
    return out

NAMES = ['F0','F1','F2','F3','F6','F12','vx','vy','speed','speed_s','gvx','gvy','L3','L6','L12',
         'A1','A2','A3','A4','A6','A8','A10','A12','MA6','MA12','G2','G6','MX7','MX21','D1','D74','D16',
         'gmean','gfrac16','gtrend','row','col',
         'TMAX','TMEAN','SLOPE','D133','A6L','A12L','A6S','A12S','MA12b','AG12','MX15',
         'A6X','A12X','A6Y','A12Y','A12_3','MA6b',
         'M1','M2','M3','M4','M6','M8','M10','M12','MM6','MM12']

def adv_mid(vx, vy, now, yy, xx, leads=(1, 2, 3, 4, 6, 8, 10, 12), w=0.75, iters=3):
    # semi-Lagrangian advection with velocity averaged between destination and (iterated) source
    out = {}
    for l in leads:
        px = xx - l * vx; py = yy - l * vy
        for _ in range(iters):
            vxs = warp_sample(vx, px, py); vys = warp_sample(vy, px, py)
            px = xx - l * ((1 - w) * vx + w * vxs); py = yy - l * ((1 - w) * vy + w * vys)
        out[l] = warp_sample(now, px, py)
    return out

def window_maps(X):
    X = np.asarray(X)
    Xf = X.astype(np.float32)
    F = {s: Xf[12 - s] for s in range(13)}
    vx, vy = vel(X, (4,))
    H, W = vx.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    m = {'F0': F[0]}
    for s in (1, 2, 3, 6, 12):
        m[f'F{s}'] = F[s]
    m['vx'] = vx; m['vy'] = vy
    sp = np.sqrt(vx ** 2 + vy ** 2)
    m['speed'] = sp; m['speed_s'] = ndi.gaussian_filter(sp, 6)
    m['gvx'] = np.full((H, W), float(vx.mean()), np.float32)
    m['gvy'] = np.full((H, W), float(vy.mean()), np.float32)
    tr = trace_back(vx, vy, 12, xx, yy)
    for s in (3, 6, 12):
        px, py = tr[s - 1]
        m[f'L{s}'] = F[0] - warp_sample(F[s], px, py)
    for l in (1, 2, 3, 4, 6, 8, 10, 12):
        m[f'A{l}'] = warp_sample(F[0], xx - l * vx, yy - l * vy)
    m['MA6'] = ndi.maximum_filter(m['A6'], size=7)
    m['MA12'] = ndi.maximum_filter(m['A12'], size=7)
    m['MA6b'] = ndi.maximum_filter(m['A6'], size=15)
    m['MA12b'] = ndi.maximum_filter(m['A12'], size=15)
    m['AG12'] = ndi.gaussian_filter(m['A12'], 3)
    m['G2'] = ndi.gaussian_filter(F[0], 2)
    m['G6'] = ndi.gaussian_filter(F[0], 6)
    m['MX7'] = ndi.maximum_filter(F[0], size=7)
    m['MX15'] = ndi.maximum_filter(F[0], size=15)
    m['MX21'] = ndi.maximum_filter(F[0], size=21)
    nz = F[0] > 0
    m['D1'] = np.minimum(ndi.distance_transform_edt(~nz), 100).astype(np.float32)
    m['D74'] = np.minimum(ndi.distance_transform_edt(F[0] < 74), 100).astype(np.float32)
    m['D16'] = np.minimum(ndi.distance_transform_edt(F[0] < 16), 100).astype(np.float32)
    m['D133'] = np.minimum(ndi.distance_transform_edt(F[0] < 133), 100).astype(np.float32)
    m['gmean'] = np.full((H, W), F[0].mean(), np.float32)
    m['gfrac16'] = np.full((H, W), (F[0] >= 16).mean(), np.float32)
    m['gtrend'] = np.full((H, W), F[0].mean() - F[6].mean(), np.float32)
    m['row'] = yy; m['col'] = xx
    m['TMAX'] = Xf.max(0)
    m['TMEAN'] = Xf.mean(0)
    tt = np.arange(13, dtype=np.float32) - 6.0
    m['SLOPE'] = np.tensordot(tt, Xf - Xf.mean(0), axes=(0, 0)) / float((tt ** 2).sum())
    vxl, vyl = vel(X, (6, 12))
    vxs, vys = vel(X, (1, 2))
    v3x, v3y = vel(X, (3,))
    for l in (6, 12):
        m[f'A{l}L'] = warp_sample(F[0], xx - l * vxl, yy - l * vyl)
        m[f'A{l}S'] = warp_sample(F[0], xx - l * vxs, yy - l * vys)
    m['A12_3'] = warp_sample(F[0], xx - 12 * v3x, yy - 12 * v3y)
    m['A6X'] = warp_sample(F[0], xx - 6 * 0.6 * vx, yy - 6 * 0.6 * vy)
    m['A12X'] = warp_sample(F[0], xx - 12 * 0.6 * vx, yy - 12 * 0.6 * vy)
    m['A6Y'] = warp_sample(F[0], xx - 6 * 1.4 * vx, yy - 6 * 1.4 * vy)
    m['A12Y'] = warp_sample(F[0], xx - 12 * 1.4 * vx, yy - 12 * 1.4 * vy)
    mids = adv_mid(vx, vy, F[0], yy, xx)
    for l in (1, 2, 3, 4, 6, 8, 10, 12):
        m[f'M{l}'] = mids[l]
    m['MM6'] = ndi.maximum_filter(mids[6], size=7)
    m['MM12'] = ndi.maximum_filter(mids[12], size=7)
    return m

def feature_matrix(m, idx):
    return np.stack([m[n].ravel()[idx] for n in NAMES], 1).astype(np.float32)

def rel_mask(m):
    return ((m['F0'] >= 30) | (m['A12'] >= 30) | (m['A6'] >= 30) | (m['MA12'] >= 60) | (m['D74'] <= 10)).ravel()

THR_HI = THR[2:]

def proc_train(args):
    fn, seed = args
    X = np.load(fn)
    Y = np.load(fn.replace('/input/', '/target/'))
    m = window_maps(X)
    rng = np.random.default_rng(seed)
    D1 = m['D1'].ravel()
    near = np.flatnonzero(D1 <= 30); far = np.flatnonzero(D1 > 30)
    sn = rng.choice(near, size=min(600, near.size), replace=False)
    sf = rng.choice(far, size=min(200, far.size), replace=False)
    idxA = np.concatenate([sn, sf])
    wA = np.concatenate([np.full(sn.size, near.size / max(sn.size, 1)),
                         np.full(sf.size, far.size / max(sf.size, 1))]).astype(np.float32)
    rel = np.flatnonzero(rel_mask(m))
    sr = rng.choice(rel, size=min(1000, rel.size), replace=False) if rel.size else np.array([], int)
    FA = feature_matrix(m, idxA)
    FB = feature_matrix(m, sr)
    Yf = Y.reshape(12, -1)
    YA = Yf[:, idxA]; YB = Yf[:, sr]
    BA = np.transpose(np.stack([(YA >= t) for t in THR], 1), (2, 1, 0)).reshape(idxA.size, 72).astype(np.uint8)
    BB = np.transpose(np.stack([(YB >= t) for t in THR_HI], 1), (2, 1, 0)).reshape(sr.size, 48).astype(np.uint8)
    return FA, wA, BA, FB, BB

def fit_forest(F, W, B, max_samples, seed):
    p = B.mean(0)
    scale = (1.0 / np.sqrt(p * (1 - p) + 1e-4)).astype(np.float32)
    rf = RandomForestRegressor(n_estimators=N_TREES, max_features=MF, min_samples_leaf=MSL, n_jobs=4,
                               random_state=seed, max_samples=max_samples)
    rf.fit(F, B.astype(np.float32) * scale, sample_weight=W)
    return rf, scale

def predict_window(rfA, scA, rfB, scB, X):
    m = window_maps(X)
    N = 384 * 384
    F = feature_matrix(m, np.arange(N))
    PA = (rfA.predict(F).astype(np.float32) / scA).reshape(384, 384, 6, 12)
    P = PA.copy()
    if rfB is not None:
        rel = rel_mask(m)
        PB = np.zeros((N, 4, 12), np.float32)
        if rel.any():
            PB[rel] = (rfB.predict(F[rel]).astype(np.float32) / scB).reshape(-1, 4, 12)
        relg = rel.reshape(384, 384)
        P[:, :, 2:, :] = np.where(relg[:, :, None, None], PB.reshape(384, 384, 4, 12), PA[:, :, 2:, :])
    P = ndi.gaussian_filter(P.reshape(384, 384, 72), (SIG, SIG, 0)).reshape(N, 6, 12)
    S = np.cumsum(P - THETA[None, :, None], axis=1)
    S = np.concatenate([np.zeros_like(S[:, :1]), S], 1)
    j = np.argmax(S, axis=1)  # (N,12)
    return LEVEL_VAL[j].T.reshape(12, 384, 384).astype(np.float32)

def main():
    t0 = time.time()
    BUDGET_FIT_B = 1500.0   # skip the high-threshold forest if feature building + fit A is already slow
    BUDGET_PRED = 2900.0    # after this, remaining windows use the learning-free fallback
    os.makedirs(OUT_DIR, exist_ok=True)
    tests = sorted(glob.glob(os.path.join(TEST_DIR, 'input', '*.npy')))
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, 'input', '*.npy'))) if os.path.isdir(TRAIN_DIR) else []
    rfA = rfB = None
    if files:
        with Pool(4) as p:
            res = p.map(proc_train, [(f, i) for i, f in enumerate(files)], chunksize=8)
        FA = np.concatenate([r[0] for r in res]); WA = np.concatenate([r[1] for r in res]); BA = np.concatenate([r[2] for r in res])
        FB = np.concatenate([r[3] for r in res]); BB = np.concatenate([r[4] for r in res])
        del res
        print('rows', FA.shape, FB.shape, 'features', round(time.time() - t0, 1), flush=True)
        rfA, scA = fit_forest(FA, WA, BA, 0.5, SEED)
        print('fit A', round(time.time() - t0, 1), flush=True)
        if time.time() - t0 < BUDGET_FIT_B:
            rfB, scB = fit_forest(FB, np.ones(FB.shape[0], np.float32), BB, 0.3, SEED + 1)
            print('fit B', round(time.time() - t0, 1), flush=True)
        del FA, FB
    for fn in tests:
        X = np.load(fn)
        if rfA is None or time.time() - t0 > BUDGET_PRED:
            out = advection_fallback(X)
        else:
            out = predict_window(rfA, scA, rfB, scB, X)
        assert out.shape == (12, 384, 384) and np.isfinite(out).all()
        np.save(os.path.join(OUT_DIR, os.path.basename(fn)), out.astype(np.float32))
    print('wrote', len(tests), 'forecasts in', round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    main()
