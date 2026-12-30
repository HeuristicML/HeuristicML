import numpy as np, time, sys, os
from multiprocessing import Pool
import numba as nb
from sklearn.ensemble import ExtraTreesRegressor

THR = np.array([16, 74, 133, 160, 181, 219], dtype=np.float32)
THRI = [16, 74, 133, 160, 181, 219]
FV = int(os.environ.get('FV', 4))
SAMP = [int(v) for v in os.environ.get('SAMP', '150,300,300,250').split(',')]
NTREES = int(os.environ.get('NT', 120)); MSL = int(os.environ.get('MSL', 30)); MF = float(os.environ.get('MF', 0.33))
NCAL = int(os.environ.get('NCAL', 48))
NFIT_MAX = int(os.environ.get('NFIT', 100000))
DEV_IN_FIT = int(os.environ.get('DEVFIT', 0))
SEED = 0

from feat import build_feats

def _files(split):
    return sorted(f for f in os.listdir(f'/data/{split}/input') if f.endswith('.npy'))

def proc_train(args):
    split, fname, idx = args
    x = np.load(f'/data/{split}/input/{fname}'); y = np.load(f'/data/{split}/target/{fname}')
    F, names = build_feats(x, version=FV)
    m31 = F[:, names.index('max31')]
    st = np.digitize(m31, [16, 74, 160])
    rng = np.random.default_rng(SEED * 100003 + idx)
    idx_all = []; w_all = []
    for s_ in range(4):
        pop = np.flatnonzero(st == s_)
        n = min(SAMP[s_], len(pop))
        if n == 0: continue
        pick = rng.choice(pop, n, replace=False)
        idx_all.append(pick); w_all.append(np.full(n, len(pop) / n, np.float32))
    s = np.concatenate(idx_all).astype(np.int64); w = np.concatenate(w_all)
    yf = y.reshape(12, -1)[:, s].T
    Yb = (yf[:, :, None] >= THR[None, None, :]).reshape(len(s), -1).astype(np.float32)
    return F[s], Yb, w

def proc_cal(args):
    split, fname, idx = args
    x = np.load(f'/data/{split}/input/{fname}'); y = np.load(f'/data/{split}/target/{fname}').reshape(12, -1)
    F, names = build_feats(x, version=FV)
    rng = np.random.default_rng(777 + idx)
    s = rng.choice(F.shape[0], F.shape[0] // 4, replace=False)
    Yb = (y[:, s].T[:, :, None] >= THR[None, None, :])
    return F[s], Yb

def proc_feat(args):
    split, fname = args
    x = np.load(f'/data/{split}/input/{fname}')
    F, names = build_feats(x, version=FV)
    return F

@nb.njit(parallel=True, cache=False)
def gather_sum(gidx, vals):
    n, T = gidx.shape; K = vals.shape[1]
    out = np.zeros((n, K), np.float32)
    for i in nb.prange(n):
        for t in range(T):
            g = gidx[i, t]
            for k in range(K):
                out[i, k] += vals[g, k]
    return out

class Pred:
    def __init__(self, forest):
        self.forest = forest
        vals = []; luts = []; off = 0
        for est in forest.estimators_:
            tr = est.tree_; cl = tr.children_left
            leaf = np.flatnonzero(cl == -1)
            lut = np.full(tr.node_count, -1, np.int64); lut[leaf] = off + np.arange(len(leaf))
            vals.append(tr.value[leaf, :, 0].astype(np.float32)); luts.append(lut); off += len(leaf)
        self.vals = np.concatenate(vals); self.luts = luts; self.T = len(luts)
    def predict(self, F):
        leaves = self.forest.apply(F)
        g = np.empty(leaves.shape, np.int64)
        for t in range(self.T):
            g[:, t] = self.luts[t][leaves[:, t]]
        return (gather_sum(g, self.vals) / self.T).reshape(-1, 12, 6)

def levels_from(P, c):
    """P (n,6) probs for one lead, c (6,) cutoffs -> level 0..6 (upward-closed max rule)."""
    lev = np.zeros(P.shape[0], np.int8)
    for k in range(6):
        lev[P[:, k] >= c[k]] = k + 1
    return lev

def realized_score(lev, Yl, W):
    # lev (n,), Yl (n,6) bool, W (n,)
    tot = 0.0; per = []
    for k in range(6):
        pred = lev > k
        y = Yl[:, k]
        h = W[pred & y].sum(); f = W[pred & ~y].sum(); m = W[~pred & y].sum()
        s = h / (h + m + f + 1e-4); per.append(s)
    return float(np.mean(per)), np.array(per)

def calibrate(Pc, Yc, Wc):
    """Pc (n,12,6) probs, Yc (n,12,6) bool, Wc (n,). Returns cutoffs (12,6) under the nested upward-closed rule.
    Cutoff candidates are multiples of 0.01 in [0.02, 0.90]; counts use 0.01-bin cumulative sums."""
    NB = 101
    cut = np.zeros((12, 6))
    for l in range(12):
        P = Pc[:, l, :].astype(np.float64); Y = Yc[:, l, :].astype(np.float64); W = Wc.astype(np.float64)
        totpos = (W[:, None] * Y).sum(0)
        act = P.max(1) >= 0.02
        Ps = P[act]; Ys = Y[act]; Ws = W[act]
        B = np.clip(np.floor(Ps * 100 + 1e-9), 0, 100).astype(np.int64)
        WY = Ws[:, None] * Ys; WN = Ws[:, None] * (1 - Ys)
        def suffix(v):  # v (NB,) -> cumulative sum over bins >= idx
            return np.cumsum(v[::-1])[::-1]
        def binned(k, wts):
            return suffix(np.bincount(B[:, k], weights=wts, minlength=NB))
        c = np.zeros(6)  # cutoff indices (in 0.01 units)
        idxs = np.arange(NB)
        # independent init
        for k in range(6):
            hits = binned(k, WY[:, k]); fa = binned(k, WN[:, k])
            miss = totpos[k] - hits
            sc = hits / (hits + miss + fa + 1e-4)
            sc[:2] = -1; sc[91:] = -1
            c[k] = int(np.argmax(sc))
        for sweep in range(3):
            for k in range(6):
                lev_o = np.zeros(len(Ps), np.int64)
                for j in range(6):
                    if j != k:
                        lev_o = np.maximum(lev_o, (j + 1) * (Ps[:, j] >= c[j] / 100.0 - 1e-12))
                # per-threshold score curves over candidate idx
                tot = np.zeros(NB)
                for j in range(6):
                    base = (lev_o > j)
                    if j <= k:
                        h_var = binned(k, WY[:, j] * (~base)); f_var = binned(k, WN[:, j] * (~base))
                    else:
                        h_var = np.zeros(NB); f_var = np.zeros(NB)
                    h_c = float(np.sum(WY[base, j])); f_c = float(np.sum(WN[base, j]))
                    hits = h_c + h_var; fa = f_c + f_var
                    miss = totpos[j] - hits
                    tot += hits / (hits + miss + fa + 1e-4)
                tot /= 6.0
                tot[:2] = -1; tot[91:] = -1
                c[k] = int(np.argmax(tot))
        cut[l] = c / 100.0
    return cut

def encode(P, cut):
    """P (HW,12,6) -> uint8 values (12,HW): level value thr[level-1] or 0."""
    HW = P.shape[0]
    out = np.zeros((12, HW), np.uint8)
    for l in range(12):
        lev = levels_from(P[:, l, :], cut[l])
        vals = np.zeros(HW, np.uint8)
        for k in range(6):
            vals[lev == k + 1] = THRI[k]
        out[l] = vals
    return out

SMOOTH = float(os.environ.get('SMOOTH', 2.0))
CALDEV = int(os.environ.get('CALDEV', 1))

def smooth_probs(P):
    """P (HW,12,6) float32 probabilities -> spatially Gaussian-smoothed (sigma=SMOOTH px) per channel."""
    if SMOOTH <= 0:
        return P
    import cv2
    Q = np.ascontiguousarray(P.reshape(384, 384, 72), dtype=np.float32)
    Q = cv2.GaussianBlur(Q, (0, 0), SMOOTH)
    return Q.reshape(-1, 12, 6)

def main(test_dir, out_dir):
    t0 = time.time()
    tr_files = _files('train')
    ntr = len(tr_files)
    cal_ids = list(range(ntr - NCAL, ntr))
    fit_ids = list(range(0, ntr - NCAL))[:NFIT_MAX]
    jobs = [('train', tr_files[i], i) for i in fit_ids]
    if DEV_IN_FIT and os.path.isdir('/data/dev/input') and os.path.isdir('/data/dev/target'):
        dv = _files('dev')
        jobs += [('dev', f, 100000 + j) for j, f in enumerate(dv)]
    with Pool(4) as pool:
        out = pool.map(proc_train, jobs, chunksize=4)
    Xs = np.concatenate([o[0] for o in out]); Ys = np.concatenate([o[1] for o in out]); Ws = np.concatenate([o[2] for o in out])
    del out
    print(f'fit rows {Xs.shape} t={time.time()-t0:.1f}', flush=True)
    t1 = time.time()
    forest = ExtraTreesRegressor(n_estimators=NTREES, min_samples_leaf=MSL, max_features=MF, n_jobs=4, random_state=SEED)
    forest.fit(Xs, Ys, sample_weight=Ws)
    print(f'fit {time.time()-t1:.1f}s', flush=True)
    pr = Pred(forest); del Xs, Ys, Ws
    # calibration: full-frame smoothed probabilities on held-out windows (train tail, plus dev if available)
    t2 = time.time()
    cal_items = [('train', tr_files[i], tr_files[i]) for i in cal_ids]
    if CALDEV and os.path.isdir('/data/dev/input') and os.path.isdir('/data/dev/target'):
        cal_items += [('dev', f, f) for f in _files('dev')]
    rng = np.random.default_rng(1)
    Pc, Yc, Wc = [], [], []
    for split, fname, _ in cal_items:
        x = np.load(f'/data/{split}/input/{fname}')
        y = np.load(f'/data/{split}/target/{fname}').reshape(12, -1)
        F, _n = build_feats(x, version=FV)
        P = smooth_probs(pr.predict(F).reshape(-1, 12, 6))
        sel = rng.choice(P.shape[0], P.shape[0] // 4, replace=False)
        Pc.append(P[sel]); Yc.append(y[:, sel].T[:, :, None] >= THR[None, None, :]); Wc.append(np.full(len(sel), 4.0))
    Pc = np.concatenate(Pc); Yc = np.concatenate(Yc); Wc = np.concatenate(Wc).astype(np.float64)
    print(f'calib data {Pc.shape} t={time.time()-t2:.1f}', flush=True)
    cut = calibrate(Pc, Yc, Wc)
    del Pc, Yc, Wc
    print(f'calibrate t={time.time()-t2:.1f} cut lead0 {cut[0].round(2).tolist()} lead11 {cut[11].round(2).tolist()}', flush=True)
    # prediction
    in_dir = os.path.join(test_dir, 'input')
    tfiles = sorted(f for f in os.listdir(in_dir) if f.endswith('.npy'))
    os.makedirs(out_dir, exist_ok=True)
    t3 = time.time()
    for f in tfiles:
        x = np.load(os.path.join(in_dir, f))
        F, _n = build_feats(x, version=FV)
        P = smooth_probs(pr.predict(F).reshape(-1, 12, 6))
        Z = encode(P, cut).reshape(12, 384, 384)
        np.save(os.path.join(out_dir, f), Z)
    print(f'predicted {len(tfiles)} files in {time.time()-t3:.1f}s total {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    test_dir = sys.argv[1]; out_dir = sys.argv[2]
    main(test_dir, out_dir)
