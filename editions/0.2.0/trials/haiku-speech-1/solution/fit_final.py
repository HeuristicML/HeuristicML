import numpy as np, time, warnings
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from common import stft, load_item, list_split
from f0oracle import acf_pitch
from tracker import harm_feats
from pitch import G, F0G
import acfsys
from acfsys import analyse, LAGS
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
LOG_F0G = np.log(F0G)
def _fl(f, T):
    return np.concatenate([f, np.zeros(max(0, T-len(f)))])[:T]
def sal_item(args):
    split, uid, nper, seed = args
    mix, s1, s2 = load_item(split, uid)
    Y = stft(mix); T = Y.shape[0]
    F, _, _ = harm_feats(Y)
    a1, _ = acf_pitch(s1); a2, _ = acf_pitch(s2)
    f1 = _fl(a1, T); f2 = _fl(a2, T)
    tgt = np.zeros((T, G), bool)
    for f in [f1, f2]:
        v = f > 0; l = np.log(np.maximum(f, 1.0))
        tgt |= (np.abs(LOG_F0G[None, :]-l[:, None]) < 0.03) & v[:, None]
    Ff = F.reshape(-1, F.shape[2]); tg = tgt.reshape(-1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tg), size=min(nper, len(tg)), replace=False)
    return Ff[idx].astype(np.float32), tg[idx].astype(np.int8)
def mask_item(args):
    split, uid, nper, seed = args
    mix, s1, s2 = load_item(split, uid)
    Y, T, pa, pb, X = analyse(mix, CFG_GLOBAL)
    S1 = stft(s1)[:T]; S2 = stft(s2)[:T]
    a1, _ = acf_pitch(s1); a2, _ = acf_pitch(s2)
    f1 = _fl(a1, T); f2 = _fl(a2, T)
    l1 = np.log(np.maximum(f1, 1.0)); l2 = np.log(np.maximum(f2, 1.0))
    la = np.log(8000.0/LAGS[pa].astype(float)); lb = np.log(8000.0/LAGS[pb].astype(float))
    vo = (f1 > 0) & (f2 > 0)
    if vo.sum() > 0:
        dd = np.mean(np.abs(la[vo]-l1[vo])) + np.mean(np.abs(lb[vo]-l2[vo]))
        ds = np.mean(np.abs(la[vo]-l2[vo])) + np.mean(np.abs(lb[vo]-l1[vo]))
    else:
        dd, ds = 0, 1
    Sa = S1 if dd <= ds else S2
    tgt = np.clip(np.real(Sa*np.conj(Y))/(np.abs(Y)**2+1e-10), 0, 1.2).reshape(-1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tgt), size=min(nper, len(tgt)), replace=False)
    return X[idx].astype(np.float32), tgt[idx].astype(np.float32)
CFG_GLOBAL = dict(beta=10.0, sep=2, pen=3.0, band=3, mu=5.0, use_viterbi=False)
def fit_all(uids, n_sal=120, n_mask=240, sal_rows=3000, mask_rows=3000, ntree_sal=60, ntree_mask=60, log=print, seed=0):
    global CFG_GLOBAL
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(sal_item, [('train', u, sal_rows, seed+i) for i, u in enumerate(uids[:n_sal])], chunksize=4)
    Xs = np.concatenate([r[0] for r in res]); ys = np.concatenate([r[1] for r in res]); del res
    log('sal data', Xs.shape, 'pos %.3f' % ys.mean(), 'prep %.1f' % (time.time()-t0))
    sal = RandomForestClassifier(n_estimators=ntree_sal, min_samples_leaf=10, max_features=0.5, n_jobs=4, random_state=seed)
    t1 = time.time(); sal.fit(Xs, ys); log('sal fit %.1f' % (time.time()-t1))
    del Xs, ys
    acfsys.SAL = sal
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(mask_item, [('train', u, mask_rows, seed+1000+i) for i, u in enumerate(uids[n_sal:n_sal+n_mask])], chunksize=2)
    X = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res]); del res
    log('mask data', X.shape, 'prep %.1f' % (time.time()-t0))
    t1 = time.time()
    mask = RandomForestRegressor(n_estimators=ntree_mask, min_samples_leaf=20, max_features=0.33, n_jobs=4, random_state=seed)
    mask.fit(X, y); log('mask fit %.1f' % (time.time()-t1))
    return sal, mask
