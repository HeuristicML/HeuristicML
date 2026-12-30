import os, sys, glob, time, random, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core import *
from multiprocessing import get_context
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import RandomForestClassifier

TRAIN_DIR = os.environ.get('TRAIN_DIR', '/data/train')
N_A = int(os.environ.get('N_A', '600'))      # utterances for single-pitch forest
N_B = int(os.environ.get('N_B', '600'))      # disjoint utterances for pair forest
RF1_ROWS = 400000
RF1_TREES = 30
RF2_ROWS = 800000
RF2_TREES = 40
SEED = 0
KHYP = 12
DELTA = 0.1
SMOOTH = 3
SIG_REL = 0.01
SIG_MIN = 15.0
BETA = 1.2
TOP = 12
PAIRS = [(i, j) for i in range(TOP) for j in range(i+1, TOP)]
PI = np.array([p[0] for p in PAIRS])
PJ = np.array([p[1] for p in PAIRS])
LGRID = np.log(GRID)
RF1 = None
RF2 = None


def pair_feats(F, S, top=TOP):
    T = S.shape[0]
    order = np.argsort(-S, axis=1)[:, :top]
    ga = order[:, PI]
    gb = order[:, PJ]
    lo = np.minimum(ga, gb)
    hi = np.maximum(ga, gb)
    rows = np.arange(T)[:, None]
    Fa = F[rows, lo]
    Fb = F[rows, hi]
    Sa = S[rows, lo]
    Sb = S[rows, hi]
    va = Fa[:, :, :10]
    vb = Fb[:, :, :10]
    ma = Fa[:, :, 10:20]
    mb = Fb[:, :, 10:20]
    cov_max = np.maximum(va, vb).mean(2, keepdims=True)
    cov_min = np.minimum(va, vb).mean(2, keepdims=True)
    cov_pk = np.maximum(ma, mb).mean(2, keepdims=True)
    lr = (LGRID[hi]-LGRID[lo])[:, :, None]
    extra = np.concatenate([Sa[:, :, None], Sb[:, :, None], (Sa+Sb)[:, :, None],
                            np.abs(Sa-Sb)[:, :, None], cov_max, cov_min, cov_pk, lr,
                            LGRID[lo][:, :, None]], 2)
    X = np.concatenate([Fa[:, :, :25], Fb[:, :, :25], extra], 2)
    valid = (LGRID[hi]-LGRID[lo]) > np.log(1.06)
    return X.astype(np.float32), lo, hi, valid


def pair_truth(f1, c1, f2, c2, lo, hi, tol=0.03):
    v1 = (f1 > 0) & (c1 > 0.7)
    v2 = (f2 > 0) & (c2 > 0.7)
    both = v1 & v2
    lf_lo = GRID[lo]
    lf_hi = GRID[hi]

    def near(g, f, v):
        return v[:, None] & (np.abs(g/np.maximum(f[:, None], 1e-3)-1) < tol)
    ok = (near(lf_lo, f1, v1) & near(lf_hi, f2, v2)) | (near(lf_lo, f2, v2) & near(lf_hi, f1, v1))
    return ok & both[:, None]


def comb_all(f0):
    f = np.arange(NB)*DF
    h = f[None, :]/np.maximum(f0, 1.0)[:, None]
    n = np.maximum(1, np.round(h))
    dev = (h-n)*f0[:, None]
    sig = np.maximum(SIG_MIN, SIG_REL*f[None, :])
    return np.exp(-0.5*(dev/sig)**2)


def hedged_mask(p, lo, hi, valid, T):
    p = np.where(valid, p, 0.0)
    order = np.argsort(-p, axis=1)[:, :KHYP]
    rows = np.arange(T)[:, None]
    tp = p[rows, order]
    s = tp.sum(1, keepdims=True)
    ok = s[:, 0] > 1e-9
    w = np.where(ok[:, None], tp/np.maximum(s, 1e-12), 1.0/KHYP)
    fa = GRID[lo[rows, order]]
    fb = GRID[hi[rows, order]]
    W = np.zeros((T, NB))
    for k in range(KHYP):
        CA = comb_all(fa[:, k])
        CB = comb_all(fb[:, k])
        Wk = (CA+DELTA)/(CA+CB+2*DELTA)
        W += w[:, k:k+1]*Wk
    W = np.where(ok[:, None], W, 0.5)
    if SMOOTH > 1:
        W = uniform_filter1d(W, size=SMOOTH, axis=0, mode='nearest')
    return W


def _fit_feat_A(name):
    x = read_wav(f'{TRAIN_DIR}/input/{name}')
    s1 = read_wav(f'{TRAIN_DIR}/s1/{name}')
    s2 = read_wav(f'{TRAIN_DIR}/s2/{name}')
    st = STFT()
    X = st.fwd(x)
    T = X.shape[0]
    F = features(lp_norm(X))
    c = frame_centers(T)
    f1, c1 = yin_at_centers(s1, c)
    f2, c2 = yin_at_centers(s2, c)
    y = true_targets(f1, c1, f2, c2)
    return F, y


def _fit_feat_B(args):
    name, seed = args
    x = read_wav(f'{TRAIN_DIR}/input/{name}')
    s1 = read_wav(f'{TRAIN_DIR}/s1/{name}')
    s2 = read_wav(f'{TRAIN_DIR}/s2/{name}')
    st = STFT()
    X = st.fwd(x)
    T = X.shape[0]
    F = features(lp_norm(X))
    S = RF1.predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(T, NG)
    PX, lo, hi, valid = pair_feats(F, S)
    c = frame_centers(T)
    f1, c1 = yin_at_centers(s1, c)
    f2, c2 = yin_at_centers(s2, c)
    y = pair_truth(f1, c1, f2, c2, lo, hi)
    rng = np.random.default_rng(seed)
    sel = rng.choice(T, size=min(T, 60), replace=False)
    m = valid[sel]
    return PX[sel][m], y[sel][m].astype(np.int8)


def fit_models(log):
    global RF1, RF2
    names = sorted(os.path.basename(p) for p in glob.glob(f'{TRAIN_DIR}/input/*.wav'))
    rnd = random.Random(SEED)
    rnd.shuffle(names)
    names_A = names[:N_A]
    names_B = names[N_A:N_A+N_B]
    ctx = get_context('fork')
    with ctx.Pool(4) as pool:
        outA = pool.map(_fit_feat_A, names_A, chunksize=4)
    rng = np.random.default_rng(SEED)
    Xs, ys = [], []
    for F, y in outA:
        T = F.shape[0]
        sel = rng.choice(T, size=min(T, 40), replace=False)
        Xs.append(F[sel].reshape(-1, F.shape[2]))
        ys.append(y[sel].reshape(-1))
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    del outA
    idx = rng.choice(len(y), size=min(RF1_ROWS, len(y)), replace=False)
    log(f'stage A rows {len(idx)} pos {y[idx].mean():.4f}')
    RF1 = RandomForestClassifier(n_estimators=RF1_TREES, max_depth=14, min_samples_leaf=10,
                                 max_features=0.5, n_jobs=4, random_state=SEED)
    RF1.fit(X[idx], y[idx])
    log('stage A fitted')
    with ctx.Pool(4) as pool:
        outB = pool.map(_fit_feat_B, [(n, SEED+i) for i, n in enumerate(names_B)], chunksize=4)
    Xp = np.concatenate([o[0] for o in outB])
    yp = np.concatenate([o[1] for o in outB]).astype(int)
    idx = rng.choice(len(yp), size=min(RF2_ROWS, len(yp)), replace=False)
    log(f'stage B rows {len(idx)} pos {yp[idx].mean():.4f}')
    RF2 = RandomForestClassifier(n_estimators=RF2_TREES, max_depth=14, min_samples_leaf=10,
                                 max_features=0.4, n_jobs=4, random_state=SEED)
    RF2.fit(Xp[idx], yp[idx])
    log('stage B fitted')
    sd = os.environ.get('SAVE_DIR')
    if sd:
        import pickle
        os.makedirs(sd, exist_ok=True)
        pickle.dump(RF1, open(os.path.join(sd, 'rf1.pkl'), 'wb'))
        pickle.dump(RF2, open(os.path.join(sd, 'rf2.pkl'), 'wb'))


def separate(x):
    st = STFT()
    X = st.fwd(x)
    T = X.shape[0]
    F = features(lp_norm(X))
    S = RF1.predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(T, NG)
    PX, lo, hi, valid = pair_feats(F, S)
    p = RF2.predict_proba(PX.reshape(-1, PX.shape[2]))[:, 1].reshape(T, -1)
    W = hedged_mask(p, lo, hi, valid, T)
    W = np.clip(0.5 + BETA*(W-0.5), 0.0, 1.0)
    e1 = st.inv(W*X, len(x))
    e2 = st.inv((1-W)*X, len(x))
    return e1, e2


def _process(path):
    name = os.path.basename(path)
    x = read_wav(path)
    try:
        e1, e2 = separate(x)
        out = np.stack([e1, e2]).astype('<f4')
        if out.shape != (2, len(x)) or not np.all(np.isfinite(out)):
            raise ValueError('bad output')
    except Exception:
        out = np.stack([x, x]).astype('<f4')
    return name, out


def main():
    t0 = time.time()

    def log(msg):
        print(f'[{time.time()-t0:7.1f}s] {msg}', file=sys.stderr, flush=True)
    random.seed(SEED)
    np.random.seed(SEED)
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = '/output'
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(test_dir, 'input', '*.wav')))
    log(f'test files {len(paths)}')
    try:
        fit_models(log)
        log('models fitted')
    except Exception as exc:
        log(f'fit failed, falling back to mixture copies: {exc!r}')
        global RF1, RF2
        RF1 = None
        RF2 = None
    ctx = get_context('fork')
    with ctx.Pool(4) as pool:
        for name, out in pool.imap_unordered(_process, paths, chunksize=4):
            stem = os.path.splitext(name)[0]
            out.tofile(os.path.join(out_dir, stem + '.f32'))
    log('done')


if __name__ == '__main__':
    main()
