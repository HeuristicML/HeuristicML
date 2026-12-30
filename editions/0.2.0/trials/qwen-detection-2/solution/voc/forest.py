"""Per-class impurity-based randomised tree ensembles (ExtraTrees). No gradient steps."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

def build_pool(X, Y, W, mu, sd, n_neg=60000, hard_frac=0.4, seed=3):
    rng = np.random.RandomState(seed)
    pos = np.nonzero((Y > 0).any(1))[0]
    neg = np.nonzero((Y < 0).all(1))[0]
    if len(neg) > n_neg:
        nh = min(int(n_neg * hard_frac), len(neg) - 1)
        best = np.empty(len(neg), np.float32)
        for i in range(0, len(neg), 20000):
            idx = neg[i:i + 20000]
            Xs = (X[idx] - mu) / sd
            S = np.concatenate([Xs, np.ones((len(idx), 1), np.float32)], 1) @ W
            best[i:i + len(idx)] = S.max(1)
        hard = np.argpartition(-best, nh)[:nh]
        rest = rng.choice(neg, n_neg - nh, replace=False)
        neg = np.concatenate([neg[hard], rest])
    keep = np.concatenate([pos, neg])
    return X[keep].astype(np.float32), Y[keep]

def fit_forests(Xp, Yp, n_trees=30, max_feat=0.15, leaf=5, workers=4, seed=0):
    fs = []
    for c in range(Yp.shape[1]):
        m = Yp[:, c] != 0
        y = (Yp[m, c] > 0).astype(np.int8)
        et = ExtraTreesClassifier(n_estimators=n_trees, max_features=max_feat,
                                  min_samples_leaf=leaf, n_jobs=workers, random_state=seed + c,
                                  bootstrap=False)
        et.fit(Xp[m], y)
        fs.append(et)
    return fs

def score_batch(fs, Xb, idx_by_class):
    """idx_by_class: list of row-index arrays into Xb. returns list of score arrays."""
    out = []
    for c, idx in enumerate(idx_by_class):
        if len(idx) == 0:
            out.append(np.zeros(0, np.float32)); continue
        p = fs[c].predict_proba(Xb[idx])
        out.append(p[:, 1].astype(np.float32) if p.shape[1] > 1 else np.zeros(len(idx), np.float32))
    return out
