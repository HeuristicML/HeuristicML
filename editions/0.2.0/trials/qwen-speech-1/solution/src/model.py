import numpy as np, time, pickle, sys
from sklearn.ensemble import ExtraTreesRegressor


def fit(X, y, nt=40, leaf=20, mf=0.7, depth=None, seed=0):
    m = ExtraTreesRegressor(n_estimators=nt, min_samples_leaf=leaf, max_features=mf,
                            max_depth=depth, n_jobs=4, random_state=seed, bootstrap=False)
    t0 = time.time(); m.fit(X, y)
    print('fit %d trees leaf %d: %.1fs' % (nt, leaf, time.time() - t0), flush=True)
    return m
