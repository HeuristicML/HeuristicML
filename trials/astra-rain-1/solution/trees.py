"""Bootstrap ensembles of joint exceedance classifiers."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct

import numpy as np

lib = ct.CDLL('./forest.so')
lib.grow.restype = None
lib.infer.restype = None
lib.freeTree.restype = None


def point(a):
    return ct.c_void_p(a.ctypes.data)


class Forest:
    def __init__(self, x, y, seed=13933, nt=172, takes=760000):
        # Bootstrap voxels. All splits are impurity splits, no boosting.
        assert x.flags.c_contiguous and y.flags.c_contiguous
        assert x.dtype == y.dtype == np.uint8 and len(y) == len(x)
        self.trees = np.zeros(nt, np.uintp)
        self.f = x.shape[1]
        weights = np.array([1, 1, 2, 3, 5, 11], np.float32)
        features = np.arange(self.f, dtype=np.int32)
        importance = np.zeros((nt, self.f), np.float32)

        def grow(i):
            rng = np.random.default_rng(seed + i)
            samples = rng.integers(len(y), size=takes, dtype=np.int32)
            # Diversify by changing predictor subset size, node-wise
            # normalization of impurity, and cut point randomization.
            mtry = (20, 23, 26, 20, 25)[i % 5]
            rule = (0, 0, 8, -1, 0)[i % 5]
            lib.grow(point(self.trees[i:]), point(x), point(y), self.f,
                     point(samples), len(samples), seed+i, mtry, 56, 20,
                     rule, 50, ct.c_float(8.), point(weights), point(features),
                     len(features), point(importance[i]))

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(grow, range(nt)))

    def release(self):
        for t in self.trees:
            if t:
                lib.freeTree(ct.c_void_p(int(t)))
        self.trees.fill(0)

    def predict(self, x):
        assert x.flags.c_contiguous and x.dtype == np.uint8 and x.shape[1] == self.f
        pred = np.empty((len(x), 8), np.float32)
        lib.infer(point(self.trees), len(self.trees), point(x), len(x), self.f, point(pred))
        return pred
