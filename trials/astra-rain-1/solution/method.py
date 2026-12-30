"""Cross-fitted adaptive linear filters for probability and intensity."""
import numpy as np
import proj
import columns


def index(sel, master):
    k = np.searchsorted(master, sel)
    assert np.all(sel == master[k])
    return k.astype(np.int32)


class Filters:
    def __init__(self):
        self.fs = columns.collect
        self.opts = columns.all_options()
        self.proj = np.unique(np.concatenate([u for u, _ in self.opts]))
        self.map = index(self.proj, self.fs)
        self.subs = [index(sel, self.fs) for sel, _ in self.opts]
        self.rf = index(columns.rf, self.fs)
        self.out = len(self.rf) + 10*len(self.opts)

    def stats(self, x, y, njobs):
        return proj.stats(x, y, self.map, njobs)

    def solve(self, S):
        W = []
        for fs, kwargs in self.opts:
            if np.array_equal(fs, self.proj):
                A = S
            else:
                f = np.r_[index(fs, self.proj), len(self.proj)+np.arange(8)]
                A = np.take(np.take(S, f, axis=2), f, axis=3)
            W.append(proj.solve(A, **kwargs))
        return W

    def apply(self, x, W, y=None, workers=4):
        if y is None:
            y = np.empty((len(x), self.out), np.uint8)
        b = len(self.rf)
        for i in range(0, len(x), 550000):
            u, r = x[i:i+550000], y[i:i+550000]
            r[:, :b] = proj.select_cols(u, self.rf)
            for j, (fs, w) in enumerate(zip(self.subs, W)):
                z = proj.apply(u, fs, w, workers)
                v = r[:, b+10*j:b+10*j+10]
                v[:, :6] = z[:, :6]*255 + .5
                v[:, 6] = np.clip(z[:, 6]+.5, 0, 255)
                # Change relative to smoothed motion extrapolation
                v[:, 7] = np.clip((z[:, 6]-u[:, 1])*2+128, 0, 255)
                # Ordinal summaries at high and low thresholds
                v[:, 8] = np.clip(z[:, 2:6].sum(axis=1)*63.75+.5, 0, 255)
                v[:, 9] = np.clip(z[:, :3].sum(axis=1)*85+.5, 0, 255)
        return y
