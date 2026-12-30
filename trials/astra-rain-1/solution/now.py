"""Multi-scale storm-motion, local-projection and forest nowcaster."""
from concurrent.futures import ThreadPoolExecutor
import os
import resource
import time

import cv2
import numpy as np

import calibration
import columns
import data3
from method import Filters
from trees import Forest
import windows

cv2.setNumThreads(1)
start = time.monotonic()
# Intermediate training windows are formed from exactly overlapping train pairs.
OFFSETS = (2, 4, 6, 8, 10)
# Finest output meshes for near-term predictions; interpolate probabilities,
# not already-thresholded reflectivities, at intermediate locations.
SIZES = np.array([384, 321, 241, 193, 161, 145, 129, 129, 113, 113, 97, 97], np.int32)
# Final fitting uses the additional labeled events. Set to False to run
# the development comparison with held-out dev labels. This is not
# conditional on any properties of the batch being predicted.
USE_DEV = True


def log(*a):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print('[%ds, peak %.1fGiB]' % (time.monotonic() - start, peak), *a, flush=True)


def training_data(nfolds=5):
    groups = windows.groups(windows.files('/data/train'), OFFSETS)
    rng = np.random.default_rng(82139)
    rng.shuffle(groups)
    more = windows.files('/data/dev') if USE_DEV else []
    rng.shuffle(more)
    sel = columns.collect
    cap = 16500000
    raw = np.empty((cap, len(sel)), np.uint8)
    labels = np.empty(cap, np.uint8)
    n, seed = 0, 12257
    offsets = [0]
    with ThreadPoolExecutor(4) as pool:
        for j in range(nfolds):
            recs = sum(groups[j::nfolds], [])
            ntrain = len(recs)
            # Only one window is supplied for each dev storm.
            recs.extend((f, None, 0) for f in more[j::nfolds])

            def work(i):
                if i < ntrain:
                    return data3.sample(recs[i], seed+i, .25, sel)
                return data3.sample(recs[i], 96850 + 2000*j + i, .58, sel)

            for xx, yy in pool.map(work, range(len(recs))):
                m = min(cap-n, len(xx))
                raw[n:n+m] = xx[:m]
                labels[n:n+m] = yy[:m]
                n += m
            seed += ntrain
            offsets.append(n)
            log('motion and sampling', j+1, n)
    return raw[:n], labels[:n], offsets


def filter_fit(filt, raw, y, offsets):
    # Generate supervised summaries for each group using just the other groups.
    folds = [slice(a, b) for a, b in zip(offsets, offsets[1:])]
    stats = [filt.stats(raw[g], y[g], njobs=3) for g in folds]
    log('got cross-products')
    total = sum(stats)
    W = filt.solve(total)
    X = np.empty((len(y), filt.out), np.uint8)
    for j, g in enumerate(folds):
        other = filt.solve(total-stats[j])
        stats[j] = None
        filt.apply(raw[g], other, X[g])
    return W, X


def train():
    x, y, offsets = training_data()
    filt = Filters()
    W, X = filter_fit(filt, x, y, offsets)
    del x
    log('tree induction', X.shape)
    f = Forest(X, y)
    log('fit complete')
    return filt, W, f


def forecast(x, model):
    filt, W, forest = model
    raw = data3.test_grid(x, SIZES, filt.fs)
    X = filt.apply(raw, W, workers=1)
    p = forest.predict(X)
    cut = calibration.cut(p, SIZES, x)
    return data3.render(calibration.smooth(p, SIZES), SIZES, cut)


def generate(model, files):
    log('predicting', len(files))

    def process(f):
        x = np.ascontiguousarray(np.load(f))
        pred = forecast(x, model)
        np.save(os.path.join('/output', os.path.basename(f)), pred)

    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(process, files)):
            if (i+1) % 16 == 0:
                log('forecasted', i+1)
    log('done')


if __name__ == '__main__':
    model = train()
    generate(model, windows.files(os.getenv('TEST_DIR', '/data/test')))
    model[2].release()
