"""SEVIR VIL forecasting: motion, growth and exceedance probabilities.

Run with bash run.sh (sets up the single-threaded numerical libraries and
compiles the C++ functions). The thread pool here works on independent
windows, trees, or sets of linear regression problems.

Training:
- Find overlapping sequences in the labeled data by frame equality, for
  window augmentation and grouped cross-fitting.
- Learn a lead-dependent vector predictor for displacement velocity.
- Generate pixel training data by advection plus context descriptors.
- Fit a varying-coefficient linear model, a forest, and use the first
  model's out-of-fold predictions among the predictors in the second.

Forecast:
- Predict the propagation of different parts of the weather system.
- Obtain probability fields for threshold exceedances.
- Make decisions for the pooled CSI objective; within allowed intervals
  approximate the conditional mean intensity.
"""
import os
import time
import glob
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from radar import Event, gb, thr, pack, training_data
from matching import measurements, remap, blur, grid
from propagation import fitvel, solve
from regression import Local, Fast
from trees import forest, compact, predict

WORKERS = 4
NF = 5


def files(base):
    return sorted(glob.glob(os.path.join(base, 'input', '*.npy')))


def read(spec):
    a, b = spec
    x = np.load(a)
    y = np.load(a.replace('/input/', '/target/'))
    if b is None:
        return x, y
    # Extra midpoint of a continuous, overlapping pair of training sequences
    after = np.load(b.replace('/input/', '/target/'))
    series = np.concatenate([x[6:], y, after[:6]])
    return series[:13], series[13:]


def windows(train, more=True):
    """Use only the labeled sequences here; equality checked after hashing."""
    history = {}
    tail = []
    for i, f in enumerate(train):
        x, y = read((f, None))
        history[hash(x.tobytes())] = i
        tail.append(hash(np.concatenate([x[-1:], y]).tobytes()))
    group = np.arange(len(train))
    records = [(f, None) for f in train]
    ix = list(group)
    for j, h in enumerate(tail):
        if h in history:
            i = history[h]
            if i == j:
                continue
            x, y = read((train[j], None))
            z = np.concatenate([x[-1:], y])
            if np.array_equal(z, np.load(train[i])):
                group[group == group[i]] = group[j]
                if more:
                    records.append((train[j], train[i]))
                    ix.append(j)
    rng = np.random.default_rng(331720)
    keys = np.unique(group)
    rng.shuffle(keys)
    fld = np.zeros(len(group), 'i')
    fld[keys] = np.arange(len(keys)) % NF
    return records, fld[group[ix]]


def motion(spec):
    x, y = read(spec)
    ff = measurements(x)
    a, _ = fitvel(x, y, ff[:6], ff[6:], power=1.36, smag=.165, penalty=.006)
    return ff, a


def design(records, fold, rate=.8):
    start = time.time()
    cov = [0.] * NF
    features = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for j, (ff, stats) in enumerate(pool.map(motion, records)):
            features.append(ff)
            cov[fold[j]] += stats
            if (j+1) % 100 == 0:
                print(f'{j+1} / {len(records)} flow samples in {time.time()-start:.1f}s')
    # Leave-fold-out estimates of the motion model for the training features
    total = sum(cov)
    coef = solve(total)
    betas = [solve(total-v) for v in cov]
    print(f'learned motion model, {time.time()-start:.1f}s')

    def train_case(j):
        x, y = read(records[j])
        ff = features[j]
        features[j] = None
        return training_data(x, y, ff, betas[fold[j]], 261713+j, rate=rate)

    batches = []
    ntotal = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for i in range(NF):
            a, b, names = zip(*pool.map(train_case, np.flatnonzero(fold == i)))
            ids = np.repeat(np.arange(len(a), dtype='i'), [len(z) for z in b])
            ntotal += len(ids)
            batches.append((np.vstack(a), np.concatenate(b), ids))
            del a, b
            print(f'fold {i+1}/{NF} features in {time.time()-start:.1f}s ({ntotal} samples)')
    return batches, names[0], coef


def rfcols(names):
    # Compact feature set for the forest
    keys = '''t boundary last mean0 mean1 mean2 mean3 var1 var2 top1 top2 old10 old11
        grow10 grow20 grow21 m0 m1 m3 m4 alt n6 n15 n35 n70 sd6 sd15 sd35 peak6 peak15 peak35
        h0_3d h0_10d h1_10d h1_26d h2_26d h1_26abs h0_10abs h1_26m h0_10peak h2_10peak
        v_speed v_conf1 v_conf0 v_de v_strain v_g3cross v_g3along v_g6cross v_g6along v_g3bulk
        T3_life T10_life K12_rate1 K12_rate2 K28_rate2 K28_dyn Rvar0 Rmotion3 Rmotion0 R55_growth
        Rpk12_lo delta0 delta4 G1 G2 G3 G4 Gdv Gunc Gwide Uq0 Uq1 Uv0 Usm Umix Uwide En1 En2 Uw0
        L205_grow L205_prior L205_cur L155_prior L155_rate L155_long'''.split()
    return np.array([i for i, k in enumerate(names) if k in keys or k[0] in 'xlzyDH'])


def augment(X, b, cols):
    c = len(cols)
    Z = np.empty((len(X), c+7), np.uint8)
    Z[:, :c] = np.take(X, cols, axis=1)
    Z[:, c:] = np.rint(b*255.).clip(0., 255.)
    return Z


def estimate(batches, names, coef, ntrees=112):
    """Learn local ridge and use its out-of-fold forecasts in the forest."""
    start = time.time()
    lm = Local(names)
    matrices = [lm.stats(X, y, g, threads=WORKERS) for X, y, g in batches]
    print(f'local design statistics {time.time()-start:.1f}s')
    total = sum(matrices)
    cols = rfcols(names)
    xx, yy = [], []
    for j in range(NF):
        X, y, g = batches[j]
        batches[j] = None
        lm.fit(total-matrices[j])
        matrices[j] = None

        def part(z):
            return augment(z, lm.predict(z), cols)

        with ThreadPoolExecutor(WORKERS) as pool:
            xx.extend(pool.map(part, np.array_split(X, 1+len(X)//32000)))
        yy.append(y)
        del X, y
    lm.fit(total)
    model = Fast(lm)
    del total
    print(f'ridge fit and cross-fit {time.time()-start:.1f}s')
    X = np.vstack(xx)
    y = np.concatenate(yy)
    del xx, yy
    fm, _ = forest(X, y, trees=ntrees, nrows=570000, depth=17, leaf=71, mtry=36, seed=37588)
    return compact(fm), model, cols, coef


# Approximate decision theory for the pooled metric: at CSI c, adding one
# forecast positive is favorable when p > c (1-p), not when p > .5. The
# cutoffs are based on this rule and empirical calibration. In particular,
# use slightly higher cutoffs at short lead where there is bias near them.
IMPORTANCE = np.array([.26, .46, .48, .37, .34, .34, .42], np.float32)
BASECUT = np.array([.432, .409, .315, .24, .209, .145], np.float32)


def cutoff(t):
    return BASECUT + np.array([.002, .006, .032, .042, .033, .018], np.float32)*np.exp(-.64*(t-1))


def probabilities(X, t, rf, local, cols, early=20):
    b = local.predict(X, t)
    U = augment(X, b, cols)
    ns, ls, offsets = rf
    n = len(offsets)-1
    # Spend more of the tree budget on difficult decisions
    if n <= early:
        a = predict(rf, U)[:, :7]
    else:
        a = predict((ns, ls, offsets[:early+1]), U)[:, :7]
        p = a+IMPORTANCE*(b-a)
        use = (np.abs(p[:, :6] - cutoff(t)) < .104).any(1) | (p[:, 6] > .47)
        if np.any(use):
            more = predict((ns, ls, offsets[early:]), U[use])[:, :7]
            a[use] += (more-a[use])*((n-early)/n)
    return a + IMPORTANCE*(b-a)


def decode(p, cut):
    # Highest accepted exceedance; approximate the conditional mean
    # within the constraint given by this intensity bin.
    levels = np.array([0, *thr.tolist(), 256])
    k = np.zeros(p.shape[:-1], np.int32)
    for j, h in enumerate(cut):
        k[p[..., j] >= h] = j+1
    return np.clip(np.rint(p[..., 6]*255.), levels[k], levels[k+1]-1).astype(np.uint8)


def postprocess(frames, velocities):
    # Light probability smoothing in space and in a moving frame
    # (average neighbors along trajectories to reduce sampling noise).
    p = [blur(z, .48+.21*i) for i, z in enumerate(frames)]
    for i, delta in enumerate(velocities):
        w = min(.43, i*.125)
        q = p[i]
        if w > 0:
            nearby = [remap(p[i+j], grid()+j*delta) for j in (-2, -1, 1, 2)
                      if 0 <= i+j < len(p)]
            q = q + w*(sum(nearby)/len(nearby) - q)
        yield decode(q, cutoff(i+1))


def forecast(x, model):
    rf, local, cols, coef = model
    ctx = Event(x, measurements(x), coef)
    frames, velocities = [], []
    for t in range(1, 13):
        ctx.warp(t)
        velocities.append((grid()-ctx.src)/t)
        # Omit pixels of very low advected VIL from the expensive estimators
        z = .55*ctx.med + .45*remap(gb(ctx.f, 2*ctx.s), ctx.src)
        ids = np.flatnonzero(z >= 6.5)
        p = np.zeros((384*384, 7), np.float32)
        p[:, 6] = (np.clip(z+.2*t, 0, 15)/255.).ravel()
        if len(ids) > 0:
            X, _ = pack(ctx.sample(ids))
            p[ids] = probabilities(X, t, rf, local, cols)
        frames.append(p.reshape(384, 384, 7))
    return np.stack(list(postprocess(frames, velocities)))


def main():
    start = time.time()
    # Both labeled sets are used for the final fit
    fs = files('/data/train') + files('/data/dev')
    model = estimate(*design(*windows(fs)))
    print('total fit time', time.time()-start)
    test = files(os.environ.get('TEST_DIR', '/data/test'))

    def work(f):
        y = forecast(np.load(f), model)
        np.save(os.path.join('/output', os.path.basename(f)), y)

    with ThreadPoolExecutor(WORKERS) as pool:
        for j, _ in enumerate(pool.map(work, test)):
            if j % 16 == 0:
                print(f'{j+1}/{len(test)} complete, {time.time()-start:.1f}s')
    print(f'completed all in {time.time()-start:.1f}s')


if __name__ == '__main__':
    main()
