"""Bidirectional image-caption retrieval with classical descriptors and kernel ridge regression.

Pipeline (no neural networks, no gradient descent):
  1. global image descriptors (Gabor/GIST, colour moments+histograms, tiny image, HOG)
  2. per-block RBF kernels, summed
  3. centred kernel ridge regression (single Cholesky solve) from images to the mean
     TF-IDF vector of their five captions
  4. score matrix = predicted text vector . caption TF-IDF, hubness-corrected
"""
import os, sys, glob, json, time
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import feats, feats2, feats3
from text import Vectorizer
from scipy import sparse as sp

BLOCKS = (('gist', 0, 2048, False), ('color', 2048, 7696, True), ('tiny', 7696, 10768, False),
          ('hog', 10768, 18836, True))
EXTRA_BLOCKS = (('color8', 0, 10240, True),)
LBP_BLOCKS = (('lbp', 0, 3776, True),)
KERNEL_WEIGHTS = {'gist': 2.0, 'color': 2.0, 'tiny': 0.25, 'hog': 0.5, 'color8': 2.0, 'lbp': 1.0}
LAM = 3e-4
HUB_K = 100
SINK_TAU = 0.4


def load_split(split):
    d = '/data/%s/input' % split
    paths = sorted(glob.glob(d + '/images/*.png'))
    caps = json.load(open(d + '/captions.json'))
    owners = None
    if os.path.exists('/data/%s/owners.json' % split):
        owners = np.array(json.load(open('/data/%s/owners.json' % split)))
    return paths, caps, owners


def prep(X, name, a, b, sqrt=False):
    Z = X[:, a:b].astype(np.float32).copy()
    if sqrt:
        Z = np.sqrt(np.maximum(Z, 0))
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    n[n == 0] = 1
    return Z / n


def rbf_kernel(Za, Zb, gamma):
    return np.exp(-gamma * np.maximum(2.0 - 2.0 * (Za @ Zb.T), 0)).astype(np.float32)


def block_prep(X, blocks):
    return [(name, prep(X, name, a, b, sq)) for name, a, b, sq in blocks]


def sinkhorn_log(F, iters=60):
    """Entropic optimal-transport scaling in the log domain: rows sum to 5, columns to 1
    (matrix scaling / Bregman projections, fixed parameters, no gradients)."""
    from scipy.special import logsumexp
    u = np.zeros(F.shape[0])
    v = np.zeros(F.shape[1])
    for _ in range(iters):
        u = np.log(5.0) - logsumexp(F + v[None, :], axis=1)
        v = -logsumexp(F + u[:, None], axis=0)
    return F + u[:, None] + v[None, :]


def final_scores(S):
    H = S - hub(S, HUB_K, 0)[None, :]
    L = sinkhorn_log(S / (SINK_TAU * S.std()), 60)
    F = (H - H.mean()) / (H.std() + 1e-12) + (L - L.mean()) / (L.std() + 1e-12)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def hub(F, k, axis):
    P = np.sort(F, axis=axis)
    return P[-k:].mean(axis=axis) if axis == 0 else P[:, -k:].mean(axis=1)


def main():
    t0 = time.time()
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = os.environ.get('OUT_DIR', '/output')
    is_dev = os.path.abspath(test_dir).rstrip('/').endswith(os.path.join('dev', 'input'))
    fit_splits = ['train'] if is_dev else ['train', 'dev']
    paths, caps, owners = [], [], []
    off = 0
    for s in fit_splits:
        p, c, o = load_split(s)
        paths += p
        caps += c
        if o is not None:
            owners.append(o + off)
        off += len(p)
    owners = np.concatenate(owners)
    n_fit = len(paths)
    t_paths = sorted(glob.glob(test_dir + '/images/*.png'))
    t_caps = json.load(open(test_dir + '/captions.json'))
    print('fit images %d captions %d | test images %d captions %d' % (n_fit, len(caps), len(t_paths), len(t_caps)), flush=True)

    cache = os.environ.get('FEAT_CACHE', '')
    def features(ps, tag):
        names = (tag + '_basic.npy', tag + '_extra.npy', tag + '_lbp.npy')
        if cache and all(os.path.exists(os.path.join(cache, n_)) for n_ in names):
            return [np.load(os.path.join(cache, n_)) for n_ in names]
        out = [feats.extract(ps), feats2.extract2(ps), feats3.extract_lbp(ps)]
        if cache:
            os.makedirs(cache, exist_ok=True)
            for n_, a_ in zip(names, out):
                np.save(os.path.join(cache, n_), a_)
        return out
    X, X2, X3 = features(paths, 'fit')
    Xt, Xt2, Xt3 = features(t_paths, 'test')
    print('features %.1fs' % (time.time() - t0), flush=True)

    vec = Vectorizer(min_df=2, use_bigrams=True, stem=True).fit(caps + t_caps)
    Ttr = vec.transform(caps)
    Tte = vec.transform(t_caps)
    O = sp.csr_matrix((np.ones(len(owners), np.float32), (owners, np.arange(len(owners)))), shape=(n_fit, len(owners)))
    Y = np.asarray((O @ Ttr).todense(), dtype=np.float32) / 5.0
    M = Y @ Tte.toarray().T
    del Y

    K = None
    Kt = None
    for (name, Za), (_, Zb) in zip(block_prep(X, BLOCKS) + block_prep(X2, EXTRA_BLOCKS) + block_prep(X3, LBP_BLOCKS),
                                   block_prep(Xt, BLOCKS) + block_prep(Xt2, EXTRA_BLOCKS) + block_prep(Xt3, LBP_BLOCKS)):
        d2 = 2 - 2 * (Za @ Za.T)
        g = 1.0 / np.median(d2[:1500, :1500])
        w = KERNEL_WEIGHTS[name]
        Kb = np.exp(-g * np.maximum(d2, 0)).astype(np.float32)
        K = w * Kb if K is None else K + w * Kb
        Kb = rbf_kernel(Zb, Za, g)
        Kt = w * Kb if Kt is None else Kt + w * Kb
        del d2, Kb, Za, Zb
    del X, X2, X3, Xt, Xt2, Xt3
    print('kernels %.1fs' % (time.time() - t0), flush=True)

    rm = K.mean(1, keepdims=True)
    gm = K.mean()
    K = K - rm - rm.T + gm
    Kt = Kt - Kt.mean(1, keepdims=True) - rm.T + gm
    L = np.linalg.cholesky(K.astype(np.float64) + LAM * n_fit * np.eye(n_fit))
    Zs = np.linalg.solve(L, M.astype(np.float64))
    S = (Kt @ np.linalg.solve(L.T, Zs)).astype(np.float32)
    print('solve %.1fs' % (time.time() - t0), flush=True)

    S = final_scores(S)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'scores.npy'), S)
    print('done %.1fs shape %s' % (time.time() - t0, S.shape), flush=True)


if __name__ == '__main__':
    main()
