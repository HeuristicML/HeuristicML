import os, sys, time, json
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np, cv2
from threadpoolctl import threadpool_limits
sys.path.insert(0, '/work')
from multiprocessing import Pool


def _winit():
    threadpool_limits(1)


Pool = lambda n: __import__('multiprocessing').Pool(n, initializer=_winit)
from fvlib import local_feats, fit_gmm, fv_encode

G = {}


def img_paths(d):
    names = sorted(os.listdir(os.path.join(d, 'images')))
    return [os.path.join(d, 'images', n) for n in names]


def _sample(path_seed):
    path, seed, nsamp = path_seed
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    s, c, p = local_feats(im)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(s), min(nsamp, len(s)), replace=False)
    return s[idx], c[idx]


def _encode(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    s, c, p = local_feats(im)
    z = (s - G['mu']) @ G['V']
    cz = (c - G['cmu']) / G['csd']
    X = np.concatenate([z, cz * G['cw']], 1).astype(np.float32)
    out = [fv_encode(X, G['gmm'])]
    if G.get('pyr'):
        yy = p[:, 0]
        xx = p[:, 1]
        for m in [(yy < 0.5) & (xx < 0.5), (yy < 0.5) & (xx >= 0.5), (yy >= 0.5) & (xx < 0.5), (yy >= 0.5) & (xx >= 0.5)]:
            out.append(fv_encode(X, G['gmm'], m))
    return np.concatenate(out).astype(np.float16)


def build(fit_dirs, enc_dirs, K=128, pca=64, nper=80, ncap_imgs=2500, cw=1.0, pyr=False, seed=0, log=print):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    paths = []
    for d in fit_dirs:
        ps = img_paths(d)
        paths += ps
    sel = rng.choice(len(paths), min(ncap_imgs, len(paths)), replace=False)
    jobs = [(paths[i], int(seed * 100000 + i), nper) for i in sel]
    with Pool(4) as pool:
        res = pool.map(_sample, jobs, chunksize=8)
    S = np.concatenate([r[0] for r in res]).astype(np.float32)
    C = np.concatenate([r[1] for r in res]).astype(np.float32)
    log(f'sampled {S.shape} in {time.time()-t0:.1f}s')
    G['mu'] = S.mean(0)
    cov = np.cov((S - G['mu']).T)
    ev, evec = np.linalg.eigh(cov)
    order = np.argsort(ev)[::-1][:pca]
    G['V'] = evec[:, order].astype(np.float32)
    G['cmu'] = C.mean(0)
    G['csd'] = C.std(0) + 1e-3
    G['cw'] = cw
    G['pyr'] = pyr
    Z = np.concatenate([(S - G['mu']) @ G['V'], (C - G['cmu']) / G['csd'] * cw], 1).astype(np.float32)
    log(f'pca explained {ev[order].sum()/ev.sum():.3f}; gmm data {Z.shape}')
    gmm = fit_gmm(Z, K, iters=40, seed=seed)
    G['gmm'] = gmm
    log(f'gmm fit done {time.time()-t0:.1f}s ll={gmm["ll"]:.3f}')
    outs = {}
    for d in enc_dirs:
        ps = img_paths(d)
        with Pool(4) as pool:
            fvs = pool.map(_encode, ps, chunksize=4)
        outs[d] = np.stack(fvs).astype(np.float16)
        log(f'encoded {d} {outs[d].shape} at {time.time()-t0:.1f}s')
    return outs


if __name__ == '__main__':
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    tag = sys.argv[2] if len(sys.argv) > 2 else f'K{K}'
    pyr = (len(sys.argv) > 3 and sys.argv[3] == 'pyr')
    outs = build(['/data/train/input'], ['/data/train/input', '/data/dev/input'], K=K, pyr=pyr)
    os.makedirs('/work/cache', exist_ok=True)
    for d, v in outs.items():
        name = d.strip('/').replace('/', '_')
        np.save(f'/work/cache/{name}_{tag}.npy', v)
    print('saved')
