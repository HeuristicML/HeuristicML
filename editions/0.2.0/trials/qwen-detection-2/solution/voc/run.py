import os, sys, time, glob, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLASSES, NC, load_ann, list_images
from model import RidgeBank, standardize_fit, fit_bbox
import pipeline as P

def log(*a):
    print('[%7.1f]' % (time.time() - T0), *a, flush=True)

T0 = time.time()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default=os.environ.get('TEST_DIR', '/data/test'))
    ap.add_argument('--out', default='/output')
    ap.add_argument('--train', default=os.environ.get('TRAIN_DIRS', '/data/train /data/dev'))
    ap.add_argument('--limit-train', type=int, default=0)
    ap.add_argument('--limit-test', type=int, default=0)
    ap.add_argument('--alpha', type=float, default=None)
    ap.add_argument('--bow', type=int, default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cfg', default=None)
    ap.add_argument('--save', default=None)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--alphas', default='0.1,0.3,1,3,10')
    ap.add_argument('--reuse-train', action='store_true')
    args = ap.parse_args()
    cfg = dict(P.CFG)
    if args.cfg:
        cfg.update(json.loads(args.cfg))
    if args.alpha is not None: cfg['alpha'] = args.alpha
    if args.bow is not None: cfg['bow_k'] = args.bow
    P.CFG = cfg
    train_dirs = args.train.split()
    ann = {}
    paths = []
    for d in train_dirs:
        a = load_ann(os.path.join(d, 'Annotations'))
        ann.update(a)
        ps = [p for p in list_images(os.path.join(d, 'input')) if os.path.splitext(os.path.basename(p))[0] in a]
        paths.extend(ps)
    rng = np.random.RandomState(7)
    rng.shuffle(paths)
    if args.limit_train: paths = paths[:args.limit_train]
    test_paths = list_images(args.test)
    if args.limit_test: test_paths = test_paths[:args.limit_test]
    log('train images', len(paths), 'test images', len(test_paths), 'dim cfg', cfg['bow_k'])
    os.makedirs(args.out, exist_ok=True)

    def chunks(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i:i + n]

    centers = None
    if cfg['bow_k'] > 0:
        t = time.time()
        import cv2
        from features import Featurizer
        F = Featurizer(sift_step=cfg['sift_step'], sift_sizes=cfg['sift_sizes'])
        des = []
        for p in paths[:100]:
            img = cv2.imread(p)
            d, _ = F.dense_sift(img)
            if len(d) > 500:
                d = d[np.random.RandomState(0).choice(len(d), 500, replace=False)]
            des.append(d)
        D = np.concatenate(des, 0)
        D = D / (np.sqrt((D * D).sum(1, keepdims=True)) + 1e-6)
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=cfg['bow_k'], n_init=3, max_iter=60, random_state=0).fit(D)
        centers = km.cluster_centers_.astype(np.float32)
        centers /= (np.sqrt((centers * centers).sum(1, keepdims=True)) + 1e-6)
        log('vocab done', D.shape, '%.1fs' % (time.time() - t))

    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    ctx = mp.get_context('fork')
    ex = ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
                             initializer=P.init_worker, initargs=(cfg, ann, centers))

    Xall = []; Yall = []; Tall = []; Mall = []
    model = None
    reuse = args.reuse_train and args.cache and os.path.exists(os.path.join(args.cache, 'trainX.npy'))
    nw = 0 if reuse else 3
    bounds = np.linspace(0, len(paths), nw + 1).astype(int)
    if nw > 1: bounds[1] = max(bounds[1], min(400, len(paths)))
    for w in range(nw):
        sub = paths[bounds[w]:bounds[w + 1]]
        if not sub: continue
        t = time.time(); nx = 0
        for (X, Y, T, M) in ex.map(P.train_chunk, [(c, model) for c in chunks(sub, 24)], chunksize=1):
            if len(X):
                Xall.append(X); Yall.append(Y); Tall.append(T); Mall.append(M); nx += len(X)
        Xc = np.concatenate(Xall, 0); Yc = np.concatenate(Yall, 0)
        log('wave', w, 'imgs', len(sub), 'rows', len(Xc), '+%d' % nx, '%.1fs' % (time.time() - t))
        if w == 0:
            idx = rng.choice(len(Xc), min(20000, len(Xc)), replace=False)
            mu, sd = standardize_fit(Xc[idx])
        fitn = min(len(Xc), 130000)
        idx = rng.choice(len(Xc), fitn, replace=False) if fitn < len(Xc) else np.arange(len(Xc))
        rb = RidgeBank(alphas=(cfg['alpha'],))
        Ws = rb.fit(Xc[idx], Yc[idx], mu, sd)
        model = dict(W=Ws[cfg['alpha']], mu=mu, sd=sd)
        log('fit wave', w, 'npos', rb.stats[0].astype(int).tolist())
    if reuse:
        X = np.load(os.path.join(args.cache, 'trainX.npy'))
        Y = np.load(os.path.join(args.cache, 'trainY.npy'))
        T = np.load(os.path.join(args.cache, 'trainT.npy'))
        M = np.load(os.path.join(args.cache, 'trainM.npy'))
        mu, sd = np.load(os.path.join(args.cache, 'std.npy'))
        log('reused train cache', X.shape)
    else:
        X = np.concatenate(Xall, 0); Y = np.concatenate(Yall, 0)
        T = np.concatenate(Tall, 0); M = np.concatenate(Mall, 0)
    del Xall, Yall, Tall, Mall
    log('final rows', X.shape)
    alphas = [float(a) for a in args.alphas.split(',')]
    if cfg['alpha'] not in alphas: alphas.append(cfg['alpha'])
    rb = RidgeBank(alphas=tuple(alphas))
    Ws = rb.fit(X, Y, mu, sd)
    W = Ws[cfg['alpha']]
    if args.cache and not reuse:
        os.makedirs(args.cache, exist_ok=True)
        np.save(os.path.join(args.cache, 'trainX.npy'), X)
        np.save(os.path.join(args.cache, 'trainY.npy'), Y)
        np.save(os.path.join(args.cache, 'trainT.npy'), T)
        np.save(os.path.join(args.cache, 'trainM.npy'), M)
        np.save(os.path.join(args.cache, 'std.npy'), np.stack([mu, sd]))
        json.dump(dict(alphas=alphas, cfg=cfg), open(os.path.join(args.cache, 'meta.json'), 'w'))
        log('train cache saved')
    # bounding-box regression on positive rows
    posrow = M & (Y > 0).any(1)
    log('bbox rows', int(posrow.sum()))
    WB = None
    if cfg['use_bbox'] and posrow.sum() > 500:
        WB = fit_bbox(X[posrow], T[posrow], mu, sd, alpha=cfg['bbox_alpha'])
    fs = None
    if cfg.get('forest_trees', 0) > 0:
        from forest import build_pool, fit_forests
        t = time.time()
        Xp, Yp = build_pool(X, Y, W, mu, sd, n_neg=cfg['pool_neg'], hard_frac=cfg['hard_frac'])
        log('forest pool', Xp.shape, 'pos/class', (Yp > 0).sum(0).astype(int).tolist())
        fs = fit_forests(Xp, Yp, n_trees=cfg['forest_trees'], max_feat=cfg['forest_maxfeat'],
                         leaf=cfg['forest_leaf'], workers=args.workers)
        log('forests fitted %.1fs' % (time.time() - t))
        del Xp, Yp
    del X, T, M
    P._G['forests'] = fs
    ex.shutdown()
    ex = ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
                             initializer=P.init_worker, initargs=(cfg, ann, centers))
    elapsed = time.time() - T0
    if elapsed > 2300:
        cfg['topK'] = min(cfg['topK'], 100)
        log('time guard: topK ->', cfg['topK'])
    if elapsed > 2900:
        cfg['topK'] = min(cfg['topK'], 40)
        cfg['topk'] = 40
        log('time guard tight: topK ->', cfg['topK'])
    tcache = None
    if args.cache:
        tcache = os.path.join(args.cache, 'test')
        os.makedirs(tcache, exist_ok=True)
    model = dict(W=W, mu=mu, sd=sd, WB=WB, Ws=[Ws[a] for a in alphas], cache=tcache)
    if args.save:
        np.savez(args.save, W=W, mu=mu, sd=sd)
    # prediction
    files = [open(os.path.join(args.out, 'comp3_det_test_%s.txt' % c), 'w') for c in CLASSES]
    t = time.time(); ndet = 0
    for rows in ex.map(P.test_chunk, [(c, model) for c in chunks(test_paths, 16)], chunksize=1):
        buf = [[] for _ in range(NC)]
        for (key, c, s, x1, y1, x2, y2) in rows:
            a1, b1, a2, b2 = x1 + 1.0, y1 + 1.0, x2, y2
            if not (a2 >= a1 and b2 >= b1):
                continue
            if not all(np.isfinite(v) for v in (s, a1, b1, a2, b2)):
                continue
            buf[c].append('%s %.6f %.2f %.2f %.2f %.2f\n' % (key, s, a1, b1, a2, b2))
        for c in range(NC):
            if buf[c]: files[c].writelines(buf[c]); ndet += len(buf[c])
    for f in files: f.close()
    ex.shutdown()
    log('test done', ndet, 'detections %.1fs' % (time.time() - t))

def _collect_sift(args):
    import cv2
    from features import Featurizer
    (p,) = args
    img = cv2.imread(p)
    F = P._G['F']
    d, pos = F.dense_sift(img)
    if len(d) > 400:
        d = d[np.random.RandomState(0).choice(len(d), 400, replace=False)]
    return (d,)

def _setvocab(centers):
    P.set_vocab(centers, None)
    return True

if __name__ == '__main__':
    main()
