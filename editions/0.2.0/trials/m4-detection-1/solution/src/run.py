import argparse, os, sys, time, tempfile, shutil, glob, json
import numpy as np
from multiprocessing import get_context
from threadpoolctl import threadpool_limits
import detector as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', nargs='*', default=['/data/train', '/data/dev'])
    ap.add_argument('--test', default='/data/test')
    ap.add_argument('--out', default='/output')
    ap.add_argument('--classes', default='')
    ap.add_argument('--max-train', type=int, default=0)
    ap.add_argument('--max-test', type=int, default=0)
    ap.add_argument('--cfg', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--dev-ann', default='')
    ap.add_argument('--noctx', action='store_true')
    args = ap.parse_args()
    cfg = dict(D.CFG)
    for kv in filter(None, args.cfg.split(',')):
        k, v = kv.split('=')
        cfg[k] = type(D.CFG[k])(v) if k in D.CFG else float(v)
    if args.noctx:
        cfg['ctx'] = 0
    t0 = time.time()
    ann = {}
    paths = {}
    for r in args.train:
        a = D.load_split(r)
        for iid in a:
            ann[iid] = a[iid]
            paths[iid] = D.image_path(r, iid)
    ids = sorted(ann)
    if args.max_train:
        ids = ids[:args.max_train]
    classes = set(int(c) for c in args.classes.split(',')) if args.classes else None
    comps, assign = D.make_components(ann, cfg, classes)
    assign = {i: assign[i] for i in ids}
    D.init_weights(comps)
    rng = np.random.default_rng(0)
    has = {}
    for iid in ids:
        for o in ann[iid]:
            has.setdefault(o[0], set()).add(iid)
    bgset = {}
    for c in range(D.NC):
        others = [i for i in ids if i not in has.get(c, set())]
        bgset[c] = set(has.get(c, set())) | set(rng.permutation(others)[:int(cfg['bgfrac'] * len(others))])
    tmp = tempfile.mkdtemp(prefix='vocstore_', dir='/work' if os.access('/work', os.W_OK) else None)
    caps = np.zeros((len(comps), 2), np.int64)
    for ci, cp in enumerate(comps):
        caps[ci, 0] = 2 * cfg['jitter'] * cp['npos']
        caps[ci, 1] = cfg['nrand'] * len(bgset[cp['cls']])
    store = D.open_store(comps, caps, tmp)
    D.G.update(cfg=cfg, comps=comps, ann=ann, paths=paths, bgset=bgset, store=store, Wpad=D.pad_matrix(comps), assign=assign)
    ctx = get_context('fork')
    print('setup %.1fs: %d images, %d components, tmp=%s' % (time.time() - t0, len(ids), len(comps), tmp), flush=True)
    for it in range(cfg['passes']):
        mode = 'init' if it == 0 else 'mine'
        t1 = time.time()
        pool = ctx.Pool(args.workers, initializer=D.worker_init)
        res, counts = D.run_pass(pool, ids, mode, comps, store, caps, cfg)
        pool.close()
        pool.join()
        t2 = time.time()
        with threadpool_limits(4):
            for ci, cp in enumerate(comps):
                npos, nneg = D.fit_component(ci, comps, store, counts, cfg)
        D.G['Wpad'] = D.pad_matrix(comps)
        if mode == 'mine':
            cals = [r for r in res if r[0] == 'cal']
            if cals:
                Kmax = max(r[1].shape[1] for r in cals)
                csum = np.zeros((len(comps), Kmax)); ccnt = np.zeros((len(comps), Kmax))
                for r in cals:
                    csum[:, :r[1].shape[1]] += r[1]
                    ccnt[:, :r[2].shape[1]] += r[2]
                for ci, cp in enumerate(comps):
                    ok = ccnt[ci] > 0
                    if ok.sum() < 2:
                        cp['off'] = None
                        continue
                    idx = np.where(ok)[0]
                    cal = np.interp(np.arange(csum.shape[1]), idx, csum[ci, idx] / ccnt[ci, idx])
                    cp['off'] = (cal - np.median(cal[idx])).astype(np.float32)
        print('pass %d (%s): %.1fs scan, %.1fs fit; e.g. comp0 npos=%d nneg=%d b=%.3f train pos/neg score %.2f/%.2f |w| %.4f' % (
            it, mode, t2 - t1, time.time() - t2, counts[0, 0], counts[0, 1], comps[0]['b'], *comps[0]['dbg']), flush=True)
    with threadpool_limits(4):
        for ci, cp in enumerate(comps):
            D.fit_regressor(ci, comps, store, counts, cfg)
    ctx_model = None
    if cfg['ctx']:
        from sklearn.ensemble import RandomForestClassifier
        gold = {}
        for iid, objs in ann.items():
            d = {}
            for o in objs:
                d.setdefault(o[0], []).append((o[2], o[3], o[4], o[5], bool(o[1])))
            gold[iid] = d
        tdet = [r for r in res if r[0] != 'cal']
        X, y, _ = D.ctx_feats(tdet, gold)
        ok = y >= 0
        pos = np.where(y == 1)[0]
        neg = np.where(y == 0)[0]
        if len(neg) > 300000:
            neg = np.random.default_rng(0).choice(neg, 300000, replace=False)
        sel = np.concatenate([pos, neg])
        ctx_model = RandomForestClassifier(n_estimators=cfg['ctx_trees'], max_depth=10, min_samples_leaf=5, n_jobs=4,
                                     random_state=0).fit(X[sel], y[sel])
        print('context model: %d pos, %d neg, train acc %.3f' % (len(pos), len(neg), ctx_model.score(X[sel], y[sel])), flush=True)
    if os.environ.get('MODEL_OUT'):
        import pickle
        with open(os.environ['MODEL_OUT'], 'wb') as f:
            pickle.dump(dict(comps=comps, cfg=cfg), f)
    # test
    tids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(args.test, '*.jpg')))
    if args.max_test:
        tids = tids[:args.max_test]
    tpaths = {i: os.path.join(args.test, i + '.jpg') for i in tids}
    D.G['paths'] = tpaths
    D.G['ann'] = D.load_split(args.dev_ann) if args.dev_ann else {}
    dstats = {}
    t1 = time.time()
    pool = ctx.Pool(args.workers, initializer=D.worker_init)
    res, _ = D.run_pass(pool, tids, 'test', comps, store, caps, cfg)
    pool.close()
    pool.join()
    print('test: %d images in %.1fs' % (len(tids), time.time() - t1), flush=True)
    res_d = {r[0]: r[1] for r in res}
    os.makedirs(args.out, exist_ok=True)
    rows = {c: [] for c in range(D.NC)}
    if ctx_model is not None:
        Xt, _, refs = D.ctx_feats(res)
        p = ctx_model.predict_proba(Xt)[:, 1]
        for iid, c, a, b in refs:
            d = res_d[iid][c]
            d[:, 0] = p[a:b] + 1e-4 * d[:, 0]
            d[:] = d[np.argsort(-d[:, 0], kind='stable')][:cfg['maxdet']]
    for iid, dets, hw in res:
        if iid is None:
            c = dets[0]
            dstats.setdefault(c, []).append(dets[1:])
            continue
        for c, d in dets.items():
            for r in d:
                rows[c].append('%s %.5f %.2f %.2f %.2f %.2f' % (iid, r[0], r[1], r[2], r[3], r[4]))
    for c in range(D.NC):
        with open(os.path.join(args.out, 'comp3_det_test_%s.txt' % D.CLASSES[c]), 'w') as f:
            f.write('\n'.join(rows[c]))
            if rows[c]:
                f.write('\n')
    if dstats:
        for c in sorted(dstats):
            a = np.array(dstats[c])
            print('%-13s n=%4d  aligned-score pct[10,50,90] %s  in-shortlist %.3f  best-det IoU>0.5 %.3f  IoU>0.3 %.3f' % (
                D.CLASSES[c], len(a), np.round(np.percentile(a[:, 0], [10, 50, 90]), 2), a[:, 1].mean(), (a[:, 2] > 0.5).mean(), (a[:, 2] > 0.3).mean()), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print('total %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
