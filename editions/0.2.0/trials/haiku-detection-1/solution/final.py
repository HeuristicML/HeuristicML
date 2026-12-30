import os, sys, time, glob
import numpy as np, cv2
from multiprocessing import Pool
import scipy.linalg as sla
import main as M

CFG = dict(M.CFG)
CFG.update(dict(alpha=0.3, lam=0.01, kpos=10, n_rand=32, mid_thr=0.3, knee=0.7, neg_thr=0.3,
                nms=0.4, K=50, topT=300, flip=1, chunk=40, calib=0, area_b=0.1, tta=1, reg=1, lam_reg=0.01, reg_per_obj=8))


cv2.setNumThreads(1)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, file=sys.stderr, flush=True)


def gram_chunk(args):
    items, cfg, seed0 = args
    NS = len(M.SHAPES)
    D1 = [Ht * Wt * M.FD + 1 for (Ht, Wt) in M.SHAPES]
    PX = [[] for _ in range(NS)]; PT = [[] for _ in range(NS)]; NX = [[] for _ in range(NS)]
    RX = [[] for _ in range(NS)]; RT = [[] for _ in range(NS)]
    for k, (path, objs) in enumerate(items):
        rng = np.random.default_rng(seed0 + k)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        levels = M.pyramid(img, cfg['U'], cfg['ipo'])
        variants = [(levels, False)]
        if cfg.get('flip', 0):
            variants.append((M.mirror_levels(levels), True))
        for lv, fl in variants:
            samp = M.image_samples(lv, objs, None, rng, dict(cfg, n_hard=0, n_rand=cfg['n_rand']), flip=fl)
            rs = M.image_samples_reg(lv, objs, cfg, flip=fl)
            for si in range(NS):
                if rs[si] is not None and rs[si][0].shape[0]:
                    RX[si].append(rs[si][0]); RT[si].append(rs[si][1])
            for si in range(NS):
                if samp[si] is None:
                    continue
                XP, TP, XR, XH = samp[si]
                if XP.shape[0]:
                    PX[si].append(XP); PT[si].append(TP)
                if XR.shape[0]:
                    NX[si].append(XR)
    out = dict(Gp=[], Bp=[], Gr=[], Br=[], npos=[], nneg=[])
    for si in range(NS):
        d = D1[si]
        if PX[si]:
            XP = np.concatenate(PX[si]); TP = np.concatenate(PT[si])
        else:
            XP = np.zeros((0, d - 1), np.float32); TP = np.zeros((0, M.NC), np.float32)
        XR = np.concatenate(NX[si]) if NX[si] else np.zeros((0, d - 1), np.float32)
        X1 = np.hstack([XP, np.ones((XP.shape[0], 1), np.float32)])
        R1 = np.hstack([XR, np.ones((XR.shape[0], 1), np.float32)])
        out['Gp'].append((X1.T @ X1).astype(np.float64))
        out['Bp'].append((X1.T.astype(np.float64) @ TP.astype(np.float64)))
        out['Gr'].append((R1.T @ R1).astype(np.float64))
        out['Br'].append(-(R1.sum(0, dtype=np.float64))[:, None] * np.ones((1, M.NC)))
        out['npos'].append(XP.shape[0]); out['nneg'].append(XR.shape[0])
        if RX[si]:
            RXc = np.concatenate(RX[si]); RTc = np.concatenate(RT[si])
            Q1 = np.hstack([RXc, np.ones((RXc.shape[0], 1), np.float32)])
            out.setdefault('Greg', [None] * NS); out.setdefault('Breg', [None] * NS)
            out['Greg'][si] = (Q1.T @ Q1).astype(np.float64)
            out['Breg'][si] = (Q1.T.astype(np.float64) @ RTc.astype(np.float64))
        else:
            out.setdefault('Greg', [None] * NS); out.setdefault('Breg', [None] * NS)
            out['Greg'][si] = np.zeros((d, d)); out['Breg'][si] = np.zeros((d, 4))
    return out


def solve(stats, cfg):
    models = []
    for si in range(len(M.SHAPES)):
        a = cfg['alpha']
        G = a * stats['Gp'][si] + stats['Gr'][si]
        B = a * stats['Bp'][si] + stats['Br'][si]
        D1 = G.shape[0]
        lam = cfg['lam'] * np.trace(G) / D1
        G[np.diag_indices(D1)] += lam
        W = sla.solve(G, B, assume_a='pos')
        models.append(W.astype(np.float32))
    return models


def main():
    from threadpoolctl import threadpool_limits
    cfg = dict(CFG)
    fit_splits = os.environ.get('FIT_SPLITS', 'train,dev').split(',')
    test_dir = os.environ.get('TEST_DIR', '/data/test')
    out_dir = os.environ.get('OUT_DIR', '/output')
    ntrain = int(os.environ.get('NTRAIN', '0'))
    ntest = int(os.environ.get('NTEST', '0'))
    for kv in os.environ.get('CFG', '').split(';'):
        if '=' in kv:
            k, v = kv.split('=')
            cfg[k] = type(CFG[k])(float(v))
    log('cfg', cfg)
    recs = []
    for sp in fit_splits:
        d = os.path.join('/data', sp)
        if not os.path.isdir(os.path.join(d, 'Annotations')):
            log('skipping missing split', sp)
            continue
        recs += M.load_records(d)
    if ntrain:
        recs = recs[:ntrain]
    log('fit images', len(recs))
    M.fhog_nb(np.zeros((32, 32, 3), np.uint8), M.COS18, M.SIN18, M.CELL)
    pool = Pool(4)
    t0 = time.time()
    chunks = [recs[i:i + cfg['chunk']] for i in range(0, len(recs), cfg['chunk'])]
    tasks = [(ch, cfg, 7919 * i + 13) for i, ch in enumerate(chunks)]
    NS = len(M.SHAPES)
    KEYS = ('Gp', 'Bp', 'Gr', 'Br', 'Greg', 'Breg')
    acc = None
    npos_tot = [0] * NS
    nneg_tot = [0] * NS
    for part in pool.imap_unordered(gram_chunk, tasks):
        if acc is None:
            acc = {k: [np.array(v, dtype=np.float64) for v in part[k]] for k in KEYS}
        else:
            for k in KEYS:
                for si in range(NS):
                    acc[k][si] += part[k][si]
        for si in range(NS):
            npos_tot[si] += part['npos'][si]
            nneg_tot[si] += part['nneg'][si]
        del part
    stats = dict(Gp=acc['Gp'], Bp=acc['Bp'], Gr=acc['Gr'], Br=acc['Br'])
    regs = []
    for si in range(NS):
        G = acc['Greg'][si]
        Bm = acc['Breg'][si]
        D1 = G.shape[0]
        lam = cfg['lam_reg'] * np.trace(G) / D1
        G[np.diag_indices(D1)] += lam
        regs.append(sla.solve(G, Bm, assume_a='pos').astype(np.float32))
    log('gram done pos', npos_tot, 'neg', nneg_tot, 'time %.1f' % (time.time() - t0))
    with threadpool_limits(4):
        models = solve(stats, cfg)
    cfg_reg = regs
    log('solved time %.1f' % (time.time() - t0))
    if os.environ.get('SAVE_MODELS'):
        np.savez(os.environ['SAVE_MODELS'], *models)
    test_paths = sorted(glob.glob(os.path.join(test_dir, '*.jpg')))
    if ntest:
        test_paths = test_paths[:ntest]
    log('test images', len(test_paths))
    if os.environ.get('CAND_CACHE'):
        import pickle
        results = pool.map(M.cand_worker, [(p, models, cfg) for p in test_paths], chunksize=4)
        pickle.dump(results, open(os.environ['CAND_CACHE'], 'wb'))
        log('cand cache written', len(results), 'time %.1f' % (time.time() - t0))
        pool.close()
        return
    results = pool.map(M.detect_worker, [(p, models, cfg, None, cfg_reg) for p in test_paths], chunksize=4)
    log('detect done time %.1f' % (time.time() - t0))
    M.write_outputs(results, out_dir)
    log('written', out_dir, 'time %.1f' % (time.time() - t0))
    pool.close()


if __name__ == '__main__':
    main()
