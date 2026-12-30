"""Per-class regularised least-squares detectors + box regression.
All fits are direct Cholesky solves; no gradient steps anywhere."""
import numpy as np
from scipy.linalg import solve
from common import CLASSES, load_ann, ann_path

def fit_split(paths, mm, meta, pos_thr=0.55, neg_thr=0.3, lam=30.0, neg_w=0.15,
              mine_rounds=2, hard_per_img=8, hard_w=1.0, reg_lam=200.0, verbose=True, copy_ram=True):
    mm = mm.reshape(-1, mm.shape[-1])
    if copy_ram:
        mm = np.array(mm, dtype=np.float16, copy=True)
    D = mm.shape[1]
    offsets = meta['offsets']; counts = meta['counts']; boxes = meta['boxes']
    best = meta['best']; bi = meta['bi']; mx = meta['mx']; di = meta['di']
    anns = [load_ann(ann_path(p)) for p in paths]
    nimg = len(paths)
    pos_idx = [[] for _ in CLASSES]
    reg_data = [[] for _ in CLASSES]
    neg_by_img = []
    for i in range(nimg):
        a = offsets[i]; n = counts[i]; b = a + n
        if n == 0:
            neg_by_img.append(np.zeros(0, np.int64)); continue
        W, H, G, gc, gd = anns[i]
        bi_i = bi[a:b].astype(np.float32); mx_i = mx[a:b].astype(np.float32); di_i = di[a:b].astype(np.float32)
        best_i = best[a:b]
        if len(G):
            gcls = gc[best_i]; gdiff = gd[best_i]
        else:
            gcls = np.zeros(n, np.int8); gdiff = np.zeros(n, np.int8)
        ispos = (bi_i >= pos_thr) & (gdiff == 0)
        isneg = (mx_i <= neg_thr) & (di_i < 0.5)
        for c in range(20):
            p = np.nonzero(ispos & (gcls == c))[0] + a
            if len(p):
                pos_idx[c].append(p)
                Bp = boxes[p]; gt = G[best_i[p - a]]
                pw = Bp[:,2]-Bp[:,0]+1; ph = Bp[:,3]-Bp[:,1]+1
                gw = gt[:,2]-gt[:,0]+1; gh = gt[:,3]-gt[:,1]+1
                dx = ((gt[:,0]+gt[:,2]) - (Bp[:,0]+Bp[:,2])) / (2*pw)
                dy = ((gt[:,1]+gt[:,3]) - (Bp[:,1]+Bp[:,3])) / (2*ph)
                dw = np.log(gw/pw); dh = np.log(gh/ph)
                reg_data[c].append((p, np.stack([dx,dy,dw,dh],1).astype(np.float32)))
        neg_by_img.append(np.nonzero(isneg)[0] + a)
    pos_idx = [np.concatenate(p) if p else np.zeros(0, np.int64) for p in pos_idx]
    neg_offsets = np.zeros(nimg+1, np.int64)
    for i in range(nimg): neg_offsets[i+1] = neg_offsets[i] + len(neg_by_img[i])
    neg_pool = np.concatenate(neg_by_img) if nimg else np.zeros(0, np.int64)
    rng = np.random.RandomState(0)
    init_parts = []
    for i in range(nimg):
        cand = neg_by_img[i]
        if len(cand) > 25: cand = rng.choice(cand, 25, replace=False)
        init_parts.append(cand)
    init_neg = np.concatenate(init_parts) if init_parts else np.zeros(0, np.int64)
    if verbose:
        print('pos', [len(p) for p in pos_idx], 'negpool', len(neg_pool), flush=True)
    W = np.zeros((20, D), np.float64)
    for c in range(20):
        pidx = pos_idx[c]
        if len(pidx) == 0:
            W[c] = 0; continue
        Xp = np.asarray(mm[pidx], np.float32)
        nidx = init_neg
        for rnd in range(mine_rounds + 1):
            Xn = np.asarray(mm[nidx], np.float32)
            X = np.concatenate([Xp, Xn], 0)
            y = np.concatenate([np.ones(len(pidx)), -np.ones(len(nidx))])
            if rnd == 0:
                wts = np.concatenate([np.ones(len(pidx)), np.full(len(nidx), neg_w)])
            else:
                wts = np.concatenate([np.ones(len(pidx)), np.full(len(init_neg), neg_w),
                                      np.full(len(nidx)-len(init_neg), hard_w)])
            sw = np.sqrt(wts)
            Xw = X * sw[:, None]; yw = y * sw
            A = Xw.T @ Xw
            A[np.diag_indices(D)] += lam
            w = solve(A, Xw.T @ yw, assume_a='pos')
            if rnd < mine_rounds:
                Wc = w.astype(np.float32)
                scores = np.empty(len(neg_pool), np.float32)
                for s in range(0, len(neg_pool), 200000):
                    e = min(s+200000, len(neg_pool))
                    scores[s:e] = np.asarray(mm[neg_pool[s:e]], np.float32) @ Wc
                hard = []
                for i in range(nimg):
                    s0, s1 = neg_offsets[i], neg_offsets[i+1]
                    if s1 - s0 == 0: continue
                    sc = scores[s0:s1]
                    k = min(hard_per_img, len(sc))
                    top = np.argpartition(-sc, k-1)[:k]
                    top = top[sc[top] > -0.2]
                    if len(top): hard.append(neg_pool[s0+top])
                hard = np.concatenate(hard) if hard else np.zeros(0, np.int64)
                nidx = np.concatenate([init_neg, hard])
        W[c] = w
        if verbose: print('fit', CLASSES[c], len(pidx), len(nidx), flush=True)
    REG = np.zeros((20, 4, D+1), np.float64)
    for c in range(20):
        if not reg_data[c]: continue
        idxs = np.concatenate([p for p, t in reg_data[c]])
        T = np.concatenate([t for p, t in reg_data[c]], 0)
        X = np.asarray(mm[idxs], np.float32)
        X = np.concatenate([X, np.ones((len(X),1), np.float32)], 1)
        A = X.T @ X
        A[np.diag_indices(D+1)] += reg_lam
        B = solve(A, X.T @ T, assume_a='pos')
        REG[c] = B.T
    return {'W': W, 'REG': REG}
