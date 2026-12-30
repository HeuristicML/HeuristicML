"""Turn separate row (image to caption) and column (caption to image) decisions into one score matrix."""
import numpy as np
def row_lists(P, T, lam, K=10, pool=80):
    """greedy list per image: high match probability, small similarity to captions already listed. P images x captions"""
    nI = len(P); ix = np.argpartition(-P, pool, 1)[:, :pool]; out = np.zeros((nI, K), np.int64); lp = np.log(np.take_along_axis(P, ix, 1) + 1e-9)
    for i in range(nI):
        c = ix[i]; g = lp[i].copy(); sim = T[np.ix_(c, c)]; pen = np.full(len(c), 0.0)
        for k in range(K):
            a = int(np.argmax(g - lam * pen)); out[i, k] = c[a]; g[a] = -1e9; pen = np.maximum(pen, sim[a])
    return out
LV = np.array([0, 1, 1, 1, 1, 2, 2, 2, 2, 2])
def merge(P, L, outer=60, inner=250, seed=0):
    """P: column scores (probabilities), L: row lists. Finds values whose row top-1/5/10 sets follow L and column top-1/5/10 sets follow P where compatible"""
    nI, nC = P.shape; ra = np.full(P.shape, 3, np.int8); np.put_along_axis(ra, L, np.broadcast_to(LV, L.shape).astype(np.int8), 1)
    top = np.argpartition(-P, 12, 0)[:12]; v = np.take_along_axis(P, top, 0); od = np.argsort(-v, 0, kind='stable'); top = np.take_along_axis(top, od, 0)[:10]; v = np.take_along_axis(P, top, 0)
    cb = np.full(P.shape, 3, np.int8); np.put_along_axis(cb, top, np.broadcast_to(LV[:, None], top.shape).astype(np.int8), 0)
    bound = np.stack([v[0], v[4], v[9]])  # probability at the last member of each column level
    i, j = np.nonzero((ra < 3) | (cb < 3)); a = ra[i, j].astype(int); b = cb[i, j].astype(int); p = P[i, j]
    R = lambda i, a: 3 * i + a; Cc = lambda j, b: 3 * nI + 3 * j + b
    e1 = (a < 3) & (b > 0); e2 = (b < 3) & (a > 0)
    x = np.concatenate([R(i[e1], a[e1]), Cc(j[e2], b[e2])]); y = np.concatenate([Cc(j[e1], b[e1] - 1), R(i[e2], a[e2] - 1)])
    w = np.concatenate([np.maximum(bound[b[e1] - 1, j[e1]] - p[e1], 0) + 1e-6, p[e2] + 1e-6])
    own = np.arange(nI + nC) * 3; x0 = np.concatenate([own + 1, own + 2]); y0 = np.concatenate([own, own + 1])  # ordering inside each row / column
    keep = np.ones(len(x), bool); n = 3 * (nI + nC)
    for t in range(outer):
        X = np.concatenate([x[keep], x0]); Y = np.concatenate([y[keep], y0]); o = np.argsort(Y, kind='stable'); X, Y = X[o], Y[o]; st = np.flatnonzero(np.r_[True, Y[1:] != Y[:-1]]); u = Y[st]; val = np.zeros(n)
        for _ in range(inner):
            m = np.maximum.reduceat(val[X], st) + 1; ch = m > val[u]
            if not ch.any(): break
            val[u] = np.maximum(val[u], m)
        k = np.flatnonzero(keep); bad = k[val[y[k]] < val[x[k]] + 1]
        if len(bad) == 0: break
        # constraints still moving lie on or behind cycles: drop the cheapest of them
        hot = k[(val[x[k]] > inner * 0.5) & (val[y[k]] > inner * 0.5)] if t < outer - 1 else bad
        hot = bad if len(hot) == 0 else hot; q = max(1, int(np.ceil(len(hot) * 0.04))); keep[hot[np.argsort(w[hot])[:q]]] = False
    r = val[:3 * nI].reshape(nI, 3); c = val[3 * nI:].reshape(nC, 3); BIG = val.max() + 10
    r = np.concatenate([np.full((nI, 1), BIG), r, np.full((nI, 1), -10.0)], 1); c = np.concatenate([np.full((nC, 1), BIG), c, np.full((nC, 1), -10.0)], 1)
    rl, rh, cl, ch_ = r[i, a + 1], r[i, a], c[j, b + 1], c[j, b]; lo = np.maximum(rl, cl); hi = np.minimum(rh, ch_); ok = lo < hi
    val2 = np.where(ok, (lo + hi) / 2, np.clip((cl + ch_) / 2, rl + 0.25 * (rh - rl), rl + 0.75 * (rh - rl)))
    M = -100 + np.log(P + 1e-9); f = 1 / (1 + np.exp(-0.5 * (np.log(p + 1e-9) + 4))); M[i, j] = val2 + 0.1 * f * np.where(ok, hi - lo, 1).clip(0.1, 1)
    return M, dict(dropped=int((~keep).sum()), edges=len(x), rounds=t + 1, conflicts=int((~ok).sum()))
