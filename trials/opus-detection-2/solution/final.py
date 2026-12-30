"""Stage 2: rescoring of surviving windows, box refinement and output files."""
from core import *
def refine_boxes(r, qs, A, NO):
    b = r['b']; W, H = r['size']; g = bbox_apply(b, r['S'][:, NO:NO + 4], W, H); IM = iou_mat(b, b); out = []
    for c in range(20):
        q = qs[c][0]; V = (IM[q] >= .45) * np.exp((A[:, c][None] - A[q, c][:, None]) * 2) * IM[q] ** 2; out.append((V @ g) / V.sum(1, keepdims=True) + 1)
    return out
def stage2_data(R, ctx, AN, TR, ctxt, NCLS, fold):
    key = sorted(R); NO = 120 + 20 * sum(NCLS); st = score_stats(R, key, NO)
    mxs = lambda rs: np.stack([normed(r, st, NCLS)[2].max(0) for r in rs]); rf = np.random.RandomState(0).randint(5, size=len(key))
    pa, pb = presence_model(ctx[key], mxs([R[i] for i in key]), presence([AN[i] for i in key]), ctxt, mxs(TR), rf)
    ST = list(EX.map(lambda j: survivors(R[key[j]], ctx[key[j]], st, NCLS, pa[j]), range(len(key)))); SD = list(EX.map(lambda k: survivors(TR[k], ctxt[k], st, NCLS, pb[k]), range(len(TR))))
    X = [np.concatenate([s[c][1] for s in ST]) for c in range(20)]; I = [np.concatenate([np.full(len(s[c][0]), k) for k, s in enumerate(ST)]) for c in range(20)]
    Y = [np.concatenate([match(R[i]['b'][s[c][0]] + 1, -np.arange(len(s[c][0])), AN[i], c) for i, s in zip(key, ST)]) for c in range(20)]
    XT = [np.concatenate([s[c][1] for s in SD]) for c in range(20)]; bx = [refine_boxes(r, SD[k], normed(r, st, NCLS)[2], NO) for k, r in enumerate(TR)]
    log('stage-2 features', [int((y == 1).sum()) for y in Y]); return X, I, Y, XT, SD, bx, len(key)
def finalize(R, ctx, AN, TR, ctxt, tpaths, NCLS, OUT, fold=None, wl=.15, ret=False):
    X, I, Y, XT, SD, bx, nimg = stage2_data(R, ctx, AN, TR, ctxt, NCLS, fold); s0 = [x[:, 0] for x in X]; M = fit_trees(X, Y, I, s0, nimg, top=max(8000, int(4.4 * nimg))); PS = []
    for c in range(20):
        p = np.mean([m.predict_proba(XT[c])[:, 1] for m in M], 0); mc = fit_class_trees(X[c], Y[c], s0[c], top=max(5000, int(2.8 * nimg)), seed=c); p2 = mc.predict_proba(XT[c])[:, 1] if mc is not None else p
        m, sd, mu, w = fit_lda(X[c], Y[c], s0[c]); PS.append((p + p2) / 2 + wl * (((XT[c] - m) / sd - mu) @ w))
    log('stage-2 models'); dets = [[] for _ in range(20)]; ptr = [0] * 20
    for k in range(len(TR)):
        for c in range(20): n = len(SD[k][c][0]); dets[c].append((k, bx[k][c], PS[c][ptr[c]:ptr[c] + n])); ptr[c] += n
    if ret: return dets, PS, SD
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        if os.path.isfile(os.path.join(OUT, f)): os.remove(os.path.join(OUT, f))
    for c in range(20):
        with open(f'{OUT}/comp3_det_test_{CLASSES[c]}.txt', 'w') as f:
            for k, b, p in dets[c]:
                i = os.path.basename(tpaths[k])[:-4]
                for (x0, y0, x1, y1), s in zip(b, p): f.write('%s %.6f %.2f %.2f %.2f %.2f\n' % (i, s, x0, y0, x1, y1))
