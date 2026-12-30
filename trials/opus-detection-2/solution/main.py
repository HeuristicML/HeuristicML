"""VOC2007 detector: selective-search windows, Fisher-vector / HOG descriptors, closed-form ridge models,
hard-negative selection, whole-image context by kernel ridge, bagged randomised trees for rescoring, ridge box regression."""
from core import *
import sys, glob
from threadpoolctl import threadpool_limits
DATA = os.environ.get('DATA_DIR', '/data'); TEST = os.environ.get('TEST_DIR', '/data/test'); OUT = os.environ.get('OUT_DIR', '/output'); DUMP = os.environ.get('DUMP')
LIMIT = float(os.environ.get('TIME_LIMIT', 3250)); NTR = int(os.environ.get('NTRAIN', 0)); NTE = int(os.environ.get('NTEST', 0))
NF = 3; WNEG = 9.0; WHARD = 6.0; WPOS = 1.2; LAM = 500.0; NCLS = (4, 8); NHARD = 30; MSUB = 0.65; KS = (64, 16, 32)
P1POS = 5; NPART = (16, 6); NBG = (12, 4); PREG = 1.0

# ---- data
splits = [s for s in ('train', 'dev') if os.path.isdir(f'{DATA}/{s}/Annotations') and os.path.realpath(f'{DATA}/{s}/input') != os.path.realpath(TEST)]
paths, AN = [], []
for s in splits:
    a = load_ann(f'{DATA}/{s}/Annotations')
    for i in sorted(a): paths.append(f'{DATA}/{s}/input/{i}.jpg'); AN.append(a[i])
tpaths = sorted(glob.glob(TEST + '/*.jpg'))
if NTR: k = np.random.RandomState(3).permutation(len(paths))[:NTR]; paths = [paths[i] for i in k]; AN = [AN[i] for i in k]
if NTE: tpaths = [tpaths[i] for i in np.random.RandomState(5).permutation(len(tpaths))[:NTE]]
N = len(paths); rng = np.random.RandomState(7); perm = rng.permutation(N); fold = np.empty(N, int); fold[perm] = np.arange(N) % NF
if N > 3500: P1POS, NPART, NBG, NHARD, PREG, MSUB = 4, (12, 5), (9, 3), 28, .6, .5   # sampling density for the larger final fit
log('training splits', splits, N, 'test', len(tpaths))

# ---- proposals and dictionaries
t = now(); cf = DUMP and DUMP + '/../ss_%s_%d.pkl' % ('_'.join(splits), N)
if cf and os.path.exists(cf): PR = pickle.load(open(cf, 'rb'))
else:
    PR = list(EX.map(props, paths))
    if cf: pickle.dump(PR, open(cf, 'wb'), protocol=4)
c_ss = (now() - t) / N; log('train proposals', np.mean([len(q['boxes']) for q in PR]))
sub = perm[:1000]; D = fmod.learn_dict([(lambda i=i: imread(paths[i])) for i in sub], K=KS, per=160, ex=EX); D['reg'] = 0
lay = fmod.set_dict(D); dim = int(lay.sum()); off = np.r_[0, np.cumsum(lay)]; log('dictionary', dim, D['info'])
BLOCKS = [np.arange(off[0], off[1]), np.r_[np.arange(off[2], off[4]), np.arange(off[6], off[7])], np.arange(off[4], off[5]), np.r_[np.arange(off[5], off[6]), np.arange(off[7], off[9])]]; NCT = sum(NCLS)
HOGIX = np.arange(off[5], off[6]); lamv = np.full(dim, LAM, np.float32); lamv[-1] = 1.
loc = threading.local()
def buf(n):
    if not hasattr(loc, 'b'): loc.b = np.zeros((4001, dim), np.float32)
    return loc.b

# ---- pass 1: accumulate normal equations per image fold, with hard negatives found by an earlier fold's model
cap = 6500; X = np.zeros((cap, dim), np.float32); A = [np.zeros((dim, dim), np.float32, order='F') for _ in range(NF)]; B = np.zeros((NF, dim, 40), np.float32)
Ap = [np.zeros((dim, dim), np.float32, order='F') for _ in range(NF)]; Bp = np.zeros((NF, dim, 4), np.float32); FI = np.zeros((2 * N, dim), np.float32)
XP, XPc, XPf = [], [], []; tim = [0., 0.]; ntot = 0; xcount = np.zeros(20, int)
for a in AN:
    for c, d in zip(a[1], a[2]): xcount[c] += 1 - d
def run_jobs(jobs, Wm, hard_only=False):
    """Wm: None or (weights, per-class scale) for hard negative selection on unflipped images"""
    global ntot
    k = 0; nh = NHARD if Wm is not None else 0
    while k < len(jobs):
        batch = []; n = 0
        while k < len(jobs) and len(batch) < 300:
            i, fl = jobs[k]; r = np.random.RandomState(1000003 * fl + i)
            s, Y, ign, I = sample_windows(PR[i], AN[i], r, P1POS, NPART[fl], NBG[fl])
            if hard_only: s = s[:0]
            m = len(s) + (nh if fl == 0 else 0)
            if n + m > cap: break
            batch.append((i, fl, n, m, s, Y, ign, I)); n += m; k += 1
        t = time.time(); X[:n] = 0; Yb = np.zeros((n, 20), np.float32); wb = np.zeros(n, np.float32); Tb = np.zeros((n, 4), np.float32); pb = np.zeros(n, bool)
        def g(z):
            i, fl, o, m, s, Y, ign, I = z; im = imread(paths[i]); H, W = im.shape[:2]; bxs = PR[i]['boxes']; full = np.array([[0, 0, W - 1, H - 1, -1, 0]], np.int32)
            if fl == 0 and nh:
                kp = np.random.RandomState(i).rand(len(bxs)) < MSUB; kp[s] = True; kp = np.where(kp)[0]; inv = np.zeros(len(bxs), int); inv[kp] = np.arange(len(kp)); s = inv[s]; bxs = bxs[kp]; Y = Y[kp]; ign = ign[kp]
                if I is not None: I = I[kp]
                F = buf(0); fmod.feat_run(im, PR[i], np.concatenate([bxs, full]), F); FI[i] = F[len(bxs)]; F = F[:len(bxs)]; Sc = (F @ Wm[0]) / Wm[1]
                Sc[(Y >= .5) | ign] = -9; Sc[Y.max(1) >= .5] -= .5; hv = np.ascontiguousarray(Sc.max(1, keepdims=True).astype(np.float32)); hv[s] = -99
                hs = nmsc(np.ascontiguousarray(bxs[:, :4].astype(np.float32)), hv, 0, .6, 200, nh); hs = hs[hv[hs, 0] > -5]
                idx = np.r_[s, hs]; X[o:o + len(idx)] = F[idx]; w = np.r_[np.where(Y[s].max(1) >= .5, WPOS, WNEG), np.full(len(hs), WHARD)]
            else:
                idx = s; Z = np.empty((len(s) + 1, dim), np.float32); fmod.feat_run(im, PR[i], np.concatenate([bxs[s], full]), Z, flip=bool(fl)); X[o:o + len(s)] = Z[:-1]
                FI[i + fl * N] = Z[-1]; w = np.where(Y[s].max(1) >= .5, WPOS, WNEG)
            e = o + len(idx); Yb[o:e] = Y[idx]; wb[o:e] = w; res = []
            if I is not None and len(s):
                nd = np.where(AN[i][2] == 0)[0]
                if len(nd):
                    J = I[s][:, nd]; j = J.argmax(1); v = J[np.arange(len(s)), j]; ps = v >= .55; pb[o:o + len(s)] = ps; bb = bxs[s, :4].astype(np.float32) + 1; gt = AN[i][0][nd[j]]
                    if fl: bb = np.c_[-bb[:, 2], bb[:, 1], -bb[:, 0], bb[:, 3]]; gt = np.c_[-gt[:, 2], gt[:, 1], -gt[:, 0], gt[:, 3]]
                    Tb[o:o + len(s)] = bbox_targets(bb, gt)
                    for q in range(len(nd)):
                        c = AN[i][1][nd[q]]
                        if np.random.RandomState(i * 64 + q).rand() * xcount[c] > 350: continue
                        for u in np.argsort(-J[:, q])[:2]:
                            if J[u, q] >= .6: res.append((X[o + u].astype(np.float16), c))
            return res
        with threadpool_limits(1): RS = list(EX.map(g, batch))
        for (i, *_), res in zip(batch, RS):
            for x, c in res: XP.append(x); XPc.append(c); XPf.append(fold[i])
        tim[0] += time.time() - t; t = time.time(); f = fold[batch[0][0]]
        TT = np.concatenate([np.where(Yb >= .5, Yb, 0), (Yb >= .7).astype(np.float32)], 1); B[f] += X[:n].T @ (TT * wb[:, None])
        if PREG < 1: pb &= np.random.RandomState(ntot).rand(n) < PREG
        if pb.any(): Z = X[:n][pb]; Ap[f] = syrk(Ap[f], Z); Bp[f] += Z.T @ Tb[pb]
        X[:n] *= np.sqrt(wb)[:, None]; A[f] = syrk(A[f], X[:n]); tim[1] += time.time() - t; ntot += n
def quick_model(fs):
    G = A[fs[0]].copy(order='F'); b = B[fs[0]][:, :20].copy()
    for f in fs[1:]: G += A[f]; b += B[f][:, :20]
    W0 = solve_in(G, b, lamv * .6 * len(fs)); Z = np.abs(X[:cap]).sum(1) > 0; S = X[:cap][Z] @ W0
    return W0, np.maximum(np.quantile(S, .98, axis=0), 1e-4).astype(np.float32)
fj = lambda f: [(i, fl) for fl in (0, 1) for i in perm if fold[i] == f]
run_jobs(fj(0), None); log('fold 0', ntot, 'feat %.0f syrk %.0f' % tuple(tim))
if now() < .36 * LIMIT:
    run_jobs(fj(1), quick_model([0])); log('fold 1', ntot, 'feat %.0f syrk %.0f' % tuple(tim)); run_jobs([(i, 0) for i in perm if fold[i] == 0], quick_model([1]), True); log('fold 0 mined')
    for f in range(2, NF): run_jobs(fj(f), quick_model(list(range(f))))
else:
    for f in range(1, NF): run_jobs(fj(f), None)
import resource
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
log('pass 1 windows', ntot, 'feat %.0f syrk %.0f' % tuple(tim), 'rss %.1f GB' % rss()); del X

# ---- closed-form models: joint ridge, view clusters, single feature blocks, box regression
def fold_sum(M, f):
    oth = [g for g in range(NF) if g != f]; G = M[oth[0]] + M[oth[1]]
    for g in oth[2:]: G += M[g]
    return G
WR = [solve_in(fold_sum(Ap, f), sum(Bp[g] for g in range(NF) if g != f), np.r_[np.full(dim - 1, 100.), 1.].astype(np.float32)) for f in range(NF)]; del Ap; log('box regressors')
XP = np.stack(XP); XPc = np.array(XPc); XPf = np.array(XPf); Yc = np.zeros((len(XP), 20 * NCT), np.float32)
HG = XP[:, HOGIX].astype(np.float32); HG -= HG.mean(0); V = np.linalg.eigh((HG.T @ HG).astype(np.float64))[1][:, -64:].astype(np.float32); HG = HG @ V; cb = 0
for K in NCLS:
    for c in range(20):
        m = np.where(XPc == c)[0]
        if len(m) >= K * 3: Yc[m, cb + c * K + kmeans(HG[m], K, c)] = 1
    cb += 20 * K
Wf = []
for f in range(NF):
    oth = [g for g in range(NF) if g != f]; G = fold_sum(A, f); m = np.where(XPf != f)[0]; Bc = np.zeros((dim, 20 * NCT), np.float32)
    for k in range(0, len(m), 4000): u = m[k:k + 4000]; Bc += XP[u].astype(np.float32).T @ Yc[u] * WPOS
    b = np.concatenate([sum(B[g] for g in oth), Bc], 1); blk = []
    for ix in BLOCKS:
        Gs = np.array(G[ix[0]:ix[-1] + 1, ix[0]:ix[-1] + 1], order='F') if ix[-1] - ix[0] + 1 == len(ix) else np.asfortranarray(np.tril(G[:, ix][ix]))
        Z = np.zeros((dim, 20), np.float32); Z[ix] = solve_in(Gs, b[ix, :20], lamv[ix]); blk.append(Z)
    Wj = solve_in(G, b, lamv); Wf.append(np.concatenate([Wj[:, :40]] + blk + [Wj[:, 40:]], 1)); log('fold model', f)
del A, G, XP, HG
Wf = [np.ascontiguousarray(np.concatenate([w, r], 1)) for w, r in zip(Wf, WR)]; NO = 120 + 20 * NCT

def score_image(path, q, W, nper=25):
    im = imread(path); H, Wd = im.shape[:2]
    if q is None: q = run_ss(im, ks=(50., 150.)); q['boxes'] = q['boxes'][:4000]
    bx = np.concatenate([q['boxes'], np.array([[0, 0, Wd - 1, H - 1, -1, 0]], np.int32)]); n = len(bx)
    F = buf(0); fmod.feat_run(im, q, bx, F); F = F[:n]; S0 = F @ W[:, :20]; b = np.ascontiguousarray(bx[:, :4].astype(np.float32))
    ks = [nmsc(b, S0, c, .75, 200, nper) for c in range(20)]; sel = np.unique(np.concatenate(ks)); S = np.concatenate([S0[sel], F[sel] @ W[:, 20:]], 1); b = b[sel]; fi = F[-1].copy()
    # refined windows: regress the best windows of every class and describe them again
    tp = np.unique(np.concatenate([nmsc(b, S, c, .5, 100, NREF) for c in range(20)])); nb = bx[sel[tp]].copy(); nb[:, :4] = np.round(bbox_apply(b[tp], S[tp, NO:NO + 4], Wd, H)); nb = np.unique(nb, axis=0)
    F = buf(0); fmod.feat_run(im, q, nb, F, reuse=True); S2 = F[:len(nb)] @ W
    return dict(b=np.ascontiguousarray(np.concatenate([b, nb[:, :4].astype(np.float32)])), S=np.concatenate([S, S2]).astype(np.float16), size=(Wd, H), fi=fi, n0=len(sel))
NREF = 6
HARD = float(os.environ.get('HARD_LIMIT', 3240))
def score_test(p):
    if now() < HARD: return score_image(p, None, Wm)
    H, Wd = imread(p).shape[:2]   # out of time: a single neutral window so that the remaining stages still run
    return dict(b=np.array([[0, 0, Wd - 1, H - 1]], np.float32), S=np.full((1, NO + 4), -1, np.float16) * np.r_[np.ones(NO), np.zeros(4)][None].astype(np.float16), size=(Wd, H), fi=FI[0].copy(), n0=1)

with threadpool_limits(1):
    # ---- out-of-fold candidates on training images (as many as the time budget allows)
    t = now(); R = {}; pend = list(rng.permutation(N)); c_im = 0
    while pend:
        chunk, pend = pend[:200], pend[200:]
        for i, r in zip(chunk, EX.map(lambda i: score_image(paths[i], PR[i], Wf[fold[i]]), chunk)): r.pop('fi'); R[i] = r
        c_im = (now() - t) / len(R)
        if len(R) >= int(os.environ.get('NOOF', 3800)): break
        if len(R) >= 600 and now() + c_im * 200 > LIMIT - (len(tpaths) * (c_ss + c_im) * 1.1 + 330): log('time budget: stage 2 uses', len(R)); break
    log('out-of-fold candidates', len(R), 'sec/img %.3f' % c_im, 'rss %.1f GB' % rss()); del PR
    # ---- test images
    Wm = np.ascontiguousarray(np.mean(Wf, 0)); TR = list(EX.map(score_test, tpaths)); log('test pass', len(TR), 'skipped', sum(len(r['b']) == 1 for r in TR))
FT = np.stack([r.pop('fi') for r in TR]); ctx, ctxt = krr_context(FI, np.concatenate([presence(AN)] * 2), np.r_[fold, fold], FT); ctx = (ctx[:N] + ctx[N:]) / 2; log('context')
if DUMP: pickle.dump(dict(R=R, ctx=ctx, AN=AN, TR=TR, ctxt=ctxt, tpaths=tpaths, NCLS=NCLS, fold=fold), open(DUMP + '/dump.pkl', 'wb'), protocol=4)
from final import finalize
finalize(R, ctx, AN, TR, ctxt, tpaths, NCLS, OUT, fold); log('done')
