"""Radar nowcasting with block-matching motion, cross-fitted ridge stencils, bagged
impurity trees and CSI-optimal nested decisions.  See nowcast.cpp for the kernels."""
import os, sys, time, glob, subprocess, threading
os.environ.setdefault('OMP_NUM_THREADS', '4')
T0 = time.time()
from common import *
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits
E = os.environ.get
CFG = dict(stride=int(E('NC_STRIDE', 4)), rate=float(E('NC_RATE', 0.8)), lrate=float(E('NC_LRATE', 0.35)), trees=int(E('NC_TREES', 128)), t1=float(E('NC_T1', 560)))
HOLD = E('NC_HOLDOUT', '0') == '1'
TEST = E('TEST_DIR', '/data/test'); OUT = E('OUT_DIR', '/output'); TRAIN = E('TRAIN_ROOT', '/data')
NTH = 4; NB = 400; NF = 4; VP = ctypes.c_void_p
REG = [(0, [0, 1, 2]), (2, [3]), (3, [4, 5, 6])]   # ridge regimes: (minimum local-max class, output columns)

def log(*a):
    print('[%6.0fs]' % (time.time() - T0), *a, flush=True)

def pmap(f, it):
    with ThreadPoolExecutor(NTH) as ex: return list(ex.map(f, it))

def build_lib():
    """Compile the C++ kernels; tolerate read-only source folders and noexec temp mounts."""
    src = os.path.join(HERE, 'nowcast.cpp'); name = 'libnow_%d.so' % os.getpid(); made = None
    dirs = [HERE, '/tmp', '/dev/shm', '/var/tmp', os.getcwd(), os.path.expanduser('~')]
    for d in dirs:
        so = os.path.join(d, name)
        try:
            subprocess.check_call(['g++', '-O3', '-march=native', '-ffast-math', '-fopenmp', '-shared', '-fPIC', '-o', so, src]); made = so; break
        except Exception as ex:
            log('compile target failed', d, type(ex).__name__)
    blob = open(made, 'rb').read(); L = None
    try: L = load_lib(made)
    except OSError: pass
    os.unlink(made)
    if L is None:
        for d in dirs[1:]:
            so = os.path.join(d, name)
            try:
                with open(so, 'wb') as f: f.write(blob)
                try: L = load_lib(so)
                finally: os.unlink(so)
                break
            except OSError: continue
    if L is None:
        fd = os.memfd_create('libnow'); os.write(fd, blob); L = load_lib('/proc/self/fd/%d' % fd)
    L.forest_oob.argtypes = [VP, P8, ctypes.c_int64, PI, PF, PF, ctypes.c_int]
    L.forecast.argtypes = [P8, PF, ctypes.POINTER(VP), VP, PF, PF, P8, P8, ctypes.c_int, PD, PD]
    return L

def motion_of(L, a):
    u = np.zeros(7 * 576, np.float32); L.motion_set(ptr(a, P8), ptr(u, PF), ptr(u[6 * 576:], PF)); return u

def window(seqs, j):
    return np.ascontiguousarray(seqs[j[0]][j[1]:j[1] + 25])

def rows(L, w, uv, rate, seed, lm=None, lin=False, cap=60000):
    nf = L.nfeat() + (21 if lm else 0); y = np.empty(cap, np.uint8); yv = np.empty(cap, np.uint8); aux = np.empty(cap, np.uint8); ww = np.empty(cap, np.float32); cnt = np.zeros(12, np.int32)
    X = np.empty((cap, L.lindim()), np.float32) if lin else np.empty((cap, nf), np.uint8)
    n = L.sample_window(ptr(w[:13], P8), ptr(w[13:], P8), 0, 0, rate, seed, cap, None if lin else ptr(X, P8), ptr(X, PF) if lin else None, lm, ptr(y, P8), ptr(ww, PF), ptr(cnt, PI), ptr(yv, P8), ptr(aux, P8), 4095, ptr(uv, PF))
    return X[:n], y[:n], ww[:n], cnt, yv[:n], aux[:n]

def fit_ridge(L, seqs, jobs, MV, fold):
    """Closed-form ridge regressions on local space-time stencils, one set per held-out event fold plus one on everything."""
    d = L.lindim()
    G = np.zeros((NF, 12, 3, d, d)); R = np.zeros((NF, 12, 7, d)); lock = [threading.Lock() for _ in range(NF * 12)]
    def one(a):
        k, j = a; w = window(seqs, j); f = fold[j[0]]; Z, y, ww, cnt, yv, aux = rows(L, w, MV[j], CFG['lrate'], 5000 + k, lin=True, cap=60000); c = np.r_[0, np.cumsum(cnt)]
        for l in range(12):
            s = slice(c[l], c[l + 1]); z = Z[s]; m20 = aux[s] >> 3
            T = np.concatenate([yv[s][:, None] / 255.0, y[s][:, None] > np.arange(6)[None]], 1).astype(np.float32)
            for r, (mn, cols) in enumerate(REG):
                m = m20 >= mn
                if m.sum() < 5: continue
                sw = np.sqrt(ww[s][m])[:, None]; q = z[m] * sw; g = q.T @ q; b = (T[m][:, cols] * sw).T @ q
                with lock[f * 12 + l]: G[f, l, r] += g; R[f, l, cols] += b
    with threadpool_limits(1): pmap(one, list(enumerate(jobs)))
    log('gram matrices done')
    W = np.zeros((NF + 1, 12, d, 8), np.float32)
    for l in range(12):
        for r, (mn, cols) in enumerate(REG):
            g0 = G[:, l, r].sum(0); b0 = R[:, l][:, cols].sum(0)
            for f in range(NF + 1):
                A = g0 - G[f, l, r] if f < NF else g0.copy(); b = b0 - R[f, l][cols] if f < NF else b0
                A[np.diag_indices(d)] += 1e-4 * np.trace(A) / d + 1e-6
                W[f, l][:, cols] = cho_solve(cho_factor(A, overwrite_a=True, check_finite=False), b.T, check_finite=False)
    return [L.lin_new(ptr(np.ascontiguousarray(W[f]), PF), 21) for f in range(NF + 1)]

def hists(P, y, w):
    hp = np.zeros((6, NB)); ha = np.zeros((6, NB))
    for k in range(6):
        b = np.minimum((P[:, k] * NB).astype(np.int32), NB - 1); m = y > k
        ha[k] = np.bincount(b, w, minlength=NB); hp[k] = np.bincount(b[m], w[m], minlength=NB)
    return hp, ha

def best(hp, ha, sm=3):
    """Pooled CSI as a function of the probability cut-off; returns best value, cut-off and union size."""
    H = hp[:, ::-1].cumsum(1)[:, ::-1]; A = ha[:, ::-1].cumsum(1)[:, ::-1]; Pt = hp.sum(1, keepdims=True); C = H / (Pt + A - H + 1e-4)
    if sm: C = np.stack([np.convolve(np.pad(v, sm, mode='edge'), np.ones(2 * sm + 1) / (2 * sm + 1), 'valid') for v in C])
    i = C.argmax(1); return C.max(1), i / NB, Pt[:, 0] + A[np.arange(6), i] - H[np.arange(6), i]

def fit_forests(L, D, nt, budget, mtry, seed, tag, evfrac):
    fs = []; HP = np.zeros((12, 6, NB)); HA = np.zeros((12, 6, NB)); ts = time.time(); per = None
    for l in range(12):
        X, y, w, e = D[l]; r = np.array([(w * (y > k)).sum() for k in range(6)]) / w.sum(); wk = (1 / r) / (1 / r).sum()
        n = nt if per is None else int(max(16, min(nt, (budget - (time.time() - ts)) / (12 - l) / per))); n = (n + 3) // 4 * 4
        par = np.array([18, 100, mtry, 50000, evfrac, 0.7, *wk, 1], np.float32); t = time.time()
        h = L.forest_train(ptr(X, P8), len(y), X.shape[1], ptr(y, P8), ptr(w, PF), ptr(e, PI), int(max(d[3].max() for d in D if d is not None)) + 1, n, ptr(par, PF), seed + l, NTH); fs.append(h)
        P = np.empty((len(y), 6), np.float32); c = np.empty(len(y), np.float32); L.forest_oob(h, ptr(X, P8), len(y), ptr(e, PI), ptr(P, PF), ptr(c, PF), NTH); m = c > 0
        HP[l], HA[l] = hists(P[m], y[m], w[m]); per = (time.time() - t) / n; D[l] = None
        log(tag, 'lead', l, 'rows', len(y), 'trees', n, '%.1fs' % (time.time() - t), 'oob csi %.4f' % best(HP[l], HA[l])[0].mean())
    J, th, U = best(HP.sum(0), HA.sum(0)); log(tag, 'OOB pooled', J.round(4), 'mean %.4f' % J.mean(), 'cut', th)
    return (VP * 12)(*fs), J, th, U

def collect(R):
    D = []
    for l in range(12):
        D.append([np.concatenate([r[l][j] for r in R]) for j in range(4)])
        for r in R: r[l] = None
    return D

def split(X, y, w, cnt, e):
    c = np.r_[0, np.cumsum(cnt)]
    return [(X[c[l]:c[l + 1]].copy(), y[c[l]:c[l + 1]].copy(), w[c[l]:c[l + 1]].copy(), np.full(cnt[l], e, np.int32)) for l in range(12)]

def main():
    L = build_lib(); log('compiled; features', L.nfeat(), L.lindim())
    seqs = load_sequences(TRAIN + '/train'); dev = load_sequences(TRAIN + '/dev'); val = []
    if HOLD:   # development estimate: 48 random training events plus all dev windows are kept out of every fit
        full = [i for i in range(len(seqs)) if len(seqs[i]) == 49]; hv = set(np.random.default_rng(123).permutation(full)[:48].tolist())
        val = [(seqs[i][s:s + 25]) for i in sorted(hv) for s in (0, 12, 24)] + dev; seqs = [s for i, s in enumerate(seqs) if i not in hv]
    else: seqs = seqs + dev
    jobs = [(i, s) for i in range(len(seqs)) for s in range(0, len(seqs[i]) - 24, CFG['stride'])]
    MV = dict(zip(jobs, pmap(lambda j: motion_of(L, window(seqs, j)), jobs))); log('sequences', len(seqs), 'windows', len(jobs), 'motion done')
    fold = {int(i): int(f) for i, f in zip(np.random.default_rng(9).permutation(len(seqs)), np.arange(len(seqs)) % NF)}
    lm = fit_ridge(L, seqs, jobs, MV, fold); log('ridge done')
    D = collect(pmap(lambda a: split(*rows(L, window(seqs, a[1]), MV[a[1]], CFG['rate'], 77 + a[0], lm=lm[fold[a[1][0]]], cap=250000)[:4], a[1][0]), list(enumerate(jobs)))); log('tree rows', sum(len(d[1]) for d in D))
    del seqs, MV
    fs, J, th, U = fit_forests(L, D, CFG['trees'], CFG['t1'], 60, 1, 'forest', 0.55); del D
    uw = (1 + J) / U; uw = (uw / uw.sum()).astype(np.float32); th = th.astype(np.float32)
    if HOLD:
        HP = np.zeros((12, 6, NB)); HA = HP.copy(); CT = np.zeros((6, 3)); lk = threading.Lock(); se = [0.0, 0]
        def ev(w):
            w = np.ascontiguousarray(w); hp = np.zeros((12, 6, NB)); ha = hp.copy(); o = np.zeros((12, 384, 384), np.uint8); y = w[13:]
            L.forecast(ptr(w[:13], P8), None, fs, lm[NF], ptr(th, PF), ptr(uw, PF), ptr(o, P8), ptr(y, P8), NB, ptr(hp, PD), ptr(ha, PD))
            with lk:
                HP[:] += hp; HA[:] += ha; se[0] += ((o.astype(np.float32) - y) ** 2).sum() / 65025; se[1] += y.size
                for k, t in enumerate(THR): a = o >= t; b = y >= t; h = (a & b).sum(); CT[k] += [h, b.sum() - h, a.sum() - h]
        pmap(ev, val); log('holdout CSI-M by lead', ' '.join('%.4f' % best(HP[l], HA[l], 0)[0].mean() for l in range(12)))
        c = CT[:, 0] / (CT.sum(1) + 1e-4); log('holdout output', c.round(4), 'CSI-M %.4f' % c.mean(), 'MSE %.5f' % (se[0] / se[1])); return
    files = sorted(glob.glob(TEST + '/input/*.npy')); os.makedirs(OUT, exist_ok=True)
    def fc(f):
        a = np.ascontiguousarray(np.load(f)); o = np.zeros((12, 384, 384), np.uint8)
        L.forecast(ptr(a, P8), None, fs, lm[NF], ptr(th, PF), ptr(uw, PF), ptr(o, P8), None, NB, None, None)
        np.save(os.path.join(OUT, os.path.basename(f)), o)
    pmap(fc, files); log('done', len(files))

if __name__ == '__main__':
    main()
