"""Sentence-level lexical selection: closed-form ridge regression from source words/bigrams to target-word presence."""
import sys, collections, numpy as np, scipy.sparse as sp, scipy.linalg as sl, time
d, sets = sys.argv[1], sys.argv[2].split(',')
NU, NB, NTG, LAM = [float(x) for x in (sys.argv[3].split(',') if len(sys.argv) > 3 else '12000,4000,8000,20'.split(','))]
NU, NB, NTG = int(NU), int(NB), int(NTG)
NBG = int(sys.argv[4]) if len(sys.argv) > 4 else 8000  # target bigrams modelled jointly
t0 = time.time()
rd = lambda p: [l.split() for l in open(p, encoding='utf-8').read().split('\n')[:-1]]
S, T = rd(d + '/tr.de'), rd(d + '/tr.en')
cu = collections.Counter(w for s in S for w in set(s)); cb = collections.Counter(b for s in S for b in set(zip(s, s[1:]))); ct = collections.Counter(w for s in T for w in set(s))
fu = [w for w, c in cu.most_common(NU) if c >= 3]; fb = [w for w, c in cb.most_common(NB) if c >= 5]; tv = [w for w, c in ct.most_common(NTG) if c >= 5]
fi = {w: i + 1 for i, w in enumerate(fu)}; fi.update({b: i + 1 + len(fu) for i, b in enumerate(fb)}); ti = {w: i for i, w in enumerate(tv)}
cb2 = collections.Counter(b for s in T for b in set(zip(['<s>'] + s, s + ['</s>']))); bv = [b for b, c in cb2.most_common(NBG) if c >= 5]; bi = {b: i + len(tv) for i, b in enumerate(bv)}
def feats(C):
    I, J = [], []
    for k, s in enumerate(C):
        f = {0}; f.update(fi[w] for w in s if w in fi); f.update(fi[b] for b in zip(s, s[1:]) if b in fi)
        I.extend([k] * len(f)); J.extend(f)
    return sp.csr_matrix((np.ones(len(I), np.float32), (I, J)), shape=(len(C), len(fi) + 1))
def targets(C):
    I, J = [], []
    for k, s in enumerate(C):
        f = {ti[w] for w in s if w in ti}; f.update(bi[b] for b in zip(['<s>'] + s, s + ['</s>']) if b in bi); I.extend([k] * len(f)); J.extend(f)
    return sp.csr_matrix((np.ones(len(I), np.float32), (I, J)), shape=(len(C), len(tv) + len(bv)))
X, Y = feats(S), targets(T)
G = (X.T @ X).toarray().astype(np.float32); C = np.asarray((X.T @ Y).todense(), dtype=np.float32, order='F')
G[np.arange(1, G.shape[0]), np.arange(1, G.shape[0])] += LAM; G[0, 0] += 0.01
c = sl.cho_factor(G, lower=True, overwrite_a=True, check_finite=False); W = sl.cho_solve(c, C, overwrite_b=True, check_finite=False)
sys.stderr.write('dwl features %d targets %d solved %.1fs\n' % (X.shape[1], len(tv), time.time() - t0))
prior = np.asarray(Y.mean(0)).ravel(); lo = lambda p: np.log(p / (1 - p))
with open(d + '/dwl.vocab', 'w', encoding='utf-8') as f:
    for w, p in zip(tv, prior): f.write('%s\t%.6f\n' % (w, lo(p)))
with open(d + '/dwl2.vocab', 'w', encoding='utf-8') as f:
    for w, p in zip(bv, prior[len(tv):]): f.write('%s %s\t%.6f\n' % (w[0], w[1], lo(p)))
for n in sets:
    Z = feats(rd(d + '/' + n + '.de')); P = np.asarray(Z @ W); eps = np.maximum(prior * 0.02, 2e-5)
    P = np.clip(np.maximum(P, eps), 0, 0.98)
    try:
        R = targets(rd(d + '/' + n + '.en')).toarray(); ll = -(R * np.log(P) + (1 - R) * np.log(1 - P)).sum(1).mean(); l0 = -(R * np.log(prior) + (1 - R) * np.log(1 - prior)).sum(1).mean()
        sys.stderr.write('%s presence log-loss %.3f prior %.3f\n' % (n, ll, l0))
    except FileNotFoundError: pass
    L = lo(P).astype(np.float32); L[:, :len(tv)].tofile(d + '/dwl.' + n + '.bin'); (L[:, len(tv):] - 0.7 * lo(prior[len(tv):]).astype(np.float32)).tofile(d + '/dwl2.' + n + '.bin')
sys.stderr.write('dwl done %.1fs\n' % (time.time() - t0))
