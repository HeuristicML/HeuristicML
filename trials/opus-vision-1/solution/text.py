"""Caption normalisation and sparse n-gram features."""
import re, numpy as np, scipy.sparse as sp
from collections import Counter
from nltk.stem.porter import PorterStemmer
_st = PorterStemmer(); _c = {}
def stem(w):
    if w not in _c: _c[w] = _st.stem(w)
    return _c[w]
def tokens(s): return [stem(w) for w in re.findall(r"[a-z0-9]+", s.lower().replace("'s", ' ').replace("'", ''))]
def grams(t, n=2, skip=False):
    o = list(t)
    if n >= 2: o += [a + '_' + b for a, b in zip(t[:-1], t[1:])]
    if skip: o += [a + '*' + b for a, b in zip(t[:-2], t[2:])]
    return o
class Vocab:
    def __init__(s, toks, min1=5, min2=10, n=2, skip=False):
        s.n, s.skip = n, skip; df = Counter(g for t in toks for g in set(grams(t, n, skip)))
        s.words = sorted(g for g, c in df.items() if c >= (min2 if ('_' in g or '*' in g) else min1)); s.ix = {w: i for i, w in enumerate(s.words)}
        N = len(toks); s.df = np.array([df[w] for w in s.words], float); s.idf = np.log(N / s.df)
    def counts(s, toks):
        r, c, v = [], [], []
        for i, t in enumerate(toks):
            for g, m in Counter(grams(t, s.n, s.skip)).items():
                j = s.ix.get(g)
                if j is not None: r.append(i); c.append(j); v.append(1.0)
        return sp.csr_matrix((np.array(v, np.float32), (r, c)), shape=(len(toks), len(s.words)))
def recalls(S, own, detail=False):
    """six recalls for score matrix S (images x captions)"""
    nI, nC = S.shape; own = np.asarray(own); tr = S[own, np.arange(nC)]
    r_c = (S > tr[None]).sum(0); order = np.argsort(-S, 1, kind='stable')[:, :10]; hit = own[order] == np.arange(nI)[:, None]
    a = [100 * hit[:, :k].any(1).mean() for k in (1, 5, 10)]; b = [100 * (r_c < k).mean() for k in (1, 5, 10)]
    return (np.mean(a + b), a + b)
def fmt(r): return '%.2f | i2t %.1f %.1f %.1f | t2i %.1f %.1f %.1f' % ((r[0],) + tuple(r[1]))
