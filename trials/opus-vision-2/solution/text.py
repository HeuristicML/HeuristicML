"""Caption representation: stemmed uni-grams and a latent space from between-/within-picture scatter (generalised eigenproblem)."""
import re, collections
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
from nltk.stem.porter import PorterStemmer
_ps = PorterStemmer(); _memo = {}
def stem(w):
    if w not in _memo:
        _memo[w] = _ps.stem(w)
    return _memo[w]
def toks(s):
    return [stem(x) for x in re.findall(r"[a-z]+|[0-9]+", s.lower().replace("'s", ""))]

def bigrams(t):
    return list(t) + [a + '_' + b for a, b in zip(t, t[1:])]

def char_grams(s):
    """character 4-grams inside words (robust to inflection and misspelling)"""
    o = []
    for w in re.findall(r"[a-z]+|[0-9]+", s.lower()):
        w = '<' + w + '>'; o += [w[i:i + 4] for i in range(max(1, len(w) - 3))]
    return o

class Vocab:
    def __init__(self, T, mindf=3, maxv=4000, power=0.5):
        df = collections.Counter(g for x in T for g in set(x))
        self.words = [g for g, c in sorted(df.items(), key=lambda z: (-z[1], z[0]))[:maxv] if c >= mindf]
        self.ix = {g: i for i, g in enumerate(self.words)}
        self.idf = np.log(len(T) / np.array([df[g] for g in self.words]))
        self.power = power
    def __call__(self, T):
        r, c = [], []
        for i, x in enumerate(T):
            for g in sorted(set(x)):
                if g in self.ix:
                    r.append(i); c.append(self.ix[g])
        X = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(T), len(self.words)))
        return sp.csr_matrix(X @ sp.diags(self.idf ** self.power))

def latent_space(X, own, lam=4.0, dim=600):
    """directions maximising between-picture over within-picture caption scatter; the within scatter becomes the identity"""
    n = own.max() + 1; q = len(own) / n
    M = sp.csr_matrix((np.ones(len(own)) / q, (own, np.arange(len(own)))), shape=(n, len(own)))
    mean = np.asarray(X.mean(0)).ravel(); mb = M @ X
    Tt = np.asarray((X.T @ X).todense()) / X.shape[0] - np.outer(mean, mean)
    Bb = np.asarray((mb.T @ mb).todense()) / n - np.outer(mean, mean)
    W = (Tt - Bb) * q / (q - 1); B = Bb - W / q
    Lc = np.linalg.cholesky(W + lam * np.trace(W) / len(W) * np.eye(len(W)))
    A = sl.solve_triangular(Lc, B, lower=True); A = sl.solve_triangular(Lc, A.T, lower=True); A = (A + A.T) / 2
    dim = min(dim, len(A))
    w, U = sl.eigh(A, subset_by_index=[len(A) - dim, len(A) - 1]); w = w[::-1]; U = U[:, ::-1]
    return mean, sl.solve_triangular(Lc, U, lower=True, trans='T'), np.maximum(w, 1e-9)
