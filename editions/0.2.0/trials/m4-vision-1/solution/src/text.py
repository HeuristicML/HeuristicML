"""Bag-of-words text processing (counts, TF-IDF, LSA)."""
import re, numpy as np
from scipy import sparse
from nltk.stem import PorterStemmer

_ps = PorterStemmer()
_cache = {}
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(s, stem=True):
    toks = TOKEN.findall(s.lower())
    if stem:
        out = []
        for t in toks:
            v = _cache.get(t)
            if v is None:
                v = _cache[t] = _ps.stem(t)
            out.append(v)
        return out
    return toks


class Vectorizer:
    def __init__(self, min_df=2, use_bigrams=True, stem=True, sublinear=True):
        self.min_df = min_df
        self.use_bigrams = use_bigrams
        self.stem = stem
        self.sublinear = sublinear

    def fit(self, caps):
        df = {}
        for c in caps:
            for t in set(self._terms(c)):
                df[t] = df.get(t, 0) + 1
        self.vocab = {t: i for i, t in enumerate(sorted(t for t, d in df.items() if d >= self.min_df))}
        n = len(caps)
        self.idf = np.zeros(len(self.vocab), np.float32)
        for t, i in self.vocab.items():
            self.idf[i] = np.log((1.0 + n) / (1.0 + df[t])) + 1.0
        return self

    def _terms(self, c):
        toks = tokenize(c, self.stem)
        if self.use_bigrams:
            toks = toks + [toks[i] + '_' + toks[i + 1] for i in range(len(toks) - 1)]
        return toks

    def transform(self, caps):
        indptr = [0]
        indices, data = [], []
        for c in caps:
            cnt = {}
            for t in self._terms(c):
                j = self.vocab.get(t)
                if j is not None:
                    cnt[j] = cnt.get(j, 0) + 1
            for j, v in cnt.items():
                indices.append(j)
                data.append((1.0 + np.log(v)) if self.sublinear else float(v))
            indptr.append(len(indices))
        X = sparse.csr_matrix((np.asarray(data, np.float32), np.asarray(indices, np.int32),
                               np.asarray(indptr, np.int32)), shape=(len(caps), len(self.vocab)))
        X = X.multiply(self.idf[None, :]).tocsr()
        nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
        nrm[nrm == 0] = 1.0
        X = X.multiply(1.0 / nrm[:, None]).tocsr()
        return X
