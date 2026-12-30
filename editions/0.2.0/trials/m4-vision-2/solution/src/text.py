"""Bag-of-words text features (rule-based Porter stemming, TF-IDF)."""
import re, json
import numpy as np
from scipy import sparse
from nltk.stem import PorterStemmer

TOKEN = re.compile(r"[a-z]+|\d+")
_ps = PorterStemmer()


def tokenize(c, stem=True):
    out = []
    for t in TOKEN.findall(c.lower()):
        if t.isdigit():
            t = "#num"
        out.append(_ps.stem(t) if stem else t)
    return out


class TextVocab:
    def __init__(self, min_uni=2, min_bi=3, stem=True, idf_power=1.0):
        self.min_uni = min_uni
        self.min_bi = min_bi
        self.stem = stem
        self.idf_power = idf_power

    def fit(self, caps):
        cu, cb = {}, {}
        for c in caps:
            t = tokenize(c, self.stem)
            for w in t:
                cu[w] = cu.get(w, 0) + 1
            for a, b in zip(t[:-1], t[1:]):
                cb[a + "_" + b] = cb.get(a + "_" + b, 0) + 1
        self.vocab = {}
        for w, n in sorted(cu.items()):
            if n >= self.min_uni:
                self.vocab[w] = len(self.vocab)
        for w, n in sorted(cb.items()):
            if n >= self.min_bi:
                self.vocab[w] = len(self.vocab)
        self.idf = None
        return self

    def transform(self, caps, fit_idf=False):
        rows, cols, vals = [], [], []
        df = None
        if fit_idf or self.idf is None:
            df = np.zeros(len(self.vocab), np.float64)
        for i, c in enumerate(caps):
            t = tokenize(c, self.stem)
            cnt = {}
            for w in t:
                j = self.vocab.get(w)
                if j is not None:
                    cnt[j] = cnt.get(j, 0) + 1
            for a, b in zip(t[:-1], t[1:]):
                j = self.vocab.get(a + "_" + b)
                if j is not None:
                    cnt[j] = cnt.get(j, 0) + 1
            for j, n in cnt.items():
                rows.append(i); cols.append(j); vals.append(1.0 + np.log(n))
                if df is not None:
                    df[j] += 1
        n = len(caps)
        if df is not None:
            self.idf = ((np.log((n + 1.0) / (df + 1.0)) + 1.0) ** self.idf_power).astype(np.float32)
            self.n_fit = n
        vals = np.asarray(vals, np.float32) * self.idf[np.asarray(cols)]
        Y = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(self.vocab)), dtype=np.float32)
        nrm = np.sqrt(np.asarray(Y.multiply(Y).sum(1)).ravel())
        Y = sparse.diags(1.0 / np.maximum(nrm, 1e-9)) @ Y
        return Y.tocsr()


def load_caps(split_dir):
    return json.load(open(split_dir + "/input/captions.json"))
