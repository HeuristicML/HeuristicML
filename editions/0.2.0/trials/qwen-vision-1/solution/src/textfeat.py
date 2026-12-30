import re, numpy as np, json
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

_tok = re.compile(r"[a-z]+")
def tokenize(s):
    return _tok.findall(s.lower())

def build_vectorizer(caps, min_df=3, ngram=(1,2), max_features=40000):
    v=TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=True,
                      min_df=min_df, ngram_range=ngram, sublinear_tf=True,
                      norm='l2', max_features=max_features)
    v.fit(caps)
    return v

def transform(v, caps):
    return v.transform(caps).astype(np.float32)
