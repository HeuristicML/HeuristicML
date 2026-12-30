"""Corpus-derived features."""
from common import *
import re,collections,functools
from scipy import sparse

@functools.lru_cache(maxsize=None)
def documents(stem=True):
    caps,owners=corpus()
    if stem:
        from nltk.stem.porter import PorterStemmer
        pre=functools.lru_cache(maxsize=None)(PorterStemmer(mode=PorterStemmer.MARTIN_EXTENSIONS).stem)
    else:
        pre=lambda x:x
    return [[pre(w) for w in re.findall(r'[^\W_]+',s.lower())] for s in caps],owners

def counts(terms,min_df=1):
    cnt=collections.Counter(t for v in terms for t in set(v))
    voc={x:i for i,(x,n) in enumerate(sorted(cnt.items(),key=lambda p:(-p[1],p[0]))) if n>=min_df}
    i,j=[],[]
    for k,v in enumerate(terms):
        js=[voc[t] for t in v if t in voc]
        j.extend(js);i.extend([k]*len(js))
    X=sparse.csr_matrix((np.ones(len(i),'f'),(i,j)),shape=(len(terms),len(voc)))
    return X,voc

@functools.lru_cache(maxsize=None)
def features(stem=True,min_df=1,ngram=1):
    docs,own=documents(stem)
    if isinstance(ngram,int):terms=docs if ngram==1 else [list(zip(*(d[i:] for i in range(ngram)))) for d in docs]
    elif ngram[0]=='c':
        k=int(ngram[1:]);terms=[[s[i:i+k] for w in doc for s in ['#'+w+'#'] for i in range(len(s)-k+1)] for doc in docs]
    else:raise ValueError(ngram)
    return counts(terms,min_df)

def word_vectors(min_df=12,exp=.45,do_norm=True,tf=0.,**kw):
    X,_=features(min_df=min_df,**kw)
    X=X.copy();X.data**=tf
    f=np.asarray((X>0).sum(axis=0),dtype='f').ravel()
    w=(np.log(X.shape[0]/f))**exp
    X=X.multiply(w).tocsr()
    if do_norm:X=X.multiply(np.asarray(X.multiply(X).sum(1)).clip(1e-8)**-.5).tocsr()
    return X
