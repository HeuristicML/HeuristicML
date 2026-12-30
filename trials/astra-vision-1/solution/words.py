"""Lexical preprocessing. Build all vocabularies from the supplied text.
Use the original algorithm mode of Porter stemming, not any corpus or
statistically trained NLP tools.
"""
import re
from collections import Counter
import numpy as np
from scipy import sparse


def tokens(text,stem=False):
    ws=[re.findall(r'\w+',s.lower()) for s in text]
    if stem:
        from nltk.stem import PorterStemmer
        p=PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)
        voc={s for t in ws for s in t}
        stems={s:p.stem(s) for s in voc}
        ws=[[stems[s] for s in t] for t in ws]
    return ws

def bag(toks,mincnt,maxfrac):
    counts=Counter(s for t in toks for s in set(t))
    vocab=sorted(w for w,c in counts.items() if mincnt<=c<=maxfrac*len(toks))
    df=np.array([counts[w] for w in vocab],'f')
    ids={s:i for i,s in enumerate(vocab)}
    I=[];J=[]
    for i,t in enumerate(toks):
        for w in t:
            if w in ids:
                I.append(i); J.append(ids[w])
    X=sparse.coo_matrix((np.ones(len(J),'f'),(I,J)),shape=(len(toks),len(vocab))).tocsr()
    return X,df

def mapping(y,n=None,m=None):
    if n is None:n=y.max()+1
    if m is None:m=len(y)
    return sparse.csr_matrix((np.ones(len(y),'f'),(y,np.arange(len(y)))),shape=(n,m))

def norm(x,p=1.):
    if p==0:return x
    return x/np.maximum(1.e-12,np.einsum('ij,ij->i',x,x))[:,None]**(.5*p)

def snorm(X,p=1.):
    if p==0:return X
    l=X.multiply(X).sum(1).A1
    return X.multiply(np.maximum(l,1e-12)[:,None]**(-.5*p)).tocsr()

class Corpus:
    def __init__(self,text,mincnt=1,maxfrac=1.,stem=False):
        self.toks=tokens(text,stem)
        self.X,self.df=bag(self.toks,mincnt,maxfrac)
        self.idf=np.log(len(self.toks)/self.df)
