import numpy as np, re
from scipy import sparse
from collections import Counter
from nltk.stem import PorterStemmer
F=np.float32


def tokens(captions,stem=True):
    tokens=[re.findall('[a-z]+',c.lower()) for c in captions]
    if not stem:return tokens
    porter=PorterStemmer()
    stems={w:porter.stem(w) for w in sorted(set(z for c in tokens for z in c))}
    return [[stems[w] for w in c] for c in tokens]


def incidence(seq,n,mincount=1):
    freq=Counter(w for c in seq[:n] for w in sorted(set(c)))
    wl=[w for w,num in freq.most_common() if num>=mincount]
    idx={w:i for i,w in enumerate(wl)}
    r,c=zip(*[(j,idx[w]) for j,s in enumerate(seq) for w in sorted(set(s)) if w in idx])
    return sparse.csr_matrix((np.ones(len(r),dtype=F),(r,c)),shape=(len(seq),len(idx))),np.array(wl)


def grouping(owners):
    return sparse.csr_matrix((np.full(len(owners),.2,dtype=F),(owners,np.arange(len(owners)))),shape=(len(owners)//5,len(owners)))


def mul(a,s):return a.multiply(s).tocsr()


def unit(x,p=1):return x/np.maximum(1e-8,np.einsum('ij,ij->i',x,x)[:,None])**(.5*p)


def row(x):return np.asarray(x).ravel().astype(F)


def rowsums(x):return row(x.sum(axis=1))


def lens(x):return rowsums(x.multiply(x))


def normed(x,p=1.):return mul(x,(np.maximum(lens(x),1e-8)**(-.5*p))[:,None])

class Corpus:
    def __init__(self,caps,owners):
        self.raw=tokens(caps,False)
        self.stem=tokens(caps)
        self.g=grouping(owners)
        self.n=n=len(owners)//5
        self.owners=owners
        self.count=5*n
        self.V,self.w=self.matrix()
    def matrix(self,style='st',mc=1):
        if style=='st': return incidence(self.stem,self.count,mc)
        if style=='raw':return incidence(self.raw,self.count,mc)
        if style=='pair':return incidence([['|'.join(ws[j:j+2]) for j in range(len(ws)-1)] for ws in self.stem],self.count,mc)
        if style=='char':return incidence([[w[i:i+4] for w in seq for i in range(len(w)-3)] for seq in self.raw],self.count,mc)
        raise Exception(style)
    def stats(self,A):
        Y=self.g@A[:self.count]
        freq=row(Y.mean(0)); freq=freq.clip(1e-8)
        cross=row(Y.multiply(Y).mean(0))
        cc=np.maximum(.002,((cross/freq)-.2)/.8-freq)
        return freq,cc
    def weighted(self,A,idf=.35,cons=.0,normalize=0.,floor=.0002):
        f,cc=self.stats(A)
        wt=(f+floor)**(-idf)*cc**cons
        B=mul(A,wt)
        if normalize:B=normed(B,normalize)
        return self.scale(B)
    def scale(self,B):
        Y=self.g@B[:self.count]
        ybar=row(Y.mean(0))
        std=np.sqrt(lens(Y).mean()-ybar@ybar)
        return B.astype(F)*F(1./std)
