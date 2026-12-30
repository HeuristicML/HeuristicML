import numpy as np
from scipy import sparse
from words import tokens,bag,snorm,mapping
from model import Predictor
import scipy.linalg as la

def capcov(W):
    u=W.mean(0).A.ravel()
    return (W.T@W).toarray()-float(W.shape[0])*np.outer(u,u)

def direct(D,B):
    h,V=la.eigh(D,B,driver='gvd',overwrite_a=True,overwrite_b=True,check_finite=False)
    return np.maximum(h,0)**.5,V



# Channel weights (relative RMS), term frequency threshold and exponent of IDF
TEXT=(('stem',1.,7,1.16),('two',.49,38,.9),('chars',.33,130,1.04),('where',.24,96,.82))

def variant(kind,stems,raw):
    if kind=='stem':return stems
    if kind=='two':return [list(zip(t,t[1:])) for t in stems]
    if kind=='chars':return [[('^'+w+'$')[i:i+3] for w in t for i in range(len(w))] for t in raw]
    if kind=='where':return [[(int(i*3/(len(t)+1)),w) for i,w in enumerate(t)] for t in stems]
    raise ValueError(kind)

def channels(sub,spec=TEXT,tf=.65):
    stems=tokens(sub.text,True);raw=tokens(sub.text)
    n=0
    for kind,w,th,exp in spec:
        # Bound memory for the large eigenproblem
        terms=variant(kind,stems,raw)
        X,df=bag(terms,round(th*(len(raw)/35000)),.94)
        if n+X.shape[1]>5500:
            keep=np.argsort(-df,kind='stable')[:5500-n];df=df[keep];X=X[:,keep]
        n+=len(df)
        X.data**=tf
        idf=np.log(len(raw)/df)
        X=X.multiply((idf**exp)[None]).tocsr()
        X*=w*np.sqrt(1./X.multiply(X).sum())
        yield X,df
        if n>=5500:break

class Language:
    def __init__(self,sub,spec=TEXT,cnorm=.18,tnorm=.30,theta=.90):
        self.sub=sub
        ch=list(channels(sub,spec))
        self.nword=ch[0][0].shape[1]
        self.df=np.concatenate([v[1] for v in ch])
        X=sparse.hstack([a for a,_ in ch],format='csr')
        X=snorm(X,cnorm)
        self.W=X[:len(sub.y)]
        self.Z=snorm(X[len(sub.y):])
        T=(mapping(sub.y)@self.W).tocsr()
        T.data**=theta
        T=snorm(T,tnorm)
        T=T.toarray()
        T/=np.sqrt(np.einsum('ij,ij->',T,T)/len(T))
        T-=T.mean(0)
        self.T=T
    def fit(self,K,ridge=.86,r=1.64,alpha=.32,p=3.4):
        """Partial-dual regularized CCA via a symmetric eigenproblem.

        T = centered training text representation, one row per image.
        K0 = training block of visual Gram matrix. Eliminating the image
        loadings gives the text problem D V = M V diag(h^2), with

          D = T.T @ K0 @ inv(K0 + lam I) @ T.

        M is the text scatter with a ridge term. Instead of using only
        between-image scatter, blend in (trace-matched) scatter of single
        captions. This discounts directions with high paraphrase noise.
        Emphasize the strong canonical directions by a power of h. The
        exponent is one lower for images to account for the h implicit in
        regressing text coordinates on images.
        """
        T=self.T
        sc=len(T)/6000
        lam=ridge*sc**.5
        model=Predictor(K,len(T),lam)
        C=T.T@T;X=model.regress(T)
        D=C-lam*(T.T@model.coef)
        H=capcov(self.W)
        M=(1-alpha)*C+H*(alpha*np.trace(C)/np.trace(H))
        M.flat[::len(M)+1]+=r*sc
        del C,H
        h,V=direct(D,M)
        self.ridge_predictions=X
        self.A=(X@V)*h**(p-1)
        self.tproj=V*h**p
        self.B=self.Z@self.tproj
        self.B-=self.B.mean(0)
        return self.A,self.B
