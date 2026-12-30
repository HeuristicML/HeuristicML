"""Learn to link captions. Term and neighborhood comparisons use both
literal overlap and associations estimated from sets of captions in the
labeled pool. The resulting affinity matrix estimates co-reference on a
shortlist and is zero off that shortlist.
"""
import ctypes as ct
import numpy as np
import scipy.linalg as la
from words import Corpus,norm,snorm,mapping

_lib=ct.CDLL('./sim.so')
_lib.terms.restype=None
_lib.neighborhood.restype=None

def ptr(x):
    assert x.flags.c_contiguous and x.itemsize==4
    return ct.c_void_p(x.ctypes.data)

def gram(X):return X@X.T

def cap_sem(c,y,mincnt=9,idf=.67,reg=2.):
    # Generalized Rayleigh quotient: cross-caption covariance within
    # an image vs regularized marginal covariance. Subtract the self
    # terms C and divide by 4 to average over the other descriptions.
    mask=c.df>=mincnt
    W=c.X[:,mask]
    W.data**=.6
    X=snorm(W.multiply((c.idf[mask]**idf)[None]).tocsr(),.7)
    X*=np.sqrt(len(c.toks)/X.multiply(X).sum())
    xa=X[:len(y)]; Z=X[len(y):]
    u=np.asarray(xa.mean(axis=0)).ravel()
    B=mapping(y)@xa
    C=(xa.T@xa).toarray()-len(y)*np.outer(u,u)
    D=.25*((B.T@B).toarray()-float(5*len(y))*np.outer(u,u)-C)
    C.flat[::len(C)+1]+=reg
    s,V=la.eigh(D,C,driver='gvd',overwrite_a=True,overwrite_b=True,check_finite=False)
    k=s>.07
    V=V[:,k].copy()
    return s[k],Z@V-u@V,V,mask

def lexical_similarity(c,nt):
    X=c.X[nt:]
    X.data**=.4
    X=snorm(X.multiply((c.idf**.55)[None]).tocsr())
    return gram(X).toarray()

def lexical_stats(c,y,V=None,mask=None):
    W=c.X[:len(y)].sign().tocsr()
    total=np.asarray(W.sum(0)).ravel()
    q=(mapping(y)@W).tocsr()
    same=q.multiply(q).sum(0).A1-total
    prob=c.df/len(c.toks)
    # estimated repeatability / predictability of a word given that it was seen
    rel=(same/4+1.5)/(total+9)
    dist=np.maximum(0,np.log(rel/prob))
    out=[c.idf,dist,rel]
    if V is not None:
        n=len(total)
        J=(gram(q.T)-gram(W.T)).toarray().astype('f',order='C',copy=False)
        V2=np.zeros_like(J)
        # use co-occurrence within a caption as well
        J+=.65*gram(W.T).toarray()
        V2[mask[:,None]&mask]=gram(norm(V)).ravel()
        for i in range(0,n,512):
            expected=total[i:i+512,None]*total*(4.65/len(y))
            J[i:i+512]=np.log((J[i:i+512]+1.7)/(expected+1.7))
        out+=[J,V2]
    return out

def features(c,y,ai,bi,V=None,mask=None):
    f=lexical_stats(c,y,V,mask)
    W=c.X[len(y):].tocsr()
    nf=15 if V is None else 34
    out=np.empty((len(ai),nf),'f')
    args=[ptr(a) for a in f]
    if V is None:args.extend([None,None])
    _lib.terms(len(ai),len(c.df),nf,ptr(W.indptr),ptr(W.indices),ptr(ai),ptr(bi),*args,ptr(out))
    return out

def top(S,k=30):
    n=len(S)
    ii=np.arange(n)[:,None]
    J=np.argpartition(S,-k,axis=1)[:,-k:]
    return np.ascontiguousarray(J[ii,np.argsort(-S[ii,J],axis=1)],dtype='i')

def neighbors(S,ai,bi):
    J=top(S,k=20)
    nf=18
    out=np.empty((len(ai),nf),'f')
    _lib.neighborhood(len(ai),len(S),nf,J.shape[1],ptr(ai),ptr(bi),ptr(S),ptr(J),ptr(out))
    return out

def disjoint(S):
    S=np.ascontiguousarray(S,"f")
    np.fill_diagonal(S,-10)
    return S

def make_pairs(sub,k=42):
    c=Corpus(sub.text,stem=True)
    y=sub.y; nt=len(y)
    s,H,V,mask=cap_sem(c,y)
    A=disjoint(gram(norm(H*s**1.8)))
    B=disjoint(lexical_similarity(c,nt))
    n=len(B)
    Q=A*.51+B*.49
    # Retain an unordered pair if either caption proposes the other.
    jj=top(Q,k)
    del Q
    i=np.arange(n,dtype='i')[:,None]
    ids=np.unique(np.minimum(jj,i)*n+np.maximum(jj,i))
    a=ids//n;b=ids%n
    feats=[features(c,y,a,b,V*s**1.6,mask),neighbors(A,a,b),neighbors(B,a,b)]
    del A,B
    # Additional neighborhood statistics from words that tend to recur
    # across separate descriptions, controlling for their overall frequency.
    _,distinct,rel=lexical_stats(c,y)
    Z=c.X[nt:].sign().tocsr()
    w=(rel+.035)**.3*np.sqrt(distinct+.06)
    repeat=snorm(Z.multiply(w[None]).tocsr())
    content=Z.multiply(np.sqrt(distinct*(distinct>.8))[None]).tocsr()
    for X in (repeat,content):
        mat=disjoint(gram(X).toarray())
        feats.append(neighbors(mat,a,b))
    del mat
    for p in (.7,3.):
        F=norm(H*s**p)
        sim=gram(F)
        feats.append(sim[a,b,None])
    raw=Corpus(sub.text,stem=False)
    feats.append(features(raw,y,a,b))
    feats.append(lexical_similarity(raw,nt)[a,b,None])
    X=np.hstack(feats)
    return a,b,X

def classifier(pairs,n_est=64,seed=323):
    from sklearn.ensemble import ExtraTreesClassifier
    X=np.vstack([p[0] for p in pairs]); y=np.concatenate([p[1] for p in pairs])
    tree=ExtraTreesClassifier(n_estimators=n_est,max_depth=26,min_samples_leaf=13,max_features=.23,bootstrap=False,n_jobs=4,random_state=seed)
    return tree.fit(X,y)

def pair_scores(tree,a,b,X,n=5000):
    v=tree.predict_proba(X)[:,1]
    M=np.zeros((n,n),'f')
    M[a,b]=M[b,a]=v
    return M
