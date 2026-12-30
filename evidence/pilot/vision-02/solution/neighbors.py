"""Estimate whether two queries describe the same photograph, from text only."""
import numpy as np
import scipy.sparse as sp
from scipy import linalg
from sklearn.ensemble import ExtraTreesClassifier
from corpus import *
from linear import inv


def gramcos(M):
    A=normed(M)
    return (A@A.T).toarray()

def semantics(c):
    # use other known caption sets as aligned corpora
    A=c.matrix(mc=10)[0]
    V=c.weighted(A,idf=.32)
    T=V[:c.count]; q=V[c.count:].toarray();Z=(c.g@T).toarray()
    m=Z.mean(0);Z-=m;q-=m
    G=Z.T@Z
    N=(T.T@T).toarray()*.2-c.n*m[:,None]*m[None,:]
    a=q@inv(N,4.5)
    f=a@G
    base=(f@a.T)
    scale=(base.diagonal().copy().clip(1e-6))**(-.5)
    S=base*scale[None,:]*scale[:,None]
    # convert fitted output to expected centered binary term counts
    pred=(f-.25*a@(N-G))/np.asarray(V.max(axis=0).toarray()).clip(1e-6)
    return S,(pred,A,row(A[:c.count].mean(0)))

def tfidf(seq,count,ex=1.45):
    B,_=incidence(seq,len(seq),1)
    U=B[count:]; freq=(rowsums(B.T)+1.)/len(seq);fr=(rowsums(U.T)+1.)/U.shape[0]
    return mul(U,(-np.log(.5*(freq+fr)))**ex)

def feats(c,k=23):
    raw=c.raw[c.count:]; stem=c.stem[c.count:]
    n=len(raw)
    X,voc=incidence(c.stem,len(c.stem))
    fr,cc=c.stats(X)
    Q=X[c.count:]
    pool=rowsums(Q.T)
    cnt=fr*c.count
    idf=-np.log((fr+1e-5)*.6+.4*(pool+.8)/n)
    # shrink repeatability for rare words
    reliab=(cc*cnt+2.)/(cnt+14.)
    scored=mul(Q,idf**1.18*reliab**.35)
    S1=gramcos(scored)
    S2,ctxt=semantics(c)
    # suffixes, spelling variants
    subs=[[w[i:i+4] for w in seq for i in range(len(w)-3)] for seq in raw]
    chars=tfidf(subs, 0,1.)
    S3=gramcos(chars)
    S=.44*S1+.4*S2+.16*S3
    np.fill_diagonal(S,-1.)
    nei=np.argpartition(-S,k,axis=1)[:,:k].copy()
    rowind=np.arange(n)[:,None]
    nei=np.take_along_axis(nei,np.argsort(-S[rowind,nei],axis=1),axis=1)
    code=np.unique(np.minimum(rowind,nei)*n+np.maximum(rowind,nei))
    i=(code//n).astype(np.int32); j=(code%n).astype(np.int32)
    f=[]
    def both(u,w=None):
        if w is None:u,w=u[i],u[j]
        f.extend([np.minimum(u,w),np.maximum(u,w)])
    def overlap(U,full=False,normal=True):
        sq=lens(U)
        dot=row(U[i].multiply(U[j]).sum(axis=1))
        f.append(dot)
        if normal:
            f.append(dot/np.maximum(1e-6,np.sqrt(sq[i]*sq[j])))
        if full:
            both(sq)
            both(sq[i]-dot,sq[j]-dot)
            f.append(dot/np.maximum(np.minimum(sq[i],sq[j]),1.e-6))
    for t in (S,S1,S2,S3):f.append(t[i,j])
    for t in (S,S1,S2):
        vals=t[rowind,nei]
        d=t[i,j]
        both((vals[i]>d[:,None]+1e-6).sum(1),(vals[j]>d[:,None]+1e-6).sum(1))
        for r in (1,4,11):both(vals[:,r-1])
        both(d-vals[i,3],d-vals[j,3])
        a=sp.csr_matrix((vals[:,:8].ravel(),(np.repeat(np.arange(n),8),nei[:,:8].ravel())),shape=(n,n))
        cn=row(a[i].multiply(a[j]).sum(1));f.append(cn)
        f.append(cn/np.maximum(.01,np.sqrt(lens(a)[i]*lens(a)[j])))
    # Agreement on known terms, names, collocations, and rare words
    overlap(Q,True)
    overlap(mul(Q,idf**1.45),True)
    overlap(scored,True)
    overlap(mul(Q,idf*reliab**.73))
    o=Q[i].multiply(Q[j])
    f.append(row(o.dot(idf*reliab)))
    for val in (idf,reliab,idf*np.sqrt(reliab),1/(1+pool)):
        f.append(mul(o,val).max(1).toarray().ravel())
    overlap(tfidf(c.raw,c.count,1.3),True)
    overlap(chars)
    pairs=[['~'.join(z) for z in zip(q,q[1:])] for q in c.stem]
    overlap(tfidf(pairs,c.count,1.2))
    # skip pairs of content words
    pairs=[[voc[v]+'\t'+voc[z] for t,v in enumerate(ind) for z in ind[t+1:]] for ind in [np.sort(Q.indices[a:b]) for a,b in zip(Q.indptr,Q.indptr[1:])]]
    overlap(tfidf(pairs,0,2.))
    context(c,ctxt,S,i,j,both,f)
    termcompat(c,X,Q,idf,i,j,both,f)
    return np.stack(f,axis=1).astype(F),i,j


def holdout(raw,y,fold):
    cut=(fold*1000,(fold+1)*1000);n=len(y)//5
    # labels are used only for partitioning the visible training set and fitting
    take=(y>=cut[0])&(y<cut[1]);a=np.flatnonzero(~take);b=np.flatnonzero(take)
    r=y[a].copy();r[r>=cut[1]]-=1000
    caps=[raw[j] for j in np.r_[a,b]]
    return Corpus(caps,r),y[b]-cut[0],np.r_[np.arange(cut[0]),np.arange(cut[1],n),np.arange(*cut)]


def graph(raw,y,folds=3,neigh=23,log=lambda *x:None):
    xx=[];yy=[]
    for f in range(folds):
        c,u,_=holdout(raw,y,f)
        X,i,j=feats(c,neigh);xx.append(X);yy.append(u[i]==u[j])
        log('graph sample',f,X.shape,yy[-1].sum())
    clf=ExtraTreesClassifier(n_estimators=90,max_features=14,min_samples_leaf=13,random_state=8421,n_jobs=4)
    clf.fit(np.vstack(xx),np.concatenate(yy))
    log('pair classifier')
    test=Corpus(raw,y); X,i,j=feats(test,neigh)
    p=clf.predict_proba(X)[:,1].astype(F)
    g=np.zeros((5000,5000),dtype=F)
    g[i,j]=p;g[j,i]=p
    log('graph',g.sum()/len(g),p.max())
    return g

def context(c,S,T,i,j,both,f):
    # Matching the *other* words (i.e., beyond the direct overlap). Use a
    # regression from individual bags of words to their siblings' counts.
    pred,A,mu=S
    Q=A[c.count:]
    b=Q[j]-Q[i]
    mask=b.maximum(0);mask.eliminate_zeros(); mask2=(-b).maximum(0);mask2.eliminate_zeros()
    def collect(mat):
        def at(m,r):
            v=m.copy()
            v.data=mat[np.repeat(r,np.diff(m.indptr)),m.indices]
            return row(v.sum(1))
        both(at(mask,i),at(mask2,j))
    std=np.maximum(.00001,pred.std(0))
    z=pred/std
    collect(z)
    collect(z/(1+mu/.1))
    collect(np.log((1+pred/(mu+.0005)).clip(.2,60.)))
    collect(np.maximum(0,z))
    collect(np.minimum(0,z))
    collect(np.log1p(np.maximum(-.6,z*.5)))
    # Compare agreement with surrounding alternative matches. T is the
    # retrieval text affinity; these features do not use image pair truth.
    K=5
    a=np.argpartition(-T,K,axis=1)[:,:K]
    mi=T[np.arange(len(a))[:,None],a]
    prev1=T[i[:,None],a[j]];prev2=T[j[:,None],a[i]]
    same1=mi[j]; same2=mi[i]
    both(np.maximum(0.,prev1).mean(1),np.maximum(0.,prev2).mean(1))
    q1=np.maximum(0.,np.minimum(prev1,same1));q2=np.maximum(0.,np.minimum(prev2,same2))
    both(q1.max(1),q2.max(1))
    both(q1.mean(1),q2.mean(1))


def termcompat(c,X,Q,idf,i,j,both,f):
    # Association / opposition of terms in different sentences.
    Y=c.g@X[:c.count]
    V=(Y.T@Y).toarray(); freq=rowsums(Y.T)
    fre=rowsums(Q.T)
    V-=(X[:c.count].T@X[:c.count]).toarray()*.04
    e=(freq+.22+.04*fre).astype(F)
    # Normalized cross-occurrence (smooth independence estimate)
    # Only per-edge word pairs are needed below.
    B=Q[i]-Q[j]
    a=B.maximum(0);a.eliminate_zeros();a.sort_indices();b=(-B).maximum(0);b.eliminate_zeros();b.sort_indices()
    loc=np.where((np.diff(a.indptr)>0)&(np.diff(b.indptr)>0))[0]
    a=a[loc];b=b[loc];u=np.diff(a.indptr);v=np.diff(b.indptr)
    row=np.repeat(np.arange(len(loc)),u*v)
    start=np.arange(len(row))-np.repeat(np.r_[0,np.cumsum(u*v)[:-1]],u*v)
    w=a.indices[a.indptr[row]+start//v[row]];z=b.indices[b.indptr[row]+start%v[row]]
    expected=e[w]*e[z]/c.n
    obs=V[w,z]*1.25
    coef=(obs-expected)/(np.sqrt(expected)+1.5)
    cosine=obs/np.sqrt(e[w]*e[z]);ratio=np.log((obs+.28)/(expected+.28))
    def pack(x):
        a=np.zeros(len(i),dtype=F);a[loc]=x;return a
    def pair(q):
        y=np.add.reduceat(q,np.r_[0,np.cumsum(u*v)[:-1]])
        f.append(pack(y))
        f.append(pack(y/(u*v)))
        f.append(pack(np.maximum.reduceat(q,np.r_[0,np.cumsum(u*v)[:-1]])))
        f.append(pack(np.minimum.reduceat(q,np.r_[0,np.cumsum(u*v)[:-1]])))
    pair(coef);pair(cosine);pair(ratio)
    # soft alignment by best partner
    def best(dest,first):
        def scatter(q):
            h=np.zeros(dest.nnz,dtype=F)
            np.maximum.at(h,first,q)
            return pack(np.add.reduceat(h,dest.indptr[:-1]))
        return [scatter(cosine),scatter(ratio),scatter(cosine*idf[dest.indices[first]])]
    for s,t in zip(best(a,a.indptr[row]+start//v[row]),best(b,b.indptr[row]+start%v[row])):both(s,t)

