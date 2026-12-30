"""Nonparametric probability calibration of visual term predictions."""
from linear import *
from sklearn.ensemble import ExtraTreesClassifier


def calibrate(c,views,terms,n_trees=60,verbose=lambda *x:None):
    n=c.n
    rng=np.random.default_rng(907)
    Freq,rep=c.stats(terms)
    Z=(c.g@terms[:c.count]); mu=Freq
    Y=Z.toarray()
    std=np.maximum(1e-7,Y.std(0))
    d=Y.shape[1]
    # Monte Carlo sample from the empirical joint and product of marginals
    i,w=terms[:c.count].nonzero()
    # for rarer terms use more of the training occurrences
    ids=rng.random(len(i))<np.minimum(1.,.070/np.sqrt(mu[w]))
    I=c.owners[i[ids]];W=w[ids];ncase=len(I)
    rows=np.r_[I,rng.integers(0,n,size=2*ncase)]
    cols=np.tile(W,3)
    test=len(terms.indptr)-1-c.count
    m=test//5
    train=[];pred=[]
    def add(tr,te=None):
        if tr.ndim==1:
            train.append(tr[cols]);pred.append(np.broadcast_to(tr,(m,d)))
        else:
            train.append(tr[rows,cols]);pred.append(te)
    add(np.log(mu));add(rep)
    base_test=None
    zi=Y-mu
    for tag,(U,P) in views.items():
        # exact LOO for a fixed ridge smoothing matrix (centered responses)
        dh=P.diagonal()[:,None]
        a=(P@zi-dh*zi)/(1.-dh)
        b=U@zi
        sig=np.maximum(a.std(0),1e-8)
        a/=sig;b/=sig
        if base_test is None:base_test=b.copy()
        add(a,b)
        # predictability and score shape, shared across image candidates
        corr=np.mean(a*zi,axis=0)/std
        add(corr)
        add(sig/std)
        hi=np.sort(a,axis=0)
        add(hi[-22])
        if tag=='main' or tag=='color':
            # tail rank
            u,v=np.vsplit(np.argsort(np.argsort(np.concatenate([a,b]),axis=0),axis=0),[n])
            add(-np.log((n+m-u).astype(F)/(n+m)),-np.log((n+m-v).astype(F)/(n+m)))
            add((Y*a).mean(0)/mu)
        verbose('tagger',tag,a.shape,round(corr[:100].mean(),3))
    A=np.stack(train,axis=-1).astype(F)
    B=np.stack(pred,axis=-1).reshape(-1,A.shape[-1]).astype(F)
    target=np.arange(len(A))<ncase
    verbose('calibrating',A.shape,B.shape)
    tree=ExtraTreesClassifier(n_estimators=n_trees,max_features=.6,min_samples_leaf=80,n_jobs=4,random_state=4377)
    tree.fit(A,target)
    verbose('calibrated')
    p=tree.predict_proba(B)[:,1].reshape(m,d).astype(F)
    # density ratio
    raw=2*p/(1.-p+.006)
    raw/=raw.mean(0).clip(.25,3)
    return raw,base_test


def termweight(c,V,idf=0.,rel=0.,norm=.0):
    fr,rep=c.stats(V)
    B=mul(V,fr**(-idf)*(rep+.02)**rel)
    return normed(B,norm) if norm else B


def wscore(raw,c,V,idf=.0,rel=.2,norm=.4,pow=.1):
    A=termweight(c,V,idf,rel,norm)
    x=A[c.count:]
    if pow==0:R=np.log(raw.clip(.03))
    else:R=(raw.clip(.03)**pow-1.)/pow
    R-=R.mean(0)
    s=(x@R.T).T
    # compensate predicted bias from highly matching images
    s-=A[:c.count].mean(0).A.dot(R.T).T
    return score_scale(s.copy(order='C'))
