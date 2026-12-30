"""Linear discriminant model for likelihood ratios relative to a proposal."""
from stack import *


def data_sets(keys):
    folds=list(splits())
    f=folds.pop()
    def data(f):return np.concatenate([f.load(key) for key in keys],axis=1)
    train=np.concatenate([data(k) for k in folds])
    # the first 5000 observations in each fold are the paired examples;
    # all subsequent ones are samples from the proposal (including chance hits)
    y=np.concatenate([np.arange(k.load('ij').shape[1])<len(k.cv) for k in folds])
    return train,y,data(f)


def affine(X,y,T,lam,clip=8.):
    m=X.mean(0,dtype='d').astype('f');std=X.std(0,dtype='d').astype('f').clip(1.e-9)
    Z=((X-m)/std).clip(-clip,clip)
    B=((T-m)/std).clip(-clip,clip)
    def stats(G):
        a=G.mean(axis=0,dtype='d').astype('f')
        G-=a
        return a,(G.T@G)/np.float32(len(G))
    a,A=stats(Z[y]);b,C=stats(Z[~y])
    d=la.solve(add_diag(.5*(A+C),lam),a-b,assume_a='pos')
    return B@d-((a+b)*.5@d)


def apply(f,offset,k=1.,norm=0.):
    s=f.load('pairbase');i,j=f.load('ij');s[i,j]+=offset.clip(-2.5,2.5)*k
    if norm:
        s=s-lme(s,0)*norm
        s=s-lme(s,1)*norm
        s=s-lme(s,0)*norm
    return s


def cross_terms(a):
    z=stand(a,0).clip(-4,4)
    return np.column_stack([z[:,i,None]*z[:,i:] for i in range(z.shape[1])])


def fit(keys,names):
    # A modest number of pairwise interactions with heavier shrinkage
    fields=['s','s_tsd','s_tmax','s_itop','h_ttilt','z','z_inorm','zfix','delta',
            'az','azcn','azf32','bzf32','termf','nw','maxIDF','pr-imp3',
            'topword0','psum','pbest','ep','co0.8','co0.8support','co1.6','co1.6adv',
            'co1.6support','co3.0ll','co3.0adv','nbr2','ratio0.68_1.0']
    indices=[names.index(k) for k in fields]
    X,y,T=data_sets(keys)
    n=X.shape[1]
    products=cross_terms(np.concatenate([X[:,indices],T[:,indices]]))
    X=np.column_stack([X,products[:len(X)]])
    T=np.column_stack([T,products[len(X):]])
    del products
    reg=np.full(X.shape[1],.0012,dtype='f');reg[n:]=.11
    odds=affine(X,y,T,reg)
    return apply(gallery(),odds,norm=.80)
