import numpy as np
import scipy.sparse as sp
from linear import offset, score_scale
F=np.float32

def adj(g,p=1.45):
    r=sp.csr_matrix(g)
    if p!=1.:r.data **= p
    return r

def soft(s,temp=1.):
    E=np.exp((s*temp).clip(-60.,60.))
    return E/E.mean(0)

def complementary(v,g,temp=1.,alpha=1.,delta=.7):
    z=soft(v,temp)
    u=(g@z.T).T
    d=g.sum(1).A.ravel()
    return v+alpha/temp*np.log((1+u)/(1+d*(z**delta)))


def diversify(r,g,fac=1.,k=10,m=64):
    # greedy discount around previously chosen texts
    ix=np.argpartition(-r,m,axis=1)[:,:m].copy()
    a=np.arange(len(r)); ai=a[:,None]
    y=r.copy()
    # recompute exact reranked score of each item at time of selection
    v=r[ai,ix].copy();c=v.copy()
    for t in range(k):
        j=v.argmax(1);w=ix[a,j]
        prev=v[a,j].copy()
        v-=fac*g[w[:,None],ix]
        c[a,j]=prev;v[a,j]=-1e6
    y[ai,ix]=np.where(v< -1e4,c,v)
    return y


