"""Bidirectional ranking.
Given diversified row preferences and consistency-reinforced column preferences,
resolve the top-k requirements as a weighted graph ordering problem.
"""
import numpy as np
from scipy.sparse import csr_matrix


def levels(a):
    t=np.partition(-a,[0,1,4,5,9,10],axis=1)
    bounds=-.5*(t[:,[0,4,9]]+t[:,[1,5,10]])
    z=np.zeros_like(a,dtype=np.int16)
    for b in bounds.T:z+=a<b[:,None]
    return bounds,z


def requirements(c,rg):
    n,m=c.shape
    # Avoid retaining a preferred cell behind a non-preferred one in each
    # column due to the upper/lower bounds from their two row rankings.
    h=np.arange(3*n); h=h[h%3<2]
    head=[h];tail=[h+1];cost=[np.full(len(h),1.e6)]
    y=np.argpartition(-c,10,axis=0)[:10].copy()
    y=np.take_along_axis(y,np.argsort(-np.take_along_axis(c,y,axis=0),axis=0),axis=0)
    k,l=np.nonzero(rg<3)
    for cut in (1,5,10):
        out=~(y[:cut,l]==k).any(0)
        a,b=k[out],l[out]
        i=y[:cut,b].ravel();j=np.tile(b,cut);t=np.tile(a,cut)
        q=rg[i,j]>0
        src=3*i[q]+rg[i[q],j[q]]-1
        dst=3*t[q]+rg[t[q],j[q]]
        head.append(src);tail.append(dst)
        diff=c[i[q],j[q]]-c[t[q],j[q]]
        cost.append((diff.clip(.01,5.)+.025)**1.3/cut)
    return np.concatenate(head),np.concatenate(tail),np.concatenate(cost)


def order(b,h,t,cost,mode=5):
    N=b.size;values=b.ravel()
    # local search by best position of one item in a discrete permutation
    W=csr_matrix((cost,(h,t)),shape=(N,N));W-=W.T
    rng=np.random.default_rng(890)
    perm=np.argsort(-values);rank=np.argsort(perm)
    for k in range(mode):
        for j in rng.permutation(N):
            u,v=W.indptr[j:j+2];adj=W.indices[u:v];cost0=W.data[u:v]
            seq=np.argsort(rank[adj]);p=rank[adj[seq]]
            penalty=np.empty(len(p)+1);penalty[0]=0;penalty[1:]=np.cumsum(cost0[seq]);r=rank[j]
            best=penalty.argmin()
            pos=np.searchsorted(p,r)
            if penalty[pos]-penalty[best]<1e-7:continue
            if pos>best:
                new=p[best];perm[new+1:r+1]=perm[new:r];perm[new]=j;rank[perm[new:r+1]]=np.arange(new,r+1)
            else:
                new=p[best-1];perm[r:new]=perm[r+1:new+1];perm[new]=j;rank[perm[r:new+1]]=np.arange(r,new+1)
    return N-1-rank


def combine(r,c,mode=4,dbg=False):
    n,m=c.shape; b,z=levels(r)
    head,tail,cost=requirements(c,z)
    u=order(b,head,tail,cost,mode)
    if dbg:
        v=u[head]<=u[tail];print('violations',v.sum(),cost[v].sum(),'of',len(v))
    assert np.all(np.diff(u.reshape(n,3),axis=1)<0)
    idx=3*np.arange(n,dtype=np.int32)[:,None]+z
    lo=np.where(z==3,-1,u[np.minimum(idx,len(u)-1)]).astype(np.int32)
    hi=np.where(z==0,len(u),u[idx-1]).astype(np.int32)
    # Greedy best extension of the interval order for each caption
    active=c.copy(order='C');j=np.arange(m)
    scores=np.where(lo<0,-2.0+.2*np.tanh(.2*c),lo+.05+.02*np.tanh(.2*c))
    for k in range(10):
        mx=lo.max(0)
        select=np.where(hi>mx,active,-np.inf).argmax(0)
        scores[select,j]=mx+.92-.08*k
        lo[select,j]=-2;active[select,j]=-np.inf
    return scores.astype(np.float32)
