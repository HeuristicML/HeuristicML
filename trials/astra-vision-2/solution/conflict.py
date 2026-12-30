"""Reconciling set-coverage rankings and marginal rankings in one score matrix."""
from common import *
from scoring import *

def rc_top(s,k=10):
    h=np.argpartition(-s,k,axis=1)[:,:k]
    i=np.arange(len(s))[:,None]
    return h[i,np.argsort(-s[i,h],axis=1)]

def group(shape,r):
    g=np.full(shape,3,dtype=np.int8)
    for a,k in enumerate((1,5,10)):
        g[np.arange(len(r))[:,None],r[:,0 if a==0 else (1 if a==1 else 5):k]]=a
    return g

def cutoffs(s):
    p=-np.partition(-s,10,axis=1)[:,:11]
    p.sort(axis=1);p=p[:,::-1]
    return (p[:,[0,4,9]]+p[:,[1,5,10]])*.5

import ctypes
from ctypes import c_void_p as ptr,c_int,c_long
lib=ctypes.CDLL('./low.so')
lib.choose_order.argtypes=[c_long,c_long,ptr,ptr,ptr,ptr,c_int]
lib.choose_order.restype=None

def threshold_order(u,w,cost,base,pr):
    pos=np.argsort(np.argsort(-base)).astype('i')
    u=u.astype('i');w=w.astype('i');cost=cost.astype('d')
    lib.choose_order(len(pos),len(u),u.ctypes.data,w.ctypes.data,cost.ctypes.data,pos.ctypes.data,6)
    return pos

def reconcile(s,r,ct=None,prioritize='row',pr=False,wt=1):
    # Three descending thresholds per query, each item falls between consecutive thresholds.
    if ct is None:ct=rc_top(s.T)
    rg=group(s.shape,r);cg=group(s.T.shape,ct).T
    vx,vy=s.shape
    base=np.concatenate([cutoffs(s),cutoffs(s.T)]).ravel().astype('d');n=len(base)
    # For each desired membership in the two retrievals, it suffices that its lower bounds
    # be below its upper bounds. Also enforce each individual chain.
    lo=np.arange(vx+vy)*3;chain=np.r_[lo,lo+1]
    i,j=np.where((rg<3)|(cg<3));a=rg[i,j];b=cg[i,j]
    m=(a>0)&(b<3);v=(b>0)&(a<3)
    A=i*3+a;B=(j+vx)*3+b
    u=np.r_[chain,A[m]-1,B[v]-1];w=np.r_[chain+1,B[m],A[v]]
    cost=np.ones(len(u),'d');cost[:len(chain)]=1.e6
    # Pay more attention to high cutoffs
    cost[len(chain):]=np.exp((base[u[len(chain):]]+base[w[len(chain):]])*.25)
    if wt:
        # loss estimate if crossing a column threshold, approximated by probability margin
        d=s[i,j].astype('d')
        def diff(s,v,t):return np.abs(np.exp(s*t)-np.exp(v*t))+1e-3
        cost[len(chain):]=np.r_[diff(d[m],base[B[m]],wt),diff(d[v],base[B[v]-1],wt)]
    pos=threshold_order(u,w,cost,base,pr)
    bounds=np.sort(base)[::-1]-np.arange(n)*1.e-6
    thr=np.column_stack([np.full(vx+vy,1.e3),bounds[pos].reshape(-1,3),np.full(vx+vy,-1.e3)])
    ah=thr[i,a];al=thr[i,a+1];bh=thr[j+vx,b];bl=thr[j+vx,b+1]
    h=np.minimum(ah,bh);l=np.maximum(al,bl)
    bad=h<=l
    if pr:print('disagreements',bad.sum())
    # If incompatible, prefer one direction for the conflicting entry
    if prioritize=='row':h[bad]=ah[bad];l[bad]=al[bad]
    else:h[bad]=bh[bad];l[bad]=bl[bad]
    ans=s.astype('d')
    ans[i,j]=np.clip(s[i,j],l+.3e-6,h-.3e-6)
    # also keep low-scoring candidates outside all threshold sets
    rest=(rg==3)&(cg==3)
    lim=np.minimum(thr[:vx,3:4],thr[vx:,3][None,:])-.3e-6
    np.minimum(ans,lim,out=ans,where=rest)
    return ans
