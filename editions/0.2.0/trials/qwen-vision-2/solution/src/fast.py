import numpy as np
from numba import njit, prange
@njit(cache=True,parallel=False)
def fv_one(desc,mu,invsig,logw,sqrtw,K,D):
    out=np.zeros(2*K*D,np.float32)
    N=desc.shape[0]
    if N==0: return out
    # rootsift
    x=np.empty((N,D),np.float32)
    for i in range(N):
        s=0.0
        for j in range(D): s+=desc[i,j]
        inv=1.0/(s+1e-8)
        for j in range(D): x[i,j]=np.sqrt(desc[i,j]*inv)
    u1=np.zeros((K,D),np.float32); u2=np.zeros((K,D),np.float32)
    for i in range(N):
        lp=np.empty(K,np.float32); mx=-1e30
        for k in range(K):
            acc=0.0
            for j in range(D):
                d=(x[i,j]-mu[k,j])*invsig[k,j]; acc+=d*d
            lp[k]=-0.5*acc+logw[k]
            if lp[k]>mx: mx=lp[k]
        sm=0.0
        for k in range(K):
            lp[k]=np.exp(lp[k]-mx); sm+=lp[k]
        invsm=1.0/sm
        for k in range(K):
            p=lp[k]*invsm
            for j in range(D):
                d=(x[i,j]-mu[k,j])*invsig[k,j]
                u1[k,j]+=p*d; u2[k,j]+=p*(d*d-1.0)
    for k in range(K):
        iw=1.0/sqrtw[k]; iw2=1.0/(1.41421356*sqrtw[k])
        for j in range(D):
            out[k*D+j]=u1[k,j]*iw
            out[K*D+k*D+j]=u2[k,j]*iw2
    # signed sqrt + l2
    nrm=0.0
    for i in range(2*K*D):
        v=out[i]; out[i]=np.copysign(np.sqrt(abs(v)),v); nrm+=out[i]*out[i]
    inv=1.0/(np.sqrt(nrm)+1e-8)
    for i in range(2*K*D): out[i]*=inv
    return out
@njit(cache=True,parallel=True)
def fv_batch(descs_flat,offs,mu,invsig,logw,sqrtw,K,D):
    n=len(offs)-1; out=np.zeros((n,2*K*D),np.float32)
    for i in prange(n):
        d=descs_flat[offs[i]:offs[i+1]]
        out[i]=fv_one(d,mu,invsig,logw,sqrtw,K,D)
    return out
@njit(cache=True,parallel=True)
def color_hist_batch(labs,centers):
    n=labs.shape[0]; H=labs.shape[1]; W=labs.shape[2]; K=centers.shape[0]
    out=np.zeros((n,10*K),np.float32)
    c2=np.empty(K,np.float32)
    for k in range(K): c2[k]=centers[k,0]**2+centers[k,1]**2+centers[k,2]**2
    for i in prange(n):
        h=np.zeros((10,K),np.float32)
        for y in range(H):
            cy=y*3//H
            for x in range(W):
                cx=x*3//W
                l0=labs[i,y,x,0]; l1=labs[i,y,x,1]; l2=labs[i,y,x,2]
                best=0; bd=1e30
                for k in range(K):
                    d=c2[k]-2*(l0*centers[k,0]+l1*centers[k,1]+l2*centers[k,2])
                    if d<bd: bd=d; best=k
                h[0,best]+=1.0; h[1+cy*3+cx,best]+=1.0
        for c in range(10):
            s=0.0
            for k in range(K): s+=h[c,k]
            inv=1.0/(s+1e-8)
            for k in range(K): out[i,c*K+k]=np.sqrt(h[c,k]*inv)
    return out
