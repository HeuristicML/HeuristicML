import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter1d
from pitch import HM, CM, F0S, NC, NF, BINHZ, NH, whiten
F0LOG=np.log2(F0S).astype(np.float32)
@njit(cache=False)
def viterbi_single(sal, f0log, uvs, lam, lam_uv, maxstep):
    T=sal.shape[0]; C=sal.shape[1]
    best=np.zeros((T,C+1),np.float64); bp=np.zeros((T,C+1),np.int32)
    for c in range(C):
        best[0,c]=sal[0,c]; bp[0,c]=c
    best[0,C]=uvs; bp[0,C]=C
    for t in range(1,T):
        for c in range(C):
            lo=c-maxstep
            if lo<0: lo=0
            hi=c+maxstep+1
            if hi>C: hi=C
            bv=-1e18; bj=lo
            for j in range(lo,hi):
                d=f0log[c]-f0log[j]
                v=best[t-1,j]-lam*d*d
                if v>bv: bv=v; bj=j
            v=best[t-1,C]-lam_uv
            if v>bv: bv=v; bj=C
            best[t,c]=bv+sal[t,c]; bp[t,c]=bj
        bv=best[t-1,C]; bj=C
        for j in range(C):
            v=best[t-1,j]-lam_uv
            if v>bv: bv=v; bj=j
        best[t,C]=bv+uvs; bp[t,C]=bj
    tr=np.zeros(T,np.int32)
    bv=-1e18; bj=0
    for j in range(C+1):
        if best[T-1,j]>bv: bv=best[T-1,j]; bj=j
    for t in range(T-1,-1,-1):
        tr[t]=bj; bj=bp[t,bj]
    return tr
def track_two(W, lam=200.0, lam_uv=0.3, maxstep=3, cancel=0.9, uvf=1.0, iters=2):
    sal=W@HM.T
    noise=np.median(sal); uvs=uvf*noise
    t1=viterbi_single(sal,F0LOG,uvs,lam,lam_uv,maxstep)
    t2=t1.copy()
    for it in range(iters):
        C1=np.where(t1[:,None]<NC, CM[np.minimum(t1,NC-1)], 0.0)
        sal2=(W*(1.0-cancel*C1))@HM.T
        t2=viterbi_single(sal2,F0LOG,uvs,lam,lam_uv,maxstep)
        C2=np.where(t2[:,None]<NC, CM[np.minimum(t2,NC-1)], 0.0)
        sal1=(W*(1.0-cancel*C2))@HM.T
        t1=viterbi_single(sal1,F0LOG,uvs,lam,lam_uv,maxstep)
    return np.stack([t1,t2],1)
def masks_from_track(track, P, n_iter=6, tf=3, ff=7, floor=1e-3, comb_pow=1.0, ret_v=False):
    T=P.shape[0]
    C1=np.where(track[:,0:1]<NC, CM[np.minimum(track[:,0],NC-1)], 1.0).astype(np.float32)**comb_pow
    C2=np.where(track[:,1:2]<NC, CM[np.minimum(track[:,1],NC-1)], 1.0).astype(np.float32)**comb_pow
    E0=uniform_filter1d(P.mean(axis=0,keepdims=True),size=2*ff+1,axis=1,mode='nearest')
    E1=np.repeat(E0,T,0).copy(); E2=E1.copy()
    fl=floor*P.mean()
    for it in range(n_iter):
        v1=E1*C1+fl; v2=E2*C2+fl
        m1=v1/(v1+v2); m2=1.0-m1
        R1=m1*m1*P+v1*m2; R2=m2*m2*P+v2*m1
        E1=uniform_filter1d(uniform_filter1d(R1/np.maximum(C1,0.05),size=2*tf+1,axis=0,mode='nearest'),size=2*ff+1,axis=1,mode='nearest')
        E2=uniform_filter1d(uniform_filter1d(R2/np.maximum(C2,0.05),size=2*tf+1,axis=0,mode='nearest'),size=2*ff+1,axis=1,mode='nearest')
    v1=E1*C1+fl; v2=E2*C2+fl
    if ret_v: return v1/(v1+v2), v1, v2
    return v1/(v1+v2)
