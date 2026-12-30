import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter1d
BINHZ=8000.0/256; NF=129
F0S=np.geomspace(65.0,400.0,96).astype(np.float32)
NC=len(F0S)
NH=40
def build_harm():
    Hm=np.zeros((NC,NF),np.float32); Cm=np.zeros((NC,NF),np.float32)
    for i,c in enumerate(F0S):
        ws=0.0
        for h in range(1,NH+1):
            pos=h*c/BINHZ
            if pos>=NF-1: break
            w=0.86**(h-1); ws+=w
            lo=int(pos); fr=pos-lo
            Hm[i,lo]+=w*(1-fr); Hm[i,lo+1]+=w*fr
            Cm[i]+=np.exp(-0.5*((np.arange(NF)-pos)/1.1)**2)
        Hm[i]/=ws
    Cm/=Cm.max(axis=1,keepdims=True)
    return Hm, np.minimum(Cm,1.0).astype(np.float32)
HM, CM = build_harm()
def whiten(A):
    E=uniform_filter1d(A,size=21,axis=1,mode='nearest')
    return A/(E+1e-3*np.median(A)+1e-12)
def build_cm(sig):
    Cm=np.zeros((NC,NF),np.float32)
    for i,c in enumerate(F0S):
        for h in range(1,NH+1):
            pos=h*c/BINHZ
            if pos>=NF-1: break
            Cm[i]+=np.exp(-0.5*((np.arange(NF)-pos)/sig)**2)
    return np.minimum(Cm/Cm.max(axis=1,keepdims=True),1.0).astype(np.float32)
@njit(cache=False)
def viterbi_pairs(W, HM, CM, f0log, topk, uvoiced, lam, lam_uv, minsep, kap=0.1, noise=1.0):
    T=W.shape[0]; C=HM.shape[0]; F=W.shape[1]
    nc=topk+9
    cand=np.zeros((T,nc),np.int32)
    track=np.zeros((T,2),np.int32)
    sal=np.zeros((T,C),np.float32)
    ps=np.zeros((T,nc,nc),np.float32)
    for t in range(T):
        for i in range(C):
            s=0.0
            for f in range(F): s+=HM[i,f]*W[t,f]
            sal[t,i]=s
        # top-k
        order=np.argsort(-sal[t])
        for k in range(topk): cand[t,k]=order[k]
        if t==0:
            for k in range(topk,nc): cand[t,k]=C
        else:
            k=topk
            for tr in range(2):
                prev=track[t-1,tr]
                if prev<C:
                    for d in range(-2,3):
                        if k<nc:
                            c=prev+d
                            if c>=0 and c<C:
                                dup=False
                                for q in range(k):
                                    if cand[t,q]==c: dup=True
                                if not dup: cand[t,k]=c; k+=1
            while k<nc: cand[t,k]=C; k+=1
        for a in range(nc):
            i=cand[t,a]
            for b in range(nc):
                if a==b: continue
                j=cand[t,b]
                if i==C and j==C:
                    ps[t,a,b]=2.0*uvoiced
                elif i==C:
                    ps[t,a,b]=sal[t,j]+uvoiced
                elif j==C:
                    ps[t,a,b]=sal[t,i]+uvoiced
                else:
                    if abs(f0log[i]-f0log[j])<minsep: ps[t,a,b]=-1e9; continue
                    s1=0.0; s2=0.0; w1=0.0; w2=0.0
                    for f in range(F):
                        v=W[t,f]
                        k1=HM[i,f]*(1.0-CM[j,f]); k2=HM[j,f]*(1.0-CM[i,f])
                        s1+=k1*v; w1+=k1; s2+=k2*v; w2+=k2
                    ps[t,a,b]=(s1+kap*noise)/(w1+kap)+(s2+kap*noise)/(w2+kap)
    # DP
    best=np.full((T,nc,nc),-1e18,np.float64); bp=np.zeros((T,nc,nc,2),np.int32)
    for a in range(nc):
        for b in range(nc):
            if a!=b: best[0,a,b]=ps[0,a,b]
    for t in range(1,T):
        for a in range(nc):
            i=cand[t,a]
            for b in range(nc):
                if a==b: continue
                j=cand[t,b]
                if ps[t,a,b]<-1e8: continue
                bv=-1e18; ba=0; bb=0
                for a2 in range(nc):
                    i2=cand[t-1,a2]
                    if i2==C: p1=0.0
                    else:
                        if i==C: p1=lam_uv
                        else:
                            d=f0log[i]-f0log[i2]; p1=lam*d*d
                    for b2 in range(nc):
                        if a2==b2: continue
                        v=best[t-1,a2,b2]-p1
                        if v<=bv: continue
                        j2=cand[t-1,b2]
                        if j2==C: p2=0.0
                        else:
                            if j==C: p2=lam_uv
                            else:
                                d=f0log[j]-f0log[j2]; p2=lam*d*d
                        v-=p2
                        if v>bv: bv=v; ba=a2; bb=b2
                best[t,a,b]=bv+ps[t,a,b]; bp[t,a,b,0]=ba; bp[t,a,b,1]=bb
    track2=np.zeros((T,2),np.int32)
    bv=-1e18; ba=0; bb=1
    for a in range(nc):
        for b in range(nc):
            if a!=b and best[T-1,a,b]>bv: bv=best[T-1,a,b]; ba=a; bb=b
    for t in range(T-1,-1,-1):
        track2[t,0]=cand[t,ba]; track2[t,1]=cand[t,bb]
        if t>0:
            na=bp[t,ba,bb,0]; nb=bp[t,ba,bb,1]; ba=na; bb=nb
    return track2, sal
