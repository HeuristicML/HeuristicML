import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter
from common import stft, istft
from pitch2 import viterbi_single
NF=129; BINHZ=8000.0/256
class Harm:
    def __init__(self, nc=96, fmin=65.0, fmax=400.0, nh=40, sig=1.1, decay=0.86, n=256):
        f0=np.geomspace(fmin,fmax,nc).astype(np.float32)
        nf=n//2+1; bhz=8000.0/n
        HM=np.zeros((nc,nf),np.float32); CM=np.zeros((nc,nf),np.float32)
        fr=np.arange(nf)
        for i,c in enumerate(f0):
            ws=0.0
            for h in range(1,nh+1):
                pos=h*c/bhz
                if pos>=nf-1: break
                w=decay**(h-1); ws+=w
                lo=int(pos); a=pos-lo
                HM[i,lo]+=w*(1-a); HM[i,lo+1]+=w*a
                CM[i]+=np.exp(-0.5*((fr-pos)/sig)**2)
            HM[i]/=ws
        self.f0=f0; self.HM=HM; self.CM=np.minimum(CM/CM.max(1,keepdims=True),1).astype(np.float32)
        self.log=np.log2(f0).astype(np.float32); self.nc=nc; self.n=n
        self.step=float(self.log[1]-self.log[0])
_HC={}
def get_harm(nc=96,**kw):
    key=(nc,tuple(sorted(kw.items())))
    if key not in _HC: _HC[key]=Harm(nc,**kw)
    return _HC[key]
def whiten(A,box=21):
    E=uniform_filter1d(A,size=box,axis=1,mode='nearest')
    return A/(E+1e-3*np.median(A)+1e-12)
def stft_mag(x,n,pad):
    w=np.sqrt(np.hanning(n+1)[:-1]).astype(np.float32)
    xp=np.pad(x,(pad,pad)); nfr=1+len(xp)//64
    xp=np.pad(xp,(0,(nfr-1)*64+n-len(xp)))
    idx=np.arange(n)[None,:]+64*np.arange(nfr)[:,None]
    return np.abs(np.fft.rfft(xp[idx]*w,axis=1)).astype(np.float32)
def frame_peaks(W,H,cancel,ms,ts=1):
    nc=H.nc; idx=np.arange(nc)
    sal=W@H.HM.T
    if ts>1: sal=uniform_filter1d(sal,size=ts,axis=0,mode='nearest')
    def best(s,ex):
        s=s.copy(); bad=(np.abs(idx[None,:]-ex[:,None])<=ms)&(ex[:,None]<nc); s[bad]=-1.0
        return np.argmax(s,1),s
    def resid(c):
        Cm=np.where(c[:,None]<nc,H.CM[np.minimum(c,nc-1)],0.0)
        return (W*(1.0-cancel*Cm))@H.HM.T
    ca=np.argmax(sal,1)
    cb,_=best(resid(ca),ca)
    ca,sa=best(resid(cb),cb)
    cb,sb=best(resid(ca),ca)
    mb=np.median(sb,axis=1)
    return ca,cb,sa,sb,sal,mb
def kmeans2_1d(v,iters=20):
    c0=np.percentile(v,10); c1=np.percentile(v,90)
    for it in range(iters):
        lab=(np.abs(v-c1)<np.abs(v-c0))
        if lab.sum()<3 or (~lab).sum()<3: break
        c0=v[~lab].mean(); c1=v[lab].mean()
    return (c0,c1) if c0<c1 else (c1,c0)
def comb_of(tr,H):
    return np.where(tr[:,None]<H.nc,H.CM[np.minimum(tr,H.nc-1)],0.0)
def vit_track(sal,H,lam,lam_uv,maxstep,uvs,lo=None,hi=None,ex=None,ms=0):
    s=sal.copy()
    if lo is not None: s[:,:lo]=-1e9; s[:,hi:]=-1e9
    if ex is not None:
        idx=np.arange(H.nc)
        bad=(np.abs(idx[None,:]-ex[:,None])<=ms)&(ex[:,None]<H.nc); s[bad]=-1e9
    return viterbi_single(s.astype(np.float64),H.log,uvs,lam,lam_uv,maxstep)
def lgm_em(P,C1,C2,tf,ff,floor,n_iter,floor_mode='mix'):
    T=P.shape[0]
    E0=uniform_filter1d(P.mean(axis=0,keepdims=True),size=2*ff+1,axis=1,mode='nearest')
    E1=np.repeat(E0,T,0).copy(); E2=E1.copy(); fl=floor*E0
    for it in range(n_iter):
        v1=E1*C1+(fl if floor_mode=='mix' else floor*E1); v2=E2*C2+(fl if floor_mode=='mix' else floor*E2)
        m1=v1/(v1+v2); m2=1.0-m1
        R1=m1*m1*P+v1*m2; R2=m2*m2*P+v2*m1
        E1=uniform_filter1d(uniform_filter1d(R1/np.maximum(C1,0.05),size=2*tf+1,axis=0,mode='nearest'),size=2*ff+1,axis=1,mode='nearest')
        E2=uniform_filter1d(uniform_filter1d(R2/np.maximum(C2,0.05),size=2*tf+1,axis=0,mode='nearest'),size=2*ff+1,axis=1,mode='nearest')
    v1=E1*C1+(fl if floor_mode=='mix' else floor*E1); v2=E2*C2+(fl if floor_mode=='mix' else floor*E2)
    return v1/(v1+v2)
def separate(x,nc=96,ts=1,cancel=0.95,minsep_oct=0.11,thr=1.15,use_vit=False,lam=200.0,lam_uv=0.3,rng=0.5,pass2=False,n_iter=6,tf=3,ff=7,floor=0.3,ret_info=False,pw=256,sig=1.1,pass2_rng=False,excl=False,ret_full=False,id_mode='both',thr_res=False,msmooth=1,floor_mode='mix',med2d=0,gamma=1.0):
    H=get_harm(nc,sig=sig)
    ms=max(1,int(round(minsep_oct/H.step)))
    X=stft(x); A=np.abs(X).astype(np.float32); P=A*A
    if pw>256:
        Hl=get_harm(nc,sig=sig,n=pw)
        off=(pw-256)//64
        Al=stft_mag(x,pw,pw//2)[off:off+A.shape[0]]
        W=whiten(Al,box=21*pw//256)
        Hp=Hl
    else:
        W=whiten(A); Hp=H
    ca,cb,sa,sb,sal,mb=frame_peaks(W,Hp,cancel,ms,ts)
    T=P.shape[0]; ar=np.arange(T)
    noise=np.median(sal)
    va=sa[ar,ca]; vb=sb[ar,cb]
    oka=va>thr*noise
    okb=vb>(thr*np.median(mb) if thr_res else thr*noise)
    if id_mode=='first':
        sel=H.log[ca[oka]]
        if len(sel)<10: sel=H.log[ca]
        m0,m1=kmeans2_1d(sel)
        la=(np.abs(H.log[ca]-m1)<np.abs(H.log[ca]-m0)).astype(int)
        lb=(np.abs(H.log[cb]-m1)<np.abs(H.log[cb]-m0)).astype(int)
        okb=okb&(lb!=la)
    else:
        sel=np.concatenate([H.log[ca[oka]],H.log[cb[okb]]])
        if len(sel)<10: sel=H.log[ca]
        m0,m1=kmeans2_1d(sel)
        la=(np.abs(H.log[ca]-m1)<np.abs(H.log[ca]-m0)).astype(int)
        lb=(np.abs(H.log[cb]-m1)<np.abs(H.log[cb]-m0)).astype(int)
        same=(la==lb)&oka&okb; swap=same&(vb>va)
        la=np.where(swap,1-la,la); lb=np.where(swap,1-lb,lb)
    def tracks_from_labels():
        t0=np.full(T,H.nc,np.int32); t1=np.full(T,H.nc,np.int32)
        m=(la==0)&oka; t0[m]=ca[m]; m=(lb==0)&okb; t0[m]=cb[m]
        m=(la==1)&oka; t1[m]=ca[m]; m=(lb==1)&okb; t1[m]=cb[m]
        return t0,t1
    t0,t1=tracks_from_labels()
    if use_vit:
        maxstep=max(2,int(round(0.08/H.step)))
        for it in range(2):
            s0=(W*(1.0-cancel*comb_of(t1,Hp)))@Hp.HM.T
            t0=vit_track(s0,H,lam,lam_uv,maxstep,thr*np.median(s0),lo=max(int(np.searchsorted(H.log,m0-rng)),0),hi=min(int(np.searchsorted(H.log,m0+rng)),H.nc),ex=(t1 if excl else None),ms=ms)
            s1=(W*(1.0-cancel*comb_of(t0,Hp)))@Hp.HM.T
            t1=vit_track(s1,H,lam,lam_uv,maxstep,thr*np.median(s1),lo=max(int(np.searchsorted(H.log,m1-rng)),0),hi=min(int(np.searchsorted(H.log,m1+rng)),H.nc),ex=(t0 if excl else None),ms=ms)
    def masks(t0,t1):
        C1=np.where((t0<H.nc)[:,None],H.CM[np.minimum(t0,H.nc-1)],1.0).astype(np.float32)
        C2=np.where((t1<H.nc)[:,None],H.CM[np.minimum(t1,H.nc-1)],1.0).astype(np.float32)
        m=lgm_em(P,C1,C2,tf,ff,floor,n_iter,floor_mode)
        if gamma!=1.0:
            a=np.clip(m,1e-6,1-1e-6)**gamma; b=(1-np.clip(m,1e-6,1-1e-6))**gamma
            m=a/(a+b)
        if med2d>0: m=median_filter(m,size=(med2d,med2d),mode='nearest')
        if msmooth>1: m=uniform_filter1d(m,size=msmooth,axis=0,mode='nearest')
        return m
    mk=masks(t0,t1)
    if pass2:
        maxstep=max(2,int(round(0.08/H.step)))
        for it in range(2):
            W0=whiten(A*mk); s0=W0@H.HM.T
            t0=vit_track(s0,H,lam,lam_uv,maxstep,thr*np.median(s0),lo=(max(int(np.searchsorted(H.log,m0-rng)),0) if pass2_rng else None),hi=(min(int(np.searchsorted(H.log,m0+rng)),H.nc) if pass2_rng else None))
            W1=whiten(A*(1.0-mk)); s1=W1@H.HM.T
            t1=vit_track(s1,H,lam,lam_uv,maxstep,thr*np.median(s1),lo=(max(int(np.searchsorted(H.log,m1-rng)),0) if pass2_rng else None),hi=(min(int(np.searchsorted(H.log,m1+rng)),H.nc) if pass2_rng else None))
            mk=masks(t0,t1)
    Tn=len(x)
    e1=istft(X*mk,Tn); e2=istft(X*(1.0-mk),Tn)
    if ret_full:
        s0=(W*(1.0-cancel*comb_of(t1,H)))@H.HM.T; s1=(W*(1.0-cancel*comb_of(t0,H)))@H.HM.T
        ar=np.arange(T)
        info=dict(m0=m0,m1=m1,t0=t0,t1=t1,mk=mk,P=P,
                  cl0=float(np.mean(s0[ar[t0<H.nc],t0[t0<H.nc]])) if (t0<H.nc).any() else 0.0,
                  cl1=float(np.mean(s1[ar[t1<H.nc],t1[t1<H.nc]])) if (t1<H.nc).any() else 0.0,
                  noise=float(np.median(sal)))
        return e1,e2,info
    if ret_info: return e1,e2,(m0,m1)
    return e1,e2
