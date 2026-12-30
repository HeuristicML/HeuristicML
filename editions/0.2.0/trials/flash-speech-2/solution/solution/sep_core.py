import numpy as np
from scipy.signal.windows import get_window
from scipy.signal import stft, istft

# ---------- basic signal transforms ----------
def framesig(x, win=512, hop=128):
    x=np.asarray(x,dtype=np.float64)
    x=np.pad(x,win//2)
    n=1+(len(x)-win)//hop
    idx=np.arange(win)[None,:]+hop*np.arange(n)[:,None]
    return x[idx]*get_window('hann',win)[None,:]

def stft_np(x, win=512, nfft=512, hop=128):
    X=framesig(x,win,hop)
    return np.fft.rfft(X,n=nfft,axis=1).astype(np.complex64)

def istft_np(Z, win=512, nfft=512, hop=128, length=None):
    F=np.fft.irfft(np.asarray(Z,dtype=np.complex128),n=nfft,axis=1)
    if nfft!=win: F=F[:,:win]
    w=get_window('hann',win)
    T=len(F)
    out=np.zeros((T-1)*hop+win+2*(win//2))
    norm=np.zeros_like(out)
    for t in range(T):
        s=t*hop
        out[s:s+win]+=F[t]*w
        norm[s:s+win]+=w*w
    out=out[win//2:]; norm=norm[win//2:]
    out=np.where(norm>1e-8,out/np.maximum(norm,1e-8),0.0)
    if length is not None:
        if len(out)>=length: out=out[:length]
        else: out=np.pad(out,(0,length-len(out)))
    return out.astype(np.float64)

def yin_f0(x, sr=8000, win=512, hop=128, fmin=60, fmax=400):
    X=framesig(x,win,hop); nfft=1<<int(np.ceil(np.log2(win*2)))
    F=np.fft.rfft(X,n=nfft,axis=1)
    ac=np.fft.irfft(np.abs(F)**2,n=nfft,axis=1)[:,:win]
    cs=np.concatenate([np.zeros((len(X),1)), np.cumsum(X**2,axis=1)],axis=1)
    lagmin=max(1,int(sr/fmax)); lagmax=min(int(sr/fmin),win//2)
    taus=np.arange(lagmin,lagmax+1)
    e0=cs[:,win-taus]; e_lag=cs[:,win:win+1]-cs[:,taus]
    d=np.maximum(e0+e_lag-2*ac[:,taus],1e-12)
    cum=np.cumsum(d,axis=1)
    dn=d*np.arange(1,len(taus)+1)[None,:]/np.maximum(cum,1e-12)
    idx=np.argmin(dn,axis=1)
    below=dn<0.15; first=np.argmax(below,axis=1); idx=np.where(below.any(1),first,idx)
    f0=sr/taus[idx].astype(float); conf=dn[np.arange(len(idx)),idx]
    rms=np.sqrt(np.maximum(cs[:,-1],0)/win)
    return f0,conf,rms

def si_sdr(reference, estimate):
    s=np.asarray(reference,dtype=np.float64); y=np.asarray(estimate,dtype=np.float64)
    s=s-s.mean(); y=y-y.mean()
    p=s*(np.sum(s*y)/(np.sum(s*s)+1e-8))
    return 10*np.log10(np.sum(p**2)/(np.sum((y-p)**2)+1e-8)+1e-8)

# ---------- pitch salience and candidate classifier features ----------
def compute_salience_full(x, win=512, hop=128, nfft=2048, fmin=70, fmax=380, df=5.0, maxf=1500, beta=0.5, eps=0.05, p=0.5):
    X=framesig(x,win,hop)
    P=np.abs(np.fft.rfft(X,n=nfft,axis=1))**2
    P=P/(np.mean(P,axis=1,keepdims=True)+1e-12)
    A=(P**p).astype(np.float32)
    dfb=8000.0/nfft; f0s=np.arange(fmin,fmax+1e-9,df)
    H=np.zeros((len(f0s),A.shape[0]),dtype=np.float32)
    for i,f in enumerate(f0s):
        maxk=min(24,int(maxf/f)); pos=0.0; neg=0.0
        for kk in range(1,maxk+1):
            b=int(round(f*kk/dfb))
            if 0<=b<A.shape[1]: pos += np.log(A[:,b]+eps)
            bh=int(round(f*(kk-0.5)/dfb))
            if 0<=bh<A.shape[1]: neg += np.log(A[:,bh]+eps)
        H[i]=pos-beta*neg
    return f0s,H,A

def peaks_to_candidates(H, f0s, M=12, minsep=1):
    nf,T=H.shape
    idx=np.full((M,T),-1,dtype=np.int16); vals=np.full((M,T),-1e9,dtype=np.float32)
    for t in range(T):
        v=H[:,t]
        pk=np.where((v[1:-1]>=v[:-2])&(v[1:-1]>v[2:]))[0]+1
        if len(pk)==0: pk=np.array([int(np.argmax(v))])
        order=pk[np.argsort(v[pk])[::-1]]
        sel=[]
        for j in order:
            if all(abs(int(j)-int(k))>=minsep for k in sel): sel.append(int(j))
            if len(sel)>=M: break
        idx[:len(sel),t]=sel; vals[:len(sel),t]=v[sel]
    return idx,vals

def candidate_features(mix, M=12, hop=128):
    f0s,H,A=compute_salience_full(mix,win=512,hop=hop,nfft=2048,maxf=1500,beta=0.5,df=5.0)
    idx,vals=peaks_to_candidates(H,f0s,M=M,minsep=1)
    T=H.shape[1]; valid=idx>=0
    fcb=np.where(valid,f0s[idx.clip(0)],0.0).astype(np.float32)
    hmax=H.max(axis=0)+1e-6; hmed=np.median(H,axis=0); hstd=H.std(axis=0)+1e-6
    topidx=np.argmax(H,axis=0); topf=f0s[topidx]
    Amean=A.mean(axis=1,keepdims=True)+1e-8; Anorm=A/Amean
    cent=(A*np.arange(A.shape[1])[None,:]).sum(1)/(A.sum(1)+1e-9)/A.shape[1]
    flat=np.exp(np.mean(np.log(A+1e-8),axis=1))/(np.mean(A,axis=1)+1e-8)
    energy=np.log(np.mean(A,axis=1)+1e-8)
    dfb=8000.0/2048.0; nfreq=A.shape[1]
    tgrid=np.broadcast_to(np.arange(T)[None,:],(M,T))
    def sampA(kmat):
        b=np.round(kmat/dfb).astype(int); ok=(b>=0)&(b<nfreq); b=np.clip(b,0,nfreq-1)
        return np.where(ok,A[tgrid,b],0.0)
    feats=[]
    def add(arr): feats.append(np.asarray(arr,dtype=np.float32).reshape(M,T))
    add(valid.astype(np.float32)); add(vals); add(vals/(hmax[None,:]+1e-6)); add((vals-hmed[None,:])/(hstd[None,:]+1e-6))
    rank=np.argsort(np.argsort(-np.where(valid,vals,-1e9),axis=0),axis=0).astype(np.float32); add(rank)
    add(np.log(fcb+1e-3)); add(fcb/(topf[None,:]+1e-3)); add(np.log((fcb+1e-3)/(topf[None,:]+1e-3)))
    add(np.broadcast_to(np.log(topf+1e-3)[None,:],(M,T)))
    harms=[]
    for k in range(1,11):
        v=sampA(fcb*k); harms.append(np.log(v+1e-4))
    harms=np.stack(harms,0)
    for k in range(10): add(harms[k])
    add(harms.mean(0)); add(harms.std(0)); add(harms[0::2].mean(0)); add(harms[1::2].mean(0))
    add(harms[1::2].mean(0)-harms[0::2].mean(0)); add(harms[:5].mean(0)-harms[5:].mean(0))
    ints=[]
    for k in range(0,9):
        v=sampA(fcb*(k+0.5)); ints.append(np.log(v+1e-4))
    ints=np.stack(ints,0); add(ints.mean(0)); add(harms.mean(0)-ints.mean(0))
    def sampH(freq):
        ii=np.round((freq-f0s[0])/5.0).astype(int); ok=(ii>=0)&(ii<len(f0s)); ii=np.clip(ii,0,len(f0s)-1)
        return np.where(ok,H[ii,tgrid],-3.0)
    for r in [0.5,1.0/3.0,1.5,2.0,3.0]:
        v=sampH(fcb*r); add(v); add(v-vals)
    fidx=idx.clip(0)
    for dt in [-4,-2,-1,1,2,4]:
        tt=np.clip(tgrid+dt,0,T-1); v=H[fidx,tt]; v=np.where(valid,v,-3.0); add(v/(hmax[tt]+1e-6))
    for off in [-4,-2,2,4]:
        ii=np.clip(fidx+off,0,H.shape[0]-1); add(H[ii,tgrid]-vals)
    for arr in [hmax,hmed,hstd,cent,flat,energy]: add(np.broadcast_to(arr[None,:],(M,T)))
    F=np.stack(feats,axis=-1); F=np.nan_to_num(F,nan=0.0,posinf=0.0,neginf=0.0)
    return F.astype(np.float32),fcb,valid

# ---------- pitch candidate probabilities, anchors, tracking ----------
def candidate_probs(mix, clf, M=12):
    F,fcb,valid=candidate_features(mix,M=M)
    T=F.shape[1]
    prob=clf.predict_proba(F.reshape(-1,F.shape[-1]))[:,1].reshape(M,T)
    prob=np.where(valid,prob,0.0).astype(np.float32)
    return prob,fcb,valid

def estimate_anchors_weighted(prob, fcb, valid, thresh=0.7):
    w=(prob*(prob>thresh)).ravel().astype(np.float64)
    x=np.log(np.maximum(fcb.ravel(),1.0)); mask=w>0
    if mask.sum()<10:
        top=np.argmax(prob,axis=0); w=np.ones(len(top),dtype=np.float64); x=np.log(np.maximum(fcb[top,np.arange(len(top))],1.0)); mask=np.ones(len(top),bool)
    x=x[mask]; w=w[mask]
    order=np.argsort(x); cw=np.cumsum(w[order]); cw/=cw[-1]
    c=np.array([x[order[min(np.searchsorted(cw,0.25),len(x)-1)]], x[order[min(np.searchsorted(cw,0.75),len(x)-1)]]])
    for _ in range(25):
        lab=(x-c[1])**2 < (x-c[0])**2
        w0=w[~lab].sum(); w1=w[lab].sum()
        if w0<1e-8 or w1<1e-8: break
        nc=np.array([(w[~lab]*x[~lab]).sum()/w0,(w[lab]*x[lab]).sum()/w1])
        if np.allclose(nc,c,atol=1e-5): c=nc; break
        c=nc
    mu=np.exp(np.sort(c))
    return float(mu[0]),float(mu[1])

def viterbi_pair(prob, fcb, valid, mu_l, mu_h, K=8, alpha=8.0, prior=5.0, sig=0.3, lam=0.3, lamv=0.2, theta=3.0, maxjump=0.35, sep=0.035):
    M,T=prob.shape; cands=[]; states_by_t=[]; unary_by_t=[]
    for t in range(T):
        vv=valid[:,t]&(fcb[:,t]>0); f0=fcb[:,t]; p0=prob[:,t]
        sc=p0+0.3*np.maximum(np.exp(-0.5*(np.log(np.maximum(f0,1)/mu_l)/0.25)**2),np.exp(-0.5*(np.log(np.maximum(f0,1)/mu_h)/0.25)**2))
        q=np.where(vv)[0]; q=q[np.argsort(-sc[q])[:K]]
        fq=f0[q]; pq=p0[q]; fst=np.r_[0.0,fq]; pst=np.r_[0.0,pq]
        cands.append((fst,pst)); n=len(fst); st=[(0,0)]
        for i in range(1,n): st.append((i,0)); st.append((0,i))
        for i in range(1,n):
            for j in range(1,n):
                if i==j or abs(np.log(fst[i]/fst[j]))<sep: continue
                st.append((i,j))
        u=np.zeros(len(st))
        for z,(i,j) in enumerate(st):
            if i>0: u[z]+=alpha*pst[i]+prior*np.exp(-0.5*(np.log(fst[i]/mu_l)/sig)**2)-theta
            if j>0: u[z]+=alpha*pst[j]+prior*np.exp(-0.5*(np.log(fst[j]/mu_h)/sig)**2)-theta
        states_by_t.append(st); unary_by_t.append(u)
    prev=unary_by_t[0].copy(); back=[]
    for t in range(1,T):
        pst=states_by_t[t-1]; cst=states_by_t[t]; pf1,pf2=cands[t-1]; cf1,cf2=cands[t]
        p1=np.array([pf1[i] for i,j in pst]); p2=np.array([pf2[j] for i,j in pst])
        c1=np.array([cf1[i] for i,j in cst]); c2=np.array([cf2[j] for i,j in cst])
        cost=np.zeros((len(pst),len(cst)))
        for p,c in ((p1,c1),(p2,c2)):
            voiced=(p[:,None]>0)&(c[None,:]>0)
            ratio=np.where(voiced,p[:,None]/np.maximum(c[None,:],1e-9),1.0); lj=np.abs(np.log(ratio))
            cost += lam*np.minimum(lj,maxjump) + 50.0*(voiced&(lj>maxjump)) + lamv*((p[:,None]>0)!=(c[None,:]>0))
        total=prev[:,None]-cost; arg=np.argmax(total,axis=0)
        prev=total[arg,np.arange(len(cst))]+unary_by_t[t]; back.append(arg.astype(np.int16))
    q=int(np.argmax(prev)); path=[q]
    for t in range(T-1,0,-1): q=int(back[t-1][q]); path.append(q)
    path=path[::-1]; o1=np.zeros(T,dtype=np.float32); o2=np.zeros(T,dtype=np.float32)
    c1o=np.full(T,-1.0,dtype=np.float32); c2o=np.full(T,-1.0,dtype=np.float32)
    for t,q in enumerate(path):
        i,j=states_by_t[t][q]; f,p=cands[t]
        if i>0: o1[t]=f[i]; c1o[t]=p[i]
        if j>0: o2[t]=f[j]; c2o[t]=p[j]
    return o1,o2,c1o,c2o

def pitch_tracks(mix, clf, M=12):
    prob,fcb,valid=candidate_probs(mix,clf,M=M)
    mu_l,mu_h=estimate_anchors_weighted(prob,fcb,valid)
    p1,p2,c1,c2=viterbi_pair_fast(prob,fcb,valid,mu_l,mu_h)
    return (prob,fcb,valid),(p1,p2,c1,c2,mu_l,mu_h)

# ---------- mask features ----------
def shift_freq(A,s):
    out=np.zeros_like(A)
    if s>0: out[:,s:]=A[:,:-s]
    elif s<0: out[:,:s]=A[:,-s:]
    else: out[:]=A
    return out

def shift_time(A,s):
    out=np.zeros_like(A)
    if s>0: out[s:,:]=A[:-s,:]
    elif s<0: out[:s,:]=A[-s:,:]
    else: out[:]=A
    return out

def base_features(mix, tracks, hop=128, nfft=512):
    p1,p2,c1f,c2f,mu_l,mu_h=tracks
    X=stft_np(mix,win=512,nfft=nfft,hop=hop); T,F=X.shape
    M=np.abs(X).astype(np.float32)
    def fit(v):
        v=np.asarray(v,dtype=np.float32)
        return v[:T] if len(v)>=T else np.pad(v,(0,T-len(v)),mode='edge')
    p1=fit(p1); p2=fit(p2); c1f=fit(c1f); c2f=fit(c2f)
    lm=np.log(M+1e-5).astype(np.float32)
    fmean=lm.mean(axis=1,keepdims=True); fstd=lm.std(axis=1,keepdims=True)+1e-4
    ln=(lm-fmean)/fstd; lm_rel=lm-fmean
    E=np.mean(M**2,axis=1)+1e-10; le=np.log(E).astype(np.float32)[:,None]
    freqs=np.arange(F,dtype=np.float32)[None,:]
    cent=(M*(freqs+1)).sum(1)/(M.sum(1)+1e-8); cent=cent[:,None]/F
    feats=[ln,lm_rel]
    for s in [-8,-4,-2,-1,1,2,4,8]: feats.append(shift_freq(ln,s))
    for w in [2,5,10]:
        cs=np.cumsum(np.pad(ln,((0,0),(w,w)),mode='edge'),axis=1)
        mean=(cs[:,2*w:]-cs[:,:-2*w])/(2*w); feats.append(mean); feats.append(ln-mean)
    for s in [-4,-2,-1,1,2,4]: feats.append(shift_time(ln,s))
    for w in [5,15]:
        cs=np.cumsum(np.pad(ln,((w,w),(0,0)),mode='edge'),axis=0)
        mean=(cs[2*w:,:]-cs[:-2*w,:])/(2*w); feats.append(mean); feats.append(ln-mean)
    u=np.broadcast_to(freqs/(F-1),(T,F)).astype(np.float32)
    feats.append(u); feats.append(np.broadcast_to(le,(T,F))); feats.append(np.broadcast_to(cent,(T,F)))
    feats.append(np.broadcast_to(np.log(np.maximum(p1,1e-3))[:,None],(T,F)))
    feats.append(np.broadcast_to(np.log(np.maximum(p2,1e-3))[:,None],(T,F)))
    feats.append(np.broadcast_to(np.log(mu_l+1e-3),(T,F)).astype(np.float32))
    feats.append(np.broadcast_to(np.log(mu_h+1e-3),(T,F)).astype(np.float32))
    f_hz=freqs*(8000.0/(2*(F-1)))
    def pitch_feats(p,cf):
        P=np.maximum(p,1e-3)[:,None]
        k=np.maximum(np.round(f_hz/P),1.0); harm_hz=k*P; dist=f_hz-harm_hz
        sig=np.maximum(12.0,0.025*harm_hz)
        prox=np.exp(-0.5*(dist/sig)**2).astype(np.float32)
        prox2=np.exp(-0.5*(dist/(2.5*sig))**2).astype(np.float32)
        frac=f_hz/P-k; voiced=(p>0).astype(np.float32)[:,None]
        return [prox,prox2,(dist/np.maximum(harm_hz,1)).astype(np.float32),
                np.sin(2*np.pi*frac).astype(np.float32),np.cos(2*np.pi*frac).astype(np.float32),
                np.broadcast_to(voiced,(T,F)),np.broadcast_to(cf.astype(np.float32)[:,None],(T,F)),
                np.broadcast_to(np.log(np.maximum(p,1e-3))[:,None],(T,F))]
    feats += pitch_feats(p1,c1f); feats += pitch_feats(p2,c2f)
    return np.stack(feats,axis=-1).astype(np.float32), X, p1, p2

def soft_pitch_features(prob,fcb,valid,T,F,mu_l,mu_h,nfft=512):
    f_hz=(np.arange(F,dtype=np.float32)*(8000.0/nfft))[None,None,:]
    c=np.maximum(fcb[:,:T],1.0)[:,:,None].astype(np.float32)
    pr=np.where(valid[:,:T],prob[:,:T],0.0).astype(np.float32)
    ll=-0.5*(np.log(np.maximum(fcb[:,:T],1)/mu_l)/0.45)**2
    lh=-0.5*(np.log(np.maximum(fcb[:,:T],1)/mu_h)/0.45)**2
    mx=np.maximum(ll,lh); el=np.exp(ll-mx); eh=np.exp(lh-mx); wl=(el/(el+eh+1e-9)).astype(np.float32); wh=(eh/(el+eh+1e-9)).astype(np.float32)
    ratio=f_hz/c; harm=np.maximum(np.round(ratio),1.0); harm_hz=harm*c
    sig=np.maximum(14.0,0.035*harm_hz); dist=(f_hz-harm_hz)/sig
    prox=np.exp(-0.5*dist*dist).astype(np.float32)
    wl_p=(pr*wl)[:,:,None]; wh_p=(pr*wh)[:,:,None]; prr=pr[:,:,None]
    pl=wl_p*prox; ph=wh_p*prox
    soft={}
    soft['soft_mem_l_sum']=pl.sum(0); soft['soft_mem_h_sum']=ph.sum(0)
    soft['soft_mem_l_max']=pl.max(0); soft['soft_mem_h_max']=ph.max(0)
    soft['soft_all_sum']=(prr*prox).sum(0); soft['soft_all_max']=(prr*prox).max(0)
    soft['soft_l_avg']=pl.sum(0)/((pr*wl).sum(0)[:,None]+1e-4)
    soft['soft_h_avg']=ph.sum(0)/((pr*wh).sum(0)[:,None]+1e-4)
    logc=np.log(np.maximum(fcb[:,:T],1.0)).astype(np.float32); f_log=np.log(np.maximum(f_hz[0,0,:],1.0)).astype(np.float32)[None,None,:]
    prT=pr.T; wlT=wl.T; tt=np.broadcast_to(np.arange(T)[:,None],(T,F)); ff=np.broadcast_to(np.arange(F)[None,:],(T,F))
    for k in range(1,7):
        diff=np.abs(logc[:,:,None]-(f_log-np.log(float(k))))
        arg=np.argmin(diff,axis=0); mind=np.take_along_axis(diff,arg[None,:,:],axis=0)[0]
        pv=prT[tt,arg]; wv=wlT[tt,arg]; ok=mind<0.075
        soft[f'fund{k}_pl']=np.where(ok,pv*wv,0.0).astype(np.float32)
        soft[f'fund{k}_ph']=np.where(ok,pv*(1-wv),0.0).astype(np.float32)
    soft['fund_l_max']=np.maximum.reduce([soft[f'fund{k}_pl'] for k in range(1,7)])
    soft['fund_h_max']=np.maximum.reduce([soft[f'fund{k}_ph'] for k in range(1,7)])
    soft['fund_l_sum']=sum(soft[f'fund{k}_pl'] for k in range(1,7))
    soft['fund_h_sum']=sum(soft[f'fund{k}_ph'] for k in range(1,7))
    return np.stack([soft[k] for k in sorted(soft.keys())],axis=-1).astype(np.float32)

def full_features(mix, pitch_data, tracks, hop=128, nfft=512):
    Fb,X,p1,p2=base_features(mix,tracks,hop=hop,nfft=nfft)
    T,Fc=X.shape; prob,fcb,valid=pitch_data
    extra=soft_pitch_features(prob,fcb,valid,T,Fc,tracks[4],tracks[5],nfft=nfft)
    phf=phase_features(X,tracks,hop=hop,nfft=nfft)
    T=min(T,Fb.shape[0],extra.shape[0],phf.shape[0])
    F=np.concatenate([Fb[:T],extra[:T],phf[:T]],axis=-1)
    return F.astype(np.float32), X[:T], p1[:T], p2[:T]

def target_masks(s1,s2,hop=128,nfft=512):
    S1=stft_np(s1,win=512,nfft=nfft,hop=hop); S2=stft_np(s2,win=512,nfft=nfft,hop=hop)
    P1=np.abs(S1)**2; P2=np.abs(S2)**2
    M1=(P1/(P1+P2+1e-10)).astype(np.float32)
    return M1, (1.0-M1).astype(np.float32)

# ---------- Numba-accelerated Viterbi pair tracker ----------
from numba import njit

@njit(cache=False)
def _viterbi_pair_core(fst, pst, mu_l, mu_h, alpha, prior, sig, lam, lamv, theta, maxjump, sep):
    # fst,pst shape (T, K+1), index 0 = unvoiced
    T,K1=fst.shape; S=K1*K1
    NEG=-1.0e18
    back=np.empty((T,S),dtype=np.int16)
    unary=np.empty(S,dtype=np.float64)
    prev=np.empty(S,dtype=np.float64)
    curr=np.empty(S,dtype=np.float64)
    # state q -> i=q//K1, j=q%K1
    for q in range(S):
        i=q//K1; j=q%K1
        u=0.0
        if fst[0,i]>0.0:
            g=np.exp(-0.5*(np.log(fst[0,i]/mu_l)/sig)**2)
            u += alpha*pst[0,i]+prior*g-theta
        if fst[0,j]>0.0:
            g=np.exp(-0.5*(np.log(fst[0,j]/mu_h)/sig)**2)
            u += alpha*pst[0,j]+prior*g-theta
        if fst[0,i]>0.0 and fst[0,j]>0.0:
            if i==j or abs(np.log(fst[0,i]/fst[0,j]))<sep: u=NEG
        unary[q]=u
    for q in range(S): prev[q]=unary[q]
    for t in range(1,T):
        # unary cur
        for q in range(S):
            i=q//K1; j=q%K1; u=0.0
            if fst[t,i]>0.0:
                g=np.exp(-0.5*(np.log(fst[t,i]/mu_l)/sig)**2)
                u += alpha*pst[t,i]+prior*g-theta
            if fst[t,j]>0.0:
                g=np.exp(-0.5*(np.log(fst[t,j]/mu_h)/sig)**2)
                u += alpha*pst[t,j]+prior*g-theta
            if fst[t,i]>0.0 and fst[t,j]>0.0:
                if i==j or abs(np.log(fst[t,i]/fst[t,j]))<sep: u=NEG
            unary[q]=u
        for q in range(S):
            a=q//K1; b=q%K1
            cf1=fst[t,a]; cf2=fst[t,b]
            best=NEG; bi=0
            for p in range(S):
                c=p//K1; d=p%K1
                pf1=fst[t-1,c]; pf2=fst[t-1,d]
                cost=0.0
                # coord 1
                if pf1>0.0 and cf1>0.0:
                    lj=abs(np.log(pf1/cf1))
                    cost += lam*(lj if lj<maxjump else maxjump)
                    if lj>maxjump: cost += 50.0
                elif (pf1>0.0)!=(cf1>0.0):
                    cost += lamv
                # coord 2
                if pf2>0.0 and cf2>0.0:
                    lj=abs(np.log(pf2/cf2))
                    cost += lam*(lj if lj<maxjump else maxjump)
                    if lj>maxjump: cost += 50.0
                elif (pf2>0.0)!=(cf2>0.0):
                    cost += lamv
                val=prev[p]-cost
                if val>best:
                    best=val; bi=p
            curr[q]=best+unary[q]
            back[t,q]=bi
        for q in range(S): prev[q]=curr[q]
    best=NEG; bq=0
    for q in range(S):
        if prev[q]>best: best=prev[q]; bq=q
    path=np.empty(T,dtype=np.int16)
    q=bq
    for t in range(T-1,-1,-1):
        path[t]=q
        if t>0: q=back[t,q]
    o1=np.zeros(T,dtype=np.float32); o2=np.zeros(T,dtype=np.float32)
    c1o=np.full(T,-1.0,dtype=np.float32); c2o=np.full(T,-1.0,dtype=np.float32)
    for t in range(T):
        q=path[t]; i=q//K1; j=q%K1
        if fst[t,i]>0.0:
            o1[t]=fst[t,i]; c1o[t]=pst[t,i]
        if fst[t,j]>0.0:
            o2[t]=fst[t,j]; c2o[t]=pst[t,j]
    return o1,o2,c1o,c2o

def viterbi_pair_fast(prob, fcb, valid, mu_l, mu_h, K=8, alpha=8.0, prior=5.0, sig=0.3, lam=0.3, lamv=0.2, theta=3.0, maxjump=0.35, sep=0.035):
    M,T=prob.shape; K1=K+1
    fst=np.zeros((T,K1),dtype=np.float64); pst=np.zeros((T,K1),dtype=np.float64)
    for t in range(T):
        vv=valid[:,t]&(fcb[:,t]>0); f0=fcb[:,t]; p0=prob[:,t]
        if not vv.any(): continue
        sc=p0+0.3*np.maximum(np.exp(-0.5*(np.log(np.maximum(f0,1)/mu_l)/0.25)**2),np.exp(-0.5*(np.log(np.maximum(f0,1)/mu_h)/0.25)**2))
        q=np.where(vv)[0]; q=q[np.argsort(-sc[q])[:K]]
        fst[t,1:1+len(q)]=f0[q].astype(np.float64); pst[t,1:1+len(q)]=p0[q].astype(np.float64)
    return _viterbi_pair_core(fst,pst,float(mu_l),float(mu_h),float(alpha),float(prior),float(sig),float(lam),float(lamv),float(theta),float(maxjump),float(sep))


# ---------- phase features ----------
def _wrap_phase(a):
    return (a+np.pi)%(2*np.pi)-np.pi

def phase_features(X, tracks, hop=128, nfft=512, sr=8000):
    p1,p2=tracks[0],tracks[1]; T,F=X.shape
    p1=np.asarray(p1[:T],dtype=np.float32); p2=np.asarray(p2[:T],dtype=np.float32)
    if len(p1)<T: p1=np.pad(p1,(0,T-len(p1))); p2=np.pad(p2,(0,T-len(p2)))
    ph=np.angle(X).astype(np.float32)
    f_hz=np.arange(F,dtype=np.float32)*(sr/float(nfft))
    exp_adv=(2*np.pi*f_hz*hop/sr)[None,:]
    dprev=np.zeros_like(ph); dnext=np.zeros_like(ph)
    dprev[1:]=_wrap_phase(ph[1:]-ph[:-1]-exp_adv)
    dnext[:-1]=_wrap_phase(ph[1:]-ph[:-1]-exp_adv)
    dev=np.where(np.arange(T)[:,None]>0,dprev,dnext)
    cosd=np.cos(dev).astype(np.float32); sind=np.sin(dev).astype(np.float32)
    zc=np.exp(1j*dev)
    cs=np.cumsum(np.pad(zc,((2,2),(0,0)),mode='edge'),axis=0)
    coh=np.abs(cs[4:]-cs[:-4])/5.0
    coh=np.clip(coh,0,1).astype(np.float32)
    df=_wrap_phase(ph[:,1:]-ph[:,:-1]); df=np.pad(df,((0,0),(0,1)))
    cosf=np.cos(df).astype(np.float32); sinf=np.sin(df).astype(np.float32)
    feats=[cosd,sind,coh,cosf,sinf]
    for p in (p1,p2):
        coh_t=np.zeros(T,np.float32); prox_t=np.zeros((T,F),np.float32)
        dfb=sr/float(nfft); tgrid=np.arange(T); Kmax=14
        Cs=np.zeros((Kmax,T),np.complex64); mags=np.zeros((Kmax,T),np.float32)
        for k in range(1,Kmax+1):
            fr=k*p; ok=(p>0)&(fr>40)&(fr<3900)
            b=np.clip(np.round(fr/dfb).astype(int),0,F-1)
            C=X[tgrid,b].astype(np.complex64); Cs[k-1]=np.where(ok,C,0); mags[k-1]=np.where(ok,np.abs(C),0)
        zsum=np.zeros(T,np.complex64); wsum=np.zeros(T,np.float32)
        for k in range(1,Kmax):
            w=mags[k]*mags[k-1]; z=Cs[k]*np.conj(Cs[k-1]); z=z/(np.abs(z)+1e-12)
            zsum+=(w*z).astype(np.complex64); wsum+=w
        coh_t=(np.abs(zsum)/(wsum+1e-10)).astype(np.float32)
        for k in range(1,20):
            hz=k*p[:,None]; valid=(p[:,None]>0)&(hz<3900)
            d=(f_hz[None,:]-hz)/np.maximum(12.0,0.025*hz)
            pr=np.exp(-0.5*d*d).astype(np.float32); prox_t=np.maximum(prox_t,np.where(valid,pr,0))
        hnum=np.maximum(np.round(f_hz[None,:]/np.maximum(p[:,None],1)),1)
        hfreq=hnum*p[:,None]; expd=(2*np.pi*(f_hz[None,:]-hfreq)*hop/sr).astype(np.float32)
        res=_wrap_phase(dev-expd)
        cosr=np.cos(res).astype(np.float32); sinr=np.sin(res).astype(np.float32)
        feats += [np.broadcast_to(coh_t[:,None],(T,F)).astype(np.float32),
                  (prox_t*cosr).astype(np.float32),(prox_t*sinr).astype(np.float32),
                  (prox_t*coh_t[:,None]).astype(np.float32)]
    return np.stack(feats,axis=-1).astype(np.float32)
