import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter
from scipy.signal import find_peaks

FS=8000
HARM=20

def stft(x, win, hop, nfft):
    w=np.hanning(win+2)[1:-1]
    pad=win-hop
    xp=np.pad(x,(pad,pad))
    nf=1+(len(xp)-win)//hop
    idx=np.arange(win)[None,:]+hop*np.arange(nf)[:,None]
    fr=xp[idx]*w
    return np.fft.rfft(fr,nfft,axis=1).T, w

def istft(X, win, hop, nfft, length, w):
    fr=np.fft.irfft(X.T,nfft,axis=1)[:,:win]
    nf=fr.shape[0]
    out=np.zeros(nf*hop+win); wsum=np.zeros_like(out)
    for t in range(nf):
        out[t*hop:t*hop+win]+=fr[t]*w
        wsum[t*hop:t*hop+win]+=w*w
    out/=np.maximum(wsum,1e-8)
    pad=win-hop
    return out[pad:pad+length]

def acf_f0(fr):
    fr=fr-fr.mean(); n=len(fr); N=1<<int(np.ceil(np.log2(2*n)))
    F=np.fft.rfft(fr,N); ac=np.fft.irfft(F*np.conj(F),N)[:n]; ac/=(ac[0]+1e-9)
    lo=int(FS/400); hi=int(FS/60); seg=ac[lo:hi+1]
    pk,_=find_peaks(seg)
    if len(pk)==0: return 0.0,0.0
    pk=pk+lo; pk=pk[np.argsort(-ac[pk])]
    p=pk[0]; return FS/p, ac[p]

def fit_harm(fr,f0,H=HARM,ridge=1e-3):
    n=len(fr); t=np.arange(n)
    ph=2*np.pi*f0/FS*t
    z=np.exp(1j*ph); zh=np.ones(n,dtype=complex); cols=[]
    for h in range(1,H+1):
        zh=zh*z
        if h*f0>3800: break
        cols.append(zh.real); cols.append(zh.imag)
    if not cols: return np.zeros(n)
    A=np.stack(cols,1)
    G=A.T@A; G+=ridge*np.trace(G)/G.shape[0]*np.eye(G.shape[0])
    c=np.linalg.solve(G,A.T@fr)
    return A@c

def ls_two(x,win=512,hop=64,iters=1):
    w=np.hanning(win+2)[1:-1]
    xp=np.pad(x,(win-hop,win-hop)); nf=1+(len(xp)-win)//hop
    f1=np.zeros(nf); f2=np.zeros(nf); c1=np.zeros(nf); c2=np.zeros(nf)
    for t in range(nf):
        fr=xp[t*hop:t*hop+win]*w
        a,ca=acf_f0(fr); f1[t]=a; c1[t]=ca
        if a<=0: continue
        r=fr-fit_harm(fr,a)
        b,cb=acf_f0(r); f2[t]=b; c2[t]=cb
        for _ in range(iters):
            if b>0:
                r2=fr-fit_harm(fr,b)
                a2,ca2=acf_f0(r2)
                if a2>0: f1[t]=a2; c1[t]=ca2; a=a2
                r=fr-fit_harm(fr,a)
                b,cb=acf_f0(r); f2[t]=b; c2[t]=cb
    return f1,f2,c1,c2

def smooth_track(f, win=5):
    return median_filter(f,size=win,mode='nearest')

def harmonic_mask(mag, f1, f2, df, sigma=30.0, p=2.0, floor=0.5, norm=True, binary=False):
    F,T=mag.shape
    freqs=np.arange(F)*df
    gs=[]
    for f0 in (f1,f2):
        hf=f0[:,None]*np.arange(1,HARM+1)[None,:]
        b=hf/df; i0=np.clip(np.floor(b).astype(int),0,F-2); fr=b-i0
        tt=np.arange(T)[:,None]
        ah=mag[i0,tt]*(1-fr)+mag[i0+1,tt]*fr
        ah=np.where(hf<3900,ah,0.0)
        if norm: ah=ah/(ah.max(axis=1,keepdims=True)+1e-9)
        d=freqs[None,None,:]-hf[:,:,None]
        g=np.sum(ah[:,:,None]*np.exp(-0.5*(d/sigma)**2),axis=1)
        g=np.where(f0[:,None]>0,g,0.0)
        gs.append(g.T)
    g1,g2=gs
    if binary:
        m1=(g1>g2).astype(float)
        m1=np.where((g1+g2)<1e-6,floor,m1)
    else:
        d1=g1**p; d2=g2**p; tot=d1+d2
        m1=np.where(tot>1e-6,d1/(tot+1e-9),floor)
    return np.stack([m1,1-m1])

def separate(x, ret_debug=False, iters=1, sigma=15.0, p=2.0, dev=0.35, margin=0.15):
    n=len(x)
    f1,f2,c1,c2=ls_two(x,iters=iters)
    f1=smooth_track(f1,5); f2=smooth_track(f2,5)
    Xm,wm=stft(x,256,64,512); magm=np.abs(Xm); dfm=FS/512
    Tm=Xm.shape[1]
    def align(f): return f[np.clip(np.arange(Tm)+2,0,len(f)-1)]
    f1m=align(f1); f2m=align(f2)
    F,T=magm.shape; freqs=np.arange(F)*dfm; gs=[]
    for f0 in (f1m,f2m):
        hf=f0[:,None]*np.arange(1,HARM+1)[None,:]
        bb=hf/dfm;i0=np.clip(np.floor(bb).astype(int),0,F-2);fr=bb-i0;tt=np.arange(T)[:,None]
        ah=magm[i0,tt]*(1-fr)+magm[i0+1,tt]*fr;ah=np.where(hf<3900,ah,0)
        d=freqs[None,None,:]-hf[:,:,None]
        g=np.sum(ah[:,:,None]*np.exp(-0.5*(d/sigma)**2),axis=1)
        g=np.where(f0[:,None]>0,g,0);gs.append(g.T)
    g1,g2=gs
    r=(g1-g2)/(g1+g2+1e-9)
    rr=np.sign(r)*np.clip((np.abs(r)-margin)/(1-margin),0,1)
    m1=0.5+dev*rr
    est=[istft(Xm*m1,256,64,512,n,wm),istft(Xm*(1-m1),256,64,512,n,wm)]
    if ret_debug: return np.array(est),(f1,f2,m1)
    return np.array(est)

F0MIN,F0MAX,F0STEP=55.0,420.0,2.0
GRID=np.arange(F0MIN,F0MAX,F0STEP)
NG=len(GRID)
HARM_S=18
HFREQ=GRID[:,None]*np.arange(1,HARM_S+1)[None,:]
HWS=np.ones(HARM_S)/np.arange(1,HARM_S+1)**0.5

def salience(mag, df):
    sal=np.zeros((NG,mag.shape[1]))
    for h in range(HARM_S):
        b=HFREQ[:,h]/df
        i0=np.clip(np.floor(b).astype(int),0,mag.shape[0]-2); fr=b-i0
        sal+=HWS[h]*((1-fr)[:,None]*mag[i0]+fr[:,None]*mag[i0+1])
    return sal

def _sal(mag,df):
    env=uniform_filter1d(mag,size=60,axis=0,mode='nearest')+1e-6
    return salience((mag/env)**0.6,df)
