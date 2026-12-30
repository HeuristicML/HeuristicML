import numpy as np
FS=8000
def vec_comb_two(x,win=512,hop=64):
    w=np.hanning(win+2)[1:-1]
    pad=win-hop;xp=np.pad(x,(pad,pad));nf=1+(len(xp)-win)//hop
    idx=np.arange(win)[None,:]+hop*np.arange(nf)[:,None]
    fr=xp[idx]*w
    fr=fr-fr.mean(1,keepdims=True)
    N=1024
    F=np.fft.rfft(fr,N,axis=1)
    ac=np.fft.irfft(F*np.conj(F),N,axis=1)[:,:win]
    ac/= (ac[:,0:1]+1e-9)
    lo=int(FS/400);hi=int(FS/60)
    seg=ac[:,lo:hi+1]
    lag=seg.argmax(1)+lo
    # parabolic
    t=np.arange(nf)
    y0=ac[t,lag-1];y1=ac[t,lag];y2=ac[t,lag+1]
    d=0.5*(y0-y2)/(y0-2*y1+y2+1e-12)
    lagf=lag+d
    f1=FS/lagf
    conf1=y1
    # comb null f1
    P1=np.round(FS/f1).astype(int)
    n=np.arange(win)[None,:]
    src=n-P1[:,None]
    valid=src>=0
    src=np.clip(src,0,win-1)
    shifted=np.take_along_axis(fr,src,axis=1)
    shifted=np.where(valid,shifted,0.0)
    y=fr-shifted
    F2=np.fft.rfft(y,N,axis=1)
    ac2=np.fft.irfft(F2*np.conj(F2),N,axis=1)[:,:win]
    ac2/=(ac2[:,0:1]+1e-9)
    seg2=ac2[:,lo:hi+1].copy()
    # exclude lags related to P1
    lags=np.arange(lo,hi+1)[None,:]
    r=lags/np.maximum(P1[:,None],1)
    bad=np.zeros_like(r,bool)
    for q in [0.5,1,2,3,1/3]:
        bad|=np.abs(r-q)/q<0.06
    seg2[bad]=-1
    lag2=seg2.argmax(1)+lo
    y0=ac2[t,lag2-1];y1=ac2[t,lag2];y2=ac2[t,lag2+1]
    d2=0.5*(y0-y2)/(y0-2*y1+y2+1e-12)
    f2=FS/(lag2+d2)
    f2=np.where(y1>0.15,f2,0.0)
    f1=np.where(conf1>0.2,f1,0.0)
    return f1,f2
