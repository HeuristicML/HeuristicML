import numpy as np
from scipy.ndimage import uniform_filter1d
from sep import stft,smooth_track,FS
from vecpitch import vec_comb_two
HF=16
def feats(x,Xm,ret_pitch=False):
    mag=np.abs(Xm);F,T=mag.shape;df=FS/512
    f1,f2=vec_comb_two(x);f1=smooth_track(f1,5);f2=smooth_track(f2,5)
    def al(f): return f[np.clip(np.arange(T)+2,0,len(f)-1)]
    f1=al(f1);f2=al(f2)
    # sort pitches by value per frame (low, high); keep zero handling
    lo=np.minimum(f1,f2); hi=np.maximum(f1,f2)
    # when one is zero, treat zero as 'missing' -> put nonzero as both? keep lo=0
    lm=np.log(mag+1e-6);freqs=np.arange(F)*df
    def harm(f0):
        f0s=np.maximum(f0,1e-3)
        k=np.clip(np.round(freqs[:,None]/f0s[None,:]),1,HF)
        nearest=k*f0s[None,:];d=np.abs(freqs[:,None]-nearest)
        valid=(nearest<3900)&(f0[None,:]>0)
        b=nearest/df;i0=np.clip(np.floor(b).astype(int),0,F-2);fr=b-i0
        ah=mag[i0,np.arange(T)[None,:]]*(1-fr)+mag[i0+1,np.arange(T)[None,:]]*fr
        g=np.where(valid,ah*np.exp(-0.5*(d/20.0)**2),0.0)
        return g,np.where(valid,d/f0s[None,:],2.0)
    gl,dl=harm(lo); gh,dh=harm(hi)
    specmean=uniform_filter1d(lm,size=15,axis=0,mode='nearest')
    fl=[lm,np.roll(lm,1,0),np.roll(lm,-1,0),np.roll(lm,2,0),np.roll(lm,-2,0),
        np.roll(lm,1,1),np.roll(lm,-1,1),np.roll(lm,2,1),np.roll(lm,-2,1),
        np.roll(lm,3,1),np.roll(lm,-3,1),
        np.log(gl+1e-6),np.log(gh+1e-6),dl,dh,
        np.broadcast_to(lo[None,:]/400,(F,T)),np.broadcast_to(hi[None,:]/400,(F,T)),
        np.broadcast_to((freqs/4000)[:,None],(F,T)),
        np.broadcast_to(np.log(mag.sum(0)+1e-6)[None,:],(F,T)),
        lm-specmean]
    X=np.stack([f.ravel() for f in fl],1).astype(np.float32)
    if ret_pitch: return X,(lo,hi,gl,gh)
    return X
