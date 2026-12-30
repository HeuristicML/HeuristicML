#!/usr/bin/env python3
import os, sys, glob, time, json, warnings
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from scipy.fft import irfft
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import RandomForestRegressor

SR=8000
NFFT=512
WIN=320
HOP=160
SEED=1729
FRAMES_PER_UTT=64
MAX_TRAIN=6000
N_TREES=24
MAX_DEPTH=14
MIN_LEAF=16

# Mel-like bands for frame context and optional speaker tracking.
def melbank(nfft=NFFT, sr=SR, nmel=24):
    def hz2mel(h): return 2595.0*np.log10(1.0+h/700.0)
    def mel2hz(m): return 700.0*(10.0**(m/2595.0)-1.0)
    points=mel2hz(np.linspace(hz2mel(0.0),hz2mel(sr/2),nmel+2))
    freqs=np.arange(nfft//2+1)*(sr/nfft)
    b=np.zeros((nmel,len(freqs)),np.float32)
    for j in range(nmel):
        l,c,r=points[j:j+3]
        b[j]=np.maximum(0.0,np.minimum((freqs-l)/max(c-l,1e-6),(r-freqs)/max(r-c,1e-6)))
    b/=np.maximum(b.sum(axis=1,keepdims=True),1e-8)
    return b

MEL=melbank()

def stft0(x):
    return stft(np.asarray(x,dtype=np.float32),fs=SR,window='hann',nperseg=WIN,noverlap=WIN-HOP,nfft=NFFT,boundary='zeros',padded=True)[2].astype(np.complex64)

def istft0(z,n):
    x=istft(z,fs=SR,window='hann',nperseg=WIN,noverlap=WIN-HOP,nfft=NFFT,input_onesided=True,boundary=True)[1]
    if len(x)<n: x=np.pad(x,(0,n-len(x)))
    return x[:n].astype(np.float32)

def pitch_track(z, minlag=20, maxlag=110):
    """Autocorrelation pitch and voicing estimates from the supplied STFT frames."""
    p=np.abs(z).astype(np.float32)**2
    ac=irfft(p,n=NFFT,axis=0).real.astype(np.float32)
    r0=np.maximum(ac[0],1e-12)
    lags=np.arange(minlag,maxlag+1)
    # The overlap correction keeps high-lag peaks from being penalized by the window.
    vals=(ac[lags]/r0[None,:])*(WIN/(WIN-lags[:,None]))
    # reject negative correlations as voicing evidence
    ix=np.argmax(vals,axis=0)
    conf=np.clip(vals[ix,np.arange(vals.shape[1])],-1.0,1.0)
    lag=lags[ix].astype(np.float32)
    # Parabolic refinement about the best lag.
    for j in range(len(lag)):
        if 0 < ix[j] < len(lags)-1:
            yy=vals[ix[j]-1:ix[j]+2,j]
            den=yy[0]-2.0*yy[1]+yy[2]
            if abs(den)>1e-8:
                lag[j]+=np.clip(0.5*(yy[0]-yy[2])/den,-0.5,0.5)
    f0=SR/np.maximum(lag,1.0)
    return f0.astype(np.float32), conf.astype(np.float32)

def feature_matrix(z):
    """Frame-local normalized log spectra, spectral envelope and short context."""
    mag=np.abs(z).astype(np.float32)
    power=mag*mag
    # Log magnitudes relative to per-frame RMS are robust to source-level variation.
    rms=np.sqrt(np.mean(power,axis=0)+1e-12)
    lev=(20.0*np.log10(rms+1e-8)).astype(np.float32)
    db=20.0*np.log10(mag+1e-7)
    rel=np.clip((db-lev[None,:]),-55.0,25.0)/25.0
    # mel power shares and overall level
    mp=MEL@power
    tot=np.sum(power,axis=0)+1e-10
    mlog=np.clip(np.log10(mp/tot[None,:]+1e-8),-8.0,0.0)/4.0
    level=np.clip((lev+50.0)/30.0,-1.0,1.0)
    # Short temporal context; edge-replicated so all rows have equal dimension.
    R=np.pad(rel,((0,0),(1,1)),mode='edge')
    L=np.pad(mlog,((0,0),(1,1)),mode='edge')
    E=np.pad(level,(1,1),mode='edge')
    # Dimensions: 3 x (257 log bins + 24 mel bins) plus 3 levels and 3 level deltas.
    x=np.concatenate([R[:,0:-2].T,R[:,1:-1].T,R[:,2:].T,
                      L[:,0:-2].T,L[:,1:-1].T,L[:,2:].T,
                      np.stack([E[0:-2],E[1:-1],E[2:]],axis=1),
                      np.stack([E[1:-1]-E[0:-2],E[2:]-E[1:-1],np.mean(mlog[1:,:],axis=0)],axis=1)],axis=1)
    return x.astype(np.float32,copy=False),mag

def target_mask(z1,z2):
    p1=np.abs(z1).astype(np.float32)**2
    p2=np.abs(z2).astype(np.float32)**2
    f1,c1=pitch_track(z1);f2,c2=pitch_track(z2)
    valid1=(c1>0.32)&(f1>65)&(f1<430)&(p1.sum(axis=0)>1e-8)
    valid2=(c2>0.32)&(f2>65)&(f2<430)&(p2.sum(axis=0)>1e-8)
    med1=np.median(f1[valid1]) if np.any(valid1) else 0.0
    med2=np.median(f2[valid2]) if np.any(valid2) else 0.0
    global_hi=0 if med1>=med2 else 1
    choose1=np.full(len(f1),global_hi==0,dtype=bool)
    both=valid1&valid2
    one1=valid1&~valid2;one2=valid2&~valid1
    choose1[both]=f1[both]>=f2[both]
    choose1[one1]=True
    choose1[one2]=False
    # Power-ratio Wiener target; for silent frames the value has negligible effect.
    den=p1+p2+1e-10
    out=np.where(choose1[None,:],p1/den,p2/den)
    return out.astype(np.float32),p1,p2

def fit_model(train_dir):
    rng=np.random.default_rng(SEED)
    files=sorted(glob.glob(os.path.join(train_dir,'input','*.wav')))
    if len(files)>MAX_TRAIN:
        ix=np.sort(rng.choice(len(files),size=MAX_TRAIN,replace=False))
        files=[files[i] for i in ix]
    xs=[]; ys=[]
    t0=time.time(); used=0
    for i,f in enumerate(files):
        name=os.path.basename(f)
        try:
            mix,_=sf.read(f,dtype='float32')
            a,_=sf.read(os.path.join(train_dir,'s1',name),dtype='float32')
            b,_=sf.read(os.path.join(train_dir,'s2',name),dtype='float32')
            n=min(len(mix),len(a),len(b)); mix=mix[:n];a=a[:n];b=b[:n]
            zm=stft0(mix); z1=stft0(a);z2=stft0(b)
            x,mag=feature_matrix(zm)
            y,p1,p2=target_mask(z1,z2)
            T=x.shape[0]
            if T==0: continue
            # Mix uniform coverage with mild speech-energy weighting.
            e=(p1+p2).mean(axis=0)
            probs=(e+1e-9)**0.20
            probs=0.55*probs/probs.sum()+0.45/T
            k=min(FRAMES_PER_UTT,T)
            ts=rng.choice(T,size=k,replace=False,p=probs)
            xs.append(x[ts]);ys.append(y[:,ts].T)
            used+=1
        except Exception as exc:
            print('skipped one training record:',type(exc).__name__,file=sys.stderr)
        if (i+1)%500==0:
            print('fit data',i+1,'/',len(files),'elapsed',round(time.time()-t0,1),flush=True)
    if not xs:
        raise RuntimeError('No training pairs were available')
    X=np.concatenate(xs,axis=0).astype(np.float32,copy=False)
    Y=np.concatenate(ys,axis=0).astype(np.float32,copy=False)
    del xs,ys
    print('fit arrays',X.shape,Y.shape,'used',used,'seconds',round(time.time()-t0,1),flush=True)
    model=RandomForestRegressor(n_estimators=N_TREES,max_depth=MAX_DEPTH,
              min_samples_leaf=MIN_LEAF,max_features=0.18,
              bootstrap=True,max_samples=0.75,n_jobs=4,random_state=SEED,
              criterion='squared_error')
    model.fit(X,Y)
    print('forest fitted; seconds',round(time.time()-t0,1),flush=True)
    return model

def estimate_mask(model,z):
    X,mag=feature_matrix(z)
    pred=model.predict(X).astype(np.float32,copy=False)
    # Mild temporal/frequency denoising of independent tree leaf means.
    pred=gaussian_filter(pred,sigma=(0.35,0.45),mode='nearest')
    pred=np.clip(pred,1e-3,1.0-1e-3)
    # Slight sharpening compensates regression toward 1/2.
    q=pred**2.5
    pred=q/(q+(1.0-pred)**2.5+1e-8)
    return pred.T.astype(np.float32),mag

def estimate_output_pitch(zmask):
    f,c=pitch_track(zmask)
    p=np.abs(zmask).astype(np.float32)**2
    energy=p.sum(axis=0)
    active=(c>0.30)&(f>65)&(f<430)&(energy>max(float(energy.max())*1e-5,1e-10))
    return f,active,c

def tracking_order(z,mask):
    """Reorder instantaneous high/low-pitch masks into two smooth pitch streams."""
    A=z*mask; B=z*(1.0-mask)
    fa,va,ca=estimate_output_pitch(A)
    fb,vb,cb=estimate_output_pitch(B)
    # Mel-envelope features stabilize assignment where pitch is weak.
    def emb(q):
        p=np.abs(q).astype(np.float32)**2
        mp=MEL@p
        lg=np.log(mp+1e-9)
        lg-=np.mean(lg,axis=0,keepdims=True)
        # Light smoothing suppresses frame-to-frame phonetic variance.
        return gaussian_filter(lg.T,sigma=(2.0,0.0),mode='nearest')
    ea=emb(A);eb=emb(B)
    T=mask.shape[1]
    if T<2: return mask
    # Pairwise dynamic programming for the two possible source assignments.
    dp=np.zeros(2,dtype=np.float64)
    back=np.zeros((T,2),np.int8)
    pitch_scale=1.0
    env_scale=0.12
    switch_penalty=0.025
    for t in range(1,T):
        same=0.0; cross=0.0
        if va[t] and va[t-1]: same+=min(abs(np.log(fa[t]/fa[t-1])),1.2)*pitch_scale
        if vb[t] and vb[t-1]: same+=min(abs(np.log(fb[t]/fb[t-1])),1.2)*pitch_scale
        if va[t] and vb[t-1]: cross+=min(abs(np.log(fa[t]/fb[t-1])),1.2)*pitch_scale
        if vb[t] and va[t-1]: cross+=min(abs(np.log(fb[t]/fa[t-1])),1.2)*pitch_scale
        same+=env_scale*(np.mean((ea[t]-ea[t-1])**2)+np.mean((eb[t]-eb[t-1])**2))
        cross+=env_scale*(np.mean((ea[t]-eb[t-1])**2)+np.mean((eb[t]-ea[t-1])**2))
        # a small persistence prior avoids arbitrary swaps in silent/ambiguous spans
        trans=np.array([[same,switch_penalty+cross],[switch_penalty+cross,same]])
        nd=np.empty(2)
        for s in range(2):
            vals=dp+trans[:,s]
            pr=int(np.argmin(vals)); nd[s]=vals[pr];back[t,s]=pr
        dp=nd
    st=np.zeros(T,np.int8);st[-1]=int(np.argmin(dp))
    for t in range(T-1,0,-1): st[t-1]=back[t,st[t]]
    out=mask.copy()
    out[:,st==1]=1.0-out[:,st==1]
    return out

def process_one(model,path,outdir,do_track=True):
    x,sr=sf.read(path,dtype='float32')
    if x.ndim!=1: x=np.mean(x,axis=1,dtype=np.float32)
    if sr!=SR: raise ValueError('expected 8 kHz input')
    z=stft0(x)
    m,_=estimate_mask(model,z)
    if do_track:
        m=tracking_order(z,m)
    a=istft0(z*m,len(x));b=istft0(z*(1.0-m),len(x))
    os.makedirs(outdir,exist_ok=True)
    target=os.path.join(outdir,os.path.splitext(os.path.basename(path))[0]+'.f32')
    with open(target,'wb') as q:
        np.stack([a,b]).astype('<f4',copy=False).tofile(q)

def main():
    train_dir=os.environ.get('TRAIN_DIR','/data/train')
    test_dir=os.environ.get('TEST_DIR','/data/test')
    outdir=os.environ.get('OUT_DIR','/output')
    model=fit_model(train_dir)
    files=sorted(glob.glob(os.path.join(test_dir,'input','*.wav')))
    print('processing',len(files),'mixtures',flush=True)
    t0=time.time()
    for i,f in enumerate(files):
        process_one(model,f,outdir,do_track=False)
        if (i+1)%100==0: print('separated',i+1,'/',len(files),'elapsed',round(time.time()-t0,1),flush=True)

if __name__=='__main__':
    main()
