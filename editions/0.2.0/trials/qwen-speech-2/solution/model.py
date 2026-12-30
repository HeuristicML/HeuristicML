import numpy as np, soundfile as sf, glob, os, time
from sep import stft,istft,FS
from mlfeat3 import feats
from vecpitch import vec_comb_two
from scipy.ndimage import median_filter
from sklearn.ensemble import RandomForestRegressor

def medpitch(s):
    f,_=vec_comb_two(s);v=f[f>0];return float(np.median(v)) if len(v) else 0.0

def extract(split_dir, n, spf, rng):
    fs=sorted(glob.glob(os.path.join(split_dir,'input','*.wav')))[:n]
    Xs=[];Ys=[]
    for f in fs:
        b=os.path.basename(f)
        x,_=sf.read(f,dtype='float64')
        s1,_=sf.read(os.path.join(split_dir,'s1',b),dtype='float64')
        s2,_=sf.read(os.path.join(split_dir,'s2',b),dtype='float64')
        Xm,wm=stft(x,256,64,512);X=feats(x,Xm)
        A,_=stft(s1,256,64,512);B,_=stft(s2,256,64,512)
        ma=np.abs(A);mb=np.abs(B)
        irm=(ma/(ma+mb+1e-9)) if medpitch(s1)<=medpitch(s2) else (mb/(ma+mb+1e-9))
        irm=irm.ravel()
        idx=rng.choice(len(X),size=min(spf,len(X)),replace=False)
        Xs.append(X[idx]);Ys.append(irm[idx].astype(np.float32))
    if not Xs: return None,None
    return np.concatenate(Xs),np.concatenate(Ys)

def train_model(train_dir='/data/train', dev_dir='/data/dev', ntrain=700, ndev=300,
                spf=1500, ntrees=35, depth=14, time_budget=1700):
    rng=np.random.default_rng(0); t0=time.time()
    Xtr,Ytr=extract(train_dir,ntrain,spf,rng)
    Xde,Yde=(None,None)
    if dev_dir and os.path.isdir(dev_dir) and time.time()-t0<time_budget*0.6:
        Xde,Yde=extract(dev_dir,ndev,spf,rng)
    if Xde is not None:
        X=np.concatenate([Xtr,Xde]);Y=np.concatenate([Ytr,Yde])
    else:
        X,Y=Xtr,Ytr
    rf=RandomForestRegressor(n_estimators=ntrees,max_depth=depth,min_samples_leaf=20,
                             n_jobs=4,random_state=0).fit(X,Y)
    return rf

def predict_mask(rf,x,Xm):
    F,T=Xm.shape
    irm=np.clip(rf.predict(feats(x,Xm)).reshape(F,T),0,1)
    m=np.clip((irm-0.5)*2.3+0.5,0,1)
    m=median_filter(m,(1,7),mode='nearest')
    return m

def separate_rf(rf,x):
    n=len(x)
    Xm,wm=stft(x,256,64,512)
    m=predict_mask(rf,x,Xm)
    e1=istft(Xm*m,256,64,512,n,wm);e2=istft(Xm*(1-m),256,64,512,n,wm)
    return np.array([e1,e2])
