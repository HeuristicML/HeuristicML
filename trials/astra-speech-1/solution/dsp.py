"""Short-time analysis, training targets and interface to C++ feature extraction."""
from common import *
from functools import lru_cache
import scipy.fft as fft
import scipy.ndimage as ndi
import soundfile as sf

train='/data/train'
dev='/data/dev'
def files(split,seed=5843):
    p=os.path.join(split,'input')
    x=sorted([os.path.join(p,f) for f in os.listdir(p) if f.endswith('.wav')])
    np.random.default_rng(seed).shuffle(x)
    return x

def read(path):
    return sf.read(path,dtype='float32')[0]
def source(path,k):
    return read(path.replace('/input/',f'/s{k}/'))

WIN=320
NFFT=512
HOP=80
NB=NFFT//2+1
NORM=20*4/WIN
WINFUN=(.5+.5*np.cos(2*np.pi*(np.arange(WIN)-WIN//2)/WIN)).astype('f')

def stft(x):
    a=np.pad(x,(WIN//2,WIN//2))
    return fft.rfft(np.lib.stride_tricks.sliding_window_view(a,WIN)[::HOP]*(NORM*WINFUN),NFFT,axis=-1)

def istft(y,n):
    a=fft.irfft(y,axis=-1)[:,:WIN]*WINFUN
    b=np.zeros((len(y)-1)*HOP+WIN,'f'); w=np.zeros_like(b)
    for i in range(WIN//HOP):
        r=a[i::WIN//HOP]; j=i*HOP
        b[j:j+r.size]+=r.ravel(); w[j:j+r.size].reshape(r.shape)[:]+=WINFUN**2
    return (b[WIN//2:WIN//2+n]/np.maximum(w[WIN//2:WIN//2+n],.1))/NORM

NPC=10

def pitchdata(X,full=True):
    p=empty(len(X),NPC,4)
    z=empty(len(X),NPC,120) if full else None
    k=lib.pitches(*arr(len(X),np.abs(X),p,z))
    if full:
        return p,z[:,:,:k]
    cf=empty(len(X),4)
    lib.cleanpitch(*arr(len(X),p,cf))
    return cf

def cleanprob(c):
    return (np.clip((c[...,1]+c[...,2]-.36)*3.4,0,1)*np.minimum(c[...,3]*4,1))

def pitchtarget(p,c):
    # p [T,NPC,4], c [T,2,4]
    u=np.abs(p[:,:,None,0]-c[:,None,:,0])/(1.5+.016*c[:,None,:,0])
    y=cleanprob(c)[:,None,:]*np.exp(-.5*np.maximum(0,u-.78)**2)
    return y.max(axis=-1)

def cleanrefs(path):
    return np.stack([stft(source(path,k)) for k in (1,2)],axis=1)

def refpitches(S):
    return np.stack([pitchdata(S[:,k],False) for k in (0,1)],axis=1)

# Reassignment using auxiliary short-time transforms
DWIN=f32(.5*NFFT/WIN*np.sin(2*np.pi*(np.arange(WIN)-WIN//2)/WIN))
TWIN=f32((np.arange(WIN)-WIN//2)*(2/WIN)*WINFUN)

def analysis(x):
    a=np.pad(x,(WIN//2,WIN//2))
    b=np.lib.stride_tricks.sliding_window_view(a,WIN)[::HOP]
    return tuple(fft.rfft(b*(NORM*w),NFFT,axis=-1) for w in (WINFUN,DWIN,TWIN))

def tffeat(a,h,ix):
    X,D,T=a
    z=empty(len(ix),139)
    k=lib.tf_feats(*arr(len(X),X,D,T,h,len(ix),ix,z))
    return z[:,:k]

def masktarget(S,c,h):
    # choose target according to local pitch correspondence
    A=np.abs(S)**2; e=A.sum(axis=2)
    u=np.abs(h[:,:,None,0]-c[:,None,:,0])/(2+.025*c[:,None,:,0])
    w=(.2+.8*cleanprob(c))[:,None,:] * (h[:,:,1:2]+.20)*np.exp(-.5*u**2)*e[:,None,:]**.4
    d=(w[:,0]-w[:,1]); r=d[:,0]-d[:,1]+.16*(e[:,0]**.4-e[:,1]**.4)
    sg=(2*(r>0)-1).astype('f')
    # regularized phase-sensitive target
    y=(A[:,0]-A[:,1])*sg[:,None]
    y/= .72*np.abs(S[:,0]+S[:,1])**2+.28*(A[:,0]+A[:,1])+1e-9
    return y.clip(-1.15,1.15)

def pairfeat(X,h,m,ix,iy):
    ix=np.ascontiguousarray(ix,dtype=np.int32);iy=np.ascontiguousarray(iy,dtype=np.int32)
    z=empty(len(ix),192)
    k=lib.pair_feats(*arr(len(X),X,m,h,len(ix),ix,iy,z))
    return z[:,:k]

def labels(S,m):
    e=np.abs(S)**2
    d=((e[:,0]-e[:,1])*m).sum(-1)
    sg=np.where(d>0,1.,-1.).astype('f')
    return sg,np.clip(abs(d)**.25,.24,1.7)

# Efficient transform variants (extra 60-ms resolution for final estimation)
@lru_cache(None)
def windows(W):
    r=(np.arange(W)-W//2)/W
    w=(.5+.5*np.cos(2*np.pi*r)).astype('f')
    return w,f32(.5*NFFT/W*np.sin(2*np.pi*r)),f32(2*r*w)

def xa(x,W=480,all=True):
    a=np.pad(x,(W//2,W//2));b=np.lib.stride_tricks.sliding_window_view(a,W)[::HOP]
    w=windows(W)
    if not all:return fft.rfft(b*(w[0]*(20*4/W)),NFFT,axis=-1)
    return tuple(fft.rfft(b*(s*(20*4/W)),NFFT,axis=-1) for s in w)

def xs(y,n,W=480):
    win=windows(W)[0]
    a=fft.irfft(y,axis=-1)[:,:W]*win
    b=np.zeros((len(y)-1)*HOP+W,'f'); w=np.zeros_like(b)
    for i in range(W//HOP):
        r=a[i::W//HOP]; j=i*HOP
        b[j:j+r.size]+=r.ravel(); w[j:j+r.size].reshape(r.shape)[:]+=win**2
    return (b[W//2:W//2+n]/np.maximum(w[W//2:W//2+n],.1))/(20*4/W)

def ftarget(S,X,diff,z):
    A=np.abs(S)**2; w=A[:,0]+A[:,1]
    d=A[:,0]-A[:,1]
    sd=np.sign(np.real(((S[:,0]-S[:,1])*np.conj(diff)).sum()))
    sg=sd*np.where(z<0,-1,1).astype('f')
    y=d/(.75*np.abs(X)**2+.25*w+1.e-8)
    return y.clip(-1.15,1.15)*sg[:,None]
