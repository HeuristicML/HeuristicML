import numpy as np, soundfile as sf
NFFT=256; HOP=64
WIN=np.sqrt(np.hanning(NFFT+1)[:-1]).astype(np.float32)
def si_sdr(reference, estimate):
    s = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    s, y = s - s.mean(), y - y.mean()
    projected = s * (np.sum(s*y) / (np.sum(s*s) + 1e-8))
    return 10*np.log10(np.sum(projected**2) / (np.sum((y-projected)**2) + 1e-8) + 1e-8)
PAD=NFFT//2
def stft(x):
    n,h=NFFT,HOP
    xp=np.pad(x,(PAD,PAD))
    nfr=1+len(xp)//h
    xp=np.pad(xp,(0,(nfr-1)*h+n-len(xp)))
    idx=np.arange(n)[None,:]+h*np.arange(nfr)[:,None]
    return np.fft.rfft(xp[idx]*WIN,axis=1).astype(np.complex64)
def istft(X, T):
    n,h=NFFT,HOP
    x=np.fft.irfft(X,axis=1).astype(np.float32)*WIN
    out=np.zeros((X.shape[0]-1)*h+n,dtype=np.float32); ws=np.zeros_like(out)
    w2=WIN*WIN
    for i in range(X.shape[0]):
        out[i*h:i*h+n]+=x[i]; ws[i*h:i*h+n]+=w2
    return out[PAD:PAD+T]/ws[PAD:PAD+T]
def load(root, name):
    x,_=sf.read(f'{root}/input/{name}',dtype='float32')
    return x
def load_src(root,name):
    s1,_=sf.read(f'{root}/s1/{name}',dtype='float32')
    s2,_=sf.read(f'{root}/s2/{name}',dtype='float32')
    return s1,s2
def score(root,name,m1,m2):
    """m1,m2: estimates (may be shorter/longer). returns best-assignment SI-SDRi"""
    x=load(root,name); s1,s2=load_src(root,name); T=len(x)
    for m in (m1,m2):
        if len(m)<T: m=np.pad(m,(0,T-len(m)))
        else: m=m[:T]
    base=0.5*(si_sdr(s1,x)+si_sdr(s2,x))
    a=0.5*(si_sdr(s1,m1)+si_sdr(s2,m2)); b=0.5*(si_sdr(s1,m2)+si_sdr(s2,m1))
    return max(a,b)-base, base
