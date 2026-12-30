import os, subprocess, ctypes, numpy as np, soundfile as sf, glob
import scipy.fft as sfft
HERE=os.path.dirname(os.path.abspath(__file__))
CACHE=os.environ.get('SEP_CACHE','/work/cache'); os.makedirs(CACHE,exist_ok=True)
def build():
    """Compile the C++ helper into the first directory that is writable and allows executable mappings."""
    import shutil
    src=os.path.join(HERE,'sep.cpp')
    for d in (CACHE,os.path.join(HERE,'_build'),'/dev/shm/_sep_build','/var/tmp/_sep_build','/output/_sep_build'):
        try:
            os.makedirs(d,exist_ok=True); so=os.path.join(d,'libsep.so')
            if not os.path.exists(so) or os.path.getmtime(so)<os.path.getmtime(src):
                subprocess.check_call(['g++','-O3','-march=native','-ffast-math','-fopenmp','-shared','-fPIC','-std=c++17','-o',so,src])
            l=ctypes.CDLL(so)
            if d.startswith('/output'): shutil.rmtree(d,ignore_errors=True)
            return l
        except (OSError,subprocess.CalledProcessError) as e: err=e
        if d.startswith('/output'): shutil.rmtree(d,ignore_errors=True)
    raise err
lib=build()
def P(a): return a.ctypes.data_as(ctypes.c_void_p)
N=512; H=128
WIN=np.sqrt(np.hanning(N+1)[:N]).astype(np.float32)
HANN=np.hanning(N+1)[:N].astype(np.float32)
def frames(x,N=N,H=H):
    x=np.pad(np.asarray(x,np.float32),(N,N)); n=(len(x)-N)//H+1
    return np.lib.stride_tricks.sliding_window_view(x,N)[::H][:n]
def stft(x,w=WIN,nfft=N): return sfft.rfft(frames(x)*w,n=nfft,axis=1)
def istft(X,T,w=WIN):
    fr=sfft.irfft(X,n=N,axis=1)[:,:N]*w; n=len(fr)
    y=np.zeros(n*H+N,np.float32); ws=np.zeros(n*H+N,np.float32); w2=w*w
    for i in range(n): y[i*H:i*H+N]+=fr[i]; ws[i*H:i*H+N]+=w2
    y/=np.maximum(ws,1e-6); return y[N:N+T]
def si_sdr(s,y):
    s=np.asarray(s,np.float64); y=np.asarray(y,np.float64); s=s-s.mean(); y=y-y.mean()
    p=s*(np.sum(s*y)/(np.sum(s*s)+1e-8))
    return 10*np.log10(np.sum(p**2)/(np.sum((y-p)**2)+1e-8)+1e-8)
def sisdri(a,c,x,e1,e2):
    b=(si_sdr(a,x)+si_sdr(c,x))/2
    v1=(si_sdr(a,e1)+si_sdr(c,e2))/2; v2=(si_sdr(a,e2)+si_sdr(c,e1))/2
    return max(v1,v2)-b
LMAX=180
_wac=None
def clean_f0(x):
    global _wac
    fr=frames(x)*HANN
    if _wac is None:
        S=np.abs(np.fft.rfft(HANN.astype(np.float64),1024))**2; w=np.fft.irfft(S)[:LMAX]; _wac=(w/w[0]).astype(np.float32)
    S=np.abs(sfft.rfft(fr,n=1024,axis=1))**2
    S[:,:4]=0
    r=sfft.irfft(S,axis=1)[:,:LMAX]; r=r/(r[:,:1]+1e-9)/_wac
    pk=np.abs(frames(x)).max(1); pk=pk/(np.abs(x).max()+1e-9)
    r=np.ascontiguousarray(r,dtype=np.float32); pk=pk.astype(np.float32)
    T=len(r); f0=np.zeros(T,np.float32); st=np.zeros(T,np.float32)
    lib.clean_track(P(r),P(pk),T,LMAX,19,140,P(f0),P(st))
    return f0,st
def load(split,b):
    d='/data/'+split
    return [sf.read(f'{d}/{k}/{b}',dtype='float32')[0] for k in ('input','s1','s2')]
def ids(split): return sorted(os.path.basename(f) for f in glob.glob(f'/data/{split}/input/*.wav'))
