from core import *
from scipy.ndimage import uniform_filter1d
NPIT=132; GRID=60*2**(np.arange(NPIT)/48); F1=488; DF=8000/1024
CENT=np.arange(12)*300+200.; BW=360.
def bandw():
    f=np.arange(F1)*DF
    W=np.array([np.where(np.abs(f-c)<BW,0.5+0.5*np.cos(np.pi*(f-c)/BW),0) for c in CENT],np.float32)
    W[:,f<50]=0
    return np.ascontiguousarray(W)
OM=np.ones(12,np.float32)
def init_templates(path):
    d=np.load(path); g=(d['G']/np.maximum(d['C'],1)).astype(np.float32)
    W=bandw(); g=np.ascontiguousarray(g)
    lib.pm_init(P(g),NPIT,F1,P(W),len(W),P(OM))
def yspec(x):
    S=np.abs(stft(x,HANN,1024))[:,:F1]**0.5
    l=uniform_filter1d(S,77,axis=1,mode='nearest')
    floor=0.02*S.max()
    return np.ascontiguousarray(S/(l+floor*0.2+1e-9),dtype=np.float32),S,l
def run_pairs(y,NP_,NS,minsep=2):
    T=len(y); B=len(OM); NC=NP_+NS
    c=np.zeros((T,NC,2),np.int32); f=np.zeros((T,NC,1+B),np.float32); s=np.zeros((T,NPIT),np.float32)
    lib.pm_run(P(y),T,NP_,NS,minsep,P(c),P(f),P(s))
    return c,f,s
