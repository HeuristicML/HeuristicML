"""Shared pipeline pieces: signal front end, profile initialisation, staged mask forests."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np, time
import multiprocessing
from threadpoolctl import threadpool_limits
def _one(): threadpool_limits(1)
def Pool(n): return multiprocessing.Pool(n,initializer=_one)
from common import read_wav, STFT, si_sdr, sisdri, list_ids
import tflib
FLO=-15.; NB=256; ACT=2.0
st=STFT(512,128)
def db(Z): return 10*np.log10(np.abs(Z)**2+1e-6)
def ydb(Z): return np.maximum(db(Z)[:,:NB],FLO).astype(np.float32)
def pad(m): return np.concatenate([m,m[:,-1:]],1)
def spec(x):
    g=1/np.sqrt(np.mean(x**2)+1e-12); return st.fwd(x*g),g
def load(root,fn,labels=True):
    x=read_wav(f'{root}/input/{fn}'); X,g=spec(x)
    if not labels: return x,X
    a=read_wav(f'{root}/s1/{fn}'); b=read_wav(f'{root}/s2/{fn}'); return x,X,a,b,st.fwd(a*g),st.fwd(b*g)
def profile(P,y):
    l=P.mean(0)[:NB]+0.03; l=np.convolve(np.pad(l,2,mode='edge'),np.ones(5)/5,'valid'); l=10*np.log10(l)
    S=tflib.salience(y); p=tflib.pitch_path(S,40.,45.,0.3,0.8); s=S[np.arange(len(p)),p]; e=P[:,2:128].sum(1)
    w=np.maximum(s-6,0)*np.sqrt(e); o=np.argsort(p,kind='stable'); c=np.cumsum(w[o]); m=p[o][min(len(o)-1,np.searchsorted(c,c[-1]*0.5))] if c[-1]>0 else 50
    return np.append(l,m).astype(np.float32)
def target(X,A): return np.clip((np.real(A*np.conj(X))/(np.abs(X)**2+1e-9))[:,:NB],-1,2).astype(np.float32)
def true_profile(A): return profile(np.abs(A)**2,ydb(A))
def mask_profile(X,y,m):
    P=np.abs(X[:,:NB])**2; m=np.clip(m,0,1); return profile(P*m,np.maximum(y+10*np.log10(m+1e-4),FLO).astype(np.float32))
def glob_feat(y,P):
    S=tflib.salience(y); e=np.sqrt(P[:,2:128].sum(1))+1e-6; z=0.7*S; z=np.exp(z-z.max(1,keepdims=True)); z/=z.sum(1,keepdims=True)
    h=(z*e[:,None]).sum(0)/e.sum(); h=np.convolve(h,np.ones(3)/3,'same')
    g=np.maximum(S.max(1)-5,0)*e; h2=np.bincount(S.argmax(1),weights=g,minlength=126)/(g.sum()+1e-9); h2=np.convolve(h2,np.ones(5)/5,'same')
    l=10*np.log10(P.mean(0)[:NB]+.03); l=l.reshape(64,4).mean(1)
    return np.concatenate([np.sqrt(h)*8,np.sqrt(h2)*5,l*0.12])
class KRR:
    def fit(self,X,Y,gam,lam):
        self.X=X; self.mu=Y.mean(0); self.g=gam; self.a=np.linalg.solve(self.k(X)+lam*np.eye(len(X)),Y-self.mu); return self
    def k(self,Z):
        d=(Z**2).sum(1)[:,None]+(self.X**2).sum(1)[None]-2*Z@self.X.T; return np.exp(-self.g*np.maximum(d,0))
    def __call__(self,Z): return (self.k(Z)@self.a+self.mu).astype(np.float32)
def order(X,y,m):
    """profiles from a mask; put the higher-pitched estimate first"""
    p1,p2=mask_profile(X,y,m),mask_profile(X,y,1-m)
    if p1[NB]<p2[NB]: return np.stack([p2,p1]),1-m
    return np.stack([p1,p2]),m
def frame_orient(m,X,A):
    P=np.abs(X[:,:NB])**2; t=target(X,A); e1=(P*(m-t)**2).sum(1); e2=(P*(1-m-t)**2).sum(1); return np.where((e1<=e2)[:,None],m,1-m)
def mscore(x,a,b,X,m): m=pad(np.clip(m,0,1)); return sisdri(x,a,b,st.inv(X*m,len(x)),st.inv(X*(1-m),len(x)))
