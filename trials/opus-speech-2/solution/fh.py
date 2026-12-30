from pitchfeat import *
Q=NPIT+1
def smooth_frames(M):  # not used
    return M
class Fh:
    def __init__(s,tr=CACHE+'/trans.npz',kap=6.0,l1=1.2,l2=1.8,R=8,ccost=1.0):
        d=np.load(tr); s.R=R; s.kap=kap; s.l1=l1; s.l2=l2
        s.cv=(-np.log(d['step'][:R+1]/d['step'][0])*ccost).astype(np.float32)
        s.cj=float(-np.log(d['far']/NPIT/d['step'][0]))*ccost; s.cb=float(-np.log(d['puv']))+3.0; s.cd=float(-np.log(d['pvu']))
    def score(s,y,bw=None):
        T=len(y); S=np.empty((T,Q,Q),np.float32); lib.pm_full(P(y),T,P(bw) if bw is not None else None,P(S)); return S
    def loc(s,S):
        L=-s.kap*S; L[:,1:,1:]-=s.l2*s.kap; L[:,0,1:]-=s.l1*s.kap; L[:,1:,0]-=s.l1*s.kap
        return L
    def vit(s,L,U1=None,U2=None):
        T=len(L); z=np.zeros(Q,np.float32); path=np.zeros((T,2),np.int32); f=lib.fhmm; f.restype=ctypes.c_float; c=ctypes.c_float
        sc=f(P(L),T,Q,P(z if U1 is None else U1),P(z if U2 is None else U2),s.R,P(s.cv),c(s.cj),c(s.cb),c(s.cd),P(path))
        return path,sc
def tmask(y,path):
    T=len(y); M1=np.zeros((T,257),np.float32); M2=M1.copy(); m=M1.copy(); cen=CENT.astype(np.float32)
    lib.tmpl_mask(P(y),T,P(path),257,P(cen),ctypes.c_float(DF),P(M1),P(M2),P(m)); return m,M1,M2
