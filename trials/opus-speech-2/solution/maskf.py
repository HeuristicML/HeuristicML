from contours import *
from rf import *
K=257; WD=(np.pi/N*np.cos(np.pi*np.arange(N)/N)).astype(np.float32)
MD=lib.mask_nfeat()
def refine(L,path):
    """Parabolic pitch refinement (Hz) around the decoded grid indices."""
    T=len(path); t=np.arange(T); out=np.zeros((T,2),np.float32)
    for k in (0,1):
        p=path[:,k]; q=path[:,1-k]; v=p>0; i=np.clip(p,2,Q-2)
        g=(lambda j: L[t,j,q]) if k==0 else (lambda j: L[t,q,j])
        a,b,c=g(i-1),g(i),g(i+1); d=a-2*b+c; o=np.where(d<-1e-6,0.5*(a-c)/np.minimum(d,-1e-6),0); o=np.clip(o,-0.5,0.5)
        o=np.where(np.abs(p-q)<=1,0,o); out[:,k]=np.where(v,60*2**((p-1+o)/48),0)
    return out
class Spec:
    def __init__(s,x,y,path,pf):
        s.X=stft(x).astype(np.complex64); Xd=stft(x,WD); T=len(y); s.T=T
        pw=(np.abs(s.X)**2).astype(np.float32); s.pw=np.ascontiguousarray(pw); s.lp=np.ascontiguousarray(10*np.log10(pw+1e-9*pw.max()+1e-12),dtype=np.float32)
        f=np.arange(K)*8000/N; s.fi=np.ascontiguousarray(f-np.clip((Xd*np.conj(s.X)).imag/(pw+1e-12)*8000/(2*np.pi),-60,60),dtype=np.float32)
        s.EA,s.EB,s.EC,s.m=[np.zeros((T,K),np.float32) for _ in range(4)]; cen=CENT.astype(np.float32)
        lib.tmpl_mask2(P(y),T,P(path),K,P(cen),ctypes.c_float(DF),P(s.EA),P(s.EB),P(s.EC),P(s.m))
        s.path=path; s.pf=np.ascontiguousarray(pf,dtype=np.float32)
        # canonical order: A = active stream if single, lower pitch otherwise
        a=(path>0); s.ord=np.where(a[:,0]&a[:,1],(path[:,0]>path[:,1]).astype(int),np.where(a[:,1],1,0)).astype(np.int32)
        s.act=a.sum(1)
    def feats(s,fr):
        fr=np.ascontiguousarray(fr,dtype=np.int32); o=np.empty((len(fr),K,MD),np.float32)
        lib.mask_feats(s.T,K,P(s.lp),P(s.pw),P(s.fi),P(s.pf),P(s.ord),P(s.m),P(s.EA),P(s.EB),P(s.EC),P(fr),len(fr),P(o)); return o
    def mask(s,rf2,rf1):
        """returns mask for stream 0"""
        M=np.full((s.T,K),0.5,np.float32)
        for n,rf in ((2,rf2),(1,rf1)):
            fr=np.where(s.act==n)[0]
            if len(fr)==0: continue
            o=s.ord[fr]; F=s.feats(fr).reshape(-1,MD); L=s.lp[fr]; sel=((L>L.max(1,keepdims=True)-SKIP)&(L>s.lp.max()-SKIP-25)).ravel()
            p=np.where(o[:,None]==0,s.m[fr],1-s.m[fr]).ravel(); p[sel]=rf.predict(F[sel]); p=p.reshape(-1,K); M[fr]=np.where(o[:,None]==0,p,1-p)
        return M
SKIP=float(os.environ.get('SEP_SKIP','38'))
