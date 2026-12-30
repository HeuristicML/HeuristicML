"""Codebook factorial HMM pass guided by a mask, and frame-level evidence for which stream belongs to which speaker."""
from pipe import *
import lib
q8=lambda y: np.clip((y+15.)*2,0,255).astype(np.uint8)
TAB=(1/(1+np.exp(-np.arange(-255,256)/(2*10/np.log(10))))).astype(np.float32)
class Codebook: pass
def make_cb(C,H,A,E,B,W,ed=24,wfr=1.0):
    import scipy.linalg as sl
    c=Codebook(); c.C=C; w=H.sum(0)+1.0; w/=w.sum(); c.w=w.astype(np.float32)
    Ar=A/np.maximum(A.sum(1,keepdims=True),1e-6); c.A=(0.9*Ar/c.w[None]+0.1).astype(np.float32)
    W=W+wfr*(E*w[:,None]).T@E; ev,V=sl.eigh(B,W); c.E=np.ascontiguousarray((E@V[:,::-1][:,:ed]*np.sqrt(np.maximum(ev[::-1][:ed],0))).astype(np.float32)); return c
NBEAM=100
def fh_search(y,cb): return lib.pair_search(q8(y),cb.C,M=150,R=6,Q=20,N=NBEAM,l2=1,nth=1)
def box(a,r):
    c=np.concatenate([np.zeros((1,)+a.shape[1:]),np.cumsum(a,0)]); T=len(a); i=np.arange(T); lo=np.maximum(0,i-r); hi=np.minimum(T,i+r+1); return (c[hi]-c[lo]),(hi-lo)
def softp(S): z=0.7*S; z=np.exp(z-z.max(1,keepdims=True)); return z/z.sum(1,keepdims=True)
GK=np.exp(-0.5*(np.arange(126)[:,None]-np.arange(126)[None])**2/2.5**2); GK/=GK.sum(1,keepdims=True)
def frame_feats(X,y,m,mf,e1,e2,xa,xb,P=None):
    T=len(y); P=np.abs(X[:,:NB])**2 if P is None else P; m=np.clip(m,0.005,0.995); mf=np.clip(mf,0.001,0.999); LW=10
    sp=np.sqrt(P); om=np.clip(y/20.,0,1.5); oms=om.sum(1)+1e-3; fl=lambda M: np.maximum(y+10*np.log10(M),FLO).astype(np.float32)
    c=(om*(2*m-1)*(2*mf-1)).sum(1)/oms; sh=(om*np.abs(2*mf-1)).sum(1)/oms; smf=(om*np.abs(2*m-1)).sum(1)/oms
    def loo(a): b,_=box(a,LW); return a.sum(0,keepdims=True)-b
    # pitch
    S1,S2=tflib.salience(fl(m)),tflib.salience(fl(1-m)); SA,SB=tflib.salience(fl(mf)),tflib.salience(fl(1-mf)); v=lambda S: 1/(1+np.exp(-(S.max(1)-9)/2))
    e=np.sqrt(P[:,2:128].sum(1)); w1=(v(S1)*e*np.sqrt((P*m)[:,2:128].sum(1)/(e*e+1e-6)))[:,None]; w2=(v(S2)*e*np.sqrt((P*(1-m))[:,2:128].sum(1)/(e*e+1e-6)))[:,None]
    H1=loo(softp(S1)*w1)@GK; H2=loo(softp(S2)*w2)@GK; tot=(H1.sum(1)+H2.sum(1))[:,None]/2+1e-6; n1=H1/(H1.sum(1,keepdims=True)+1e-6); n2=H2/(H2.sum(1,keepdims=True)+1e-6); lq=np.log((n1+2e-3)/(n2+2e-3))
    pA,pB=softp(SA),softp(SB); vA,vB=v(SA),v(SB); da=(pA*lq).sum(1)*vA; dbb=(pB*lq).sum(1)*vB
    # long-term spectra
    l1=10*np.log10(loo(P*m)/T+.03); l2=10*np.log10(loo(P*(1-m))/T+.03); dl=l1-l2; de=(e1-e2)*0.5; lt=[]
    for lo,hi in ((2,64),(64,144),(144,250),(2,250)):
        o=om[:,lo:hi]+0.05; o=o/o.sum(1,keepdims=True); a=dl[:,lo:hi]; b=de[:,lo:hi]; lt.append((o*(a-(o*a).sum(1,keepdims=True))*(b-(o*b).sum(1,keepdims=True))).sum(1))
    # speaker embedding
    x=xa-xb; cc=c[:,None]; g=loo(x*cc)/T; em=x*g; 
    # non-local spectral matches between streams
    def nv(E_): z=np.maximum(E_*0.5-15.,-8.)[:,:240].reshape(T,120,2).mean(2); return (z-0.8*z.mean(1,keepdims=True)).astype(np.float32)
    zA,zB=nv(e1),nv(e2); s=c>=0; z1=np.where(s[:,None],zA,zB); z2=np.where(s[:,None],zB,zA); wt=np.log(np.abs(c)*np.sqrt(oms/oms.max())+1e-3)[None]; far=np.abs(np.arange(T)[:,None]-np.arange(T)[None])<=LW
    def dm(a,b):
        D=((a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T)/120.; Z=-D/4.+wt; Z[far]=-60; mx=Z.max(1); return mx+np.log(np.exp(Z-mx[:,None]).sum(1))
    nA=dm(zA,z1)-dm(zA,z2); nB=dm(zB,z1)-dm(zB,z2)
    EA=10*np.log10((P*mf).sum(1)+1); EB=10*np.log10((P*(1-mf)).sum(1)+1); g1=10*np.log10((P*m).sum()/T+1); g2=10*np.log10((P*(1-m)).sum()/T+1); fr=np.maximum(EA,EB)
    base=np.stack([c,da-dbb,*lt,em.sum(1),em[:,0],em[:,1:4].sum(1),nA-nB,da,-dbb,nA,-nB],1)
    ww=(np.sqrt(np.maximum(EA,EB)-min(EA.min(),EB.min())+1e-3))[:,None]; ctx=[base]
    for r in (2,6,16,40): a,_=box(base*ww,r); b,_=box(ww,r); ctx.append(a/b)
    oth=np.stack([sh,smf,vA,vB,EA-EB,(EA-EB)*np.sign(g1-g2+1e-9),np.full(T,abs(g1-g2)),fr,np.full(T,np.abs(g).sum()),np.full(T,np.abs(dl[:,2:250]).mean()),np.full(T,0.5*np.abs(n1-n2).sum(1).mean())],1)
    return np.concatenate(ctx+[oth],1).astype(np.float32)
def blend_target(P,mf,t):
    u=2*mf-1; v=t-(1-mf); w=(P*u*u).sum(1)+1e-6; return np.clip((P*u*v).sum(1)/w,-0.5,1.5).astype(np.float32),w.astype(np.float32)
def fh_pass(y,m,sr,cb,beta=0.1,tau=5000.,N=NBEAM): return lib.guided_fb(*sr,cb.C,cb.A,cb.w,TAB,np.clip(m,0,1),np.clip(y/20.,0,1.5),tau,beta,N,cb.E)
