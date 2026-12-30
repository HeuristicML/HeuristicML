"""Speaker/channel factor model on band-envelope frames: diagonal GMM + low-rank speaker subspace, trained by closed-form EM."""
from group2 import *
def frame_env(fb,k,gfloor=1e-9):
    """log band envelope of stream k with reliabilities; fb: T x 3 x NB"""
    B=fb[:,k]; sh=B/(fb[:,0]+fb[:,1]+1e-20); rho=np.clip((sh-0.35)/0.5,0,1)*0.98+0.02; return np.log(B+gfloor*fb[:,2].sum(1).max()),rho.astype(np.float32)
class SpkModel:
    def __init__(m,C=48,R=20,scale=0.3): m.C,m.R,m.scale=C,R,scale
    def norm(m,X,rho): g=(rho*(X-m.gm)).sum(1,keepdims=True)/rho.sum(1,keepdims=True); return X-g
    def post(m,X,rho):
        iv=1/m.S; q=rho@(iv.T); a=(rho*X*X)@iv.T-2*(rho*X)@(iv*m.M).T+rho@(iv*m.M**2).T; l=-0.5*a-0.5*rho@np.log(m.S).T+np.log(m.w); l-=l.max(1,keepdims=True); p=np.exp(l); return p/p.sum(1,keepdims=True)
    def fit_ubm(m,X,rho,it=12,seed=0):
        r=np.random.RandomState(seed); m.gm=np.average(X-X.mean(1,keepdims=True),axis=0,weights=rho.mean(1)); X=m.norm(X,rho); n=len(X)
        m.M=X[r.choice(n,m.C,False)].copy(); v=X.var(0); m.S=np.tile(v,(m.C,1)); m.w=np.full(m.C,1/m.C)
        for _ in range(it):
            p=m.post(X,rho); N=p.T@rho+1e-3; F=p.T@(rho*X); m.M=(F+1.0*m.M.mean(0))/(N+1.0); S2=p.T@(rho*X*X)/N-2*m.M*(p.T@(rho*X))/N+m.M**2; m.S=np.maximum(S2*0.97+0.03*v,0.02*v); m.w=(p.sum(0)+1)/(n+m.C)
        return m
    def stats(m,X,rho,ix,n):
        """accumulate zeroth/first order statistics by index ix -> (n, C*D)"""
        X=m.norm(X,rho); p=m.post(X,rho); D=X.shape[1]; N=np.zeros((n,m.C,D)); F=np.zeros((n,m.C,D))
        a=p[:,:,None]*rho[:,None,:]; b=a*(X[:,None,:]-m.M[None]); np.add.at(N,ix,a); np.add.at(F,ix,b); return N.reshape(n,-1)*m.scale,F.reshape(n,-1)*m.scale
    def fit_factors(m,N,F,it=10,seed=0):
        r=np.random.RandomState(seed); R=m.R; CD=N.shape[1]; s=m.S.reshape(-1); m.U=r.randn(CD,R)*np.sqrt(s)[:,None]*0.1; m.iv=1/s
        for k in range(it):
            UU=(m.U[:,:,None]*m.U[:,None,:]*m.iv[:,None,None]).reshape(CD,-1); L=(N@UU).reshape(-1,R,R)+np.eye(R); b=F@(m.U*m.iv[:,None]); Li=np.linalg.inv(L); z=np.einsum('nij,nj->ni',Li,b); Ez=Li+z[:,:,None]*z[:,None,:]
            A=(N.T@Ez.reshape(len(N),-1)).reshape(CD,R,R)+1e-3*np.eye(R)[None]*(1+0*CD); m.U=np.linalg.solve(A,(F.T@z)[:,:,None])[:,:,0]
            # minimum divergence rescaling
            c=np.linalg.cholesky(Ez.mean(0)); m.U=m.U@c
        m.UU=(m.U[:,:,None]*m.U[:,None,:]*m.iv[:,None,None]).reshape(CD,-1).astype(np.float32); m.Ui=(m.U*m.iv[:,None]).astype(np.float32); return m
    def suff(m,N,F): return (N@m.UU).reshape(-1,m.R,m.R),F@m.Ui
    def lml(m,L,b):
        L=np.ascontiguousarray(L,dtype=np.float32).reshape(-1,m.R,m.R); b=np.ascontiguousarray(b,dtype=np.float32).reshape(-1,m.R); n=len(L); o=np.empty(n,np.float32); lib.lml_pairs(P(L),P(b),m.R,P(np.arange(n,dtype=np.int32)),P(np.full(n,-1,np.int32)),ctypes.c_int64(n),P(o)); return o
    def lml2(m,L,b,i,j):
        L=np.ascontiguousarray(L,dtype=np.float32); b=np.ascontiguousarray(b,dtype=np.float32); o=np.empty(len(i),np.float32); lib.lml_pairs(P(L),P(b),m.R,P(np.ascontiguousarray(i,dtype=np.int32)),P(np.ascontiguousarray(j,dtype=np.int32)),ctypes.c_int64(len(i)),P(o)); return o
def stream_stats(m,d,z):
    """sufficient statistics of every stream entry"""
    T=len(d['sg']); mp=-np.ones((d['n'],2),int); mp[z['s'],z['k']]=np.arange(len(z['s'])); n=len(z['s']); X=[];Rh=[];I=[]
    for k in (0,1):
        i=mp[d['sg'],k]; ok=i>=0; x,r=frame_env(d['fb'],k); X.append(x[ok]);Rh.append(r[ok]);I.append(i[ok])
    N,F=m.stats(np.concatenate(X),np.concatenate(Rh),np.concatenate(I),n); return m.suff(N,F)

def frame_evidence(m,d,p):
    """frame-wise log-likelihood ratios speaker 1 : speaker 2 under the utterance's own speaker factors (T x 4, smoothed)"""
    T=len(d['sg']); out=np.zeros((T,4),np.float32); z=dict(zip(('s','k'),np.where(d['act'])))
    if len(z['s'])<2: return out
    if 'zst' not in d: d['zst']=stream_stats(m,d,z)
    L,b=d['zst']; q=p[z['s']]; r=np.where(z['k']==0,q,1-q); U=(m.Ui.reshape(m.C,-1,m.R)*m.S[:,:,None]); zz=[np.linalg.solve(np.eye(m.R)+(w[:,None,None]*L).sum(0),(w[:,None]*b).sum(0)) for w in (np.clip(2*r-1,0,1),np.clip(1-2*r,0,1))]; mu=[m.M+U@v for v in zz]
    def llr(X,rho): X=m.norm(X,rho); g=m.post(X,rho); iv=1/m.S; f=lambda u:(rho*X*X)@iv.T-2*(rho*X)@(iv*u).T+rho@(iv*u*u).T; return m.scale*0.5*(g*(f(mu[1])-f(mu[0]))).sum(1)
    fb=d['fb']; e=fb[:,2].sum(1); w=np.sqrt(e)+1e-3*np.sqrt(e.max()); one=np.ones((T,NB),np.float32); mix=llr(np.log(fb[:,2]+1e-9*e.max()),one); st=np.zeros(T); a=d['act'][d['sg']]
    for k in (0,1): x,rho=frame_env(fb,k); st+=np.where(a[:,k],llr(x,rho),0)*(1 if k==0 else -1)
    st*=np.where(p[d['sg']]>0.5,1,-1); act=a.any(1)
    def sm(v,ww,h): c=np.r_[0,np.cumsum(v*ww)]; cw=np.r_[0,np.cumsum(ww)]; i=np.arange(T); lo=np.maximum(i-h,0); hi=np.minimum(i+h+1,T); return (c[hi]-c[lo])/(cw[hi]-cw[lo]+1e-12)
    out[:,0]=sm(mix,w,1); out[:,1]=sm(mix,w,5); out[:,2]=sm(st,w*act,1); out[:,3]=sm(st,w*act,4); return out

def envelope_maps(m,d,p):
    """T x K x 2: model based level difference speaker 1 - speaker 2 and observed minus expected level (dB), from phonetic posterior x speaker factor envelopes"""
    T=len(d['sg']); out=np.zeros((T,K,2),np.float32); z=dict(zip(('s','k'),np.where(d['act'])))
    if len(z['s'])<2: return out
    L,b=d['zst']; q=p[z['s']]; r=np.where(z['k']==0,q,1-q); U=(m.Ui.reshape(m.C,-1,m.R)*m.S[:,:,None]); mu=[m.M+U@np.linalg.solve(np.eye(m.R)+(w[:,None,None]*L).sum(0),(w[:,None]*b).sum(0)) for w in (np.clip(2*r-1,0,1),np.clip(1-2*r,0,1))]
    fb=d['fb']; a=d['act'][d['sg']]; hard=p[d['sg']]>0.5; E=[]
    for k in (0,1):
        X,rho=frame_env(fb,k); g=(rho*(X-m.gm)).sum(1,keepdims=True)/rho.sum(1,keepdims=True); Xn=X-g; sp1=hard if k==0 else ~hard; e=np.zeros_like(X)
        for c in (0,1):
            i=np.where(a[:,k]&(sp1 if c==0 else ~sp1))[0]
            if len(i)==0: continue
            iv=1/m.S; u=mu[c]; f=-0.5*((rho[i]*Xn[i]*Xn[i])@iv.T-2*(rho[i]*Xn[i])@(iv*u).T+rho[i]@(iv*u*u).T)-0.5*rho[i]@np.log(m.S).T+np.log(m.w); f=np.exp(f-f.max(1,keepdims=True)); f/=f.sum(1,keepdims=True); e[i]=g[i]+f@u
        E.append(e*4.343)
    A,B=E[0],E[1]; s=np.where(hard,1,-1)[:,None]; both=(a[:,0]&a[:,1])[:,None]; one=(a[:,0]^a[:,1])[:,None]; D=np.where(both,s*np.clip(A-B,-39,39),np.where(one,np.where(a[:,:1],40.,-40.)*s,0)); obs=np.log(fb[:,2]+1e-9*fb[:,2].sum(1).max())*4.343; pr=np.where(both,10*np.log10(10**(A/10)+10**(B/10)),np.where(a[:,:1],A,B)); S=np.where(both|one,np.clip(obs-pr,-30,30),-31)
    out[:,:,0]=D@BINW; out[:,:,1]=S@BINW; return out
def _binw():
    W=MEL/np.maximum(MEL.max(1,keepdims=True),1e-9); c=W.sum(0,keepdims=True); B=W/np.maximum(c,1e-9); lo=np.argmax(c[0]>0); hi=K-1-np.argmax(c[0][::-1]>0); B[0,:lo]=1; B[-1,hi+1:]=1; return B.astype(np.float32)
BINW=_binw()
