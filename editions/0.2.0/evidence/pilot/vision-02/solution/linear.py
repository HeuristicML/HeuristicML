from scipy import linalg,sparse
from corpus import *

def center(K,n):
    m=K[:,:n].mean(1)
    R=K-m[None,:]-m[:,None]+m[:n].mean()
    R/=np.diag(R)[:n].mean()
    return R

def mix(parts):
    out=None
    for nm,wt in parts.items():
        a=np.load('cache/'+nm+'.npy')
        if out is None:out=np.zeros(a.shape,dtype=F)
        out+=a*(wt/a.diagonal().mean())
    return out/sum(parts.values())

def view(tag,w=(.51,.24,.25)):
    return mix({tag+'_'+k:v for k,v in zip(('all','ct','lev'),w)})

def combined(sets,n,weights=(.265,.25,.36,.125),norm=0.):
    K=0
    for v,w in zip(sets.values(),weights):
        if w: K+=w*center(v,n)
    if norm:
        s=(K.diagonal().clip(.15))**(-norm*.5)
        K=center((K*s[:,None])*s[None,:],n)
    return K


def inv(A,t=0.):
    k=A.copy('F')
    k.ravel('K')[::len(k)+1]+=t
    a=linalg.cholesky(k,overwrite_a=True,lower=True)
    W,info=linalg.lapack.spotri(a,lower=1,overwrite_c=1)
    if info!=0:raise ValueError(info)
    W=W.copy('C')+W.T
    W.ravel('K')[::len(k)+1]*=.5
    return W


def kernel(K,n,t):
    C=inv(K[:n,:n],t)
    Fhat=K[n:,:n]@C
    C*=-t
    C.ravel('K')[::n+1]+=1
    return Fhat,C


def cosine(S,a,b,px=1.,py=.6):
    return S*(np.maximum(1e-10,a)**(-.5*px))[:,None]*(np.maximum(1e-10,b)**(-.5*py))[None,:]


def score_scale(s,d=1.):
    return s*(d/s.std())


def offset(s,tx=1.16,ty=2.,x=.80,y=.89,k=1):
    # symmetric dual softmax correction, optional iterative marginal rebalancing
    e=0.
    for j in range(k):
        d=np.log(np.mean(np.exp((tx*(s-e)).clip(-68.,68.)),axis=1,keepdims=True))/tx
        e=np.log(np.mean(np.exp((ty*(s-d if k>1 else s)).clip(-68.,68.)),axis=0,keepdims=True))/ty
    return s-x*d-y*e
