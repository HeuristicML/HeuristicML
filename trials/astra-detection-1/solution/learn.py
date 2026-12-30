"""Direct ridge detection and image classification.

For fixed features X and target matrix Y all regressions solve
  (K + lambda I) A = Y
by Cholesky. K is either the Gram of the descriptors with a constant,
or its elementwise product with the Gram of a short geometric code.
The latter amounts to learning smoothly varying detection templates
indexed by size/aspect ratio. In either case we form explicit primal
templates for inference, so there are no training examples needed in
the inner scoring loop.

Quantization makes it possible to keep the large training matrices in
memory and quickly compute Gram matrices using signed byte features.
The kernel factorization itself is done in float, never fixed point.
"""
from data import *
from feat import NORM
import scipy.linalg as la
from threadpoolctl import threadpool_limits

fast=ct.CDLL('./libfast.so')

USE_BYTES=bool(fast.byteops())

def solve(K,Y,lamb=.4):
    # K is overwritten; direct Cholesky
    K.ravel()[::len(K)+1]+=lamb
    with threadpool_limits(4):
        L,alpha,info=la.lapack.sposv(K.T,Y,overwrite_a=True)
    if info:raise RuntimeError('kernel solve failed')
    return alpha

def get_weights(x,a):
    w=np.zeros((x.shape[1],a.shape[1]),'f')
    with threadpool_limits(4):
        for i in range(0,len(x),768):
            w+=x[i:i+768].astype('f').T@a[i:i+768]
    w/=NORM**2
    return w

def fit_context(x,gt):
    K=symgram(x,.16)[:len(x),:len(x)].copy()
    Y=np.zeros((len(gt),20),'f')
    for i,g in enumerate(gt):Y[i,g[:,4]]=1
    a=solve(K,Y,.36);del K
    return get_weights(x,a),a.sum(0)*.16

class Templates:
    # Fixed-point compression of linear classifiers (multiple of 64 features)
    def __init__(self,W):
        if not USE_BYTES:
            self.w=np.ascontiguousarray(W);return
        self.d,self.n=W.shape
        self.m=m=(self.n+31)//32*32
        self.scale=(np.max(np.abs(W),axis=0)/127.+1e-15).astype('f')
        w=np.zeros((self.d,m),np.int8)
        w[:,:self.n]=np.rint(W/self.scale).astype(np.int8)
        self.packed=w.reshape(self.d//4,4,-1,32).transpose(2,0,3,1).copy()
        self.off=w.sum(axis=0,dtype='i')*(-128)
    def __call__(self,x):
        if not USE_BYTES:
            return x.astype('f')@self.w
        assert x.dtype==np.int8 and x.strides[1]==1 and x.shape[1]==self.d
        n=len(x);out=np.zeros(((n+9)//10*10,self.m),dtype='i')
        call(fast.small,n,self.d,self.m,x,x.strides[0],self.packed,self.off,out)
        return out[:n,:self.n].astype('f')*self.scale

# Memory bounded Gram factorization for the two explicit feature maps.
# The second map conditions appearance on geometry: multiply the
# appearance feature by each element of a normalized radial basis map.

def shape_code(b):
    v=np.log(b[:,2:4]-b[:,:2]).astype('f');a=v[:,0]-v[:,1];z=.5*(v[:,0]+v[:,1])
    def rbf(x,u):
        r=np.exp(-.5*(x[:,None]-u)**2)
        return r/np.linalg.norm(r,axis=1,keepdims=True)
    A=rbf(a*3.,np.arange(-4,5,1.4,dtype='f'))
    R=rbf((z-4.65)*2.25,np.arange(-3,4,1.6,dtype='f'))
    return np.column_stack([np.full(len(b),.63,'f'),A*.65,R*.45]).astype('f')

def symgram(x,intercept):
    # return C-contiguous symmetric Gram matrix, padded with zeros
    n,d=x.shape;L=(n+159)//160*160
    K=np.zeros((L,L),'f');out=K.view('i')
    assert x.dtype==np.int8 and x.strides[1]==1 and d%64==0
    if USE_BYTES:
        call(fast.gram,n,n,d,x,x.strides[0],x,x.strides[0],out,L)
    else:
        with threadpool_limits(4):
            for j in range(0,d,2048):
                part=np.zeros((L,min(2048,d-j)),'f');part[:n]=x[:,j:j+2048]
                la.blas.ssyrk(1.,part.T,trans=1,beta=1.,c=K.T,overwrite_c=1)
        K*=1./NORM**2
        K+=intercept
    for i in range(0,n,192):
        j=min(n,i+192)
        if USE_BYTES:K[i:j,:j]=out[i:j,:j].astype('f')*(1./NORM**2)+intercept
        K[:i,i:j]=K[i:j,:i].T
        z=K[i:j,i:j];r,c=np.triu_indices(len(z),1);z[r,c]=z[c,r]
    K[n:]=0;K[:,n:]=0
    return K

def direct(K,Y,diag,lamb,flip=False):
    n=len(Y);L=len(K)
    K.ravel()[::L+1]=1.
    K.ravel()[::L+1][:n]=diag+lamb
    with threadpool_limits(4):
        chol,alpha,info=la.lapack.sposv(K.T,np.pad(Y,((0,L-n),(0,0))),lower=flip,overwrite_a=True)
    if info!=0:raise ValueError('singular gram '+str(info))
    return alpha[:n].copy()

def joint(x,labels,boxes,reg=1.,reg_shape=.56,hold=None):
    n=len(x);Y=(labels[:,0,None]==np.arange(20)).astype('f');Y[labels[:,1]==1]*=.75
    intercept=.065
    K=symgram(x,intercept)
    watch('computed Gram',x.shape)
    weights=[]
    if hold is not None:
        for f in range(hold.max()+1):
            # fit a detector leaving out this fold, for mining
            ix=np.flatnonzero(hold!=f)
            a=np.zeros_like(Y)
            a[ix]=solve(K[ix[:,None],ix],Y[ix],.52)
            weights.append(a)
    diag=K.diagonal()[:n].copy()
    # solve with one triangle; the other triangle stores the original
    a=direct(K,Y,diag,reg);weights.append(a)
    if reg_shape:
        phi=shape_code(boxes)
        for i in range(0,n,384):
            j=min(i+384,n)
            K[i:j,i:n]*=(phi[i:j]@phi[i:n].T)
        a=direct(K,Y,diag*(phi*phi).sum(1),reg_shape,True)
        weights.append((phi[:,:,None]*a[:,None]).reshape(n,-1))
    del K
    watch('solved')
    alpha=np.hstack(weights)
    W=get_weights(x,alpha);bias=intercept*alpha.sum(0)
    models=[];i=0
    for a in weights:
        j=i+a.shape[1];models.append((W[:,i:j].copy(),bias[i:j]));i=j
    watch('projected')
    return models

class Bank:
    def __init__(self,models,dims):
        w=np.column_stack([u for u,b in models]);self.b=np.concatenate([v for u,v in models]);self.sizes=[int(len(b)//20) for u,b in models]
        self.layers=[]
        for i,j in zip(np.cumsum([0]+list(dims)),np.cumsum(dims)):
            self.layers.append((i,j,Templates(w[i:j])))
    def score(self,x,b):
        val=sum(T(x[:,i:j]) for i,j,T in self.layers)+self.b
        phi=None;out=[];z=0
        for m in self.sizes:
            u=val[:,z:z+20*m];z+=20*m
            if m>1:
                if phi is None:phi=shape_code(b)
                u=np.einsum('ik,ikc->ic',phi,u.reshape(len(u),m,20))
            out.append(u)
        return np.ascontiguousarray(out)
