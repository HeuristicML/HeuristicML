"""Low-level visual descriptors, PCA, mixtures, and moment kernels."""
from common import *
import cv2, ctypes, math
from ctypes import c_void_p as ptr,c_int
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits

cv2.setNumThreads(1)
lib=ctypes.CDLL('./low.so')
lib.dense_sift.argtypes=[ptr,c_int,c_int,c_int,c_int,ptr]
lib.moments.argtypes=[ptr,ptr,ptr,ptr,c_int,c_int,c_int,c_int,ptr,ptr]
lib.moments.restype=lib.dense_sift.restype=None

def image(path):
    im=cv2.imread(path,cv2.IMREAD_COLOR)
    if min(im.shape[:2])<64:
        h=64./min(im.shape[:2]);im=cv2.resize(im,None,fx=h,fy=h)
    return im

def dense(im,cell):
    H,W=im.shape[:2]
    n=(W//cell-3)*(H//cell-3)
    s=np.empty((n,132),'f')
    assert im.dtype==np.float32 and im.flags.c_contiguous
    lib.dense_sift(im.ctypes.data,H,W,im.size//(H*W),cell,s.ctypes.data)
    return s

def pyramid(im,cell=5,start=1.,low=6,step=2**-.5,sigma=.8):
    H,W=im.shape[:2]
    im=im.astype('f',copy=False)
    s=start
    while min(H,W)*s>=low*cell:
        x=im if s==1 else cv2.resize(im,(round(W*s),round(H*s)),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
        if sigma>0:x=cv2.GaussianBlur(x,(0,0),sigma)
        yield x
        s*=step

def train_pca(x,d,expo=0.):
    x=np.ascontiguousarray(x,dtype='f')
    m=x.mean(axis=0,dtype='d').astype('f')
    xc=x-m
    v,P=np.linalg.eigh((xc.T@xc)/np.float32(len(x)))
    log('pca',x.shape,'variance kept %.3f'%(v[-d:].sum()/v.sum()))
    return m,np.ascontiguousarray(P[:,::-1][:,:d]*np.maximum(v[::-1][:d],1e-8)**(-expo*.5))

def proj(x,pca):
    return (x-pca[0])@pca[1]

def kmeans(y,k,n_iter=13,seed=120):
    n,d=y.shape
    rnd=np.random.default_rng(seed)
    c=y[rnd.choice(n,k,replace=False)].copy()
    for step in range(n_iter):
        dist=y@c.T;dist-=(.5*(c*c).sum(-1))[None,:]
        a=dist.argmax(1)
        del dist
        cnt=np.bincount(a,minlength=k).astype('f')
        # sums
        c.fill(0)
        np.add.at(c,a,y)
        c/=cnt.clip(1)[:,None]; mask=cnt<2
        if mask.any():c[mask]=y[rnd.choice(n,mask.sum(),replace=False)]
    return c

def logits(m,v,w):
    bias=(np.log(w)-.5*np.sum(np.log(v)+m*m/v,axis=1))
    return np.concatenate([m/v,-.5/v],axis=1),bias

def gmm(y,k,iters=14,seed=120):
    y=np.ascontiguousarray(y,dtype='f')
    n,d=y.shape
    m=kmeans(y,k,seed=seed)
    log('initialized',k)
    var=y.var(axis=0,keepdims=True,dtype='d').astype('f').clip(1e-10)
    v=np.tile(var,(k,1))
    w=np.ones(k,'f')/k
    inps=np.concatenate([y,y*y],axis=1)
    for it in range(iters):
        P,b=logits(m,v,w)
        q=inps@P.T
        q+=b[None,:]
        a=q.max(axis=1,keepdims=True); q-=a; np.exp(q,out=q)
        tot=q.sum(axis=1,keepdims=True);q/=tot
        cnt=q.sum(0,dtype='d').astype('f').clip(1.e-5)[:,None]
        stats=(q.T@inps)/cnt
        del q
        m=stats[:,:d].copy()
        v=np.maximum(stats[:,d:]-m*m,.025*var)
        w=cnt[:,0]/np.float32(n)
    log('gmm',y.shape,'weight min/max %.2g %.2g'%(w.min(),w.max()))
    return m,v,w

def pool(X,masks,P,bias):
    n,d=X.shape;nb=masks.shape[1]; k=len(bias)
    X2=np.concatenate([X,X*X],axis=1, dtype='f')
    scores=X2@P.T
    masks=np.ascontiguousarray(masks,'f')
    assert k<=2048 and scores.flags.c_contiguous and X2.flags.c_contiguous and masks.shape[0]==n
    sums=np.zeros((nb,k,2*d),'f'); counts=np.zeros((nb,k),'f')
    lib.moments(X2.ctypes.data,scores.ctypes.data,bias.ctypes.data,masks.ctypes.data,n,k,d,nb,sums.ctypes.data,counts.ctypes.data)
    return sums,counts

def root(u):
    return np.copysign(np.sqrt(np.abs(u)),u)

def vectors(sums,counts,m,v,w):
    # First and second central moments standardized under a diagonal mixture
    d=v.shape[1];n=counts[:,:,None]; means=sums[:,:,:d]
    second=(sums[:,:,d:]+(m*m-v)*n-2*m*means)/v
    first=(means-n*m)/np.sqrt(v)
    F=np.concatenate([first,second*.7071],axis=-1)/np.sqrt(w[None,:,None])
    return root(F).reshape(len(F),-1)

def spatial(info,region=2):
    x,y,contrast,s=info.T
    h=((x-.5)*2)**2+((y-.5)*2)**2
    weight=np.minimum(contrast*.75,1.)
    w=weight.copy()
    center=np.exp(-3.*h)
    masks=[w]
    if region>=2:masks.append(w*center)
    if region>=4:masks.extend([w*(.65-y).clip(0.,None),w*(y-.35).clip(0.,None)])
    return np.stack(masks,axis=1)

def gram(x):
    g=x@x.T
    return cossim(g)
