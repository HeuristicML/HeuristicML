"""Shared machinery for the image measurements. Sample patches for PCA
and a diagonal Gaussian mixture, initialized by batch Lloyd clustering and
fitted by EM. No image-caption associations are used in this module.
"""
import os, time
import cv2
import numpy as np
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
cv2.setRNGSeed(12)
lib=ct.CDLL('./local.so')
lib.accumulate.restype=None
def ptr(x):
    assert x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)

def read(path):
    return cv2.imread(path,cv2.IMREAD_COLOR)

def resize(a,f):
    if f==1:return a
    return cv2.resize(a,None,fx=f,fy=f,interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_LINEAR)

def msg(*args): print(*args,flush=True)

def fit_mix(x,k=128,lloyd=10,em=10,seed=24):
    # diagonal-covariance EM with a relative variance floor
    rng=np.random.RandomState(seed)
    n,d=x.shape
    x2=np.hstack((x,x*x))
    floor=x.var(0)*.04+1e-10
    idx=rng.choice(n,k,replace=False)
    u=x[idx]
    for it in range(lloyd+em):
        if it<lloyd:
            w=u
            b=-.5*(u*u).sum(1)
        else:
            w,b=coeffs(pi,u,v)
        counts=np.zeros(k,'d'); raw=np.zeros((k,d*2),'d')
        for i in range(0,n,32768):
            z=x2[i:i+32768]
            if it<lloyd:
                j=(x[i:i+len(z)]@w.T+b).argmax(1)
                p=np.zeros((len(z),k),'f'); p[np.arange(len(z)),j]=1.
            else:
                p=z@w.T
                p+=b
                p-=p.max(1,keepdims=True)
                np.maximum(p,-30.,out=p); np.exp(p,out=p)
                p/=p.sum(1,keepdims=True)
            counts+=p.sum(0)
            raw+=p.T@z
        pi=(counts/n).astype('f')
        u,xsq=np.split((raw/np.maximum(counts[:,None],1e-8)).astype('f'),2,axis=1)
        v=np.maximum(xsq-u*u,floor)
        bad=counts<1.1
        u[bad]=x[rng.randint(n,size=bad.sum())]
        v[bad]=v.mean(0)
        pi[bad]=.2/k
    return pi,u,v

def coeffs(pi,u,v):
    w=np.hstack((u/v,-.5/v))
    b=np.log(pi)-.5*(np.log(v)+u*(u/v)).sum(1)
    return w,b

def pca(x,d,whiten=0.):
    mu=x.mean(axis=0,dtype='d').astype('f')
    xc=x-mu
    s,v=np.linalg.eigh(xc.T@xc)
    s=s[-d:][::-1]; v=v[:,-d:][:,::-1]
    msg('PCA kept %.4f'%float(s.sum()/np.sum(xc*xc)))
    return mu,np.ascontiguousarray(v/np.maximum(1.e-6,s/s.mean())**(.5*whiten))

class Fisher:
    def __init__(self,extractor,k=128,d=64,whiten=0.,n_fit=250000):
        self.extractor=extractor
        self.k=k; self.d=d; self.whiten=whiten; self.n_fit=n_fit
    def fit(self,paths,pool):
        t=time.time()
        rng=np.random.RandomState(3357)
        subset=rng.choice(len(paths),min(len(paths),500),False)
        ns=self.n_fit//len(subset)
        def sample(i):
            x,_=self.extractor(paths[i])
            if len(x)>ns:x=x[np.random.RandomState(i).choice(len(x),ns,replace=False)]
            return x
        x=np.vstack(list(pool.map(sample,subset)))
        msg('sample',x.shape,'%.2fs'%(time.time()-t))
        self.mu,self.W=pca(x,self.d,self.whiten)
        self.pi,self.u,self.v=fit_mix((x-self.mu)@self.W,self.k)
        self.w,self.b=coeffs(self.pi,self.u,self.v)
        msg('fit %.2fs'%(time.time()-t))
    def kernels(self,paths,workers=4):
        with ThreadPoolExecutor(workers) as pool:
            self.fit(paths,pool)
            t=time.time()
            with threadpool_limits(1,user_api='blas'):
                lengths=[len(a) for a in self.encode(paths[0])]
                mats=[np.empty((len(paths),l),'f') for l in lengths]
                def task(i):
                    for a,m in zip(self.encode(paths[i]),mats):
                        m[i]=a
                for st in range(0,len(paths),250):
                    list(pool.map(task,range(st,min(st+250,len(paths)))))
                    if st%1000==0:msg('encoded',st+250,'time %.2f'%(time.time()-t))
        return kernels(mats)

def kernels(mats):
    ans=[]
    for x in mats:
        t=time.time()
        x/=np.sqrt(np.maximum(1.e-20,np.einsum('ij,ij->i',x,x)))[:,None]
        ans.append(x@x.T)
        msg('kernel',x.shape,'time %.2fs'%(time.time()-t))
    return ans
