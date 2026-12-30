import os,sys,time,ctypes as ct
for v in ('OPENBLAS','OMP','MKL','NUMEXPR','BLIS'):
    os.environ[v+'_NUM_THREADS']='1'
import numpy as np
import concurrent.futures as cf
lib=ct.CDLL('./lib.so')
P=ct.c_void_p
I=ct.c_int
F=ct.c_float

def ptr(a):
    assert a.flags.c_contiguous and a.dtype in (np.float32,np.int32,np.uint8,np.complex64), (a.shape,a.dtype)
    p=P(a.ctypes.data); p._keep=a; return p

def arr(*args):
    return [ptr(x) if isinstance(x,np.ndarray) else x for x in args]

def f32(x):
    return np.ascontiguousarray(x, dtype='f')

def empty(*s):
    return np.empty(s,'f')

tref=time.monotonic()
def log(*args):
    print('%.2fs'%(time.monotonic()-tref),*args,flush=True)

class Forest:
    @staticmethod
    def cuts(X,rng):
        # empirical quantiles with reduced allocation on point masses
        n,d=X.shape
        A=X[rng.integers(n,size=36000)].T.copy(); A.sort(axis=-1)
        thr=empty(d,64)
        for j in range(d):
            a,idx,c=np.unique(A[j],return_index=True,return_counts=True)
            b=np.minimum(c,300)
            t=b.cumsum(); t=t[-1]*np.arange(64)/64
            ix=b.cumsum().searchsorted(t).clip(1,len(a)-1)
            thr[j]=(a[ix]+a[ix-1])*0.5
        return thr
    @staticmethod
    def encode(X,thr):
        Xb=np.empty(X.shape,np.uint8)
        lib.quantize(*arr(len(X),X.shape[1],f32(X),thr,Xb))
        return Xb
    def fit(self,X,y,w=None,ntrees=36,mtry=15,minleaf=16,maxdepth=17,npick=0,maxsamp=2048,
              take=250000,seed=89541):
        t0=time.monotonic()
        X=f32(X); y=f32(y.ravel()); n,d=X.shape
        assert y.shape==(n,) and d<=1024 and 0<=npick<16
        w=f32(w.ravel()) if w is not None else np.ones(n,'f')
        assert len(w)==n
        log('forest fit',X.shape,'avg',round(float(y.mean()),4),'sd',round(float(y.std()),4))
        rng=np.random.default_rng(seed)
        thr=self.cuts(X,rng)
        Xb=np.empty((n,d),np.uint8)
        ntake=min(int(0.82*n),take)
        def qt(pair):
            A,B=pair;lib.quantize(*arr(len(A),d,A,thr,B))
        with cf.ThreadPoolExecutor(4) as pool:
            list(pool.map(qt,zip(np.array_split(X,4),np.array_split(Xb,4))))
        return self.grow(Xb,thr,y,w,ntrees,mtry,minleaf,maxdepth,npick,maxsamp,take,rng)
    def grow(self,Xb,thr,y,w,ntrees=40,mtry=25,minleaf=18,maxdepth=18,npick=0,maxsamp=2048,take=350000,rng=None):
        if rng is None:rng=np.random.default_rng(89541)
        t0=time.monotonic()
        n,d=Xb.shape
        assert d<=1024 and Xb.dtype==np.uint8 and y.shape==w.shape==(n,)
        ntake=min(int(0.82*n),take)
        y=f32(y);w=f32(w)
        def tree(tseed):
            out=empty(2*ntake,2)
            m=lib.fit_tree(*arr(int(tseed),n,d,ntake,min(d,mtry),minleaf,maxdepth,npick,maxsamp,Xb,y,w,thr,out,len(out)))
            return out[:m].copy()
        with cf.ThreadPoolExecutor(4) as pool:
            trees=list(pool.map(tree,rng.integers(2**31,size=ntrees)))
        self.d=d
        self.offsets=np.cumsum([0]+[len(t) for t in trees[:-1]],dtype=np.int32)
        self.nodes=np.vstack(trees)
        log('trained',ntrees,'trees;',len(self.nodes),'nodes (%.1fs)'%(time.monotonic()-t0))
        return self
    def __call__(self,x,n=None):
        x=f32(x); assert x.shape[-1]==self.d
        y=empty(*x.shape[:-1]); n=len(self.offsets) if n is None else min(len(self.offsets),n)
        lib.predict_vec(*arr(y.size,self.d,n,x,self.offsets,self.nodes,y))
        return y
