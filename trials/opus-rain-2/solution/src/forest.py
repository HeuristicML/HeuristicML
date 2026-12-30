import numpy as np, ctypes, os
_lib=None; _p=lambda a:a.ctypes.data_as(ctypes.c_void_p) if a is not None else None
def lib():
    global _lib
    if _lib is None:
        _lib=ctypes.CDLL(os.environ.get('FOREST_SO','/work/cache/forest.so')); _lib.forest_fit.restype=ctypes.c_void_p
    return _lib
class Forest:
    def __init__(self,ntree=40,mtry=30,maxdepth=18,minleaf=60,nthr=0,evfrac=0.63,sampfrac=1.0,shrink=0.0,seed=1,rlam=0.0):
        self.par=np.array([ntree,mtry,maxdepth,minleaf,nthr,evfrac,sampfrac,shrink,seed,rlam],np.float64); self.h=None
    def fit(self,X,y,w,ev,lam,nev=None):
        assert X.flags.c_contiguous and X.dtype==np.uint8
        y=np.ascontiguousarray(y,np.uint8);w=np.ascontiguousarray(w,np.float32);ev=np.ascontiguousarray(ev,np.int32);lam=np.ascontiguousarray(lam,np.float32)
        self.h=lib().forest_fit(_p(X),ctypes.c_int64(len(X)),X.shape[1],_p(y),_p(w),_p(ev),int(nev or ev.max()+1),_p(self.par),_p(lam)); return self
    def predict(self,X,ev=None,threads=4):
        X=np.ascontiguousarray(X); out=np.empty((len(X),6),np.float32); ev=None if ev is None else np.ascontiguousarray(ev,np.int32)
        lib().forest_predict(ctypes.c_void_p(self.h),_p(X),ctypes.c_int64(len(X)),_p(ev),_p(out),threads); return out
    def stats(self): o=np.zeros(2); lib().forest_stats(ctypes.c_void_p(self.h),_p(o)); return o
    def usage(self,F): o=np.zeros(F); lib().forest_usage(ctypes.c_void_p(self.h),_p(o)); return o
    def free(self):
        if self.h: lib().forest_free(ctypes.c_void_p(self.h)); self.h=None
    def __del__(self):
        try: self.free()
        except Exception: pass

def leaf_ridge(f, X, y, w, l0, l1=1e-4):
    """joint ridge solution for all leaf vectors on (X,y,w) by direct Cholesky solve; prior mean = plain bagged leaf means.
    l0: pseudo sample count per leaf.  Returns one leaf matrix per l0."""
    from scipy.linalg import lapack
    NT=int(f.par[0]); off=np.zeros(NT+1,np.int64); lib().forest_nleaf.restype=ctypes.c_int64; P=lib().forest_nleaf(ctypes.c_void_p(f.h),_p(off))
    lf=np.empty((NT,len(X)),np.uint16); lib().forest_leaves(ctypes.c_void_p(f.h),_p(X),ctypes.c_int64(len(X)),_p(lf))
    G=np.zeros((P,P),np.float32); B=np.zeros((P,6)); c=np.zeros(P); y=np.ascontiguousarray(y,np.uint8); w=np.ascontiguousarray(w,np.float32)
    lib().leaf_gram(_p(lf),ctypes.c_int64(len(X)),NT,_p(off),_p(y),_p(w),_p(G),ctypes.c_int64(P),_p(B),_p(c)); del lf
    # symmetric scaling to unit diagonal
    d=np.maximum(np.diag(G).astype(np.float64),1e-6); s=1/np.sqrt(d); sf=s.astype(np.float32); G*=sf[:,None]; G*=sf[None,:]
    m0=B/d[:,None]/NT; res=[]; l0=list(np.atleast_1d(l0))
    for j,lam in enumerate(l0):
        pen=lam/np.maximum(c,1)+l1                       # relative penalty of a leaf with c samples
        A=np.array(G.T,order='F',copy=True) if j<len(l0)-1 else G.T      # G is symmetric: the transposed view is Fortran ordered, no copy
        A[np.diag_indices(P)]=(1+pen).astype(np.float32)
        ch,info=lapack.spotrf(A,lower=1,overwrite_a=1,clean=0)
        if info!=0: raise np.linalg.LinAlgError('spotrf %d'%info)
        rhs=(B*s[:,None]+pen[:,None]*(m0/s[:,None])).astype(np.float32); a,info=lapack.spotrs(ch,np.asfortranarray(rhs),lower=1)
        res.append((a*sf[:,None]*NT).astype(np.float32)); del A,ch
    return res
def set_leaves(f,A): A=np.ascontiguousarray(A,np.float32); lib().forest_set_leaves(ctypes.c_void_p(f.h),_p(A))
