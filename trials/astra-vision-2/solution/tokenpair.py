from caption import *
import ctypes
from ctypes import c_void_p as ptr, c_int
lib=ctypes.CDLL('./low.so')
lib.term_score.argtypes=[ptr,ptr,c_int,ptr,ptr,c_int,ptr,ptr,ptr,ptr,ptr,c_int,ptr]
lib.term_score.restype=None

def term_features(f,i,j):
    X=features()[0].copy();X.data[:]=1
    xt,t=f.select(X)
    prior=np.asarray(X.sum(0),'f').ravel()/X.shape[0]
    df=np.asarray(xt.sum(0),'f').ravel()
    idf=-np.log(prior)
    D=(X.T@X).toarray(order='C')
    y=f.pool@xt
    C=((y.T@y)*25-xt.T@xt).toarray(order='C')
    assert t.indices.dtype==t.indptr.dtype==i.dtype==j.dtype==np.int32
    assert C.dtype==D.dtype==idf.dtype==df.dtype==prior.dtype==np.float32
    out=np.zeros((len(i),2,25),'f')
    lib.term_score(i.ctypes.data,j.ctypes.data,len(i),t.indptr.ctypes.data,t.indices.ctypes.data,X.shape[1],C.ctypes.data,D.ctypes.data,idf.ctypes.data,df.ctypes.data,prior.ctypes.data,len(f.ct),out.ctypes.data)
    return np.concatenate([out.mean(axis=1),np.abs(out[:,0,5:]-out[:,1,5:])],axis=1)

def generate2(only=None):
    for f in splits(only):
        i,j=f.load('capij')
        x=term_features(f,i,j)
        log('term evidence',f.index,x.shape)
        f.save('capword',x)
