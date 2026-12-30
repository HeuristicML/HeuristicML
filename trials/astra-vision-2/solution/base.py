from common import *
from txt import *
import scipy.linalg as la
from scipy.linalg import lapack

def add_diag(t,a):
    t.flat[::t.shape[0]+1]+=a
    return t

def inverse(t):
    assert t.dtype==np.float32
    L,info=lapack.spotrf(t,clean=0)
    if info:raise ValueError(info)
    xx,info=lapack.spotri(L,overwrite_c=1)
    if info:raise ValueError(info)
    xx=np.triu(xx)
    out=xx.T+xx
    out.flat[::len(xx)+1]*=.5
    return out

def kernel(components):
    if isinstance(components,str):components={components:1.}
    k=None
    for name,w in components.items():
        g=load(name)
        g=cenk(g)
        g*=np.float32(w/g.diagonal().mean())
        if k is None:k=g
        else:k+=g
    return k/sum(components.values())
