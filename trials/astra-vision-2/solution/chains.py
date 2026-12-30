from common import *
from scoring import *
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import c_void_p as ptr,c_int
lib=ctypes.CDLL('./low.so')
lib.sample_chain.argtypes=[ptr,ptr,ptr,ptr,c_int,c_int,c_int,c_int,c_int,ptr,ptr]
lib.sample_chain.restype=None

def posterior(s,A,prop=None,num=4,seed=1948,burn=80,reps=180,skip=2400,also=False):
    n=s.shape[1]
    if prop is None:prop=s
    h=np.exp(.85*(prop-prop.max(0)))
    f=h/h.sum(0)[None,:]+np.float32(.36/len(h))
    cdf=np.cumsum(f.ravel(),dtype='d');cdf/=cdf[-1]
    s,A,f=[np.ascontiguousarray(x,'f') for x in (s,A,f)]
    assert n==len(s)*5 and A.shape==(n,n) and f.shape==s.shape
    def run(k):
        d=np.searchsorted(cdf,np.random.default_rng(seed+k).random((burn+reps)*skip)).astype('i')
        counts=np.zeros_like(s);co=np.zeros_like(A) if also else None
        lib.sample_chain(s.ctypes.data,A.ctypes.data,f.ctypes.data,d.ctypes.data,seed+k,n,burn,reps,skip,counts.ctypes.data,co.ctypes.data if also else None)
        return counts,co
    with ThreadPoolExecutor(4) as pool:
        x,y=zip(*pool.map(run,range(num)))
    return sum(x)/(num*reps),sum(y)/(num*reps) if also else None

def energy(P,a=.48,odds=.4,b=.0006):
    return a*(np.log(P+b)-odds*np.log(1.01-P))
