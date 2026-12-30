"""Posterior sampling for co-caption probabilities under a block model."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import c_void_p as ptr, c_int
lib=ctypes.CDLL('./low.so')
lib.sample_blocks.argtypes=[ptr,ptr,ptr,c_int,c_int,c_int,c_int,c_int,c_int,ptr]
lib.sample_blocks.restype=None

def block_sample(score,P,reps=120,skip=1500,burn=48,num=4,seed=68412):
    L=np.ascontiguousarray(score,'f');n=len(P)
    assert n%5==0
    prop=P/(P.sum(1,keepdims=True)+.001)
    prop=prop+prop.T+np.float32(.42/n)
    # Each update first selects an edge (0,1) of this fixed proposal graph.
    # The conditional resampling includes the corresponding selection probability.
    p=prop.ravel().astype('d');cdf=np.cumsum(p);cdf/=cdf[-1]
    def run(i):
        r=np.random.default_rng(seed+i).random((burn+reps)*skip)
        draws=np.searchsorted(cdf,r).astype('i')
        counts=np.zeros_like(P,dtype='f',order='C')
        lib.sample_blocks(L.ctypes.data,prop.ctypes.data,draws.ctypes.data,len(draws),seed+i,n,burn,reps,skip,counts.ctypes.data)
        return counts
    with ThreadPoolExecutor(4) as pool:
        q=sum(pool.map(run,range(num)))
    return q*(1./(num*reps))

def sampled(P,a=.55,smooth=.00025,odds=.3,**kw):
    L=np.log(P+smooth)-odds*np.log(1.005-P)
    return block_sample(L*a,P,**kw)
