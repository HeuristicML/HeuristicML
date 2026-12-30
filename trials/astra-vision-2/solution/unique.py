from cover import *

def symmetrize(ids,s,Q,sy=.38,cap=.96):
    score=s[np.arange(len(s))[:,None],ids]
    a=score[:,None,:]-score[:,:,None]
    return (Q*(1.-sy)+sy*np.minimum(cap,Q.transpose(0,2,1)*np.exp(a))).clip(0.,cap)

import ctypes
from ctypes import c_int,c_void_p as ptr,c_float
lib=ctypes.CDLL('./low.so')
lib.order_search.argtypes=[ptr]*6+[c_int]*3+[c_float]*2+[c_int,c_int]
lib.order_search.restype=None

def search_order(ids,Q,s,S,start=None,fac=1.,sy=.35,gamma=1.,cap=.97,c=.2,type=0,rounds=3):
    # s: base column utility, S: adjusted row log-probabilities
    ans=np.array(s if start is None else start,'d',order='C',copy=True)
    P=symmetrize(ids,s,Q,sy,cap)
    P=np.ascontiguousarray(np.minimum(P*fac,cap),'f')
    ids=np.ascontiguousarray(ids,'i');ct=np.ascontiguousarray(rc_top(ans.T,11),'i')
    wr=np.ascontiguousarray(np.exp(np.take_along_axis(S,ids,axis=1)),'f');wc=np.ascontiguousarray(np.exp(s),'f')
    assert s.shape==ans.shape==S.shape and ids.shape[0]==s.shape[0] and P.shape==(len(s),ids.shape[1],ids.shape[1])
    lib.order_search(ids.ctypes.data,ct.ctypes.data,wr.ctypes.data,wc.ctypes.data,P.ctypes.data,ans.ctypes.data,len(s),s.shape[1],ids.shape[1],gamma,c,type,rounds)
    return ans
