import numpy as np, ctypes, os
_lib=None
def lib():
    global _lib
    if _lib is None:
        _lib=ctypes.CDLL(os.environ.get('MOTION_SO','/work/cache/motion.so'))
        _lib.motion_one.restype=None; _lib.backtrace.restype=None
    return _lib
DEF=dict(M=6,tw=None,D=14,s1=2.0,a1=1.0,s2=5.0,a2=0.5,ag=0.1,prior=0.02,fsm=1.5,lo=10.0)
def motion(frames, **kw):
    """frames: list of contiguous uint8 arrays (T,H,W), last frame = t0.  returns v (n,2,G,G) in px/frame and matching quality"""
    p=dict(DEF); p.update(kw)
    n=len(frames); T,H,_=frames[0].shape; G=H//8; M=p['M']; d=ctypes.c_double; P=lambda a:a.ctypes.data_as(ctypes.c_void_p)
    tw=np.asarray(p['tw'] if p['tw'] is not None else np.ones(M+1),np.float32)
    v=np.empty((n,2,G,G),np.float32); q=np.empty((n,G,G),np.float32)
    for i in range(n):
        f=np.ascontiguousarray(frames[i])
        lib().motion_one(P(f),T,H,M,P(tw),p['D'],d(p['s1']),d(p['a1']),d(p['s2']),d(p['a2']),d(p['ag']),d(p['prior']),d(p['fsm']),d(p['lo']),P(v[i]),P(q[i]))
    return v,q
def backtrace(v,H=384,step=1,off=0.0,L=12):
    h=H//step; out=np.empty((L,2,h,h),np.float32); v=np.ascontiguousarray(v,np.float32)
    lib().backtrace(v.ctypes.data_as(ctypes.c_void_p),v.shape[-1],H,step,ctypes.c_float(off),L,out.ctypes.data_as(ctypes.c_void_p))
    return out
def refine(I,v0,M=2,tw=None,R=4,st=0.5,s1=1.0,a1=1.0,s2=3.0,a2=0.3,prior=0.5,fsm=0.8,lo=10.0):
    d=ctypes.c_double; P=lambda a:a.ctypes.data_as(ctypes.c_void_p); lib().refine_one.restype=None
    I=np.ascontiguousarray(I); v0=np.ascontiguousarray(v0,np.float32); out=np.empty_like(v0); tw=np.asarray(tw if tw is not None else np.ones(M+1),np.float32)
    lib().refine_one(P(I),I.shape[0],I.shape[1],P(v0),M,P(tw),R,d(st),d(s1),d(a1),d(s2),d(a2),d(prior),d(fsm),d(lo),P(out)); return out
def parcel(v,H=384,step=2,L=12,it=4):
    h=H//step; out=np.empty((L,2,h,h),np.float32); v=np.ascontiguousarray(v,np.float32); lib().parcel.restype=None
    lib().parcel(v.ctypes.data_as(ctypes.c_void_p),v.shape[-1],H,step,L,it,out.ctypes.data_as(ctypes.c_void_p)); return out
