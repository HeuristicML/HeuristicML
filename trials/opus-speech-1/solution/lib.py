import os, ctypes, subprocess
import numpy as np
from tflib import load
L = load('sep.cpp')
def P(a): return a.ctypes.data_as(ctypes.c_void_p)
i64 = ctypes.c_int64; dbl = ctypes.c_double; flt = ctypes.c_float
FW = 256
def assign(X, C, nth=4):
    X = np.ascontiguousarray(X); idx = np.zeros(len(X), np.int32); d = np.zeros(len(X), np.int32)
    L.assign_l1(P(X), i64(len(X)), P(C), len(C), P(idx), P(d), nth); return idx, d
def topn(X, C, N, nth=4):
    X = np.ascontiguousarray(X); idx = np.zeros((len(X),N), np.int32); d = np.zeros((len(X),N), np.int32)
    L.topn_l1(P(X), i64(len(X)), P(C), len(C), N, P(idx), P(d), nth); return idx, d
def kmeans(X, K, iters, seed=0, nth=4):
    rng = np.random.default_rng(seed)
    C = np.ascontiguousarray(X[np.sort(rng.choice(len(X), K, replace=False))]).copy(); obj = np.zeros(iters)
    L.kmeans_l1(P(X), i64(len(X)), P(C), K, iters, seed, P(obj), nth); return C, obj
def pair_search(Y, C, M=300, R=8, Q=30, capA=20, wo=6, capD=80, N=50, l2=0, nth=4):
    T = len(Y); I = np.zeros((T,N), np.int32); J = I.copy(); D = I.copy()
    L.pair_search(P(Y), T, P(C), len(C), M, R, Q, capA, wo, capD, N, l2, P(I), P(J), P(D), nth)
    return I, J, D

def soft_counts(idx, wt, off, grp, G, K, trans=True, nth=4):
    H = np.zeros((G,K), np.float32); A = np.zeros((K,K), np.float32) if trans else None
    L.soft_counts(P(idx), P(wt), idx.shape[1], P(off), len(off)-1, P(grp), G, K, P(H), P(A) if trans else None, nth)
    return H, A
L.fb_pairs.restype = dbl
def fb(I, J, E, A, r1, r2, w, powA=1.0):
    T, N = I.shape; post = np.zeros((T,N,2), np.float32)
    ll = L.fb_pairs(P(I), P(J), P(E), T, N, len(w), P(A), P(r1), P(r2), P(w), flt(powA), P(post)); return post, ll
def masks(I, J, post, C, tab):
    T, N = I.shape; m = np.zeros((T,FW), np.float32); e1 = m.copy(); e2 = m.copy()
    L.pair_masks(P(I), P(J), P(post), T, N, P(C), P(tab), P(m), P(e1), P(e2)); return m, e1, e2
def pair_ll(I, J, E, R, eps=1e-3, nth=4):
    T, N = I.shape; G = R.shape[1]; LL = np.zeros((G,G), np.float32)
    L.pair_ll(P(I), P(J), P(E), T, N, G, P(R), flt(eps), P(LL), nth)
    return LL

def viterbi(I, J, E, A, w):
    T, N = I.shape; pi = np.zeros(T, np.int32); pj = pi.copy(); c = np.zeros(T, np.float32)
    L.viterbi_pairs(P(I), P(J), P(E), T, N, len(w), P(A), P(w), P(pi), P(pj), P(c)); return pi, pj, c
L.orient_sync.restype = dbl
def orient_sync(X, M, c, nstart=40, iters=20, seed=0):
    X = np.ascontiguousarray(X, np.float32); M = np.ascontiguousarray(M, np.float32); s = np.zeros(len(X), np.int32)
    o = L.orient_sync(P(X), len(X), X.shape[1], P(M), P(np.ascontiguousarray(c, np.float32)), nstart, iters, seed, P(s)); return s, o

def guided_fb(I, J, D, C, A, w, tab, M, om, tau=8000., beta=0.1, N=100, Em=None):
    T, N0 = I.shape; m = np.zeros((T,FW),np.float32); e1 = m.copy(); e2 = m.copy(); act = np.zeros(T,np.float32)
    ed = 0 if Em is None else Em.shape[1]; xa = np.zeros((T,max(ed,1)),np.float32); xb = xa.copy()
    L.guided_fb(P(I),P(J),P(D),T,N0,N,len(w),P(C),P(A),P(w),P(tab),P(np.ascontiguousarray(M,np.float32)),P(np.ascontiguousarray(om,np.float32)),flt(tau),flt(beta),P(m),P(e1),P(e2),P(act),None if Em is None else P(Em),ed,P(xa),P(xb)); return m,e1,e2,act,xa,xb
