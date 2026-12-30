# Supplementary grouping hypotheses from a distribution on permutations
# of the text pool into blocks of 5. No visual info used for these samples.
import ctypes as ct
import numpy as np
from scipy import sparse
from model import cosine
from joint import calibrate,lse
from match import best,lnorm

_mc=ct.CDLL('./part.so')

_mc.partition_mc.restype=None

def samples(P,reps=8,sweeps=160):
    # Target unnormalized mass: exp(sum of w[j,k] over caption pairs
    # in the same block). Return empirical probabilities of co-membership,
    # not one hard clustering. part.cpp uses Metropolis swaps with a
    # mixture of uniform and text-informed proposals.
    n=len(P)
    # Pairwise likelihood factors with a floor on the influence of absent links
    w=np.ascontiguousarray(np.log1p(P/(1.02-P)/.014),'f')
    near=np.ascontiguousarray(best(P,16),'i');prob=P[np.arange(n)[:,None],near]
    cum=np.cumsum(prob,axis=1)
    cum*=.5/(cum[:,-1:]+1.e-10)
    out=np.zeros_like(w)
    ptr=lambda x:ct.c_void_p(x.ctypes.data)
    _mc.partition_mc(n,ptr(w),ptr(near),ptr(cum),reps,sweeps,55,ptr(out))
    return np.clip(out,0.,1.)

def adjusted(P):
    # Discount evidence of a link when there are too many plausible
    # alternatives relative to the known cardinality of the blocks
    d=P.sum(0)
    i,j=np.nonzero(P)
    p=P[i,j];z=d[i]+d[j]-2*p-5.6
    odds=(p/(1.00001-p))**1.08*np.exp(-.44*z)
    out=np.zeros_like(P);out[i,j]=odds/(1+odds)
    return out

class Context:
    def __init__(self,m,mc):
        self.plausible=adjusted(m.P)
        self.partition=mc
        W=sparse.csr_matrix(self.plausible).power(1.4)
        U=sparse.csr_matrix(np.where(mc>.009,mc,0))
        B=W@m.B
        G=U@m.B
        self.s=calibrate(cosine(m.A,m.B+.82*B))
        self.h=calibrate(cosine(m.A,m.B+.60*G))
        self.r=calibrate(cosine(m.A,m.B+.32*B+.14*G))
        self.g=calibrate(cosine(m.A,m.B+.84*B+.48*G))
    def features(self,m):
        i,j=m.i,m.j
        x=[]
        for q in [self.s,self.h,self.g,self.r]:
            x.extend([q[i,j],q[i,j]-m.s1[i,j],lnorm(q,0,1.26)[i,j],lnorm(q,1,1.25)[i,j],q.max(0)[j]])
        mc=self.partition
        t=best(mc,10);ix=np.arange(len(mc))[:,None]
        w=mc[ix,t]
        nb=t[j];wk=w[j]
        p=m.P[j[:,None],nb]
        ps=m.s0[i[:,None],nb]
        lp=lnorm(m.s0,0,1.21)[i[:,None],nb]
        x.extend([wk[:,0],wk[:,3],np.sum(wk**2,1),np.sum(p*wk,1),
                  np.sum(ps*wk,1)/(.05+np.sum(wk,1)),np.sum(wk*np.exp(lp),1),
                  self.plausible.sum(0)[j],self.plausible.max(0)[j]])
        return np.stack(x,axis=1,dtype='f')
