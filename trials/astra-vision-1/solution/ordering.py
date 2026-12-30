"""Combine two possibly conflicting ranking objectives. Think of the
image-caption matrix as edges with two utilities, one for the row and one
for the column. Order enough edges to decide the top sets at all required
cutoffs. Entries chosen earlier receive strictly higher scores.

order.cpp uses an upper bound from the hypothetical case of optimizing
all rows and columns independently. For vertex v and cutoff k, let t be
the remaining top-k capacity. The best possible future reward there is
the sum of the t greatest remaining utilities for v. Putting an edge
of utility u next costs max(0, t-th utility - u) in this bound if t>0.
Greedily select the least-cost edge advancing at least one endpoint
without loss to that endpoint. Sum the costs over all cutoffs and weight
the column costs by gamma.
"""
import ctypes as ct
import numpy as np
_rank=ct.CDLL('./order.so')

def ordered(R,C,gamma=.25,ex=1.,exp2=None,subset=45):
    n,m=R.shape
    if exp2 is None:exp2=ex
    # union of row-preferred and column-preferred candidates
    ri=np.argpartition(R,-subset,axis=1)[:,-subset:]
    ci=np.argpartition(C,-subset,axis=0)[-subset:]
    ids=np.union1d((ri+np.arange(n)[:,None]*m).ravel(),(ci*m+np.arange(m)).ravel())
    rows=(ids//m).astype('i');cols=(ids%m).astype('i')
    a=R[rows,cols].astype('d');b=C[rows,cols].astype('d')
    r=np.exp(ex*a);c=np.exp(exp2*b)
    scores=np.ascontiguousarray(C,'f').copy()
    ptr=lambda x:ct.c_void_p(x.ctypes.data)
    k=_rank.ranking(n,m,len(ids),ptr(rows),ptr(cols),ptr(r),ptr(c),ptr(scores),ct.c_double(gamma))
    assert 10*max(n,m)<=k<=10*(n+m)
    return scores
