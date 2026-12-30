"""Speaker discriminant analysis on the training mixtures, and
polynomial regression by direct solve in discriminant coordinates."""
import os
import numpy as np
from scipy.linalg import eigh, solve

def partition(x):return np.split(x,np.flatnonzero(np.diff(x[:,0]))+1)

def fit(x, filename):
    m=x.shape[1]-8
    idx=np.array([0,2,3,4,5,6,7,8,9,10,13,14,15,16,17,48,49,50,51,52,53,54,55,80,81,112,113,114,115,116,117,118,128,129,144,145,146,147,148,149,150,151,196,197,248,249,250,251,252,253,424,425,426,427,428,429],np.int32)
    # Quadratic terms, centered on a mixture-by-mixture basis.
    vals=[];groups=partition(x);n=len(groups)
    for p in groups:
        w=np.minimum(p[:,3],.4)**.75;w/=w.sum()+1.e-4
        d=p[:,8+idx];vals.append(d-w@d)
    vals=np.concatenate(vals)
    scale=1/(vals.std(0)+1e-5);
    is_,js=np.triu_indices(len(idx));mz=m+len(is_)
    # Weighted within-mixture scatter. Estimate the source signal in the
    # scatter using consistently signed contrasts from disjoint halves.
    C = np.zeros((mz,mz)); L=[];R=[]; start=0
    for p in groups:
        w=np.minimum(p[:,3],1.2)**1.1;w/=w.sum()+1e-12
        y=np.sign(p[:,2]);v=vals[start:start+len(p)];start+=len(p)
        v=np.clip(v / np.sqrt(.55/scale**2+.45*(w@(v*v))),-3,3)
        a=np.empty((len(p),mz),np.float32);a[:,:m]=p[:,8:];a[:,m:]=v[:,is_]*v[:,js]
        d=a-w@a; h=len(p)//2
        L.append((w[:h]*y[:h])@d[:h]);R.append((w[h:]*y[h:])@d[h:])
        d*=np.sqrt(w[:,None]);C+=d.T@d
    L=np.stack(L).astype(float);R=np.stack(R).astype(float)
    B=(L+R).T@(L+R); F=2*(L.T@R+R.T@L); Q=.42*B+.58*F
    alpha=float(os.environ.get('PREG',.12))
    A=C+np.diag(np.diag(C)*np.r_[np.full(m,.055),np.full(mz-m,alpha)]+1e-8)
    with open(filename,'wb') as out:
        def write(mat):
            np.array(mat.shape,np.int32).tofile(out); mat.astype(np.float32).tofile(out)
        def fisher(k,sel):
            ids=np.arange(m)[sel];sl=np.ix_(ids,ids)
            e,U=eigh(Q[sl],A[sl]);e=np.clip(e[::-1][:k],.01,.65);U=U[:,::-1][:,:k]
            print('discriminant factors:',len(ids),np.round(e[:6],3))
            W=np.zeros((m,k));W[ids]=U*np.sqrt(n)
            return W,e
        W,e=fisher(14,slice(None))
        P=solve(A,Q[:,:m]@W,assume_a='pos')
        write((P*e**(-.42)).T)
        for k,sel in [(10,slice(144)),(9,np.r_[144:312,360:472]),(10,slice(None))]:
            W,e=fisher(k,sel);write((W*e**.47).T)
        np.array([len(idx)],np.int32).tofile(out);idx.tofile(out);scale.astype(np.float32).tofile(out)

if __name__=='__main__':
    x=np.fromfile('tr.bin',dtype=np.float32).reshape(-1,472+8)
    stride=max(1,len(x)//105000)
    fit(x[::stride], 'lda.bin')
