"""Disjoint groups of labeled images for learning calibrators."""
from common import *
from txt import *
from base import inverse,add_diag
from scoring import *
import scipy.linalg as la

class Split:
    def __init__(self,ind):
        self.index=ind
        self.inverses={}
        self.final=ind==n_train//1000
        self.tag=str(ind) if not self.final else 'f'
        o=corpus()[1]
        order=np.concatenate([np.random.default_rng(27369).permutation(n_train),np.arange(n_train,n_all)])
        val=order[ind*1000:ind*1000+1000]
        tr=np.setdiff1d(np.arange(n_train),val)
        self.tr,self.val=tr,val
        self.nt=len(tr);self.nv=len(val)
        self.ct=np.where(np.isin(o,tr))[0] # columns of training captions
        self.cv=np.where(np.isin(o,val))[0] if not self.final else np.arange(n_train*5,n_all*5)
        self.ot=np.searchsorted(tr,o[self.ct])
        self.pool=sparse.csr_matrix((np.full(len(self.ct),.2,'f'),(self.ot,np.arange(len(self.ct)))),shape=(self.nt,len(self.ct)))
        if not self.final:
            iv=np.empty(n_train,int);iv[val]=np.arange(len(val))
            self.labels=iv[o[self.cv]]
            assert np.all(np.bincount(self.labels)==5)
    def select(self,X):
        return X[self.ct],X[self.cv]
    def average(self,X):
        x,y=self.select(X)
        return self.pool@x,y
    def kernels(self,K):
        return K[np.ix_(self.tr,self.tr)],K[np.ix_(self.val,self.tr)]
    def weights(self,K,r):
        if (id(K),r) in self.inverses:
            # Inverting once per set of kernel parameters. The Schur
            # complement removes the 1k validation rows from the fit.
            A=self.inverses[(id(K),r)]
            if self.final:
                return K[n_train:,:n_train]@A, r*A
            U=A[np.ix_(self.val,self.tr)]
            V=A[np.ix_(self.val,self.val)]
            W=-(inverse(V)@U)
            B=A[np.ix_(self.tr,self.tr)];B+=U.T@W;B*=r
            return W,B
        g,h=self.kernels(K)
        B=inverse(add_diag(g,r));return h@B,B*r
    def load(self,name,mmap=None):return load(name+self.tag,mmap)
    def save(self,name,x):save(name+self.tag,x)

def splits(only=None):
    for i in list(range(n_train//1000+1)) if only is None else only:
        yield Split(i)

def gallery():return Split(n_train//1000)

class DualCCA:
    """Fit with a linear text view, and regularized image kernel."""
    def __init__(self,fold,X,reg):
        y,t=fold.average(X)
        y=y.toarray();t=t.toarray();m=y.mean(axis=0)
        y-=m;t-=m
        a=reg*(X.multiply(X)).sum()/X.shape[0]*fold.nt/6000
        self.C=C=la.cholesky(add_diag(y.T@y,a),lower=True,check_finite=False)
        self.y,self.t=[la.solve_triangular(C,x.T,lower=True,check_finite=False).T for x in (y,t)]
    def solve(self,W,B):
        U,v=self.y,self.t
        self.mat=U.T@(U-B@U)
        w,H=la.eigh(self.mat,driver='evd',check_finite=False)
        self.w=w[::-1].copy().clip(min=1e-6,max=1.)
        self.H=H[:,::-1].copy()
        self.a=(W@U)@self.H
        self.b=v@self.H
        return self
    def project(self,p=1.75):
        return self.a*self.w**(.5*p-.5),self.b*self.w**(.5*p)
    def score(self,p=1.75):
        a,b=self.project(p);return unit(a)@unit(b).T
