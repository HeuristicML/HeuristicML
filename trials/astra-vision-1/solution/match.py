"""Image-caption competition and pooling features. There are three base
score matrices in Match: s0 uses one caption, s1 pools with likely related
captions, and s2 uses intermediate pooling. Form their union-style shortlist
in both retrieval directions. Build substantially more detailed statistics
only for the pairs on the shortlist.
"""
import time
import numpy as np
from scipy import sparse
from model import cosine,unit
from joint import calibrate,lse

# Candidate selection includes both kinds of queries
def best(x,k):
    rows=np.arange(len(x))[:,None]
    i=np.argpartition(x,-k,axis=1)[:,-k:]
    return i[rows,np.argsort(-x[rows,i],axis=1)]

def shortlist(s,ni=23,nj=57):
    u=best(s,nj);v=best(s.T,ni)
    n,m=s.shape
    a=(u+m*np.arange(n)[:,None]).ravel()
    b=(v*m+np.arange(m)[:,None]).ravel()
    pairs=np.union1d(a,b)
    return pairs//m,pairs%m

def lnorm(a,axis,exp):
    return a*exp-lse(a*exp,axis)

def vecnorm(x):return np.sqrt(np.einsum('ij,ij->i',x,x))

def affinity(A,B,P,w=1.,u=1.36):
    V=sparse.csr_matrix(P).power(u)@B
    raw=cosine(A,B);grp=cosine(A,B+V*w)
    return V,raw,grp

class Match:
    def __init__(self,A,B,P):
        self.t=time.time()
        self.A=A;self.B=B;self.P=P
        self.cols=[];self.groups=[]
        self.V,self.r0,self.r1=affinity(A,B,P)
        self.s0=calibrate(self.r0)
        self.s1=calibrate(self.r1)
        self.r2=cosine(A,B+.36*self.V)
        self.s2=calibrate(self.r2)
        self.i,self.j=shortlist(.5*(self.s1+self.s2))
    def add(self,*vals):
        for x in vals:self.cols.append(x)
    def tag(self,name):self.groups.append((name,len(self.cols)))
    def sims(self,r,s):
        # Statistics of the score distributions and alternative normalizers
        i,j=self.i,self.j
        u=r*(2.1/max(1.e-7,r.std()))
        v=r[i,j]
        ps=s[i,j]
        self.add(v,ps,lnorm(s,0,1.3)[i,j],lnorm(s,1,1.25)[i,j])
        for axis in (0,1):
            idx=j if axis==0 else i
            mx=lse(u,axis).ravel()[idx]
            self.add(mx,u[i,j]-mx,v/np.maximum(1.e-7,r.std(axis)[idx]))
        # ratios to competitors in row and column
        for a,b,mat in [(i,j,s),(j,i,s.T)]:
            ind=best(mat,30)
            top=mat[np.arange(len(mat))[:,None],ind]
            n=top.shape[1]
            first=top[a,0]; tenth=top[a,9]
            self.add(first, np.where(ind[a,0]==b,top[a,1],first)-ps, tenth, ps-tenth,
                     (ps-top[a,4])/(.15+first-top[a,19]), (top[a]>ps[:,None]).sum(1))
    def quality(self):
        # confidence / coherence estimates
        a,b,p=self.A,self.B,self.P
        i,j=self.i,self.j;v=self.V
        self.add(vecnorm(a)[i],vecnorm(b)[j],vecnorm(v)[j],vecnorm(v+b)[j],
                 np.einsum('ij,ij->i',unit(v),unit(b))[j],p.max(1)[j],p.sum(1)[j],np.einsum('ij,ij->i',p,p)[j])
    def corroboration(self):
        i,j=self.i,self.j;P=self.P
        ix=np.arange(len(P))[:,None]
        near=best(P,22)
        weights=P[ix,near]
        weights0=weights[j]+.00001
        wk=weights0**1.25
        for q in [self.s0,self.s1]:
            # evidence at the most related other captions
            u=q[i[:,None],near[j]]
            pred=q[i,j]
            lp=lnorm(q,0,1.22)
            prob=np.exp(lp[i[:,None],near[j]])
            wp=weights0*prob
            mx=u.max(1);avg=(u*wk).sum(1)/wk.sum(1)
            self.add(u[:,0],mx,avg,avg-pred,
                     (wp.sum(1)),wp.max(1),wp.sum(1)-wp.max(1),wp[:,0],
                     (wp/(.02+prob)).sum(1), (u+np.log(weights0)).max(1))
            conf=np.exp(lp)
            self.add(conf.sum(1)[i],conf.sum(1)[i]-np.exp(lp[i,j])-wp.sum(1))
        # Are top ranked captions compatible with this caption?
        for q in (self.s0,self.s1):
            ids=best(q,18)
            u=ids[i]
            aff=P[j[:,None],u]
            self.add(aff.max(1),aff[:,:5].sum(1),aff.sum(1),
                     np.max(np.where((aff>.05)|(j[:,None]==u),-1.e4,q[i[:,None],u]),axis=1)-q[i,j])
    def extract(self):
        self.sims(self.r0,self.s0);self.tag('single')
        self.sims(self.r1,self.s1);self.tag('group')
        self.add(self.s2[self.i,self.j],self.r2[self.i,self.j],(self.s0-self.s1)[self.i,self.j]);self.tag('other')
        self.quality();self.tag('quality')
        self.corroboration();self.tag('support')
        return self.matrix()
    def matrix(self):
        return np.stack(self.cols,axis=1,dtype='f')


def et(trainsets,n=56,leaf=35,feat=.21,seed=635,**options):
    from sklearn.ensemble import ExtraTreesClassifier
    X=np.vstack([s[0] for s in trainsets]); y=np.concatenate([s[1] for s in trainsets])
    est=ExtraTreesClassifier(n_estimators=n,max_features=feat,max_depth=22,min_samples_leaf=leaf,n_jobs=4,random_state=seed,**options)
    return est.fit(X,y)

def place(s,ids,v):
    q=np.log(np.maximum(v.astype('f'),1.e-8))
    ans=s*.06-21
    ans[ids]=q
    return ans
