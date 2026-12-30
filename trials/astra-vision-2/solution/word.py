"""Cross-fitted calibration of visual evidence for individual terms."""
from folds import *
from base import kernel
from sklearn.ensemble import ExtraTreesClassifier

@functools.lru_cache(maxsize=None)
def terms(df=5):
    X,_=features(min_df=df)
    W=X.copy();W.data[:]=1.
    return W

def word_data(f,df=5):
    x,t=f.select(terms(df))
    use=np.where(t.getnnz(0)>0)[0]
    return use,x[:,use],t[:,use]

class Estimates:
    def __init__(self,f,Kmat,df=5):
        self.f=f
        use,x,t=word_data(f,df)
        self.use,self.X,self.T=use,x,t
        self.Y=(f.pool@x).toarray()
        self.mean=self.Y.mean(0)
        self.Y-=self.mean
        self.Kmat=Kmat
        self.sh=(f.nv,len(use))
        self.val={}
        self.std=self.Y.std(axis=0).clip(1e-5)
    def add(self,key,v):
        if v.ndim==1:v=v[None,:]
        self.val[key]=v.astype('f',copy=False)
    def packed(self,sel=None):
        v=self.val
        if sel is not None:return np.column_stack([np.broadcast_to(x,self.sh)[sel] for x in v.values()])
        return np.array([np.broadcast_to(x,self.sh) for x in v.values()],dtype='f').reshape(len(v),-1).T
    def basic(self):
        self.add('freq',self.mean)
        self.add('repeat',self.std**2/self.mean.clip(1e-5))
        self.add('single',((self.Y+self.mean)>.35).sum(0)/(self.mean*len(self.Y)+.1))
    def match(self,p,c,sd=None):
        cent=p-p.mean(0)
        self.add(c+'z',cent/p.std(axis=0).clip(1e-9))
        self.add(c+'pred',p/self.std)
        if sd is not None:
            self.add(c+'conf',p/(sd*self.std.clip(1e-5)+1e-6))
    def krr(self,f,K,r,name='',nbor=False):
        W,B=f.weights(K,r)
        Y=self.Y
        p=W@Y
        self.match(p,name,norm(W))
        self.add(name+'sn',p.std(0)/self.std)
        # LOO visual quality
        yhat=Y-(B@Y)/B.diagonal()[:,None]
        self.add(name+'r',(Y*yhat).mean(0)/(self.std*yhat.std(0)+1e-9))
        if nbor:
            self.add('resp',p/self.mean.clip(1.e-5))
            self.add('max',p.max(axis=0)/self.std)
            self.add('h',norm(W))
            G=K[np.ix_(f.val,f.tr)]
            self.add('best',np.max(G,axis=1,keepdims=True))
            self.add('diag',K.diagonal()[f.val,None])
            # Local retrieval. Average over visually-close positives and the strongest exemplar.
            A=G/(np.maximum(G.std(axis=1,keepdims=True),1e-4))
            self.match((np.exp(A.clip(-6,7.)*1.25))@Y,name+'nn')
            v=np.zeros_like(p);q=np.zeros_like(p)
            for i in range(Y.shape[1]):
                idx=np.where(Y[:,i]+self.mean[i]>.1)[0]
                if len(idx):
                    v[:,i]=A[:,idx].max(axis=1)
                    q[:,i]=W[:,idx].max(axis=1)
            self.add('near',v);self.add('near2',q)
        return W,B
    def semantic(self,W,B):
        # borrow strengths via a predictability-weighted semantic metric
        m=self.mean
        w=np.log(1./m.clip(1e-5))**1.1
        Y=self.Y*w
        r=3.5*np.sum(w*w*m)*len(Y)/6000
        C=la.cholesky(add_diag(Y.T@Y,r),lower=True,check_finite=False)
        U=la.solve_triangular(C,Y.T,lower=True,check_finite=False).T
        H=U.T@(U-B@U)
        pred=W@U
        self.match(la.solve_triangular(C.T,pred.T,check_finite=False).T,'direct')
        pred=pred@H
        self.match(pred@C.T/w,'smooth')
        self.match(la.solve_triangular(C.T,pred.T,check_finite=False).T,'metric')
        self.match((pred@H)@C.T/w,'smooth2')
        self.add('relev',H.diagonal())
        # visual KRR followed by co-caption prediction
        x=self.X
        xtx=(x.T@x).toarray()
        observed=self.Y+self.mean
        L=(observed.T@observed)*25-xtx
        P=la.solve(add_diag(xtx,25.),L*.25,assume_a='pos',check_finite=False)
        self.match((W@self.Y)@P,'cross')
def samples(f,T,neg,rng):
    assert not f.final
    i,w=T.nonzero()
    # positive captions paired to their image versus independent product noise
    y=np.arange(len(w)*(neg+1))<len(w)
    return (np.r_[f.labels[i],rng.integers(len(f.val),size=len(w)*neg)],np.tile(w,neg+1)),y
