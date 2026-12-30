"""Predict the overlap of two potential successes for an image."""
from discriminant import *
from conflict import rc_top,reconcile
import caption
from sklearn.ensemble import ExtraTreesClassifier

class Conditional:
    def __init__(self,f):
        self.extra=[]
        for key in ['overlap_chain','overlap_bags']:
            if (cache/(key+f.tag+'.npy')).exists():
                self.extra.append(f.load(key))
        self.P=P=f.load('prior')
        self.GG=P@P
        self.mx=P.max(0);self.n=norm(P,axis=0).ravel();self.q=P.sum(0)
        A=f.load('az');w=term_scores(f,f.load('adv_ll'))
        z=stand(.38*A+.62*stand(w/w.std(0).clip(.1)**.2))
        base=f.load('pairbase')
        self.R=caption.lexical(f,exp=.57)
        u,a=caption.coreg(f)
        self.T=.7*self.R+.5*a+.35*(u+u.T)
        del u,a
        self.M=caption.soft_agree(self.T)
        self.Z=z
        self.S=fix1(z)
        self.B=base
        self.sim=[]
        for s in (z,self.S,base):
            sd=s.std(0);p=s.max(0)
            h=unit(s,axis=0);G=h.T@h
            v=np.exp(.6*s);w=v.T@v/np.float32(len(s))
            self.sim.append((s,G,sd,p,np.log(w.clip(1.e-8))))
    def gen(self,i,j,k):
        # probability for k given caption j is a true match at image i
        raw=[self.P[j,k],self.GG[j,k],self.R[j,k],self.T[j,k],self.M[j,k]]
        raw.extend([a[c] for a in (self.mx,self.q,self.n) for c in (j,k)])
        for s,G,sd,m,L in self.sim:
            a=s[i,j];b=s[i,k]
            c=G[j,k]
            raw.extend([a,b,c,a-b,m[j]-a,m[k]-b,L[j,k],.6*(a+b)-L[j,k]])
            raw.extend([b/sd[k].clip(.01)-a/sd[j].clip(.01)*c])
        raw.extend([self.B[i,u]-self.S[i,u] for u in (j,k)])
        for probs in self.extra:
            raw.append(probs[j,k].astype('f'))
        return np.column_stack(raw)

def pairs(f,nr=11,seed=234):
    model=Conditional(f)
    rng=np.random.default_rng(seed+f.index)
    def sample(s,n=28):
        k=rc_top(s,n)[f.labels]
        q=rng.integers(n,size=(len(f.cv),4))
        return k[np.arange(len(k))[:,None],q]
    k=np.column_stack([rc_top(model.B,6)[f.labels,:6],sample(model.B),sample(model.S)])
    j=np.broadcast_to(np.arange(len(k))[:,None],k.shape)
    mask=k!=j;j=j[mask];k=k[mask]
    i=f.labels[j]
    return model.gen(i,j,k),f.labels[k]==i

def train_model(folds=None,ntrees=72,minleaf=22):
    if folds is None:folds=list(splits())[:-1]
    X,y=[np.concatenate(v) for v in zip(*(pairs(f) for f in folds))]
    log('train overlap',X.shape,y.mean())
    return ExtraTreesClassifier(n_estimators=ntrees,max_features=10,min_samples_leaf=minleaf,random_state=45619,n_jobs=4).fit(X,y)

def predict_cover(model,f,ids):
    d=Conditional(f);log('target')
    n=len(ids);L=ids.shape[1]
    i=np.arange(n)[:,None,None];j=ids[:,:,None];k=ids[:,None,:]
    x=d.gen(*[a.ravel() for a in np.broadcast_arrays(i,j,k)])
    return model.predict_proba(x)[:,1].reshape((n,L,L)).astype('f')


def cover2(ids,s,Q,fac=1.35,acc=.18,sy=.38,cap=.96,bias=.12,cost=None,other=None):
    n,m=ids.shape;i=np.arange(n)
    score=s[i[:,None],ids]
    if other is None:other=score
    P=Q
    if sy:
        a=score[:,None,:]-score[:,:,None]
        P=Q*(1.-sy)+sy*np.minimum(cap,Q.transpose(0,2,1)*np.exp(a))
    x=np.log(1.-P.clip(0.,cap))
    z=np.zeros_like(score);sel=np.zeros_like(score,bool)
    if cost is None:cost=1.
    out=[]
    for t in range(10):
        q=other+np.log(np.exp(z*fac)+bias*cost);q[sel]=-np.inf
        a=q.argmax(1)
        out.append(ids[i,a])
        inc=x[i,:,a]
        z=np.minimum(z,inc)+acc*np.maximum(z,inc)
        sel[i,a]=True
    return np.stack(out,axis=1)
