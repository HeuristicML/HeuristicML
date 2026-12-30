"""Additional image kernels, unsupervised projections and local evidence."""
from word import *
from combine import *
from threadpoolctl import threadpool_limits


def subkernel(name,w=.35):
    return kernel({name+'0':1.-w,name+'1':w})

def images():
    shape=subkernel('max')*.56+subkernel('hog')*.44
    chrom=subkernel('lab')*.5+subkernel('tex')*.5
    opp=subkernel('opp')
    colors=kernel({'palH':.32,'palC':.25,'palL':.28,'color':.15})
    G=.352*shape+.294*chrom+.266*opp+.088*colors
    return [G,shape,chrom,opp,colors]

def poly(G,a):return G+a*G*G

def pack_cca(f,cca,cache_tag='az',p=1.8):
    a,b=cca.project(p)
    z=unit(a)@unit(b).T
    f.save(cache_tag,stand(z))
    f.save(cache_tag+'i',norm(a).ravel())
    f.save(cache_tag+'t',norm(b).ravel())
    for r in [.7,3.2]:f.save(cache_tag+str(int(r*10)),stand(cca.score(r)))


def positive_bias(Y,W,B):
    # Per-term ridge with extra weight on positive examples; low rank update.
    correction=np.zeros((len(W),Y.shape[1]),'f')
    rr=B@Y
    with threadpool_limits(1):
        for w in range(Y.shape[1]):
            ids=np.flatnonzero(Y[:,w]>.08)
            if 0<len(ids)<1200:
                h=-B[np.ix_(ids,ids)]
                a=la.solve(add_diag(h,1.0769),rr[ids,w],assume_a='pos',check_finite=False)
                correction[:,w]=W[:,ids]@a
    return W@Y+correction

class Advanced(Estimates):
    def second(self,W,B):
        y=self.Y+self.mean
        ys=np.sqrt(y);ys-=ys.mean(0)
        self.match(W@ys,'root')
        # emphasize visual neighbors that describe the concept best
        self.match(positive_bias(self.Y,W,B),'strong')
        # smooth retrieval weights
        q=W/(W.std(axis=1,keepdims=True).clip(1e-8))
        v=np.exp(.85*q.clip(-5,7));self.match((v@self.Y),'soft')
    def extra(self):
        f=self.f;K=self.Kmat[0]
        self.basic()
        W,B=self.krr(f,K,2.,'',True)
        self.semantic(W,B)
        self.second(W,B)
        X=word_vectors(min_df=10,exp=1.1,do_norm=False)
        Q=DualCCA(f,X,3.5).solve(W,B)
        pack_cca(f,Q)
        f.save('aw',W)
        W2,B2=self.krr(f,f.K2,3.,'p')
        self.match(positive_bias(self.Y,W2,B2),'pstrong')
        Q.solve(W2,B2*1.62)
        pack_cca(f,Q,'bz',p=1.55)
        for t,(G,r) in enumerate(zip(self.Kmat,[12.,3.8,3.8,2.8,4.])):
            self.krr(f,G,r,chr(ord('a')+t))
        return self

def generate_adv(Kmat,df=5,only=None,keep='all',neg=4):
    K2=poly(Kmat[0],2.8)
    invfull={}
    for k,r in zip([Kmat[0],K2]+Kmat,[2.,3.,12.,3.8,3.8,2.8,4.]):
        invfull[(id(k),r)]=inverse(add_diag(k[:n_train,:n_train].copy(),r))
    for f in splits(only):
        f.inverses=invfull
        f.K2=K2
        log('estimates start',f.index)
        a=Advanced(f,Kmat,df).extra()
        if not f.final:
            sel,y=samples(f,a.T,neg,np.random.default_rng(1058+f.index))
            f.save('ay',y);f.save('ax',a.packed(sel))
        if f.final or keep=='all':
            f.save('allx',a.packed())
        log('estimates',f.tag,len(a.val))
    return list(a.val.keys())


def train_calibrator(folds,ntrees=96,leaf=64,nft=12,frac=.5,seed=4513):
    rng=np.random.default_rng(seed)
    XY=[]
    for f in folds:
        X=f.load('ax');y=f.load('ay')
        sel=rng.random(len(y))<frac
        XY.append((X[sel],y[sel]))
    X,y=[np.concatenate(v) for v in zip(*XY)];del XY
    log('word fit',X.shape)
    model=ExtraTreesClassifier(n_estimators=ntrees,min_samples_leaf=leaf,max_features=nft,n_jobs=4,criterion='gini',random_state=seed)
    model.fit(X,y)
    return model,np.float32(y.mean())

def predict_adv(f,model,p0,df=5):
    use,x,t=word_data(f,df)
    v=f.load('allx')
    p=model.predict_proba(v)[:,1].reshape((f.nv,len(use))).astype('f')
    p=np.clip(p,.0003,.999)
    return np.log(p/(1.-p)*((1.-p0)/p0))

def oof_calibrate(tag='adv_ll',groups=2,**kw):
    folds=list(splits());target=folds.pop()
    parts=[]
    for k in range(groups):
        take=lambda f:f.index%groups==k
        train=[f for f in folds if not take(f)] if groups>1 else folds
        model,prior=train_calibrator(train,seed=9451+k,**kw)
        log('forest ready',k)
        if groups>1:
            for f in folds:
                if take(f):
                    f.save(tag,predict_adv(f,model,prior))
                    log('word inference',f.index)
        parts.append(predict_adv(target,model,prior))
        del model
    target.save(tag,np.mean(parts,axis=0))
    log('calibrated')
