"""Affinity between the gallery captions, learnt from co-caption counts."""
from folds import *

def soft_agree(a,temp=13.):
    # popularity adjustments and normalization to the pool of alternatives
    s=a*temp
    np.fill_diagonal(s,-1.e2)
    q=lme(s,0)
    return s-.43*(q+q.T)

def lexical(f,exp=.6,min_df=1,**kw):
    x=word_vectors(exp=exp,min_df=min_df,**kw)[f.cv]
    return (x@x.T).toarray()

def coreg(f,exp=.54,min_df=7,reg=2.):
    # direct ridge estimate of second caption given first
    x,t=f.select(word_vectors(exp=exp,min_df=min_df))
    y=f.pool@x
    S=(x.T@x).toarray();J=(y.T@y).toarray()*25;J-=S
    R=la.solve(add_diag(S,reg),J*.25,assume_a='pos',check_finite=False)
    Q=unit(t@R)
    u=(t@Q.T)
    return u,Q@Q.T


def selfmask(a):
    np.fill_diagonal(a,-1.e5);return a

def candidates(A,n):
    m=len(A)
    sel=np.argpartition(-A,n,axis=1)[:,:n].astype(np.int32)
    a=np.repeat(np.arange(m,dtype=np.int32),n);b=sel.ravel()
    k=np.unique(np.minimum(a,b)*m+np.maximum(a,b))
    return k//m,k%m

def pair_features(f,z=None,n=64):
    if z is None:z=f.load('az')
    # candidate set; keep unordered pairs (union nearest)
    b=lexical(f)
    u,p=coreg(f)
    A=.82*b+.43*p+.35*(u+u.T)
    s=soft_agree(A)
    i,j=candidates(s,n)
    out={}
    def add(key,h):
        out[key]=h
    def sym(key,a,b):
        add(key,(a+b)*.5);add(key+'-diff',np.abs(a-b))
    def either(key,a):
        sym(key,a[i],a[j])
    def base(key,G):add(key,G[i,j])
    def sparse_stats(key,G):
        base(key,G)
        either(key+'-mu',G.mean(0))
        either(key+'-std',G.std(0))
        selfmask(G)
        k=5
        T=-np.partition(-G,k,axis=1)[:,:k];T.sort(axis=1)
        either(key+'-max',T[:,-1]);either(key+'-5',T[:,0]);either(key+'-mg',T[:,-1]-T[:,-2])
        # per-side affiliation, softmax relative to alternatives
        q=lme(G,0).ravel()
        either(key+'-q',q)
        v=G[i,j]
        sym(key+'-rank',(T[i]>=v[:,None]).sum(1),(T[j]>=v[:,None]).sum(1))
        sym(key+'-dmax',T[i,-1]-v,T[j,-1]-v)
        sym(key+'-lik',v-q[i],v-q[j])
    sparse_stats('base',A*13.)
    np.fill_diagonal(s,0.)
    sparse_stats('adjust',s)
    # affinity of the neighbor distributions
    s=np.exp(.77*s);norms=norm(s).ravel();s/=np.maximum(norms[:,None],1e-7)
    base('2hop',s@s.T)
    either('2-norm',norms)
    base('lex',b);sym('cr',u[i,j],u[j,i]);base('cr2',p)
    either('self',u.diagonal())
    del A,b,p,u,s
    base('rare',lexical(f,exp=1.6))
    base('char',lexical(f,exp=.8,ngram='c3',stem=False))
    base('bi',lexical(f,exp=.6,ngram=2))
    # popularity in the visual predictions and compatibility of distributions
    for name,x in [('vis',z),('peak',np.exp(.55*fix(z,1.85,twice=True)))]:
        a=unit(x.T)
        base(name,a@a.T)
        either(name+'-norm',norm(x,axis=0).ravel())
        either(name+'-top',x.max(0))
    return i,j,out


def generate(only=None,n=64):
    for f in splits(only):
        i,j,d=pair_features(f,n=n)
        log('co-caption features',f.index,len(i),len(d))
        f.save('capfe',np.column_stack(list(d.values())).astype('f'))
        f.save('capij',np.array([i,j],np.int32))



from sklearn.ensemble import ExtraTreesClassifier

def cap_data(f,fields=('capfe',)):
    i,j=f.load('capij')
    X=np.concatenate([f.load(name) for name in fields],axis=1)
    y=None if f.final else (f.labels[i]==f.labels[j])
    return X,y

def cap_fit(folds,fields=('capfe',),ntrees=112,minleaf=12,frac=.3,nft=12,seed=2032):
    rnd=np.random.default_rng(seed)
    data=[]
    for f in folds:
        x,y=cap_data(f,fields)
        sel=y|(rnd.random(len(y))<frac)
        data.append((x[sel],y[sel]))
    X,y=[np.concatenate(a) for a in zip(*data)]
    log('training affinity',X.shape,round(y.mean(),4))
    model=ExtraTreesClassifier(n_estimators=ntrees,min_samples_leaf=minleaf,n_jobs=4,max_features=nft,criterion='gini',random_state=seed)
    model.fit(X,y)
    return model,frac

def predict_affinity(f,model,frac,fields=('capfe',)):
    X,_=cap_data(f,fields)
    p=model.predict_proba(X)[:,1].astype('f')
    p=p*frac/(p*frac+1-p)
    i,j=f.load('capij')
    P=np.zeros((len(f.cv),len(f.cv)),'f');P[i,j]=P[j,i]=p
    return P
