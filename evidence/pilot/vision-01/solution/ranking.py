"""Bidirectional retrieval backend. No development-specific supervision.
The target pool is used both for scoring and transductive reranking.
"""
import os,sys,re,json,functools,time
import numpy as np
from scipy import linalg as la, sparse as sp
import threadpoolctl
from visual import datasets, matrix,unit,status

@functools.lru_cache(None)
def texts():
    allfiles=datasets(); captions=[];idx=[];n=0
    for f in allfiles:
        caps=json.load(open(f+'/captions.json'));captions.extend(caps)
        if f!=allfiles[-1]:
            idx.extend(n+np.array(json.load(open(f+'/../owners.json'))));n+=len(caps)//5
    return captions,np.array(idx)

@functools.lru_cache(None)
def toks():
    from nltk.stem.snowball import EnglishStemmer
    capt,idx=texts();w=[[x for x in re.findall('[a-z]+',c.lower())] for c in capt];
    stem=EnglishStemmer().stem
    smap={x:stem(x) for x in sorted(set(y for sent in w for y in sent))}
    return w,[[smap[y] for y in sent] for sent in w]

def center(G):
    z=G.mean(0,keepdims=True);return G-z-z.T+float(z.mean())
def diag_norm(G):
    a=1/np.sqrt(G.diagonal().clip(1.e-6))
    return (G*a[None])*a[:,None]
def hats(G,a=1):
    n=len(G)-1000
    K=G[:n,:n].copy();K.flat[::n+1]+=a
    J=la.cho_factor(K,overwrite_a=True)
    test=la.cho_solve(J,G[n:,:n].T).T
    H=-a*la.cho_solve(J,np.eye(n,dtype='f')); H.flat[::n+1]+=1
    return H,test

def sink(S,tau=1.,n=5):
    S=S.astype('f')*tau
    S-=S.max(0)
    for _ in range(n):
        S-=np.log(np.exp(S).mean(1,keepdims=True).clip(1e-25))
        S-=np.log(np.exp(S).mean(0,keepdims=True).clip(1e-25))
    return S

from sklearn.feature_extraction.text import CountVectorizer

def design(t0,t1,what):
    # different representations of the caption
    if what=='w':return t0
    if what=='s':return t1
    if what=='p':return [[x for j,x in enumerate(s) if j<=3] for s in t1]
    if what=='b':return [list(zip(s,s[1:])) for s in t1]
    if what=='k':return [[tuple(sorted([x,y])) for i,x in enumerate(s) for y in s[i+1:] if x!=y] for s in t1]
    if what=='c':return [[z for w in s for z in gramlets(w)] for s in t0]
    if what=='g':return [[x for x in w if x not in l] for w,l in zip(t0,t1)]
    raise NotImplementedError(what)
def gramlets(w):
    h='_'+w+'_';return [h[i:i+3] for i in range(len(w))]

def features(cfg=(('s',7,1.),),p=.65,r=0.,norm=.85,count=False):
    t0,t1=toks();n=len(texts()[1]);m=n//5
    C=sp.csr_matrix((np.ones(n,'f'),(texts()[1],np.arange(n))),shape=(m,n+5000))
    mats=[]
    for what,cut,w in cfg:
        seq=design(t0,t1,what)
        x=CountVectorizer(analyzer=lambda v:v,binary=not count,dtype=np.float32).fit_transform(seq)
        if count:x.data=np.minimum(x.data,3)**.65
        fr=matrix(x[:n].sum(0)).ravel();use=fr>=cut
        x=x[:,use].tocsr();f=fr[use]/n
        wt=w*(-np.log(f.clip(None,.96)))**p
        if r:
            z=(C@x).toarray()
            R=((z*(z-1)).mean(0)/20-f*f)/(f*np.maximum(.001,1-f))
            wt*=R.clip(.015)**r
        mats.append(x@sp.diags(wt))
    X=sp.hstack(mats,dtype=np.float32,format='csr')
    if norm:X=sp.diags(1/np.sqrt(matrix(X.power(2).sum(1)).ravel().clip(1e-6))**norm)@X
    X=X.tocsr();Y=(C@X).toarray()*.2;Z=X[n:].toarray();return Y,Z,X[:n]

def embed(H,E,Y,Z,X,b=3.5,eta=.55,nd=420,debi=0.,normalize=False,diag=0.):
    # X has a row per caption in the train set, Y summarizes the five captions per train image.
    n,d=Y.shape
    if normalize:Y=unit(Y)
    mean=Y.mean(0); Y=Y-mean;Z=Z-mean
    hy=H@Y
    T=Y.T@Y
    scale=T.trace()/len(Y)
    if eta:
        T*=(1-eta)
        T+=eta*((X.T@X).toarray()/5-len(Y)*np.outer(mean,mean))
    T.flat[::d+1]+=b*scale
    L=la.cholesky(T,overwrite_a=True,lower=True,check_finite=False)
    if debi:hy-=(H.diagonal()*debi)[:,None]*Y
    B=Y.T@hy
    B=la.solve_triangular(L,B,lower=True,overwrite_b=True)
    B=la.solve_triangular(L,B.T,lower=True,overwrite_b=True)
    ev,Q=la.eigh(B,subset_by_index=[max(0,d-nd),d-1],overwrite_a=True)
    W=la.solve_triangular(L.T,Q,lower=False)
    s=np.sqrt(ev.clip(1.e-5));P=(E@Y)@W;R=Z@W
    return P,R,s

def score(P,R,s,p=2.,q=None,nor=1.,minnorm=0.,minc=0.):
    if q is None:q=p
    a=P*(s**(p-1));b=R*(s**q)
    for x,r in [(a,minnorm),(b,minc)]:
        z=(x*x).sum(1,keepdims=True)
        if r:z=z*(1-r)+r*z.mean()
        x/=np.maximum(z,1e-12)**(.5*nor)
    return a@b.T

# a b t; vocab; idf norm count; directions; exponents
specs=[
 (.9,1.04,.67,[('s',4,1.),('b',25,.49),('c',51,.32)],.74,.23,True,810,2.12,3.55),
 (1.26,1.15,.64,[('s',4,1.),('b',21,.58),('g',9,.55),('p',11,.43)],.65,.33,True,690,1.82,3.45),
 (1.26,1.75,.88,[('s',5,1.),('k',88,.49),('c',52,.29)],.78,.51,False,640,1.85,2.53),
 (.9,1.5,.82,[('s',4,1.),('b',21,.44),('c',40,.27),('g',10,.45)],.72,.08,True,870,1.88,3.10),
 (.9,1.05,.57,[('s',5,1.),('c',25,.43),('p',12,.45),('g',11,.52)],.85,.45,False,780,2.1,3.9),
 (1.26,1.35,.73,[('s',4,1.),('c',50,.27),('b',22,.61),('p',10,.41)],.7,.15,True,830,1.85,3.),
]
def calculate(M,which):
    outs={}
    for aa in sorted(set(specs[i][0] for i in which)):
        H,E=hats(M,aa)
        for i in which:
            a,b,t,cfg,p,norm,count,d,r,q=specs[i]
            if aa!=a:continue
            x=features(cfg,p=p,norm=norm,count=count)
            P,Q,l=embed(H,E,*x,b=b,eta=t,nd=d)
            S=score(P,Q,l,r,q,minnorm=.08,minc=.115);outs[i]=S
            status('CCA',i,x[0].shape)
    return outs

from concurrent.futures import ThreadPoolExecutor
from sklearn.ensemble import ExtraTreesRegressor

def histfeat():
    h=np.load('hist.npy')
    hsv=h[:,:,:480].reshape(*h.shape[:2],24,4,5)
    v=np.linspace(0.,1.,5,dtype='f');s=np.linspace(0.,1.,4,dtype='f')[:,None]
    val=np.stack([np.sqrt(v*s),v*s,(v*s)**2,v**.25*s**3,v**4*s**.3,np.ones((4,5),'f')]).reshape(6,20)
    f=hsv.reshape(-1,20)@val.T
    f=f.reshape(len(h),8,24,-1)
    # cyclic soft color bands
    f0=f[:,:2]+.6*(np.roll(f[:,:2],1,2)+np.roll(f[:,:2],-1,2))+.2*(np.roll(f[:,:2],2,2)+np.roll(f[:,:2],-2,2))
    g=hsv.sum(2);u=hsv.sum(4);l=h[:,:,480:].reshape(*h.shape[:2],8,9,9)
    t=np.concatenate([a.reshape(len(h),-1) for a in (f,f0,g,u,l.sum(2),l.sum((3,4)),h)],1)
    return t

def norm(x):return unit((x-x.mean(0)).T).T

def get_tree(X,Y,num=65,nt=64):
    n,d=Y.shape
    A=norm(np.power(X[:n],.33))
    B=norm(Y);C=A.T@B
    corr=C.max(0)
    use=np.argsort(-(corr-.05*(Y.sum(0)<60)))[:num]
    def one(i):
        # feature screen
        idx=np.argsort(-np.abs(C[:,i]))[:256]
        x=matrix(X[:,idx])
        tree=ExtraTreesRegressor(n_estimators=nt,max_features=20,min_samples_leaf=7,random_state=int(i))
        tree.fit(x[:n],Y[:,i])
        return tree.predict(x[n:])
    with ThreadPoolExecutor(4) as tp:
        yh=matrix(np.stack(list(tp.map(one,use)),1))
    return use,yh,corr

import ctypes as ct
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import ExtraTreesClassifier
from scipy.special import expit

def lex(tokens):
    x=CountVectorizer(analyzer=lambda a:a,binary=True,dtype=np.float32).fit_transform(tokens)
    x=x[:,matrix(x.sum(0))[0]>=2].tocsr();x.sort_indices();return x

def cvtext(x,tr,te,owner):
    # Estimates on matched captions from other images (exclude the current retrieval set).
    t=x[tr]; z=x[te]; n=len(tr)
    g=sp.csr_matrix((np.ones(n,'f'),(owner[tr],np.arange(n))),shape=(owner.max()+1,n))
    freq=matrix(t.sum(0))[0]; p=(freq+.4)/(n+.8)
    m=freq>=7
    t=t[:,m].toarray(); z=z[:,m].toarray(); g=g@t
    c=t.T@t/n; r=(g.T@g/n-c)*.25-np.outer(p[m],p[m]);c-=np.outer(p[m],p[m]);z-=p[m]
    c.flat[::len(c)+1]+=18/n
    L=la.cholesky(c,lower=True,overwrite_a=True)
    r=la.solve_triangular(L,r,lower=True)
    r=la.solve_triangular(L,r.T,lower=True)
    ev,R=la.eigh(r,subset_by_index=(len(r)-300,len(r)-1),overwrite_a=True)
    Z=z@la.solve_triangular(L.T,R)
    U=unit(Z*(ev.clip(0.)**.72));V=unit(Z*(ev.clip(0.)**1.6))
    return U@U.T,V@V.T

def matchfeat(x,te,tr,owner,a,b):
    t=x[tr];z=x[te]; n=len(tr)
    g=sp.csr_matrix((np.ones(n,'f'),(owner[tr],np.arange(n))),shape=(owner.max()+1,n))@t
    freq=matrix(t.sum(0))[0]; p=(freq+.5)/(n+.5)
    r=(g.T@g-t.T@t).toarray()*.25
    # cross-caption word overlap probabilities, smoothed
    same=(r.diagonal()+2*p+.38)/(freq+2)
    ref=n*p[:,None]*p[None,:]
    lift=np.log((r+.16+.1*ref)/(.16+1.1*ref))
    k=np.diff(z.indptr).max(); xx=np.full((len(te),k),-1,'i')
    for i in range(len(te)):xx[i,:z.indptr[i+1]-z.indptr[i]]=z.indices[z.indptr[i]:z.indptr[i+1]]
    out=np.empty((len(a),40),'f');lift=matrix(lift)
    f=ct.CDLL('./pair.so').featurize; f.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
    f(len(a),k,len(p),*(v.ctypes.data for v in (xx,a,b,p,same,lift,out)))
    return out

def pfeatures(data,tr,te,owner):
    tx,raw=data
    def tf(x,pow=1.):
        z=x[te]@sp.diags(np.log(len(te)/matrix(x[te].sum(0))[0].clip(1))**pow)
        z=sp.diags(1/np.sqrt(matrix(z.power(2).sum(1))[:,0].clip(.000001)))@z
        return matrix((z@z.T).toarray())
    A=tf(tx);B=tf(raw);C,D=cvtext(tx,tr,te,owner);E,F=cvtext(raw,tr,te,owner)
    M=A+.32*B+1.05*C+.56*E+.38*D
    M.flat[::len(M)+1]=-1
    ranks=np.argpartition(-M,26,axis=1)[:,:26]
    mask=np.zeros(M.shape,bool);mask[np.arange(len(M))[:,None],ranks]=True
    a,b=np.where(np.triu(mask|mask.T,1));a=a.astype('i');b=b.astype('i')
    ret=[]
    def add(X,more=False):
        X.flat[::len(M)+1]=-1
        V=X[a,b];ret.append(V)
        # neighborhood support
        q=np.partition(-X,[0,2,6,30],axis=1)
        for j in ([0,2,6,30] if more else [0,6]):
            u=q[a,j];v=q[b,j]
            ret.extend([(u+v)*.5+V,np.abs(u-v)])
    for X in [M,A,B,C,D,E,F]:add(X,X is M)
    # common neighbors in the ensemble similarity and relative density
    w=matrix(np.clip(M/3.3,0,None)**6);w[w<.002]=0
    U=unit(w);ret.append((U@U.T)[a,b])
    ret.append(tf(tx,.5)[a,b]);ret.append(tf(tx,1.65)[a,b])
    ret=[np.stack(ret,1)]
    for x in data:ret.append(matchfeat(x,te,tr,owner,a,b))
    return matrix(np.concatenate(ret,1)),a,b

def fit_pairs(folds=5):
    data=[lex(x) for x in toks()[::-1]]
    y=texts()[1];n=len(y)//5
    fs=[];ys=[]
    ids=np.random.default_rng(125).permutation(n)//1000
    for f in range(folds):
        te=np.where(ids[y]==f)[0];tr=np.where(ids[y]!=f)[0]
        X,a,b=pfeatures(data,tr,te,y);fs.append(X);ys.append(y[te[a]]==y[te[b]])
        status('pair training',f,X.shape,ys[-1].mean())
    X,Y=np.concatenate(fs),np.concatenate(ys);del fs,ys
    clf=ExtraTreesClassifier(n_estimators=60,max_features=16,min_samples_leaf=15,n_jobs=4,random_state=32)
    clf.fit(X,Y);status('pair classifier')
    te=np.arange(len(y),len(y)+5000);X,a,b=pfeatures(data,np.arange(len(y)),te,y)
    v=clf.predict_proba(X)[:,1].astype('f')
    A=np.zeros((len(te),len(te)),'f');A[a,b]=v;A[b,a]=v
    status('pair predictions',A.sum(1).mean(),A.max())
    return A

# spatial spread conditional score
def transfer(D,B,q=1.6,off=.48,subtract=.48,temp=.0):
    W=B.clip(0)**q
    W[W<.0004]=0;W=sp.csr_matrix(W)
    t=matrix(W.sum(1)).ravel()
    if not temp:
        return ((W@D.T).T-subtract*t*D)/(off+t)
    ratio=(W@np.exp(D.T*temp)).T*np.exp(-subtract*temp*D)
    return np.log((off+ratio)/(off+t))/temp

# Greedy diversity correction.  For each prospective new result estimate
# its redundancy with the results already picked in this row.
def diversify(R,B,f=1.,power=1.,summed=True,cap=16,ratio=0.):
    rows=np.arange(len(R));x=rows[:,None]
    idx=np.argpartition(-R,90,axis=1)[:,:90];x0=R[x,idx];y=x0.copy()
    used=np.zeros(y.shape,'bool');pen=np.zeros_like(y)
    for k in range(cap):
        p=np.argmax(np.where(used,-1.e6,y),axis=1)
        old=idx[rows,p];used[rows,p]=True
        prob=np.maximum(B[old[:,None],idx],0.)**power
        if ratio:prob*=np.exp(np.clip((x0[rows,p,None]-x0)*ratio,-2,2))
        loss=np.log(1-np.minimum(prob,.99))
        if summed:pen+=loss
        else:np.minimum(pen,loss,out=pen)
        y=np.where(used,y,x0+f*pen)
    ret=R.copy();ret[x,idx]=y;return ret

def merge(T,R,scale=1.):
    T=np.ascontiguousarray(T.T,np.float32);R=np.ascontiguousarray(R,np.float32);Z=np.empty_like(R)
    func=ct.CDLL('./pair.so').rankmerge
    func.argtypes=[ct.c_int]*2+[ct.c_void_p]*3+[ct.c_float]
    losses=func(*R.shape,R.ctypes.data,T.ctypes.data,Z.ctypes.data,scale)
    if losses<0:return R
    return Z

def image_gram():
    # All kernels are centered and normalized before averaging.
    # The extra mixed view is optional on slower machines.
    ks={'gsi':11, 'cti':18, 'hgi':19, 'opi':16, 'jhi':21, 'csi':6,
        'lab':4.5,'hsv':4.5,'mxi':14}
    K=0.;total=0.
    for key,w in ks.items():
        if not os.path.isfile(key+'.npy'):continue
        G=np.load(key+'.npy')
        K+=w*diag_norm(center(G));total+=w
        del G
    return K/total

def color_adjust():
    # Separate word predictors for terms with strong color associations;
    # word selection and feature selection both based on training correlations.
    Y,Z,_=features([('s',60,1.)],p=0,norm=0)
    use,p,_=get_tree(histfeat(),Y,num=16,nt=80)
    return np.log(.075+p/Y[:,use].mean(0).clip(1e-6))@Z[:,use].T

def post(X,adjust,B):
    # The matching has uniform marginals. Use log-domain balancing to suppress
    # hubs both before and after exchanging evidence along the caption graph.
    D=sink(20*X+.35*adjust,1.,11)
    message=transfer(D,B,q=1.63,off=.37,subtract=.47,temp=.81)
    T=sink(D+message,1.,8)
    R=sink(D+.55*message,1.17,8)/1.17
    # Slight preference in row retrieval for detailed descriptions.
    length=np.array([len(x) for x in toks()[0][-5000:]],'f')
    R=R+.12*((length-length.mean())/length.std().clip(.2)).clip(-2,2)
    R=diversify(R,B,1.10,.95,True)
    return merge(T,R)

def main():
    start=float(os.environ.get('PIPE_START',time.time()))
    left=lambda:3600-(time.time()-start)
    threadpoolctl.threadpool_limits(limits=4,user_api='blas')
    K=image_gram();status('combined visual gram',K.shape,K.std())
    # Allow dropping less important views in case of a slow run.
    if left()>780: use=[0,1,2,3,4,5]
    elif left()>560: use=[0,1,3,5]
    elif left()>370: use=[0,1]
    else: use=[0]
    weights=[4,2,1,3,1,2]
    models=calculate(K,use); del K
    X=sum(models[i]*weights[i] for i in use)/sum(weights[i] for i in use)
    del models
    # The base retrieval scores are also a fallback for a runtime overrun.
    def write(scores):
        assert scores.shape==(1000,5000) and np.all(np.isfinite(scores))
        np.save('/output/scores.npy',scores)
    write(sink(X,22.,9))
    if left()<155:return
    adjustment=color_adjust();status('color score')
    nfold=5 if left()>410 else (3 if left()>275 else 1)
    B=fit_pairs(nfold)
    write(post(X,adjustment,B));status('finished')

if __name__=='__main__':main()
