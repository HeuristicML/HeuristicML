import det; from det import *
import pickle, scipy.linalg as sla
T0=time.time()
def log(*a): print('[%.0f]'%(time.time()-T0),*a,flush=True)
class Data:
    def __init__(s,dirs,img_sub='input',ann=True):
        s.items=[]
        for d in dirs:
            for i in ids(f'{d}/{img_sub}' if img_sub else d): s.items.append((f'{d}/{img_sub}/{i}.jpg' if img_sub else f'{d}/{i}.jpg',f'{d}/Annotations/{i}.xml' if ann else None,i))
        s.n=len(s.items); s.ann=[load_ann(os.path.dirname(a),i) for _,a,i in s.items] if ann else None
    def img(s,k): return cv2.imread(s.items[k][0])
def get_props(data,cache=None):
    if cache and os.path.exists(cache): return pickle.load(open(cache,'rb'))
    r=pmap(lambda k:proposals(data.img(k)),data.n)
    if cache: pickle.dump(r,open(cache,'wb'),4)
    return r
def ovl(b,ann):
    """per class max IoU with regular objects, max IoU with difficult of the class"""
    r=np.zeros((len(b),20),np.float32); d=np.zeros((len(b),20),np.float32)
    if len(ann):
        m=iou(b,ann[:,2:])
        for j,a in enumerate(ann):
            t=d if a[1] else r; c=int(a[0]); t[:,c]=np.maximum(t[:,c],m[:,j])
    return r,d
class Pool:
    """training windows: int8 normalised statistics + overlaps"""
    def __init__(s,M,o,tw,cap):
        s.M,s.o,s.tw=M,o,np.asarray(tw,np.float32); s.D=M.dim(o); buf=np.empty(cap*s.D+64,np.int8); a=(-buf.ctypes.data)%64; s.X=buf[a:a+cap*s.D].reshape(cap,s.D); s.sc=np.empty(cap,np.float32); s.n=0; s.im=np.empty(cap,int); s.ov=np.empty((cap,20),np.float32); s.dv=np.empty((cap,20),np.float32); s.box=np.empty((cap,4),np.float32); s.kind=np.empty(cap,int); s.lock=threading.Lock(); s.cap=cap
    def put(s,i,X,sc): s.X[i]=X[0]; s.sc[i]=sc[0]
    def add(s,X,sc,im,box,ov,dv,kind):
        with s.lock: a=s.n; b=min(s.cap,a+len(X)); s.n=b
        m=b-a; s.X[a:b]=X[:m]; s.sc[a:b]=sc[:m]; s.im[a:b]=im; s.box[a:b]=box[:m]; s.ov[a:b]=ov[:m]; s.dv[a:b]=dv[:m]; s.kind[a:b]=kind
    def gram(s,K,old=0,T=192):
        """extends K[:old,:old] to K[:n,:n]"""
        n=s.n; jobs=[(a,b) for a in range(old,n,T) for b in range(0,min(n,a+T),T)]
        def f(j):
            a,b=j; a1=min(n,a+T); b1=min(a1,b+T); k=K[a:a1,b:b1]; det.ft.dot_tile(ptr(s.X[a:a1],C.c_int8),ptr(s.sc[a:a1],C.c_float),ptr(s.X[b:b1],C.c_int8),ptr(s.sc[b:b1],C.c_float),C.c_size_t(s.D),a1-a,b1-b,ptr(k,C.c_float),C.c_size_t(K.strides[0]//4))
            K[b:b1,a:a1]=k.T
        pmap(f,jobs)
    def weights(s,al,bs=16384):
        """primal weights D x m from dual coefficients al (n x m)"""
        n=al.shape[0]; W=np.empty((s.D,al.shape[1]),np.float32); al=al.astype(np.float32); st=512
        for d in range(0,s.D,bs):
            e=min(s.D,d+bs); out=np.empty((n,e-d),np.float32); pmap(lambda p:det.ft.expand(ptr(s.X[p:],C.c_int8),ptr(s.sc[p:],C.c_float),min(n,p+st)-p,C.c_size_t(s.D),C.c_size_t(d),C.c_size_t(e),ptr(out[p:],C.c_float)),range(0,n,st)); W[d:e]=out.T@al
        return W
def chol_solve_inplace(K,lam,Y):
    """solves (K+lam I)a=Y; the factor overwrites one triangle of K, which is then restored from the other"""
    n=len(K); d=K.diagonal().copy(); r=np.arange(n)
    for t in range(4):
        K[r,r]=d+lam*(1+t)
        c,info=sla.lapack.spotrf(K.T,lower=1,overwrite_a=1,clean=0); ok=info==0
        if ok: a,info=sla.lapack.spotrs(c,np.asfortranarray(Y.astype(np.float32)),lower=1)
        def f(p,B=1024):
            q=min(n,p+B); K[p:q,q:]=K[q:,p:q].T; k=K[p:q,p:q]; u=np.triu_indices(q-p,1); k[u]=k.T[u]
        assert np.shares_memory(c,K); pmap(f,range(0,n,1024)); K[r,r]=d
        if ok: return a
    raise RuntimeError('factorisation failed')
def active_ridge(K,y,c,iters=8,tol=2,bias=1.0):
    """weighted ridge on the set of margin violators; the set is re-selected and the linear system re-solved exactly"""
    n=len(y); A=np.arange(n); a=np.zeros(n,np.float32); prev=None
    for it in range(iters):
        G=K[np.ix_(A,A)]+bias; G[np.arange(len(A)),np.arange(len(A))]+=1/c[A]
        L=sla.cho_factor(G,lower=True,overwrite_a=True,check_finite=False); b=sla.cho_solve(L,y[A],check_finite=False)
        a[:]=0; a[A]=b; f=K[:,A]@b+bias*b.sum(); new=np.nonzero(y*f<1)[0]
        ch=len(np.setxor1d(new,A,assume_unique=True)); A=new
        if ch<=tol: break
    return a,bias*a.sum(),f,it+1
def evaluate(scores,boxes,anns,off=0,thr=.3,top=60,clip=None,classes=range(20)):
    """scores: list of n x C arrays"""
    def f(c):
        d=[]
        for i,(s,b) in enumerate(zip(scores,boxes)):
            v=s[:,off+c]; o=np.argsort(-v)[:400]; k=o[nms(b[o],v[o],thr,top)]; d.append((i,v[k],b[k]))
        return ap11(d,anns,c)
    r=[f(c) for c in classes]; return np.array([x[0] for x in r]),np.array([x[1] for x in r])
def show(name,ap): log('%-34s mAP %.2f |'%(name,ap[0].mean()),' '.join('%s %.0f'%(c[:4],a) for c,a in zip(CLS,ap[0])))
