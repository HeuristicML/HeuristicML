"""Reflection-invariant polynomial kernel on multiresolution HOG and appearance."""
from common import *
from learn import examples,solve,NF
from threadpoolctl import threadpool_limits
gethog=libfun('shape','gethog')
fast=libfun('shape','fastdot')()
if fast:pack=libfun('shape','pack');gram=libfun('shape','gram')

def describe(m,p,bgr=None):
    if bgr is None:bgr=m.read()
    e=cv2.imread('emap/'+m.key+'.png',cv2.IMREAD_GRAYSCALE)
    lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB)
    ims=[np.dstack((lab,e))]
    while max(ims[-1].shape[:2])>74:
        ims.append(cv2.resize(ims[-1],None,fx=.68,fy=.68,interpolation=cv2.INTER_AREA))
    sizes=np.array([a.shape[:2] for a in ims],'i');ad=np.array([a.ctypes.data for a in ims],'uint64')
    out=np.empty((len(p),3072),'f');gethog(m.w,m.h,len(ims),sizes,ad,len(p),np.ascontiguousarray(p[:,:4],'f'),out)
    return out

def center(X):
    mu=X.mean(0,dtype='d').astype('f');mu[1536:]=0
    return mu

def quant(X,mu):
    z=X-mu
    z*=1190./np.sqrt((z*z).sum(1,keepdims=True)+.5)
    return np.clip(np.rint(z),-127,127).astype('int8')

def packtrain(A):
    if not fast:return A.astype('f')/1190.,None
    m=(len(A)+47)//48*48
    W=np.zeros((m,3072),'b');bias=np.zeros((m*2,),'i')
    pack(A,len(A),bias,W)
    return W,bias

def kernel(A,W,bias):
    if not fast:
        B=A.astype('f')/1190.
        x=B[:,:1536]@W[:,:1536].T;v=B[:,1536:]@W[:,1536:].T
        return .36*x+.51*(x*x+v*v)+.13*x*(x*x+3*v*v)
    n=(len(A)+7)//8*8
    if n>len(A):A=np.pad(A,((0,n-len(A)),(0,0)))
    out=np.empty((n,len(W)),'f');gram(n,len(W),A,W,bias,out)
    return out

def samples(tr,pp):
    rng=np.random.default_rng(1650)
    boxes=[];targets=[];weights=[];fold=[]
    for j,(m,p) in enumerate(zip(tr,pp)):
        gt=m.gt
        keep=(area(gt)>=110)&((gt[:,5]==0)|((area(gt)>850)&(rng.random(len(gt))<.46)))
        # exemplar windows, challenging negatives and some slightly misaligned examples
        mx=iou(p,gt).max(1);neg=np.where(mx<.495)[0]
        w=(.04+p[neg,5])**.91*(1+mx[neg])
        ix=rng.choice(neg,min(len(neg),2),replace=False,p=w/w.sum()) if len(neg) else []
        pos=np.where(mx>.615)[0]
        if len(pos) and rng.random()<.6:ix=np.r_[np.array(ix,dtype=int),rng.choice(pos)]
        z=np.vstack([gt[keep,:4],p[ix,:4]])
        q=iou(z,gt)
        y=np.zeros((len(z),21),'f')
        for k,g in enumerate(gt):
            c=int(g[4]);y[:,c]=np.maximum(y[:,c],np.clip((q[:,k]-.4)/.425,0,1)*(1-.2*g[5]))
        y[:,-1]=np.clip((q.max(1)-.33)/.55,0,1)
        boxes.append(z);targets.append(y)
        weights.extend(np.r_[1+.6*gt[keep,5],np.ones(len(ix))*1.16]);fold.extend([j%NF]*len(y))
    return boxes,np.vstack(targets),np.array(weights,'f'),np.array(fold)

def fit(tr,pp):
    boxes,y,reg,fold=samples(tr,pp);n=len(y)
    say('shape training',n)
    X=np.vstack(pmap(lambda a:describe(*a),zip(tr,boxes),1000))
    mu=center(X);A=quant(X,mu);del X
    W,bias=packtrain(A);say('shape gram')
    gram0=np.empty((n,n),'f')
    def rows(i):
        x=A[i:i+350]
        gram0[i:i+len(x)]=kernel(x,W,bias)[:len(x),:n]
    pmap(rows,range(0,n,350));say('shape solve',gram0.diagonal().mean())
    with threadpool_limits(limits=4,user_api='blas'):
        duals,biases=solve(gram0,y,.143*reg,fold,full=True)
        del gram0
        B=A[:,:1536].astype('f')/1190
        ws=[B.T@alpha for alpha in duals]
    return mu,W,bias,duals,ws

def det(tr,ts,pp):
    mu,W,bias,D,ws=fit(tr,pp)
    n=len(D[0]);ms=tr+ts
    say('shape predict')
    def score(i):
        f=i%NF if i<len(tr) else NF
        X=describe(ms[i],pp[i]);q=quant(X,mu)
        k=kernel(q,W,bias)
        summed=k[:len(q),:n]@D[f]
        linear=(q[:,:1536].astype('f')/1190)@ws[f]
        return np.stack([summed,linear],axis=1)
    ans=pmap(score,range(len(ms)),500)
    say('shape done');return ans
