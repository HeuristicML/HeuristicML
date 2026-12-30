"""Symmetric mixture estimation and dense spatial pooling.

The PCA basis splits into even and odd subspaces under left/right
reflection. By constraining the component priors, means and variances
in pairs, horizontal reflection acts as a signed permutation on the
Fisher statistics (and as a permutation on spatial bins). The resulting
mirror average can be computed without having to resample descriptors
and requires only half as many stored coordinates as a generic Fisher
vector. See Pool in feat.cpp for the power transform and reflection.
"""
from data import *
import threading
from threadpoolctl import threadpool_limits

feat=ct.CDLL('./libfeat.so')

def descriptors(im, levels=6):
    H,W=im.shape[:2]
    wh=np.maximum(3,np.rint((2.**(-.5*np.arange(levels)))[:,None]*np.array([W,H])/4)).astype('i')
    counts=(wh[:,0]-1)*(wh[:,1]-1);n=counts.sum()
    s=np.empty((n,128),'f'); l=np.empty((n,96),'f');hog=np.empty(((wh[:,0]*wh[:,1]).sum(),32),'f')
    start=st=0
    for (w,h),m in zip(wh,counts):
        lab=cv.cvtColor(cv.resize(im,(w*4,h*4),interpolation=cv.INTER_LINEAR if w*4>=W*.6 else cv.INTER_AREA),cv.COLOR_BGR2LAB)
        call(feat.local,4*w,4*h,lab,s[start:],l[start:],hog[st:]);start+=m;st+=w*h
    return s,l,hog,wh

def reflection(x):
    # Permutations on the input descriptors
    if x in [208,152]:
        return np.r_[reflection(128),np.arange(128,x).reshape(2,2,-1)[:,::-1].reshape(-1)]
    if x==128:
        return np.arange(x).reshape(4,4,8)[:,::-1,:][:,:,(4-np.arange(8))%8].reshape(-1)
    return np.arange(x).reshape(4,4,6)[:,::-1].reshape(-1)

def sym_pca(x,d):
    # decompose into eigenspaces of the reflection first
    f=reflection(x.shape[1]);mean=x.mean(0,dtype=float)
    mean=((mean+mean[f])/2).astype('f');xc=x-mean
    cov=xc.T@xc/len(x); cov=.5*(cov+cov[f][:,f])
    I=np.eye(x.shape[1]);prs=[]
    for sign in [1,-1]:
        P=.5*(I+sign*I[f]);ev,V=np.linalg.eigh(P@cov@P)
        prs.append(V[:,-1:-d//2-1:-1]/np.sqrt(np.maximum(ev[-1:-d//2-1:-1],1e-10)))
    proj=np.ascontiguousarray(np.column_stack(prs).astype('f'))
    off=-mean@proj
    return xc@proj,proj,off

# symmetric diagonal mixture. Each pair of components is related by
# reflection (a sign change on the odd coordinates of the PCA result).
def fit_gmm(raw,d,k,niter=14):
    x,pca,offset=sym_pca(raw,d)
    n=len(x);x2=x*x;sign=np.ones(d,'f');sign[d//2:]=-1
    rng=np.random.RandomState(734892)
    mu=x[rng.choice(n,k//2)].repeat(2,axis=0);mu[1::2]*=sign
    var=np.ones_like(mu);p=np.ones(k,'f')/k
    # Lloyd initialization, then EM. Accumulate sufficient statistics
    # for each class of symmetry-related components. Reset nearly empty
    # components to samples, and bound variances away from zero.
    for it in range(-9,niter+1):
        if it<0:
            A=mu; bias=-.5*(mu**2).sum(1)
        else:
            A=mu/var;B=-.5/var;bias=np.log(p)-.5*(np.log(var)+A*mu).sum(1)
        if it==niter:break
        nt=np.zeros(k,np.float64); sx=np.zeros((k,d));ss=np.zeros_like(sx)
        for i in range(0,n,32768):
            u=x[i:i+32768];u2=x2[i:i+32768]
            q=u@A.T
            if it>=0:q+=u2@B.T
            q+=bias
            if it<0:
                winner=q.argmax(1);q.fill(0);q[np.arange(len(q)),winner]=1
            else:
                q-=q.max(1)[:,None]
                np.maximum(q,-65,out=q);np.exp(q,out=q);q/=q.sum(1)[:,None]
            nt+=q.sum(0);sx+=q.T@u
            if it>=-1:ss+=q.T@u2
        nt=nt[::2]+nt[1::2];sx=sx[::2]+sx[1::2]*sign;ss=ss[::2]+ss[1::2]
        mean=sx/np.maximum(1,nt[:,None]);v=np.maximum(.025,ss/np.maximum(1,nt[:,None])-mean**2)
        mask=nt<min(70,n*.08/k)
        mean[mask]=x[rng.choice(n,mask.sum())];v[mask]=1;nt[mask]=n/k
        p=(nt/(2*nt.sum())).astype('f').repeat(2); mu=mean.astype('f').repeat(2,axis=0);mu[1::2]*=sign
        var=v.astype('f').repeat(2,axis=0)
    model=[pca,offset,np.vstack([A.T,B.T]),bias,mu,1/np.sqrt(var),(k*p)**(-.4)]
    watch('GMM',n,raw.shape[1],d,k,'priors %.5g - %.5g'%(p.min(),p.max()))
    return np.concatenate([m.ravel() for m in model]).astype('f')

def fit_vocabulary(paths,ks=128,kl=64,nsamp=180000):
    rng=np.random.RandomState(15901);m=min(len(paths),640)
    n=nsamp//m
    def sample(i):
        im=imread(paths[i]);s,l,hog,wh=descriptors(im)
        r=np.random.RandomState(i+13884);ix=r.choice(len(s),n)
        return s[ix],l[ix]
    with fut.ThreadPoolExecutor(4) as pool:
        X=list(pool.map(sample,rng.choice(len(paths),m,replace=False)))
    sift,lcs=map(np.concatenate,zip(*X));del X
    watch('patches',len(sift))
    with threadpool_limits(3):
        vocab=[]
        for x,d,k in [(sift,64,ks),(lcs,32,kl)]:
            if k:vocab.append((d,k,fit_gmm(x,d,k)))
    return vocab

# Weights are squared norms in the final normalized feature map.
NORM=3150.
class Encoder:
    def __init__(self,vocab,grid=36,mode=1):
        self.vocab=vocab
        self.grid=grid;self.mode=mode
        self.boxdims=[d*k*[1,5,8][mode] for d,k,v in vocab]+[3328]
        self.imdims=[d*k*8 for d,k,v in vocab]
        self.d=sum(self.boxdims);self.id=sum(self.imdims)
        self.local=threading.local()
        self.norms=[np.sqrt(np.float32([.35,.285,.3]))*NORM,np.sqrt(np.float32([.104,.075,.088]))*NORM]
        self.hnorm=float(NORM*np.sqrt(.186))
    def encode(self,path,boxes,image=True):
        im=imread(path)
        H,W=im.shape[:2]
        rect=boxes[:,:4]/np.float32([W,H,W,H]);rect=rect.astype('f',order='C',copy=False)
        s,l,hog,wh=descriptors(im)
        nx=round(self.grid*W/max(H,W));ny=round(self.grid*H/max(H,W))
        ids=[]
        for w,h in wh:
            xs=np.arange(1,w)*nx//w+1;ys=np.arange(1,h)*ny//h+1
            ids.append((ys[:,None]*(nx+1)+xs).ravel())
        idx=np.concatenate(ids).astype('i')
        bi=(rect*np.float32([nx,ny,nx,ny])).round().astype('i')
        bi[:,2:]=np.maximum(bi[:,2:],2);bi[:,:2]=np.minimum(bi[:,:2],bi[:,2:]-2)
        out=np.empty((len(rect),self.d),np.int8);ctx=np.empty(self.id,np.int8) if image else None
        ix=jx=0
        size=(nx+1)*(ny+1)*max(d*k*2 for d,k,_ in self.vocab)
        if getattr(self.local,'size',0)<size:
            self.local.grid=np.empty(size,'f');self.local.size=size
        for i,((d,k,v),z) in enumerate(zip(self.vocab,[s,l])):
            call(feat.fisher,nx+1,ny+1,z.shape[1],d,k,v,len(z),z,idx,len(rect),bi,self.mode,out[:,ix:],self.d,ctx[jx:] if image else None,self.norms[i],self.local.grid)
            ix+=self.boxdims[i];jx+=self.imdims[i]
        call(feat.hogpool,len(wh),wh,hog,len(rect),rect,out[:,ix:],self.d,self.hnorm)
        return out,ctx

