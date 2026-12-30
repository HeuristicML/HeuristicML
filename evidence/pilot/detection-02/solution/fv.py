"""Dense RootSIFT and color/texture descriptors, symmetric GMM, Fisher pooling."""
from common import *
from threadpoolctl import threadpool_limits
patches=libfun('descr','patches')
ksift=144;kcolor=64
pyr=(3.,4.3,6.,8.5,12.,17.,24.,34.)

def extract(bgr,steps=pyr,both=True):
    h,w=bgr.shape[:2]
    scale=[(max(4,round(h/u)),max(4,round(w/u))) for u in steps]
    n=sum((b-1)*(a-1) for b,a in scale)
    sift=np.empty((n,128),'f');col=np.empty_like(sift) if both else None
    pos=np.empty((n,2),'f')
    i=0
    for b,a in scale:
        # form it at the original aspect ratio, smoothing after anti-aliased resampling
        z=cv2.resize(bgr,(a*4,b*4),interpolation=cv2.INTER_AREA if a*4<=w else cv2.INTER_LINEAR)
        z=cv2.cvtColor(z,cv2.COLOR_BGR2LAB)
        z=cv2.copyMakeBorder(cv2.GaussianBlur(z,(3,3),.72),1,1,1,1,cv2.BORDER_REPLICATE)
        patches(b,a,z,sift[i:],col[i:] if both else 0)
        m=(a-1)*(b-1);t=pos[i:i+m].reshape(b-1,a-1,2)
        t[:,:,0]=np.arange(1,a,dtype='f')*(w/a); t[:,:,1]=np.arange(1,b,dtype='f')[:,None]*(h/b)
        i+=m
    return (sift,col,pos)

def perm(sift):
    if sift:
        return np.arange(128).reshape(4,4,8)[:,::-1,:][:,:,(4-np.arange(8))%8].ravel()
    return np.r_[np.arange(80).reshape(4,4,5)[:,::-1,:].ravel(),np.arange(80,128).reshape(2,2,12)[:,::-1,:].ravel()]

def pca(x,p,d):
    # exact horizontal reflection equivariance
    m=x.mean(axis=0,dtype='d');m=((m+m[p])*.5).astype('f')
    z=x-m
    c=(z.T@z)*(1./len(z));c=.5*(c+c[p][:,p])
    i=np.where(p>np.arange(len(p)))[0]
    A=np.eye(len(p))[:,i];B=A[p]
    mat=np.column_stack([A+B,A-B])*.707106781
    e,U=np.linalg.eigh(mat.T@c@mat)
    U=(mat@U[:,:-d-1:-1]).astype('f')
    sign=np.sign((U*U[p]).sum(0));U=.5*(U+U[p]*sign)
    lin=(-m@U).astype('f')
    return z@U,U,lin,sign

class Model:
    def __init__(self,x,sign,k=64,iterations=18):
        n,d=x.shape
        self.k=k;self.d=d;self.sign=sign
        mu0=x.mean(axis=0);mu0=.5*(mu0+mu0*sign);var0=((x-mu0)**2).mean(axis=0)
        rng=np.random.default_rng(781)
        mu=x[rng.choice(n,k//2,replace=False)]*.79+mu0*.21
        var=np.tile(var0,(k//2,1))*.95
        wt=np.full((k//2,),1./k,'f')
        # Expectation maximization of a mirror symmetric mixture
        xx=np.hstack((x,x*x))
        for it in range(iterations+1):
            self.mu=np.stack((mu,mu*sign),1).reshape(k,d).copy()
            self.var=np.repeat(var,2,0)
            self.wt=np.repeat(wt,2)
            self.mat=np.hstack((self.mu/self.var,-.5/self.var)).T.copy()
            self.bias=-.5*np.sum(self.mu**2/self.var+np.log(self.var),axis=1)+np.log(self.wt)
            if it==iterations:break
            post=xx@self.mat;post+=self.bias
            m=post.max(1,keepdims=True);post-=m
            np.exp(post,out=post);s=post.sum(1,keepdims=True);post/=s
            cnt=post.sum(0,dtype='d').astype('f')
            cnt=cnt[::2]+cnt[1::2]
            wt=(cnt+2)/(n+k)*.5
            stats=post.T@xx;z=stats[::2]+stats[1::2]*np.r_[sign,np.ones_like(sign)]
            m=(z+np.r_[mu0,var0+mu0**2]*2)/(cnt[:,None]+2)
            mu=m[:,:d];var=np.maximum(m[:,d:]-mu**2,.045*var0)
        self.iv=(1./np.sqrt(self.var)).copy()
        self.gamma=np.sqrt(1./np.maximum(self.wt, .0005)/k).astype("f")

def train(tr,n=230000,ns=384,K=(ksift,kcolor),D=(64,48)):
    say('Collecting patches')
    def one(arg):
        j,m=arg; rng=np.random.default_rng(19+j)
        y=extract(m.read());i=rng.choice(len(y[0]),n//ns,replace=len(y[0])<n//ns)
        return y[0][i],y[1][i]
    X=list(map(np.vstack,zip(*pmap(one,enumerate(tr[:ns])))))
    models=[]
    with threadpool_limits(limits=4,user_api='blas'):
        for j in range(2):
            say('PCA/EM',j,X[j].shape)
            x,U,lin,sign=pca(X[j],perm(j==0),D[j])
            model=Model(x,sign,K[j]); model.U=U;model.lin=lin
            say('GMM frequency %',np.round(np.percentile(model.wt*100,[0,10,50,90,100]),3))
            assert model.mat.dtype==np.float32;models.append(model)
    return models

def encode(m,x):
    n=len(x)
    z=np.empty((n,m.d*2),'f')
    v=z[:,:m.d]
    np.matmul(x,m.U,out=v); v+=m.lin
    np.multiply(v,v,out=z[:,m.d:])
    s=z@m.mat; s+=m.bias.astype("f",copy=False)
    return z,s
pool=libfun('poollib','pool')

def aggregate(mod,w,h,b,feat,pos,isglob,step):
    z,s=encode(mod,feat)
    out=np.empty((len(b),6*mod.k*mod.d),'f')
    g=np.empty((3*mod.k*mod.d,),'f') if isglob else None
    pool(w,h,len(b),float(step),b,isglob,len(z),mod.k,mod.d,pos,z,s,mod.mu,mod.iv,mod.gamma.astype("f",copy=False),mod.sign,out,g if isglob else 0)
    return out,g

def get(models,m,b,glob=False,steps=pyr,step=8.):
    im=m.read();f=extract(im,steps,len(models)>1)
    if glob:b=np.vstack([b[:,:4],np.array([[0,0,m.w,m.h]],'f')])
    b=np.ascontiguousarray(b[:,:4],'f')
    return [aggregate(mod,m.w,m.h,b,z,f[2],glob,step) for mod,z in zip(models,f)]
