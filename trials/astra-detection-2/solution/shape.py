from pipeline import *

# Shape kernels on warped region descriptors
NW=12*12*24

def whog(img,boxes):
    h,w=img.shape[:2];z=np.empty((len(boxes),NW),f32)
    # target grid of about 4 pixels per cell
    levels=np.maximum(0,np.rint(np.log2(np.maximum(1.,areas(boxes))/(36*36)))).astype(i32)
    for t in np.unique(levels):
        m=levels==t;a=2.**(-t*.5);W,H=max(3,int(a*w+.5)),max(3,int(a*h+.5))
        im=img if t==0 else cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA)
        lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
        lab=cv2.GaussianBlur(lab,(3,3),.65)
        b=np.ascontiguousarray(boxes[m,:4]*np.array([W/w,H/h,W/w,H/h],f32));tmp=np.empty((len(b),NW),f32)
        lib.windows(W,H,p(lab),len(b),p(b),p(tmp));z[m]=tmp
    return z

def lift(box):
    l=np.log((box[:,2]-box[:,0])/(box[:,3]-box[:,1]))
    ln=np.linspace(-1.55,1.55,num=9,dtype=f32)
    z=np.exp(-.5*((l[:,None]-ln)/.39)**2)
    return z/(np.linalg.norm(z,axis=1,keepdims=True)+.00001)

class Warped:
    def __init__(self,pdim=192,white=.22):
        self.pdim=pdim;self.white=white
        perm=np.r_[0,8:0:-1,9,17:9:-1,18:24]
        flip=np.arange(NW).reshape(12,12,24)[:,:,perm][:,::-1,:].ravel()
        sel=flip>np.arange(NW);sign=np.ones(24,f32);sign[9]=-1
        self.i=np.where(sel)[0];self.j=flip[self.i];self.sign=np.tile(sign,144)[sel]
    def base(self,x):
        e=np.empty((len(x),len(self.i)),f32);o=np.empty_like(e)
        i,j=self.i.astype(i32),self.j.astype(i32)
        lib.reflect_basis(*e.shape,p(x),p(i),p(j),p(self.sign),p(e),p(o))
        return e,o
    def fit(self,x):
        e,o=self.base(x);self.m=e.mean(0);e-=self.m
        def directions(a):
            k=a.T@a/len(a)
            with threadpool_limits(2):
                vals,vec=la.eigh(k,overwrite_a=True,check_finite=False,driver='evd')
            v=vec[:,-self.pdim:]*(np.maximum(vals[-self.pdim:],.00001)**(-self.white))
            return np.ascontiguousarray(v)
        self.ev=directions(e);self.od=directions(o)
        return self
    def transform(self,x):
        e,o=self.base(x);e-=self.m
        a=e@self.ev;b=o@self.od
        for v in (e,a,b):lib.normalize(len(x),v.shape[1],v.shape[1],p(v))
        return e,a,b

# e and o are the even and odd parts of the HOG. Denote their normalized
# principal component projections by a and b, and aspect features by y.
# Up to a constant the kernel used for fitting is
#   dot(e,e') * (lin + aspect * dot(y,y'))
#       + quad * (dot(a,a')**2 + dot(b,b')**2).
# Reflection can negate b but cannot change this score. To apply a sum of
# such kernels without retaining the reference set, turn the last terms
# into quadratic forms by summing weighted outer products. As in the
# regional mixture model we keep the nonconstant score contributions
# separate for calibration.
class Quadratic:
    def __init__(self,pdim=176,white=.21,lin=.26,aspect=.24,reg=.48):
        self.map=Warped(pdim,white)
        self.lin=lin;self.aspect=aspect;self.quad=(1-lin-aspect)*.5;self.reg=reg
    def fit(self,x,boxes,Y,folds):
        n=len(x);y=lift(boxes)
        with threadpool_limits(4):
            self.map.fit(x);e,a,b=self.map.transform(x)
            log('whog',x.shape,a.shape)
            K=la.blas.ssyrk(1.,e.T,trans=1,lower=1)
            def sy(t):return la.blas.ssyrk(1.,t.T,trans=1,lower=1)
            t=sy(y);t*=self.aspect;t+=self.lin;K*=t;del t
            for u in (a,b):
                t=sy(u);t*=t;t*=self.quad;K+=t;del t
            K+=.16;K.ravel(order='K')[::n+1]+=self.reg
            self.models=[]
            for j in range(folds.max(),-2,-1):
                ids=np.where(folds!=j)[0]
                mat=K.T[ids[:,None],ids].T if j>=0 else K
                beta=la.cho_solve(la.cho_factor(mat,lower=True,overwrite_a=True,check_finite=False),Y[ids],check_finite=False)
                del mat
                b1=np.zeros_like(Y);b1[ids]=beta
                w0=self.lin*(e.T@b1);bias=.16*b1.sum(0)
                wt=self.aspect*np.column_stack([e.T@(b1*u[:,None]) for u in y.T]);weight=np.column_stack([w0,wt])
                def quadratic(u):
                    # q form for each category
                    return self.quad*np.column_stack([u.T@(u*v[:,None]) for v in b1.T])
                self.models.append((bias,np.ascontiguousarray(weight),quadratic(a),quadratic(b)))
                if j<=0:log('qmodel',j)
        self.models.reverse()
        return self
    def score(self,x,boxes,fold):
        bias,w,u,v=self.models[fold+1]
        e,a,b=self.map.transform(x)
        z=e@w
        lin=z[:,:20]+np.einsum('ijk,ij->ik',z[:,20:].reshape(len(z),-1,20),lift(boxes))
        def q(t,wt):
            return np.einsum('ijk,ik->ij',(t@wt).reshape(len(z),20,-1),t)
        return lin,q(a,u)+q(b,v)

def trainset(data,bg=1):
    b,y=regions(data.train,bg)
    f=np.repeat(data.folds,[len(a)-1 for a in b])
    idx=np.ones(len(y),bool);idx[np.cumsum([0]+[len(x) for x in b[:-1]])]=False
    # use proposals for most negatives
    rng=np.random.default_rng(749)
    for j,bb in enumerate(b):
        prev=bb[1:-bg]
        neg=data.boxes[j];avail=np.where(iou(neg[:,None],prev[None,:]).max(1,initial=0)<.36)[0]
        if len(avail)>0:bb[-bg:]=neg[rng.choice(avail,size=bg),:4]
    return np.vstack([t[1:] for t in b]),y[idx],f,[a[1:] for a in b]

def shapemodel(d,**kw):
    def train():
        boxes,Y,fold,b=trainset(d)
        x=np.vstack(list(parallel(lambda i:whog(load(d.train[i]),b[i]),range(d.n))))
        return Quadratic(**kw).fit(x,boxes,Y,fold)
    m=train()
    def features(i):
        b=d.boxes[i];x=whog(load(d.files[i]),b)
        a,t=m.score(x,b,d.apply[i]);return np.stack([a,t],axis=-1)
    return d.batch('warp',features)

from fusion import MultiFeatures
class QFeatures(MultiFeatures):
    def __init__(self,d,raws,q=.47,M=24,**kw):
        super().__init__(d,raws,M,**kw)
        self.Q=shapemodel(d);self.wq=q
        sample=np.vstack([z[::8] for z in self.Q[:d.n]])
        self.qm=sample.mean(0);self.qs=np.maximum(1.e-6,sample.std(0));self.qt=np.maximum(1.e-6,sample.sum(2).std(0))
        self.zsd=1.
        sample=np.vstack([self.scores(i)[1][...,0] for i in range(0,d.n,14)])
        self.zsd=np.maximum(1.e-6,sample.std(0))
    def scores(self,i):
        g,z=super().scores(i)
        if not hasattr(self,'Q'):return g,z
        u=self.Q[i]-self.qm;zz=u.sum(2)/self.qt
        v=(z[:,:,0]+self.wq*zz)/self.zsd
        return g,np.concatenate([v[:,:,None],z,zz[:,:,None],u/self.qs],axis=2)
