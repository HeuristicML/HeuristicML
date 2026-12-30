"""Visual kernels via centered local filter responses and soft assignments.

For each descriptor family all codebooks are built from pixels in this run.
PCA: covariance eigendecomposition. Initialization: Lloyd iterations.
Mixture model: diagonal Gaussian EM, lower bounded component variance.
The image vectors are normalized residual statistics (Fisher encoding);
they do not update model parameters. Keep only Gram matrices long term.
"""
import numpy as np, time, cv2, os, ctypes as ct, sys, gc
from concurrent.futures import ThreadPoolExecutor
from scipy.linalg.blas import ssyrk
cv2.setNumThreads(1)
lib=ct.CDLL('./vlib.so')
ci,cp,cf=ct.c_int,ct.c_void_p,ct.c_float
lib.describe.argtypes=[ci,cp,ci,ci,ci,ci,cf,cp,cp]
lib.patterns.argtypes=lib.describe.argtypes
lib.collect.argtypes=[ci,ci,ci,ci,ci,cf,cp,cp,cp,cp]
lib.collect.restype=cf
F=np.float32
T=time.time()
def clock(*x): print('%.2f'%(time.time()-T),*x,flush=True)
def normalize(x):
    return x/np.maximum(1e-12,np.sqrt(np.sum(x*x,axis=-1,keepdims=True)))

class Dense:
    def __init__(self, mode=0, k=256, d=64, pool=5, step=(5,4,3,2,2,2,2,2), base=1., flip=0,beta=.6, tag='ds'):
        self.mode=mode; self.k=k; self.d=d; self.pool=pool; self.step=step; self.base=base; self.flip=flip; self.beta=beta; self.tag=tag
        self.rawdim=(128,96,224,320,376)[mode]; self.cn=mode in [0,2,3,4]
        self.D=d+int(self.cn)+4
    def extract(self,file,flip=0):
        a=cv2.imread(file,cv2.IMREAD_COLOR)
        if self.mode==0: a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        scales=[self.base*2**(-.5*i) for i in range(len(self.step))]
        h,w=a.shape[:2]
        sizes=[(round(w*t),round(h*t)) for t in scales]
        buf=(1+int(flip))*sum((ww//s+1)*(hh//s+1) for (ww,hh),s in zip(sizes,self.step))
        out=np.empty((buf,self.rawdim),F); pos=np.empty((buf,4),F); n=0
        for j,((ww,hh),s) in enumerate(zip(sizes,self.step)):
            if min(ww,hh)<19: break
            b=a if (ww,hh)==(w,h) else cv2.resize(a,(ww,hh),interpolation=cv2.INTER_AREA)
            if self.mode in (0,3): b=cv2.GaussianBlur(b,(3,3),.80)
            n+=(lib.patterns if self.mode==4 else lib.describe)(self.mode,b.ctypes.data,ww,hh,s,flip,j*.5,out[n:].ctypes.data,pos[n:].ctypes.data)
        return out[:n],pos[:n]
    def proj(self,x,p):
        a=x@self.v
        a-=self.mu
        if self.cn: a[:,-1]=p[:,-1]
        return a
    def gm(self,w,m,v):
        self.w=w.copy();self.m=m.copy();self.vr=v.copy()
        self.L=np.concatenate([m/v,-.5/v],axis=1)
        self.H=np.log(w)-.5*(np.log(v)+m*m/v).sum(1)
    def stats(self,x,p=None,B=1):
        n,d=x.shape; D=d+4 if p is not None else d
        l=np.concatenate((x,x*x),axis=1)@self.L.T
        l+=self.H
        s=np.empty((B,self.k,1+2*D),F)
        sc=lib.collect(n,d,D,self.k,B,self.beta if p is not None else 1.,l.ctypes.data,x.ctypes.data,p.ctypes.data if p is not None else None,s.ctypes.data)
        return s[0] if p is None else s
    def fit(self,images,pool,ntrain=192000,seed=32456):
        rng=np.random.default_rng(seed+self.mode)
        select=rng.choice(images,size=min(len(images),600),replace=False)
        samples=[]
        for x,p in pool.map(self.extract,select):
            idx=rng.choice(len(x),size=min(int(ntrain/len(select)),len(x)),replace=False)
            samples.append((x[idx],p[idx]))
        x=np.concatenate([z for z,_ in samples]); p=np.concatenate([z for _,z in samples]); del samples
        clock('sample',x.shape)
        mu=x.mean(axis=0,dtype='d').astype(F)
        x-=mu
        cov=x.T@x/np.float32(len(x))
        lam,v=np.linalg.eigh(cov)
        print(lam[-1],lam[-self.d],sum(lam[-self.d:])/sum(lam),flush=True)
        self.v=np.ascontiguousarray(v[:,:-self.d-1:-1]/np.sqrt(lam[:-self.d-1:-1]))
        if self.cn:self.v=np.pad(self.v,((0,0),(0,1)))
        self.mu=mu@self.v
        x=self.proj(x,p)+self.mu
        d=x.shape[1]; n=len(x); k=self.k
        # Lloyd vector quantization followed by diagonal-covariance mixture EM
        # slightly deemphasize lower variance PCs during Lloyd
        u=lam[:-self.d-1:-1]**.19; u/=u.mean()
        if self.cn:u=np.r_[u,F(1.)]
        m=x[rng.choice(n,k,replace=False)]; w=np.full(k,1./k,F); v=np.ones_like(m)/u
        self.gm(w,m,v)
        def quant(t):
            l=t@self.L[:,:d].T; l+=self.H
            labels=l.argmax(1)
            s=np.zeros((k,1+d),F)
            s[:,0]=np.bincount(labels,minlength=k)
            np.add.at(s[:,1:],labels,t)
            return s
        def revive():
            i=np.where(q<10)[0]
            if len(i):
                top=(q*vv.mean(1)).argsort()[-len(i):]
                mm[i]=mm[top]+rng.normal(size=(len(i),d))*.07*np.sqrt(vv[top]);vv[i]=vv[top];q[i]=q[top]*.5;q[top]*=.5
        for l in range(15):
            a=x[rng.choice(n,min(n,64000),replace=False)] if l<10 else x
            s=sum(pool.map(quant,np.array_split(a,16)))
            q=s[:,0];mm=s[:,1:]/np.maximum(q,1)[:,None];vv=v.copy()
            revive()
            self.gm(w,mm,v)
        clock('Lloyd',q.min(),q.max())
        for l in range(12):
            s=sum(pool.map(self.stats,np.array_split(x,32)))
            q=s[:,0];mm=s[:,1:d+1]/np.maximum(q,1)[:,None]
            vv=np.maximum(.025,s[:,d+1:]/np.maximum(q,1)[:,None]-mm**2)
            revive()
            self.gm(q/q.sum(),mm,vv)
        clock('EM',q.min(),q.max(),self.vr.mean())
        self.mean=np.pad(self.m,((0,0),(0,4)))
        self.scale=1/np.sqrt(np.pad(self.vr,((0,0),(0,4)),constant_values=1))
        self.wt=(.20/k+self.w[:,None])**(-.5)
        self.scale[:,-4:]*=1.
        self.scale2=self.scale*self.scale
    def fv(self,x,p):
        D=self.D
        s=self.stats(x,p,self.pool)
        cnt=s[:,:,:1]
        # normalized derivatives for means and diagonal variances
        fst=s[:,:,1:D+1]; snd=s[:,:,D+1:]
        snd=(self.scale2*(snd+self.mean*(self.mean*cnt-2*fst))-cnt)*.62
        fst=self.scale*(fst-self.mean*cnt)
        feat=np.concatenate((fst,snd),axis=2)*self.wt
        feat[:,:,[D-4,D-3,D-2,D-1]]*=1.8
        feat=np.copysign(np.sqrt(abs(feat)),feat)
        return normalize(feat.reshape(self.pool,-1)).T
    def attention(self,file,p):
        im=cv2.imread(file)
        h,w=im.shape[:2]
        im=cv2.resize(im,(max(16,round(w*.47)),max(16,round(h*.47))),interpolation=cv2.INTER_AREA).astype(F)
        h,w=im.shape[:2]
        a=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        d=cv2.GaussianBlur(a,(9,9),2.)
        def grad(m):return cv2.magnitude(cv2.Sobel(m,-1,1,0),cv2.Sobel(m,-1,0,1))
        g=grad(a); gg=grad(d)
        c=(cv2.blur(im,(7,7))-cv2.blur(im,(77,77)))**2
        tt=np.minimum(np.sqrt(c.mean(2)),105.)
        mg=cv2.blur(g,(13,13))
        tt=cv2.blur(tt,(15,15))
        sharp=np.minimum(cv2.blur(abs(a-d),(11,11))/(2+cv2.blur(gg,(11,11))),.8)
        act=np.minimum(mg*sharp,50.)
        x=np.clip(np.int32((p[:,0]+.5)*w),0,w-1);y=np.clip(np.int32((p[:,1]+.5)*h),0,h-1)
        if self.flip:x[1::2]=x[::2]
        rad=(p[:,0]**2+p[:,1]**2)
        # color contrast & structure; high weights at likely figure locations
        op=(tt/(5+tt.mean())+.3)*(act/(2+act.mean())+.65)
        fg=np.exp(-16*rad)*op[y,x]
        edge=(act/(act.mean()+1))**2
        return np.concatenate([p.ravel(),np.c_[fg,edge[y,x]].ravel()])
    def __call__(self,file):
        x,p=self.extract(file,self.flip)
        return self.fv(self.proj(x,p),self.attention(file,p) if self.pool==3 else p)

def gram(a):
    # a is samples x features, cosine normalized, float32
    n=len(a)
    K=np.zeros((n,n),'f',order='F')
    for i in range(0,a.shape[1],8192):
        tmp=np.ascontiguousarray(a[:,i:i+8192])
        K=ssyrk(1.,tmp.T,trans=1,c=K,beta=1.,overwrite_c=1)
    K+=K.T.copy(order='F')
    K.ravel('K')[::n+1]*=.5
    return K

def kernels(images,model,jobs=4,deadline=None):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1,user_api='blas'),ThreadPoolExecutor(jobs) as pool:
        model.fit(images,pool)
        B=model.pool; n=len(images); dim=model.k*2*model.D
        mat=np.empty((B,n,dim),F)
        for start in range(0,n,400):
            for i,out in enumerate(pool.map(model,images[start:start+400])):mat[:,start+i]=out.T
            clock(model.tag,'extracted',min(start+400,n),'/',n)
            # Keep time for the supervised retrieval stages even on slow CPUs
            if deadline is not None and model.tag!='mx' and time.monotonic()>deadline:
                return False
    if not os.path.exists('cache'):os.mkdir('cache')
    for name,idx in [('all',[0]),('ct',[1]),('lev',[2] if B==3 else [2,3,4])]:
        if max(idx)>=B:break
        K=0
        for b in idx:
            K+=gram(mat[b])/len(idx)
            clock('gram',model.tag,b,np.mean(K),np.max(K))
        np.save('cache/'+model.tag+'_'+name,K)
        del K
    return True


def model(key):
    # model-specific sampling, mirror averaging and spatial masks
    if key=='mx':
        return Dense(mode=2,k=256,d=75,tag='mx',step=(8,5,4,3,2,2,2,2),base=.93,flip=1,pool=3,beta=.54)
    if key=='op':
        return Dense(mode=3,k=240,d=75,tag='op',step=(8,6,5,3,2,2,2,2),base=1.015,flip=1,pool=3,beta=.65)
    if key=='co':
        return Dense(mode=1,k=192,d=44,tag='co',step=(7,5,4,3,2,2,2,2))
    if key=='pt':
        return Dense(mode=4,k=224,d=75,tag='pt',step=(10,6,5,4,3,2,2,2),base=.96,flip=1,pool=3,beta=.60)
    if key=='ds':return Dense()
    raise KeyError(key)
