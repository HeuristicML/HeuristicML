"""Multi-view visual kernels. Compiled dense descriptors via ctypes;
PCA, Lloyd and diagonal EM codebook learning; improved Fisher encodings.
Uses a Python thread pool for the independent images and BLAS for the Gram matrices.
"""
import os, time
import numpy as np
import cv2
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import threadpoolctl
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
lib=ct.CDLL('./fv.so')
ptr=ct.c_void_p
lib.acc.argtypes=[ct.c_int]*3+[ptr,ptr,ct.c_int,ptr,ptr,ptr]
lib.gray.argtypes=[ptr]+[ct.c_int]*4+[ptr]
t0=time.time()
def status(*msg):print(round(time.time()-t0,2), *msg,flush=True)
def datasets():
    test=os.getenv('TEST_DIR','/data/test')
    dirs=['/data/train/input']
    if os.path.realpath(test)!=os.path.realpath('/data/dev/input'):
        dirs+=['/data/dev/input']
    return dirs+[test]
def paths():
    return [f'{fn}/images/{i:04d}.png' for fn in datasets() for i in range(6000 if fn=='/data/train/input' else 1000)]

def gram(x):
    with threadpoolctl.threadpool_limits(limits=4, user_api='blas'):
        return x@x.T

def matrix(x):return np.ascontiguousarray(x,np.float32)
def unit(x,eps=1.e-10):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),eps)

def getmoments(x,model,hard=False):
    coef,bias=model
    if hard:q=x@coef
    else:
        q=x@coef[:x.shape[1]]
        q+=(x*x)@coef[x.shape[1]:]
    q+=bias
    k=q.shape[1]
    c=np.zeros(k,np.float32); f=np.zeros((k,x.shape[1]),np.float32); s=np.zeros_like(f)
    lib.acc(len(x),k,x.shape[1],x.ctypes.data,q.ctypes.data,int(hard),c.ctypes.data,f.ctypes.data,s.ctypes.data)
    return c,f,s

def gparam(w,mu,v):
    coef=matrix(np.hstack((mu/v,-0.5/v)).T)
    bias=matrix(np.log(w)-.5*(np.log(v)+mu*mu/v).sum(1))
    return coef,bias

def fit_gmm(x,k,iters=20):
    # split centers, perform Lloyd updates; then EM with diagonal covariances
    rng=np.random.default_rng(478)
    x=matrix(x); n,d=x.shape;var=x.var(0,dtype='d').astype('f');mean=x.mean(0)
    def calc(par,hard=False):
        with ThreadPoolExecutor(4) as tp:
            m=tp.map(lambda y:getmoments(y,par,hard),np.array_split(x, max(8,(len(x)+9999)//10000)))
        return [np.sum(z,axis=0) for z in zip(*m)]
    mu=mean[None]; v=var[None]; c=np.array([n],np.float32)
    while len(mu)<k:
        offset=rng.standard_normal(mu.shape,dtype='f')*.12*np.sqrt(v)
        mu=np.concatenate([mu-offset,mu+offset])
        for it in range(8 if len(mu)==k else 4):
            c,f,s=calc((matrix(mu.T),-.5*(mu*mu).sum(1)),True)
            b=c.clip(1)[:,None];mu=f/b;v=np.maximum(s/b-mu*mu,.05*var)
            empty=c<2
            mu[empty]=x[rng.choice(n,int(empty.sum()))];v[empty]=var
    status('kmeans',k, c.min(), c.max(), np.mean((v*c[:,None]).sum(0)/var/n))
    for it in range(iters+1):
        if it:
            c,f,s=calc(gparam(w,mu,v))
            mu=f/c[:,None].clip(1)
            v=s/c[:,None].clip(1)-mu*mu
        w=(c+1)/(n+k)
        v=np.maximum((v*c[:,None]+3*var)/(c[:,None]+3),.035*var)
    status('GMM', c.min(),c.max(),v.min())
    return (w,mu,v)

def fisher(x,gmm,params,power=.5):
    w,mu,v=gmm
    c,f,s=getmoments(x,params)
    # normalized statistics, orders 0-2
    first=f-c[:,None]*mu
    s-=mu*(f+first)+v*c[:,None]
    f=first/np.sqrt(v)
    s*=.7071/v
    vec=np.concatenate([f,s],axis=1); vec/=np.sqrt(w[:,None]);
    if power==.5:np.copysign(np.sqrt(np.abs(vec)),vec,out=vec)
    else:np.copysign(np.abs(vec)**power,vec,out=vec)
    z=np.sqrt(c)
    return vec.ravel(),z

class Extractor:
    intra=.82
    suffix='i'
    step=5;levels=7;flip=1;k=256;dim=64;size=500;bs=4;nimg_fit=2000;npoints_fit=150;use_std=False;whiten=.15
    name='gs'
    nch=128;nmore=4;fac=np.array([.77,1.35,1.4,1.35],np.float32)
    mode=cv2.IMREAD_GRAYSCALE
    def __init__(self):self.feat=lib.gray
    def pre(self,x):return cv2.GaussianBlur(x,(3,3),.68)
    def patches(self,filename):
        im=cv2.imread(filename,self.mode); H,W=im.shape[:2];b,s=self.bs,self.step
        out=np.empty((int(2.3*(self.size/s)**2)*(1+self.flip),self.nch+self.nmore),np.float32); n=0
        for j in range(self.levels):
            size=self.size*2**(-.5*j)
            h,w=round(H*size/max(H,W)),round(W*size/max(H,W))
            if min(h,w)<(b+1)*s+2:break
            x=im if (H,W)==(h,w) else cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
            x=self.pre(x)
            n+=self.feat(x.ctypes.data,h,w,s,self.flip,out[n:].ctypes.data)
        return out[:n]
    def fit(self,files):
        st=np.random.default_rng(4); choose=st.permutation(len(files))[:self.nimg_fit]
        def sub(i):
            x=self.patches(files[i]);return x[np.random.default_rng(int(i)).choice(len(x),self.npoints_fit)]
        with ThreadPoolExecutor(4) as tp:x=np.concatenate(list(tp.map(sub,choose)))
        status(self.name, 'sample',x.shape,x.std())
        n=self.nch
        mean=x.mean(0,dtype='d').astype('f');x-=mean
        std=x.std(0,dtype='d').astype('f').clip(1e-5)
        # PCA plus not fully whitened
        inv=1/std[:n] if self.use_std else np.ones(n,'f')
        x1=x[:,:n]*inv[None]
        with threadpoolctl.threadpool_limits(limits=4, user_api='blas'):
            eig,E=np.linalg.eigh(x1.T@x1/float(len(x1)))
        eig=eig[-self.dim:];self.P=matrix(inv[:,None]*E[:,-self.dim:]*eig.clip(eig[-1]*.00001)**(-0.5*self.whiten))
        self.loc=matrix((eig**(1-self.whiten)).mean()**.5*self.fac/std[n:]); self.mean=mean
        y=self.project(x,centered=True)
        status('pca',self.dim, eig[[0,-1]],np.std(y,axis=0)[-self.nmore:])
        self.gmm=fit_gmm(y,self.k);self.params=gparam(*self.gmm)
    def project(self,x,centered=False):
        if not centered:x-=self.mean
        return np.hstack((x[:,:self.nch]@self.P,x[:,self.nch:]*self.loc[None]))
    def encode(self,path):
        x=self.project(self.patches(path));return fisher(x,self.gmm,self.params)
    def do_gram(self,files):
        X=np.empty((len(files),self.k*(self.dim+self.nmore)*2),np.float32); cnt=np.empty((len(files),self.k),np.float32)
        with ThreadPoolExecutor(4) as tp:
            for i,(v,z) in enumerate(tp.map(self.encode,files)):
                X[i]=v/max(1e-10,np.linalg.norm(v));cnt[i]=z
                if (i+1)%1000==0 or i==49:status(self.name,i+1)
        status('computing kernel',X.shape)

        # Intra-normalization: suppress the contribution of large repeated regions.
        for i in range(0,len(X),128):
            y=X[i:i+128]
            z=y.reshape(len(y),self.k,-1)
            z/=np.linalg.norm(z,axis=-1,keepdims=True).clip(.004 if self.name=='jh' else .002)**self.intra
            y[:]=unit(y)
        G=gram(X)
        np.save(self.name+self.suffix+'.npy',G)
        status('done',self.name,G.mean(),G.std())
    def run(self):
        files=paths(); status('starting',self.name,len(files));self.fit(files[:6000]);self.do_gram(files)

class Color(Extractor):
    step=6;levels=7;size=460;bs=3;name='ct'
    mode=cv2.IMREAD_COLOR
    nmore=3;nch=216;fac=np.array([.8,1.45,1.1],np.float32)
    use_std=True;whiten=.38
    k=256;dim=64
    def __init__(self):
        lib.color.argtypes=lib.gray.argtypes;self.feat=lib.color
    def pre(self,x):return cv2.cvtColor(cv2.GaussianBlur(x,(3,3),.6),cv2.COLOR_BGR2Lab)

lib.hist.argtypes=[ptr,ptr,ct.c_int,ct.c_int,ptr]
def hist(file):
    x=cv2.imread(file);h,w=x.shape[:2]
    x=cv2.resize(x,(round(w*256/max(h,w)),round(h*256/max(h,w))),interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(x,cv2.COLOR_BGR2Lab); hsv=cv2.cvtColor(x,cv2.COLOR_BGR2HSV)
    out=np.zeros((8,480+648),np.float32)
    lib.hist(lab.ctypes.data,hsv.ctypes.data,*x.shape[:2],out.ctypes.data)
    return out/np.maximum(out.sum(1,keepdims=True),1)
def get_hist():
    with ThreadPoolExecutor(4) as tp:
        H=np.stack(list(tp.map(hist,paths())))
    np.save('hist.npy',H);status('hist',H.shape)
    hsv=H[:,:,:480];lab=H[:,:,480:]
    for name,X in [('hsv',hsv),('lab',lab)]:
        # a few powers, include both unweighted and rescaled
        xx=[unit((X**.5).reshape(len(X),-1)),unit((X**.28).reshape(len(X),-1))]
        y=X**.33
        y/=y.std(0).clip(.015)**.7
        xx.append(unit(y.reshape(len(X),-1)))
        z=unit(np.hstack(xx))
        K=gram(z);np.save(name+'.npy',K);status(name,K.mean(),K.std())

class Hog(Extractor):
    step=5;levels=6;size=296;bs=6;name='hg'
    mode=cv2.IMREAD_COLOR
    nch=648;fac=np.array([.85,1.65,1.3,1.2],np.float32)
    whiten=.22
    k=512;dim=92;nimg_fit=1800;npoints_fit=168
    def __init__(self):
        lib.hog.argtypes=lib.gray.argtypes;self.feat=lib.hog
    def pre(self,x):return cv2.GaussianBlur(x,(3,3),.5)

class LCS(Extractor):
    step=6;levels=6;size=420;bs=4;name='cs'
    mode=cv2.IMREAD_COLOR
    nmore=3;nch=192;fac=np.array([1.,1.7,1.1],np.float32)
    use_std=True;whiten=.36
    k=512;dim=53
    def __init__(self):
        lib.lcs.argtypes=lib.gray.argtypes;self.feat=lib.lcs
    def pre(self,x):return cv2.cvtColor(x,cv2.COLOR_BGR2Lab)
class Opp(Extractor):
    step=5;levels=6;size=365;bs=4;name='op'
    mode=cv2.IMREAD_COLOR
    nmore=6;nch=384;fac=np.array([.9,1.55,1.,1.1,.72,.72],np.float32)
    whiten=.17
    k=256;dim=82
    def __init__(self):
        lib.opp.argtypes=lib.gray.argtypes;self.feat=lib.opp
    def pre(self,x):return cv2.cvtColor(cv2.GaussianBlur(x,(3,3),.7),cv2.COLOR_BGR2YCrCb)

class Joint(Color):
    intra=.72
    step=5;levels=6;size=320;bs=5;name='jh'
    nmore=3;nch=500;fac=np.array([1.25,1.85,1.1],np.float32)
    use_std=True;whiten=.38
    k=512;dim=85
    def __init__(self):
        lib.joint.argtypes=lib.gray.argtypes;self.feat=lib.joint

    def pre(self,x):return cv2.cvtColor(cv2.GaussianBlur(x,(3,3),.54),cv2.COLOR_BGR2Lab)

class Mixed(Color):
    step=5;levels=6;size=378;bs=4;name='mx'
    nmore=3;nch=416;fac=np.array([1.,1.57,1.15],np.float32)
    use_std=True;whiten=.32
    k=512;dim=77
    def __init__(self):
        lib.mixed.argtypes=lib.gray.argtypes;self.feat=lib.mixed

if __name__=='__main__':
    import sys
    start=float(os.environ.get('PIPE_START',time.time()))
    if sys.argv[1]=='a':
        get_hist()
        Color().run()
        Opp().run()
    elif sys.argv[1]=='b':
        Joint().run()
        Hog().run()
        if time.time()-start<2180:Extractor().run()
    elif sys.argv[1]=='c':
        if time.time()-start<2170:LCS().run()
        if time.time()-start<2120:Mixed().run()
