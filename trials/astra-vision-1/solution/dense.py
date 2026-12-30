"""Multiple dense local descriptor families for improved Fisher kernels.
Each extractor returns descriptors and patch metadata separately. Encode
by component-wise deviations of first and second moments, accumulated
globally, in horizontal bands, and inside/outside a central region. A small
additional descriptor uses the same mixture assignments but accumulates
spatial and other patch metadata. Power transform before L2 normalization.
"""
from vision import *

# Additional pooling layouts. Encode coarse scale, contrast and position as moments,
# separately from the features used to fit the Gaussian mixture.
class FV(Fisher):
    def __init__(self,*a,pools=('all','y','ctr','meta'),power=.5,smooth=1.,**kw):
        super().__init__(*a,**kw)
        self.pools=pools
        self.power=power
        self.smooth=smooth
    def encode(self,path):
        x,pos=self.extractor(path)
        z=x@self.W
        z-=self.mu@self.W
        k,d=self.u.shape
        del x
        meta='meta' in self.pools
        hor='y' in self.pools
        center='ctr' in self.pools or 'central' in self.pools
        n=len(z)
        if meta:
            # position and squared position, plus extra channels
            M=pos.copy(); M[:,:2]=3.65*(M[:,:2]-.5)
            M[:,0]=2.*np.abs(M[:,0])-1.6
            z=np.hstack([z,M])
        dz=z.shape[1]
        x2=np.hstack([z,z*z])
        stats=np.zeros(((3 if hor else 1)*(2 if center else 1),k,2*dz+1),'f')
        g=np.zeros(n,'i')
        if hor:g=(3*pos[:,1]).astype('i')
        if center:
            g*=2
            g+=((pos[:,0]-.5)**2+.72*(pos[:,1]-.5)**2>.092)
        w=self.w
        if meta:
            w=np.zeros((k,2*dz),'f'); w[:,:d]=self.w[:,:d]; w[:,dz:dz+d]=self.w[:,d:]
        for i in range(0,n,4096):
            x=x2[i:i+4096]
            p=x@w.T
            p+=self.b
            if self.smooth!=1.:p/=self.smooth
            lib.accumulate(len(x),dz,k,ptr(x),ptr(p),ptr(g[i:]),ptr(stats))
        out=[]
        for mode in self.pools:
            if mode in ('all','meta'):stat=stats.sum(0,keepdims=True)
            elif mode=='y':stat=stats.reshape(3,-1,k,2*dz+1).sum(1)
            elif mode in ('ctr','central'):
                stat=stats.reshape(-1,2,k,2*dz+1).sum(0)
                if mode=='central':stat=stat[:1]
            else:raise ValueError(mode)
            m=stat[:,:,2*dz:]
            if mode=='meta':
                # spatial pyramid-independent BoW / low-order statistics
                a=np.concatenate([m,stat[:,:,d:dz],.7071*(stat[:,:,dz+d:2*dz]-m)],axis=2)
            else:
                dx=stat[:,:,:d]-m*self.u
                dx2=stat[:,:,dz:dz+d]-m*(self.v+self.u*self.u)-2*self.u*dx
                a=np.concatenate([dx/np.sqrt(self.v),dx2*(.7071/self.v)],axis=2)
            a/=np.sqrt(self.pi[None,:,None])
            a=np.copysign(np.sqrt(np.abs(a)) if self.power==.5 else np.abs(a)**self.power,a)
            out.append(a.ravel())
        return out

class Gradient:
    def __init__(self,scales=range(-6,1),cell=4,blur=.65,mode=0):
        self.factors=[2**(s/2) for s in scales]
        self.cell=cell; self.blur=blur; self.mode=mode
    def __call__(self,path):
        return self.describe(read(path))
    def describe(self,img):
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        c=self.cell
        nmax=int(gray.size*sum(f*f for f in self.factors)/c**2)+128
        out=np.empty((nmax,128),'f'); pos=np.empty((nmax,3),'f'); meta=np.empty((nmax,4),'f')
        n=0
        for f in self.factors:
            im=resize(gray,f)
            if self.blur>0:im=cv2.GaussianBlur(im,(3,3),self.blur)
            h,w=im.shape
            m=lib.dsift(ptr(im),h,w,c,ptr(out[n:]),ptr(pos[n:]),self.mode)
            meta[n:n+m,:3]=pos[n:n+m]; meta[n:n+m,3]=(-np.log2(f/self.factors[-1])-.5)*1.8
            n+=m
        meta[:n,2]-=3.6
        return out[:n],meta[:n]

def window(arr,n=4):
    h,w=arr.shape[:2]
    return np.lib.stride_tricks.sliding_window_view(arr,(n,n),axis=(0,1)).reshape((h+1-n)*(w+1-n),-1)

class Coltex:
    # Spatial layout of the local mean color and texture strength in each patch
    def __init__(self,scales=range(-6,1),longside=102):
        self.factors=[2**(s/2)*longside/500 for s in scales]
    def __call__(self,path):
        a=read(path)
        a=resize(a,.64)
        lab=cv2.cvtColor(a,cv2.COLOR_BGR2LAB).astype('f')
        lab[:,:,0]*=.32
        mean_sq=np.dstack([lab,(lab*lab).sum(2)])
        xx=[];pp=[]
        for f in self.factors:
            im=resize(mean_sq,f/.64)
            h,w=im.shape[:2]
            if min(h,w)<4:continue
            im[:,:,3]=1.7*np.sqrt(np.maximum(im[:,:,3]-(im[:,:,:3]**2).sum(2),0))
            x=window(im)
            pos=np.empty((len(x),4),'f')
            pos[:,0]=np.tile((np.arange(w-3)+2)/w,h-3)
            pos[:,1]=np.repeat((np.arange(h-3)+2)/h,w-3)
            pos[:,2]=np.log(1+x[:,48:].mean(1))*1.4-3
            pos[:,3]=(-np.log2(f/self.factors[-1])-.5)*1.8
            xx.append(x);pp.append(pos)
        return np.vstack(xx),np.vstack(pp)

class Local:
    def __init__(self,desc='texture',scales=range(-6,1),cell=4,blur=.55):
        self.factors=[2**(s/2) for s in scales]
        self.cell=cell; self.blur=blur; self.desc=desc
    def __call__(self,path):
        img=read(path)
        if self.desc=='texture':
            orig=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            fn=lib.binary_texture;d=240
        elif self.desc=='relations':
            orig=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
            fn=lib.relations;d=240
        elif self.desc=='joint':
            orig=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
            fn=lib.cgrad;d=192
        elif self.desc in ('large','double'):
            orig=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            fn=lib.stride_sift;d=128
        c=self.cell
        nmax=int(img.shape[0]*img.shape[1]*sum(f*f for f in self.factors)/c**2)+128
        if self.desc=='double':nmax*=2
        out=np.empty((nmax,d),'f'); pos=np.empty((nmax,3),'f'); meta=np.empty((nmax,4),'f')
        n=0
        for f in self.factors:
            im=resize(orig,f)
            if self.blur>0:im=cv2.GaussianBlur(im,(3,3),self.blur)
            h,w=im.shape[:2]
            m=fn(ptr(im),h,w,c,ptr(out[n:]),ptr(pos[n:]),int(self.desc=='double'))
            meta[n:n+m,:3]=pos[n:n+m];meta[n:n+m,3]=(-np.log2(f/self.factors[-1])-.5)*1.8
            n+=m
        return out[:n],meta[:n]

class Opponent:
    def __init__(self,scales=range(-6,1),cell=5,blur=.60):
        self.factors=[2**(s/2) for s in scales]
        self.cell=cell;self.blur=blur
    def __call__(self,path):
        orig=cv2.cvtColor(read(path),cv2.COLOR_BGR2LAB)
        c=self.cell
        nmax=int(orig.shape[0]*orig.shape[1]*sum(f*f for f in self.factors)/c**2)+128
        out=np.empty((nmax,384),'f'); tmp=np.empty((nmax,128),'f')
        pos=np.empty((nmax,3),'f'); meta=np.empty((nmax,4),'f')
        n=0
        for f in self.factors:
            im=resize(orig,f)
            if self.blur>0:im=cv2.GaussianBlur(im,(3,3),self.blur)
            h,w=im.shape[:2]
            for j,x in enumerate(cv2.split(im)):
                m=lib.dsift(ptr(x),h,w,c,ptr(tmp),ptr(pos),1)
                out[n:n+m,128*j:128*j+128]=tmp[:m]*(1 if j==0 else .78)
                if j==0:meta[n:n+m,:3]=pos[:m]
            meta[n:n+m,3]=(-np.log2(f/self.factors[-1])-.5)*1.8
            n+=m
        meta[:n,2]-=3.74
        return out[:n],meta[:n]
