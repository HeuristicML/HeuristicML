from feat import *

def patches(im,levels=7):
    H,W=im.shape[:2]
    wh=np.maximum(4,np.rint((2.**(-.5*np.arange(levels)))[:,None]*np.array([W,H])*.305)).astype('i')
    counts=(wh[:,0]-1)*(wh[:,1]-1);n=counts.sum()
    s=np.empty((n,208),'f');l=np.empty((n,152),'f')
    start=0
    lab=cv.cvtColor(im,cv.COLOR_BGR2LAB)
    for (w,h),m in zip(wh,counts):
        sub=cv.resize(lab,(w*4,h*4),interpolation=cv.INTER_LINEAR if w*4>=W*.6 else cv.INTER_AREA)
        call(feat.auxiliary,4*w,4*h,sub,s[start:],l[start:]);start+=m
    return s,l,wh

def fit(paths,ks=160,kc=64):
    rng=np.random.RandomState(48231);m=min(len(paths),600)
    def sample(i):
        s,l,w=patches(imread(paths[i]))
        r=np.random.RandomState(i+23567);ix=r.choice(len(s),350)
        return s[ix],l[ix]
    with fut.ThreadPoolExecutor(4) as pool:
        X=list(pool.map(sample,rng.choice(len(paths),m,replace=False)))
    sift,lcs=map(np.concatenate,zip(*X));del X
    watch('patches',len(sift))
    with threadpool_limits(3):
        return [(d,k,fit_gmm(x,d,k,12)) for x,d,k in [(sift,64,ks),(lcs,32,kc)]]

class Plus:
    def __init__(self,vocab,grid=39):
        self.vocab=vocab;self.grid=grid;self.modes=[2,1]
        self.boxdims=[d*k*[1,5,8][m] for (d,k,v),m in zip(vocab,self.modes)]
        self.imdims=[d*k*8 for d,k,v in vocab]
        self.d=sum(self.boxdims);self.id=sum(self.imdims)
        self.local=threading.local()
        self.norms=[np.sqrt(np.float32([.32,.23,.21]))*NORM,np.sqrt(np.float32([.137,.103,.093]))*NORM]
    def encode(self,path,boxes,image=True):
        im=imread(path)
        H,W=im.shape[:2]
        s,l,wh=patches(im)
        nx=round(self.grid*W/max(H,W));ny=round(self.grid*H/max(H,W))
        ids=[]
        for w,h in wh:
            xs=np.arange(1,w)*nx//w+1;ys=np.arange(1,h)*ny//h+1
            ids.append((ys[:,None]*(nx+1)+xs).ravel())
        idx=np.concatenate(ids).astype('i')
        bi=(boxes[:,:4]*np.float32([nx/W,ny/H,nx/W,ny/H])).round().astype('i')
        bi[:,2:]=np.maximum(bi[:,2:],2);bi[:,:2]=np.minimum(bi[:,:2],bi[:,2:]-2)
        out=np.empty((len(boxes),self.d),np.int8);ctx=np.empty(self.id,np.int8) if image else None
        ix=jx=0
        size=(nx+1)*(ny+1)*max(d*k*2 for d,k,_ in self.vocab)
        if getattr(self.local,'size',0)<size:
            self.local.grid=np.empty(size,'f');self.local.size=size
        for i,((d,k,v),z) in enumerate(zip(self.vocab,[s,l])):
            call(feat.fisher,nx+1,ny+1,z.shape[1],d,k,v,len(z),z,idx,len(boxes),bi,self.modes[i],out[:,ix:],self.d,ctx[jx:] if image else None,self.norms[i],self.local.grid)
            ix+=self.boxdims[i];jx+=self.imdims[i]
        return out,ctx
