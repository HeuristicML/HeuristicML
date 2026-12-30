from pipeline import *
from scipy.ndimage import gaussian_filter

class Forest:
    def __init__(self):self.model=None
    def __del__(self):
        if self.model:lib.rffree(self.model)
    def bin(self,x):
        b=np.empty(x.shape,np.uint8)
        lib.rfbin(*b.shape,p(x),p(self.cuts),p(b))
        return b
    def fit(self,x,y,g,k=120,seed=3721,depth=16,leaf=20,mtry=15,sample=.72,bg=.14,weight=1.,center=.5,width=.10,bins=0):
        assert y.dtype==f32 and g.dtype==i32
        rng=np.random.default_rng(seed)
        idx=np.r_[rng.integers(len(x),size=30000),rng.choice(np.where(y>=center)[0],18000)]
        self.cuts=np.ascontiguousarray(np.percentile(x[idx],np.arange(1,256)*(100/256),axis=0).T,dtype=f32)
        b=self.bin(x)
        lib.rffit.restype=ct.c_void_p
        log('Forest',k,x.shape,'fg',np.sum(y>=.5))
        self.model=ct.c_void_p(lib.rffit(*b.shape,p(b),p(y),int(g.max())+1,p(g),k,seed,depth,leaf,mtry,F(sample),F(bg),F(weight),F(center),F(width),bins))
        log('trained forest');return self
    def predict(self,x,oob=None):
        y=np.empty(len(x),f32);b=self.bin(x)
        lib.rfpred(self.model,*b.shape,p(b),None if oob is None else p(oob),p(y));return y


def priortable(data):
    z=[];fold=[];hists=[]
    for i,a in enumerate(data.targets):
        b=a[a[:,5]==0];w,h=data.boxes[i][0,2:4]
        dx=b[:,2]-b[:,0];dy=b[:,3]-b[:,1]
        z.extend(np.stack([np.log(dx/dy),.5*np.log(areas(b)/(w*h)),np.abs((b[:,0]+b[:,2])/w-1),(b[:,1]+b[:,3])/(2*h),b[:,4]],axis=-1))
        fold.extend([data.folds[i]]*len(b))
    z=np.array(z);fold=np.array(fold)
    def logtable(q):
        return np.log(q/(q.max()+.00001)+.003)
    for fi in range(-1,max(fold)+1):
        rows=[]
        for c in range(20):
            s=z[(z[:,4]==c)&(fold!=fi)];n=len(s)
            if n<3:s=z[fold!=fi]
            a,l,x,y=s[:,:4].T
            def hist(v,u,r1,r2,s1,s2):
                p=np.histogram2d(v,u,bins=40,range=(r1,r2))[0]
                return gaussian_filter(p,(s1,s2),mode='nearest')
            p1=hist(a,l,(-2,2),(-3.75,0),2.1,3.25);p2=hist(x,y,(0,1),(0,1),6,4.25)
            rows.append(np.concatenate([logtable(p1.sum(1)),logtable(p1.sum(0)),logtable(p2.sum(1)),logtable(p2.sum(0)),logtable(p1).ravel(),logtable(p2).ravel(),[n,l.mean(),a.mean(),a.std()]]))
        hists.append(np.array(rows,f32))
    return hists

class Standard:
    def __init__(self):pass
    def fit(self,data,raw):
        g=np.stack([q[0] for q in raw[:data.n]])
        self.gmean=g.mean(0);self.gstd=g.std(0)+.001
        z=np.vstack([q[1][::10] for q in raw[:data.n]])
        self.rmean=z.mean(0,dtype=np.float64).astype(f32);self.rstd=z.std(0)+.0001
        self.std=z.sum(2).std(0)+.0001
        return self
    def apply(self,raw):
        glob,loc=raw
        g=(glob-self.gmean)/self.gstd
        x=loc-self.rmean
        return g[:,None],np.concatenate(((x.sum(2)/self.std)[:,:,None],x/self.rstd),axis=2)

class Features:
    def features(self,i):
        d=self.d;M=self.M
        b,o=d.P[i];h=d.hogs[i]
        g,q=self.scores(i)
        pr=self.priors[d.apply[i]+1]
        g=np.ascontiguousarray(g,f32);q=np.ascontiguousarray(q,f32)
        x=np.empty((20*M,224),f32);ij=np.empty((20*M,2),i32);nf=i32(0);nft=np.array([nf],i32)
        n=lib.makepairs(len(b),p(b),o.shape[1],p(o),len(h),p(h),q.shape[2],p(q),g.shape[1],p(g),p(pr),M,x.shape[1],p(x),p(ij),p(nft))
        assert nft[0]<=x.shape[1]
        return x[:n,:nft[0]],ij[:n]
    def rows(self,indices,train):
        # Allocate one contiguous array, avoiding duplicate copies of the
        # training set while concatenating across images.
        d=self.d
        sizes=[20*min(self.M,len(d.boxes[i])) for i in indices]
        offsets=np.cumsum([0]+sizes)
        dim=self.features(indices[0])[0].shape[1]
        X=np.empty((offsets[-1],dim),f32)
        pairs=np.empty((offsets[-1],2),i32)
        if train:y=np.empty(len(X),f32)
        def f(j):
            i=indices[j]
            sl=slice(offsets[j],offsets[j+1])
            x,ij=self.features(i)
            X[sl]=x;pairs[sl]=ij
            if train:
                a=d.targets[i]
                q=iou(d.boxes[i][ij[:,0],None,:],a[None,:,:]);q*=ij[:,1,None]==a[None,:,4]
                t=q.max(1,initial=0)
                if len(a):t[(t>.45)&(a[q.argmax(1),5]>0)]=-1
                y[sl]=t
        for _ in parallel(f,range(len(indices))):pass
        if train:
            return X,y,np.repeat(np.arange(d.n,dtype=i32),sizes),pairs
        return X,pairs,offsets
    def trdata(self):
        return self.rows(range(self.d.n),True)
    def tedata(self):
        return self.rows(range(self.d.n,len(self.d.files)),False)

class MultiFeatures(Features):
    def __init__(self,d,raws,M=20,weights=(1.,.62),gw=(1.,.72)):
        self.M=M;self.d=d;self.raws=raws
        self.priors=priortable(d)
        self.stds=[Standard().fit(d,r) for r in raws]
        self.weights=np.asarray(weights,f32);self.gw=np.asarray(gw,f32)
        self.sg=1.;self.sl=1.
        sample=[self.scores(i) for i in range(0,d.n,13)]
        self.sg=np.mean(np.vstack([a[:,0] for a,b in sample]).std(0))
        self.sl=np.mean(np.vstack([b[:,:,0] for a,b in sample]).std(0))
    def scores(self,i):
        g,z=zip(*(s.apply(r[i]) for s,r in zip(self.stds,self.raws)))
        glob=sum(q*v for q,v in zip(self.gw,g))/self.sg
        local=sum(q*v[:,:,:1] for q,v in zip(self.weights,z))/self.sl
        return np.concatenate((glob,*g),axis=-1),np.concatenate((local,*z),axis=-1)
