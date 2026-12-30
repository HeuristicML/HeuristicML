from base import *

def dsift(img, bmin=4, nscale=7, dense=2,color=False):
    h,w=img.shape[:2]
    sizes=[]
    for j in range(nscale):
        st=4 if j<dense else 2
        r=4/bmin * 2**(-.5*j)
        W,H=max(8,round(w*r/st)*st),max(8,round(h*r/st)*st)
        if min(W,H)>=12:sizes.append((W,H,st))
    nmax=sum((W//s)*(H//s) for W,H,s in sizes)
    desc=np.empty((nmax,160 if color==2 else 128),f32)
    xy=np.empty((nmax,2),f32)
    offset=0
    for W,H,st in sizes:
        im=img if (w==W and h==H) else cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA if W<w*.8 else cv2.INTER_LINEAR)
        if color:
            im=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
            method=lib.texture if color==2 else lib.colors
        else:
            im=cv2.GaussianBlur(im,(3,3),.7)
            method=lib.sift
        n=method(W,H,p(im),st,p(desc[offset:]),p(xy[offset:]))
        offset+=n
    return desc[:offset],xy[:offset]

def mirrorpca(data,flip,d,reg=.005):
    n,di=data.shape
    # explicit bases for reflection-even and reflection-odd subspaces
    ii=np.arange(di)
    m=(data.mean(0)+data.mean(0)[flip])/2
    cov=data.T@data/n-np.outer(m,m)
    cov=(cov+cov[flip][:,flip])*.5
    parts=[]
    for sign in (1,-1):
        keep=ii<=flip if sign==1 else ii<flip
        q=np.eye(di)[:,keep]+sign*np.eye(di)[:,flip[keep]]
        q/=np.linalg.norm(q,axis=0)
        val,u=np.linalg.eigh(q.T@cov@q)
        parts+=list(zip(val,(q@u).T,[sign]*len(val)))
    parts.sort(key=lambda v:-v[0]);parts=parts[:d]
    val,proj,sign=map(np.array,zip(*parts))
    proj=proj.T/np.sqrt(val+reg*val[0]);proj=np.ascontiguousarray(proj,dtype=f32)
    return np.ascontiguousarray(m@proj,dtype=f32),proj,np.array(sign,dtype=f32)

def gmm_params(mu,sigma,pri):
    coeff=np.ascontiguousarray(np.hstack([mu/sigma,-.5/sigma]).T,dtype=f32)
    bias=np.log(pri)-.5*np.sum(np.log(sigma)+mu**2/sigma,axis=1)
    return coeff,bias.astype(f32)

def fitmix(x,sign,k,rng,km=7,it=16):
    # K-means followed by EM in reflection pairs. Diagonal covariance
    n,d=x.shape; h=k//2
    npairs=np.arange(k)^h if k&(k-1)==0 else (np.arange(k)+h)%k
    idx=rng.choice(n,h,replace=False)
    mu=np.concatenate((x[idx],x[idx]*sign))
    sigma=np.ones_like(mu);pri=np.ones(k,f32)/k
    def estep(x):
        sx=np.hstack([x,x*x]); xt=np.hstack([np.ones((len(x),1),f32),sx])
        w=sx@coeff; w+=bias;mx=w.max(1)
        w-=mx[:,None]
        if is_km:
            imax=np.argmax(w,1);w.fill(0);w[np.arange(len(w)),imax]=1
        else:
            np.exp(w,out=w);s=w.sum(1);w/=s[:,None];mx+=np.log(s)
        return w.T@xt,mx.sum()
    parts=np.array_split(x,max(4,int(np.ceil(n/17000/4))*4))
    for j in range(km+it):
        is_km=j<km
        coeff,bias=gmm_params(mu,sigma,pri)
        stats,prob=zip(*parallel(estep,parts));a=np.sum(stats,axis=0,dtype=np.float64)
        a+=a[npairs]*np.r_[1,sign,np.ones(d)][None,:]
        counts=a[:,:1].copy(); low=counts.ravel()<=4
        a/=np.maximum(counts,1.)
        total=counts[:,0]
        mu=a[:,1:d+1].astype(f32)
        if not is_km:
            sigma=np.maximum(a[:,d+1:]-mu**2,.032).astype(f32)
            pri=(np.maximum(total,5)/(n*2)).astype(f32)
        if low.any():
            new=rng.choice(n,h,replace=False);mu[low]=np.vstack([x[new],x[new]*sign])[low];sigma[low]=1.
        if j==km-1 or j==km+it-1:
            log('Mix',j,'likelihood',round(sum(prob)/n,3),np.round([pri.min(),pri.max()],5))
    return mu,sigma,pri

# Each component has a partner indexed K/2 positions away. Reflection
# negates only the odd PCA coordinates. In the partners' sufficient
# statistics this sign multiplies the first moments, not the squared
# moments. This is why the power-normalized feature of bin i can be
# combined exactly with that of its reflection using a signed permutation.
# This symmetry is at descriptor / spatial pooling level; it doesn't
# require a second pass over the pixels.
class Codebook:
    def __init__(self):
        self.grid=6
        self.temp=1.
        self.dkw={}
    @property
    def dim(self):return self.mu.size
    def desc(self,img):return dsift(img,**self.dkw)
    def fit(self,files,k=64,d=64,ns=512,num=768,seed=315,**mkw):
        assert d in (32,48,64,80,96) and k%2==0
        rng=np.random.default_rng(seed)
        fs=rng.choice(files,min(ns,len(files)),replace=False)
        def sample(pair):
            i,fn=pair
            x,_=self.desc(load(fn))
            idx=np.random.default_rng(seed+i).choice(len(x),min(num,len(x)),replace=False)
            return x[idx]
        x=np.vstack(list(parallel(sample,enumerate(fs))))
        log('Fit vocab',x.shape)
        perm=np.arange(128).reshape(4,4,8)[:,::-1,:][:,:,[4,3,2,1,0,7,6,5]].ravel()
        if self.dkw.get("color"):perm=np.arange(128).reshape(4,4,8)[:,::-1,:].ravel()
        if self.dkw.get("color")==2:perm=np.arange(160).reshape(4,4,10)[:,::-1,:][:,:,[0,5,4,3,2,1,6,7,8,9]].ravel()
        self.mean,self.proj,sgn=mirrorpca(x,perm,d)
        self.sign=np.r_[sgn,np.ones(d,f32)]
        x=x@self.proj; x-=self.mean
        self.mu,var,self.pri=fitmix(x,sgn,k,rng,**mkw)
        self.isd=1/np.sqrt(var);self.pr=(k*self.pri)**(-.5)
        self.cf,self.bias=gmm_params(self.mu,var,self.pri)
        return self
    def encode(self,x,xy):
        n=len(x);k,d=self.mu.shape
        feat=np.empty((n,d),f32); codes=np.empty((n,6),f32)
        lib.encode(n,x.shape[1],d,k,p(x),p(xy),p(self.mean),p(self.proj),p(self.cf),p(self.bias),p(feat),p(codes),F(self.temp))
        return feat,codes
    def pool(self,encoded,w,h,boxes,spm=((1,1),(2,2),'ring')):
        feat,codes=encoded
        k,d=self.mu.shape
        L,H=max(2,round(w/self.grid)),max(2,round(h/self.grid))
        bins,offsets=mkbins(w,h,L,H,boxes,spm)
        out=np.empty((len(boxes),self.dim*offsets[-1]),f32)
        lib.scorefv(len(feat),d,k,p(feat),p(codes),L,H,bins.size//9,p(bins),p(self.mu),p(self.isd),p(self.pr),p(self.sign),0,0,None,None,None,p(out))
        for start,end in zip(offsets,offsets[1:]):
            lib.normalize(len(out),out.shape[1],self.dim*(end-start),p(out[0,self.dim*start:]))
        return out
    def score(self,encoded,w,h,boxes,spm,weights):
        feat,codes=encoded
        k,d=self.mu.shape
        L,H=max(2,round(w/self.grid)),max(2,round(h/self.grid))
        bins,offsets=mkbins(w,h,L,H,boxes,spm)
        out=np.zeros((len(boxes),offsets[-1],20),f32)
        norms=np.zeros(out.shape[:2],f32)
        globalfv=np.empty((offsets[-1],self.dim),f32)
        lib.scorefv(len(feat),d,k,p(feat),p(codes),L,H,bins.size//9,p(bins),p(self.mu),p(self.isd),p(self.pr),p(self.sign),offsets[-1],offsets[-1],p(weights),p(out),p(norms),p(globalfv))
        scores=[]
        for i,j in zip(offsets,offsets[1:]):
            denom=np.sqrt(norms[:,i:j].sum(1)+1.e-8)
            globalfv[i:j]/=denom[0]
            scores.append(out[:,i:j].sum(1)/denom[:,None])
        return globalfv.ravel(),np.stack(scores,axis=2)
    def extract(self,img,boxes,**kw):
        h,w=img.shape[:2]
        z=self.encode(*self.desc(img))
        return self.pool(z,w,h,boxes,**kw)

def mkbins(w,h,L,H,boxes,spm):
    l,t,r,b=(boxes[:,:4]*[L/w,H/h,L/w,H/h]).T
    ww=r-l;hh=b-t
    def corners(l,t,r,b):
        x=np.rint(l).clip(0,L-1);y=np.rint(t).clip(0,H-1)
        u=np.rint(r).clip(x+1,L);v=np.rint(b).clip(y+1,H)
        return np.stack([x+y*(L+1),u+y*(L+1),x+v*(L+1),u+v*(L+1)],axis=1)
    nb=sum(a[0]*a[1] if isinstance(a,tuple) else 1 for a in spm)
    bins=np.zeros((len(boxes),nb,9),i32)
    pos=np.arange(len(boxes))*nb
    offset=0; offsets=[0]
    for v in spm:
        if v=='ring':
            bins[:,offset,:4]=corners(l-.27*ww,t-.27*hh,r+.27*ww,b+.27*hh)
            bins[:,offset,4:8]=corners(l,t,r,b)
            bins[:,offset,8]=pos+offset;offset+=1
        else:
            x,y=v;dx=ww/x;dy=hh/y
            for j in range(y):
                for i in range(x):
                    bins[:,offset,:4]=corners(l+i*dx,t+j*dy,l+(i+1)*dx,t+(j+1)*dy)
                    bins[:,offset,8]=pos+offset+(x-1-2*i);offset+=1
        offsets.append(offset)
    return bins,offsets
