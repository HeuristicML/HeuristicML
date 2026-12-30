from base import *
import scipy.linalg as la

SHAPES=[(4,14),(6,12),(7,10),(9,9),(10,7),(12,6),(15,5)]
R=np.array([np.log(w/h) for w,h in SHAPES])

def hog(im,bin,W,H,pad=2):
    # leave room for SIMD block at end of last row
    data=np.empty((4+H+2*pad,W+2*pad,20),np.uint8)
    lib.hogdesc(im.shape[1],im.shape[0],p(im),F(bin),W,H,pad,p(data))
    return data[:-4]

def pyrlayer(img,bin):
    h,w=img.shape[:2]
    W,H=round(w/bin),round(h/bin)
    if bin>7.2:
        a,b=int(w*6/bin+.5),int(h*6/bin+.5)
        im=cv2.resize(img,(a,b),interpolation=cv2.INTER_AREA)
        step=6.
    else:im=img;step=bin
    return hog(im,step,W,H)

def hogpos(img,a,wh):
    W,H=wh;h,w=img.shape[:2]
    # warp binned to the template plus context
    l,t,r,b=map(float,a[:4]);sx=(r-l)/W;sy=(b-t)/H
    x,y,u,v=round(l-2*sx),round(t-2*sy),round(r+2*sx),round(b+2*sy)
    roi=img[max(y,0):min(v,h),max(x,0):min(u,w)]
    if x<0 or y<0 or u>w or v>h:
        roi=cv2.copyMakeBorder(roi,max(-y,0),max(v-h,0),max(-x,0),max(u-w,0),cv2.BORDER_REPLICATE)
    im=cv2.resize(roi,(6*(W+4),6*(H+4)),interpolation=cv2.INTER_LINEAR if max(sx,sy)<8 else cv2.INTER_AREA)
    q=hog(im,6,W+4,H+4,pad=0)[1:-1,1:-1].copy()
    return q

def prepare(files,nneg=14):
    def sample(idx):
        fn=files[idx];img=load(fn);w,h,obj=read_ann(fn)
        rng=np.random.default_rng(1357+idx)
        pos=[];neg=[]
        # Random windows for the generative covariance model.
        layers=[pyrlayer(img,rng.uniform(4.3,6.9)),pyrlayer(img,np.exp(rng.uniform(np.log(7.),np.log(max(min(w,h)/16,7.1)))))]
        for j,wh in enumerate(SHAPES):
            W,H=wh
            for a in obj:
                sx,sy=a[2]-a[0],a[3]-a[1];ratio=np.log(sx/sy)
                if abs(ratio-R[j])>.53 or sx*sy<540:continue
                pos.append((j,int(a[4]),idx,ratio,hogpos(img,a,wh)))
            z=np.empty((nneg,H+2,W+2,20),np.uint8)
            for i in range(nneg):
                f=layers[i%2];lx=f.shape[1]-W-1;ly=f.shape[0]-H-1
                if lx<=0 or ly<=0:z[i].fill(0);continue
                x=int(rng.integers(0,lx));y=int(rng.integers(0,ly))
                z[i]=f[y:y+H+2,x:x+W+2]
            neg.append(z)
        return pos,neg
    allpos=[[] for _ in SHAPES];allneg=[[] for _ in SHAPES]
    for pos,neg in parallel(sample,range(len(files))):
        for j,a in enumerate(neg):allneg[j].append(a)
        for q in pos:allpos[q[0]].append(q[1:])
    data=[]
    for ps,ng in zip(allpos,allneg):
        cl,idx,rat,x=zip(*ps)
        data.append((np.array(cl),np.array(idx),np.array(rat),np.stack(x),np.concatenate(ng)))
    return data

def channel_weights(signed=.5):
    w=np.ones(20,f32)/120
    w[9:18]*=signed*2;w[18]=.65/100;w[19]=.4/240
    perm=np.r_[0,8:0:-1,9,17:9:-1,18,19]
    sign=np.ones(20,f32);sign[9]=-1
    return w,perm,sign

def eigsplit(x,flip,weight):
    # Power iteration for the main axis of weighted flips-only
    # differences, followed by hard assignment to two opposite centers
    # and recomputing the direction from the assigned examples.
    dx=x-flip
    pm=np.ones(len(x),f32)
    d=dx.T@weight
    for i in range(9):
        t=dx@d
        pm=np.where(t<0,-1.,1.).astype(f32)
        d=dx.T@(weight*(t if i<6 else pm))
        d/=np.linalg.norm(d)+1.e-8
    return pm

def tdata(q,ratio,mask,alpha,signed):
    label,ids,r,x,z=q
    n,h,w,_=z.shape
    d=h*w*20
    wt,perm,sign=channel_weights(signed);qwt=np.tile(wt,h*w)
    def tofloat(a):
        x=a.astype(f32);x[...,9:18]-=128.;x*=wt;return x
    def flip(a):
        return np.ascontiguousarray(a[:,:,::-1,:][...,perm]*sign)
    # center HOG, estimate negative covariance
    z=tofloat(z)
    m=z.mean(0,keepdims=True);m=(m+flip(m))*.5
    z=(z-m).reshape(n,d)
    perm1=np.arange(d).reshape(h,w,20)[:,::-1,:][:,:,perm].ravel()
    sign1=np.tile(sign,h*w)
    cov=z.T@z;cf=cov[perm1][:,perm1]
    cov+=cf*sign1[:,None]*sign1[None,:];cov/=2*n
    np.fill_diagonal(cov,cov.diagonal()+alpha)
    cho=la.cho_factor(cov,overwrite_a=True,check_finite=False)
    xp=tofloat(x)-m;xm=flip(xp).reshape(-1,d);xp=xp.reshape(-1,d)
    return (cho,m.ravel(),qwt,z,xp,xm,r,label,ids)

def construct(args,ratio,mask,cap,asym):
    cho,m,qwt,z,xp,xm,r,label,ids=args
    keep=mask[ids]
    d=len(m)
    rem=np.abs(r-ratio);weight=np.exp(-.5*(rem/.246)**2).astype(f32)
    sets=[]
    for c in range(20):
        ok=(label==c)&keep
        u=weight[ok]
        count=u.sum();
        if count<min(49,max(18.,sum(mask)*.0098)): continue
        quality=count**.86
        a=xp[ok];b=xm[ok]
        w=u/count
        pm=eigsplit(a,b,w)
        mid=w@((a+b)*.5);dif=(w*pm)@((a-b)*.5)
        # prefer to split when mean difference is large relative to sampling noise
        noise=(((a-b)**2).sum(1)*w*w).sum()*.25
        ratio2=np.sqrt(np.dot(dif,dif)/(noise+.01))
        split=asym*min(1.,max(0.,ratio2-1.05))
        sets.append((quality,c,mid,dif*split,ratio2,a,b,w))
    capacity=cap*16
    if not len(sets):return None
    sets=sorted(sets,key=lambda g:-g[0])[:capacity]
    ranks=np.argsort([-v[4] for v in sets]);use=set(ranks[:capacity-len(sets)])
    means=[];labs=[]
    for i,(q,c,mid,dif,g,a,b,w) in enumerate(sets):
        if i in use and g>1.20 and asym>0:
            mm=np.stack((mid+dif,mid-dif))
        else:mm=mid[None]
        means.extend(mm);labs.extend([c]*len(mm))
    W=la.cho_solve(cho,np.array(means,f32).T,check_finite=False)
    s=z@W
    scale=s.std(axis=0)
    # partial adjustment for differing tail heaviness
    qq=np.partition(s,-max(6,len(z)//1000),axis=0)[-max(6,len(z)//1000)]
    scale=.57*scale+.43*np.maximum(scale*.7,qq/3.09)
    W=W/scale
    mu=m/qwt;mu=mu.reshape(-1,20);mu[:,9:18]+=128.
    W*=qwt[:,None]
    # int8 template, with bias for the HOG mean
    mx=np.abs(W).max(0)/124
    iw=np.round(W/mx).clip(-127,127).astype(np.int8)
    b=-(mu.ravel()@iw)*mx
    return np.array(labs,i32),iw,mx,b

class Bank:
    def __init__(self):
        self.tpl=[];self.cl=[]
    def add(self,shape,model):
        if model is None:return
        cl,iw,s,b=model;d=iw.shape[0];start=len(self.cl);self.cl.extend(cl)
        for i in range(0,len(s),16):
            n=min(len(s)-i,16)
            wei=np.zeros((d//4,16,4),np.int8);u=np.zeros(16,f32);v=np.full(16,-1e5,f32)
            wei[:,:n]=iw[:,i:i+n].reshape(-1,4,n).transpose(0,2,1);u[:n]=s[i:i+n];v[:n]=b[i:i+n]
            self.tpl.append((shape,start+i,wei,u,v))
    def detect(self,img,step=5.3,interval=4.75,low=2.86,keep=24,thr=.48):
        h,w=img.shape[:2];r=step;data=[];tmp=np.empty((8192,6),f32)
        while r*6.4<max(h,w):
            f=pyrlayer(img,r);H,W=f.shape[:2]
            for (u,v),st,a,b,c in self.tpl:
                if W<u+2 or H<v+2:continue
                n=lib.hogslide(W,H,u+2,v+2,2,p(f),p(a),p(b),p(c),F(low),p(tmp),len(tmp))
                if n:
                    z=tmp[:n].copy();z[:,5]+=st;z[:,:4]*=r
                    data.append(z)
            r*=2**(1/interval)
        if not data:return tmp[:0]
        det=np.concatenate(data)
        det[:,0:4:2]=det[:,0:4:2].clip(0,w);det[:,1:4:2]=det[:,1:4:2].clip(0,h)
        det[:,4]+=.89*np.log(np.sqrt(areas(det))/110)
        cl=np.asarray(self.cl,i32)
        out=np.empty((keep*20,6),f32)
        n=lib.hognms(len(det),p(det),20,p(cl),keep,F(thr),p(out))
        out[:n,5]=cl[out[:n,5].astype(int)]
        return out[:n]

def trainhog(files,data,folds,alpha=.32,signed=.69,asym=.88,caps=(1,1,2,2,2,1,1)):
    masks=[np.ones(len(files),bool)]+[folds!=j for j in range(folds.max()+1)]
    banks=[Bank() for _ in masks]
    for j,q in enumerate(data):
        with threadpool_limits(4):det=tdata(q,R[j],None,alpha,signed)
        for model,bank in zip(parallel(lambda mask:construct(det,R[j],mask,caps[j],asym),masks),banks):
            bank.add(SHAPES[j],model)
    log('hog templates',list(map(lambda b:len(b.cl),banks)))
    return banks
