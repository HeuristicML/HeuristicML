from fisher import *
lib.dense_color.argtypes=[ptr,c_int,c_int,c_int,c_int,ptr]
lib.dense_color.restype=None
for f in (lib.dense_hog,lib.dense_texture):
    f.argtypes=lib.dense_color.argtypes
    f.restype=None

def dense_lab(im,cell,B=3):
    H,W=im.shape[:2];ny=H//cell;nx=W//cell
    n=(nx-B+1)*(ny-B+1)
    out=np.empty((n,B*B*12+4),'f')
    assert im.dtype==np.float32 and im.flags.c_contiguous
    lib.dense_color(im.ctypes.data,H,W,cell,B,out.ctypes.data)
    return out

def flip_index(mode='sift',B=3):
    if mode=='hog':
        return np.arange(B*B*12).reshape(B,B,12)[:,::-1][:,:,[0,7,6,5,4,3,2,1,9,8,10,11]].ravel()
    if mode=='lab':
        return np.arange(B*B*12).reshape(B,B,12)[:,::-1][:,:,[0,1,2,3,4,5,6,9,8,7,10,11]].ravel()
    if mode=='opp':
        return np.arange(384).reshape(3,4,4,8)[:,:,::-1][:,:,:,[4,3,2,1,0,7,6,5]].ravel()
    return np.arange(128).reshape(4,4,8)[:,::-1][:,:,[4,3,2,1,0,7,6,5]].ravel()

def describe2(path,mode,cell=5,B=3,**kw):
    im=image(path)
    if mode=='lab':
        lab=cv2.cvtColor(im,cv2.COLOR_BGR2Lab)
        raw=np.concatenate([dense_lab(a,cell,B) for a in pyramid(lab,cell=cell,**kw)])
        return raw[:,:-4],raw[:,-4:]
    if mode=='opp':
        # linear opponent channels
        im=cv2.transform(im.astype('f'),np.array([[.33333,.33333,.33333],[0,-1.,1.],[-1.,.5,.5]],'f'))
        a,b,c=[np.concatenate([dense(v,cell) for v in pyramid(x,cell=cell,**kw)]) for x in cv2.split(im)]
        x=np.concatenate([a[:,:128],.75*b[:,:128],.75*c[:,:128]],axis=1)
        return x,a[:,128:]
    if mode in ('hog','texture'):
        if mode=='texture':im=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
        func=lib.dense_hog if mode=='hog' else lib.dense_texture
        L=[]
        for v in pyramid(im,cell=cell,low=max(B,6),**kw):
            h,w=v.shape[:2];n=(h//cell-B+1)*(w//cell-B+1)
            z=np.empty((n,B*B*(12 if mode=='hog' else 72)+4),'f')
            func(v.ctypes.data,h,w,cell,B,z.ctypes.data)
            L.append(z)
        raw=np.concatenate(L);return raw[:,:-4],raw[:,-4:]
    x=im if mode=='max' else cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    raw=np.concatenate([dense(a,cell) for a in pyramid(x,cell=cell,**kw)])
    return raw[:,:128],raw[:,128:]

def location(h):
    x,y,c,s=h.T
    return np.stack([np.abs(x-.5),y,c,np.log(s)],axis=1)

def sample_set(files,func,nsample,nimages,seed,workers):
    nimages=min(len(files),nimages)
    items=np.random.default_rng(seed).permutation(files)[:nimages]
    def sample(args):
        i,path=args;x,h=func(path)
        a=np.random.default_rng(i+seed).choice(len(x),nsample//nimages)
        return x[a],h[a]
    with ThreadPoolExecutor(workers) as p:
        return [np.concatenate(b) for b in zip(*p.map(sample,enumerate(items)))]

def run(name,mode='max',k=256,d=64,B=3,regions=2,samples=175000,nimages=820,workers=4,files=None,seed=1348,
        flip=True,loc=True,expo=0.,scale=.55,**kw):
    if files is None:files=image_files()
    func=lambda p:describe2(p,mode,B=B,**kw)
    log(name,'mixture',mode,k,d,len(files),kw)
    x,h=sample_set(files,func,samples,nimages,seed,workers)
    pca=train_pca(x,d-4 if loc else d,expo)
    Z=proj(x,pca); del x
    Q=pca[1];M=pca[0]@Q
    if flip:
        Q=np.concatenate([Q,Q[flip_index(mode,B)]],axis=1)
    if loc:
        coords=location(h);mu=coords.mean(axis=0)
        rho=Z.std()/coords.std(axis=0)
        Z=np.concatenate([Z,(coords-mu)*rho],axis=-1)
    m,v,w=mix=gmm(Z,k,seed=seed)
    P,bias=logits(*mix)
    feats=np.empty((regions,len(files),k*d*2),'f')
    hist=np.empty((len(files),regions*k),'f')
    def one(kfile):
        i,path=kfile
        x,info=func(path)
        y=x@Q
        if flip:
            f=y.shape[1]//2
            y=np.concatenate([y[:,:f],y[:,f:]])
        y-=M
        if loc:
            c=(location(info)-mu)*rho
            y=np.concatenate([y,np.tile(c,(1+int(flip),1))],axis=-1)
        masks=spatial(info,regions) if mode!='lab' else spatial(np.maximum(info,[0,0,3.,0]).astype('f'),regions)
        masks*=(info[:,3:]**scale)
        if flip:masks=np.concatenate([masks,masks])
        sums,n=pool(y,masks,P,bias)
        feats[:,i]=vectors(sums,n,*mix)
        hist[i]=np.sqrt(n.ravel())
        if i%1000==0:log('encoded',i,len(x))
    with threadpool_limits(1),ThreadPoolExecutor(workers) as pool_:
        list(pool_.map(one,enumerate(files)))
    log('gram')
    for r in range(regions):
        g=gram(feats[r]);save(name+str(r),g);log(name,r,g.shape)
    save(name+'h',gram(hist))
    log('done',name)

def primary():
    run('lab',mode='lab',cell=6,sigma=.45,k=192,d=40,flip=False)
    run('max',mode='max',cell=5,sigma=.87,k=288,d=80,start=.93)
    run('opp',mode='opp',cell=5,sigma=.73,k=224,d=80,start=.82,flip=False)
