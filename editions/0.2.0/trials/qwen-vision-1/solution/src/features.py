import os, cv2, numpy as np, json, time
from sklearn.cluster import MiniBatchKMeans
cv2.setNumThreads(4)

def load_img(path, maxside=384):
    im = cv2.imread(path)
    if im is None:
        im = np.zeros((64,64,3), np.uint8)
    h,w = im.shape[:2]
    s = maxside/max(h,w)
    if s < 1:
        im = cv2.resize(im, (max(1,int(w*s)), max(1,int(h*s))), interpolation=cv2.INTER_AREA)
    return im

_sift = cv2.SIFT_create(nfeatures=500, contrastThreshold=0.04)

def sift_desc(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    k, d = _sift.detectAndCompute(g, None)
    if d is None or len(d)==0:
        return np.zeros((0,128),np.float32), np.zeros((0,2),np.float32)
    # rootSIFT
    d = d / (d.sum(axis=1, keepdims=True)+1e-7)
    d = np.sqrt(d)
    pts = np.array([kp.pt for kp in k], np.float32)
    return d.astype(np.float32), pts

def color_feat(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h,w = hsv.shape[:2]
    feats=[]
    # global HSV hist
    hist = cv2.calcHist([hsv],[0,1,2],None,[12,6,6],[0,180,0,256,0,256]).ravel()
    feats.append(hist/(hist.sum()+1e-7))
    # 3x3 grid color moments in LAB
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    for gy in range(3):
        for gx in range(3):
            cell = lab[gy*h//3:(gy+1)*h//3, gx*w//3:(gx+1)*w//3]
            m = cell.reshape(-1,3).mean(0); s = cell.reshape(-1,3).std(0)
            feats.append(np.concatenate([m/255.0, s/128.0]))
    return np.concatenate(feats).astype(np.float32)

def hog_feat(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g,(256,256))
    # gradient histograms on 8x8 cells with 2x2 block normalization (manual, fast)
    gx = cv2.Sobel(g, cv2.CV_32F,1,0,ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F,0,1,ksize=3)
    mag = np.sqrt(gx*gx+gy*gy)
    ang = (np.arctan2(gy,gx)+np.pi)  # 0..2pi
    nb=9; cs=32; nc=8
    ori = (ang/(2*np.pi)*nb).astype(np.int32)%nb
    cells=np.zeros((nc,nc,nb),np.float32)
    for cy in range(nc):
        for cx in range(nc):
            m=mag[cy*cs:(cy+1)*cs, cx*cs:(cx+1)*cs].ravel()
            o=ori[cy*cs:(cy+1)*cs, cx*cs:(cx+1)*cs].ravel()
            cells[cy,cx]=np.bincount(o,weights=m,minlength=nb)
    # block normalize 2x2
    out=[]
    for by in range(nc-1):
        for bx in range(nc-1):
            b=cells[by:by+2,bx:bx+2].ravel()
            b=b/(np.linalg.norm(b)+1e-6)
            out.append(b)
    return np.concatenate(out).astype(np.float32)

def lbp_feat(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g,(128,128))
    # simple LBP 8 neighbors
    c=g[1:-1,1:-1].astype(np.int16)
    code=np.zeros(c.shape,np.uint8)
    shifts=[(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    for i,(dy,dx) in enumerate(shifts):
        nb=g[1+dy:g.shape[0]-1+dy, 1+dx:g.shape[1]-1+dx].astype(np.int16)
        code |= ((nb>=c).astype(np.uint8)<<i)
    h,w=g.shape[:2]
    feats=[]
    for gy in range(2):
        for gx in range(2):
            cell=code[gy*(h-2)//2:(gy+1)*(h-2)//2, gx*(w-2)//2:(gx+1)*(w-2)//2]
            hist=np.bincount(cell.ravel(),minlength=256).astype(np.float32)
            hist/=hist.sum()+1e-7
            feats.append(hist)
    return np.concatenate(feats).astype(np.float32)

def extract_all(imgdir, maxside=384, use_lbp=True):
    fs = sorted(os.listdir(imgdir), key=lambda x:int(x.split('.')[0]))
    descs=[]; pts=[]; colors=[]; hogs=[]; lbps=[]; sizes=[]
    t=time.time()
    for idx,f in enumerate(fs):
        im = load_img(os.path.join(imgdir,f), maxside)
        d,p = sift_desc(im)
        descs.append(d); pts.append(p)
        colors.append(color_feat(im))
        hogs.append(hog_feat(im))
        if use_lbp: lbps.append(lbp_feat(im))
        sizes.append(im.shape[:2])
        if (idx+1)%1000==0:
            print(f'extract {idx+1}/{len(fs)} {time.time()-t:.1f}s', flush=True)
    return descs, pts, np.array(colors), np.array(hogs), (np.array(lbps) if use_lbp else None), sizes

def build_vocab(descs, k=1024, sample=200000, seed=0):
    all_d=[]
    for d in descs:
        if len(d): all_d.append(d)
    D=np.concatenate(all_d)
    if len(D)>sample:
        rng=np.random.RandomState(seed)
        D=D[rng.choice(len(D),sample,replace=False)]
    km=MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3, max_iter=100)
    km.fit(D)
    return km.cluster_centers_.astype(np.float32)

def bow_feat(descs, pts, sizes, centers, levels=(0,1)):
    n=len(descs); k=len(centers)
    ncell=sum(4**l for l in levels)
    out=np.zeros((n,k*ncell),np.float32)
    for i,(d,p) in enumerate(zip(descs,pts)):
        if len(d)==0: continue
        h,w=sizes[i]
        # assign via BLAS
        sim = d @ centers.T
        lab = sim.argmax(1)
        x=np.clip((p[:,0]/w*2).astype(int),0,1)
        y=np.clip((p[:,1]/h*2).astype(int),0,1)
        off=0
        for l in levels:
            if l==0:
                out[i,off:off+k]=np.bincount(lab,minlength=k)
                off+=k
            else:
                cell=y*2+x
                for c in range(4):
                    m=cell==c
                    if m.any():
                        out[i,off+c*k:off+(c+1)*k]=np.bincount(lab[m],minlength=k)
                off+=4*k
    # weight levels and hellinger
    off=0
    for l in levels:
        wgt = 1.0 if l==0 else 0.5
        nc=4**l
        seg=out[:,off:off+nc*k]*wgt
        seg=np.sqrt(seg/(seg.sum(axis=1,keepdims=True)+1e-7))
        out[:,off:off+nc*k]=seg
        off+=nc*k
    return out
