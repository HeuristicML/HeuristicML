import os, sys, json, time, pickle
import numpy as np
import cv2
from multiprocessing import Pool
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from skimage.feature import hog, local_binary_pattern

cv2.setNumThreads(1)
N_JOBS=4

# ------------------------- small helpers -------------------------
def l2norm(X, eps=1e-8):
    X=np.asarray(X, dtype=np.float32)
    n=np.linalg.norm(X, axis=1, keepdims=True)
    return X/(n+eps)

def norm_col_row(S):
    S=np.asarray(S, dtype=np.float64)
    S=(S-S.mean(axis=0, keepdims=True))/(S.std(axis=0, keepdims=True)+1e-8)
    S=(S-S.mean(axis=1, keepdims=True))/(S.std(axis=1, keepdims=True)+1e-8)
    return S

def inv_sqrt_reg(S, alpha):
    S=np.asarray(S, dtype=np.float64)
    d=S.shape[0]
    tr=np.trace(S)/max(1,d)
    S2=(1.0-alpha)*S + alpha*tr*np.eye(d)
    w,V=np.linalg.eigh(S2)
    w=np.maximum(w, 1e-10)
    return (V*(1.0/np.sqrt(w))[None,:]) @ V.T

def fit_cca_scores(Xtr, Xte, Ytr, Yte, owners, ax=0.6, ay=0.5, k=1536):
    Xtr=np.asarray(Xtr, dtype=np.float64); Xte=np.asarray(Xte, dtype=np.float64)
    Ytr=np.asarray(Ytr, dtype=np.float64); Yte=np.asarray(Yte, dtype=np.float64)
    n_img=Xtr.shape[0]; n_cap=Ytr.shape[0]
    mx=Xtr.mean(axis=0); my=Ytr.mean(axis=0)
    Xc=Xtr-mx; Yc=Ytr-my
    Ym=np.zeros((n_img, Yc.shape[1]), dtype=np.float64)
    np.add.at(Ym, owners, Yc)
    Sxx=(Xc.T@Xc)/n_img
    Syy=(Yc.T@Yc)/n_cap
    Sxy=(Xc.T@Ym)/n_cap
    Wx=inv_sqrt_reg(Sxx, ax)
    Wy=inv_sqrt_reg(Syy, ay)
    U,s,Vt=np.linalg.svd(Wx@Sxy@Wy, full_matrices=False)
    kk=min(int(k), len(s))
    w=s[:kk]
    Px=Wx@U[:,:kk]*w[None,:]
    Py=Wy@Vt[:kk].T*w[None,:]
    Xt=(Xte-mx)@Px
    Yt=(Yte-my)@Py
    S=Xt@Yt.T
    return S.astype(np.float64)

def pca_reduce(train_part, all_part, n_components, pre_l2=False, post_l2=True, seed=0):
    X=np.asarray(all_part, dtype=np.float32)
    if pre_l2: X=l2norm(X)
    pca=PCA(n_components=int(n_components), svd_solver='randomized', random_state=seed, iterated_power=4)
    pca.fit(X[:len(train_part)])
    Z=pca.transform(X).astype(np.float32)
    if post_l2: Z=l2norm(Z)
    return Z

# ------------------------- old / color / GIST / HOG / LBP / SIFT-BOW -------------------------
def build_gabor_bank():
    bank_g=[]; bank_c=[]
    for lam in [5.0,10.0,20.0,40.0]:
        sig=0.56*lam
        for o in range(8):
            theta=o*np.pi/8.0
            k=cv2.getGaborKernel((31,31), sig, theta, lam, 0.5, 0, ktype=cv2.CV_32F)
            k-=k.mean(); k/= (np.sqrt((k*k).sum())+1e-9)
            bank_g.append(k)
    for lam in [8.0,16.0]:
        sig=0.56*lam
        for o in range(8):
            theta=o*np.pi/8.0
            k=cv2.getGaborKernel((25,25), sig, theta, lam, 0.5, 0, ktype=cv2.CV_32F)
            k-=k.mean(); k/= (np.sqrt((k*k).sum())+1e-9)
            bank_c.append(k)
    return np.stack(bank_g).astype(np.float32), np.stack(bank_c).astype(np.float32)

def compute_color_features(bgr):
    im128=cv2.resize(bgr,(128,128),interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(im128,cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:,:,0]/=255.0; lab[:,:,1]=(lab[:,:,1]-128.0)/128.0; lab[:,:,2]=(lab[:,:,2]-128.0)/128.0
    small=cv2.resize(lab,(12,12),interpolation=cv2.INTER_AREA).reshape(-1)
    feats=[small]
    hsv=cv2.cvtColor(im128,cv2.COLOR_BGR2HSV)
    for c in range(3):
        h=np.histogram(hsv[:,:,c],bins=8,range=(0,256))[0].astype(np.float32)
        h=np.sqrt(h/max(1.0,h.sum())); feats.append(h)
    for lev in (1,2,4):
        step=128//lev
        for gy in range(lev):
            for gx in range(lev):
                cell=lab[gy*step:(gy+1)*step, gx*step:(gx+1)*step, :]
                hs=[]
                for c in range(3):
                    v=cell[:,:,c].reshape(-1)
                    lo,hi=(-1.0,1.0) if c>0 else (0.0,1.0)
                    h=np.histogram(v,bins=8,range=(lo,hi))[0].astype(np.float32)
                    h=np.sqrt(h/max(1.0,h.sum())); hs.append(h)
                feats.append(np.concatenate(hs))
    col=np.concatenate(feats).astype(np.float32)
    n=np.linalg.norm(col)
    if n>1e-8: col/=n
    return col

def compute_gist_features(bgr, bank_g, bank_c):
    im=cv2.resize(bgr,(128,128),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255.0
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
    a=(lab[:,:,1]-128.0)/128.0; b=(lab[:,:,2]-128.0)/128.0
    out=[]
    for k in bank_g:
        r=cv2.filter2D(gray,cv2.CV_32F,k,borderType=cv2.BORDER_REFLECT)
        p=(r*r).reshape(4,32,4,32).mean(axis=(1,3)).reshape(-1); out.append(p)
    for ch in (a,b):
        for k in bank_c:
            r=cv2.filter2D(ch,cv2.CV_32F,k,borderType=cv2.BORDER_REFLECT)
            p=(r*r).reshape(2,64,2,64).mean(axis=(1,3)).reshape(-1); out.append(p)
    v=np.sqrt(np.maximum(np.concatenate(out).astype(np.float32),0))
    n=np.linalg.norm(v)
    if n>1e-8: v/=n
    return v

def compute_hog_lbp(gray128):
    h=hog(gray128.astype(np.float32)/255.0, orientations=9, pixels_per_cell=(16,16),
          cells_per_block=(2,2), block_norm='L2-Hys', feature_vector=True)
    lbp=local_binary_pattern(gray128.astype(np.uint8), P=8, R=1, method='uniform')
    out=[]
    for lev in (1,2,4):
        step=128//lev
        for gy in range(lev):
            for gx in range(lev):
                cell=lbp[gy*step:(gy+1)*step, gx*step:(gx+1)*step].reshape(-1)
                hh=np.bincount(cell.astype(np.int32),minlength=10)[:10].astype(np.float32)
                hh=np.sqrt(hh/max(1.0,hh.sum())); out.append(hh)
    lb=np.concatenate(out).astype(np.float32)
    n=np.linalg.norm(lb)
    if n>1e-8: lb/=n
    return h.astype(np.float32), lb

_OLD_SIFT=None; _OLD_BG=None; _OLD_BC=None; _OLD_PM=None; _OLD_PC=None; _OLD_CEN=None; _OLD_K=128
def _old_init(state):
    global _OLD_SIFT,_OLD_BG,_OLD_BC,_OLD_PM,_OLD_PC,_OLD_CEN
    _OLD_SIFT=cv2.SIFT_create(nfeatures=400)
    _OLD_BG,_OLD_BC,_OLD_PM,_OLD_PC,_OLD_CEN=state
    cv2.setNumThreads(1)

def _kp_desc_worker(path):
    bgr=cv2.imread(path,cv2.IMREAD_COLOR)
    g=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    kp,des=_OLD_SIFT.detectAndCompute(g,None)
    if des is None: return np.zeros((0,128),np.float32)
    des=des.astype(np.float32); des/= (des.sum(axis=1,keepdims=True)+1e-7); des=np.sqrt(des)
    return des[:400]

def _kp_desc_init():
    global _OLD_SIFT
    _OLD_SIFT=cv2.SIFT_create(nfeatures=400); cv2.setNumThreads(1)

def fit_old_codebook(paths, seed=13):
    rng=np.random.default_rng(seed)
    sel=rng.choice(len(paths), size=min(800,len(paths)), replace=False)
    sp=[paths[i] for i in sel]
    with Pool(N_JOBS, initializer=_kp_desc_init) as pool:
        parts=pool.map(_kp_desc_worker, sp, chunksize=4)
    desc=np.concatenate(parts)
    if len(desc)>250000:
        desc=desc[rng.choice(len(desc),250000,replace=False)]
    pca=PCA(n_components=64, random_state=seed).fit(desc)
    x=pca.transform(desc).astype(np.float32)
    km=MiniBatchKMeans(n_clusters=128, batch_size=4096, n_init=3, max_iter=100,
                       random_state=seed, reassignment_ratio=0.01).fit(x)
    return (pca.mean_.astype(np.float32), pca.components_.astype(np.float32), km.cluster_centers_.astype(np.float32))

def _old_worker(path):
    bgr=cv2.imread(path,cv2.IMREAD_COLOR)
    if bgr is None: raise RuntimeError('image read failed')
    h0,w0=bgr.shape[:2]
    asp=np.array([w0/max(1.0,h0), h0/500.0, w0/500.0], dtype=np.float32)
    col=compute_color_features(bgr)
    gist=compute_gist_features(bgr,_OLD_BG,_OLD_BC)
    im128=cv2.resize(bgr,(128,128),interpolation=cv2.INTER_AREA)
    gray128=cv2.cvtColor(im128,cv2.COLOR_BGR2GRAY)
    hg,lb=compute_hog_lbp(gray128)
    # Keypoint SIFT -> spatial BoW
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    kp,des=_OLD_SIFT.detectAndCompute(gray,None)
    K=128
    if des is None or len(kp)==0:
        bow=np.zeros(5*K,np.float32)
    else:
        des=des.astype(np.float32); des/= (des.sum(axis=1,keepdims=True)+1e-7); des=np.sqrt(des)
        x=(des-_OLD_PM)@_OLD_PC.T
        d2=(x*x).sum(1,keepdims=True)-2.0*(x@_OLD_CEN.T)+(_OLD_CEN*_OLD_CEN).sum(1)[None,:]
        ass=d2.argmin(1)
        xy=np.array([[k.pt[0]/max(1.0,w0), k.pt[1]/max(1.0,h0)] for k in kp],dtype=np.float32)
        parts=[]
        for lev in (1,2):
            if lev==1:
                idx=np.zeros(len(ass),dtype=np.int32); nb=1
            else:
                gx=np.minimum((xy[:,0]*2).astype(np.int32),1)
                gy=np.minimum((xy[:,1]*2).astype(np.int32),1)
                idx=gy*2+gx; nb=4
            for r in range(nb):
                hh=np.bincount(ass[idx==r], minlength=K).astype(np.float32)
                hh=np.sqrt(hh/max(1.0,hh.sum()))
                nn=np.linalg.norm(hh)
                if nn>1e-8: hh/=nn
                parts.append(hh)
        bow=np.concatenate(parts).astype(np.float32)
    return col,gist,hg,lb,bow,asp

def extract_old_features(all_paths, n_train):
    t=time.time()
    pm,pc,cen=fit_old_codebook(all_paths[:n_train], seed=13)
    bg,bc=build_gabor_bank()
    state=(bg,bc,pm,pc,cen)
    with Pool(N_JOBS, initializer=_old_init, initargs=(state,)) as pool:
        res=pool.map(_old_worker, all_paths, chunksize=8)
    cols=np.stack([r[0] for r in res]); gists=np.stack([r[1] for r in res])
    hogs=np.stack([r[2] for r in res]); lbps=np.stack([r[3] for r in res])
    bows=np.stack([r[4] for r in res]); asps=np.stack([r[5] for r in res])
    print(f'old features extracted {len(all_paths)} in {time.time()-t:.1f}s', flush=True)
    # block PCA on train subset only
    col=pca_reduce(cols[:n_train], cols, 256, pre_l2=True, post_l2=True)
    gist=pca_reduce(gists[:n_train], gists, 256, pre_l2=True, post_l2=True)
    hog=pca_reduce(hogs[:n_train], hogs, 256, pre_l2=True, post_l2=True)
    lbp=pca_reduce(lbps[:n_train], lbps, 128, pre_l2=True, post_l2=True)
    bow=pca_reduce(bows[:n_train], bows, 128, pre_l2=True, post_l2=True)
    # aspect standardization using train
    asp=asps.astype(np.float64)
    asp[:,0]=np.log(np.maximum(asp[:,0],1e-3))
    mu=asp[:n_train].mean(0); sd=asp[:n_train].std(0)+1e-6
    asp=((asp-mu)/sd).astype(np.float32)*0.2
    return dict(col=col,gist=gist,hog=hog,lbp=lbp,bow=bow,aspect=asp)

# ------------------------- dense SIFT Fisher vector -------------------------
_FV_SIFT=None; _FV_PM=None; _FV_PC=None; _FV_GMM=None
def dense_descriptors(path):
    bgr=cv2.imread(path,cv2.IMREAD_COLOR)
    if bgr is None: raise RuntimeError('image read failed')
    h,w=bgr.shape[:2]; size=224; sc=size/max(h,w)
    im=cv2.resize(bgr,(max(1,round(w*sc)),max(1,round(h*sc))),interpolation=cv2.INTER_AREA)
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    H,W=g.shape; step=10; scales=[14.0,28.0]
    kps=[cv2.KeyPoint(float(x),float(y),sz,-1) for sz in scales for y in range(step//2,H,step) for x in range(step//2,W,step)]
    kp,des=_FV_SIFT.compute(g,kps)
    if des is None or len(des)==0:
        return np.zeros((0,128),np.float32), np.zeros((0,2),np.float32)
    des=des.astype(np.float32); des/= (des.sum(axis=1,keepdims=True)+1e-7); des=np.sqrt(des)
    xy=np.array([[k.pt[0]/max(1,W), k.pt[1]/max(1,H)] for k in kp],np.float32)
    return des,xy

def _fv_desc_worker(path):
    d,_=dense_descriptors(path); return d
def _fv_desc_init():
    global _FV_SIFT
    _FV_SIFT=cv2.SIFT_create(nfeatures=0); cv2.setNumThreads(1)

def gmm_fit(X, K=64, iters=15, seed=3):
    rng=np.random.default_rng(seed)
    n,D=X.shape
    if n>150000:
        idx=rng.choice(n,150000,replace=False); X=X[idx]; n=len(X)
    X=X.astype(np.float64)
    km=MiniBatchKMeans(n_clusters=K,batch_size=4096,n_init=3,max_iter=100,random_state=seed,reassignment_ratio=0.01)
    lab=km.fit_predict(X.astype(np.float32))
    means=km.cluster_centers_.astype(np.float64)
    weights=np.bincount(lab,minlength=K).astype(np.float64)/n
    weights=np.maximum(weights,1e-5); weights/=weights.sum()
    gvar=X.var(0)+1e-4
    vars=np.tile(gvar,(K,1))
    for k in range(K):
        idx=np.where(lab==k)[0]
        if len(idx)>2: vars[k]=X[idx].var(0)+1e-4
    for it in range(iters):
        inv=1.0/vars
        q=(X*X)@inv.T - 2.0*(X@(means*inv).T) + ((means*means)*inv).sum(1)[None,:]
        logp=-0.5*(q+np.log(vars).sum(1)[None,:]) + np.log(weights)[None,:]
        mx=logp.max(1,keepdims=True)
        lse=mx[:,0]+np.log(np.exp(logp-mx).sum(1))
        resp=np.exp(logp-lse[:,None])
        Nk=resp.sum(0)+1e-8
        means=(resp.T@X)/Nk[:,None]
        ex2=(resp.T@(X*X))/Nk[:,None]
        vars=np.maximum(ex2-means*means,1e-3)
        weights=Nk/n
    return weights.astype(np.float32), means.astype(np.float32), vars.astype(np.float32)

def fv_encode(des, pm, pc, gmm):
    weights,means,vars=gmm
    K,D=means.shape
    if len(des)==0: return np.zeros(2*K*D,np.float32)
    x=(des-pm)@pc.T
    inv=1.0/vars
    x2=(x*x)@inv.T
    mui=means*inv
    q=x2 - 2.0*(x@mui.T) + (means*mui).sum(1)[None,:]
    logp=-0.5*(q+np.log(vars).sum(1)[None,:]) + np.log(weights)[None,:]
    logp-=logp.max(1,keepdims=True)
    gam=np.exp(logp); gam/=(gam.sum(1,keepdims=True)+1e-9)
    N=float(len(x)); sw=np.sqrt(weights)[:,None]+1e-8
    sum_gx=gam.T@x; sum_g=gam.sum(0)
    fmu=(sum_gx - sum_g[:,None]*means)*np.sqrt(inv)/sw/N
    sum_gx2=gam.T@(x*x)
    ex2=sum_gx2 - 2.0*means*sum_gx + sum_g[:,None]*means*means
    fsig=(ex2*inv - sum_g[:,None])/(np.sqrt(2.0)*sw)/N
    return np.concatenate([fmu.reshape(-1),fsig.reshape(-1)]).astype(np.float32)

def _fv_enc_init(pm,pc,gmm):
    global _FV_SIFT,_FV_PM,_FV_PC,_FV_GMM
    _FV_SIFT=cv2.SIFT_create(nfeatures=0); _FV_PM=pm; _FV_PC=pc; _FV_GMM=gmm
    cv2.setNumThreads(1)
def _fv_enc_worker(path):
    des,_=dense_descriptors(path)
    return fv_encode(des,_FV_PM,_FV_PC,_FV_GMM)

def extract_fv_features(all_paths, n_train):
    t=time.time(); rng=np.random.default_rng(7)
    sel=rng.choice(n_train, min(800,n_train), replace=False)
    sp=[all_paths[i] for i in sel]
    with Pool(N_JOBS, initializer=_fv_desc_init) as pool:
        parts=pool.map(_fv_desc_worker, sp, chunksize=8)
    desc=np.concatenate(parts)
    if len(desc)>400000: desc=desc[rng.choice(len(desc),400000,replace=False)]
    pca=PCA(n_components=64, random_state=0).fit(desc)
    x=pca.transform(desc).astype(np.float32)
    gmm=gmm_fit(x, K=64, iters=15, seed=3)
    pm=pca.mean_.astype(np.float32); pc=pca.components_.astype(np.float32)
    # free sample desc
    del desc, x, parts
    with Pool(N_JOBS, initializer=_fv_enc_init, initargs=(pm,pc,gmm)) as pool:
        arr=pool.map(_fv_enc_worker, all_paths, chunksize=8)
    V=np.stack(arr).astype(np.float32)
    print(f'FV extracted {len(all_paths)} in {time.time()-t:.1f}s', flush=True)
    Z=pca_reduce(V[:n_train], V, 1024, pre_l2=False, post_l2=True, seed=0)
    return Z

# ------------------------- patch dictionary features -------------------------
_PATCH_PS=None; _PATCH_CEN=None
def get_patches(path, size=6, stride=4, out_dim=128):
    bgr=cv2.imread(path,cv2.IMREAD_COLOR)
    if bgr is None: raise RuntimeError('image read failed')
    im=cv2.resize(bgr,(out_dim,out_dim),interpolation=cv2.INTER_AREA).astype(np.float32)/255.0
    im=im[:,:,::-1]
    win=sliding_window_view(im,(size,size,3))[::stride,::stride,0]
    ny,nx=win.shape[:2]
    X=win.reshape(-1,size*size*3).astype(np.float32)
    X=X-X.mean(axis=1,keepdims=True)
    X=X/(np.sqrt((X*X).mean(axis=1,keepdims=True))+0.01)
    if _PATCH_PS is not None:
        X=X@_PATCH_PS.T
    return X,ny,nx

def _patch_sample_worker(path):
    X,_,_=get_patches(path,6,4,128)
    idx=np.random.default_rng(len(path)).choice(len(X),min(200,len(X)),replace=False)
    return X[idx]
def _patch_enc_init(ps,cen):
    global _PATCH_PS,_PATCH_CEN
    _PATCH_PS=ps; _PATCH_CEN=cen; cv2.setNumThreads(1)

def _patch_enc_worker(path):
    X,ny,nx=get_patches(path,6,4,128)
    d2=(X*X).sum(1,keepdims=True)-2.0*(X@_PATCH_CEN.T)+(_PATCH_CEN*_PATCH_CEN).sum(1)[None,:]
    dist=np.sqrt(np.maximum(d2,0))
    th=dist.mean(1,keepdims=True)
    act=np.maximum(th-dist,0).reshape(ny,nx,-1)
    K=act.shape[2]; parts=[]
    for lev in (1,2):
        sy=ny//lev; sx=nx//lev
        for gy in range(lev):
            for gx in range(lev):
                cell=act[gy*sy:(gy+1)*sy,gx*sx:(gx+1)*sx,:].reshape(-1,K)
                h=np.sqrt(np.maximum(cell.mean(0),0))
                n=np.linalg.norm(h)
                if n>1e-8: h/=n
                parts.append(h)
    v=np.concatenate(parts).astype(np.float32)
    n=np.linalg.norm(v)
    if n>1e-8: v/=n
    return v

def extract_patch_features(all_paths, n_train):
    t=time.time(); rng=np.random.default_rng(33)
    sel=rng.choice(n_train, min(250,n_train), replace=False)
    sp=[all_paths[i] for i in sel]
    # sample phase with _PATCH_PS None
    global _PATCH_PS
    _PATCH_PS=None
    with Pool(N_JOBS) as pool:
        parts=pool.map(_patch_sample_worker, sp, chunksize=8)
    S=np.concatenate(parts).astype(np.float64)
    if len(S)>120000: S=S[rng.choice(len(S),120000,replace=False)]
    mu=S.mean(0,keepdims=True); Sc=S-mu
    cov=(Sc.T@Sc)/len(S)
    w,V=np.linalg.eigh(cov); w=np.maximum(w,0.0)
    PS=((V*(1.0/np.sqrt(w+0.1))[None,:])@V.T).astype(np.float32)
    Sw=(Sc@PS.T).astype(np.float32)
    km=MiniBatchKMeans(n_clusters=512,batch_size=4096,n_init=3,max_iter=100,random_state=33).fit(Sw)
    cen=km.cluster_centers_.astype(np.float32)
    with Pool(N_JOBS, initializer=_patch_enc_init, initargs=(PS,cen)) as pool:
        arr=pool.map(_patch_enc_worker, all_paths, chunksize=8)
    Vpatch=np.stack(arr).astype(np.float32)
    print(f'patch extracted {len(all_paths)} in {time.time()-t:.1f}s', flush=True)
    Z=pca_reduce(Vpatch[:n_train], Vpatch, 512, pre_l2=False, post_l2=True, seed=0)
    return Z

# ------------------------- color bag-of-words -------------------------
_CBOW_CEN=None
def _img_lab(path):
    bgr=cv2.imread(path,cv2.IMREAD_COLOR)
    if bgr is None: raise RuntimeError('image read failed')
    im=cv2.resize(bgr,(128,128),interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:,:,0]/=255.0; lab[:,:,1]=(lab[:,:,1]-128.0)/128.0; lab[:,:,2]=(lab[:,:,2]-128.0)/128.0
    return lab
def _cbow_sample_worker(path):
    return _img_lab(path)[::4,::4,:].reshape(-1,3)
def _cbow_enc_init(cen):
    global _CBOW_CEN
    _CBOW_CEN=cen; cv2.setNumThreads(1)
def _cbow_enc_worker(path):
    lab=_img_lab(path); px=lab.reshape(-1,3)
    d2=(px*px).sum(1,keepdims=True)-2.0*(px@_CBOW_CEN.T)+(_CBOW_CEN*_CBOW_CEN).sum(1)[None,:]
    a=d2.argmin(1).reshape(128,128); K=_CBOW_CEN.shape[0]
    parts=[]
    for lev in (1,2,4):
        step=128//lev
        for gy in range(lev):
            for gx in range(lev):
                cell=a[gy*step:(gy+1)*step,gx*step:(gx+1)*step].reshape(-1)
                h=np.sqrt(np.bincount(cell,minlength=K).astype(np.float32)/max(1.0,128.0*128.0/(lev*lev)))
                n=np.linalg.norm(h)
                if n>1e-8: h/=n
                parts.append(h)
    v=np.concatenate(parts).astype(np.float32)
    n=np.linalg.norm(v)
    if n>1e-8: v/=n
    return v

def extract_cbow_features(all_paths, n_train):
    t=time.time(); rng=np.random.default_rng(21)
    sel=rng.choice(n_train, min(400,n_train), replace=False)
    sp=[all_paths[i] for i in sel]
    with Pool(N_JOBS) as pool:
        parts=pool.map(_cbow_sample_worker, sp, chunksize=8)
    px=np.concatenate(parts)
    if len(px)>300000: px=px[rng.choice(len(px),300000,replace=False)]
    km=MiniBatchKMeans(n_clusters=64,batch_size=4096,n_init=3,max_iter=100,random_state=21).fit(px)
    cen=km.cluster_centers_.astype(np.float32)
    with Pool(N_JOBS, initializer=_cbow_enc_init, initargs=(cen,)) as pool:
        arr=pool.map(_cbow_enc_worker, all_paths, chunksize=16)
    Vc=np.stack(arr).astype(np.float32)
    print(f'cbow extracted {len(all_paths)} in {time.time()-t:.1f}s', flush=True)
    Z=pca_reduce(Vc[:n_train], Vc, 512, pre_l2=False, post_l2=True, seed=0)
    return Z

# ------------------------- text features -------------------------
def build_text_features(train_caps, test_caps):
    t=time.time()
    tokpat=r'(?u)\b[a-z][a-z]+\b'
    # unigram tfidf / LSA 512
    vecu=TfidfVectorizer(lowercase=True, token_pattern=tokpat, ngram_range=(1,1), min_df=2,
                         sublinear_tf=True, norm='l2')
    Utr=vecu.fit_transform(train_caps); Ute=vecu.transform(test_caps)
    svu=TruncatedSVD(n_components=512, algorithm='randomized', n_iter=5, random_state=0)
    Luni_tr=svu.fit_transform(Utr).astype(np.float32)
    Luni_te=svu.transform(Ute).astype(np.float32)
    # bigram tfidf / LSA 3072
    vecb=TfidfVectorizer(lowercase=True, token_pattern=tokpat, ngram_range=(1,2), min_df=2,
                         sublinear_tf=True, norm='l2')
    Btr=vecb.fit_transform(train_caps); Bte=vecb.transform(test_caps)
    svb=TruncatedSVD(n_components=3072, algorithm='randomized', n_iter=4, random_state=0)
    Lbi_tr=svb.fit_transform(Btr).astype(np.float32)
    Lbi_te=svb.transform(Bte).astype(np.float32)
    # PPMI word embeddings
    words=vecu.get_feature_names_out(); V=len(words); w2i={w:i for i,w in enumerate(words)}
    def seq_of(cap):
        ids=[]
        for tok in cap.lower().split():
            tok=tok.strip('.,!?;:()"\'')
            j=w2i.get(tok)
            if j is not None: ids.append(j)
        return ids
    seq_tr=[seq_of(c) for c in train_caps]
    seq_te=[seq_of(c) for c in test_caps]
    co=np.zeros((V,V), dtype=np.float32)
    for ids in seq_tr:
        L=len(ids)
        for a in range(L):
            ia=ids[a]
            for b in range(max(0,a-2), min(L,a+3)):
                if b!=a: co[ia,ids[b]]+=1.0
    row=co.sum(1,keepdims=True)+1e-8; col=co.sum(0,keepdims=True)+1e-8; tot=co.sum()+1e-8
    ppmi=np.log1p(np.maximum(np.log(np.maximum(co*tot/(row*col),1e-12)),0.0)).astype(np.float32)
    def doc_emb(ncomp, E):
        idf=vecu.idf_.astype(np.float32); idf/= (idf.max()+1e-8)
        out=np.zeros((len(seq_tr)+len(seq_te), ncomp), dtype=np.float32)
        allseq=seq_tr+seq_te
        for i,ids in enumerate(allseq):
            if ids:
                ws=idf[ids]
                out[i]=(E[ids]*ws[:,None]).sum(0)/(ws.sum()+1e-8)
        return l2norm(out)
    sv128=TruncatedSVD(n_components=128, random_state=0)
    E128=l2norm(sv128.fit_transform(ppmi).astype(np.float32))
    sv256=TruncatedSVD(n_components=256, random_state=0)
    E256=l2norm(sv256.fit_transform(ppmi).astype(np.float32))
    D128=doc_emb(128,E128); D256=doc_emb(256,E256)
    ntr=len(train_caps)
    print(f'text features built in {time.time()-t:.1f}s; V={V}', flush=True)
    return dict(
        Luni_tr=Luni_tr, Luni_te=Luni_te,
        Lbi_tr=Lbi_tr, Lbi_te=Lbi_te,
        Emb128_tr=D128[:ntr], Emb128_te=D128[ntr:],
        Emb256_tr=D256[:ntr], Emb256_te=D256[ntr:]
    )

# ------------------------- main pipeline -------------------------
def main():
    t0=time.time()
    test_dir=os.environ.get('TEST_DIR','/data/test')
    dev_mode=(os.path.abspath(test_dir)==os.path.abspath('/data/dev/input'))
    # training splits: in dev rehearsal do not touch dev labels
    train_splits=['train'] if dev_mode else ['train','dev']
    train_img_paths=[]; train_caps=[]; train_owners=[]
    img_offset=0
    for sp in train_splits:
        inp=f'/data/{sp}/input'
        imgdir=os.path.join(inp,'images')
        names=sorted(os.listdir(imgdir))
        n=len(names)
        paths=[os.path.join(imgdir,x) for x in names]
        caps=json.load(open(os.path.join(inp,'captions.json')))
        own=np.array(json.load(open(f'/data/{sp}/owners.json')), dtype=np.int64)+img_offset
        train_img_paths.extend(paths); train_caps.extend(caps); train_owners.append(own)
        img_offset+=n
    train_owners=np.concatenate(train_owners)
    n_train=len(train_img_paths); n_train_caps=len(train_caps)
    # test pool
    test_imgdir=os.path.join(test_dir,'images')
    test_names=sorted(os.listdir(test_imgdir))
    test_img_paths=[os.path.join(test_imgdir,x) for x in test_names]
    test_caps=json.load(open(os.path.join(test_dir,'captions.json')))
    n_test=len(test_img_paths); n_test_caps=len(test_caps)
    print(f'mode={"dev" if dev_mode else "final"} n_train={n_train} n_test={n_test} caps_train={n_train_caps} caps_test={n_test_caps}', flush=True)
    all_paths=train_img_paths+test_img_paths
    n_all=len(all_paths)

    cache_dir=os.environ.get('SOL_CACHE', f'/tmp/flickr_sol_cache_{"dev" if dev_mode else "final"}')
    os.makedirs(cache_dir, exist_ok=True)
    reuse=(os.environ.get('SOL_REUSE','0')=='1')
    feat_file=os.path.join(cache_dir,'features.npz')
    text_file=os.path.join(cache_dir,'text.npz')

    if reuse and os.path.exists(feat_file) and os.path.exists(text_file):
        print('loading cached features', flush=True)
        fz=np.load(feat_file)
        blocks={k:fz[k] for k in fz.files}
        tz=np.load(text_file)
        T={k:tz[k] for k in tz.files}
    else:
        print('extracting image features...', flush=True)
        old=extract_old_features(all_paths, n_train)
        fv=extract_fv_features(all_paths, n_train)
        pa=extract_patch_features(all_paths, n_train)
        cb=extract_cbow_features(all_paths, n_train)
        blocks=dict(old); blocks['fv']=fv; blocks['patch']=pa; blocks['cbow']=cb
        np.savez(feat_file, **blocks)
        print('building text features...', flush=True)
        T=build_text_features(train_caps, test_caps)
        np.savez(text_file, **T)
        print(f'feature caching done {time.time()-t0:.1f}s', flush=True)

    # Build image views
    L=lambda x: l2norm(x)
    B = {
        'fv512': L(blocks['fv'][:,:512]),
        'fv1024': L(blocks['fv']),
        'col': L(blocks['col']),
        'gist': L(blocks['gist']),
        'hog': L(blocks['hog']),
        'lbp': L(blocks['lbp']),
        'bow': L(blocks['bow']),
        'aspect': blocks['aspect'],
        'patch': L(blocks['patch']),
        'cbow': L(blocks['cbow']),
    }
    def make_view(fvkey='fv512', weights=None):
        order=[fvkey,'col','gist','hog','lbp','bow','aspect','patch','cbow']
        wts={'gist':.7,'hog':.5,'lbp':.5,'bow':.5,'aspect':.15} if weights is None else weights
        arrs=[]
        for k in order:
            a=B[k]*wts.get(k,1.0)
            arrs.append(a)
        X=l2norm(np.concatenate(arrs,axis=1))
        return X[:n_train], X[n_train:]
    X_weak_tr,X_weak_te=make_view('fv512', None)
    X_all_tr,X_all_te=make_view('fv512', {})
    X_fv1024_tr,X_fv1024_te=make_view('fv1024', None)
    # remove unused big B copy to save memory
    del blocks

    # Assemble text matrices
    def tnorm(x): return l2norm(np.asarray(x,dtype=np.float32))
    Luni_tr=T['Luni_tr']; Luni_te=T['Luni_te']
    Lbi_tr=T['Lbi_tr']; Lbi_te=T['Lbi_te']
    Lbi2048_tr=Lbi_tr[:,:2048]; Lbi2048_te=Lbi_te[:,:2048]
    Tbase_tr=np.concatenate([tnorm(Luni_tr), tnorm(Lbi2048_tr)],axis=1)/np.sqrt(2.0)
    Tbase_te=np.concatenate([tnorm(Luni_te), tnorm(Lbi2048_te)],axis=1)/np.sqrt(2.0)
    E128_tr=tnorm(T['Emb128_tr']); E128_te=tnorm(T['Emb128_te'])
    E256_tr=tnorm(T['Emb256_tr']); E256_te=tnorm(T['Emb256_te'])
    Y_emb128_tr=np.concatenate([Tbase_tr, E128_tr*0.5],axis=1)/np.sqrt(1.25)
    Y_emb128_te=np.concatenate([Tbase_te, E128_te*0.5],axis=1)/np.sqrt(1.25)
    Y_emb256_tr=np.concatenate([Tbase_tr, E256_tr*1.0],axis=1)/np.sqrt(2.0)
    Y_emb256_te=np.concatenate([Tbase_te, E256_te*1.0],axis=1)/np.sqrt(2.0)

    # Component weights (informed by development split; base models fit only on training labels)
    weights={
        'cca_emb256':0.30,
        'cca_emb128':0.10,
        'cca_bi3072':0.25,
        'blk_patch':0.10,
        'cca_a2048':0.0,
        'cca_unibi':0.0,
        'cca_fv1024_unibi':0.0,
        'blk_bow':0.0,
        'blk_fv':0.0,
        'blk_cbow':0.0,
    }
    save_comp=(os.environ.get('SOL_SAVE_COMP','0')=='1')
    comps={}
    total=np.zeros((n_test,n_test_caps), dtype=np.float64)
    def add_comp(name, Xtr, Xte, Ytr, Yte, ax, ay, k):
        wgt=float(weights.get(name,0.0))
        if wgt==0.0 and not save_comp:
            return None
        tt=time.time()
        S=fit_cca_scores(Xtr,Xte,Ytr,Yte,train_owners,ax=ax,ay=ay,k=k)
        print(f'component {name}: shape={S.shape} time={time.time()-tt:.1f}s', flush=True)
        if save_comp: comps[name]=S.astype(np.float32)
        if wgt!=0.0:
            total[:] += wgt*norm_col_row(S)
        return S
    # main CCAs
    add_comp('cca_emb128', X_weak_tr, X_weak_te, Y_emb128_tr, Y_emb128_te, .6, .5, 1536)
    add_comp('cca_emb256', X_weak_tr, X_weak_te, Y_emb256_tr, Y_emb256_te, .6, .5, 1536)
    add_comp('cca_bi3072', X_weak_tr, X_weak_te, Lbi_tr, Lbi_te, .6, .5, 2048)
    add_comp('cca_a2048', X_all_tr, X_all_te, Lbi2048_tr, Lbi2048_te, .6, .5, 1536)
    add_comp('cca_unibi', X_weak_tr, X_weak_te, Tbase_tr, Tbase_te, .6, .5, 1536)
    add_comp('cca_fv1024_unibi', X_fv1024_tr, X_fv1024_te, Tbase_tr, Tbase_te, .6, .5, 1536)
    # block CCAs with text bi2048 raw
    for k in ['patch','bow','fv512','cbow']:
        key='blk_'+('fv' if k=='fv512' else k)
        Xb=B[k]
        add_comp(key, Xb[:n_train], Xb[n_train:], Lbi2048_tr, Lbi2048_te, .6, .5, min(1024, Xb.shape[1]))
    if save_comp:
        np.savez(os.path.join(cache_dir,'components_raw.npz'), **comps)
        print('saved raw components for diagnostics', flush=True)

    # Mild CSLS-style local centering (uses only unlabeled test pool geometry)
    S=total
    # CSLS_ALPHA can be adjusted; 0 disables
    csls_alpha=float(os.environ.get('SOL_CSLS_ALPHA','0.0'))
    if csls_alpha>0:
        kk=5
        rm=np.partition(S,-kk,axis=1)[:,-kk:].mean(axis=1,keepdims=True)
        cm=np.partition(S,-kk,axis=0)[-kk:,:].mean(axis=0,keepdims=True)
        S=S-csls_alpha*rm-csls_alpha*cm
    S=np.nan_to_num(S, nan=0.0, posinf=1e6, neginf=-1e6)
    os.makedirs('/output', exist_ok=True)
    np.save('/output/scores.npy', S.astype(np.float32))
    print(f'saved /output/scores.npy shape={S.shape} dtype=float32 total_time={time.time()-t0:.1f}s', flush=True)

if __name__=='__main__':
    main()
