import os, cv2, numpy as np
from skimage.feature import hog, local_binary_pattern
cv2.setNumThreads(1)
SZ=256
def _norm(x,eps=1e-8):
    x=np.asarray(x,np.float32); n=np.linalg.norm(x); return x/(n+eps)
def color_feats(img):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); lab=cv2.cvtColor(img,cv2.COLOR_BGR2Lab); out=[]
    out.append(_norm(cv2.calcHist([hsv],[0,1,2],None,[12,4,4],[0,180,0,256,0,256]).ravel()))
    out.append(_norm(cv2.calcHist([lab],[0,1,2],None,[6,6,6],[0,256,0,256,0,256]).ravel()))
    for cy in range(2):
        for cx in range(2):
            hs=hsv[cy*128:(cy+1)*128,cx*128:(cx+1)*128]; ls=lab[cy*128:(cy+1)*128,cx*128:(cx+1)*128]
            out.append(_norm(cv2.calcHist([hs],[0,1,2],None,[8,4,4],[0,180,0,256,0,256]).ravel()))
            out.append(_norm(cv2.calcHist([ls],[0,1,2],None,[4,4,4],[0,256,0,256,0,256]).ravel()))
    for cy in range(3):
        for cx in range(3):
            hs=hsv[cy*85:(cy+1)*85,cx*85:(cx+1)*85]; ls=lab[cy*85:(cy+1)*85,cx*85:(cx+1)*85]
            for ch in range(3):
                out.append(np.array([hs[:,:,ch].mean(),hs[:,:,ch].std()],np.float32)/255.)
                out.append(np.array([ls[:,:,ch].mean(),ls[:,:,ch].std()],np.float32)/255.)
    return np.concatenate(out)
def texture_feats(img):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); out=[]
    out.append(hog(gray,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2),block_norm='L2-Hys',feature_vector=True).astype(np.float32))
    lbp=local_binary_pattern(gray,8,1,method='uniform')
    for cy,cx,n in [(0,0,256)]+[(y*128,x*128,128) for y in range(2) for x in range(2)]+[(y*85,x*85,85) for y in range(3) for x in range(3)]:
        out.append(_norm(np.bincount(lbp[cy:cy+n,cx:cx+n].ravel().astype(int),minlength=59).astype(np.float32)))
    g=cv2.resize(gray.astype(np.float32)/255.,(128,128)); gb=[]
    for theta in np.arange(0,np.pi,np.pi/8):
        for lam in [4,8,16,32]:
            kern=cv2.getGaborKernel((17,17),lam/2.,theta,lam,0.5,0,ktype=cv2.CV_32F)
            f=cv2.filter2D(g,cv2.CV_32F,kern)
            for cy in range(2):
                for cx in range(2):
                    p=f[cy*64:(cy+1)*64,cx*64:(cx+1)*64]; gb.extend([p.mean(),p.std()])
    out.append(np.array(gb,np.float32))
    out.append(_norm(cv2.resize(img,(16,16)).astype(np.float32).ravel()/255.))
    out.append(_norm(cv2.resize(gray,(8,8)).astype(np.float32).ravel()/255.))
    return np.concatenate(out)
_sift=cv2.SIFT_create(nfeatures=500)
def extract_one(path):
    img=cv2.imread(path)
    if img is None: raise RuntimeError('bad image')
    bgr192=cv2.resize(img,(192,192),interpolation=cv2.INTER_AREA)
    img=cv2.resize(img,(SZ,SZ),interpolation=cv2.INTER_AREA)
    cf=color_feats(img); tf=texture_feats(img)
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    kp,desc=_sift.detectAndCompute(gray,None)
    if desc is None or len(kp)==0:
        desc=np.zeros((0,128),np.uint8); xy=np.zeros((0,2),np.float32)
    else:
        desc=np.clip(desc,0,255).astype(np.uint8); xy=np.array([k.pt for k in kp],np.float32)/SZ
    return cf,tf,desc,xy,bgr192
def extract_split(paths,n_jobs=4):
    from joblib import Parallel, delayed
    res=Parallel(n_jobs=n_jobs,backend='loky')(delayed(extract_one)(p) for p in paths)
    cf=np.stack([r[0] for r in res]); tf=np.stack([r[1] for r in res])
    descs=[r[2] for r in res]; xys=[r[3] for r in res]; bgrs=[r[4] for r in res]
    return cf,tf,descs,xys,bgrs
def rootsift(d):
    d=d.astype(np.float32); d=d/(d.sum(1,keepdims=True)+1e-8); return np.sqrt(d)
