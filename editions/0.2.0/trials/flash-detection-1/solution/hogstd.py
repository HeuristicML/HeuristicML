import numpy as np, cv2, math
from hog import grayscale, _hist2
from numpy.lib.stride_tricks import sliding_window_view

NATIVE_CELLS=()
RESAMP_CELLS=(4,6,8,10,12,16,20,24,32,40,48,64,80,96,128)

def _blocks_from_hist2(h2, c, proj=None, mean=None):
    gh,gw,_=h2.shape; m=c//2
    r=gh//m; q=gw//m
    if r<3 or q<3: return None
    h=h2[:r*m,:q*m].reshape(r,m,q,m,9).sum(axis=(1,3)).astype(np.float32)
    v=sliding_window_view(h,(2,2),axis=(0,1))
    v=np.ascontiguousarray(v.transpose(0,1,3,4,2)).reshape(r-1,q-1,36)
    n=np.sqrt(np.sum(v*v,axis=2,keepdims=True)+1e-5); v/=n
    np.minimum(v,0.2,out=v)
    n2=np.sqrt(np.sum(v*v,axis=2,keepdims=True)+1e-5); v/=n2
    if proj is not None:
        sh=v.shape; z=((v.reshape(-1,36)-mean)@proj).reshape(sh[0],sh[1],-1).astype(np.float32)
        return z
    return v

def extract_pyr_std(bgr, proj=None, mean=None, native=NATIVE_CELLS, resamp=RESAMP_CELLS):
    """Returns dict c -> (map, cell_w_orig, cell_h_orig)."""
    H,W=bgr.shape[:2]
    out={}
    for c in resamp:
        s=8.0/c
        nw=max(8,int(round(W*s))); nh=max(8,int(round(H*s)))
        if nw<24 or nh<24: continue
        im2=bgr if (nw==W and nh==H) else cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_LINEAR)
        g2=grayscale(im2)
        h22=_hist2(g2,9)
        v=_blocks_from_hist2(h22,8,proj,mean)
        if v is None: continue
        # one HOG cell (8 px in resized) corresponds to this many orig pixels
        cw=8.0*W/nw; ch=8.0*H/nh
        out[c]=(v,cw,ch)
    return out,(W,H)

def extract_canonical_patch(bgr, box, wcell, hcell, proj=None, mean=None):
    H,W=bgr.shape[:2]
    x1=max(0,int(round(box[0]))); y1=max(0,int(round(box[1])))
    x2=min(W,int(round(box[2]))); y2=min(H,int(round(box[3])))
    if x2-x1<2 or y2-y1<2: return None
    crop=bgr[y1:y2,x1:x2]
    tw=wcell*8; th=hcell*8
    r=cv2.resize(crop,(tw,th),interpolation=cv2.INTER_LINEAR)
    g=grayscale(r)
    h2=_hist2(g,9)
    v=_blocks_from_hist2(h2,8,proj,mean)
    if v is None: return None
    return v[:hcell-1,:wcell-1,:].reshape(-1).astype(np.float32)

def get_patch_std(vmap,py,px,wcell,hcell):
    hb=hcell-1; wb=wcell-1
    return vmap[py:py+hb,px:px+wb,:].reshape(-1)
