import os, glob, time, math, json, pickle
import numpy as np
import cv2
from xml.etree import ElementTree as ET

CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
           "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
CLASS_TO_IDX = {c:i for i,c in enumerate(CLASSES)}

# HOG params: block 16, stride 8, cell 8 => 2x2 cells per block
BLOCK = 16
STRIDE = 8
CELL = 8
NBINS = 9
DESC_DIM = 4 * NBINS  # 36

_HOG = None
def get_hog(nbins=None, signed=False, sigma=-1, gamma=True):
    global _HOG
    if nbins is None: nbins = NBINS
    key=(nbins, bool(signed), float(sigma), bool(gamma))
    if _HOG is None or _HOG[0] != key:
        hog = cv2.HOGDescriptor(_winSize=(BLOCK,BLOCK), _blockSize=(BLOCK,BLOCK),
                                _blockStride=(STRIDE,STRIDE), _cellSize=(CELL,CELL),
                                _nbins=nbins, _signedGradient=bool(signed),
                                _winSigma=float(sigma), _gammaCorrection=bool(gamma))
        _HOG = (key, hog)
    return _HOG[1]

def hog_grid(img, scale=1.0, nbins=None, signed=False, sigma=-1, gamma=True):
    """Return float32 grid (R,C,desc_dim) for resized image."""
    h0, w0 = img.shape[:2]
    nw = max(1, int(round(w0 * scale)))
    nh = max(1, int(round(h0 * scale)))
    if nw != w0 or nh != h0:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        im = cv2.resize(img, (nw, nh), interpolation=interp)
    else:
        im = img
    if nw < BLOCK or nh < BLOCK:
        return np.zeros((0,0,DESC_DIM), np.float32)
    hog = get_hog(nbins, signed, sigma, gamma)
    d = hog.compute(im, winStride=(STRIDE,STRIDE), padding=(0,0))
    dd = 4 * (nbins or NBINS)
    ncols = (nw - BLOCK) // STRIDE + 1
    nrows = (nh - BLOCK) // STRIDE + 1
    # OpenCV returns descriptors in row-major block order (verified)
    return d.reshape(nrows, ncols, dd).astype(np.float32, copy=False)

def window_feature_from_patch(img, cx, cy, scale, bh, bw, nbins=None, pad_blocks=2,
                              out_rng=None, border=cv2.BORDER_REPLICATE, signed=False,
                              sigma=-1, gamma=True):
    """Extract HOG subgrid window by warping image around center (cx,cy) at scale.
    Window pixel size = (8*(bw+1), 8*(bh+1)) in scaled units.
    Returns flattened feature vector of shape (bh*bw*desc_dim,), or None if invalid.
    """
    dd = 4 * (nbins or NBINS)
    wp = STRIDE * (bw + 1)
    hp = STRIDE * (bh + 1)
    pad = pad_blocks * STRIDE
    ow = wp + 2*pad
    oh = hp + 2*pad
    # affine: output (u,v) -> input (cx + (u - ow/2)/scale, cy + (v - oh/2)/scale)
    inv = 1.0 / scale
    M = np.array([[inv, 0.0, cx - (ow*0.5)*inv],
                  [0.0, inv, cy - (oh*0.5)*inv]], dtype=np.float64)
    patch = cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=border, borderValue=0)
    G = hog_grid(patch, 1.0, nbins, signed, sigma, gamma)
    if G.shape[0] < bh + 2*pad_blocks or G.shape[1] < bw + 2*pad_blocks:
        return None
    g = G[pad_blocks:pad_blocks+bh, pad_blocks:pad_blocks+bw, :]
    return g.reshape(-1).astype(np.float32, copy=False)

def make_scales(smax=2.0, smin=0.12, step_oct=4, min_side=28):
    """Descending scale list from smax to smin, geometric."""
    r = 2.0 ** (1.0 / step_oct)
    out = []
    s = smax
    while s >= smin - 1e-9:
        out.append(float(s))
        s /= r
    return out

def resize_image(img, scale):
    h0,w0 = img.shape[:2]
    nw=max(1,int(round(w0*scale))); nh=max(1,int(round(h0*scale)))
    if nw==w0 and nh==h0: return img
    return cv2.resize(img,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)

def box_iou(a,b):
    # a,b [x1,y1,x2,y2] inclusive 1-based or continuous; formula without +1 fine for training
    w = min(a[2],b[2]) - max(a[0],b[0])
    h = min(a[3],b[3]) - max(a[1],b[1])
    if w <= 0 or h <= 0: return 0.0
    inter = w*h
    aa = max(0.0,(a[2]-a[0]))*max(0.0,(a[3]-a[1]))
    ab = max(0.0,(b[2]-b[0]))*max(0.0,(b[3]-b[1]))
    return inter/(aa+ab-inter+1e-9)

def make_components(annotations, ncomp_map=None, min_blocks=10, max_blocks=24, nbins=NBINS):
    """Build per-class aspect components and filter shapes from training boxes.
    annotations: dict image_id -> list of (cls, x1,y1,x2,y2,difficult)
    Returns dict cls -> list of dict(bh,bw,ar) and list annotations per comp.
    """
    # candidate block shapes
    cands=[]
    for bh in range(2,8):
        for bw in range(2,8):
            n=bh*bw
            if min_blocks <= n <= max_blocks:
                ar=(bw+1)/(bh+1)
                cands.append((bh,bw,ar))
    comps={}; assigns={}
    for ci,cls in enumerate(CLASSES):
        ars=[]; objs=[]
        for iid, objs_i in annotations.items():
            for (c,x1,y1,x2,y2,d) in objs_i:
                if c!=cls or d: continue
                w=max(1.0,x2-x1+1); h=max(1.0,y2-y1+1)
                ars.append(math.log(w/h)); objs.append((iid,x1,y1,x2,y2))
        ars=np.array(ars); K = (ncomp_map or {}).get(cls, 2)
        if len(objs)==0:
            comps[cls]=[]; assigns[cls]={}; continue
        K=min(K,max(1,len(objs)//20))
        if K<=1:
            labels=np.zeros(len(objs),int)
            centers=np.array([np.median(ars)])
        else:
            # 1D quantile split; more robust than kmeans for skewed aspect ratios
            order=np.argsort(ars)
            labels=np.empty(len(objs),int)
            for k in range(K):
                lo=order[int(round(k*len(objs)/K)):int(round((k+1)*len(objs)/K))]
                labels[lo]=k
            centers=np.array([np.median(ars[labels==k]) if np.any(labels==k) else np.median(ars) for k in range(K)])
            # one Lloyds refinement (allowed discrete assignment)
            for _ in range(5):
                dist=np.abs(ars[:,None]-centers[None,:])
                labels=np.argmin(dist,axis=1)
                for k in range(K):
                    if np.any(labels==k): centers[k]=np.median(ars[labels==k])
        cl=[]
        for k in range(K):
            if not np.any(labels==k): continue
            target_ar=float(math.exp(centers[k]))
            # choose candidate shape minimizing log aspect mismatch; tie break larger blocks up to 18
            best=None
            for bh,bw,ar in cands:
                cost=abs(math.log(ar/target_ar)) + 0.003*abs(bh*bw-16)
                if best is None or cost<best[0]: best=(cost,bh,bw,ar)
            cl.append(dict(bh=int(best[1]),bw=int(best[2]),ar=float(best[3]),
                           n=int(np.sum(labels==k))))
        comps[cls]=cl; assigns[cls]=(labels,objs)
    return comps, assigns

def read_annotations(ann_dir):
    ann={}
    for f in glob.glob(os.path.join(ann_dir,'*.xml')):
        iid=os.path.splitext(os.path.basename(f))[0]
        objs=[]
        for o in ET.parse(f).findall('object'):
            x1,y1,x2,y2=[float(o.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
            objs.append((o.findtext('name'),x1,y1,x2,y2,int(o.findtext('difficult'))))
        ann[iid]=objs
    return ann

def load_image_list(input_dir):
    fs=sorted(glob.glob(os.path.join(input_dir,'*.jpg')))
    return [(os.path.splitext(os.path.basename(f))[0], f) for f in fs]

def candidate_shapes(comps):
    shapes={}
    for cls in CLASSES:
        for j,c in enumerate(comps[cls]):
            shapes.setdefault((c['bh'],c['bw']),[]).append((cls,j))
    return shapes
