"""Region features: mirror-averaged HOG + HSV colour histogram + geometry."""
import numpy as np, cv2
from ss import proposals

HOG = cv2.HOGDescriptor((64,64),(16,16),(16,16),(8,8),9)
DH = 576; DC = 64; DG = 5
DIM = DH + DC + DG
RUNS = [('rgb',80.0),('rgb',250.0),('hsv',150.0),('lab',150.0)]
DOWN = 0.6
MAXB = 1500

def get_boxes(img):
    H, W = img.shape[:2]
    im = cv2.resize(img, (max(1,int(W*DOWN)), max(1,int(H*DOWN))))
    spaces = {'rgb': im, 'hsv': cv2.cvtColor(im, cv2.COLOR_BGR2HSV), 'lab': cv2.cvtColor(im, cv2.COLOR_BGR2Lab)}
    allB = []
    for sp, sc in RUNS:
        B = proposals(spaces[sp], max_boxes=450, fz_scale=sc, min_side=6)
        allB.append(B / DOWN)
    B = np.concatenate(allB) if allB else np.zeros((0,4), np.float32)
    B = np.clip(B, 0, [W-1, H-1, W-1, H-1])
    # dedup small-first
    areas = (B[:,2]-B[:,0]+1)*(B[:,3]-B[:,1]+1)
    order = np.argsort(areas, kind='stable')
    B = B[order]; areas = areas[order]
    keep = []
    for i in range(len(B)):
        if keep:
            K = np.array(keep[-60:])
            kb = B[K]; ka = areas[K]
            x1 = np.maximum(B[i,0], kb[:,0]); y1 = np.maximum(B[i,1], kb[:,1])
            x2 = np.minimum(B[i,2], kb[:,2]); y2 = np.minimum(B[i,3], kb[:,3])
            inter = np.maximum(0, x2-x1+1)*np.maximum(0, y2-y1+1)
            iou = inter/(areas[i]+ka-inter)
            if iou.max() > 0.93: continue
        keep.append(i)
        if len(keep) >= MAXB: break
    return np.ascontiguousarray(B[keep], np.float32)

def feat_patch(patch):
    p = cv2.resize(patch, (64,64), interpolation=cv2.INTER_LINEAR)
    h1 = HOG.compute(p).ravel()
    h2 = HOG.compute(p[:, ::-1]).ravel()
    hog = (h1 + h2) * 0.5
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    ch = cv2.calcHist([hsv], [0,1,2], None, [4,4,4], [0,180,0,256,0,256]).ravel()
    ch /= max(ch.sum(), 1)
    return hog, ch

def extract_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        img = np.zeros((64,64,3), np.uint8)
    H, W = img.shape[:2]
    B = get_boxes(img)
    n = len(B)
    F = np.zeros((n, DIM), np.float32)
    for i in range(n):
        x1,y1,x2,y2 = B[i]
        ix1 = max(0, int(np.floor(x1))); iy1 = max(0, int(np.floor(y1)))
        ix2 = min(W, int(np.ceil(x2))+1); iy2 = min(H, int(np.ceil(y2))+1)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        hog, ch = feat_patch(img[iy1:iy2, ix1:ix2])
        F[i, :DH] = hog
        F[i, DH:DH+DC] = ch
        cx = (x1+x2)/2/W; cy = (y1+y2)/2/H
        w = (x2-x1+1)/W; h = (y2-y1+1)/H
        F[i, DH+DC:] = [0.3*cx, 0.3*cy, 0.3*w, 0.3*h, 0.15*np.log(max(w,1e-3)/max(h,1e-3))]
    return B, F.astype(np.float16), (W, H)

# ---- unified HOG + SIFT-BoW feature extraction ----
from siftfeat import image_sift, assign_words, spm_hist
K=256; CELLS=5; DS=K*CELLS
DIM_FULL = DIM + DS + DC + DG   # 645 + 1349 = 1994

def extract_image_full(img_path, cb):
    img = cv2.imread(img_path)
    if img is None: img = np.zeros((64,64,3), np.uint8)
    H, W = img.shape[:2]
    B = get_boxes(img)
    n = len(B)
    F = np.zeros((n, DIM_FULL), np.float32)
    # SIFT-BoW SPM
    pts, des = image_sift(img, 700)
    if len(des):
        des = des/np.maximum(np.linalg.norm(des,axis=1,keepdims=True),1e-6)
        words = assign_words(des, cb)
    else:
        words = np.zeros(0, np.int32)
    Hh = spm_hist(pts, words, B, K, CELLS, H=H, W=W).reshape(n, CELLS, K)
    Hh /= np.maximum(Hh.sum(2, keepdims=True), 1)
    Hh = np.sqrt(Hh).reshape(n, DS)*2.0
    F[:, DIM:DIM+DS] = Hh
    for i in range(n):
        x1,y1,x2,y2 = B[i]
        ix1=max(0,int(np.floor(x1))); iy1=max(0,int(np.floor(y1)))
        ix2=min(W,int(np.ceil(x2))+1); iy2=min(H,int(np.ceil(y2))+1)
        w=(x2-x1+1)/W; h=(y2-y1+1)/H
        geo=[0.3*(x1+x2)/2/W,0.3*(y1+y2)/2/H,0.3*w,0.3*h,0.15*np.log(max(w,1e-3)/max(h,1e-3))]
        F[i, DH+DC:DIM] = geo
        F[i, DIM+DS+DC:DIM_FULL] = geo
        if ix2<=ix1 or iy2<=iy1: continue
        patch = img[iy1:iy2, ix1:ix2]
        hog, ch = feat_patch(patch)
        F[i,:DH]=hog; F[i,DH:DH+DC]=ch
        p32=cv2.resize(patch,(32,32))
        hsv=cv2.cvtColor(p32,cv2.COLOR_BGR2HSV)
        ch2=cv2.calcHist([hsv],[0,1,2],None,[4,4,4],[0,180,0,256,0,256]).ravel()
        ch2/=max(ch2.sum(),1)
        F[i,DIM+DS:DIM+DS+DC]=np.sqrt(ch2)
    return B, F.astype(np.float16), (W,H)
