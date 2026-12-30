"""Score cached region features, regress boxes, NMS, write VOC detection files."""
import os, numpy as np
from common import CLASSES

def nms(boxes, scores, thr=0.5, maxn=30):
    if len(boxes)==0: return []
    order = np.argsort(-scores, kind='stable')
    x1,y1,x2,y2 = boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
    areas = (x2-x1+1)*(y2-y1+1)
    keep = []
    while len(order) and len(keep) < maxn:
        i = order[0]; keep.append(i)
        if len(order)==1: break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2-xx1+1)*np.maximum(0, yy2-yy1+1)
        iou = inter/(areas[i]+areas[rest]-inter)
        order = rest[iou <= thr]
    return keep

def regress(B, X, reg):
    # reg: (4, D+1)
    D = X.shape[1]
    pred = X @ reg[:, :D].T + reg[:, D]
    dx,dy,dw,dh = pred[:,0],pred[:,1],pred[:,2],pred[:,3]
    dw = np.clip(dw, -1.5, 1.5); dh = np.clip(dh, -1.5, 1.5)
    pw = B[:,2]-B[:,0]+1; ph = B[:,3]-B[:,1]+1
    cx = (B[:,0]+B[:,2])/2 + dx*pw
    cy = (B[:,1]+B[:,3])/2 + dy*ph
    nw = pw*np.exp(dw); nh = ph*np.exp(dh)
    out = np.stack([cx-nw/2, cy-nh/2, cx+nw/2, cy+nh/2], 1)
    return out

def detect(paths, mm, meta, model, out_dir, nms_thr=0.5, topk=100, maxn=30, reg_min_score=0.0):
    os.makedirs(out_dir, exist_ok=True)
    mm = mm.reshape(-1, mm.shape[-1])
    W = model['W'].astype(np.float32); REG = model['REG']
    offsets = meta['offsets']; counts = meta['counts']; boxes = meta['boxes']; sizes = meta['sizes']
    files = [open(os.path.join(out_dir, f'comp3_det_test_{c}.txt'), 'w') for c in CLASSES]
    for i, p in enumerate(paths):
        a = offsets[i]; b = a + counts[i]
        stem = os.path.splitext(os.path.basename(p))[0]
        if b <= a: continue
        X = np.asarray(mm[a:b], np.float32)
        B = boxes[a:b].copy()
        sc = X @ W.T
        Wi, Hi = sizes[i]
        for c in range(20):
            s = sc[:, c]
            if len(s) > topk:
                cand = np.argpartition(-s, topk)[:topk]
            else:
                cand = np.arange(len(s))
            cand = cand[np.argsort(-s[cand], kind='stable')]
            Bc = B[cand].copy()
            if REG[c].any() and s[cand[0]] > reg_min_score:
                hi = s[cand] > reg_min_score
                Bc[hi] = regress(Bc[hi], X[cand[hi]], REG[c])
            Bc[:,0] = np.clip(Bc[:,0], 0, Wi-1); Bc[:,1] = np.clip(Bc[:,1], 0, Hi-1)
            Bc[:,2] = np.clip(Bc[:,2], 0, Wi-1); Bc[:,3] = np.clip(Bc[:,3], 0, Hi-1)
            keep = nms(Bc, s[cand], nms_thr, maxn)
            f = files[c]
            for k in keep:
                x1,y1,x2,y2 = Bc[k]
                f.write(f'{stem} {s[cand[k]]:.6f} {x1+1:.2f} {y1+1:.2f} {x2+1:.2f} {y2+1:.2f}\n')
    for f in files: f.close()
