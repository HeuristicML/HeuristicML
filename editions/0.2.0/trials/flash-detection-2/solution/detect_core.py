import os, sys, time, math, pickle
from collections import defaultdict
import numpy as np
import cv2
import detlib as D

# Globals used by workers (set via initializer)
_W_FMAPS = None
_W_WEIGHTS = None
_W_SCALES = None

def init_worker(fmaps, weights, scales):
    global _W_FMAPS, _W_WEIGHTS, _W_SCALES
    cv2.setNumThreads(1)
    _W_FMAPS = fmaps
    _W_WEIGHTS = weights
    _W_SCALES = scales

def _group_by_shape(fmaps, weights):
    by_shape=defaultdict(list)
    for fi,fm in enumerate(fmaps):
        key=(fm['cls'],fm['ci'])
        if key in weights:
            by_shape[fm['shape']].append((fi,fm,weights[key][0],weights[key][1]))
    return by_shape

def score_grid_shape(G, flist):
    """Compute S (positions,F) for filters on one grid. flist items (fi,fm,w,b)."""
    bh,bw = flist[0][1]['shape']
    R,C,dd = G.shape
    if R<bh or C<bw: return None,None
    K=bh*bw*dd
    v=np.lib.stride_tricks.sliding_window_view(G,(bh,bw,dd))
    X=v.reshape(-1,K)
    Wmat=np.stack([z[2] for z in flist],0).astype(np.float32, copy=False)
    bvec=np.array([z[3] for z in flist],np.float32)
    S = X @ Wmat.T
    S += bvec[None,:]
    return S, X

def detect_image(img, scales, fmaps, weights, k_level=4, nms=0.45, per_comp_nms=0.45,
                 class_cap=30, collect_feat=False, per_img_comp=5, score_floor=-1e9,
                 return_per_comp=False, scale_bounds=None, calib=None):
    """Detect all classes in one image.
    Returns dict cls -> list of (score,x1,y1,x2,y2,ci) after NMS.
    If collect_feat, also returns dict comp_idx -> list of (score,x1,y1,x2,y2,s,rr,cc,feat)
    for top false/any candidates per component (prior per-class NMS but per-component NMS).
    """
    H0,W0 = img.shape[:2]
    by_shape = _group_by_shape(fmaps, weights)
    # raw candidate records per component index
    comp_cands = defaultdict(list)
    comp_feats = defaultdict(list)
    for s in scales:
        G = D.hog_grid(img, s)
        if G.size==0: continue
        R,C,dd = G.shape
        for shape, flist in by_shape.items():
            bh,bw = shape
            if R<bh or C<bw: continue
            use = flist
            if scale_bounds is not None:
                use = [z for z in flist if (z[0] not in scale_bounds) or (scale_bounds[z[0]][0] <= s <= scale_bounds[z[0]][1])]
                if not use: continue
            S, X = score_grid_shape(G, use)
            OR=R-bh+1; OC=C-bw+1
            wp=D.STRIDE*(bw+1); hp=D.STRIDE*(bh+1)
            for j,(fi,fm,w,b) in enumerate(use):
                vcol=S[:,j]
                if calib is not None:
                    cb = calib.get((fi, float(s)))
                    if cb is not None:
                        vcol = (vcol - cb[0]) / max(cb[1], 1e-3)
                n=len(vcol)
                kk = k_level if k_level < n else n
                if kk < n:
                    idx=np.argpartition(vcol, -kk)[-kk:]
                else:
                    idx=np.arange(n)
                vals=vcol[idx]
                # apply floor
                good=vals > score_floor
                if not np.any(good): continue
                idx=idx[good]; vals=vals[good]
                rows=idx//OC; cols=idx%OC
                # convert vectorized
                x1=cols*(D.STRIDE/s) + 1.0
                y1=rows*(D.STRIDE/s) + 1.0
                x2=(cols*D.STRIDE + wp)/s
                y2=(rows*D.STRIDE + hp)/s
                # clip to image bounds (in 1-based pixels)
                x1=np.maximum(1.0,x1); y1=np.maximum(1.0,y1)
                x2=np.minimum(float(W0),x2); y2=np.minimum(float(H0),y2)
                ci=fm['ci']; cls=fm['cls']
                for t in range(len(idx)):
                    rec=(float(vals[t]),float(x1[t]),float(y1[t]),float(x2[t]),float(y2[t]),
                         ci,float(s),int(rows[t]),int(cols[t]))
                    comp_cands[(fi)].append(rec)
                    if collect_feat:
                        comp_feats[fi].append((idx[t], rec))
    # Per-component NMS and select top candidates (for mining or to feed class NMS)
    comp_top=defaultdict(list)
    comp_feat_out=defaultdict(list)
    for fi, lst in comp_cands.items():
        fm=fmaps[fi]
        lst.sort(key=lambda z:-z[0])
        kept=[]
        keep_idx=[]
        for rec in lst:
            if rec[0] <= score_floor: continue
            box=(rec[1],rec[2],rec[3],rec[4])
            ok=True
            for krec in kept:
                if D.box_iou(box,(krec[1],krec[2],krec[3],krec[4])) >= per_comp_nms:
                    ok=False; break
            if ok:
                kept.append(rec)
                if collect_feat: keep_idx.append(rec)
                if len(kept) >= (per_img_comp if collect_feat else 40):
                    break
        comp_top[fi]=kept
        if collect_feat:
            # retrieve features for kept records: need map rec to original position
            pass
    # Class merge: gather all component kept (cap 40 each), NMS per class
    cls_lists=defaultdict(list)
    for fi,lst in comp_top.items():
        cls=fmaps[fi]['cls']
        for rec in lst:
            cls_lists[cls].append((rec[0],rec[1],rec[2],rec[3],rec[4],rec[5],fi))
    out={}
    for cls,lst in cls_lists.items():
        lst.sort(key=lambda z:-z[0])
        kept=[]
        for rec in lst:
            box=(rec[1],rec[2],rec[3],rec[4])
            ok=True
            for krec in kept:
                if D.box_iou(box,(krec[1],krec[2],krec[3],krec[4])) >= nms:
                    ok=False; break
            if ok:
                kept.append(rec)
                if len(kept)>=class_cap: break
        out[cls]=kept
    if collect_feat:
        # We only need component top records (metadata), not features here; caller can re-extract exact.
        per_comp = {fi: [(rec[0],rec[1],rec[2],rec[3],rec[4],rec[5],rec[6],rec[7],rec[8]) for rec in lst]
                    for fi,lst in comp_top.items()}
        return out, per_comp
    return out

def worker_detect(task):
    """task=(iid, path, gt_list). Returns iid and per-comp top metadata candidates."""
    iid, path, gts = task
    img=cv2.imread(path)
    if img is None: return iid, {}
    out, per_comp = detect_image(img, _W_SCALES, _W_FMAPS, _W_WEIGHTS,
                                 k_level=3, nms=0.45, per_comp_nms=0.45,
                                 class_cap=30, collect_feat=True, per_img_comp=4,
                                 score_floor=-1e9, return_per_comp=True)
    # Filter per component: exclude candidates overlapping any same-class GT >=0.5
    res={}
    for fi,lst in per_comp.items():
        cls=_W_FMAPS[fi]['cls']
        cls_gts=[g for g in gts if g[0]==cls]
        goods=[]
        for rec in lst[:4]:
            box=(rec[1],rec[2],rec[3],rec[4])
            skip=False
            for (c,x1,y1,x2,y2,d) in cls_gts:
                if D.box_iou(box,(x1,y1,x2,y2)) >= 0.5:
                    skip=True; break
            if not skip:
                goods.append((rec[0], rec[1],rec[2],rec[3],rec[4], rec[5],rec[6],rec[7],rec[8], fi))
        if goods: res[fi]=goods
    return iid, res

def worker_extract_batch(task):
    """task = (path, scale, list[(unique_key, fi, rr, cc, bh, bw)]). Return list[(key, feat)]."""
    path, scale, items = task
    img=cv2.imread(path)
    if img is None: return []
    G=D.hog_grid(img, scale)
    out=[]
    for key,fi,rr,cc,bh,bw in items:
        if G.size==0 or rr+bh>G.shape[0] or cc+bw>G.shape[1]: continue
        feat=G[rr:rr+bh, cc:cc+bw, :].reshape(-1).astype(np.float32,copy=True)
        out.append((key,feat))
    return out
