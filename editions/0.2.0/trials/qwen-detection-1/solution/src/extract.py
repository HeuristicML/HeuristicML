"""Parallel unified proposal + HOG + SIFT-BoW feature extraction."""
import os, time, glob, numpy as np, multiprocessing as mp
import cv2
from common import list_images, load_ann, ann_path, iou_matrix
from features import extract_image_full, DIM_FULL, MAXB

_CB = None
def _init(cb):
    global _CB; cv2.setNumThreads(1); _CB = cb

def _work(args):
    idx, path = args
    B, F, (W, H) = extract_image_full(path, _CB)
    n = len(B)
    ap = ann_path(path)
    if os.path.exists(ap):
        W2, H2, G, gc, gd = load_ann(ap)
    else:
        G = np.zeros((0,4),np.float32); gc = np.zeros(0,np.int8); gd = np.zeros(0,np.int8)
    if len(G) and n:
        M = iou_matrix(B, G)
        best = M.argmax(1); bi = M[np.arange(n), best]; mx = M.max(1)
        dm = gd == 1
        di = M[:, dm].max(1) if dm.any() else np.zeros(n, np.float32)
    else:
        best = np.zeros(n,np.int64); bi=np.zeros(n,np.float32); mx=np.zeros(n,np.float32); di=np.zeros(n,np.float32)
    return idx, n, B, F, best.astype(np.int16), bi.astype(np.float16), mx.astype(np.float16), di.astype(np.float16), (W,H)

def extract(dirs, cache_dir, cb, workers=4, reuse=True, direct=False):
    if direct:
        paths=[]
        for d in dirs: paths += sorted(glob.glob(os.path.join(d,'*.jpg')))
    else:
        paths = list_images(dirs)
    n=len(paths)
    os.makedirs(cache_dir, exist_ok=True)
    mm_path=os.path.join(cache_dir,'comb.mm'); meta_path=os.path.join(cache_dir,'meta.npz')
    shape=(n,MAXB,DIM_FULL)
    if reuse and os.path.exists(meta_path) and os.path.exists(mm_path):
        m=np.load(meta_path)
        if m['paths'].shape[0]==n and list(m['paths'])==paths:
            print('reuse cache',cache_dir,flush=True)
            return paths, np.memmap(mm_path,dtype=np.float16,mode='r',shape=shape), m
    with open(mm_path,'wb') as f: f.truncate(n*MAXB*DIM_FULL*2)
    mm=np.memmap(mm_path,dtype=np.float16,mode='r+',shape=shape)
    offsets=np.arange(n+1,dtype=np.int64)*MAXB; counts=np.zeros(n,np.int64)
    total=n*MAXB
    boxes=np.zeros((total,4),np.float32); best=np.zeros(total,np.int16)
    bi=np.zeros(total,np.float16); mx=np.zeros(total,np.float16); di=np.zeros(total,np.float16)
    sizes=np.zeros((n,2),np.int32)
    ctx=mp.get_context('spawn'); t0=time.time(); done=0
    with ctx.Pool(workers,initializer=_init,initargs=(cb,)) as pool:
        for idx,nb,B,F,bv,biv,mxv,div,sz in pool.imap_unordered(_work,list(enumerate(paths)),chunksize=4):
            a=idx*MAXB; counts[idx]=nb
            mm[idx,:nb]=F
            boxes[a:a+nb]=B; best[a:a+nb]=bv; bi[a:a+nb]=biv; mx[a:a+nb]=mxv; di[a:a+nb]=div; sizes[idx]=sz
            done+=1
            if done%250==0: print('extract',done,'/',n,'t',round(time.time()-t0,1),flush=True)
    mm.flush(); del mm
    np.savez(meta_path,paths=np.array(paths),offsets=offsets,counts=counts,boxes=boxes,best=best,bi=bi,mx=mx,di=di,sizes=sizes)
    m=np.load(meta_path)
    return paths, np.memmap(mm_path,dtype=np.float16,mode='r',shape=shape), m
