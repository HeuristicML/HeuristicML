import os
for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[_k]='1'
import sys,time,pickle,argparse,math
from collections import defaultdict
import numpy as np, cv2
import multiprocessing as mp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import detlib as D, detect_core as DC

def nms_np(scores, boxes, thr, cap):
    """boxes Nx4; return kept indices into input."""
    n=len(scores)
    if n==0: return np.zeros((0,),np.int64)
    order=np.argsort(-scores)
    sc=scores[order]; bx=boxes[order]
    keep_idx=[]
    idxs=order.copy()
    while len(sc)>0 and len(keep_idx)<cap:
        keep_idx.append(int(idxs[0]))
        if len(sc)==1: break
        a=bx[0]
        w=np.minimum(a[2],bx[1:,2])-np.maximum(a[0],bx[1:,0])
        h=np.minimum(a[3],bx[1:,3])-np.maximum(a[1],bx[1:,1])
        inter=np.maximum(0,w)*np.maximum(0,h)
        aa=max(0.0,a[2]-a[0])*max(0.0,a[3]-a[1])
        ab=np.maximum(0,bx[1:,2]-bx[1:,0])*np.maximum(0,bx[1:,3]-bx[1:,1])
        iou=inter/(aa+ab-inter+1e-9)
        m=iou<thr
        sc=sc[1:][m]; bx=bx[1:][m]; idxs=idxs[1:][m]
    return np.array(keep_idx,np.int64)

_G_MODEL=None; _G_ARGS=None
def _init(model,args):
    global _G_MODEL,_G_ARGS
    cv2.setNumThreads(1); _G_MODEL=model; _G_ARGS=args
    DC.init_worker(model['filter_maps'],model['weights'],model['scales'])

def _work(item):
    iid,path=item
    img=cv2.imread(path)
    if img is None: return iid,{}
    H,W=img.shape[:2]
    mdl=_G_MODEL; args=_G_ARGS
    scales=mdl['scales']; fmaps=mdl['filter_maps']; bounds=mdl.get('scale_bounds',{}); calib=mdl.get('calib',{}) if args.use_calib else {}
    w1=mdl['weights_stage1']; w2=mdl['weights']; fmeans=mdl.get('feat_means',{})
    # compute grids
    grids=[]
    for s in scales:
        G=D.hog_grid(img,s)
        grids.append(G)
    # group by shape
    by_shape=defaultdict(list)
    for fi,fm in enumerate(fmaps):
        key=(fm['cls'],fm['ci'])
        w,b=w1[fi]
        by_shape[fm['shape']].append((fi,fm,w,b))
    raw=defaultdict(lambda: ([],[]))  # fi -> scores, boxes with idx metadata? store arrays
    recs=defaultdict(list)  # fi -> list tuples (score,si,rr,cc,x1,y1,x2,y2)
    for si,s in enumerate(scales):
        G=grids[si]
        if G.size==0: continue
        for shape,flist in by_shape.items():
            bh,bw=shape
            if G.shape[0]<bh or G.shape[1]<bw: continue
            use=[z for z in flist if (z[0] not in bounds) or (bounds[z[0]][0]-1e-9<=s<=bounds[z[0]][1]+1e-9)]
            if not use: continue
            S,X=DC.score_grid_shape(G,use)
            OR=G.shape[0]-bh+1; OC=G.shape[1]-bw+1
            wp=D.STRIDE*(bw+1); hp=D.STRIDE*(bh+1)
            for j,(fi,fm,w,b) in enumerate(use):
                v=S[:,j]; kk=min(args.k_level,len(v))
                idx=np.argpartition(v,-kk)[-kk:] if kk<len(v) else np.arange(len(v))
                rows=idx//OC; cols=idx%OC
                vals=v[idx]
                x1=cols*(D.STRIDE/s)+1.0; y1=rows*(D.STRIDE/s)+1.0
                x2=(cols*D.STRIDE+wp)/s; y2=(rows*D.STRIDE+hp)/s
                for t in range(len(idx)):
                    recs[fi].append((float(vals[t]),si,int(rows[t]),int(cols[t]),float(x1[t]),float(y1[t]),min(float(W),float(x2[t])),min(float(H),float(y2[t]))))
    # per-component NMS with stage1 scores
    comp_kept=defaultdict(list)
    for fi,lst in recs.items():
        if not lst: continue
        sc=np.array([z[0] for z in lst],np.float32)
        bx=np.array([[z[4],z[5],z[6],z[7]] for z in lst],np.float32)
        keep=nms_np(sc,bx,args.cand_nms,args.cand_keep)
        for k in keep: comp_kept[fi].append(lst[int(k)])
    # stage2 rescore & class merge
    cls_cands=defaultdict(list)
    for fi,lst in comp_kept.items():
        fm=fmaps[fi]; bh,bw=fm['shape']; w,b=w2[(fm['cls'],fm['ci'])]; cls=fm['cls']
        for rec in lst:
            sc1,si,rr,cc,x1,y1,x2,y2=rec
            G=grids[si]
            if G.size==0 or rr+bh>G.shape[0] or cc+bw>G.shape[1]: continue
            feat=G[rr:rr+bh,cc:cc+bw].reshape(-1)
            fmn=fmeans.get(fi)
            if fmn is not None: feat=feat-fmn[si]
            s2=float(feat@w+b)
            cb=calib.get((fi,float(scales[si])))
            if cb is not None: s2=(s2-cb[0])/max(cb[1],1e-3)
            cls_cands[cls].append((s2,x1,y1,x2,y2,fi))
    # class NMS
    out={}
    for cls,lst in cls_cands.items():
        if not lst: continue
        sc=np.array([z[0] for z in lst],np.float32)
        bx=np.array([[z[1],z[2],z[3],z[4]] for z in lst],np.float32)
        keep=nms_np(sc,bx,args.nms,args.class_cap)
        rows=[]
        for k in keep:
            z=lst[int(k)]
            rows.append((z[0],z[1],z[2],z[3],z[4]))
        out[cls]=rows
    return iid,out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--input_dir',required=True)
    ap.add_argument('--out_dir',required=True)
    ap.add_argument('--k_level',type=int,default=30)
    ap.add_argument('--cand_keep',type=int,default=120)
    ap.add_argument('--cand_nms',type=float,default=0.45)
    ap.add_argument('--nms',type=float,default=0.45)
    ap.add_argument('--class_cap',type=int,default=50)
    ap.add_argument('--use_calib',type=int,default=1)
    ap.add_argument('--nproc',type=int,default=4)
    ap.add_argument('--max_images',type=int,default=0)
    args=ap.parse_args()
    mdl=pickle.load(open(args.model,'rb'))
    images=D.load_image_list(args.input_dir)
    if args.max_images>0: images=images[:args.max_images]
    print('cascade predict images',len(images),'filters',len(mdl['filter_maps']),'stage1', 'weights_stage1' in mdl,flush=True)
    os.makedirs(args.out_dir,exist_ok=True)
    files={c:open(os.path.join(args.out_dir,f'comp3_det_test_{c}.txt'),'w') for c in D.CLASSES}
    t0=time.time(); nimg=0; ndet=0
    ctx=mp.get_context('fork')
    with ctx.Pool(args.nproc,initializer=_init,initargs=(mdl,args)) as pool:
        for iid,clean in pool.imap_unordered(_work,images,chunksize=4):
            nimg+=1
            for cls,rows in clean.items():
                f=files[cls]
                for sc,x1,y1,x2,y2 in rows:
                    if not (math.isfinite(sc) and math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)): continue
                    if x2<=x1 or y2<=y1: continue
                    f.write(f'{iid} {sc:.6f} {x1:.3f} {y1:.3f} {x2:.3f} {y2:.3f}\n'); ndet+=1
            if nimg%200==0: print('done',nimg,'det',ndet,'time',round(time.time()-t0,1),flush=True)
    for f in files.values(): f.close()
    print('finished',nimg,'det',ndet,'time',round(time.time()-t0,1),flush=True)

if __name__=='__main__':
    main()
