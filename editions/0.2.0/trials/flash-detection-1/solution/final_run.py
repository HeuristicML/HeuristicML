import os, glob, math, time, argparse, pickle
import numpy as np, cv2
from numpy.lib.stride_tricks import sliding_window_view
from detlib import CLASSES, parse_annotations, fit_projection, box_iou, solve_ridge, train_ridge_component
from std_pipeline import (SHAPES_STD, SHAPE_LOG_STD, build_components_std,
                          positive_pass_std, mining_pass_std, train_filters_std, nms_std)
from hogstd import extract_pyr_std, get_patch_std, extract_canonical_patch
from std_pipeline import _jitter_boxes
from sklearn.ensemble import RandomForestClassifier

G_POOL = 6

# ---------- pooled patch features ----------
_POOL_CACHE = {}
def pool_matrix(hb, wb, G=G_POOL):
    key=(hb,wb,G)
    m=_POOL_CACHE.get(key)
    if m is None:
        nb=hb*wb; bins=G*G
        M=np.zeros((nb,bins),np.float32)
        rb=np.clip(((np.arange(hb)+0.5)*G/hb).astype(int),0,G-1)
        cb=np.clip(((np.arange(wb)+0.5)*G/wb).astype(int),0,G-1)
        cnt=np.zeros(bins,np.float32)
        for r in range(hb):
            for q in range(wb):
                b=rb[r]*G+cb[q]; M[r*wb+q,b]=1.0; cnt[b]+=1.0
        M/=np.maximum(cnt[None,:],1.0)
        _POOL_CACHE[key]=M
        m=M
    return m

def pool_patches(patches, hb, wb, G=G_POOL):
    # patches: (N, nb*16), k=16
    N=patches.shape[0]; nb=hb*wb
    M=pool_matrix(hb,wb,G)  # nb x bins
    a=patches.reshape(N,nb,16)
    # (N,nb,16) x (nb,bins) -> (N,bins,16)
    out=np.einsum('nbd,bo->nod', a, M, optimize=True)
    return np.ascontiguousarray(out.reshape(N,G*G*16))

def geom_feature(box, size, raw, cal, comp_idx, c):
    W,H=size; x1,y1,x2,y2=box
    bw=max(1e-3,x2-x1); bh=max(1e-3,y2-y1)
    return np.array([
        (x1+x2)/(2.0*W), (y1+y2)/(2.0*H),
        bw/W, bh/H,
        math.sqrt(max(1e-6,(bw*bh)/(W*H))),
        math.log(bw/bh),
        float(raw), float(cal),
        1.0 if comp_idx==0 else 0.0,
        1.0 if comp_idx==1 else 0.0,
        math.log(max(1.0,float(c))),
        math.log(float(W)/H),
        math.log(float(W*H))
    ], dtype=np.float32)

# ---------- scan producing pooled patch features ----------

def make_img_context(bgr, pyr):
    # global HOG scene descriptor from coarse scale c=16 (or 8/12 fallback)
    v=None
    for c in (16,12,20,8):
        if c in pyr:
            v=pyr[c][0]; break
    if v is None:
        gh=256
    else:
        R,C,k=v.shape
        gh=pool_patches(v.reshape(1,-1),R,C,4).reshape(-1) if R>=1 and C>=1 else np.zeros(256,np.float32)
    # global color 4x4 grid + global mean/std
    small=cv2.resize(bgr,(4,4),interpolation=cv2.INTER_AREA).astype(np.float32)/255.0
    gcol=small.reshape(-1)
    glob=bgr.astype(np.float32)/255.0
    gmean=glob.mean(axis=(0,1)); gstd=glob.std(axis=(0,1))
    return np.concatenate([gh.astype(np.float32),gcol,gmean,gstd]).astype(np.float32)

def make_color_integrals(bgr):
    arr=bgr.astype(np.float32)/255.0
    chans=[arr[:,:,c] for c in range(3)]
    allc=chans+[ch*ch for ch in chans]
    ints=np.stack([cv2.integral(ch.astype(np.float64)) for ch in allc],axis=0)
    return ints

def query_color_feats(ints, boxes, W, H):
    B=len(boxes)
    if B==0: return np.zeros((0,9),np.float32)
    bx=np.asarray(boxes,np.float32)
    x1=np.clip(np.floor(bx[:,0]).astype(np.int32),0,W); y1=np.clip(np.floor(bx[:,1]).astype(np.int32),0,H)
    x2=np.clip(np.ceil(bx[:,2]).astype(np.int32),0,W); y2=np.clip(np.ceil(bx[:,3]).astype(np.int32),0,H)
    def rs(xa,ya,xb,yb):
        return (ints[:,yb,xb]-ints[:,ya,xb]-ints[:,yb,xa]+ints[:,ya,xa])
    s=rs(x1,y1,x2,y2); area=np.maximum(1,(x2-x1)*(y2-y1)).astype(np.float64)
    mean=s[:3]/area[None,:]; msq=s[3:]/area[None,:]
    std=np.sqrt(np.maximum(0.0,msq-mean*mean))
    # expanded context box
    bwx=np.maximum(1,bx[:,2]-bx[:,0]); bhy=np.maximum(1,bx[:,3]-bx[:,1])
    cx1=np.clip(np.floor(bx[:,0]-0.25*bwx).astype(np.int32),0,W); cy1=np.clip(np.floor(bx[:,1]-0.25*bhy).astype(np.int32),0,H)
    cx2=np.clip(np.ceil(bx[:,2]+0.25*bwx).astype(np.int32),0,W); cy2=np.clip(np.ceil(bx[:,3]+0.25*bhy).astype(np.int32),0,H)
    cs=rs(cx1,cy1,cx2,cy2); carea=np.maximum(1,(cx2-cx1)*(cy2-cy1)).astype(np.float64)
    ring=(cs[:3]-s[:3])/np.maximum(1.0,(carea-area))[None,:]
    return np.concatenate([mean,std,ring],axis=0).T.astype(np.float32)

def scan_pyr_pooled(pyr, class_filters, stride=2, per_map=8, G=G_POOL):
    shape_groups={}
    for cls,fl in class_filters.items():
        for fi,f in enumerate(fl):
            shape_groups.setdefault(f['shape'],[]).append((cls,fi,f['w'],f.get('b',0.0),f))
    results={}
    for c,(v,cw,ch) in pyr.items():
        R,C,k=v.shape
        for shape,items in shape_groups.items():
            wcell,hcell=shape; hb=hcell-1; wb=wcell-1
            if R<hb or C<wb: continue
            P=sliding_window_view(v,(hb,wb),axis=(0,1))[::stride,::stride]
            pr,pc=P.shape[0],P.shape[1]
            if pr==0 or pc==0: continue
            patches=np.ascontiguousarray(P.transpose(0,1,3,4,2)).reshape(pr*pc,-1)
            Wmat=np.stack([x[2] for x in items],axis=1).astype(np.float32)
            S=patches@Wmat
            all_idx=[]; all_meta=[]
            for jj,(cls,fi,wv,bv,f) in enumerate(items):
                sj=S[:,jj]; m=min(per_map,sj.size)
                idx=np.argpartition(sj,-m)[-m:]
                for ind in idx:
                    val=float(sj[ind]); ir=int(ind)//pc; ic=int(ind)%pc
                    py=ir*stride; px=ic*stride
                    box=(px*cw,py*ch,(px+wcell)*cw,(py+hcell)*ch)
                    raw=val+float(bv)
                    cal=f.get('cal_a',1.0)*raw+f.get('cal_b',0.0)
                    all_idx.append(int(ind))
                    all_meta.append((cls,fi,py,px,box,raw,cal))
            if not all_idx: continue
            sel=patches[np.asarray(all_idx,dtype=np.int64)]
            pfs=pool_patches(sel,hb,wb,G)
            for pf,(cls,fi,py,px,box,raw,cal) in zip(pfs,all_meta):
                results.setdefault(cls,[]).append(dict(shape=shape,c=c,py=py,px=px,box=box,
                                                         raw=raw,cal=cal,comp_idx=fi,pf=pf))
    return results

# ---------- candidate reservoir ----------
class Reservoir:
    def __init__(self, cap, seed=0):
        self.cap=cap; self.items=[]; self.n=0; self.rng=np.random.default_rng(seed)
    def add(self, x):
        self.n+=1
        if len(self.items)<self.cap:
            self.items.append(x)
        else:
            j=int(self.rng.integers(0,self.n))
            if j<self.cap: self.items[j]=x

def best_match_label(box, objs_cls):
    """Returns 1 if matches regular >=.5, -1 if matches difficult >=.5, else 0."""
    best=0.0; diff=False
    for obj in objs_cls:
        v=box_iou(box,obj['box'])
        if v>best:
            best=v; diff=obj['difficult']
    if best>=0.5:
        return -1 if diff else 1
    return 0

def make_cf(comps, filters):
    cf={}
    for cls in CLASSES:
        fl=[]
        for li,f in enumerate(filters[cls]):
            ci=comps[cls][li]
            fl.append(dict(shape=SHAPES_STD[ci],w=f['w'],b=f.get('b',0.0),comp_idx=li,cal_a=f.get('cal_a',1.0),cal_b=f.get('cal_b',0.0)))
        cf[cls]=fl
    return cf

# ---------- stage 2 data collection ----------
def collect_stage2(paths, ann, comps, filters, proj, mean, max_pos=5000, max_neg=14000, verbose=True):
    cf=make_cf(comps,filters)
    pos_r={cls:Reservoir(max_pos,seed=i*2) for i,cls in enumerate(CLASSES)}
    neg_r={cls:Reservoir(max_neg,seed=i*2+1) for i,cls in enumerate(CLASSES)}
    t0=time.time()
    for ii,p in enumerate(paths):
        key=os.path.basename(p)[:-4]; rec=ann.get(key)
        if rec is None: continue
        bgr=cv2.imread(p)
        if bgr is None: continue
        pyr,size=extract_pyr_std(bgr,proj,mean)
        res=scan_pyr_pooled(pyr,cf,stride=2,per_map=8)
        imgctx=make_img_context(bgr,pyr)
        ints=make_color_integrals(bgr); W,H=size
        # organize class objects
        bycls={cls:[] for cls in CLASSES}
        for nm,diff,box in rec['objects']:
            if nm in bycls: bycls[nm].append(dict(box=box,difficult=diff))
        for cls,cands in res.items():
            objs=bycls.get(cls,[])
            lc=query_color_feats(ints,[d['box'] for d in cands],W,H)
            for d,lcf in zip(cands,lc):
                lab=best_match_label(d['box'],objs)
                if lab<0: continue
                gf=geom_feature(d['box'],size,d['raw'],d['cal'],d['comp_idx'],d['c'])
                x=np.concatenate([d['pf'],imgctx,lcf,gf])
                if lab==1: pos_r[cls].add(x)
                else: neg_r[cls].add(x)
        if verbose and (ii+1)%200==0:
            print(f'  s2 collect {ii+1}/{len(paths)} t={time.time()-t0:.1f}',flush=True)
    data={}
    for cls in CLASSES:
        Xp=np.stack(pos_r[cls].items) if pos_r[cls].items else np.zeros((0,0),np.float32)
        Xn=np.stack(neg_r[cls].items) if neg_r[cls].items else np.zeros((0,0),np.float32)
        data[cls]=dict(pos=Xp,neg=Xn,npos=pos_r[cls].n,nneg=neg_r[cls].n)
    if verbose:
        print('s2 stored counts:', {c:(len(data[c]['pos']),len(data[c]['neg'])) for c in CLASSES}, flush=True)
    return data

def train_stage2(data, n_estimators=100, max_depth=16, min_samples_leaf=5, verbose=True):
    models={}
    for i,cls in enumerate(CLASSES):
        Xp=data[cls]['pos']; Xn=data[cls]['neg']
        if len(Xp)<3 or len(Xn)<3:
            models[cls]=None
            if verbose: print(f'  s2 class {cls}: insufficient data {len(Xp)}/{len(Xn)}',flush=True)
            continue
        X=np.concatenate([Xp,Xn],axis=0); y=np.concatenate([np.ones(len(Xp),np.int8),np.zeros(len(Xn),np.int8)])
        clf=RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,max_features='sqrt',
                                   min_samples_leaf=min_samples_leaf,class_weight='balanced',
                                   n_jobs=4,random_state=100+i)
        t=time.time(); clf.fit(X,y)
        models[cls]=clf
        if verbose: print(f'  s2 train {cls}: n={len(X)} pos={len(Xp)} t={time.time()-t:.1f}',flush=True)
    return models

# ---------- inference ----------
def predict_final(test_dir, comps, filters, proj, mean, s2models,
                  stride=2, per_map=8, nms_thr=0.5, max_det=50, batch_imgs=32, verbose=True):
    cf=make_cf(comps,filters)
    paths=sorted(glob.glob(os.path.join(test_dir,'*.jpg')))
    out={cls:[] for cls in CLASSES}
    t0=time.time()
    for bs in range(0,len(paths),batch_imgs):
        batch=paths[bs:bs+batch_imgs]
        percls={cls:[] for cls in CLASSES}
        meta={cls:[] for cls in CLASSES}
        for p in batch:
            key=os.path.splitext(os.path.basename(p))[0]
            bgr=cv2.imread(p)
            if bgr is None: continue
            pyr,size=extract_pyr_std(bgr,proj,mean)
            res=scan_pyr_pooled(pyr,cf,stride=stride,per_map=per_map)
            imgctx=make_img_context(bgr,pyr)
            ints=make_color_integrals(bgr); W,H=size
            for cls,cands in res.items():
                lc=query_color_feats(ints,[d['box'] for d in cands],W,H)
                for d,lcf in zip(cands,lc):
                    gf=geom_feature(d['box'],size,d['raw'],d['cal'],d['comp_idx'],d['c'])
                    percls[cls].append(np.concatenate([d['pf'],imgctx,lcf,gf]))
                    meta[cls].append((key,size,d['box'],d['cal']))
        for cls in CLASSES:
            if not percls[cls]: continue
            X=np.stack(percls[cls]); clf=s2models.get(cls)
            if clf is None:
                scores=np.array([m[3] for m in meta[cls]],np.float32)
            else:
                scores=clf.predict_proba(X)[:,1]
            # NMS per image
            byimg={}
            for scv,m in zip(scores,meta[cls]):
                byimg.setdefault(m[0],[]).append((float(scv),m[1],m[2]))
            for key,lst in byimg.items():
                lst.sort(key=lambda z:-z[0]); kept=[]
                for scv,size,box in lst:
                    if all(box_iou(box,kb)<nms_thr for _,_,kb in kept):
                        kept.append((scv,size,box))
                        if len(kept)>=max_det: break
                for scv,size,box in kept:
                    W,H=size; x1,y1,x2,y2=box
                    x1=max(0,min(W-1,int(round(x1)))); y1=max(0,min(H-1,int(round(y1))))
                    x2=max(x1+1,min(W,int(round(x2)))); y2=max(y1+1,min(H,int(round(y2))))
                    out[cls].append((key,scv,x1+1,y1+1,x2,y2))
        if verbose and ((bs//batch_imgs)+1)%5==0:
            print(f'  predict {min(bs+batch_imgs,len(paths))}/{len(paths)} t={time.time()-t0:.1f}',flush=True)
    return out,len(paths)

def write_output(out, outdir):
    os.makedirs(outdir,exist_ok=True)
    for cls in CLASSES:
        rows=sorted(out.get(cls,[]), key=lambda r:-r[1])
        with open(os.path.join(outdir,f'comp3_det_test_{cls}.txt'),'w') as f:
            for key,scv,x1,y1,x2,y2 in rows:
                f.write(f'{key} {scv:.6f} {x1} {y1} {x2} {y2}\n')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--splits',default='train')
    ap.add_argument('--test_dir',default=os.environ.get('TEST_DIR','/data/test'))
    ap.add_argument('--outdir',default=os.environ.get('OUT_DIR','/output'))
    ap.add_argument('--k',type=int,default=16)
    ap.add_argument('--mine_rounds',type=int,default=2)
    ap.add_argument('--mine_imgs',type=int,default=800)
    ap.add_argument('--mine_stride',type=int,default=2)
    ap.add_argument('--maxneg',type=int,default=4000)
    ap.add_argument('--s2_imgs',type=int,default=1500)
    ap.add_argument('--s2_pos',type=int,default=5000)
    ap.add_argument('--s2_neg',type=int,default=14000)
    ap.add_argument('--trees',type=int,default=100)
    ap.add_argument('--depth',type=int,default=16)
    ap.add_argument('--leaf',type=int,default=5)
    ap.add_argument('--stride',type=int,default=2)
    ap.add_argument('--permap',type=int,default=8)
    ap.add_argument('--nms',type=float,default=0.5)
    ap.add_argument('--maxdet',type=int,default=50)
    ap.add_argument('--model_out',default='')
    args=ap.parse_args()
    t_all=time.time()
    paths=[]; ann={}
    for s in args.splits.split(','):
        s=s.strip()
        if not s: continue
        paths += sorted(glob.glob(f'/data/{s}/input/*.jpg'))
        ann.update(parse_annotations(s))
    print('FIT images',len(paths),'splits',args.splits,flush=True)
    proj,mean=fit_projection(paths,k=args.k,max_imgs=80,seed=0)
    print('pca done',time.time()-t_all,flush=True)
    # stage 1
    ncomp_map={cls:2 for cls in CLASSES}
    comps=build_components_std(ann,ncomp_map)
    st1=train_filters_std(paths,ann,proj,mean,comps=comps,lam_init=100.0,lam=300.0,
                              rounds=args.mine_rounds,mine_imgs=args.mine_imgs,max_neg=args.maxneg,
                              stride=args.mine_stride,jitter=1,verbose=True)
    filters=st1['filters']
    print('stage1 done',time.time()-t_all,flush=True)
    # stage 2 data
    s2paths=paths
    if args.s2_imgs and len(paths)>args.s2_imgs:
        rng=np.random.default_rng(77); sel=rng.choice(len(paths),args.s2_imgs,replace=False)
        s2paths=[paths[i] for i in sorted(sel)]
    data=collect_stage2(s2paths,ann,comps,filters,proj,mean,max_pos=args.s2_pos,max_neg=args.s2_neg,verbose=True)
    print('stage2 collect done',time.time()-t_all,flush=True)
    s2models=train_stage2(data,n_estimators=args.trees,max_depth=args.depth,min_samples_leaf=args.leaf,verbose=True)
    print('stage2 train done',time.time()-t_all,flush=True)
    if args.model_out:
        with open(args.model_out,'wb') as f:
            pickle.dump(dict(comps=comps,filters=filters,proj=proj,mean=mean,s2models=s2models),f)
    # predict
    out,n=predict_final(args.test_dir,comps,filters,proj,mean,s2models,stride=args.stride,
                        per_map=args.permap,nms_thr=args.nms,max_det=args.maxdet,verbose=True)
    write_output(out,args.outdir)
    print('DONE total',time.time()-t_all,'test images',n,'out',args.outdir,flush=True)

if __name__=='__main__': main()
