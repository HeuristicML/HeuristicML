import os, glob, math, time, heapq, pickle
import numpy as np, cv2
from numpy.lib.stride_tricks import sliding_window_view
from detlib import CLASSES, parse_annotations, box_iou, solve_ridge, train_ridge_component
from hogstd import extract_pyr_std, extract_canonical_patch, get_patch_std

# (width_cells, height_cells) ~60-80 cells per template
SHAPES_STD = [
    (4,15),   # .267
    (5,13),   # .385
    (6,12),   # .5
    (7,10),   # .7
    (8,8),    # 1.0
    (9,7),    # 1.286
    (10,6),   # 1.667
    (12,6),   # 2.0
    (12,5),   # 2.4
    (14,5),   # 2.8
    (15,4),   # 3.75
]
SHAPE_ARR_STD = np.array(SHAPES_STD,float)
SHAPE_LOG_STD = np.log(SHAPE_ARR_STD[:,0]/SHAPE_ARR_STD[:,1])

def build_components_std(ann, ncomp_map=None):
    """1D kmeans on log aspect ratio, snapped to shape library."""
    if ncomp_map is None: ncomp_map = {}
    comps={}
    for cls in CLASSES:
        k = ncomp_map.get(cls, 2)
        ars=[]
        for rec in ann.values():
            for nm,diff,box in rec['objects']:
                if nm==cls and not diff:
                    w=max(1.0,box[2]-box[0]); h=max(1.0,box[3]-box[1])
                    ars.append(math.log(w/h))
        if not ars: ars=[0.0]
        a=np.array(ars)
        # deterministic kmeans 1d
        centers=np.quantile(a, np.linspace(0.2,0.8,k))
        for _ in range(20):
            ass=np.argmin(np.abs(a[:,None]-centers[None,:]),axis=1)
            nc=np.array([a[ass==j].mean() if np.any(ass==j) else centers[j] for j in range(k)])
            if np.allclose(nc,centers): break
            centers=nc
        centers=np.sort(centers)
        chosen=[]
        for lv in centers:
            idx=int(np.argmin(np.abs(SHAPE_LOG_STD-lv)))
            if idx not in chosen: chosen.append(idx)
        # ensure k unique if possible
        while len(chosen)<k:
            # add alternative minimizing weighted aspect error
            cand=[i for i in range(len(SHAPES_STD)) if i not in chosen]
            if not cand: break
            scores=[]
            for i in cand:
                lv=SHAPE_LOG_STD[i]
                # distance of points to nearest of chosen+i
                ss=list(chosen)+[i]
                dmin=np.min(np.abs(a[:,None]-SHAPE_LOG_STD[ss][None,:]),axis=1)
                scores.append((dmin.sum(),i))
            chosen.append(min(scores)[1])
        comps[cls]=sorted(chosen)
    return comps

def _jitter_boxes(box, W, H, mode=0):
    x1,y1,x2,y2=box; w=x2-x1; h=y2-y1
    yield box
    if mode<=0: return
    # small translation margin and scale
    shifts=[(-0.06*w,0),(0.06*w,0),(0,-0.06*h),(0,0.06*h)]
    for dx,dy in shifts:
        b=(max(0,x1+dx),max(0,y1+dy),min(W,x2+dx),min(H,y2+dy))
        yield b
    if mode>=2:
        for sc in (0.93,1.07):
            cx=(x1+x2)/2; cy=(y1+y2)/2; nw=w*sc/2; nh=h*sc/2
            yield (max(0,cx-nw),max(0,cy-nh),min(W,cx+nw),min(H,cy+nh))

def positive_pass_std(paths, ann, comps, proj, mean, jitter=1, verbose=True):
    pos={cls:[[] for _ in comps[cls]] for cls in CLASSES}
    t0=time.time()
    for ii,p in enumerate(paths):
        key=os.path.basename(p)[:-4]; rec=ann.get(key)
        if rec is None: continue
        bgr=cv2.imread(p)
        if bgr is None: continue
        H,W=bgr.shape[:2]
        for nm,diff,box in rec['objects']:
            if diff or nm not in pos: continue
            w=max(1.0,box[2]-box[0]); h=max(1.0,box[3]-box[1]); lr=math.log(w/h)
            sl=comps[nm]
            li=int(np.argmin([abs(SHAPE_LOG_STD[ci]-lr) for ci in sl]))
            wc,hc=SHAPES_STD[sl[li]]
            for bb in _jitter_boxes(box,W,H,jitter):
                x=extract_canonical_patch(bgr,bb,wc,hc,proj,mean)
                if x is not None and np.all(np.isfinite(x)):
                    pos[nm][li].append(x)
        if verbose and (ii+1)%500==0:
            print(f'  pos std {ii+1}/{len(paths)} t={time.time()-t0:.1f}',flush=True)
    if verbose:
        print('pos counts', {c:sum(len(x) for x in pos[c]) for c in CLASSES},flush=True)
    return pos

def scan_pyr_std(pyr, class_filters, stride=2, per_map=6):
    shape_groups={}
    for cls,fl in class_filters.items():
        for fi,f in enumerate(fl):
            shape_groups.setdefault(f['shape'],[]).append((cls,fi,f['w']))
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
            for jj,(cls,fi,wv) in enumerate(items):
                sj=S[:,jj]; m=min(per_map,sj.size)
                idx=np.argpartition(sj,-m)[-m:]
                for ind in idx:
                    val=float(sj[ind]); ir=int(ind)//pc; ic=int(ind)%pc
                    py=ir*stride; px=ic*stride
                    box=(px*cw,py*ch,(px+wcell)*cw,(py+hcell)*ch)
                    results.setdefault(cls,[]).append(dict(score=val,c=c,py=py,px=px,shape=shape,comp_idx=fi,box=box))
    return results

def _push_heap(heap,cap,item,counter):
    key=(item[0],counter)
    if len(heap)<cap: heapq.heappush(heap,(key,item))
    elif item[0]>heap[0][0][0]: heapq.heapreplace(heap,(key,item))

def mining_pass_std(paths, ann, comps, filters, proj, mean, stride=2, max_per_comp=4000,
                    top_per_map=5, keep_per_img=12, verbose=True):
    heaps={cls:[[] for _ in comps[cls]] for cls in CLASSES}
    counter=0; t0=time.time()
    cf={}
    for cls in CLASSES:
        fl=[]
        for li,f in enumerate(filters[cls]):
            ci=comps[cls][li]; fl.append(dict(shape=SHAPES_STD[ci],w=f['w'],b=f.get('b',0.0),comp_idx=li))
        cf[cls]=fl
    for ii,p in enumerate(paths):
        key=os.path.basename(p)[:-4]; rec=ann.get(key)
        if rec is None: continue
        bgr=cv2.imread(p)
        pyr,size=extract_pyr_std(bgr,proj,mean)
        results=scan_pyr_std(pyr,cf,stride=stride,per_map=top_per_map)
        for cls,cands in results.items():
            for d in cands: d['score'] += filters[cls][d['comp_idx']].get('b',0.0)
            gboxes=[b for nm,di,b in rec['objects'] if nm==cls]
            cands.sort(key=lambda d:-d['score'])
            chosen=[]
            for d in cands:
                if any(box_iou(d['box'],gb)>=0.4 for gb in gboxes): continue
                if any(box_iou(d['box'],e['box'])>=0.7 for e in chosen): continue
                chosen.append(d)
                if len(chosen)>=keep_per_img: break
            for d in chosen:
                wc,hc=d['shape']; v=pyr[d['c']][0]
                feat=get_patch_std(v,d['py'],d['px'],wc,hc).astype(np.float32)
                _push_heap(heaps[cls][d['comp_idx']],max_per_comp,(d['score'],d['c'],d['py'],d['px'],d['shape'],feat),counter); counter+=1
        if verbose and (ii+1)%250==0:
            print(f'  mine std {ii+1}/{len(paths)} t={time.time()-t0:.1f}',flush=True)
    neg={cls:[[it[1][5] for it in sorted(h,key=lambda z:z[0][0])] for h in heaps[cls]] for cls in CLASSES}
    return neg

def train_filters_std(paths, ann, proj, mean, comps=None, ncomp=2, ncomp_map=None,
                      lam_init=100.0, lam=300.0, rounds=2, mine_imgs=1000, max_neg=5000,
                      stride=2, jitter=1, verbose=True):
    if comps is None:
        ncomp_map={} if ncomp_map is None else dict(ncomp_map)
        # default 2 for all; override map
        for cls in CLASSES:
            if cls not in ncomp_map: ncomp_map[cls]=2
        comps=build_components_std(ann,ncomp_map)
    pos=positive_pass_std(paths,ann,comps,proj,mean,jitter=jitter,verbose=verbose)
    filters={}
    for cls in CLASSES:
        fl=[]
        for li in range(len(comps[cls])):
            X=np.asarray(pos[cls][li],np.float32)
            if len(X)==0:
                ci=comps[cls][li]; d=(SHAPES_STD[ci][0]-1)*(SHAPES_STD[ci][1]-1)*proj.shape[1]
                fl.append(dict(w=np.zeros(d,np.float32),b=-1.0)); continue
            w,b=solve_ridge(X,np.ones(len(X),np.float32),np.ones(len(X),np.float32),lam_init)
            fl.append(dict(w=w,b=b))
        filters[cls]=fl
    last_neg=None
    for r in range(rounds):
        mp=paths
        if mine_imgs and len(paths)>mine_imgs:
            rng=np.random.default_rng(r+101); idx=rng.choice(len(paths),mine_imgs,replace=False)
            mp=[paths[i] for i in idx]
        if verbose: print(f'std mine round {r+1}/{rounds} images {len(mp)}',flush=True)
        newneg=mining_pass_std(mp,ann,comps,filters,proj,mean,stride=stride,max_per_comp=max_neg*2,
                               top_per_map=5,keep_per_img=12,verbose=verbose)
        neg={}
        for cls in CLASSES:
            neg[cls]=[]
            for li in range(len(comps[cls])):
                cur=list(newneg[cls][li])
                if last_neg is not None: cur += last_neg[cls][li]
                if len(cur)>max_neg:
                    f=filters[cls][li]; Xall=np.asarray(cur,np.float32); sc=Xall@f['w']
                    idx=np.argpartition(sc,-max_neg)[-max_neg:]
                    cur=[cur[i] for i in idx]
                neg[cls].append(cur)
        last_neg=neg
        newfilters={}
        for cls in CLASSES:
            fl=[]
            for li in range(len(comps[cls])):
                Xp=np.asarray(pos[cls][li],np.float32)
                Xn=np.asarray(neg[cls][li],np.float32) if len(neg[cls][li]) else np.empty((0,0),np.float32)
                if len(Xp)==0:
                    fl.append(dict(w=filters[cls][li]['w'],b=-1.0)); continue
                if len(Xn)==0:
                    w,b=solve_ridge(Xp,np.ones(len(Xp),np.float32),np.ones(len(Xp),np.float32),lam)
                else:
                    pw=min(200.0,max(1.0,len(Xn)/len(Xp)))
                    w,b=train_ridge_component(Xp,Xn,lam=lam,pos_weight=pw)
                fl.append(dict(w=w,b=b))
            newfilters[cls]=fl
        filters=newfilters
        if verbose: print('  retrained round',r+1,flush=True)
    # calibration
    if last_neg is not None:
        for cls in CLASSES:
            for li,f in enumerate(filters[cls]):
                Xp=np.asarray(pos[cls][li],np.float32)
                Xn=np.asarray(neg[cls][li],np.float32) if len(neg[cls][li]) else np.empty((0,0),np.float32)
                sp=Xp@f['w']+f['b'] if len(Xp) else np.array([0.0])
                sn=Xn@f['w']+f['b'] if len(Xn) else np.array([-0.5])
                mp=float(np.median(sp)); mn=float(np.quantile(sn,0.8)) if len(sn)>4 else float(np.median(sn))
                denom=max(0.05,mp-mn)
                f['cal_a']=1.0/denom; f['cal_b']=-mn/denom
    return dict(comps=comps,filters=filters,proj=proj,mean=mean,classes=CLASSES)

def nms_std(cands,iou_thr=0.4,max_keep=50):
    cands=sorted(cands,key=lambda d:-d['score']); kept=[]
    for d in cands:
        if all(box_iou(d['box'],k['box'])<iou_thr for k in kept):
            kept.append(d)
            if len(kept)>=max_keep: break
    return kept
