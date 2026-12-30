import os
for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[_k]='1'
import sys,time,math,pickle,argparse
from collections import defaultdict
import numpy as np
import cv2
import multiprocessing as mp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import detlib as D
import detect_core as DC

# ---------------- helpers ----------------
def load_labeled_dirs(dirs):
    images=[]; ann={}
    for di in dirs:
        ims=D.load_image_list(os.path.join(di,'input'))
        a=D.read_annotations(os.path.join(di,'Annotations'))
        # avoid id collisions (none in VOC); prefix if collision
        for iid,path in ims:
            key=iid
            if key in ann:
                key=iid+'_'+str(len(images))
            images.append((key,path))
        # remap ann keys carefully
    # redo robustly by matching stems per dir
    images=[]; ann={}
    for di in dirs:
        ims=D.load_image_list(os.path.join(di,'input'))
        a=D.read_annotations(os.path.join(di,'Annotations'))
        for iid,path in ims:
            key=iid
            j=0
            while key in ann:
                j+=1; key=f'{iid}x{j}'
            images.append((key,path)); ann[key]=a.get(iid,[])
    return images,ann

def build_components(ann,ncomp=2,min_blocks=10,max_blocks=24):
    comps,assigns=D.make_components(ann,ncomp_map={c:ncomp for c in D.CLASSES},min_blocks=min_blocks,max_blocks=max_blocks)
    fmaps=[]
    for cls in D.CLASSES:
        for ci,c in enumerate(comps[cls]):
            fmaps.append(dict(cls=cls,ci=ci,bh=int(c['bh']),bw=int(c['bw']),shape=(int(c['bh']),int(c['bw']))))
    return comps,assigns,fmaps

def compute_scale_bounds(comps,assigns,fmaps):
    bounds={}
    # map (cls,ci)->fi
    lookup={(f['cls'],f['ci']):i for i,f in enumerate(fmaps)}
    for cls in D.CLASSES:
        labels,objs=assigns[cls]
        for ci,c in enumerate(comps[cls]):
            bh,bw=c['bh'],c['bw']; wp=8*(bw+1); hp=8*(bh+1)
            ss=[]
            for oi,(iid,x1,y1,x2,y2) in enumerate(objs):
                if int(labels[oi])!=ci: continue
                ss.append(math.sqrt(wp*hp/max(1.0,(x2-x1+1)*(y2-y1+1))))
            if ss:
                lo=float(np.percentile(ss,0.5))*0.80; hi=float(np.percentile(ss,99.5))*1.20
                lo=max(0.12,min(1.25,lo)); hi=max(lo,min(1.25,hi))
                bounds[lookup[(cls,ci)]]=(lo,hi)
            else:
                bounds[lookup[(cls,ci)]]=(0.12,1.25)
    return bounds

# ---------------- cache HOG grids ----------------
def build_grid_cache(images, scales, max_images):
    idxs=np.arange(len(images))
    if max_images>0 and max_images<len(images):
        rng=np.random.default_rng(123)
        idxs=np.sort(rng.choice(idxs,max_images,replace=False))
    cache=[]; kept=[]
    t=time.time()
    for k,ii in enumerate(idxs):
        iid,path=images[int(ii)]
        img=cv2.imread(path)
        if img is None: continue
        gs=[]
        for s in scales:
            G=D.hog_grid(img,s)
            if G.size==0:
                gs.append(None)
            else:
                gs.append(G.astype(np.float16,copy=True))
        cache.append(gs); kept.append(int(ii))
        if (k+1)%200==0:
            print('cache',k+1,'/',len(idxs),'time',round(time.time()-t,1),flush=True)
    return kept,cache

# ---------------- random negatives for stage1 ----------------
def sample_random_negatives(kept,cache,images,ann,scales,shapes,n_per_shape=500,seed=1):
    rng=np.random.default_rng(seed)
    shape_list=sorted(shapes)
    res={sh:([],[]) for sh in shape_list}  # X, meta (cache_pos, s_idx, box)
    for sh in shape_list:
        bh,bw=sh; wp=8*(bw+1); hp=8*(bh+1)
        Xs=[]; metas=[]; tries=0
        while len(Xs)<n_per_shape and tries<n_per_shape*8:
            tries+=1
            ci=int(rng.integers(len(kept))); imidx=kept[ci]; iid=images[imidx][0]
            si=int(rng.integers(len(scales))); s=scales[si]
            G=cache[ci][si]
            if G is None or G.shape[0]<bh or G.shape[1]<bw: continue
            rr=int(rng.integers(G.shape[0]-bh+1)); cc=int(rng.integers(G.shape[1]-bw+1))
            bx1=cc*8/s+1; by1=rr*8/s+1; bx2=(cc*8+wp)/s; by2=(rr*8+hp)/s
            # reject windows heavily overlapping any same-class later; store box for filter
            f=G[rr:rr+bh,cc:cc+bw].astype(np.float32).reshape(-1)
            Xs.append(f); metas.append((ci,si,bx1,by1,bx2,by2))
        res[sh]=(np.stack(Xs,0) if Xs else np.zeros((0,bh*bw*36),np.float32), np.array(metas,np.float32) if metas else np.zeros((0,6),np.float32))
    return res

# ---------------- extract GT-aligned positives from cached grids ----------------
def extract_positives_cache(kept,cache,images,ann,comps,assigns,fmaps,bounds,which_cache_indices=None,max_pos_per_comp=2500,seed=5):
    rng=np.random.default_rng(seed)
    # map image id -> cache index
    iid_to_cache={images[i][0]:ci for ci,i in enumerate(kept)}
    allowed_cache=set(range(len(kept))) if which_cache_indices is None else set(which_cache_indices)
    out=defaultdict(list)
    # map fi per cls,ci
    fi_lookup={(f['cls'],f['ci']):i for i,f in enumerate(fmaps)}
    for cls in D.CLASSES:
        labels,objs=assigns[cls]
        for oi,(iid,x1,y1,x2,y2) in enumerate(objs):
            ci_comp=int(labels[oi])
            ci_cache=iid_to_cache.get(iid)
            if ci_cache is None or ci_cache not in allowed_cache: continue
            fi=fi_lookup[(cls,ci_comp)]; fm=fmaps[fi]; bh,bw=fm['shape']; wp=8*(bw+1); hp=8*(bh+1)
            s0=math.sqrt(wp*hp/max(1.0,(x2-x1+1)*(y2-y1+1)))
            bd=bounds[fi]
            # pick nearest 2 scales within bounds
            cand_scales=[(abs(math.log(s/s0)),si,s) for si,s in enumerate(globals()['_SCALES']) if bd[0]-1e-9<=s<=bd[1]+1e-9]
            if not cand_scales: continue
            cand_scales.sort()
            for _,si,s in cand_scales[:2]:
                G=cache[ci_cache][si]
                if G is None or G.shape[0]<bh or G.shape[1]<bw: continue
                OR=G.shape[0]-bh+1; OC=G.shape[1]-bw+1
                cc0=int(round((x1-1)*s/8)); rr0=int(round((y1-1)*s/8))
                bests=[]
                for rr in range(max(0,rr0-2),min(OR,rr0+3)):
                    for cc in range(max(0,cc0-2),min(OC,cc0+3)):
                        bx1=cc*8/s+1; by1=rr*8/s+1; bx2=(cc*8+wp)/s; by2=(rr*8+hp)/s
                        iou=D.box_iou((bx1,by1,bx2,by2),(x1,y1,x2,y2))
                        if iou>=0.5: bests.append((iou,rr,cc))
                bests.sort(reverse=True)
                for iou,rr,cc in bests[:3]:
                    f=G[rr:rr+bh,cc:cc+bw].astype(np.float32).reshape(-1).copy()
                    out[fi].append(f)
    res={}
    for fi,v in out.items():
        if len(v)>max_pos_per_comp:
            sel=rng.choice(len(v),max_pos_per_comp,replace=False); v=[v[i] for i in sel]
        res[fi]=np.stack(v,0).astype(np.float32)
    return res

# ---------------- ridge fit ----------------
def fit_ridge_custom(Xp,Xn,lam=0.05,wpos=1.0,wneg=2.0,return_mu=False):
    Dd=Xp.shape[1]
    if len(Xp)==0 or len(Xn)==0:
        return (np.zeros(Dd,np.float32),-1.0,np.zeros(Dd,np.float32)) if return_mu else (np.zeros(Dd,np.float32),-1.0)
    X=np.concatenate([Xp,Xn],0).astype(np.float64)
    y=np.concatenate([np.ones(len(Xp)),np.zeros(len(Xn))])
    sw=np.concatenate([np.full(len(Xp),wpos/len(Xp)),np.full(len(Xn),wneg/len(Xn))])
    mu=(X*sw[:,None]).sum(0)/sw.sum()
    Xc=X-mu
    Xb=np.empty((len(X),Dd+1)); Xb[:,:Dd]=Xc; Xb[:,Dd]=1.0
    A=(Xb*sw[:,None]).T@Xb; rhs=(Xb*sw[:,None]).T@y
    A[np.diag_indices_from(A)] += np.r_[np.full(Dd,lam),1e-6]
    co=np.linalg.solve(A,rhs)
    w=co[:Dd]; b=co[Dd]
    b_raw=b-float(mu@w)
    if return_mu: return w.astype(np.float32),float(b_raw),mu
    return w.astype(np.float32),float(b_raw)

# ---------------- candidate generation over cached grids ----------------
_G_CACHE=None; _G_KEPT=None; _G_IMAGES=None; _G_ANN=None; _G_SCALES=None; _G_FMAPS=None; _G_BOUNDS=None; _G_WEIGHTS=None; _G_NPROC=4

def _init_cand_worker(cache,kept,images,ann,scales,fmaps,bounds,weights):
    global _G_CACHE,_G_KEPT,_G_IMAGES,_G_ANN,_G_SCALES,_G_FMAPS,_G_BOUNDS,_G_WEIGHTS
    cv2.setNumThreads(1)
    _G_CACHE=cache; _G_KEPT=kept; _G_IMAGES=images; _G_ANN=ann; _G_SCALES=scales
    _G_FMAPS=fmaps; _G_BOUNDS=bounds; _G_WEIGHTS=weights

def _cand_worker(cache_pos):
    imidx=_G_KEPT[cache_pos]; iid=_G_IMAGES[imidx][0]
    gts=_G_ANN.get(iid,[])
    # group filters by shape
    by_shape=defaultdict(list)
    for fi,fm in enumerate(_G_FMAPS):
        w,b=_G_WEIGHTS[fi]
        by_shape[fm['shape']].append((fi,fm,w,b))
    raw_by_fi=defaultdict(list)
    for si,s in enumerate(_G_SCALES):
        G=_G_CACHE[cache_pos][si]
        if G is None: continue
        G32=None
        for shape,flist in by_shape.items():
            bh,bw=shape
            if G.shape[0]<bh or G.shape[1]<bw: continue
            # only fis allowed at this scale
            use=[z for z in flist if _G_BOUNDS[z[0]][0]-1e-9<=s<=_G_BOUNDS[z[0]][1]+1e-9]
            if not use: continue
            if G32 is None: G32=G.astype(np.float32)
            S,X=DC.score_grid_shape(G32,use)  # X computed for this shape only, N x K
            OR=G.shape[0]-bh+1; OC=G.shape[1]-bw+1
            wp=8*(bw+1); hp=8*(bh+1)
            for j,(fi,fm,w,b) in enumerate(use):
                v=S[:,j]; kk=min(30,len(v)); idx=np.argpartition(v,-kk)[-kk:]
                for p in idx:
                    rr,cc=divmod(int(p),OC)
                    bx1=cc*8/s+1; by1=rr*8/s+1; bx2=(cc*8+wp)/s; by2=(rr*8+hp)/s
                    raw_by_fi[fi].append((float(v[p]),si,rr,cc,bx1,by1,bx2,by2))
    out=[]
    for fi,lst in raw_by_fi.items():
        fm=_G_FMAPS[fi]; cls=fm['cls']
        cls_gts=[g for g in gts if g[0]==cls and not g[5]]
        cls_diff=[g for g in gts if g[0]==cls and g[5]]
        lst.sort(key=lambda z:-z[0])
        kept=[]
        for rec in lst:
            box=(rec[4],rec[5],rec[6],rec[7])
            if any(D.box_iou(box,(k[4],k[5],k[6],k[7]))>=0.45 for k in kept): continue
            kept.append(rec)
            if len(kept)>=80: break
        for rec in kept:
            box=(rec[4],rec[5],rec[6],rec[7])
            iou_reg=max([D.box_iou(box,(g[1],g[2],g[3],g[4])) for g in cls_gts],default=0.0)
            if iou_reg>=0.5:
                lab=1
            else:
                iou_diff=max([D.box_iou(box,(g[1],g[2],g[3],g[4])) for g in cls_diff],default=0.0)
                if iou_diff>=0.5: continue
                lab=0
            out.append((fi,imidx,rec[1],rec[2],rec[3],rec[0],lab))
    return out

def generate_candidates(cache,kept,images,ann,scales,fmaps,bounds,weights,nproc=4):
    _init_cand_worker(cache,kept,images,ann,scales,fmaps,bounds,weights)
    ctx=mp.get_context('fork')
    # per fi: neg_recs, neg_scores, pos_recs, pos_scores
    pools=defaultdict(lambda: ([],[],[],[]))
    with ctx.Pool(nproc) as pool:
        for res in pool.imap_unordered(_cand_worker,range(len(cache)),chunksize=8):
            for fi,imidx,si,rr,cc,score,lab in res:
                if lab==1:
                    pools[fi][2].append((imidx,si,rr,cc)); pools[fi][3].append(score)
                else:
                    pools[fi][0].append((imidx,si,rr,cc)); pools[fi][1].append(score)
    out={}
    for fi,(nr,ns,pr,ps) in pools.items():
        out[fi]=(np.array(nr,np.int32),np.array(ns,np.float32),np.array(pr,np.int32),np.array(ps,np.float32))
    return out

# ---------------- main ----------------
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train_dirs',default='/data/train')
    ap.add_argument('--out',default='/work/model_v2.pkl')
    ap.add_argument('--ncomp',type=int,default=2)
    ap.add_argument('--smax',type=float,default=1.25)
    ap.add_argument('--smin',type=float,default=0.12)
    ap.add_argument('--step_oct',type=int,default=4)
    ap.add_argument('--cache_images',type=int,default=1400)
    ap.add_argument('--stage1_images',type=int,default=800)
    ap.add_argument('--cand_images',type=int,default=600)
    ap.add_argument('--neg_stage1',type=int,default=500)
    ap.add_argument('--cand_neg_fit',type=int,default=4000)
    ap.add_argument('--lam_stage1',type=float,default=20e-3)  # normalized
    ap.add_argument('--lam_stage2',type=float,default=0.05)
    ap.add_argument('--wneg2',type=float,default=2.0)
    ap.add_argument('--nproc',type=int,default=4)
    args=ap.parse_args()
    t0=time.time()
    dirs=[d for d in args.train_dirs.split(',') if d]
    images,ann=load_labeled_dirs(dirs)
    print('images',len(images),'ann',len(ann),flush=True)
    comps,assigns,fmaps=build_components(ann,args.ncomp)
    scales=D.make_scales(args.smax,args.smin,args.step_oct)
    globals()['_SCALES']=scales
    bounds=compute_scale_bounds(comps,assigns,fmaps)
    print('comps',len(fmaps),'scales',len(scales),'time',round(time.time()-t0,1),flush=True)
    kept,cache=build_grid_cache(images,scales,args.cache_images)
    print('cache built',len(cache),'time',round(time.time()-t0,1),flush=True)
    # image -> cache index map for stage1/cand splits: cache order random wrt input; use first stage1_images for stage1, next cand_images for candidate generation
    n_stage1=min(args.stage1_images,len(cache))
    cand_positions=list(range(n_stage1, min(n_stage1+args.cand_images,len(cache))))
    if len(cand_positions)<50: cand_positions=list(range(len(cache)))
    print('stage1 cache n',n_stage1,'cand cache n',len(cand_positions),flush=True)
    # random negatives for stage1
    shapes=set(f['shape'] for f in fmaps)
    randneg=sample_random_negatives(kept,cache,images,ann,scales,shapes,n_per_shape=args.neg_stage1,seed=1)
    print('random negs',sum(len(v[0]) for v in randneg.values()),'time',round(time.time()-t0,1),flush=True)
    # stage1 positives from stage1 subset
    stage1_pos=extract_positives_cache(kept,cache,images,ann,comps,assigns,fmaps,bounds,which_cache_indices=range(n_stage1),max_pos_per_comp=1500,seed=2)
    print('stage1 pos',sum(len(v) for v in stage1_pos.values()),'time',round(time.time()-t0,1),flush=True)
    # fit stage1
    weights1={}
    rng=np.random.default_rng(3)
    for fi,fm in enumerate(fmaps):
        cls=fm['cls']; shape=fm['shape']
        Xp=stage1_pos.get(fi,np.zeros((0,fm['bh']*fm['bw']*36),np.float32))
        Xall,meta=randneg[shape]
        # filter negatives overlapping same-class GT >0.25
        keep=np.ones(len(Xall),bool)
        cache_meta={}
        for j in range(len(Xall)):
            cpos=int(meta[j,0]); ii=kept[cpos]; iid=images[ii][0]
            if ii not in cache_meta:
                cache_meta[ii]=[g for g in ann[iid] if g[0]==cls]
            b=(meta[j,2],meta[j,3],meta[j,4],meta[j,5])
            for g in cache_meta[ii]:
                if D.box_iou(b,(g[1],g[2],g[3],g[4]))>0.25: keep[j]=False; break
        Xn=Xall[keep]
        if len(Xp)==0 or len(Xn)==0:
            w=np.zeros(fm['bh']*fm['bw']*36,np.float32); b=-1.0
        else:
            w,b=fit_ridge_custom(Xp,Xn,lam=args.lam_stage1,wpos=1.0,wneg=1.0)
        weights1[fi]=(w,b)
    print('stage1 fit done',time.time()-t0,flush=True)
    # candidate generation on cand subset
    cache_sub=[cache[pos] for pos in cand_positions]
    kept_sub=[kept[pos] for pos in cand_positions]
    cand_pools=generate_candidates(cache_sub,kept_sub,images,ann,scales,fmaps,bounds,weights1,nproc=args.nproc)
    print('cand pools neg',sum(len(v[0]) for v in cand_pools.values()),'pos',sum(len(v[2]) for v in cand_pools.values()),'time',round(time.time()-t0,1),flush=True)
    # fallback GT-aligned positives only if a component has too few candidate positives
    need_fallback=any(len(v[2])<20 for v in cand_pools.values())
    stage2_gt_pos=extract_positives_cache(kept,cache,images,ann,comps,assigns,fmaps,bounds,which_cache_indices=cand_positions,max_pos_per_comp=1000,seed=4) if need_fallback else {}
    # train stage2 per component
    weights2={}; calib={}; feat_means={}; cache_iid_to_pos={kept[pos]:pos for pos in cand_positions}
    # helper map imidx -> cache position within cache (not cache_sub!)
    global_to_cachepos={kept[pos]:pos for pos in cand_positions}
    for fi,fm in enumerate(fmaps):
        bh,bw=fm['shape']; K=bh*bw*36
        recs_n,scores_n,recs_p,scores_p=cand_pools.get(fi,(np.zeros((0,4),np.int32),np.zeros((0,),np.float32),np.zeros((0,4),np.int32),np.zeros((0,),np.float32)))
        # positives from candidate pool, keeping their scales
        Xps=[]; pos_si=[]
        for imidx,si,rr,cc in recs_p:
            cpos=global_to_cachepos[int(imidx)]; G=cache[cpos][int(si)]
            Xps.append(G[int(rr):int(rr)+bh,int(cc):int(cc)+bw].astype(np.float32).reshape(-1)); pos_si.append(int(si))
        if len(Xps)<20 and fi in stage2_gt_pos:
            for f in stage2_gt_pos[fi]: Xps.append(f); pos_si.append(-1)
        Xp=np.stack(Xps,0).astype(np.float32) if Xps else np.zeros((0,K),np.float32)
        if len(recs_n)==0 or len(Xp)==0:
            weights2[fi]=(np.zeros(K,np.float32),-1.0); feat_means[fi]=np.zeros((len(scales),K),np.float32); continue
        n_sel=min(args.cand_neg_fit,len(recs_n))
        sel=rng.choice(len(recs_n),n_sel,replace=False) if n_sel<len(recs_n) else np.arange(len(recs_n))
        Xn=np.empty((n_sel,K),np.float32); sel_scales=np.empty(n_sel,np.int32)
        for q,ridx in enumerate(sel):
            imidx,si,rr,cc=recs_n[ridx]
            cpos=global_to_cachepos[int(imidx)]
            G=cache[cpos][int(si)]
            Xn[q]=G[int(rr):int(rr)+bh,int(cc):int(cc)+bw].astype(np.float32).reshape(-1)
            sel_scales[q]=si
        # per-scale background feature centering (removes interpolation/scale signature)
        glob_mu=Xn.mean(0).astype(np.float32)
        mu_by_scale=np.empty((len(scales),K),np.float32)
        for si in range(len(scales)):
            mask=sel_scales==si
            if mask.sum()>=20: mu_by_scale[si]=Xn[mask].mean(0)
            else: mu_by_scale[si]=glob_mu
        Xnc=Xn.copy()
        for si in range(len(scales)):
            mask=sel_scales==si
            if np.any(mask): Xnc[mask]-=mu_by_scale[si]
        Xpc=Xp.copy()
        for q,si in enumerate(pos_si):
            if si>=0: Xpc[q]-=mu_by_scale[si]
            else: Xpc[q]-=glob_mu
        w2,b2=fit_ridge_custom(Xpc,Xnc,lam=args.lam_stage2,wpos=1.0,wneg=args.wneg2)
        weights2[fi]=(w2,b2); feat_means[fi]=mu_by_scale
        # calibration per scale from sampled negatives (all?) use Xn
        raw=Xnc@w2+b2
        glob_mu=float(raw.mean()); glob_sd=float(raw.std()+1e-6)
        for si,s in enumerate(scales):
            mask=sel_scales==si
            if mask.sum()>=30:
                mu=float(raw[mask].mean()); sd=float(raw[mask].std()+1e-6)
            else:
                mu=glob_mu; sd=glob_sd
            calib[(fi,float(s))]=(mu,sd)
        if (fi+1)%5==0: print('stage2 fit',fi+1,'/',len(fmaps),'pos',len(Xp),'neg',n_sel,'time',round(time.time()-t0,1),flush=True)
    model=dict(comps=comps,filter_maps=fmaps,weights={ (fmaps[fi]['cls'],fmaps[fi]['ci']):weights2[fi] for fi in range(len(fmaps))},
               weights_stage1=weights1,feat_means=feat_means,scales=scales,scale_bounds=bounds,calib=calib,args=vars(args))
    pickle.dump(model,open(args.out,'wb'))
    print('saved',args.out,'time',round(time.time()-t0,1),flush=True)

if __name__=='__main__':
    main()
