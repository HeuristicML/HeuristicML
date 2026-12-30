import os, sys, glob, time, gc, math
import numpy as np
import soundfile as sf
import multiprocessing as mp
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
import sep_core as sc

_CLF=None
_MLO=None
_MHI=None
_PARAMS={}

def clean_f0_tracks(s1,s2,hop=128):
    f1,c1,r1=sc.yin_f0(s1,win=512,hop=hop); f2,c2,r2=sc.yin_f0(s2,win=512,hop=hop)
    m1=(r1>0.008)&(c1<0.25); m2=(r2>0.008)&(c2<0.25)
    return np.where(m1,f1,0.0),np.where(m2,f2,0.0)

def source_med_f0(x):
    f0,c,r=sc.yin_f0(x)
    m=(r>0.008)&(c<0.25)&(f0>60)&(f0<400)
    return float(np.median(f0[m])) if m.sum()>5 else 0.0

def _collect_cand_file(args):
    f,per_file,seed=args
    rng=np.random.RandomState(seed)
    b=os.path.basename(f); base=os.path.dirname(os.path.dirname(f))
    mix,_=sf.read(f); s1,_=sf.read(os.path.join(base,'s1',b)); s2,_=sf.read(os.path.join(base,'s2',b))
    F,fcb,valid=sc.candidate_features(mix,M=12)
    T=F.shape[1]; f1,f2=clean_f0_tracks(s1,s2); Tm=min(T,len(f1)); f1=f1[:Tm];f2=f2[:Tm]
    yy=np.zeros((12,T),dtype=np.float32)
    for ys in (f1,f2):
        v=ys>0
        if v.any():
            rel=np.abs(fcb[:,:Tm]-ys[None,:])/np.maximum(ys[None,:],1.0)
            yy[:,:Tm]=np.maximum(yy[:,:Tm],np.where(v[None,:]&valid[:,:Tm]&(rel<0.05),1.0,0.0))
    flatF=F.reshape(-1,F.shape[-1]); flaty=yy.ravel(); flatv=valid.ravel()
    idx=np.where(flatv)[0]
    if len(idx)==0: return None
    sel=rng.choice(idx,size=min(per_file,len(idx)),replace=False)
    return flatF[sel], flaty[sel]

def _collect_mask_file(args):
    f,per_file,seed=args
    rng=np.random.RandomState(seed)
    b=os.path.basename(f); base=os.path.dirname(os.path.dirname(f))
    mix,_=sf.read(f); s1,_=sf.read(os.path.join(base,'s1',b)); s2,_=sf.read(os.path.join(base,'s2',b))
    pd,tr=sc.pitch_tracks(mix,_CLF,M=12)
    F,X,_,_=sc.full_features(mix,pd,tr)
    M1,M2=sc.target_masks(s1,s2); T=min(F.shape[0],M1.shape[0]); F=F[:T]; X=X[:T]; M1=M1[:T]; M2=M2[:T]
    f01=source_med_f0(s1); f02=source_med_f0(s2); mu_l=tr[4]
    if f01>0 and f02>0:
        lo=abs(np.log(f01/mu_l))<=abs(np.log(f02/mu_l))
    else: lo=(f01<=f02)
    Mlo=M1 if lo else M2; Mhi=1.0-Mlo
    mag=np.abs(X)
    mx=mag.max(axis=1,keepdims=True); active=(mx>0)&(mag >= (0.01*mx))
    w=np.where(active,mag,0.0).ravel().astype(np.float64)
    sw=w.sum()
    if sw<=0 or not np.isfinite(sw): p=None
    else: p=w/sw
    if p is None: idx=rng.choice(len(w),size=min(per_file,len(w)),replace=False)
    else: idx=rng.choice(len(w),size=per_file,replace=True,p=p)
    Xs=F.reshape(-1,F.shape[-1])[idx]
    return Xs, Mlo.ravel()[idx], Mhi.ravel()[idx]

def _infer_file(args):
    f, outdir = args
    mix,sr=sf.read(f)
    pd,tr=sc.pitch_tracks(mix,_CLF,M=12)
    F,X,_,_=sc.full_features(mix,pd,tr); T=X.shape[0]
    Ff=F.reshape(-1,F.shape[-1]); mag=np.abs(X)
    mx=mag.max(axis=1,keepdims=True); active=((mx>0)&(mag >= (0.01*mx))).ravel()
    pl=np.full(Ff.shape[0],0.5,dtype=np.float32); ph=np.full(Ff.shape[0],0.5,dtype=np.float32)
    aidx=np.where(active)[0]
    if len(aidx)>0:
        pla=_MLO.predict(Ff[aidx]); pha=_MHI.predict(Ff[aidx])
        pl[aidx]=pla; ph[aidx]=pha
    pl=np.clip(pl,0.0,1.0).reshape(T,X.shape[1]); ph=np.clip(ph,0.0,1.0).reshape(T,X.shape[1])
    # sharpening of ratio masks
    a=pl*pl; b=ph*ph; den=a+b+1e-8
    ml=a/den; mh=b/den
    e1=sc.istft_np(X*ml,win=512,nfft=512,hop=128,length=len(mix))
    e2=sc.istft_np(X*mh,win=512,nfft=512,hop=128,length=len(mix))
    e1=np.nan_to_num(e1,nan=0.0,posinf=0.0,neginf=0.0).astype(np.float32)
    e2=np.nan_to_num(e2,nan=0.0,posinf=0.0,neginf=0.0).astype(np.float32)
    if len(e1)!=len(mix): e1=e1[:len(mix)] if len(e1)>len(mix) else np.pad(e1,(0,len(mix)-len(e1)))
    if len(e2)!=len(mix): e2=e2[:len(mix)] if len(e2)>len(mix) else np.pad(e2,(0,len(mix)-len(e2)))
    stem=os.path.splitext(os.path.basename(f))[0]
    out=os.path.join(outdir,stem+'.f32')
    np.stack([e1,e2]).astype('<f4').tofile(out)
    return len(mix)

def main():
    global _CLF,_MLO,_MHI
    tstart=time.time(); ncpu=min(4,os.cpu_count() or 1)
    test_dir=os.environ.get('TEST_DIR','/data/test')
    outdir=os.environ.get('OUT_DIR','/output')
    os.makedirs(outdir,exist_ok=True)
    fit_dev=os.environ.get('FIT_DEV','1')=='1'
    inp=sorted(glob.glob(os.path.join(test_dir,'input','*.wav')))
    print(f'[info] found {len(inp)} inputs; cpus={ncpu}; fit_dev={fit_dev}',flush=True)
    if not inp: return

    # 1) Candidate pitch classifier training data (evenly spaced subset of training mixtures)
    tr_inputs=sorted(glob.glob('/data/train/input/*.wav'))
    n_clf_files=min(int(os.environ.get('MAX_CLF_FILES','500')),len(tr_inputs))
    stride=max(1,len(tr_inputs)//n_clf_files)
    clf_files=tr_inputs[::stride][:n_clf_files]
    per_cand=1500
    tasks=[(f,per_cand,1000+i) for i,f in enumerate(clf_files)]
    Xs=[];Ys=[]
    with mp.get_context('fork').Pool(ncpu) as pool:
        for r in pool.imap_unordered(_collect_cand_file,tasks,chunksize=2):
            if r is not None: Xs.append(r[0]); Ys.append(r[1])
    Xc=np.concatenate(Xs); Yc=np.concatenate(Ys); del Xs,Ys; gc.collect()
    print(f'[info] candidate clf data {Xc.shape[0]} rows time={time.time()-tstart:.1f}s',flush=True)
    clf=ExtraTreesClassifier(n_estimators=60,max_depth=20,min_samples_leaf=10,max_features=0.6,n_jobs=4,random_state=1,class_weight='balanced_subsample')
    clf.fit(Xc,Yc); _CLF=clf
    clf.n_jobs=1
    del Xc,Yc; gc.collect()
    print(f'[info] candidate clf trained time={time.time()-tstart:.1f}s',flush=True)

    # 2) Mask training data
    fit_files=list(tr_inputs)
    dev_inputs=sorted(glob.glob('/data/dev/input/*.wav')) if fit_dev else []
    maxfit=int(os.environ.get('MAX_FIT_FILES','3600'))
    if maxfit>0 and len(fit_files)+len(dev_inputs)>maxfit:
        # keep up to maxfit mixtures: all available train first, remaining evenly spaced from dev
        ntr=min(len(fit_files),maxfit)
        if ntr<len(fit_files):
            st=max(1,len(fit_files)//ntr); fit_files=fit_files[::st][:ntr]
        else: fit_files=list(tr_inputs)
        rem=maxfit-len(fit_files)
        if rem>0 and dev_inputs:
            st=max(1,int(math.ceil(len(dev_inputs)/float(rem))))
            fit_files += dev_inputs[::st][:rem]
    else:
        fit_files += dev_inputs
    total_sample_target=int(os.environ.get('MASK_SAMPLES','3000000'))
    per_mask=max(350,min(1500,total_sample_target//max(1,len(fit_files))))
    mtasks=[(f,per_mask,200000+i) for i,f in enumerate(fit_files)]
    Xs=[];Yl=[];Yh=[]
    with mp.get_context('fork').Pool(ncpu) as pool:
        for j,r in enumerate(pool.imap_unordered(_collect_mask_file,mtasks,chunksize=1)):
            if r is not None: Xs.append(r[0]); Yl.append(r[1]); Yh.append(r[2])
            if (j+1)%500==0:
                print(f'[info] mask data {j+1}/{len(mtasks)} time={time.time()-tstart:.1f}s',flush=True)
    Xm=np.concatenate(Xs); Ym_l=np.concatenate(Yl); Ym_h=np.concatenate(Yh); del Xs,Yl,Yh; gc.collect()
    print(f'[info] mask data {Xm.shape} time={time.time()-tstart:.1f}s',flush=True)
    kw=dict(n_estimators=32,max_depth=18,min_samples_leaf=10,max_features=0.6,n_jobs=4,random_state=2)
    mlo=ExtraTreesRegressor(**kw).fit(Xm,Ym_l)
    print(f'[info] low mask model trained time={time.time()-tstart:.1f}s',flush=True)
    mhi=ExtraTreesRegressor(**kw).fit(Xm,Ym_h)
    print(f'[info] high mask model trained time={time.time()-tstart:.1f}s',flush=True)
    mlo.n_jobs=1; mhi.n_jobs=1
    _MLO=mlo; _MHI=mhi
    del Xm,Ym_l,Ym_h; gc.collect()

    # 3) Infer each test input independently
    itasks=[(f,outdir) for f in inp]
    done=0; total_s=0
    with mp.get_context('fork').Pool(ncpu) as pool:
        for ln in pool.imap_unordered(_infer_file,itasks,chunksize=1):
            done+=1; total_s+=ln
            if done%200==0:
                print(f'[info] inferred {done}/{len(itasks)} audio_sec={total_s/8000.0:.1f} time={time.time()-tstart:.1f}s',flush=True)
    print(f'[done] files={done} total_audio_sec={total_s/8000.0:.1f} elapsed={time.time()-tstart:.1f}s',flush=True)

if __name__=='__main__':
    main()
