import os, glob, math
import numpy as np
import cv2
from scipy import ndimage

THR=[16,74,133,160,181,219]
NTHR=6
NB=512
BINW=0.5
GY,GX=np.mgrid[0:384,0:384].astype(np.float32)
YGG=(GY-192.0)/192.0
XGG=(GX-192.0)/192.0
SCALE=1.08

# ---------- motion estimation ----------
def preprocess_frame(a, kind, blur):
    if kind=='mask16':
        x=(a>=16).astype(np.float32)
    elif kind=='mask_combo':
        x=0.5*(a>=16).astype(np.float32)+0.8*(a>=74).astype(np.float32)+0.3*(a>=133).astype(np.float32)
    elif kind=='log':
        x=np.log1p(np.maximum(a,0).astype(np.float32))
    elif kind=='logmask':
        x=np.log1p(np.maximum(a,0).astype(np.float32))*((a>=16).astype(np.float32))
    else:
        x=a.astype(np.float32)
    if blur>0:
        x=ndimage.gaussian_filter(x,blur)
    return x.astype(np.float32)

def cross_shift(a,b,window='hann',whitening=0.0):
    h,w=a.shape
    if window=='hann':
        win=np.outer(np.hanning(h+2)[1:-1],np.hanning(w+2)[1:-1]).astype(np.float32)
        aa=a*win; bb=b*win
    else:
        aa=a; bb=b
    A=np.fft.rfft2(aa); B=np.fft.rfft2(bb)
    c=B*np.conj(A)
    if whitening>0: c=c/(np.abs(c)**whitening+1e-4)
    corr=np.fft.irfft2(c,s=(h,w))
    idx=np.unravel_index(np.argmax(corr),corr.shape); y,x=idx; c0=corr[y,x]
    yp=corr[(y-1)%h,x]; yn=corr[(y+1)%h,x]; xp=corr[y,(x-1)%w]; xn=corr[y,(x+1)%w]
    dyf=0.5*(yp-yn)/(yp-2*c0+yn+1e-12)
    dxf=0.5*(xp-xn)/(xp-2*c0+xn+1e-12)
    dy=y+np.clip(dyf,-0.5,0.5); dx=x+np.clip(dxf,-0.5,0.5)
    if dy>h/2: dy-=h
    if dx>w/2: dx-=w
    return float(dy),float(dx)

MOTION_CFGS=[('logmask',3.0),('logmask',4.0),('mask16',4.0),('mask_combo',3.0),('log',2.0)]
AFFINE_TILE=128; AFFINE_STEP=64; AFFINE_ALPHA=0.6; AFFINE_RIDGE=1e-3; AFFINE_MAXRES=16.0

def flow_params_window(x):
    """Returns array (5,6): [d0y,d0x, m_yy, m_xy(for fy), m_yx(for fx), m_xx]"""
    out=[]
    a_prev=x[11]; a_cur=x[12]
    for kind,blur in MOTION_CFGS:
        a=preprocess_frame(a_prev,kind,blur); b=preprocess_frame(a_cur,kind,blur)
        d0=np.array(cross_shift(a,b),np.float64)
        ys=list(range(0,384-AFFINE_TILE+1,AFFINE_STEP)); xs=list(range(0,384-AFFINE_TILE+1,AFFINE_STEP))
        if ys[-1]!=384-AFFINE_TILE: ys.append(384-AFFINE_TILE)
        if xs[-1]!=384-AFFINE_TILE: xs.append(384-AFFINE_TILE)
        pts=[]; res=[]; wts=[]
        for y in ys:
            for xx in xs:
                pa=a[y:y+AFFINE_TILE,xx:xx+AFFINE_TILE]; pb=b[y:y+AFFINE_TILE,xx:xx+AFFINE_TILE]
                e=float(pa.std())
                if e>1e-4:
                    dy,dx=cross_shift(pa,pb); r=np.array([dy-d0[0],dx-d0[1]])
                else:
                    r=np.zeros(2)
                mag=np.hypot(r[0],r[1])
                if mag>AFFINE_MAXRES: r*=AFFINE_MAXRES/mag
                pts.append([(y+AFFINE_TILE/2.0-192.0)/192.0,(xx+AFFINE_TILE/2.0-192.0)/192.0])
                res.append(r); wts.append(max(e,1e-3))
        pts=np.array(pts); res=np.array(res); wts=np.array(wts); wts/=wts.max()
        B=np.stack([pts[:,0],pts[:,1]],1)
        Bw=B*wts[:,None]; rw=res*wts[:,None]
        coef=np.linalg.solve(Bw.T@Bw + AFFINE_RIDGE*np.sum(wts)*np.eye(2), Bw.T@rw)*AFFINE_ALPHA
        # coef row0 = effect of y, row1 = effect of x; columns [res_dy,res_dx]
        out.append([d0[0],d0[1],coef[0,0],coef[1,0],coef[0,1],coef[1,1]])
    return np.asarray(out,np.float32)

def flows_from_params(pars):
    """Returns list of 10 flow maps (2,384,384) float32: 5 global, 5 affine."""
    fl=[]
    for p in pars:
        d0y,d0x,m00,m10,m01,m11=[float(v) for v in p]
        fl.append(np.stack([np.full((384,384),d0y,np.float32), np.full((384,384),d0x,np.float32)]))
        fy=d0y + m00*YGG + m10*XGG
        fx=d0x + m01*YGG + m11*XGG
        fl.append(np.stack([fy,fx]).astype(np.float32))
    return fl

# ---------- filter bank definitions ----------
def _bank_specs(base):
    specs=[('raw',)]
    if base!='P0':
        specs=[]
    sigmas=[0.5,1.0,1.5,2.0,2.5,3.0,4.0,5.0,6.0,8.0,10.0,12.0,14.0] if base=='P0' else [1.0,1.5,2.0,2.5,3.0,4.0,5.0,6.0,8.0,12.0]
    for s in sigmas: specs.append(('g',s))
    ds=[1.0,1.5,2.0,2.5,3.0,4.0,5.0,6.0,8.0] if base=='P0' else [1.5,2.0,3.0,4.0,5.0]
    for s in ds:
        specs.append(('gd',s,1)); specs.append(('gd',s,2))
    if base=='P0':
        for s in [2.0,3.0,4.0,5.0]: specs.append(('gd',s,3))
        for s in [3.0,4.0,5.0,6.0]: specs.append(('ge',s,1))
        for s in [2.0,3.0,4.0]: specs.append(('gdg',s,2,1.0))
    else:
        for s in [1.5,2.0,3.0,4.0]: specs.append(('gd',s,3))
        for s in [3.0,4.0,5.0]: specs.append(('ge',s,1))
    return specs

BASES=['P0','ex2','ex35','ex5','accel']
FILTER_SPECS=[]  # (base, spec, name)
for b in BASES:
    for sp in _bank_specs(b):
        if sp[0]=='raw': nm='raw'
        elif sp[0]=='g': nm=f'g{sp[1]:g}'
        elif sp[0]=='gd': nm=f'g{sp[1]:g}_d{sp[2]}'
        elif sp[0]=='ge': nm=f'g{sp[1]:g}_e{sp[2]}'
        elif sp[0]=='gdg': nm=f'g{sp[1]:g}_d{sp[2]}_g{sp[3]:g}'
        FILTER_SPECS.append((b,sp,nm))
FILTER_NAMES=[f'{b}_{nm}' for b,sp,nm in FILTER_SPECS]
NF=len(FILTER_SPECS)
KERNELS={(2*r+1):np.ones((2*r+1,2*r+1),np.uint8) for r in [1,2,3]}

def apply_filter(base_img, sp):
    if sp[0]=='raw': return base_img
    if sp[0]=='g': return cv2.GaussianBlur(base_img,(0,0),float(sp[1]))
    if sp[0]=='gd':
        g=cv2.GaussianBlur(base_img,(0,0),float(sp[1]))
        return cv2.dilate(g,KERNELS[2*int(sp[2])+1])
    if sp[0]=='ge':
        g=cv2.GaussianBlur(base_img,(0,0),float(sp[1]))
        return cv2.erode(g,KERNELS[3])
    if sp[0]=='gdg':
        g=cv2.GaussianBlur(base_img,(0,0),float(sp[1]))
        d=cv2.dilate(g,KERNELS[2*int(sp[2])+1])
        return cv2.GaussianBlur(d,(0,0),float(sp[3]))
    raise ValueError(sp)

# ---------- feature generation for a lead ----------
def lead_base_maps(x, pars, lead):
    src=x[-1].astype(np.float32); prev=x[-2].astype(np.float32); prev2=x[-3].astype(np.float32)
    fls=flows_from_params(pars)
    acc=np.zeros((384,384),np.float32)
    for fl in fls:
        acc += cv2.remap(src, GX-(lead*SCALE)*fl[1], GY-(lead*SCALE)*fl[0], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    P0=acc/len(fls)
    meanfl=np.mean(fls,axis=0)
    P1=cv2.remap(prev, GX-((lead+1)*SCALE)*meanfl[1], GY-((lead+1)*SCALE)*meanfl[0], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    P2=cv2.remap(prev2, GX-((lead+2)*SCALE)*meanfl[1], GY-((lead+2)*SCALE)*meanfl[0], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    d=P0-P1
    ex2=np.clip(P0+0.2*d,0,255)
    ex35=np.clip(P0+0.35*d,0,255)
    ex5=np.clip(P0+0.5*d,0,255)
    accel=np.clip(P0+0.2*d+0.1*(P0-2*P1+P2),0,255)
    return {'P0':P0,'ex2':ex2,'ex35':ex35,'ex5':ex5,'accel':accel}

# ---------- fast full-bank generation ----------
_NEEDED_SIG={}
for _b in BASES:
    _ss=set()
    for _bb,_sp,_nm in FILTER_SPECS:
        if _bb!=_b: continue
        if _sp[0]=='g': _ss.add(float(_sp[1]))
        elif _sp[0] in ('gd','ge'): _ss.add(float(_sp[1]))
        elif _sp[0]=='gdg': _ss.add(float(_sp[1]))
    _NEEDED_SIG[_b]=sorted(_ss)

def all_filter_maps(bases):
    gcache={}
    for b in BASES:
        gcache[b]={sig:cv2.GaussianBlur(bases[b],(0,0),sig) for sig in _NEEDED_SIG[b]}
    out=[]
    for bn,sp,nm in FILTER_SPECS:
        if sp[0]=='raw': arr=bases[bn]
        elif sp[0]=='g': arr=gcache[bn][float(sp[1])]
        elif sp[0]=='gd': arr=cv2.dilate(gcache[bn][float(sp[1])],KERNELS[2*int(sp[2])+1])
        elif sp[0]=='ge': arr=cv2.erode(gcache[bn][float(sp[1])],KERNELS[3])
        elif sp[0]=='gdg':
            d=cv2.dilate(gcache[bn][float(sp[1])],KERNELS[2*int(sp[2])+1])
            arr=cv2.GaussianBlur(d,(0,0),float(sp[3]))
        out.append(arr)
    return out

# ---------- histogram accumulation ----------
def hist_chunk(task):
    files, weights = task
    cv2.setNumThreads(1)
    H=np.zeros((NF,12,NB,NTHR+1),np.int64)
    for f,w in zip(files,weights):
        x=np.load(f)
        y=np.load(f.replace('/input/','/target/'))
        pars=flow_params_window(x)
        # target classes on stride 2 grid
        tcls=[]
        for l in range(12):
            yv=y[l,::2,::2]; cls=np.zeros(yv.shape,np.int32)
            for i,t in enumerate(THR): cls += (yv>=t)
            tcls.append(cls.ravel())
        for l in range(1,13):
            bases=lead_base_maps(x,pars,l)
            cls=tcls[l-1]
            maps=all_filter_maps(bases)
            for fi,arr in enumerate(maps):
                sub=arr[::2,::2]
                bi=np.floor(np.clip(sub,0,255)/BINW).astype(np.int32).ravel()
                np.clip(bi,0,NB-1,out=bi)
                joint=np.bincount(bi*(NTHR+1)+cls,minlength=NB*(NTHR+1)).reshape(NB,NTHR+1)
                if w!=1.0:
                    joint=(joint.astype(np.float64)*w).astype(np.int64)
                H[fi,l-1]+=joint
    return H

def build_hist(files,weights=None,nproc=4):
    from multiprocessing import Pool
    if weights is None: weights=[1.0]*len(files)
    items=list(zip(files,weights))
    # chunks round robin to balance
    chunks=[items[i::nproc] for i in range(nproc) if len(items[i::nproc])>0]
    tasks=[([a for a,b in c],[b for a,b in c]) for c in chunks]
    if nproc<=1 or len(tasks)==1:
        H=sum(hist_chunk(t) for t in tasks)
    else:
        try:
            with Pool(len(tasks)) as pool:
                Hs=pool.map(hist_chunk,tasks)
            H=sum(Hs)
        except Exception:
            H=sum(hist_chunk(t) for t in tasks)
    return H.astype(np.int64)

# ---------- calibration / choice selection ----------
def select_choices(H, smooth_hi=None, rounds=4):
    """H: (NF,12,NB,7). Returns choices[i][l] = (filter_index, bin_cut)."""
    H=H.astype(np.float64)
    choices=[]
    for i in range(NTHR):
        # suffix TP/FP arrays for all f,l: shape (NF,12,NB)
        pos=H[fi if False else slice(None),:,:,i+1:].sum(axis=3) if False else None
        pos=H[:,:,:,i+1:].sum(axis=3)  # (NF,12,NB)
        neg=H[:,:,:,:i+1].sum(axis=3)
        tp=np.cumsum(pos[:,:,::-1],axis=2)[:,:,::-1]
        fp=np.cumsum(neg[:,:,::-1],axis=2)[:,:,::-1]
        Ptotal=pos[0].sum()
        # init: best shared filter+cut
        best=(-1,0,0)
        for fi in range(NF):
            c=tp[fi].sum(0)/(Ptotal+fp[fi].sum(0)+1e-12)
            j=int(np.argmax(c))
            if c[j]>best[0]: best=(float(c[j]),fi,j)
        # Try two initializations: shared and per-lead best
        def coord(init):
            ch=list(init)
            for rd in range(rounds):
                for l in range(12):
                    TPo=0.0; FPo=0.0
                    for k in range(12):
                        if k!=l:
                            fk,jk=ch[k]; TPo+=tp[fk,k,jk]; FPo+=fp[fk,k,jk]
                    cs=(TPo+tp[:,l,:])/(Ptotal+FPo+fp[:,l,:]+1e-12) # (NF,NB)
                    idx=int(np.argmax(cs)); fi=idx//NB; j=idx%NB
                    ch[l]=(fi,j)
            return ch
        init_shared=[(best[1],best[2])]*12
        init_per=[]
        for l in range(12):
            b=(-1,0,0)
            for fi in range(NF):
                # per lead standalone csi denominator = P_l + FP_l
                pl=pos[fi,l].sum()
                c=tp[fi,l]/(pl+fp[fi,l]+1e-12); j=int(np.argmax(c))
                if c[j]>b[0]: b=(float(c[j]),fi,j)
            init_per.append((b[1],b[2]))
        ch1=coord(init_shared); ch2=coord(init_per)
        def obj(ch):
            TP=sum(tp[fi,l,j] for l,(fi,j) in enumerate(ch))
            FP=sum(fp[fi,l,j] for l,(fi,j) in enumerate(ch))
            return TP/(Ptotal+FP+1e-12)
        ch=ch1 if obj(ch1)>=obj(ch2) else ch2
        choices.append(ch)
    return choices

# ---------- prediction ----------
def predict_window(x, pars, choices):
    out=np.zeros((12,384,384),np.uint8)
    for l in range(1,13):
        bases=lead_base_maps(x,pars,l)
        maps_cache={}
        # apply each unique filter requested for this lead across thresholds
        lev=np.zeros((384,384),np.uint8)
        needed={choices[i][l-1][0] for i in range(NTHR)}
        for fi in needed:
            bn,sp,nm=FILTER_SPECS[fi]
            arr=apply_filter(bases[bn],sp)
            maps_cache[fi]=arr
        for i in range(NTHR):
            fi,j=choices[i][l-1]
            mask=maps_cache[fi] >= (j*BINW)
            # ascending thresholds: higher overwrites; gives nested union semantics
            lev[mask]=THR[i]
        out[l-1]=lev
    return out
